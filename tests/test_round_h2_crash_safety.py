"""Round H2: crash-safe state files.

* ``runtime.atomic_files`` writes to a temporary file in the same folder, forces it to
  disk, renames it over the target and forces the folder to disk; a failure leaves the
  old file whole and no temporary file behind; permission bits are kept, and a new file
  that holds secrets is owner-only.
* A session whose engine-state or history file is damaged opens from defaults, the file
  is set aside as ``<name>.corrupt-<unix time>-<random>``, and the next message gets a
  normal turn; a damaged state file takes its history aside with it.
* An empty or unparseable ``runtime_config.yaml`` stops every start path with an error
  naming the file; a missing one still starts.
* Every converted writer is exercised through its real caller.

Everything writes to temporary folders only.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import textwrap
import threading

from fastapi.testclient import TestClient
import pytest
import yaml

from config import loader as config_loader
import interface.api as interface_api
from interface import setup as setup_mod
from interface import uninstall
from interface.api import app, set_pipeline, set_session_manager
from interface.routes_admin_config import _write_admin_state
from interface.v1 import _purge_hot_session_files
from runtime import atomic_files
from runtime import character_archive
from runtime import genesis_reset
from runtime.config import ConfigFileDamaged, RuntimeConfig, load_config_for_start
from runtime.people import pin_console_owner_key
from runtime.security import is_setup_completed
from runtime.sessions.manager import SessionManager
from runtime.sessions.persistence import (
    delete_conversation_history,
    load_conversation_history,
    load_engine_state,
    save_conversation_history,
    save_engine_state,
)
from runtime.skills import SkillError, _write_registry, import_skill, list_skills, set_skill_enabled, skills_root
from tests._fakes import VaryingMockLLMBackend
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

SESSION_KEY = "console:user:direct"
DAMAGED = {
    "empty": b"",
    "cut_off": b'{"modulator_snapshot": {"arousal": 0.9, "valence"',
    "zeros": b"\x00" * 64,
    "garbage": b"\xff\xfe not json at all",
}


def _identity(path) -> tuple[int, int]:
    info = os.stat(path)
    return info.st_dev, info.st_ino


def _temporaries(folder: Path) -> list[str]:
    return sorted(name for name in os.listdir(folder) if atomic_files.is_temporary_name(name))


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.fixture
def events(monkeypatch):
    """Record every fsync (file or folder, by identity) and every rename, in order."""
    recorded: list[tuple] = []
    real_fsync, real_replace = os.fsync, os.replace

    def spy_fsync(fd):
        info = os.fstat(fd)
        recorded.append(("fsync", "folder" if stat.S_ISDIR(info.st_mode) else "file", info.st_dev, info.st_ino))
        return real_fsync(fd)

    def spy_replace(src, dst, *args, **kwargs):
        recorded.append(("replace", os.fspath(src), os.fspath(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)
    return recorded


@pytest.fixture
def written(monkeypatch):
    """Every path a crash-safe write went to (all helpers end in ``write_bytes``)."""
    paths: list[str] = []
    real = atomic_files.write_bytes

    def spy(path, data, **kwargs):
        paths.append(os.path.realpath(os.fspath(path)))
        return real(path, data, **kwargs)

    monkeypatch.setattr(atomic_files, "write_bytes", spy)
    return paths


# ---------------------------------------------------------------------------
# The helper
# ---------------------------------------------------------------------------


class TestAtomicWrite:
    def test_the_file_is_synced_then_renamed_then_the_folder_synced(self, tmp_path, events):
        target = tmp_path / "state.json"
        atomic_files.write_json(target, {"a": 1}, indent=2)

        assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
        file_sync = ("fsync", "file", *_identity(target))
        folder_sync = ("fsync", "folder", *_identity(tmp_path))
        renames = [event for event in events if event[0] == "replace"]
        assert len(renames) == 1 and renames[0][2] == str(target)
        assert atomic_files.is_temporary_name(Path(renames[0][1]).name)
        assert Path(renames[0][1]).parent == tmp_path
        assert events.index(file_sync) < events.index(renames[0]) < events.index(folder_sync)
        assert _temporaries(tmp_path) == []

    def test_an_existing_file_keeps_its_permission_bits_unless_it_holds_secrets(self, tmp_path):
        target = tmp_path / "soul.yaml"
        target.write_text("old\n", encoding="utf-8")
        target.chmod(0o640)
        atomic_files.write_text(target, "new\n")
        assert target.read_text(encoding="utf-8") == "new\n" and _mode(target) == 0o640
        # A file that holds secrets is made owner-only, also when it was more open.
        target.chmod(0o644)
        atomic_files.write_text(target, "newer\n", secret=True)
        assert _mode(target) == 0o600

    def test_a_new_secret_file_is_owner_only_and_a_new_plain_file_follows_the_umask(self, tmp_path):
        previous = os.umask(0o022)
        try:
            atomic_files.write_json(tmp_path / "admin_state.json", {"x": 1}, secret=True)
            atomic_files.write_text(tmp_path / "plain.txt", "x")
        finally:
            os.umask(previous)
        assert _mode(tmp_path / "admin_state.json") == 0o600
        assert _mode(tmp_path / "plain.txt") == 0o644

    def test_an_exact_mode_is_applied_whatever_the_file_had(self, tmp_path):
        target = tmp_path / "runtime_config.yaml"
        target.write_text("a: 1\n", encoding="utf-8")
        target.chmod(0o644)
        atomic_files.write_text(target, "a: 2\n", mode=0o600)
        assert _mode(target) == 0o600

    @pytest.mark.parametrize("stage", ["write", "fsync", "replace"])
    def test_a_failure_midway_leaves_the_old_file_and_no_temporary(self, tmp_path, monkeypatch, stage):
        target = tmp_path / "runtime_config.yaml"
        target.write_text("owner_token: keep-me\n", encoding="utf-8")
        target.chmod(0o600)
        before = _identity(target)

        def fail(*_args, **_kwargs):
            raise OSError(errno.EIO, "simulated failure")

        if stage == "write":
            real_fdopen = os.fdopen

            class HalfWriter:
                def __init__(self, handle):
                    self._handle = handle

                def write(self, data):
                    self._handle.write(data[: len(data) // 2])
                    raise OSError(errno.ENOSPC, "disk full")

                def __getattr__(self, name):
                    return getattr(self._handle, name)

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self._handle.close()
                    return False

            monkeypatch.setattr(atomic_files.os, "fdopen", lambda fd, mode: HalfWriter(real_fdopen(fd, mode)))
        elif stage == "fsync":
            monkeypatch.setattr(os, "fsync", fail)
        else:
            monkeypatch.setattr(os, "replace", fail)

        with pytest.raises(OSError):
            atomic_files.write_text(target, "owner_token: lost\n" * 50)

        assert target.read_text(encoding="utf-8") == "owner_token: keep-me\n"
        assert _identity(target) == before
        assert _temporaries(tmp_path) == []

    def test_a_value_that_cannot_be_serialised_touches_nothing(self, tmp_path):
        target = tmp_path / "registry.json"
        target.write_text('{"skills": []}', encoding="utf-8")
        with pytest.raises(TypeError):
            atomic_files.write_json(target, {"bad": object()})
        assert target.read_text(encoding="utf-8") == '{"skills": []}'
        assert _temporaries(tmp_path) == []

    def test_the_config_writer_keeps_the_old_config_when_the_rename_fails(self, tmp_path, monkeypatch):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="kept").write_yaml(str(path))
        original = path.read_bytes()

        def fail(*_args, **_kwargs):
            raise OSError(errno.EIO, "simulated failure")

        monkeypatch.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="new").write_yaml(str(path))
        assert path.read_bytes() == original
        assert RuntimeConfig.from_yaml(str(path)).owner_token == "kept"
        assert _temporaries(tmp_path) == []

    @pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may write any file")
    def test_a_read_only_file_is_refused_as_opening_it_would_be(self, tmp_path):
        target = tmp_path / "runtime_config.yaml"
        target.write_text("a: 1\n", encoding="utf-8")
        target.chmod(0o400)
        try:
            with pytest.raises(PermissionError):
                atomic_files.write_text(target, "a: 2\n")
            assert target.read_text(encoding="utf-8") == "a: 1\n"
            assert _temporaries(tmp_path) == []
        finally:
            target.chmod(0o600)

    def test_links_are_written_through_unless_asked_to_replace_them(self, tmp_path):
        real = tmp_path / "real.yaml"
        real.write_text("a: 1\n", encoding="utf-8")
        link = tmp_path / "link.yaml"
        link.symlink_to(real)
        atomic_files.write_text(link, "a: 2\n")
        assert link.is_symlink() and real.read_text(encoding="utf-8") == "a: 2\n"
        atomic_files.write_text(link, "a: 3\n", follow_links=False)
        assert not link.is_symlink() and link.read_text(encoding="utf-8") == "a: 3\n"
        assert real.read_text(encoding="utf-8") == "a: 2\n"


# ---------------------------------------------------------------------------
# Damaged session files
# ---------------------------------------------------------------------------


def _mock_factory():
    return VaryingMockLLMBackend()


def _set_aside_copies(path: Path) -> list[Path]:
    return sorted(path.parent.glob(path.name + ".corrupt-*"))


def _assert_set_aside(path: Path, content: bytes, caplog) -> None:
    copies = _set_aside_copies(path)
    assert len(copies) == 1
    assert re.fullmatch(re.escape(path.name) + r"\.corrupt-\d+-[0-9a-f]+", copies[0].name)
    assert copies[0].read_bytes() == content                       # never deleted, never changed
    assert any(
        record.levelno == logging.WARNING
        and str(path) in record.getMessage()
        and str(copies[0]) in record.getMessage()
        for record in caplog.records
    )


async def _first_turn(manager: SessionManager) -> tuple[str, object]:
    reply = await manager.handle_message("console", "user", "direct", "Hello there")
    return reply, manager.active_sessions[SESSION_KEY]


class TestDamagedSessionFiles:
    @pytest.mark.parametrize("content", list(DAMAGED.values()), ids=list(DAMAGED))
    def test_a_damaged_engine_state_is_set_aside_and_the_next_message_gets_a_turn(self, tmp_path, caplog, content):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        state_path = Path(config.session_state_path(SESSION_KEY))
        state_path.parent.mkdir(parents=True)
        state_path.write_bytes(content)

        async def run():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                with caplog.at_level(logging.WARNING):
                    opened = await manager.ensure_session("console", "user", "direct")
                fresh = await manager.ensure_session("console", "someone_else", "direct")
                # Opened from defaults: the same starting state as a person with nothing saved.
                assert opened.pipeline.engine.snapshot() == pytest.approx(fresh.pipeline.engine.snapshot(), abs=1e-6)
                assert opened.turn_index == 0
                reply, session = await _first_turn(manager)
                assert session is opened and isinstance(reply, str) and reply and session.turn_index == 1
                second = await manager.handle_message("console", "user", "direct", "And again")
                assert isinstance(second, str) and second and session.turn_index == 2
            finally:
                await manager.shutdown()

        asyncio.run(run())
        _assert_set_aside(state_path, content, caplog)
        # The session saved a whole new state in its place.
        saved = load_engine_state(str(state_path))
        assert isinstance(saved["modulator_snapshot"], dict) and saved["turn_index"] == 2

    @pytest.mark.parametrize("content", list(DAMAGED.values()), ids=list(DAMAGED))
    def test_a_damaged_history_is_set_aside_and_the_next_message_gets_a_turn(self, tmp_path, caplog, content):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        history_path = Path(config.session_history_path(SESSION_KEY))
        history_path.parent.mkdir(parents=True)
        history_path.write_bytes(content)

        async def run():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                with caplog.at_level(logging.WARNING):
                    reply, session = await _first_turn(manager)
                assert isinstance(reply, str) and reply and session.turn_index == 1
                restored = session.pipeline.export_conversation_history()
                assert [item["content"] for item in restored if item["role"] == "user"] == ["Hello there"]
            finally:
                await manager.shutdown()

        asyncio.run(run())
        _assert_set_aside(history_path, content, caplog)
        assert load_conversation_history(str(history_path))[0]["content"] == "Hello there"

    def test_a_damaged_legacy_per_user_state_is_set_aside_too(self, tmp_path, caplog):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        legacy = Path(config.user_state_path("console:user"))
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"")

        async def run():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                with caplog.at_level(logging.WARNING):
                    reply, _session = await _first_turn(manager)
                assert reply
            finally:
                await manager.shutdown()

        asyncio.run(run())
        _assert_set_aside(legacy, b"", caplog)

    def test_a_json_file_that_is_not_an_engine_state_is_set_aside(self, tmp_path, caplog):
        path = tmp_path / "s.json"
        path.write_text('{"turns": 3}', encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            assert load_engine_state(str(path), set_aside_damaged=True) is None
        _assert_set_aside(path, b'{"turns": 3}', caplog)

    def test_intact_files_load_exactly_as_before(self, tmp_path):
        state = tmp_path / "state.json"
        history = tmp_path / "x.history.json"
        save_engine_state(str(state), {"arousal": 0.7}, extra_state={"turn_index": 4})
        save_conversation_history(str(history), [{"role": "user", "content": "hi"}])
        assert load_engine_state(str(state), set_aside_damaged=True) == load_engine_state(str(state))
        assert load_conversation_history(str(history), set_aside_damaged=True) == [{"role": "user", "content": "hi"}]
        assert sorted(os.listdir(tmp_path)) == ["state.json", "x.history.json"]

    def test_without_set_aside_a_damaged_state_still_raises_and_stays_put(self, tmp_path):
        """The research mode's chosen initial snapshot keeps failing loudly instead of starting from defaults."""
        path = tmp_path / "state.json"
        path.write_bytes(b"")
        with pytest.raises(ValueError):
            load_engine_state(str(path))
        assert path.read_bytes() == b"" and _set_aside_copies(path) == []
        # A read-only reader of the history leaves a damaged file where it is.
        history = tmp_path / "h.history.json"
        history.write_bytes(b"{")
        assert load_conversation_history(str(history)) == []
        assert history.exists() and _set_aside_copies(history) == []

    def test_memory_wipe_removes_set_aside_copies_and_leftover_temporaries(self, tmp_path):
        user_dir = tmp_path / "console_user"
        sessions = user_dir / "sessions"
        sessions.mkdir(parents=True)
        for name in ("direct.json", "direct.history.json", "direct.json.corrupt-1700000000",
                     ".direct.json.0a1b2c3d4e5f.tmp"):
            (sessions / name).write_text("x", encoding="utf-8")
        for name in ("engine_state.json", "engine_state.json.corrupt-1700000000"):
            (user_dir / name).write_text("x", encoding="utf-8")
        (user_dir / "openrook.db").write_bytes(b"db")

        assert _purge_hot_session_files(str(user_dir)) == 2
        assert os.listdir(sessions) == []
        assert sorted(os.listdir(user_dir)) == ["openrook.db", "sessions"]


# ---------------------------------------------------------------------------
# The configuration file on start
# ---------------------------------------------------------------------------

DAMAGED_CONFIGS = {
    "empty": "",
    "whitespace_and_comments": "\n   \n# nothing here\n",
    "cut_off": "llm_model: local\nowner_token: [abc\n",
    "zeros": "\x00" * 32,
    "not_settings": "- a\n- list\n",
}


@pytest.fixture
def isolated_web(monkeypatch, tmp_path):
    """Keep interface.api's module globals and the config loader as they were."""
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(tmp_path / "unused.yaml"))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(tmp_path / "unused.yaml"))
    monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
    config_loader.reset_config()
    set_pipeline(None)
    set_session_manager(None)
    yield
    set_session_manager(None)
    set_pipeline(None)
    config_loader.reset_config()


class TestConfigStartRefusal:
    @pytest.mark.parametrize("content", list(DAMAGED_CONFIGS.values()), ids=list(DAMAGED_CONFIGS))
    def test_console_start_refuses_and_names_the_file(self, tmp_path, monkeypatch, content):
        import main as console_main

        path = tmp_path / "runtime_config.yaml"
        path.write_text(content, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["openrook", "--config", str(path)])
        monkeypatch.setattr(console_main, "OpenRookApp", lambda _config: pytest.fail("must not start"))
        with pytest.raises(SystemExit) as caught:
            console_main.main()
        message = str(caught.value.code)
        assert str(path) in message and "openrook-setup" in message and "restore" in message.lower()
        assert path.read_text(encoding="utf-8") == content                # left for the owner to recover

    @pytest.mark.parametrize("content", list(DAMAGED_CONFIGS.values()), ids=list(DAMAGED_CONFIGS))
    def test_web_start_refuses_and_names_the_file(self, tmp_path, monkeypatch, capsys, isolated_web, content):
        import uvicorn

        path = tmp_path / "runtime_config.yaml"
        path.write_text(content, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["openrook-web", "--config", str(path)])
        monkeypatch.setattr(uvicorn, "run", lambda *_a, **_k: pytest.fail("must not serve"))
        with pytest.raises(SystemExit) as caught:
            interface_api.main()
        assert caught.value.code == 2
        assert str(path) in capsys.readouterr().err
        assert path.read_text(encoding="utf-8") == content
        assert not (tmp_path / "data").exists()                           # nothing was set up anew

    def test_the_app_lifespan_refuses_a_damaged_config(self, tmp_path, monkeypatch, isolated_web):
        path = tmp_path / "runtime_config.yaml"
        path.write_text("", encoding="utf-8")
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
        with pytest.raises(ConfigFileDamaged) as caught:
            with TestClient(app):
                pass
        assert str(path) in str(caught.value)

    @pytest.mark.parametrize("content", list(DAMAGED_CONFIGS.values()), ids=list(DAMAGED_CONFIGS))
    def test_terminal_setup_refuses_and_names_the_file(self, tmp_path, monkeypatch, capsys, content):
        path = tmp_path / "runtime_config.yaml"
        path.write_text(content, encoding="utf-8")
        for argv in (["--init-only"], ["--web"], []):
            with pytest.raises(SystemExit) as caught:
                setup_mod.main([*argv, "--config", str(path)])
            assert caught.value.code == 1
            assert str(path) in capsys.readouterr().err
        with pytest.raises(ConfigFileDamaged):
            setup_mod._run_terminal_setup(
                config_path=path, data_dir="data", force=False,
                input_fn=lambda _prompt: pytest.fail("must not ask anything"),
                output_fn=lambda _line: None,
                environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")},
            )
        assert path.read_text(encoding="utf-8") == content
        assert not (tmp_path / "data").exists()

    def test_genesis_reset_refuses_and_names_the_file(self, tmp_path, capsys):
        path = tmp_path / "runtime_config.yaml"
        path.write_text("", encoding="utf-8")
        assert genesis_reset.main(["--config", str(path), "--yes"]) == 1
        assert str(path) in capsys.readouterr().out

    def test_a_missing_config_still_starts(self, tmp_path, monkeypatch, isolated_web):
        import uvicorn

        served: list[tuple] = []
        path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(sys, "argv", ["openrook-web", "--config", str(path)])
        monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: served.append((args, kwargs)))
        interface_api.main()
        assert served and path.is_file()
        assert RuntimeConfig.from_yaml(str(path)).data_dir == str(tmp_path / "data")
        assert load_config_for_start(str(tmp_path / "absent.yaml")) == RuntimeConfig()

    def test_from_yaml_itself_still_reads_an_empty_file_as_defaults(self, tmp_path):
        """The refusal sits on the start path; the per-request reader keeps its behaviour."""
        path = tmp_path / "runtime_config.yaml"
        path.write_text("", encoding="utf-8")
        assert RuntimeConfig.from_yaml(str(path)).owner_token == ""
        with pytest.raises(ConfigFileDamaged):
            load_config_for_start(str(path))


# ---------------------------------------------------------------------------
# Every converted writer, through its real caller
# ---------------------------------------------------------------------------


@pytest.fixture
def served(monkeypatch, tmp_path, isolated_web):
    data_dir = tmp_path / "data"
    config = RuntimeConfig(data_dir=str(data_dir), owner_token=TEST_OWNER_TOKEN)
    path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(path))
    config_loader.reset_config()
    monkeypatch.setattr(interface_api, "create_llm_backend", lambda _config: VaryingMockLLMBackend(response="Hello."))
    return TestClient(app, headers=owner_headers()), path, data_dir


class TestConvertedWriters:
    def test_settings_save_writes_the_config_and_admin_state_crash_safely(self, served, written, tmp_path):
        client, path, data_dir = served
        response = client.post("/admin/config", json={"tools_enabled": False, "setup_completed": True})
        assert response.status_code == 200, response.text
        admin_state = data_dir / "admin_state.json"
        assert str(path.resolve()) in written and str(admin_state.resolve()) in written
        assert RuntimeConfig.from_yaml(str(path)).tools_enabled is False
        assert _mode(path) == 0o600 and _mode(admin_state) == 0o600
        assert json.loads(admin_state.read_text(encoding="utf-8"))["setup_completed"] is True
        assert _temporaries(tmp_path) == [] and _temporaries(data_dir) == []

    def test_token_rotation_writes_the_config_crash_safely(self, served, written):
        client, path, _data_dir = served
        response = client.post("/admin/owner-token/rotate")
        assert response.status_code == 200, response.text
        assert str(path.resolve()) in written
        saved = RuntimeConfig.from_yaml(str(path)).owner_token
        assert saved and saved != TEST_OWNER_TOKEN and _mode(path) == 0o600

    def test_people_list_save_writes_the_config_crash_safely(self, served, written, tmp_path):
        client, path, _data_dir = served
        response = client.post("/admin/owner/accounts", json={"account": "web:browser-1"})
        assert response.status_code == 200, response.text
        assert str(path.resolve()) in written
        assert RuntimeConfig.from_yaml(str(path)).owner_accounts == ["web:browser-1"]

        # The console pins the owner's key into the same file the same way.
        written.clear()
        console_path = tmp_path / "console.yaml"
        RuntimeConfig(data_dir=str(tmp_path / "data"), owner_only=True).write_yaml(str(console_path))
        written.clear()
        config = RuntimeConfig.from_yaml(str(console_path))
        assert pin_console_owner_key(config) == "console:user"
        assert written == [str(console_path.resolve())]
        assert RuntimeConfig.from_yaml(str(console_path)).owner_key == "console:user"

    def test_identity_save_writes_the_soul_crash_safely(self, served, written, tmp_path):
        client, _path, _data_dir = served
        body = {"name": "Wren", "identity": "Wren is a test character.", "voice": "plain",
                "core_values": {"honesty": 0.8}, "initial_traits": {"curiosity": 0.7}}
        response = client.post("/admin/soul", json=body)
        assert response.status_code == 200, response.text
        soul = tmp_path / "identity" / "soul.yaml"
        assert str(soul.resolve()) in written
        assert yaml.safe_load(soul.read_text(encoding="utf-8"))["soul"]["name"] == "Wren"
        assert _temporaries(soul.parent) == []

    def test_terminal_setup_writes_config_soul_and_admin_state_crash_safely(self, tmp_path, written):
        path = tmp_path / "runtime_config.yaml"
        identity = tmp_path / "identity"
        setup_mod._run_terminal_setup(
            config_path=path, data_dir="data", force=False,
            input_fn=_answers(), output_fn=lambda _line: None,
            environ={"OPENROOK_CONFIG_DIR": str(identity)},
        )
        soul = identity / "soul.yaml"
        admin_state = tmp_path / "data" / "admin_state.json"
        assert {str(path.resolve()), str(soul.resolve()), str(admin_state.resolve())} <= set(written)
        assert "name: Jarvis" in soul.read_text(encoding="utf-8")
        assert json.loads(admin_state.read_text(encoding="utf-8"))["setup_completed"] is True
        assert _mode(path) == 0o600 and _mode(admin_state) == 0o600

    def test_terminal_setup_puts_the_previous_config_back_crash_safely_when_it_fails(
        self, tmp_path, monkeypatch, written,
    ):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="kept").write_yaml(str(path))
        previous = path.read_bytes()
        written.clear()

        def fail(_config):
            raise OSError(errno.EIO, "simulated failure")

        monkeypatch.setattr(setup_mod, "_mark_setup_complete", fail)
        with pytest.raises(OSError):
            setup_mod._run_terminal_setup(
                config_path=path, data_dir="data", force=False,
                input_fn=_answers(), output_fn=lambda _line: None,
                environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")},
            )
        assert written.count(str(path.resolve())) == 2                      # the save, then the put-back
        assert path.read_bytes() == previous and _mode(path) == 0o600

    def test_skill_import_and_enable_write_the_registry_crash_safely(self, tmp_path, written):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        text = "---\nname: tidy-notes\ndescription: Keep notes tidy.\n---\n\nSort notes by date.\n"
        skill_id = import_skill(config, skill_markdown=text)["id"]
        registry = tmp_path / "data" / "skills" / "registry.json"
        skill_file = tmp_path / "data" / "skills" / skill_id / "SKILL.md"
        assert str(registry.resolve()) in written and str(skill_file.resolve()) in written
        written.clear()
        set_skill_enabled(config, skill_id, True)
        assert written == [str(registry.resolve())]
        assert [item["id"] for item in list_skills(config)["skills"]] == [skill_id]
        assert registry.read_text(encoding="utf-8").endswith("\n")

    def test_a_damaged_skill_registry_is_set_aside(self, tmp_path, caplog):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        registry = tmp_path / "data" / "skills" / "registry.json"
        registry.parent.mkdir(parents=True)
        registry.write_bytes(b"")
        with caplog.at_level(logging.WARNING):
            assert list_skills(config)["skills"] == []
        _assert_set_aside(registry, b"", caplog)

    def test_archive_and_restore_write_the_manifest_and_soul_crash_safely(self, tmp_path, monkeypatch, written):
        data = tmp_path / "data"
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"first")
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "First"}}), encoding="utf-8")
        replaced: list[tuple[str, str]] = []
        real_replace_file = atomic_files.replace_file
        monkeypatch.setattr(
            atomic_files, "replace_file",
            lambda staged, target: (replaced.append((os.fspath(staged), os.fspath(target))),
                                    real_replace_file(staged, target))[1],
        )

        manifest = character_archive.archive_current(str(data), soul_file=soul, reason="test")
        folder = data / "archives" / manifest["id"]
        assert written.count(str((folder / "manifest.json").resolve())) == 2   # started, then complete
        soul.write_text(yaml.safe_dump({"soul": {"name": "Second"}}), encoding="utf-8")
        (data / "shared").mkdir()
        (data / "shared" / "life_history.db").write_bytes(b"second")

        character_archive.restore_archive(str(data), manifest["id"], soul_file_in_use=soul, soul_write_path=soul)
        assert replaced and replaced[-1][1] == str(soul)
        assert yaml.safe_load(soul.read_text(encoding="utf-8"))["soul"]["name"] == "First"
        assert json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["restored_at"]

    def test_session_files_are_written_crash_safely(self, tmp_path, written):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))

        async def run():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                await manager.handle_message("console", "user", "direct", "remember the blue notebook")
            finally:
                await manager.shutdown()

        asyncio.run(run())
        state = Path(config.session_state_path(SESSION_KEY)).resolve()
        history = Path(config.session_history_path(SESSION_KEY)).resolve()
        assert str(state) in written and str(history) in written
        assert load_conversation_history(str(history))[0]["content"] == "remember the blue notebook"
        assert _temporaries(state.parent) == []


def _answers():
    answers = iter([
        "",        # data directory
        "2",       # vLLM
        "",        # base URL
        "",        # API key
        "local-test-model",
        "n",       # live check
        "n",       # Telegram
        "n",       # tools
        "Jarvis",  # identity name
        "2",       # operator
        "",        # keep its spontaneity, starting interests and opinions
    ])
    return lambda _prompt: next(answers)


# ---------------------------------------------------------------------------
# Fixes after the independent review
# ---------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]


def _python(code: str, *, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter, as a console script would start."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("OPENROOK_")}
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), environment.get("PYTHONPATH", "")]))
    environment.update(env or {})
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=cwd, env=environment, capture_output=True, text=True, timeout=300,
    )


class TestConfigReadAtStart:
    def test_a_damaged_config_in_the_working_folder_reaches_the_refusal_not_the_import(self, tmp_path):
        (tmp_path / "runtime_config.yaml").write_text("llm_model: local\nowner_token: [abc\n", encoding="utf-8")
        good = tmp_path / "elsewhere" / "runtime_config.yaml"
        good.parent.mkdir()
        RuntimeConfig(data_dir=str(tmp_path / "elsewhere" / "data")).write_yaml(str(good))
        result = _python(
            f"""
            import sys
            import uvicorn
            served = []
            uvicorn.run = lambda *args, **kwargs: served.append(args)
            import interface.api as api
            from fastapi.testclient import TestClient
            from runtime.config import ConfigFileDamaged
            try:
                with TestClient(api.app):
                    print("STARTED")
            except ConfigFileDamaged as exc:
                print("REFUSED", exc.path)
            sys.argv = ["openrook-web", "--config", {str(good)!r}]
            api.main()
            print("SERVED" if served else "NOT SERVED")
            """,
            cwd=tmp_path,
            env={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")},
        )
        assert result.returncode == 0, result.stderr[-3000:]
        assert "REFUSED runtime_config.yaml" in result.stdout and "STARTED" not in result.stdout
        assert "SERVED" in result.stdout.split() and "NOT SERVED" not in result.stdout

    def test_cors_origins_are_taken_from_the_config_the_app_started_with(self, tmp_path, monkeypatch, isolated_web):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(data_dir=str(tmp_path / "data"), cors_origins=["https://allowed.example"]).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
        monkeypatch.setattr(interface_api, "create_llm_backend", lambda _config: VaryingMockLLMBackend(response="Hello."))
        with TestClient(app) as client:
            allowed = client.get("/v1/health", headers={"Origin": "https://allowed.example"})
            other = client.get("/v1/health", headers={"Origin": "https://other.example"})
        assert allowed.headers.get("access-control-allow-origin") == "https://allowed.example"
        assert other.headers.get("access-control-allow-origin") is None

    def test_the_config_is_read_as_utf8_whatever_the_locale(self, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        path.write_text("llm_model: modèle\n", encoding="utf-8")
        result = _python(
            """
            import locale, sys
            if sys.flags.utf8_mode or locale.getencoding().lower().replace("-", "") == "utf8":
                print("SKIP")
                raise SystemExit(0)
            from runtime.config import load_config_for_start
            print("OK" if load_config_for_start(sys.argv[1]).llm_model == "mod\\u00e8le" else "WRONG")
            """.replace("sys.argv[1]", repr(str(path))),
            cwd=tmp_path,
            env={"LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
        )
        if result.stdout.strip() == "SKIP":
            pytest.skip("this interpreter reads files as UTF-8 under every locale")
        assert result.returncode == 0, result.stderr[-3000:]
        assert result.stdout.strip() == "OK"

    def test_uninstall_refuses_a_damaged_config_and_removes_nothing(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        kept = tmp_path / "data" / "shared" / "life_history.db"
        kept.parent.mkdir(parents=True)
        kept.write_bytes(b"a life")
        config = tmp_path / "custom" / "openrook.yaml"
        config.parent.mkdir()
        config.write_text("# OpenRook settings\n", encoding="utf-8")   # cut off after its header comment
        with pytest.raises(SystemExit) as caught:
            uninstall.main(["--config", str(config), "--yes"])
        assert caught.value.code not in (0, None)
        assert str(config) in capsys.readouterr().err
        assert kept.read_bytes() == b"a life" and config.read_text(encoding="utf-8") == "# OpenRook settings\n"


class TestStateWithoutItsHistory:
    def test_a_damaged_state_takes_its_history_aside_and_no_legacy_state_is_loaded(self, tmp_path, caplog):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        state_path = Path(config.session_state_path(SESSION_KEY))
        history_path = Path(config.session_history_path(SESSION_KEY))
        legacy_path = Path(config.user_state_path("console:user"))

        async def talk():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                await manager.handle_message("console", "user", "direct", "remember the blue notebook")
            finally:
                await manager.shutdown()

        asyncio.run(talk())
        saved = load_engine_state(str(state_path))
        history_bytes = history_path.read_bytes()
        assert load_conversation_history(str(history_path))
        save_engine_state(str(legacy_path), saved["modulator_snapshot"], extra_state={"turn_index": 7})
        legacy_bytes = legacy_path.read_bytes()
        state_path.write_bytes(b'{"modulator_snapshot": {"arousal"')

        async def reopen():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                with caplog.at_level(logging.WARNING):
                    opened = await manager.ensure_session("console", "user", "direct")
                assert opened.pipeline.export_conversation_history() == []
                assert opened.turn_index == 0
            finally:
                await manager.shutdown()

        asyncio.run(reopen())
        copies = _set_aside_copies(history_path)
        assert len(copies) == 1 and copies[0].read_bytes() == history_bytes
        assert legacy_path.read_bytes() == legacy_bytes                 # left where it was, not loaded


class TestResearchModeAsBefore:
    def test_a_damaged_session_state_fails_the_study_and_stays_put(self, tmp_path):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True)
        state_path = Path(config.session_state_path(SESSION_KEY))
        state_path.parent.mkdir(parents=True)
        state_path.write_bytes(b"")

        async def run():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                with pytest.raises(ValueError):
                    await manager.ensure_session("console", "user", "direct")
            finally:
                await manager.shutdown()

        asyncio.run(run())
        assert state_path.read_bytes() == b"" and _set_aside_copies(state_path) == []

    def test_a_damaged_history_is_left_where_it_is(self, tmp_path):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True)
        history_path = Path(config.session_history_path(SESSION_KEY))
        history_path.parent.mkdir(parents=True)
        history_path.write_bytes(b"{")

        async def run():
            manager = SessionManager(config, backend_factory=_mock_factory)
            try:
                opened = await manager.ensure_session("console", "user", "direct")
                assert opened.pipeline.export_conversation_history() == []
            finally:
                await manager.shutdown()

        asyncio.run(run())
        assert _set_aside_copies(history_path) == []

    def test_a_damaged_skill_registry_fails_and_stays_put(self, tmp_path):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True)
        registry = tmp_path / "data" / "skills" / "registry.json"
        registry.parent.mkdir(parents=True)
        registry.write_bytes(b"{")
        with pytest.raises(SkillError):
            list_skills(config)
        assert registry.read_bytes() == b"{" and _set_aside_copies(registry) == []


class TestPermissionsAndLinks:
    def test_a_secret_file_is_made_owner_only_even_when_it_was_more_open(self, tmp_path):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        state = tmp_path / "data" / "admin_state.json"
        state.parent.mkdir()
        state.write_text("{}", encoding="utf-8")
        state.chmod(0o644)                                              # written before Round H2
        _write_admin_state(config, setup_completed=True)
        assert _mode(state) == 0o600

    def test_the_config_put_back_after_a_failed_setup_is_owner_only(self, tmp_path, monkeypatch):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="kept").write_yaml(str(path))
        path.chmod(0o644)                                               # opened up by hand
        previous = path.read_bytes()

        def fail(*_args, **_kwargs):
            raise OSError(errno.EIO, "simulated failure")

        monkeypatch.setattr(RuntimeConfig, "write_yaml", fail)
        with pytest.raises(OSError):
            setup_mod._run_terminal_setup(
                config_path=path, data_dir="data", force=False,
                input_fn=_answers(), output_fn=lambda _line: None,
                environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")},
            )
        assert path.read_bytes() == previous and _mode(path) == 0o600

    @pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may write any file")
    def test_a_link_a_session_writer_replaces_is_never_followed(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        read_only = outside / "read_only.json"
        read_only.write_text("{}", encoding="utf-8")
        read_only.chmod(0o444)
        wide_open = outside / "wide_open.json"
        wide_open.write_text("{}", encoding="utf-8")
        wide_open.chmod(0o666)
        sessions = tmp_path / "data" / "console_user" / "sessions"
        sessions.mkdir(parents=True)
        state = sessions / "direct.json"
        state.symlink_to(read_only)
        history = sessions / "direct.history.json"
        history.symlink_to(wide_open)
        previous = os.umask(0o022)
        try:
            save_engine_state(str(state), {"arousal": 0.5})
            save_conversation_history(str(history), [{"role": "user", "content": "hi"}])
        finally:
            os.umask(previous)
        assert not state.is_symlink() and _mode(state) == 0o644
        assert not history.is_symlink() and _mode(history) == 0o644
        assert read_only.read_text(encoding="utf-8") == "{}" and wide_open.read_text(encoding="utf-8") == "{}"
        assert _mode(read_only) == 0o444 and _mode(wide_open) == 0o666

    def test_admin_state_never_follows_a_link_out_of_the_data_folder(self, tmp_path):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        outside = tmp_path / "elsewhere.json"
        outside.write_text('{"kept": true}', encoding="utf-8")
        link = tmp_path / "data" / "admin_state.json"
        link.parent.mkdir()
        link.symlink_to(outside)
        for write in (lambda: _write_admin_state(config, setup_completed=True),
                      lambda: setup_mod._mark_setup_complete(config)):
            with pytest.raises(OSError) as caught:
                write()
            assert str(link) in str(caught.value) and "data folder" in str(caught.value)
            assert outside.read_text(encoding="utf-8") == '{"kept": true}' and link.is_symlink()
        # A link that stays inside the data folder is written through, as before.
        link.unlink()
        inside = tmp_path / "data" / "state" / "admin.json"
        inside.parent.mkdir()
        inside.write_text("{}", encoding="utf-8")
        link.symlink_to(inside)
        _write_admin_state(config, setup_completed=True)
        assert link.is_symlink() and json.loads(inside.read_text(encoding="utf-8"))["setup_completed"] is True

    def test_restore_refuses_a_staging_file_that_is_a_link(self, tmp_path):
        data, soul, manifest = _archived_character(tmp_path)
        outside = tmp_path / "outside.yaml"
        outside.write_text("untouched\n", encoding="utf-8")
        staged = soul.with_name(soul.name + ".restore.tmp")
        staged.symlink_to(outside)
        with pytest.raises(character_archive.ArchiveError) as caught:
            character_archive.restore_archive(str(data), manifest["id"], soul_file_in_use=soul, soul_write_path=soul)
        assert caught.value.status == 409 and str(staged) in str(caught.value)
        assert outside.read_text(encoding="utf-8") == "untouched\n"
        assert (data / "shared" / "life_history.db").read_bytes() == b"second"
        assert yaml.safe_load(soul.read_text(encoding="utf-8"))["soul"]["name"] == "Second"


def _archived_character(tmp_path: Path) -> tuple[Path, Path, dict]:
    """A character archived as "First" and a second one living now."""
    data = tmp_path / "data"
    (data / "shared").mkdir(parents=True)
    (data / "shared" / "life_history.db").write_bytes(b"first")
    soul = tmp_path / "soul.yaml"
    soul.write_text(yaml.safe_dump({"soul": {"name": "First"}}), encoding="utf-8")
    manifest = character_archive.archive_current(str(data), soul_file=soul, reason="test")
    soul.write_text(yaml.safe_dump({"soul": {"name": "Second"}}), encoding="utf-8")
    (data / "shared").mkdir()
    (data / "shared" / "life_history.db").write_bytes(b"second")
    return data, soul, manifest


DAMAGED_SOULS = {
    "empty": "",
    "comments_only": "# The personality\n",
    "cut_off": "soul:\n  name: [Wren\n",
    "cut_after_its_first_line": "soul:\n",
    "not_a_personality": "- a\n- list\n",
}


class TestDamagedSoulFile:
    @pytest.fixture
    def soul_and_config(self, tmp_path, monkeypatch, isolated_web):
        soul = tmp_path / "identity" / "soul.yaml"
        soul.parent.mkdir()
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(data_dir=str(tmp_path / "data"), llm_model="local", owner_token=TEST_OWNER_TOKEN).write_yaml(
            str(path)
        )
        return soul, path

    @pytest.mark.parametrize("content", list(DAMAGED_SOULS.values()), ids=list(DAMAGED_SOULS))
    def test_every_start_refuses_and_names_the_soul_file(self, soul_and_config, monkeypatch, capsys, content):
        import main as console_main
        import uvicorn

        soul, path = soul_and_config
        soul.write_text(content, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["openrook", "--config", str(path)])
        monkeypatch.setattr(console_main, "OpenRookApp", lambda _config: pytest.fail("must not start"))
        with pytest.raises(SystemExit) as caught:
            console_main.main()
        assert str(soul) in str(caught.value.code) and "restore" in str(caught.value.code).lower()

        monkeypatch.setattr(sys, "argv", ["openrook-web", "--config", str(path)])
        monkeypatch.setattr(uvicorn, "run", lambda *_a, **_k: pytest.fail("must not serve"))
        with pytest.raises(SystemExit) as caught:
            interface_api.main()
        assert caught.value.code == 2 and str(soul) in capsys.readouterr().err

        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
        with pytest.raises(ConfigFileDamaged) as refused:
            with TestClient(app):
                pass
        assert str(soul) in str(refused.value)
        assert soul.read_text(encoding="utf-8") == content            # left for the owner to recover

    @pytest.mark.parametrize("content", list(DAMAGED_SOULS.values()), ids=list(DAMAGED_SOULS))
    def test_it_never_becomes_a_placeholder_personality(self, soul_and_config, content):
        soul, _path = soul_and_config
        soul.write_text(content, encoding="utf-8")
        config_loader.reset_config()
        with pytest.raises(ConfigFileDamaged):
            config_loader.load_config(soul.parent)


class TestUndecodableJson:
    def test_history_route_reads_an_undecodable_history_as_damaged(self, served):
        client, path, _data_dir = served
        config = RuntimeConfig.from_yaml(str(path))
        history = Path(config.session_history_path(interface_api._session_key("u1", "c1", config=config)))
        history.parent.mkdir(parents=True)
        history.write_bytes(b"\xff\xfe\xfa not text")
        response = client.get("/session/history", params={"user_id": "u1", "chat_id": "c1"})
        assert response.status_code == 200 and response.json() == {"history": []}
        assert history.read_bytes() == b"\xff\xfe\xfa not text"           # a reader leaves it where it is

    def test_admin_state_reads_undecodable_bytes_as_damaged(self, served):
        client, path, data_dir = served
        (data_dir).mkdir(exist_ok=True)
        (data_dir / "admin_state.json").write_bytes(b"\xff\xfe\xfa")
        config = RuntimeConfig.from_yaml(str(path))
        assert is_setup_completed(str(data_dir)) is False
        assert interface_api._read_admin_state(config) == {}
        assert client.get("/admin/config").status_code == 200


class TestSetAsideRaces:
    def test_a_file_another_writer_just_replaced_is_never_moved(self, tmp_path, monkeypatch):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        root = skills_root(config)
        registry = root / "registry.json"
        root.mkdir(parents=True)
        registry.write_bytes(b"{")
        good = {"version": 1, "skills": [{"id": "kept", "name": "kept"}]}
        landed = threading.Event()
        writer = threading.Thread(target=lambda: (_write_registry(root, good), landed.set()))
        real_rename = os.rename

        def rename(source, target, *args, **kwargs):
            if os.fspath(source) == str(registry) and not writer.is_alive() and not landed.is_set():
                writer.start()
                landed.wait(2.0)                                       # the other writer lands now, if it can
            return real_rename(source, target, *args, **kwargs)

        monkeypatch.setattr(os, "rename", rename)
        list_skills(config)
        writer.join(10)
        assert json.loads(registry.read_text(encoding="utf-8"))["skills"][0]["id"] == "kept"
        copies = _set_aside_copies(registry)
        assert len(copies) == 1 and copies[0].read_bytes() == b"{"

    def test_two_set_asides_in_the_same_second_keep_both_copies(self, tmp_path, monkeypatch):
        path = tmp_path / "registry.json"
        path.write_bytes(b"first")
        monkeypatch.setattr(atomic_files.time, "time", lambda: 1_700_000_000.0)
        ready = {"a": threading.Event(), "b": threading.Event()}
        go = {"a": threading.Event(), "b": threading.Event()}
        order: list[str] = []
        real_rename = os.rename

        def rename(source, target, *args, **kwargs):
            if os.fspath(source) != str(path):
                return real_rename(source, target, *args, **kwargs)
            caller = "a" if not order else "b"
            order.append(caller)
            ready[caller].set()
            go[caller].wait(10)
            result = real_rename(source, target, *args, **kwargs)
            if caller == "a":
                path.write_bytes(b"second")         # a second damaged file lands right after
            return result

        monkeypatch.setattr(os, "rename", rename)
        first = threading.Thread(target=atomic_files.set_aside, args=(path,))
        second = threading.Thread(target=atomic_files.set_aside, args=(path,))
        first.start()
        assert ready["a"].wait(10)
        second.start()
        ready["b"].wait(1.0)                       # it may be about to rename too, under the same name
        go["a"].set()
        first.join(10)
        go["b"].set()
        second.join(10)
        copies = sorted(tmp_path.glob("registry.json.corrupt-*"))
        assert sorted(copy.read_bytes() for copy in copies) == [b"first", b"second"]
        assert all(re.fullmatch(r"registry\.json\.corrupt-1700000000-[0-9a-f]+", copy.name) for copy in copies)


def _fsynced(events: list[tuple], path: Path, kind: str) -> bool:
    return ("fsync", kind, *_identity(path)) in events


class TestDurableCopies:
    def test_restore_forces_the_copied_files_and_their_folders_to_disk(self, tmp_path, events):
        data, soul, manifest = _archived_character(tmp_path)
        events.clear()
        character_archive.restore_archive(str(data), manifest["id"], soul_file_in_use=soul, soul_write_path=soul)
        restored = data / "shared" / "life_history.db"
        assert restored.read_bytes() == b"first"
        assert _fsynced(events, restored, "file") and _fsynced(events, restored.parent, "folder")
        assert _fsynced(events, data, "folder")

    def test_restore_forces_the_own_folder_to_disk(self, tmp_path, events):
        data = tmp_path / "data"
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"first")
        workspace = tmp_path / "workspace"
        note = workspace / "own" / "notes" / "note.txt"
        note.parent.mkdir(parents=True)
        note.write_text("mine", encoding="utf-8")
        manifest = character_archive.archive_current(str(data), soul_file=None, reason="test", workspace=workspace)
        events.clear()
        character_archive.restore_archive(str(data), manifest["id"], soul_file_in_use=None,
                                          soul_write_path=tmp_path / "soul.yaml", workspace=workspace)
        assert note.read_text(encoding="utf-8") == "mine"
        assert _fsynced(events, note, "file") and _fsynced(events, note.parent, "folder")
        assert _fsynced(events, workspace / "own", "folder") and _fsynced(events, workspace, "folder")

    def test_a_skill_folder_import_forces_its_files_to_disk(self, tmp_path, events):
        source = tmp_path / "source"
        (source / "scripts").mkdir(parents=True)
        (source / "SKILL.md").write_text("---\nname: tidy-notes\ndescription: Keep notes tidy.\n---\n\nSort.\n",
                                         encoding="utf-8")
        (source / "scripts" / "sort.sh").write_text("sort\n", encoding="utf-8")
        config = RuntimeConfig(data_dir=str(tmp_path / "data"))
        skill_id = import_skill(config, source_path=str(source))["id"]
        dest = skills_root(config) / skill_id
        assert _fsynced(events, dest / "SKILL.md", "file") and _fsynced(events, dest / "scripts" / "sort.sh", "file")
        assert _fsynced(events, dest / "scripts", "folder") and _fsynced(events, dest, "folder")
        assert _fsynced(events, skills_root(config), "folder")

    def test_deleting_a_conversation_history_forces_its_folder_to_disk(self, tmp_path, events):
        history = tmp_path / "sessions" / "direct.history.json"
        save_conversation_history(str(history), [{"role": "user", "content": "hi"}])
        events.clear()
        delete_conversation_history(str(history))
        assert not history.exists() and _fsynced(events, history.parent, "folder")


class TestLeftoversAndFolderSyncErrors:
    def test_replace_file_removes_the_staged_file_when_it_fails(self, tmp_path, monkeypatch):
        staged = tmp_path / "soul.yaml.restore.tmp"
        staged.write_text("new\n", encoding="utf-8")
        target = tmp_path / "soul.yaml"
        target.write_text("old\n", encoding="utf-8")

        def fail(*_args, **_kwargs):
            raise OSError(errno.EIO, "simulated failure")

        monkeypatch.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            atomic_files.replace_file(staged, target)
        assert not staged.exists() and target.read_text(encoding="utf-8") == "old\n"

    @pytest.mark.parametrize("failure", [OSError(errno.EIO, "simulated failure"), KeyboardInterrupt()])
    def test_archive_leaves_no_folder_when_it_fails_before_moving(self, tmp_path, monkeypatch, failure):
        data = tmp_path / "data"
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"life")
        soul = tmp_path / "soul.yaml"
        soul.write_text("soul:\n  name: First\n", encoding="utf-8")

        def fail(*_args, **_kwargs):
            raise failure

        monkeypatch.setattr(character_archive, "_write_json", fail)
        with pytest.raises(type(failure)):
            character_archive.archive_current(str(data), soul_file=soul, reason="test")
        assert list(character_archive.archive_root(str(data)).iterdir()) == []
        assert (data / "shared" / "life_history.db").read_bytes() == b"life"

    def test_an_io_error_syncing_the_folder_is_logged_and_raised(self, tmp_path, monkeypatch, caplog):
        real_fsync = os.fsync

        def fsync(descriptor):
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                raise OSError(errno.EIO, "Input/output error")
            return real_fsync(descriptor)

        monkeypatch.setattr(os, "fsync", fsync)
        with caplog.at_level(logging.ERROR), pytest.raises(OSError) as caught:
            atomic_files.write_text(tmp_path / "state.json", "{}")
        assert caught.value.errno == errno.EIO
        assert any(record.levelno == logging.ERROR and str(tmp_path) in record.getMessage()
                   for record in caplog.records)

    def test_too_many_open_files_for_the_folder_sync_is_logged(self, tmp_path, monkeypatch, caplog):
        real_open = os.open

        def open_(path, flags, *args, **kwargs):
            if flags & getattr(os, "O_DIRECTORY", 0) and os.fspath(path) == str(tmp_path):
                raise OSError(errno.EMFILE, "Too many open files")
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", open_)
        with caplog.at_level(logging.WARNING):
            atomic_files.write_text(tmp_path / "state.json", "{}")
        assert (tmp_path / "state.json").read_text(encoding="utf-8") == "{}"
        assert any(record.levelno >= logging.WARNING and str(tmp_path) in record.getMessage()
                   for record in caplog.records)
