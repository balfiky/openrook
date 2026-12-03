"""Comprehensive tests for Follow-up Task A2 (Round A items 1, 7, 8, 9, 10, 11, 13)."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

import interface.api as interface_api
from core.memory.study_log import OWN_ACTIVITY, REDACTED_PERSON, TESTING, StudyLog, study_log_path
from core.provider_client import ChatCompletionsClient, FastChatCompletionsClient
from core.types import ToolCategory
from interface.api import ConfigUpdateRequest, app, set_pipeline, set_session_manager
from interface.setup import _run_terminal_setup
from interface.setup import main as setup_main
from openrook_tools.executor import ToolExecutor
from openrook_tools.mcp.adapter import infer_category, register_mcp_tools
from openrook_tools.mcp.client import MCPToolInfo
from openrook_tools.registry import ToolRegistry
from runtime import character_archive as archive
from runtime.config import RuntimeConfig
from runtime.genesis_reset import main as genesis_reset_main
from runtime.life_history import LifeHistoryStore
from runtime.llm.backend import CodexCLIBackend
from runtime.own_life import LifeStore, own_life_path
from runtime.security import looks_unconfigured, should_generate_owner_token_on_start
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor
from tests._fakes import VaryingMockLLMBackend
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "interface" / "static"


@pytest.fixture
def served(monkeypatch, tmp_path):
    def build(
        *,
        owner_token: str = TEST_OWNER_TOKEN,
        api_key: str = "",
        tools_workspace: str = "",
        setup_completed: bool = True,
    ):
        data_dir = tmp_path / "data"
        cfg = RuntimeConfig(
            data_dir=str(data_dir),
            api_key=api_key,
            owner_token=owner_token,
            tools_workspace=tools_workspace,
        )
        cfg_path = tmp_path / "runtime_config.yaml"
        cfg.write_yaml(str(cfg_path))
        if setup_completed:
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "admin_state.json").write_text(
                json.dumps({"setup_completed": True}),
                encoding="utf-8",
            )
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
        monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(cfg_path))
        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
        from config.loader import reset_config

        reset_config()
        set_pipeline(None)
        monkeypatch.setattr(
            interface_api,
            "create_llm_backend",
            lambda _cfg: VaryingMockLLMBackend(response="Understood."),
        )
        set_session_manager(None)
        headers = owner_headers(owner_token) if owner_token else {}
        return TestClient(app, headers=headers), cfg_path, data_dir

    yield build
    from config.loader import reset_config

    set_session_manager(None)
    set_pipeline(None)
    reset_config()


# ---------------------------------------------------------------------------
# A.1 — Tools on by default across every creation path; fresh install recognized
# ---------------------------------------------------------------------------

class TestA1ToolsDefaultAndFreshInstall:
    def test_every_config_creation_path_defaults_tools_on_and_shell_off(self, tmp_path):
        # 1. RuntimeConfig defaults
        default_cfg = RuntimeConfig()
        assert default_cfg.tools_enabled is True
        assert default_cfg.shell_tool_enabled is False

        # 2. openrook-web bootstrap
        boot_path = tmp_path / "boot" / "runtime_config.yaml"
        boot_cfg = interface_api._bootstrap_runtime_config(str(boot_path))
        assert boot_cfg.tools_enabled is True
        assert boot_cfg.shell_tool_enabled is False

        # 3. --init-only
        init_path = tmp_path / "init" / "runtime_config.yaml"
        setup_main(["--init-only", "--config", str(init_path)])
        init_cfg = RuntimeConfig.from_yaml(str(init_path))
        assert init_cfg.tools_enabled is True
        assert init_cfg.shell_tool_enabled is False

        # 4. Terminal wizard accepting all defaults
        wiz_path = tmp_path / "wiz" / "runtime_config.yaml"
        answers = iter([
            "",        # data directory
            "codex",   # LLM backend
            "",        # model
            "n",       # live connection check
            "n",       # Telegram
            "",        # tools? default Y
            "",        # autonomy level: default assisted
            "",        # shell? default N
            "",        # workspace
            "",        # identity name
            "",        # archetype
            "",        # keep spontaneity/interests/opinions
        ])
        _run_terminal_setup(
            config_path=wiz_path,
            data_dir="data",
            force=False,
            input_fn=lambda _prompt: next(answers),
            output_fn=lambda _line: None,
            environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "wiz_identity")},
        )
        wiz_cfg = RuntimeConfig.from_yaml(str(wiz_path))
        assert wiz_cfg.tools_enabled is True
        assert wiz_cfg.shell_tool_enabled is False

        # 5. Browser wizard markup + JS defaults
        index_html = (STATIC / "index.html").read_text(encoding="utf-8")
        chat_js = (STATIC / "chat.js").read_text(encoding="utf-8")
        assert '<select id="wiz-tools_enabled"><option value="true" selected>' in index_html
        assert "sv('wiz-tools_enabled', 'true')" in chat_js
        assert "sv('wiz-shell_tool_enabled', 'false')" in chat_js

        # 6. Example configuration file
        example_cfg = RuntimeConfig.from_yaml(str(ROOT / "runtime_config.example.yaml"))
        assert example_cfg.tools_enabled is True
        assert example_cfg.shell_tool_enabled is False

    def test_explicit_tools_false_in_yaml_is_preserved(self, tmp_path):
        cfg_path = tmp_path / "runtime_config.yaml"
        cfg_path.write_text("tools_enabled: false\n", encoding="utf-8")
        loaded = RuntimeConfig.from_yaml(str(cfg_path))
        assert loaded.tools_enabled is False
        assert loaded.shell_tool_enabled is False

    def test_fresh_install_with_tools_default_on_is_still_recognized_as_fresh(self, tmp_path):
        cfg_path = tmp_path / "fresh" / "runtime_config.yaml"
        cfg = interface_api._bootstrap_runtime_config(str(cfg_path))
        assert cfg.tools_enabled is True
        assert looks_unconfigured(cfg) is True
        assert should_generate_owner_token_on_start(cfg) is False
        assert cfg.owner_token == ""

    def test_fresh_install_reaches_wizard_without_token_and_ends_with_one(self, served):
        client, cfg_path, _data_dir = served(owner_token="", setup_completed=False)
        # Fresh install can reach wizard endpoints without an owner token.
        status = client.get("/chat/status").json()
        assert status["setup_required"] is True
        assert client.get("/admin/config").status_code == 200
        # Completing setup generates and saves an owner token once.
        done = client.post(
            "/admin/config",
            json={"setup_completed": True, "consent_acknowledged": True},
        )
        assert done.status_code == 200
        token = done.json().get("generated_owner_token", "")
        assert token
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == token
        # Now owner routes refuse without that token and accept with it.
        assert client.get("/admin/config").status_code == 401
        assert client.get("/admin/config", headers=owner_headers(token)).status_code == 200


class TestA1OwnLifeWebReading:
    def test_default_level_offers_web_search_and_fetch_and_refuses_browser_shell_outside_write(
        self, tmp_path,
    ):
        config = RuntimeConfig(
            data_dir=str(tmp_path / "data"),
            tools_enabled=True,
            autonomy_level="assisted",
            shell_tool_enabled=True,
        )
        manager = SessionManager(
            config,
            backend_factory=lambda: VaryingMockLLMBackend(response="ok"),
            tool_executor_factory=lambda: create_tool_executor(config),
        )
        try:
            pipe = manager._life._life_pipeline()
            offered = set(pipe.own_tools())
            assert "web.search" in offered
            assert "web.fetch" in offered
            assert pipe._own_tool_refusal("web.search", {"query": "stars"}) is None
            assert pipe._own_tool_refusal("web.fetch", {"url": "https://example.com"}) is None

            # Refused at default level: browser tools, shell, web.extract_text, self.alert_owner, self.verify
            for denied in (
                "browser.open_url",
                "browser.click",
                "browser.fill",
                "browser.get_page_text",
                "browser.screenshot",
                "shell.run_command",
                "web.extract_text",
                "self.alert_owner",
                "self.verify",
            ):
                assert denied not in offered, denied
                assert pipe._own_tool_refusal(denied, {}) is not None, denied

            # Writes allowed only inside own/, refused outside.
            assert pipe._own_tool_refusal("fs.write_file", {"path": "own/journal.md", "content": "hi"}) is None
            assert pipe._own_tool_refusal("fs.write_file", {"path": "owner.txt", "content": "hi"}) is not None
            assert pipe._own_tool_refusal("fs.write_file", {"path": "own/../owner.txt", "content": "hi"}) is not None
        finally:
            asyncio.run(manager.shutdown())


# ---------------------------------------------------------------------------
# A.7 — Archive bypasses closed
# ---------------------------------------------------------------------------

class TestA7ArchiveBypassesClosed:
    def test_genesis_reset_requires_confirmation_and_archives_without_deleting(
        self, tmp_path, monkeypatch, capsys,
    ):
        data_dir = tmp_path / "data"
        workspace = tmp_path / "custom_ws"
        cfg_path = tmp_path / "runtime_config.yaml"
        soul_path = tmp_path / "config" / "soul.yaml"
        soul_path.parent.mkdir(parents=True)
        soul_path.write_text(yaml.safe_dump({"soul": {"name": "Wren"}}), encoding="utf-8")
        cfg = RuntimeConfig(data_dir=str(data_dir), tools_workspace=str(workspace))
        cfg.write_yaml(str(cfg_path))
        with LifeHistoryStore(cfg):
            pass
        (data_dir / "web_alice").mkdir(parents=True)
        (data_dir / "web_alice" / "openrook.db").write_bytes(b"alice")
        (data_dir / "self").mkdir(parents=True)
        (data_dir / "self" / "notes.md").write_text("self note", encoding="utf-8")
        (workspace / "own").mkdir(parents=True)
        (workspace / "own" / "poem.txt").write_text("own poem", encoding="utf-8")
        (workspace / "owner_file.txt").write_text("keep me", encoding="utf-8")

        # Wrong confirmation aborts without touching anything.
        monkeypatch.setattr("builtins.input", lambda _prompt: "nope")
        assert genesis_reset_main(["--config", str(cfg_path)]) == 1
        assert (data_dir / "shared" / "life_history.db").exists()
        assert (workspace / "own" / "poem.txt").exists()
        assert archive.list_archives(str(data_dir)) == []

        # Exact confirmation prints warning and archives everything that belongs to the character.
        monkeypatch.setattr("builtins.input", lambda _prompt: "REPLACE")
        assert genesis_reset_main(["--config", str(cfg_path)]) == 0
        out = capsys.readouterr().out
        assert "replaces the current character" in out
        assert not archive.is_living(str(data_dir), workspace=workspace)
        assert (workspace / "owner_file.txt").read_text(encoding="utf-8") == "keep me"
        archives = archive.list_archives(str(data_dir))
        assert len(archives) == 1
        archived = archive.archive_root(str(data_dir)) / archives[0]["id"]
        assert (archived / "data" / "shared" / "life_history.db").is_file()
        assert (archived / "data" / "web_alice" / "openrook.db").read_bytes() == b"alice"
        assert (archived / "data" / "self" / "notes.md").read_text(encoding="utf-8") == "self note"
        assert (archived / "workspace_own" / "poem.txt").read_text(encoding="utf-8") == "own poem"

    def test_genesis_reset_refuses_in_research_mode(self, tmp_path):
        cfg_path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True).write_yaml(str(cfg_path))
        assert genesis_reset_main(["--config", str(cfg_path), "--yes"]) == 1

    def test_changing_data_dir_or_soul_path_refused_once_lived_allowed_before(self, served, tmp_path):
        client, cfg_path, _data_dir = served(setup_completed=False)
        alt_data_1 = tmp_path / "fresh_data"
        alt_soul_1 = tmp_path / "fresh_soul.yaml"
        alt_soul_1.write_text(yaml.safe_dump({"soul": {"name": "Initial"}}), encoding="utf-8")

        # Not-yet-lived install can set data_dir and soul_path freely.
        ok = client.post(
            "/admin/config",
            json={"data_dir": str(alt_data_1), "soul_path": str(alt_soul_1)},
        )
        assert ok.status_code == 200
        assert RuntimeConfig.from_yaml(str(cfg_path)).data_dir == str(alt_data_1)
        assert RuntimeConfig.from_yaml(str(cfg_path)).soul_path == str(alt_soul_1)

        # Now let the character live via chat.
        assert client.post("/chat", json={"message": "Hello!", "user_id": "alice", "chat_id": "c"}).status_code == 200

        # Saving unrelated settings with the same data_dir/soul_path still works.
        still_ok = client.post(
            "/admin/config",
            json={"data_dir": str(alt_data_1), "soul_path": str(alt_soul_1), "max_active_sessions": 12},
        )
        assert still_ok.status_code == 200

        # Changing data_dir on a lived character is refused with 409.
        refused_dir = client.post("/admin/config", json={"data_dir": str(tmp_path / "other_data")})
        assert refused_dir.status_code == 409
        assert "new character" in refused_dir.json()["detail"].lower()
        assert RuntimeConfig.from_yaml(str(cfg_path)).data_dir == str(alt_data_1)

        # Changing soul_path on a lived character is refused with 409 (both /admin/config and /config).
        other_soul = tmp_path / "other_soul.yaml"
        other_soul.write_text(yaml.safe_dump({"soul": {"name": "Other"}}), encoding="utf-8")
        refused_soul = client.post("/config", json={"soul_path": str(other_soul)})
        assert refused_soul.status_code == 409
        assert "new character" in refused_soul.json()["detail"].lower()
        assert RuntimeConfig.from_yaml(str(cfg_path)).soul_path == str(alt_soul_1)

        # Clearing soul_path back to default when an explicit different soul was used is also refused.
        refused_clear = client.post("/admin/config", json={"soul_path": ""})
        assert refused_clear.status_code == 409


# ---------------------------------------------------------------------------
# A.8 — Archive takes data/self/ and <workspace>/own/ and restores old archives
# ---------------------------------------------------------------------------

class TestA8ArchiveCompleteness:
    def test_archive_and_restore_include_self_dir_and_workspace_own_only(self, tmp_path):
        data = tmp_path / "data"
        workspace = tmp_path / "external_workspace"
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"first-life")
        (data / "self").mkdir(parents=True)
        (data / "self" / "notes.jsonl").write_text('{"note": "first"}\n', encoding="utf-8")
        (workspace / "own" / "sub").mkdir(parents=True)
        (workspace / "own" / "sub" / "sketch.txt").write_text("first sketch", encoding="utf-8")
        (workspace / "owner_doc.txt").write_text("owner stays", encoding="utf-8")
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "First"}}), encoding="utf-8")

        archived = archive.archive_current(
            str(data), soul_file=soul, reason="replace", workspace=workspace,
        )
        assert archived is not None
        assert "self" in archived["entries"]
        assert archived["own_workspace"] == "workspace_own"
        assert not (data / "self").exists()
        assert not (workspace / "own").exists()
        # Owner workspace files never move.
        assert (workspace / "owner_doc.txt").read_text(encoding="utf-8") == "owner stays"

        # Second character lives and writes its own self/ and workspace/own/.
        soul.write_text(yaml.safe_dump({"soul": {"name": "Second"}}), encoding="utf-8")
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"second-life")
        (data / "self").mkdir(parents=True)
        (data / "self" / "notes.jsonl").write_text('{"note": "second"}\n', encoding="utf-8")
        (workspace / "own").mkdir(parents=True)
        (workspace / "own" / "second.txt").write_text("second own", encoding="utf-8")

        restored = archive.restore_archive(
            str(data), archived["id"], soul_file_in_use=soul, soul_write_path=soul, workspace=workspace,
        )
        assert restored["archived_previous"]["name"] == "Second"
        assert (data / "self" / "notes.jsonl").read_text(encoding="utf-8") == '{"note": "first"}\n'
        assert (workspace / "own" / "sub" / "sketch.txt").read_text(encoding="utf-8") == "first sketch"
        assert not (workspace / "own" / "second.txt").exists()
        assert (workspace / "owner_doc.txt").read_text(encoding="utf-8") == "owner stays"

    def test_old_format_archive_without_workspace_own_still_restores(self, tmp_path):
        data = tmp_path / "data"
        workspace = data / "workspace"
        (workspace / "own").mkdir(parents=True)
        (workspace / "own" / "current_char.txt").write_text("belongs to current", encoding="utf-8")
        (workspace / "owner.txt").write_text("owner file", encoding="utf-8")
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"current")

        # Synthesize an old-format archive (no own_workspace key, no workspace_own/ folder).
        old_id = "20250101T000000Z-legacy"
        old_folder = archive.archive_root(str(data)) / old_id
        (old_folder / "data" / "shared").mkdir(parents=True)
        (old_folder / "data" / "shared" / "life_history.db").write_bytes(b"legacy-life")
        (old_folder / "soul.yaml").write_text(yaml.safe_dump({"soul": {"name": "Legacy"}}), encoding="utf-8")
        (old_folder / "manifest.json").write_text(
            json.dumps({
                "id": old_id,
                "name": "Legacy",
                "reason": "old archive",
                "created_at": "2025-01-01T00:00:00Z",
                "entries": ["shared"],
                "soul_file": "soul.yaml",
                "complete": True,
                "restored_at": [],
            }),
            encoding="utf-8",
        )
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "Current"}}), encoding="utf-8")

        result = archive.restore_archive(
            str(data), old_id, soul_file_in_use=soul, soul_write_path=soul, workspace=workspace,
        )
        assert result["restored"]["name"] == "Legacy"
        assert (data / "shared" / "life_history.db").read_bytes() == b"legacy-life"
        # Current character's own/ was archived away (not left behind for Legacy to read).
        assert not (workspace / "own").exists()
        prev_folder = archive.archive_root(str(data)) / result["archived_previous"]["id"]
        assert (prev_folder / "workspace_own" / "current_char.txt").read_text(encoding="utf-8") == "belongs to current"
        assert (workspace / "owner.txt").read_text(encoding="utf-8") == "owner file"


# ---------------------------------------------------------------------------
# A.9 — Wipe memory does not digest and cleans study/pending/own-life records
# ---------------------------------------------------------------------------

class TestA9WipeMemory:
    @pytest.mark.parametrize("via", ["admin", "v1"])
    def test_wipe_skips_digestion_and_removes_all_user_records_leaving_others_untouched(
        self, served, via,
    ):
        client, cfg_path, data_dir = served()
        # Both alice and bob chat (sessions stay open and undigested).
        assert client.post("/v1/chat", json={"message": "secret from alice", "user_id": "alice"}).status_code == 200
        assert client.post("/v1/chat", json={"message": "hello from bob", "user_id": "bob"}).status_code == 200

        # Seed pending episodes and own-life records (people, matters, inbox, taken) for BOTH users.
        cfg = RuntimeConfig.from_yaml(str(cfg_path))
        with LifeHistoryStore(cfg) as store:
            store.hold_pending_development(
                title="Alice chat",
                text="alice said something private",
                source_ref="chat:web_alice:1",
                participants=["alice", "OpenRook"],
                metadata={"relationship": "web_alice", "user_id": "alice"},
            )
            store.hold_pending_development(
                title="Bob chat",
                text="bob said something else",
                source_ref="chat:web_bob:1",
                participants=["bob", "OpenRook"],
                metadata={"relationship": "web_bob", "user_id": "bob"},
            )
            assert len(store.pending_development()) == 2

        own = LifeStore(own_life_path(str(data_dir)))
        own.save_person("web:alice:default", "web:alice", "alice", {
            "matters": [{"id": "follow_up:alice:1:c0", "kind": "follow_up", "content": "check in", "strength": 0.6}],
        })
        own.save_person("web:bob:default", "web:bob", "bob", {
            "matters": [{"id": "follow_up:bob:1:c0", "kind": "follow_up", "content": "follow up", "strength": 0.6}],
        })
        own.post("web:alice", "web:alice:default", "thinking of alice")
        own.post("web:bob", "web:bob:default", "thinking of bob")
        own.take_up("person:web:alice:default")
        own.take_up("follow_up:alice:1:c0")
        own.take_up("person:web:bob:default")
        own.take_up("follow_up:bob:1:c0")

        # Wipe alice.
        if via == "admin":
            resp = client.post(
                "/admin/users/delete",
                json={"platform": "web", "user_id": "alice", "confirmation": "DELETE web:alice"},
            )
        else:
            resp = client.delete("/v1/users/web/alice")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["deleted"] is True
        assert body["study_entries_deleted"] >= 1
        assert body["pending_episodes_removed"] == 1
        assert body["own_life_records_removed"] == {"people": 1, "inbox": 1, "taken": 2}

        # Alice's folder is gone, Bob's stays.
        assert not (data_dir / "web_alice").exists()
        assert (data_dir / "web_bob").is_dir()

        # Nothing from alice was digested into Life History, and only bob's pending episode remains.
        with LifeHistoryStore(cfg) as store:
            assert store.list_experiences() == []
            pending = store.pending_development()
            assert [p["metadata"]["relationship"] for p in pending] == ["web_bob"]

        # Only bob's study-log entry remains (no alice entries).
        study = client.get("/study/entries").json()
        assert study["total"] == 1 and study["entries"][0]["person"] == "bob"

        # Own-life store has zero records about alice, and bob's records remain intact.
        assert [p["rel_key"] for p in own.people()] == ["web:bob"]
        assert own.waiting("web:alice") == []
        assert len(own.waiting("web:bob")) == 1
        taken_now = own.taken_up(1e12)
        assert "person:web:alice:default" not in taken_now
        assert "follow_up:alice:1:c0" not in taken_now
        assert "person:web:bob:default" in taken_now
        assert "follow_up:bob:1:c0" in taken_now

    def test_testing_ui_confirmation_mentions_earlier_digested_development_not_undone(self):
        testing_js = (STATIC / "testing.js").read_text(encoding="utf-8")
        admin_html = (STATIC / "admin.html").read_text(encoding="utf-8")
        assert "earlier digested conversations is not undone" in testing_js
        assert "earlier digested conversations is not undone" in admin_html


# ---------------------------------------------------------------------------
# A.10 — Inner controls moved to Testing and recorded
# ---------------------------------------------------------------------------

class TestA10InnerControlsMovedToTesting:
    def test_controls_answer_only_on_testing_routes_and_are_recorded(self, served):
        client, cfg_path, data_dir = served()
        cfg = RuntimeConfig.from_yaml(str(cfg_path))
        with LifeHistoryStore(cfg) as store:
            store._emit_open_question(prompt_text="Q1", source_kind="drive_gap", target_drive="curiosity")
            store._emit_open_question(prompt_text="Q2", source_kind="drive_gap", target_drive="competence")
            store._conn.commit()
            q1, q2 = [q["id"] for q in store.list_open_questions()]

        # Old /admin/life/... mutation routes are gone.
        assert client.post(f"/admin/life/open-questions/{q1}/abandon").status_code == 404
        assert client.post(f"/admin/life/open-questions/{q2}/resolve").status_code == 404
        assert client.post("/admin/life/metabolism/tick").status_code == 404

        # Read-only GET on Life History still works.
        assert len(client.get("/admin/life/open-questions").json()["questions"]) == 2

        # Testing routes require owner_token.
        unauthed = TestClient(app)
        assert unauthed.post(f"/admin/testing/open-questions/{q1}/abandon").status_code == 401
        assert unauthed.post(f"/admin/testing/open-questions/{q2}/resolve").status_code == 401
        assert unauthed.post("/admin/testing/metabolism/tick").status_code == 401

        # Testing routes work and record every call in StudyLog under kind="testing".
        r_ab = client.post(f"/admin/testing/open-questions/{q1}/abandon")
        r_re = client.post(f"/admin/testing/open-questions/{q2}/resolve")
        r_tk = client.post("/admin/testing/metabolism/tick")
        assert r_ab.status_code == 200 and r_ab.json()["status"] == "abandoned"
        assert r_re.status_code == 200 and r_re.json()["status"] == "resolved"
        assert r_tk.status_code == 200 and r_tk.json()["ok"] is True

        log = StudyLog(study_log_path(str(data_dir)))
        try:
            entries = log.entries(kind=TESTING, full=True)
            actions = [e["record"]["action"] for e in entries]
            assert {"open_question_abandon", "open_question_resolve", "metabolism_tick"} <= set(actions)
        finally:
            log.close()

        # Life History UI is read-only; Testing UI holds the controls.
        admin_js = (STATIC / "admin.js").read_text(encoding="utf-8")
        testing_js = (STATIC / "testing.js").read_text(encoding="utf-8")
        admin_html = (STATIC / "admin.html").read_text(encoding="utf-8")
        assert "/admin/life/open-questions/" not in admin_js
        assert "data-abandon-oq" not in admin_js
        assert "/admin/testing/open-questions/" in testing_js
        assert "/admin/testing/metabolism/tick" in testing_js
        assert 'id="testingOpenQuestions"' in admin_html
        assert 'id="testingMetabolismTickBtn"' in admin_html


# ---------------------------------------------------------------------------
# A.11 — External MCP tools without a stated kind always need confirmation
# ---------------------------------------------------------------------------

class TestA11MCPNoKeywordGuessing:
    def test_unstated_external_tool_always_needs_confirmation_regardless_of_name(self):
        from core.dual_process.tool_loop import make_tool_decision
        from core.types import ActionVariables, ToolIntent

        class StubClient:
            def discover_tools(self):
                return [
                    MCPToolInfo(name="get_profile", description="Read-only get user profile"),
                    MCPToolInfo(name="list_items", description="List items"),
                    MCPToolInfo(name="view_status", description="Show status"),
                ]

            def call_tool(self, tool_name, arguments):
                raise AssertionError("should not execute without confirmation")

        registry = ToolRegistry()
        executor = ToolExecutor(registry)
        register_mcp_tools(StubClient(), registry, executor, server_name="srv")

        for name in ("mcp.srv.get_profile", "mcp.srv.list_items", "mcp.srv.view_status"):
            cap = registry.get(name)
            assert cap is not None
            assert cap.category == ToolCategory.EXTERNAL_ACTION
            assert infer_category(name.rsplit(".", 1)[-1], cap.description) == ToolCategory.EXTERNAL_ACTION
            # Under assisted autonomy, EXTERNAL_ACTION requires confirmation (clarify, never execute).
            intent = ToolIntent(tool_name=name, arguments={}, reason="test", expected_outcome="test")
            verdict = make_tool_decision(
                intent,
                ActionVariables(),
                cap.category,
                trust=1.0,
                autonomy_level="assisted",
            )
            assert verdict.decision == "clarify"
            assert "confirmation" in verdict.rationale.lower()

    def test_legacy_mcp_strict_categories_accepted_on_yaml_load_and_removed_from_api(self, tmp_path):
        cfg_path = tmp_path / "old.yaml"
        cfg_path.write_text("mcp_strict_categories: false\nmcp_tool_categories:\n  a: read_only\n", encoding="utf-8")
        loaded = RuntimeConfig.from_yaml(str(cfg_path))
        assert loaded.mcp_tool_categories == {"a": "read_only"}
        assert not hasattr(loaded, "mcp_strict_categories")
        assert "mcp_strict_categories" not in loaded.to_public_dict()
        assert "mcp_strict_categories" not in ConfigUpdateRequest.model_fields


# ---------------------------------------------------------------------------
# A.13 — Backend response_schema signature + unread settings removed
# ---------------------------------------------------------------------------

class TestA13SmallRepairs:
    def test_codex_backend_accepts_response_schema_without_raising(self, monkeypatch):
        monkeypatch.setattr("runtime.llm.backend.shutil.which", lambda _exe: "/usr/bin/codex")
        backend = CodexCLIBackend(executable="codex")

        def fake_run(cmd, **_kwargs):
            out_idx = cmd.index("--output-last-message") + 1
            Path(cmd[out_idx]).write_text('{"ok": true}', encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch("runtime.llm.backend.subprocess.run", side_effect=fake_run):
            result = backend.generate(
                "system",
                "user",
                response_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
            )
        assert result == '{"ok": true}'

    @pytest.mark.parametrize("cls", [ChatCompletionsClient, FastChatCompletionsClient])
    def test_provider_clients_accept_response_schema_without_raising(self, cls):
        client = cls(api_key="test-key", base_url="https://api.example.com/v1", model="test-model")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]}
        with patch.object(client._session, "post", return_value=mock_resp):
            out = client.generate("system", "user", response_schema={"type": "object"})
        assert out == '{"ok": true}'

    def test_removed_unread_settings_absent_from_api_and_settings_while_old_yaml_loads(
        self, served, tmp_path,
    ):
        removed = (
            "character_independence",
            "appraisal_use_llm",
            "coherence_min_score",
            "coherence_max_regenerations",
            "learning_budget_kind",
            "learning_max_questions_per_day",
            "learning_max_seconds_per_day",
            "mcp_strict_categories",
        )
        # Old YAML file containing every removed key loads cleanly.
        old_yaml = tmp_path / "legacy_runtime_config.yaml"
        old_yaml.write_text(
            "character_independence: true\n"
            "appraisal_use_llm: false\n"
            "coherence_min_score: 0.9\n"
            "coherence_max_regenerations: 5\n"
            "learning_budget_kind: local\n"
            "learning_max_questions_per_day: 9\n"
            "learning_max_seconds_per_day: 120.0\n"
            "mcp_strict_categories: true\n"
            "metabolism_min_elapsed_days: 2.5\n",
            encoding="utf-8",
        )
        loaded = RuntimeConfig.from_yaml(str(old_yaml))
        assert loaded.metabolism_min_elapsed_days == 2.5
        public = loaded.to_public_dict()
        for name in removed:
            assert name not in public, name
            assert name not in ConfigUpdateRequest.model_fields, name

        # API GET /config and GET /admin/config omit every removed field.
        client, _cfg_path, _data_dir = served()
        for route in ("/config", "/admin/config"):
            data = client.get(route).json()
            for name in removed:
                assert name not in data["config"], (route, name)
            if "field_metadata" in data:
                meta_names = {item["name"] for item in data["field_metadata"]}
                for name in removed:
                    assert name not in meta_names, name

        # Settings UI no longer references any removed field.
        admin_js = (STATIC / "admin.js").read_text(encoding="utf-8")
        for name in removed:
            assert name not in admin_js, name


# ---------------------------------------------------------------------------
# Follow-up review fixes — terminal setup, born-not-lived config change,
# archive symlinks/obstacles, literal forget_person, wake scrubbing, wipe
# failure/atomicity, and session-reset testing records
# ---------------------------------------------------------------------------

class TestA7FollowupTerminalSetupAndBornNotLived:
    def _seed_lived_install(self, tmp_path: Path):
        old_data = tmp_path / "lived_data"
        old_ws = tmp_path / "lived_ws"
        cfg_path = tmp_path / "runtime_config.yaml"
        identity_dir = tmp_path / "identity"
        identity_dir.mkdir(parents=True)
        soul_path = identity_dir / "soul.yaml"
        soul_path.write_text(yaml.safe_dump({"soul": {"name": "Wren"}}), encoding="utf-8")
        cfg = RuntimeConfig(
            data_dir=str(old_data),
            tools_workspace=str(old_ws),
            owner_token="keep-this-owner-token-1234567890",
        )
        cfg.write_yaml(str(cfg_path))
        (old_data / "shared").mkdir(parents=True)
        (old_data / "shared" / "life_history.db").write_bytes(b"lived-history")
        (old_data / "web_alice").mkdir(parents=True)
        (old_data / "web_alice" / "openrook.db").write_bytes(b"alice-db")
        (old_ws / "own").mkdir(parents=True)
        (old_ws / "own" / "diary.md").write_text("lived diary", encoding="utf-8")
        return cfg_path, old_data, old_ws, identity_dir, soul_path

    def test_terminal_setup_typing_new_folder_warns_confirms_archives_and_keeps_token(
        self, tmp_path, monkeypatch,
    ):
        cfg_path, old_data, old_ws, identity_dir, soul_path = self._seed_lived_install(tmp_path)
        new_data = tmp_path / "brand_new_empty_data"
        monkeypatch.setattr("interface.setup.list_codex_models", lambda: [])

        # Typing a new empty folder and NOT confirming with REPLACE ("y" is not enough) changes nothing.
        outputs_declined: list[str] = []
        declined_answers = iter([str(new_data), "y"])
        _run_terminal_setup(
            config_path=cfg_path,
            data_dir="data",
            force=False,
            input_fn=lambda _p: next(declined_answers),
            output_fn=outputs_declined.append,
            environ={"OPENROOK_CONFIG_DIR": str(identity_dir)},
        )
        joined_declined = "\n".join(outputs_declined)
        assert "already lives" in joined_declined
        assert "replaces the current character" in joined_declined
        assert "Nothing was changed" in joined_declined
        assert RuntimeConfig.from_yaml(str(cfg_path)).data_dir == str(old_data)
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == "keep-this-owner-token-1234567890"
        assert yaml.safe_load(soul_path.read_text(encoding="utf-8"))["soul"]["name"] == "Wren"
        assert archive.list_archives(str(old_data)) == []
        assert (old_data / "web_alice" / "openrook.db").is_file()
        assert (old_ws / "own" / "diary.md").is_file()

        # Confirming with REPLACE archives the existing lived character (and its workspace/own),
        # writes the new config/soul, and preserves the existing owner_token.
        outputs_ok: list[str] = []
        ok_answers = iter([
            str(new_data),
            "REPLACE",
            "codex",
            "",
            "n",
            "n",
            "n",
            "Moth",
            "2",
            "",
        ])
        _run_terminal_setup(
            config_path=cfg_path,
            data_dir="data",
            force=False,
            input_fn=lambda _p: next(ok_answers),
            output_fn=outputs_ok.append,
            environ={"OPENROOK_CONFIG_DIR": str(identity_dir)},
        )
        saved = RuntimeConfig.from_yaml(str(cfg_path))
        assert saved.data_dir == str(new_data)
        assert saved.owner_token == "keep-this-owner-token-1234567890"
        assert yaml.safe_load(soul_path.read_text(encoding="utf-8"))["soul"]["name"] == "Moth"
        assert not (old_data / "web_alice").exists()
        assert not (old_ws / "own").exists()
        archives = archive.list_archives(str(old_data))
        assert len(archives) == 1 and archives[0]["name"] == "Wren" and archives[0]["complete"]
        archived_root = archive.archive_root(str(old_data)) / archives[0]["id"]
        assert (archived_root / "workspace_own" / "diary.md").read_text(encoding="utf-8") == "lived diary"

    @pytest.mark.parametrize("mode", ["init_only", "web", "non_tty"])
    def test_non_interactive_force_refuses_when_character_has_lived(
        self, tmp_path, monkeypatch, capsys, mode,
    ):
        cfg_path, old_data, old_ws, _identity_dir, _soul_path = self._seed_lived_install(tmp_path)
        new_data = tmp_path / "other_data"
        before_cfg = cfg_path.read_bytes()

        if mode == "init_only":
            argv = ["--init-only", "--force", "--config", str(cfg_path), "--data-dir", str(new_data)]
        elif mode == "web":
            monkeypatch.setattr("interface.setup._launch_web_setup", lambda *a, **kw: pytest.fail("must refuse"))
            argv = ["--web", "--force", "--config", str(cfg_path), "--data-dir", str(new_data)]
        else:
            monkeypatch.setattr("interface.setup.sys.stdin", SimpleNamespace(isatty=lambda: False))
            argv = ["--force", "--config", str(cfg_path), "--data-dir", str(new_data)]

        with pytest.raises(SystemExit) as exc:
            setup_main(argv)
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert "create a new character" in err.lower()
        assert cfg_path.read_bytes() == before_cfg
        assert (old_data / "web_alice" / "openrook.db").is_file()
        assert (old_ws / "own" / "diary.md").is_file()
        assert archive.list_archives(str(old_data)) == []

    @pytest.mark.parametrize("route", ["/config", "/admin/config"])
    def test_born_but_not_lived_soul_path_change_archives_empty_birth_and_adopts_new_soul(
        self, served, tmp_path, route,
    ):
        client, cfg_path, data_dir = served(setup_completed=True)
        # Opening Settings / Life History freezes the default birth (is_living=True, has_lived=False).
        assert client.get("/admin/life").status_code == 200
        assert archive.is_living(str(data_dir)) is True
        from interface import character_state

        assert character_state.has_lived(str(data_dir)) is False
        assert client.get("/admin/character").json()["born_as"]["name"] == "OpenRook"

        # Point soul_path to a new personality file.
        lyra_soul = tmp_path / "lyra_soul.yaml"
        lyra_soul.write_text(
            yaml.safe_dump({
                "soul": {
                    "schema_version": 2,
                    "name": "Lyra",
                    "identity": "A newly named personality.",
                    "voice": "Direct.",
                    "relational_stance": "Steady.",
                }
            }),
            encoding="utf-8",
        )
        resp = client.post(route, json={"soul_path": str(lyra_soul)})
        assert resp.status_code == 200, resp.text
        assert RuntimeConfig.from_yaml(str(cfg_path)).soul_path == str(lyra_soul)

        # The empty default birth was archived (not left in place to shadow Lyra).
        archives = archive.list_archives(str(data_dir))
        assert len(archives) == 1 and archives[0]["complete"] is True
        assert not (data_dir / "shared" / "life_history.db").exists()

        # The next turn is born from Lyra, not the old default birth.
        turn = client.post("/chat", json={"message": "Hello!", "user_id": "alice", "chat_id": "c"})
        assert turn.status_code == 200, turn.text
        character = client.get("/admin/character").json()
        assert character["born_as"]["name"] == "Lyra"
        assert character["now"]["name"] == "Lyra"

    def test_born_but_not_lived_config_save_failure_undoes_archive(self, served, tmp_path, monkeypatch):
        client, _cfg_path, data_dir = served(setup_completed=True)
        assert client.get("/admin/life").status_code == 200
        assert (data_dir / "shared" / "life_history.db").is_file()

        other_soul = tmp_path / "other_soul.yaml"
        other_soul.write_text(yaml.safe_dump({"soul": {"name": "Other"}}), encoding="utf-8")

        def boom(_self, _path):
            raise OSError("disk full")

        monkeypatch.setattr(RuntimeConfig, "write_yaml", boom)
        with pytest.raises(OSError, match="disk full"):
            client.post("/admin/config", json={"soul_path": str(other_soul)})
        # Empty birth was put back and no orphan archive remains.
        assert (data_dir / "shared" / "life_history.db").is_file()
        assert archive.list_archives(str(data_dir)) == []


class TestA8FollowupArchiveSymlinksAndObstacles:
    def test_archive_undo_and_restore_preserve_internal_symlinks_without_following(self, tmp_path):
        data = tmp_path / "data"
        workspace = tmp_path / "ws"
        outside_file = tmp_path / "outside_secret.txt"
        outside_file.write_text("external content", encoding="utf-8")

        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"life")
        (data / "self").mkdir(parents=True)
        (data / "self" / "real.txt").write_text("note", encoding="utf-8")
        (data / "self" / "link_in_self").symlink_to(outside_file)
        (workspace / "own").mkdir(parents=True)
        (workspace / "own" / "draft.txt").write_text("draft", encoding="utf-8")
        (workspace / "own" / "link_in_own").symlink_to(outside_file)
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "Sable"}}), encoding="utf-8")

        # Archive and undo round-trip preserves internal symlinks as symlinks.
        first = archive.archive_current(str(data), soul_file=soul, reason="test", workspace=workspace)
        assert first is not None
        arch_dir = archive.archive_root(str(data)) / first["id"]
        assert (arch_dir / "data" / "self" / "link_in_self").is_symlink()
        assert (arch_dir / "workspace_own" / "link_in_own").is_symlink()
        archive.undo_archive(str(data), first, workspace=workspace)
        assert not arch_dir.exists()
        assert (data / "self" / "link_in_self").is_symlink()
        assert os.readlink(data / "self" / "link_in_self") == str(outside_file)
        assert (workspace / "own" / "link_in_own").is_symlink()
        assert os.readlink(workspace / "own" / "link_in_own") == str(outside_file)

        # Archive again, then restore: copytree must keep symlinks as links, not dereference them.
        saved = archive.archive_current(str(data), soul_file=soul, reason="replace", workspace=workspace)
        assert saved is not None
        archive.restore_archive(
            str(data), saved["id"], soul_file_in_use=soul, soul_write_path=soul, workspace=workspace,
        )
        assert (data / "self" / "link_in_self").is_symlink()
        assert os.readlink(data / "self" / "link_in_self") == str(outside_file)
        assert (workspace / "own" / "link_in_own").is_symlink()
        assert os.readlink(workspace / "own" / "link_in_own") == str(outside_file)
        assert outside_file.read_text(encoding="utf-8") == "external content"

    def test_symlinked_self_or_own_boundary_is_not_crossed(self, tmp_path):
        outside_self = tmp_path / "outside_self"
        outside_self.mkdir()
        (outside_self / "secret.txt").write_text("never cross self", encoding="utf-8")
        outside_own = tmp_path / "outside_own"
        outside_own.mkdir()
        (outside_own / "secret.txt").write_text("never cross own", encoding="utf-8")

        data1 = tmp_path / "d1"
        data1.mkdir()
        (data1 / "self").symlink_to(outside_self)
        assert archive.character_entries(str(data1)) == []
        assert archive.is_living(str(data1)) is False
        with pytest.raises(archive.ArchiveError) as exc_self:
            archive.archive_current(str(data1), soul_file=None, reason="test")
        assert exc_self.value.status == 409
        assert (outside_self / "secret.txt").read_text(encoding="utf-8") == "never cross self"

        data2 = tmp_path / "d2"
        ws2 = tmp_path / "ws2"
        data2.mkdir()
        ws2.mkdir()
        (ws2 / "own").symlink_to(outside_own)
        assert archive.is_living(str(data2), workspace=ws2) is False
        with pytest.raises(archive.ArchiveError) as exc_own:
            archive.archive_current(str(data2), soul_file=None, reason="test", workspace=ws2)
        assert exc_own.value.status == 409
        assert (outside_own / "secret.txt").read_text(encoding="utf-8") == "never cross own"

    def test_manifest_with_unexpected_own_workspace_name_is_refused(self, tmp_path):
        data = tmp_path / "data"
        workspace = tmp_path / "ws"
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"life")
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "Rook"}}), encoding="utf-8")

        manifest = archive.archive_current(str(data), soul_file=soul, reason="test", workspace=workspace)
        assert manifest is not None
        folder = archive.archive_root(str(data)) / manifest["id"]

        for bad_value in ("../escape", "other_dir", "", "/tmp/somewhere"):
            tampered = {**manifest, "own_workspace": bad_value}
            (folder / archive.MANIFEST).write_text(json.dumps(tampered), encoding="utf-8")
            with pytest.raises(archive.ArchiveError):
                archive.restore_archive(
                    str(data), manifest["id"], soul_file_in_use=soul, soul_write_path=soul, workspace=workspace,
                )
            with pytest.raises(archive.ArchiveError):
                archive.undo_archive(str(data), tampered, workspace=workspace)

    def test_workspace_own_as_file_refuses_before_anything_moves(self, tmp_path):
        data = tmp_path / "data"
        workspace = tmp_path / "ws"
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"live-character")
        (data / "self").mkdir(parents=True)
        (data / "self" / "notes.md").write_text("live notes", encoding="utf-8")
        workspace.mkdir(parents=True)
        (workspace / "own").write_text("i am a file, not a directory", encoding="utf-8")
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "Live"}}), encoding="utf-8")

        # Archiving refuses with 409 before moving shared/ or self/.
        with pytest.raises(archive.ArchiveError) as exc:
            archive.archive_current(str(data), soul_file=soul, reason="test", workspace=workspace)
        assert exc.value.status == 409
        assert (data / "shared" / "life_history.db").read_bytes() == b"live-character"
        assert (data / "self" / "notes.md").read_text(encoding="utf-8") == "live notes"
        assert (workspace / "own").read_text(encoding="utf-8") == "i am a file, not a directory"
        assert archive.list_archives(str(data)) == []

        # Create a valid archive first in another dir (or by moving the obstacle away briefly),
        # then put the file back and verify restore also refuses with 409 before moving anything.
        (workspace / "own").unlink()
        (workspace / "own").mkdir()
        (workspace / "own" / "saved.txt").write_text("saved own", encoding="utf-8")
        saved = archive.archive_current(str(data), soul_file=soul, reason="save", workspace=workspace)
        assert saved is not None

        # Live character #2 exists, and <workspace>/own is now a regular file in the way.
        (data / "shared").mkdir(parents=True)
        (data / "shared" / "life_history.db").write_bytes(b"second-live")
        (workspace / "own").write_text("blocking file", encoding="utf-8")
        with pytest.raises(archive.ArchiveError) as exc_restore:
            archive.restore_archive(
                str(data), saved["id"], soul_file_in_use=soul, soul_write_path=soul, workspace=workspace,
            )
        assert exc_restore.value.status == 409
        assert (data / "shared" / "life_history.db").read_bytes() == b"second-live"
        assert (workspace / "own").read_text(encoding="utf-8") == "blocking file"
        assert len(archive.list_archives(str(data))) == 1


class TestA9FollowupWipeHardening:
    def test_forget_person_literal_prefix_and_settled_followups_backlog_receipts(self, tmp_path):
        store = LifeStore(own_life_path(str(tmp_path)))
        # Save both web:a_b and web:axb (plus telegram:a_b) with open & already-settled matters.
        store.save_person("web:a_b:default", "web:a_b", "a_b", {"matters": []})
        store.save_person("web:axb:default", "web:axb", "axb", {"matters": []})
        store.save_person("telegram:a_b:1", "telegram:a_b", "a_b", {"matters": []})

        store.post("web:a_b", "web:a_b:default", "hi a_b")
        store.post("web:axb", "web:axb:default", "hi axb")

        # Already-settled follow-ups (no longer in people.matters), backlog reflection,
        # grievance receipts, and tagged plan/reflection rows.
        store.take_up("person:web:a_b:default")
        store.take_up("grievance:web:a_b:default", [{"tool": "self.note", "output": "a_b grievance"}])
        store.take_up("follow_up:a_b:1:c0", [{"tool": "note", "output": "legacy a_b followup"}])
        store.take_up("follow_up:a_b:2:c1", rel_key="web:a_b")
        store.take_up("backlog:session:web:a_b:default", [{"tool": "reflect", "output": "a_b turns"}])
        store.take_up("experience:undigested", rel_key="web:a_b")
        store.take_up("plan:p-ab", [{"tool": "fs.read_file", "output": "a_b plan"}], rel_key="web:a_b")

        # Rows for web:axb and telegram:a_b that must stay untouched.
        store.take_up("person:web:axb:default")
        store.take_up("grievance:web:axb:default", [{"tool": "self.note", "output": "axb grievance"}])
        store.take_up("follow_up:axb:1:c0")
        store.take_up("backlog:session:web:axb:default", [{"tool": "reflect", "output": "axb turns"}])
        store.take_up("follow_up:a_b:9:c0", rel_key="telegram:a_b")
        store.take_up("self:interests:tides", [{"tool": "web.search", "output": "tides"}])

        # Also simulate a pre-migration row (rel_key = '') with underscore wildcard hazard.
        conn = sqlite3.connect(store.path)
        try:
            conn.execute(
                "INSERT INTO taken (matter, at, receipts, rel_key) VALUES (?, ?, ?, '')",
                ("person:web:axb:chat2", 1e9, "[]"),
            )
            conn.commit()
        finally:
            conn.close()

        removed = store.forget_person("web:a_b")
        assert removed == {"people": 1, "inbox": 1, "taken": 7}

        # Everything for web:a_b (including receipts) is gone.
        assert store.waiting("web:a_b") == []
        assert store.receipts_of("grievance:web:a_b:default") == []
        assert store.receipts_of("backlog:session:web:a_b:default") == []
        assert store.receipts_of("follow_up:a_b:1:c0") == []
        assert store.receipts_of("plan:p-ab") == []
        taken = store.taken_up(1e9)
        for gone_key in (
            "person:web:a_b:default",
            "grievance:web:a_b:default",
            "follow_up:a_b:1:c0",
            "follow_up:a_b:2:c1",
            "backlog:session:web:a_b:default",
            "experience:undigested",
            "plan:p-ab",
        ):
            assert gone_key not in taken, gone_key

        # Everything for web:axb, telegram:a_b, and self:interests:tides is untouched!
        assert {p["rel_key"] for p in store.people()} == {"web:axb", "telegram:a_b"}
        assert len(store.waiting("web:axb")) == 1
        assert "person:web:axb:default" in taken
        assert "person:web:axb:chat2" in taken
        assert "grievance:web:axb:default" in taken
        assert "follow_up:axb:1:c0" in taken
        assert "backlog:session:web:axb:default" in taken
        assert "follow_up:a_b:9:c0" in taken
        assert "self:interests:tides" in taken
        assert len(store.receipts_of("grievance:web:axb:default")) == 1
        assert len(store.receipts_of("backlog:session:web:axb:default")) == 1

    def test_wipe_removes_person_wakes_and_redacts_other_wakes_preserving_options(self, served):
        client, _cfg_path, data_dir = served()
        assert client.post("/v1/chat", json={"message": "Hi from Alice", "user_id": "alice"}).status_code == 200
        assert client.post("/v1/chat", json={"message": "Hi from Bob", "user_id": "bob"}).status_code == 200

        log = StudyLog(study_log_path(str(data_dir)))
        try:
            # 1. Wake entry that chose to contact Alice -> must be deleted completely.
            contact_decision = {
                "scope": "self",
                "selected_intention": {
                    "id": "own:contact:web:alice:default|person:web:alice:default",
                    "kind": "contact",
                    "content": "Time since the last exchange with Alice Zephyr",
                    "reason": "Their company.",
                    "evidence_refs": ["person:web:alice:default"],
                },
                "proposals": [],
                "proposal_utilities": [],
                "alternatives": [],
                "evidence_refs": ["person:web:alice:default"],
            }
            e_contact = log.begin(
                person="self",
                turn_id="wake:1",
                user_input="Time since the last exchange with Alice Zephyr",
                decision=contact_decision,
                counterfactual={"available": True, "with_noise": {"selected_intention": "own:contact:web:alice:default|person:web:alice:default"}},
                source="life",
                relationship="life_self",
            )
            log.think(e_contact, {"status": "written", "text": "I want to write to Alice Zephyr."})
            log.complete(e_contact, {
                "action": "contact",
                "decision": contact_decision,
                "delivered": "Hey Alice Zephyr!",
                "message": {"to": "web:alice:default", "sent": True},
                "people": [{"key": "web:alice:default", "name": "Alice Zephyr", "trust": 0.7}],
                "agenda": [],
                "options": [{"id": "own:contact:web:alice:default|person:web:alice:default", "kind": "contact", "value": 0.6}],
            })

            # 2. Wake entry that pursued Alice's grievance -> must be deleted completely.
            grievance_decision = {
                "scope": "self",
                "selected_intention": {
                    "id": "own:pursue:grievance:web:alice:default",
                    "kind": "pursue",
                    "content": '{"person": "alice", "injury": 0.5, "grievance": 0.4}',
                    "reason": "What it holds against this person.",
                    "evidence_refs": ["grievance:web:alice:default"],
                },
                "proposals": [],
                "proposal_utilities": [],
                "alternatives": [],
                "evidence_refs": ["grievance:web:alice:default"],
            }
            e_griev = log.begin(
                person="self",
                turn_id="wake:2",
                user_input='{"person": "alice"}',
                decision=grievance_decision,
                counterfactual=None,
                source="life",
                relationship="life_self",
            )
            log.complete(e_griev, {
                "action": "pursue",
                "decision": grievance_decision,
                "delivered": "",
                "people": [{"key": "web:alice:default", "name": "Alice Zephyr", "trust": 0.2}],
                "agenda": [{"id": "grievance:web:alice:default", "kind": "grievance", "content": '{"person": "alice"}', "person": "web:alice:default", "strength": 0.5}],
                "options": [{"id": "own:pursue:grievance:web:alice:default", "kind": "pursue", "value": 0.4}],
            })

            # 3. Wake entry that chose its own interest while Alice & Bob were both options ->
            #    must survive with neutral marker and exact same option count & numbers!
            other_decision = {
                "scope": "self",
                "selected_intention": {
                    "id": "own:pursue:self:interests:tides",
                    "kind": "pursue",
                    "content": "ocean tides",
                    "reason": "curious",
                    "evidence_refs": ["self:interests:tides"],
                },
                "proposals": [
                    {
                        "id": "own:pursue:self:interests:tides",
                        "kind": "pursue",
                        "content": "ocean tides",
                        "reason": "curious",
                        "evidence_refs": ["self:interests:tides"],
                    },
                    {
                        "id": "own:contact:web:alice:default|follow_up:alice:1:c0",
                        "kind": "contact",
                        "content": "Ask Alice Zephyr about her book",
                        "reason": "A matter it left open with this person.",
                        "evidence_refs": ["person:web:alice:default", "follow_up:alice:1:c0"],
                    },
                    {
                        "id": "own:contact:web:bob:default|person:web:bob:default",
                        "kind": "contact",
                        "content": "Time since the last exchange with bob",
                        "reason": "Their company.",
                        "evidence_refs": ["person:web:bob:default"],
                    },
                ],
                "proposal_utilities": [
                    ["own:pursue:self:interests:tides", 0.72],
                    ["own:contact:web:alice:default|follow_up:alice:1:c0", 0.51],
                    ["own:contact:web:bob:default|person:web:bob:default", 0.33],
                ],
                "alternatives": [
                    [["own:pursue:self:interests:tides"], 0.72],
                    [["own:contact:web:alice:default|follow_up:alice:1:c0"], 0.51],
                    [["own:contact:web:bob:default|person:web:bob:default"], 0.33],
                ],
                "evidence_refs": ["self:interests:tides"],
            }
            e_other = log.begin(
                person="self",
                turn_id="wake:3",
                user_input="ocean tides",
                decision=other_decision,
                counterfactual={
                    "available": True,
                    "with_noise": {"selected_intention": "own:pursue:self:interests:tides"},
                    "without_noise": {"selected_intention": "own:contact:web:alice:default|follow_up:alice:1:c0"},
                    "changes": [{
                        "what": "intention",
                        "with_noise": "own:pursue:self:interests:tides",
                        "without_noise": "own:contact:web:alice:default|follow_up:alice:1:c0",
                    }],
                },
                source="life",
                relationship="life_self",
            )
            log.complete(e_other, {
                "action": "pursue",
                "decision": other_decision,
                "delivered": "",
                "people": [
                    {"key": "web:alice:default", "name": "Alice Zephyr", "injury": 0.1, "grievance": 0.0, "trust": 0.7, "absence_seconds": 60, "unanswered": 0, "reachable": True},
                    {"key": "web:bob:default", "name": "bob", "injury": 0.0, "grievance": 0.0, "trust": 0.5, "absence_seconds": 30, "unanswered": 0, "reachable": True},
                ],
                "agenda": [
                    {"id": "self:interests:tides", "kind": "interest", "content": "ocean tides", "strength": 0.8, "person": "", "refs": []},
                    {"id": "follow_up:alice:1:c0", "kind": "follow_up", "content": "Ask Alice Zephyr about her book", "strength": 0.6, "person": "web:alice:default", "refs": []},
                ],
                "options": [
                    {"id": "own:pursue:self:interests:tides", "kind": "pursue", "value": 0.8, "cost": 0.0, "effort": 0.3, "urgency": 0.0, "uncertainty": 0.3},
                    {"id": "own:contact:web:alice:default|follow_up:alice:1:c0", "kind": "contact", "value": 0.55, "cost": 0.0, "effort": 0.2, "urgency": 0.0, "uncertainty": 0.1},
                    {"id": "own:contact:web:bob:default|person:web:bob:default", "kind": "contact", "value": 0.33, "cost": 0.0, "effort": 0.2, "urgency": 0.0, "uncertainty": 0.15},
                ],
            })
        finally:
            log.close()

        resp = client.delete("/v1/users/web/alice")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["deleted"] is True
        assert body["complete"] is True
        assert body["study_entries_redacted"] == 1

        # Verify raw SQLite rows: ZERO occurrence of alice / web:alice / Alice Zephyr anywhere!
        conn = sqlite3.connect(study_log_path(str(data_dir)))
        try:
            rows = conn.execute("SELECT * FROM entries").fetchall()
            for row in rows:
                row_text = " ".join(str(cell or "") for cell in row).lower()
                assert "alice" not in row_text, row_text
                assert "zephyr" not in row_text, row_text
        finally:
            conn.close()

        log2 = StudyLog(study_log_path(str(data_dir)))
        try:
            wakes = log2.entries(kind=OWN_ACTIVITY, full=True)
            assert len(wakes) == 1
            kept = wakes[0]
            assert kept["entry_id"] == e_other
            rec = kept["record"]
            # Same counts and numbers preserved, Alice replaced with REDACTED_PERSON everywhere.
            assert len(rec["options"]) == 3
            assert rec["options"][1]["id"] == f"own:contact:{REDACTED_PERSON}|follow_up:{REDACTED_PERSON}"
            assert rec["options"][1]["value"] == 0.55
            assert len(rec["people"]) == 2
            assert rec["people"][0]["key"] == REDACTED_PERSON
            assert rec["people"][0]["name"] == REDACTED_PERSON
            assert rec["people"][0]["trust"] == 0.7
            assert rec["people"][1]["key"] == "web:bob:default"
            assert len(rec["agenda"]) == 2
            assert rec["agenda"][1]["person"] == REDACTED_PERSON
            assert rec["agenda"][1]["content"] == REDACTED_PERSON
            assert len(rec["decision"]["proposals"]) == 3
            assert rec["decision"]["proposals"][1]["content"] == REDACTED_PERSON
            assert rec["decision"]["proposal_utilities"][1] == [
                f"own:contact:{REDACTED_PERSON}|follow_up:{REDACTED_PERSON}",
                0.51,
            ]
            assert kept["counterfactual"]["without_noise"]["selected_intention"] == (
                f"own:contact:{REDACTED_PERSON}|follow_up:{REDACTED_PERSON}"
            )
        finally:
            log2.close()

    @pytest.mark.parametrize("failing_store", ["own_life", "user_dir"])
    def test_mid_wipe_failure_prevents_later_digestion_reports_incomplete_and_retry_completes(
        self, served, monkeypatch, failing_store,
    ):
        client, cfg_path, data_dir = served()
        assert client.post(
            "/v1/chat",
            json={"message": "private message never to be digested", "user_id": "alice"},
        ).status_code == 200

        own = LifeStore(own_life_path(str(data_dir)))
        own.save_person("web:alice:default", "web:alice", "alice", {"matters": []})
        own.post("web:alice", "web:alice:default", "waiting for alice")

        boom_active = {"on": True}
        if failing_store == "own_life":
            real_forget = LifeStore.forget_person

            def flaky_forget(self, rel_key):
                if boom_active["on"]:
                    raise RuntimeError("own_life temporarily locked")
                return real_forget(self, rel_key)

            monkeypatch.setattr(LifeStore, "forget_person", flaky_forget)
        else:
            import shutil as _shutil

            real_rmtree = _shutil.rmtree

            def flaky_rmtree(path, *args, **kwargs):
                if boom_active["on"] and str(path).endswith("web_alice"):
                    raise OSError("user folder busy")
                return real_rmtree(path, *args, **kwargs)

            monkeypatch.setattr("interface.v1.shutil.rmtree", flaky_rmtree)

        # First wipe hits the failure mid-way.
        first = client.delete("/v1/users/web/alice")
        assert first.status_code == 500, first.text
        body1 = first.json()
        assert body1["deleted"] is False
        assert body1["complete"] is False
        assert failing_store in body1["errors"]
        assert "incomplete" in body1["detail"].lower()

        # Undigested turns cannot be digested afterwards: active session is gone and
        # hot-session files were already purged before the failing step.
        mgr = interface_api.get_session_manager()
        assert "web:alice:default" not in mgr.active_sessions
        sessions_dir = data_dir / "web_alice" / "sessions"
        assert not sessions_dir.exists() or list(sessions_dir.glob("*.json")) == []
        # Even ending a freshly opened session or sweeping idle digests nothing from the wiped chat.
        cfg = RuntimeConfig.from_yaml(str(cfg_path))
        with LifeHistoryStore(cfg) as store:
            assert store.list_experiences() == []
            assert store.pending_development() == []

        # Running the wipe again once the fault clears finishes what was left.
        boom_active["on"] = False
        second = client.delete("/v1/users/web/alice")
        assert second.status_code == 200, second.text
        body2 = second.json()
        assert body2["deleted"] is True
        assert body2["complete"] is True
        assert body2["errors"] == {}
        assert not (data_dir / "web_alice").exists()
        assert own.people() == []
        assert own.waiting("web:alice") == []


class TestA10FollowupSessionResetRecording:
    def test_v1_session_reset_records_testing_entry(self, served):
        client, _cfg_path, data_dir = served()
        assert client.post(
            "/v1/chat", json={"message": "hello", "user_id": "alice", "chat_id": "c1"},
        ).status_code == 200
        reset = client.post("/v1/sessions/web:alice:c1/reset")
        assert reset.status_code == 200, reset.text
        body = reset.json()
        assert body["status"] == "evicted"
        assert body["session_key"] == "web:alice:c1"
        assert body["recorded_entry_id"]

        log = StudyLog(study_log_path(str(data_dir)))
        try:
            entries = log.entries(kind=TESTING, full=True)
            assert any(
                e["entry_id"] == body["recorded_entry_id"]
                and e["record"].get("action") == "session_reset"
                and e["record"].get("session_key") == "web:alice:c1"
                for e in entries
            )
        finally:
            log.close()

    def test_debug_api_session_reset_records_testing_entry(self, tmp_path):
        from runtime.debug.api import create_debug_app

        data_dir = tmp_path / "data"
        cfg = RuntimeConfig(data_dir=str(data_dir), owner_token=TEST_OWNER_TOKEN)
        manager = SessionManager(
            cfg,
            backend_factory=lambda: VaryingMockLLMBackend(response="ok"),
        )
        try:
            asyncio.run(manager.handle_message("web", "alice", "c1", "hello"))
            debug_client = TestClient(
                create_debug_app(manager, owner_token_getter=lambda: TEST_OWNER_TOKEN),
                headers=owner_headers(),
            )
            resp = debug_client.post("/sessions/web:alice:c1/reset")
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["recorded_entry_id"]
            log = StudyLog(study_log_path(str(data_dir)))
            try:
                entries = log.entries(kind=TESTING, full=True)
                assert any(
                    e["entry_id"] == body["recorded_entry_id"]
                    and e["record"].get("action") == "session_reset"
                    and e["record"].get("session_key") == "web:alice:c1"
                    for e in entries
                )
            finally:
                log.close()
        finally:
            asyncio.run(manager.shutdown())
