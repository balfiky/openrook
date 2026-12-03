"""Phase 7, interface half: a character is authored once, owner controls leave the chat, mood is the owner's.

Everything writes to temp directories only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

import interface.api as interface_api
from interface import setup as setup_mod
from interface.api import app, set_pipeline, set_session_manager
from runtime import character_archive as archive
from runtime.config import RuntimeConfig
from runtime.sessions.manager import SessionManager
from tests._fakes import VaryingMockLLMBackend
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers
from tests.test_telegram import _make_channel, _make_update

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "interface" / "static"


def _fingerprint(root: Path) -> dict[str, str]:
    """Every file under root (relative path) with a hash of its bytes."""
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def _live_in(data_dir: Path) -> None:
    """Make a character's state: a shared life history, a person's memory and a session."""
    (data_dir / "shared").mkdir(parents=True)
    (data_dir / "shared" / "life_history.db").write_bytes(b"life history of the first character")
    (data_dir / "shared" / "study_log.db").write_bytes(b"study log")
    (data_dir / "web_alice" / "sessions").mkdir(parents=True)
    (data_dir / "web_alice" / "memory.db").write_bytes(b"alice memory")
    (data_dir / "web_alice" / "sessions" / "c.json").write_text('{"turns": 3}', encoding="utf-8")
    # The owner's own folders are not the character's.
    for name in ("workspace", "skills", "backups"):
        (data_dir / name).mkdir()
        (data_dir / name / "keep.txt").write_text(name, encoding="utf-8")
    (data_dir / "admin_state.json").write_text("{}", encoding="utf-8")


# ---------------------------------------------------------------------------
# Archive and restore
# ---------------------------------------------------------------------------

class TestArchive:
    def test_nothing_living_means_nothing_to_archive(self, tmp_path):
        assert archive.is_living(str(tmp_path / "data")) is False
        (tmp_path / "data" / "workspace").mkdir(parents=True)
        assert archive.is_living(str(tmp_path / "data")) is False
        assert archive.archive_current(str(tmp_path / "data"), soul_file=None, reason="x") is None

    def test_round_trip_keeps_every_byte_and_deletes_nothing(self, tmp_path):
        data = tmp_path / "data"
        _live_in(data)
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "First"}}), encoding="utf-8")
        before = _fingerprint(data)

        manifest = archive.archive_current(str(data), soul_file=soul, reason="test")
        assert manifest and manifest["complete"] is True and manifest["name"] == "First"
        assert not archive.is_living(str(data))                       # the data folder is clear for a new one
        folder = data / "archives" / manifest["id"]
        assert (folder / "soul.yaml").read_bytes() == soul.read_bytes()
        assert _fingerprint(folder / "data") == {k: v for k, v in before.items()
                                                 if k.split("/")[0] not in archive.KEPT_IN_PLACE}
        # The owner's folders stayed where they were.
        assert (data / "workspace" / "keep.txt").exists() and (data / "backups" / "keep.txt").exists()

        soul.write_text(yaml.safe_dump({"soul": {"name": "Second"}}), encoding="utf-8")
        (data / "shared").mkdir()
        (data / "shared" / "life_history.db").write_bytes(b"second character")
        result = archive.restore_archive(str(data), manifest["id"], soul_file_in_use=soul, soul_write_path=soul)

        assert result["archived_previous"]["name"] == "Second"        # the one living now was archived first
        assert yaml.safe_load(soul.read_text(encoding="utf-8"))["soul"]["name"] == "First"
        restored = {k: v for k, v in _fingerprint(data).items() if not k.startswith("archives/")}
        assert restored == before
        # Both archives are whole, so nothing was deleted along the way, and the restored one can be restored again.
        names = {item["name"] for item in archive.list_archives(str(data))}
        assert names == {"First", "Second"}
        assert (data / "archives" / manifest["id"] / "data" / "web_alice" / "memory.db").read_bytes() == b"alice memory"
        again = archive.restore_archive(str(data), manifest["id"], soul_file_in_use=soul, soul_write_path=soul)
        assert again["restored"]["restored_at"] and len(again["restored"]["restored_at"]) == 2

    def test_a_failed_move_puts_everything_back(self, tmp_path, monkeypatch):
        data = tmp_path / "data"
        _live_in(data)
        before = _fingerprint(data)
        real_move = archive.shutil.move
        calls = {"n": 0}

        def flaky(src, dst):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk went away")
            return real_move(src, dst)

        monkeypatch.setattr(archive.shutil, "move", flaky)
        with pytest.raises(OSError):
            archive.archive_current(str(data), soul_file=None, reason="test")
        monkeypatch.undo()
        assert _fingerprint(data) == before

    def test_unsafe_or_unknown_ids_are_refused(self, tmp_path):
        data = tmp_path / "data"
        for bad in ("../etc", "a/b", "", ".hidden"):
            with pytest.raises(archive.ArchiveError) as caught:
                archive.restore_archive(str(data), bad, soul_file_in_use=None, soul_write_path=tmp_path / "s.yaml")
            assert caught.value.status == 400
        with pytest.raises(archive.ArchiveError) as caught:
            archive.restore_archive(str(data), "20250101T000000Z-nobody", soul_file_in_use=None,
                                    soul_write_path=tmp_path / "s.yaml")
        assert caught.value.status == 404


# ---------------------------------------------------------------------------
# The web routes
# ---------------------------------------------------------------------------

def _soul_body(name: str, **extra) -> dict:
    return {"name": name, "identity": f"{name} is a test character.", "voice": "plain",
            "core_values": {"honesty": 0.8}, "initial_traits": {"curiosity": 0.7}, **extra}


@pytest.fixture
def served(monkeypatch, tmp_path):
    def build(api_key: str = "", owner_token: str = TEST_OWNER_TOKEN, *, with_owner_header: bool | None = None):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"), api_key=api_key, owner_token=owner_token)
        path = tmp_path / "runtime_config.yaml"
        config.write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
        from config.loader import reset_config
        reset_config()
        set_pipeline(None)
        # Every manager the app builds, also after a character is replaced, answers from the mock.
        monkeypatch.setattr(interface_api, "create_llm_backend", lambda _config: VaryingMockLLMBackend(response="I understand."))
        set_session_manager(None)
        use_header = bool(owner_token and not api_key) if with_owner_header is None else with_owner_header
        headers = owner_headers(owner_token) if (use_header and owner_token) else {}
        return TestClient(app, headers=headers)

    yield build
    from config.loader import reset_config
    set_session_manager(None)
    set_pipeline(None)
    reset_config()


def _living_by_chatting(client, user="alice") -> None:
    assert client.post("/chat", json={"message": "Hello there", "user_id": user, "chat_id": "c"}).status_code == 200


def test_a_character_that_has_not_lived_is_set_up_with_the_ordinary_save(served, tmp_path):
    client = served()
    first = client.get("/admin/character").json()
    assert first["living"] is False and first["now"] is None and first["archive_count"] == 0
    assert client.post("/admin/soul", json=_soul_body("Wren")).status_code == 200
    assert client.get("/admin/character").json()["born_as"]["name"] == "Wren"


def test_a_character_only_born_by_looking_at_settings_is_replaced_by_the_first_save(served, tmp_path):
    """Opening Settings gives the default its birth. A personality saved afterwards must still take effect."""
    client = served()
    assert client.get("/admin/life").status_code == 200                    # this alone births the character
    shown = client.get("/admin/character").json()
    assert shown["living"] is True and shown["lived"] is False
    saved = client.post("/admin/soul", json=_soul_body("Wren"))
    assert saved.status_code == 200, saved.text
    listing = client.get("/admin/character/archives").json()["archives"]
    assert len(listing) == 1 and "never lived" in listing[0]["reason"]
    client.get("/admin/life")                                               # born again, now from what was saved
    after = client.get("/admin/character").json()
    assert after["born_as_source"] == "life_history" and after["born_as"]["name"] == "Wren"


def test_the_living_character_cannot_be_rewritten_by_the_old_save(served, tmp_path):
    client = served()
    assert client.post("/admin/soul", json=_soul_body("Wren")).status_code == 200
    _living_by_chatting(client)
    soul_file = tmp_path / "identity" / "soul.yaml"
    before = soul_file.read_bytes() if soul_file.exists() else b""
    refused = client.post("/admin/soul", json=_soul_body("Someone Else"))
    assert refused.status_code == 409 and "new character" in refused.json()["detail"].lower()
    assert (soul_file.read_bytes() if soul_file.exists() else b"") == before


def test_replace_needs_the_confirmation_and_archives_first(served, tmp_path):
    client = served()
    client.post("/admin/soul", json=_soul_body("Wren"))
    _living_by_chatting(client)
    shown = client.get("/admin/character").json()
    assert shown["living"] is True and shown["name"] == "Wren"
    assert shown["born_as_source"] == "life_history" and shown["now"] is not None
    assert "replaces the current character" in shown["warning"]
    data = tmp_path / "data"
    lived = {k: v for k, v in _fingerprint(data).items() if k.split("/")[0] not in archive.KEPT_IN_PLACE}

    assert client.post("/admin/character/replace", json=_soul_body("Moth")).status_code == 400
    assert client.post("/admin/character/replace",
                       json=_soul_body("Moth", confirmation="nope")).status_code == 400
    assert _fingerprint(data).keys() >= lived.keys()                       # a refused replacement changed nothing

    done = client.post("/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE"))
    assert done.status_code == 200, done.text
    body = done.json()
    old = body["archived_previous"]
    assert old["name"] == "Wren" and body["restart_required"] is False
    assert body["soul"]["name"] == "Moth"
    archived = {k: v for k, v in _fingerprint(data / "archives" / old["id"] / "data").items()}
    # Closing the sessions saves their hot state, so compare what was archived by name, not by byte.
    stable = {n for n in lived if not n.endswith(("-wal", "-shm"))}
    assert stable <= set(archived) and "web_alice/openrook.db" in archived

    # The app keeps working without a restart, on a character that starts blank.
    now = client.get("/admin/character").json()
    assert now["name"] == "Moth" and now["archive_count"] == 1 and now["living"] is False
    assert client.post("/chat", json={"message": "Hi", "user_id": "bob", "chat_id": "c"}).status_code == 200
    assert not (data / "web_alice").exists()


def test_restore_brings_back_the_old_character_and_archives_the_current_one(served, tmp_path):
    client = served()
    client.post("/admin/soul", json=_soul_body("Wren"))
    _living_by_chatting(client)
    old_id = client.post("/admin/character/replace",
                         json=_soul_body("Moth", confirmation="REPLACE")).json()["archived_previous"]["id"]
    _living_by_chatting(client, "bob")

    assert client.post(f"/admin/character/archives/{old_id}/restore", json={}).status_code == 400
    restored = client.post(f"/admin/character/archives/{old_id}/restore", json={"confirmation": "RESTORE"})
    assert restored.status_code == 200, restored.text
    assert restored.json()["archived_previous"]["name"] == "Moth"
    assert (tmp_path / "data" / "web_alice").is_dir() and not (tmp_path / "data" / "web_bob").exists()
    assert client.get("/admin/character").json()["name"] == "Wren"
    listing = client.get("/admin/character/archives").json()["archives"]
    assert {item["name"] for item in listing} == {"Wren", "Moth"}
    again = client.post("/chat", json={"message": "Back again", "user_id": "alice", "chat_id": "c"})
    assert again.status_code == 200, again.text
    missing = client.post("/admin/character/archives/20250101T000000Z-none/restore", json={"confirmation": "RESTORE"})
    assert missing.status_code == 404
    assert client.post("/admin/character/archives/..%2Fx/restore", json={"confirmation": "RESTORE"}).status_code in (400, 404)


NEW_ROUTES = [("get", "/admin/character", None),
              ("get", "/admin/character/archives", None),
              ("post", "/admin/character/replace", {**_soul_body("X"), "confirmation": "REPLACE"}),
              ("post", "/admin/character/archives/20250101T000000Z-x/restore", {"confirmation": "RESTORE"})]


def _call(client, route, token):
    method, path, body = route
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return getattr(client, method)(path, headers=headers, **({"json": body} if body is not None else {}))


def test_every_new_route_is_owner_only(served, tmp_path):
    client = served(api_key="chat-token", owner_token="owner-token")
    for route in NEW_ROUTES:
        assert _call(client, route, None).status_code == 401, route
        assert _call(client, route, "chat-token").status_code == 401, route
    assert _call(client, NEW_ROUTES[0], "owner-token").status_code == 200
    assert _call(client, NEW_ROUTES[1], "owner-token").status_code == 200
    assert not (tmp_path / "data" / "archives").exists()                   # refused calls archived nothing
    # Without an owner token the owner area stays closed, even when a chat token is set.
    client = served(api_key="only-token", owner_token="")
    assert all(_call(client, route, None).status_code == 401 for route in NEW_ROUTES)
    assert all(_call(client, route, "only-token").status_code == 401 for route in NEW_ROUTES)


def test_the_replacement_is_read_only_in_a_research_run(served, monkeypatch, tmp_path):
    client = served()
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True, owner_token=TEST_OWNER_TOKEN)
    monkeypatch.setattr(interface_api, "_load_runtime_config", lambda: config)
    body = {**_soul_body("X"), "confirmation": "REPLACE"}
    assert client.post("/admin/character/replace", json=body).status_code in (409, 403)


# ---------------------------------------------------------------------------
# Terminal setup
# ---------------------------------------------------------------------------

def _terminal(tmp_path, answers, outputs):
    queue = iter(answers)
    return setup_mod._run_terminal_setup(
        config_path=tmp_path / "runtime_config.yaml", data_dir="data", force=False,
        input_fn=lambda prompt: next(queue), output_fn=outputs.append,
        environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")})


def test_terminal_setup_warns_and_declining_changes_nothing(tmp_path):
    RuntimeConfig(data_dir=str(tmp_path / "data")).write_yaml(str(tmp_path / "runtime_config.yaml"))
    _live_in(tmp_path / "data")
    (tmp_path / "identity").mkdir()
    (tmp_path / "identity" / "soul.yaml").write_text(yaml.safe_dump({"soul": {"name": "Wren"}}), encoding="utf-8")
    before = (_fingerprint(tmp_path / "data"), _fingerprint(tmp_path / "identity"),
              (tmp_path / "runtime_config.yaml").read_bytes())
    outputs: list[str] = []

    # Data directory (default), then "no" to replacing; nothing further is asked.
    _terminal(tmp_path, ["", ""], outputs)

    text = "\n".join(outputs)
    assert "A character already lives" in text and "replaces the current character" in text
    assert "Nothing was changed" in text
    after = (_fingerprint(tmp_path / "data"), _fingerprint(tmp_path / "identity"),
             (tmp_path / "runtime_config.yaml").read_bytes())
    assert after == before
    assert not (tmp_path / "data" / "archives").exists()


def test_terminal_setup_accepting_archives_the_old_character_first(tmp_path):
    RuntimeConfig(data_dir=str(tmp_path / "data")).write_yaml(str(tmp_path / "runtime_config.yaml"))
    _live_in(tmp_path / "data")
    (tmp_path / "identity").mkdir()
    (tmp_path / "identity" / "soul.yaml").write_text(yaml.safe_dump({"soul": {"name": "Wren"}}), encoding="utf-8")
    outputs: list[str] = []
    answers = ["", "REPLACE", "2", "", "", "local-test-model", "n", "n", "n", "Moth", "2", ""]
    _terminal(tmp_path, answers, outputs)
    listing = archive.list_archives(str(tmp_path / "data"))
    assert len(listing) == 1 and listing[0]["name"] == "Wren" and listing[0]["complete"]
    assert yaml.safe_load((tmp_path / "identity" / "soul.yaml").read_text(encoding="utf-8"))["soul"]["name"] == "Moth"
    assert not (tmp_path / "data" / "web_alice").exists()
    assert "archived as" in "\n".join(outputs)


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------

def test_telegram_new_and_reset_are_for_the_owner_only():
    async def run():
        with tempfile.TemporaryDirectory() as tmpdir:
            channel, manager, client = _make_channel(tmpdir, owner_chat_id="100")
            try:
                await channel.handle_update(_make_update(update_id=1, user_id=200, chat_id=200, text="hi"))
                key = "telegram:200:200"
                assert key in manager.active_sessions
                for number, command in enumerate(("/new", "/reset"), start=2):
                    await channel.handle_update(_make_update(update_id=number, user_id=200, chat_id=200, text=command))
                    assert "only for the owner" in client.sent_messages[-1]["text"]
                    assert key in manager.active_sessions, command
                # The owner still can.
                await channel.handle_update(_make_update(update_id=9, user_id=100, chat_id=100, text="hello"))
                await channel.handle_update(_make_update(update_id=10, user_id=100, chat_id=100, text="/reset"))
                assert "telegram:100:100" not in manager.active_sessions
            finally:
                await manager.shutdown()

    asyncio.run(run())


def test_telegram_with_no_owner_configured_lets_nobody_reset():
    async def run():
        with tempfile.TemporaryDirectory() as tmpdir:
            channel, manager, client = _make_channel(tmpdir, owner_chat_id="")
            try:
                await channel.handle_update(_make_update(update_id=1, text="hi"))
                await channel.handle_update(_make_update(update_id=2, text="/new"))
                assert "only for the owner" in client.sent_messages[-1]["text"]
            finally:
                await manager.shutdown()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Chat shows no inside, and the buttons are gone from the chat page
# ---------------------------------------------------------------------------

def test_chat_responses_carry_no_mood_for_a_non_owner(served):
    client = served(api_key="chat-token", owner_token="owner-token")
    headers = {"Authorization": "Bearer chat-token"}
    web = client.post("/chat", json={"message": "hi", "user_id": "u", "chat_id": "c"}, headers=headers).json()
    v1 = client.post("/v1/chat", json={"message": "hi", "user_id": "u"}, headers=headers).json()
    assert set(web) == {"response"}
    assert set(v1) == {"response", "session_key", "user_id"}
    for payload in (web, v1, client.get("/v1/health").json()):
        text = json.dumps(payload).lower()
        assert not any(word in text for word in ("energy", "emotion", "valence", "arousal", "modulator", "mood"))
    # Rest changes modelled mood and energy, so a chat token cannot use it.
    assert client.post("/rest", json={"hours": 1}, headers=headers).status_code == 401
    assert client.post("/v1/sessions/rest", json={"hours": 1}, headers=headers).status_code == 401
    # The owner sees it in the Testing area's routes.
    owner = client.get("/v1/sessions", headers={"Authorization": "Bearer owner-token"}).json()
    assert "emotion_label" in owner["sessions"][0] and "energy" in owner["sessions"][0]


def test_the_chat_page_no_longer_has_the_owner_buttons_or_a_mood_indicator():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "chat.js").read_text(encoding="utf-8")
    styles = (STATIC / "chat.css").read_text(encoding="utf-8") + (STATIC / "tokens.css").read_text(encoding="utf-8")
    for needle in ("end-session", "apply-rest", "Rest (1hr)", "End Session", "session-actions", "Danger Zone",
                   "reset-admin-session", "delete-admin-user", 'data-action="save-soul"', "soul-text", "mood"):
        assert needle not in page, needle
    for needle in ("endSession", "applyRest", "'/rest'", "'/session/end'", "resetAdminSession", "deleteAdminUser",
                   "saveSoul", "mood"):
        assert needle not in script, needle
    assert "mood" not in styles.lower()


def test_settings_has_the_character_and_testing_sections_and_no_editable_personality():
    page = (STATIC / "admin.html").read_text(encoding="utf-8")
    admin = (STATIC / "admin.js").read_text(encoding="utf-8")
    for needle in ('id="characterPanel"', 'id="newCharacterBtn"', 'id="archiveList"', 'data-page="testing"',
                   'id="page-testing"', 'id="testingRestBtn"', 'id="testingEndBtn"', 'id="testingResetBtn"',
                   'id="testingWipeBtn"', "/admin/assets/character.js", "/admin/assets/testing.js"):
        assert needle in page, needle
    for needle in ('id="identityForm"', 'id="saveSoulBtn"', 'id="reloadSoulBtn"'):
        assert needle not in page, needle
    assert "saveSoul" not in admin and "renderIdentityForm" not in admin
    for name in ("owner-tools.js", "character.js", "testing.js", "character.css"):
        assert interface_api.admin_asset(name).status_code == 200


def test_the_new_character_flow_in_the_page_warns_before_replacing():
    script = (STATIC / "character.js").read_text(encoding="utf-8")
    chat = (STATIC / "chat.js").read_text(encoding="utf-8")
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "window.confirm(warning" in script and "new_character=1" in script
    assert "/admin/character/replace" in chat and "newCharacterWarning()" in chat and "wizNewCharacterWarning" in page


# ---------------------------------------------------------------------------
# Review fixes: has-lived on real databases, stray items, failing restores, the gate, double submit
# ---------------------------------------------------------------------------

import sqlite3  # noqa: E402
import threading  # noqa: E402

from core.memory.study_log import StudyLog  # noqa: E402
from interface import character_gate, character_state  # noqa: E402


def _born(data: Path) -> None:
    (data / "shared").mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(data / "shared" / "life_history.db")
    connection.execute("CREATE TABLE IF NOT EXISTS experience_events (id INTEGER PRIMARY KEY, timestamp REAL, "
                       "source_type TEXT, source_title TEXT)")
    connection.commit()
    connection.close()


class TestHasLived:
    def test_nothing_then_only_born_then_each_real_sign_of_a_life(self, tmp_path):
        data = tmp_path / "data"
        assert not character_state.has_lived(str(data))
        _born(data)
        log = StudyLog(str(data / "shared" / "study_log.db"))
        assert archive.is_living(str(data)) and not character_state.has_lived(str(data))   # zero rows both
        # An experience taken in.
        connection = sqlite3.connect(data / "shared" / "life_history.db")
        connection.execute("INSERT INTO experience_events (timestamp, source_type, source_title) VALUES (1, 't', 'x')")
        connection.commit()
        connection.close()
        assert character_state.has_lived(str(data))
        connection = sqlite3.connect(data / "shared" / "life_history.db")
        connection.execute("DELETE FROM experience_events")
        connection.commit()
        connection.close()
        assert not character_state.has_lived(str(data))
        # A turn on the study log.
        assert log.begin(person="alice", turn_id="1", user_input="hi", decision={}, counterfactual=None)
        log.close()
        assert character_state.has_lived(str(data))

    def test_another_persons_folder_is_a_life_and_an_unreadable_database_counts_as_one(self, tmp_path):
        data = tmp_path / "data"
        _born(data)
        (data / "web_bob").mkdir()
        (data / "web_bob" / "engine_state.json").write_text("{}", encoding="utf-8")
        assert character_state.has_lived(str(data))
        other = tmp_path / "other"
        _born(other)
        (other / "shared" / "study_log.db").write_bytes(b"not a database at all")
        assert character_state.has_lived(str(other))

    def test_stray_items_are_neither_counted_nor_moved_nor_make_archiving_fail(self, tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        (data / ".DS_Store").write_bytes(b"x")
        (data / "lost+found").mkdir()
        (data / "owner-notes").mkdir()
        (data / "owner-notes" / "a.txt").write_text("mine", encoding="utf-8")
        assert not archive.is_living(str(data)) and not character_state.has_lived(str(data))
        assert archive.archive_current(str(data), soul_file=None, reason="x") is None
        _live_in(data / "real")  # a character beside the strays (real/ is not one; live inside data itself)
        _live_in(data)
        manifest = archive.archive_current(str(data), soul_file=None, reason="x")
        assert manifest and ".DS_Store" not in manifest["entries"] and "lost+found" not in manifest["entries"]
        assert (data / ".DS_Store").exists() and (data / "owner-notes" / "a.txt").read_text(encoding="utf-8") == "mine"

    def test_relative_data_dir_does_not_crash_on_as_uri(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        data = Path("data")
        _born(data)
        log = StudyLog(str(data / "shared" / "study_log.db"))
        assert not character_state.has_lived("data")
        assert log.begin(person="alice", turn_id="1", user_input="hi", decision={}, counterfactual=None)
        log.close()
        assert character_state.has_lived("data")


class TestRestoreIsAllOrNothing:
    def _setup(self, tmp_path):
        data = tmp_path / "data"
        _live_in(data)
        soul = tmp_path / "soul.yaml"
        soul.write_text(yaml.safe_dump({"soul": {"name": "First"}}), encoding="utf-8")
        first = archive.archive_current(str(data), soul_file=soul, reason="t")
        (data / "shared").mkdir()
        (data / "shared" / "life_history.db").write_bytes(b"the second character")
        (data / "web_carol").mkdir()
        (data / "web_carol" / "engine_state.json").write_text("{}", encoding="utf-8")
        soul.write_text(yaml.safe_dump({"soul": {"name": "Second"}}), encoding="utf-8")
        return data, soul, first

    def test_a_copy_that_fails_midway_leaves_the_live_folder_exactly_as_it_was(self, tmp_path, monkeypatch):
        data, soul, first = self._setup(tmp_path)
        live_before = {k: v for k, v in _fingerprint(data).items() if not k.startswith("archives/")}
        soul_before = soul.read_bytes()
        real = archive._copy_entry
        calls = {"n": 0}

        def flaky(source, target):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk full")
            real(source, target)

        monkeypatch.setattr(archive, "_copy_entry", flaky)
        with pytest.raises(OSError):
            archive.restore_archive(str(data), first["id"], soul_file_in_use=soul, soul_write_path=soul)
        monkeypatch.undo()
        assert {k: v for k, v in _fingerprint(data).items() if not k.startswith("archives/")} == live_before
        assert soul.read_bytes() == soul_before
        assert not [p for p in data.iterdir() if p.name.endswith(".tmp")]       # no staging left behind
        assert archive.list_archives(str(data))[0]["complete"] is True and len(archive.list_archives(str(data))) == 1
        again = archive.restore_archive(str(data), first["id"], soul_file_in_use=soul, soul_write_path=soul)
        assert again["restored"]["name"] == "First"                             # still restorable

    def test_a_swap_that_fails_midway_puts_the_current_character_back(self, tmp_path, monkeypatch):
        data, soul, first = self._setup(tmp_path)
        live_before = {k: v for k, v in _fingerprint(data).items() if not k.startswith("archives/")}
        real = archive._rename
        calls = {"n": 0}

        def flaky(source, target):
            calls["n"] += 1
            if calls["n"] == 2:                       # the first entry is placed, the second fails
                raise OSError("rename refused")
            real(source, target)

        monkeypatch.setattr(archive, "_rename", flaky)
        with pytest.raises(OSError):
            archive.restore_archive(str(data), first["id"], soul_file_in_use=soul, soul_write_path=soul)
        monkeypatch.undo()
        assert {k: v for k, v in _fingerprint(data).items() if not k.startswith("archives/")} == live_before
        assert yaml.safe_load(soul.read_text(encoding="utf-8"))["soul"]["name"] == "Second"
        listing = archive.list_archives(str(data))
        assert [item["name"] for item in listing] == ["First"] and listing[0]["complete"]
        assert (data / "archives" / first["id"] / "data" / "web_alice" / "memory.db").exists()

    def test_the_route_says_the_truth_when_a_restore_fails(self, served, tmp_path, monkeypatch):
        client = served()
        client.post("/admin/soul", json=_soul_body("Wren"))
        _living_by_chatting(client)
        old = client.post("/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE")).json()["archived_previous"]
        _living_by_chatting(client, "bob")
        data = tmp_path / "data"
        live_before = {k: v for k, v in _fingerprint(data).items() if not k.startswith("archives/")}

        def boom(*_a, **_k):
            raise OSError("copy refused")

        real_copy = archive._copy_entry
        monkeypatch.setattr(archive, "_copy_entry", boom)
        failed = client.post(f"/admin/character/archives/{old['id']}/restore", json={"confirmation": "RESTORE"})
        monkeypatch.setattr(archive, "_copy_entry", real_copy)
        assert failed.status_code == 500 and "exactly as it was" in failed.json()["detail"]
        assert (data / "web_bob").is_dir() and not (data / "web_alice").exists()
        assert {n for n in live_before if not n.endswith(("-wal", "-shm"))} <= set(_fingerprint(data))  # nothing lost
        assert client.get("/admin/character/archives").json()["archives"][0]["complete"] is True
        assert client.post("/chat", json={"message": "still here", "user_id": "bob", "chat_id": "c"}).status_code == 200


class TestTheGate:
    """One gate, held from before the first file moves until the files are final."""

    @staticmethod
    def _slow_archive(monkeypatch, entered: threading.Event, release: threading.Event):
        real = archive.archive_current

        def slow(*args, **kwargs):
            entered.set()
            assert release.wait(20)
            return real(*args, **kwargs)

        monkeypatch.setattr(archive, "archive_current", slow)

    def test_a_chat_during_a_replace_is_turned_away_and_the_new_character_is_born_from_the_new_soul(
            self, served, tmp_path, monkeypatch):
        with served() as client:
            client.post("/admin/soul", json=_soul_body("Wren"))
            _living_by_chatting(client)
            entered, release = threading.Event(), threading.Event()
            self._slow_archive(monkeypatch, entered, release)
            result = {}
            worker = threading.Thread(target=lambda: result.setdefault("r", client.post(
                "/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE"))))
            worker.start()
            assert entered.wait(20)
            data = tmp_path / "data"
            before = sorted(p.name for p in data.iterdir())
            for call in (lambda: client.post("/chat", json={"message": "hi", "user_id": "dan", "chat_id": "c"}),
                         lambda: client.post("/v1/chat", json={"message": "hi", "user_id": "dan"}),
                         lambda: client.get("/v1/ready"),
                         lambda: client.get("/session/history?user_id=dan&chat_id=c"),
                         lambda: client.get("/admin/life"),
                         lambda: client.get("/study/entries"),
                         lambda: client.get("/admin/character"),
                         lambda: client.post("/admin/soul", json=_soul_body("Sneak"))):
                answer = call()
                assert answer.status_code == 503 and "try again" in answer.json()["detail"].lower()
            assert sorted(p.name for p in data.iterdir()) == before             # no store was created
            assert client.get("/").status_code == 200 and client.get("/v1/health").status_code == 200
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"message": "hi", "user_id": "dan", "chat_id": "c"}))
                assert ws.receive_json()["type"] == "error"
            release.set()
            worker.join(30)
            assert result["r"].status_code == 200, result["r"].text
            assert not character_gate.is_closed()
            assert client.post("/chat", json={"message": "hi", "user_id": "dan", "chat_id": "c"}).status_code == 200
            client.get("/admin/life")
            assert client.get("/admin/character").json()["born_as"]["name"] == "Moth"

    def test_a_second_replace_or_restore_while_one_runs_is_refused(self, served, tmp_path, monkeypatch):
        with served() as client:
            client.post("/admin/soul", json=_soul_body("Wren"))
            _living_by_chatting(client)
            entered, release = threading.Event(), threading.Event()
            self._slow_archive(monkeypatch, entered, release)
            result = {}
            worker = threading.Thread(target=lambda: result.setdefault("r", client.post(
                "/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE"))))
            worker.start()
            assert entered.wait(20)
            again = client.post("/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE"))
            restore = client.post("/admin/character/archives/20250101T000000Z-x/restore", json={"confirmation": "RESTORE"})
            assert again.status_code == 409 and restore.status_code == 409
            release.set()
            worker.join(30)
            assert result["r"].status_code == 200
            assert len(client.get("/admin/character/archives").json()["archives"]) == 1   # one replacement, not two

    def test_a_failed_quiesce_resumes_and_the_app_keeps_working(self, served, tmp_path, monkeypatch):
        client = served()
        client.post("/admin/soul", json=_soul_body("Wren"))
        _living_by_chatting(client)
        manager = interface_api.get_session_manager()

        async def broken():
            raise RuntimeError("a session would not close")

        monkeypatch.setattr(manager, "shutdown", broken)
        data = tmp_path / "data"
        before = _fingerprint(data)
        failed = client.post("/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE"))
        assert failed.status_code == 500 and "nothing was changed" in failed.json()["detail"]
        assert not character_gate.is_closed()
        assert client.get("/admin/character").json()["name"] == "Wren"
        assert client.post("/chat", json={"message": "hello again", "user_id": "alice", "chat_id": "c"}).status_code == 200
        assert not (data / "archives").exists()
        assert {n for n in before if not n.endswith(("-wal", "-shm"))} <= set(_fingerprint(data))

    def test_requests_already_running_are_waited_for_and_a_stuck_one_aborts_before_anything_moves(
            self, served, tmp_path, monkeypatch):
        client = served()
        client.post("/admin/soul", json=_soul_body("Wren"))
        _living_by_chatting(client)
        monkeypatch.setattr(character_gate, "DRAIN_SECONDS", 0.2)
        monkeypatch.setattr(character_gate, "_inflight", 1)          # a request that never finishes
        failed = client.post("/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE"))
        assert failed.status_code == 503 and "nothing was changed" in failed.json()["detail"]
        monkeypatch.setattr(character_gate, "_inflight", 0)
        assert not character_gate.is_closed() and not (tmp_path / "data" / "archives").exists()

    def test_resume_starts_background_work_on_the_startup_condition(self, served, tmp_path, monkeypatch):
        client = served()
        client.post("/admin/soul", json=_soul_body("Wren"))
        _living_by_chatting(client)
        started = []
        monkeypatch.setattr(interface_api, "start_background_work", lambda config: started.append(config.data_dir))
        done = client.post("/admin/character/replace", json=_soul_body("Moth", confirmation="REPLACE"))
        assert done.status_code == 200 and started == [str(tmp_path / "data")]

    def test_startup_and_resume_share_one_condition(self, tmp_path, monkeypatch):
        calls = []

        class Manager:
            def start_background(self):
                calls.append(1)

        monkeypatch.setattr(interface_api, "get_session_manager", lambda: Manager())
        interface_api.start_background_work(RuntimeConfig(data_dir=str(tmp_path / "d")))
        assert calls == []
        interface_api.start_background_work(RuntimeConfig(data_dir=str(tmp_path / "d"), proactive_enabled=True))
        assert calls == [1]
        (tmp_path / "d" / "shared").mkdir(parents=True)
        (tmp_path / "d" / "shared" / "agent_runtime.db").write_bytes(b"")
        interface_api.start_background_work(RuntimeConfig(data_dir=str(tmp_path / "d")))
        assert calls == [1, 1]


def test_a_fresh_install_wizard_save_never_gets_a_409(served, tmp_path):
    client = served(owner_token="")
    data = tmp_path / "data"
    data.mkdir()
    (data / ".DS_Store").write_bytes(b"x")
    (data / "lost+found").mkdir()
    assert client.post("/admin/soul", json=_soul_body("Wren")).status_code == 200


def test_the_new_character_wizard_starts_like_a_first_install():
    chat = (STATIC / "chat.js").read_text(encoding="utf-8")
    start = chat[chat.index("async function startNewCharacter()"):]
    assert "openWizard()" in start and "'/admin/soul'" not in start      # nothing is read from the current soul
    opened = chat[chat.index("function openWizard()"):chat.index("function wizardDismiss()")]
    assert "soulName.value = 'OpenRook'" in opened and "wizardApplyArchetype('steady')" in opened


# ---------------------------------------------------------------------------
# Digestion on idle, without losing the transcript or digesting twice
# ---------------------------------------------------------------------------

def test_idle_eviction_digests_once_and_keeps_the_transcript():
    async def run():
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RuntimeConfig(data_dir=tmpdir, session_timeout_seconds=0.2)
            manager = SessionManager(config, backend_factory=lambda: VaryingMockLLMBackend(response="Noted."))
            try:
                await manager.handle_message("web", "u", "c", "remember the green folder")
                session = manager.active_sessions["web:u:c"]
                digests = []
                real = session.pipeline.end_session

                def counting(user_id="default"):
                    result = real(user_id=user_id)
                    digests.append(result.summary)
                    return result

                session.pipeline.end_session = counting
                for _ in range(100):
                    if "web:u:c" not in manager.active_sessions:
                        break
                    await asyncio.sleep(0.05)
                assert "web:u:c" not in manager.active_sessions and len(digests) == 1 and digests[0]
                # The transcript is still there for the person who comes back.
                back = await manager.ensure_session("web", "u", "c")
                assert back.pipeline.export_conversation_history()[0]["content"] == "remember the green folder"
                # Nothing new was said: neither a second idle eviction nor End Session digests the same turns again.
                assert back.pipeline.digest_idle("u") is None
                again = await back.end_session()
                assert not (again.summary or "").strip() and again.memories_written == 0
            finally:
                await manager.shutdown()

    asyncio.run(run())
