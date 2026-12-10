"""Round H1 tests: Owner only — one owner across every channel."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from core.memory.study_log import StudyLog, study_log_path
from core.types import TaskPlan, TaskStatus, TaskStep
from interface import api as interface_api
from interface.notices import NOT_LINKED_KIND, not_linked_notice
from runtime import character_archive
from runtime.app import OpenRookApp
from runtime.channels.telegram import TelegramChannel, TelegramConfig
from runtime.config import RuntimeConfig
from runtime.offers import consider, relationship_for
from runtime.own_life import Channel, LifeStore, PlanRecord, own_life_path
from runtime.people import (
    OWNER_LAST_ACCOUNT_KEY,
    accounts_for,
    answered,
    has_stored_person,
    person_for,
    pin_owner_key,
    session_key_for,
)
from runtime.research_store import ResearchStore
from runtime.sessions.manager import SessionManager
from runtime.unknown_accounts import MAX_UNKNOWN_ACCOUNTS, UnknownAccountsStore
from tests.support.readings import (
    ReadingBackend,
    conversation,
    hostility,
    plain,
    reading,
)
from tests.support.reviews import passed

OWNER_TOKEN = "h1-owner-secret-token"
OWNER_HEADERS = {"Authorization": f"Bearer {OWNER_TOKEN}"}


class _FakeTelegramClient:
    """In-memory Telegram client recording every outbound send."""

    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []
        self.typing: list[int] = []

    async def send_message(self, chat_id: int, text: str) -> None:
        self.sent.append((chat_id, text))

    async def send_typing(self, chat_id: int) -> None:
        self.typing.append(chat_id)


def _tg_update(
    update_id: int,
    user_id: int,
    text: str,
    *,
    chat_id: int | None = None,
    chat_type: str = "private",
    first_name: str = "Alex",
    username: str = "alex_tg",
) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "from": {"id": user_id, "first_name": first_name, "username": username},
            "chat": {"id": user_id if chat_id is None else chat_id, "type": chat_type},
            "text": text,
        },
    }


def _make_backend(
    script: Any = None,
    *,
    reply: str = "Noted.",
    review: dict | None = None,
    delay: float = 0.0,
) -> ReadingBackend:
    """Offline scripted backend answering reading, review, thought, and expression."""
    effective_script = script if script is not None else plain
    base = ReadingBackend(
        effective_script,
        drafts=(reply,),
        reviews=(review if review is not None else passed(),),
    )
    if delay <= 0:
        return base

    orig_generate = base.generate

    def slow_generate(system_prompt: str, user_message: str) -> str:
        time.sleep(delay)
        return orig_generate(system_prompt, user_message)

    base.generate = slow_generate  # type: ignore[method-assign]
    return base


def _make_manager(
    config: RuntimeConfig,
    *,
    script: Any = None,
    reply: str = "Noted.",
    delay: float = 0.0,
) -> SessionManager:
    return SessionManager(
        config=config,
        backend_factory=lambda: _make_backend(script, reply=reply, delay=delay),
    )


def _configure_app(monkeypatch, tmp_path: Path, config: RuntimeConfig, manager: SessionManager | None = None):
    cfg_path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    interface_api.set_pipeline(None)
    interface_api.set_session_manager(manager)
    return cfg_path


# ---------------------------------------------------------------------------
# 1. Owner only OFF: byte-identical pre-H1 behavior & old YAML loading
# ---------------------------------------------------------------------------


def test_owner_only_off_keeps_channels_separate_and_loads_old_yaml(tmp_path: Path):
    old_yaml = tmp_path / "old_config.yaml"
    old_yaml.write_text(
        f"data_dir: {tmp_path / 'data'}\nllm_backend: mock\n",
        encoding="utf-8",
    )
    cfg = RuntimeConfig.from_yaml(str(old_yaml))
    assert cfg.owner_only is False
    assert cfg.owner_accounts == []
    assert cfg.owner_key == ""
    assert person_for(cfg, "telegram", "100") == ("telegram:100", "100")
    assert person_for(cfg, "web", "browser-1") == ("web:browser-1", "browser-1")
    assert answered(cfg, "web", "stranger") is True
    assert accounts_for(cfg, "telegram:100") == [("telegram", "100")]

    # Real SessionManager: Telegram and web turns land in two separate people.
    cfg_off = RuntimeConfig(
        data_dir=str(tmp_path / "data_off"),
        owner_only=False,
        owner_chat_id="100",
        owner_accounts=["web:browser-1"],
    )
    mgr = _make_manager(cfg_off)
    try:
        asyncio.run(mgr.handle_message("telegram", "100", "100", "hello from telegram"))
        asyncio.run(mgr.handle_message("web", "browser-1", "tab-1", "hello from web"))
        assert set(mgr.active_sessions) == {"telegram:100:100", "web:browser-1:tab-1"}
        tg_session = mgr.active_sessions["telegram:100:100"]
        web_session = mgr.active_sessions["web:browser-1:tab-1"]
        assert tg_session.rel_key == "telegram:100"
        assert web_session.rel_key == "web:browser-1"
        assert os.path.isdir(cfg_off.user_data_dir("telegram:100"))
        assert os.path.isdir(cfg_off.user_data_dir("web:browser-1"))
    finally:
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 2. Owner only ON: shared relationship, history, console, and debug/Study views
# ---------------------------------------------------------------------------


def test_owner_only_on_shares_relationship_injury_history_and_console(monkeypatch, tmp_path: Path):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:browser-1", "web:browser-2"],
        llm_backend="mock",
    )
    assert cfg.owner_key == "telegram:100"
    assert person_for(cfg, "telegram", "100") == ("telegram:100", "100")
    assert person_for(cfg, "web", "browser-1") == ("telegram:100", "100")
    assert person_for(cfg, "console", "user") == ("telegram:100", "100")
    assert session_key_for(cfg, "web", "browser-1", "tab-a") == "telegram:100:owner"
    assert session_key_for(cfg, "console", "user", "direct") == "telegram:100:owner"

    quarrel_text = "You never listen and you ruin everything."

    def scripted_reader(text: str) -> dict:
        if text == quarrel_text:
            return reading(
                conversation(text, user_value=0.1, effort=0.1),
                target="character",
                move="attack",
                intent="harm",
                perception=hostility(text, target=0.95, intent=0.9, intensity=0.85, uncertainty=0.1),
            )
        return plain(text)

    mgr = _make_manager(cfg, script=scripted_reader, reply="I hear you.")
    _configure_app(monkeypatch, tmp_path, cfg, mgr)
    try:
        # Turn 1 on Telegram: quarrel raises injury.
        asyncio.run(mgr.handle_message("telegram", "100", "100", quarrel_text))
        assert list(mgr.active_sessions) == ["telegram:100:owner"]
        session = mgr.active_sessions["telegram:100:owner"]
        dyn_after_tg, turn_idx_tg = session.pipeline.relationship_memory.load_dynamics(session.user_id)
        assert dyn_after_tg.h > 0.0
        assert turn_idx_tg >= 1

        # Turn 2 from linked web browser sees the exact same relationship and history.
        with TestClient(interface_api.app) as client:
            r_chat = client.post(
                "/chat",
                json={"message": "Still here on web.", "user_id": "browser-1", "chat_id": "tab-a"},
            )
            assert r_chat.status_code == 200
            assert list(mgr.active_sessions) == ["telegram:100:owner"]
            dyn_after_web, turn_idx_web = session.pipeline.relationship_memory.load_dynamics(session.user_id)
            assert dyn_after_web.h > 0.0
            assert turn_idx_web > turn_idx_tg
            assert session.last_debug is not None
            assert session.last_debug.turn_decision is not None
            assert session.last_debug.turn_decision.relationship.h > 0.0
            assert session.last_debug.turn_decision.relationship.h == pytest.approx(dyn_after_tg.h, rel=0.05)

            # History in a second linked browser shows the ONE conversation (both turns).
            hist_res = client.get("/session/history", params={"user_id": "browser-2", "chat_id": "tab-z"})
            assert hist_res.status_code == 200
            contents = [item["content"] for item in hist_res.json()["history"]]
            assert quarrel_text in contents
            assert "Still here on web." in contents

            # Study last-turn, debug, persona, /v1/sessions, /v1/profiles/person all see the one session.
            last_turn = client.get(
                "/study/last-turn",
                params={"user_id": "browser-1", "chat_id": "tab-a"},
                headers=OWNER_HEADERS,
            )
            assert last_turn.status_code == 200
            assert last_turn.json()["entry"] is not None

            sessions_res = client.get("/v1/sessions", headers=OWNER_HEADERS)
            assert sessions_res.status_code == 200
            assert sessions_res.json()["count"] == 1
            assert sessions_res.json()["sessions"][0]["session_key"] == "telegram:100:owner"
            assert sessions_res.json()["sessions"][0]["platform"] == "owner"

            persona_res = client.get("/admin/persona/state", headers=OWNER_HEADERS)
            assert persona_res.status_code == 200
            assert persona_res.json()["channel_counts"] == {"owner": 1}

            profile_res = client.get(
                "/v1/profiles/person",
                params={"platform": "web", "user_id": "browser-1"},
                headers=OWNER_HEADERS,
            )
            assert profile_res.status_code == 200
            assert profile_res.json()["person_id"] == "100"

            # Turn 3 from console joins the exact same session and person (inside TestClient lifespan).
            asyncio.run(mgr.handle_message("console", "user", "direct", "Hello from console."))
            assert list(mgr.active_sessions) == ["telegram:100:owner"]
            assert not os.path.exists(cfg.user_data_dir("web:browser-1"))
            assert not os.path.exists(cfg.user_data_dir("console:user"))

            # Telegram owner commands inspect the shared owner session.
            tg_client = _FakeTelegramClient()
            tg = TelegramChannel(tg_client, mgr, TelegramConfig(token="123:abc"))
            asyncio.run(tg.handle_update(_tg_update(10, 100, "/status")))
            assert tg_client.sent and "Emotion:" in tg_client.sent[-1][1]
            asyncio.run(tg.handle_update(_tg_update(11, 100, "/debug")))
            assert "telegram:100:owner" in tg_client.sent[-1][1]
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 3. Owner only ON: concurrent messages from Telegram and web serialize cleanly
# ---------------------------------------------------------------------------


def test_owner_only_on_concurrent_telegram_and_web_serialize_to_callers(tmp_path: Path):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:browser-1"],
    )
    active = 0
    max_active = 0
    lock = threading.Lock()
    call_order: list[str] = []

    class TrackingBackend(ReadingBackend):
        def generate(self, system_prompt: str, user_message: str, **options: Any) -> str:
            from tests.support.readings import is_reading_prompt, is_review_prompt, message_of

            if is_reading_prompt(system_prompt):
                msg = message_of(user_message)
                with lock:
                    nonlocal active, max_active
                    active += 1
                    max_active = max(max_active, active)
                    call_order.append(msg)
                time.sleep(0.03)
                with lock:
                    active -= 1
                return json.dumps(plain(msg))
            if is_review_prompt(system_prompt):
                return json.dumps(passed())
            # Use the reading just processed for this turn (recent history contains
            # both turns because they share one conversation).
            current = call_order[-1] if call_order else ""
            if current == "FROM_TG_UNIQUE":
                return "Reply for Telegram turn."
            if current == "FROM_WEB_UNIQUE":
                return "Reply for Web turn."
            return "Generic reply."

    mgr = SessionManager(
        config=cfg,
        backend_factory=lambda: TrackingBackend(plain, reviews=(passed(),)),
    )

    async def run_both() -> tuple[str, str]:
        return await asyncio.gather(
            mgr.handle_message("telegram", "100", "100", "FROM_TG_UNIQUE"),
            mgr.handle_message("web", "browser-1", "tab-1", "FROM_WEB_UNIQUE"),
        )

    try:
        tg_reply, web_reply = asyncio.run(run_both())
        assert max_active == 1  # serialized behind the single session lock
        assert set(call_order) == {"FROM_TG_UNIQUE", "FROM_WEB_UNIQUE"}
        assert "Telegram" in tg_reply
        assert "Web" in web_reply
        assert list(mgr.active_sessions) == ["telegram:100:owner"]
    finally:
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 4. Not answered: 403 notice, /chat/status, empty history/inbox, Telegram
#    unknown senders (private only, cap 20, archived) & "This is me"
# ---------------------------------------------------------------------------


def test_owner_only_unlinked_web_gets_403_empty_views_and_never_calls_pipeline(
    monkeypatch, tmp_path: Path,
):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:linked-b"],
        llm_backend="mock",
    )
    called: list[str] = []

    class FailIfCalledBackend(ReadingBackend):
        def generate(self, system_prompt: str, user_message: str, **options: Any) -> str:
            called.append(user_message)
            return super().generate(system_prompt, user_message, **options)

    mgr = SessionManager(
        config=cfg,
        backend_factory=lambda: FailIfCalledBackend(plain, reviews=(passed(),)),
    )
    _configure_app(monkeypatch, tmp_path, cfg, mgr)
    try:
        with TestClient(interface_api.app) as client:
            # /chat/status reports unlinked + plain notice before anything is typed.
            st_unlinked = client.get("/chat/status", params={"user_id": "stranger-b"})
            assert st_unlinked.status_code == 200
            st_data = st_unlinked.json()
            assert st_data["owner_only"] is True
            assert st_data["linked"] is False
            assert st_data["notice"] == not_linked_notice()

            # Header form (used by chat.js) works identically.
            st_hdr = client.get("/chat/status", headers={"X-OpenRook-User-Id": "linked-b"})
            assert st_hdr.status_code == 200
            assert st_hdr.json()["linked"] is True
            assert st_hdr.json()["notice"] == ""

            # /chat returns 403 with plain notice, never calls pipeline.
            r_chat = client.post(
                "/chat",
                json={"message": "hello", "user_id": "stranger-b", "chat_id": "c1"},
            )
            assert r_chat.status_code == 403
            assert r_chat.json()["detail"] == not_linked_notice()
            assert r_chat.json()["empty_kind"] == NOT_LINKED_KIND

            # /v1/chat returns 403 with plain notice.
            r_v1 = client.post(
                "/v1/chat",
                json={"message": "hello", "user_id": "stranger-b", "chat_id": "c1", "platform": "web"},
            )
            assert r_v1.status_code == 403
            assert r_v1.json()["detail"] == not_linked_notice()

            # /ws returns 403 error frame with plain notice, never calls pipeline.
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"user_id": "stranger-b", "chat_id": "c1", "message": "hi"}))
                frame = json.loads(ws.receive_text())
                assert frame["type"] == "error"
                assert frame["status"] == 403
                assert frame["detail"] == not_linked_notice()

            # History and inbox are empty for an unlinked browser.
            assert client.get("/session/history", params={"user_id": "stranger-b"}).json() == {"history": []}
            assert client.get("/chat/inbox", params={"user_id": "stranger-b"}).json() == {"messages": []}
            assert client.post("/chat/inbox/ack", json={"user_id": "stranger-b", "ids": ["x"]}).json() == {"acknowledged": 0}

            assert called == []
            assert not mgr.active_sessions
            assert not os.path.exists(cfg.user_data_dir("web:stranger-b"))
            assert not os.path.exists(study_log_path(cfg.data_dir))
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())


def test_owner_only_telegram_unknown_private_recorded_groups_dropped_and_this_is_me(
    monkeypatch, tmp_path: Path,
):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        telegram_allowlist={"100"},  # allowlist has no effect when Owner only is on
        llm_backend="mock",
    )
    mgr = _make_manager(cfg, reply="Hello owner.")
    _configure_app(monkeypatch, tmp_path, cfg, mgr)
    tg_client = _FakeTelegramClient()
    tg = TelegramChannel(
        tg_client,
        mgr,
        TelegramConfig(token="123:abc", allowlist={"100"}),
    )
    try:
        # Group message from stranger AND from owner: both dropped, NEITHER recorded.
        asyncio.run(tg.handle_update(_tg_update(1, 777, "group stranger", chat_id=-500, chat_type="group")))
        asyncio.run(tg.handle_update(_tg_update(2, 100, "group owner", chat_id=-500, chat_type="supergroup")))
        assert tg_client.sent == []
        assert UnknownAccountsStore(cfg.data_dir).list() == []
        assert not mgr.active_sessions

        # Unknown private sender: dropped without reply, recorded in shared/unknown_accounts.db.
        asyncio.run(
            tg.handle_update(
                _tg_update(3, 999, "hey there", first_name="Pat", username="pat_second"),
            )
        )
        assert tg_client.sent == []
        assert not mgr.active_sessions

        with TestClient(interface_api.app) as client:
            # Owner routes require owner_token.
            assert client.get("/admin/owner/accounts").status_code == 401

            listed = client.get("/admin/owner/accounts", headers=OWNER_HEADERS)
            assert listed.status_code == 200
            unknown = listed.json()["unknown"]
            assert len(unknown) == 1
            assert unknown[0]["account"] == "telegram:999"
            assert "Pat" in unknown[0]["display_name"]
            assert unknown[0]["first_seen_at"] <= unknown[0]["last_seen_at"]

            # "This is me": pair telegram:999.
            claimed = client.post(
                "/admin/owner/accounts",
                json={"account": "telegram:999"},
                headers=OWNER_HEADERS,
            )
            assert claimed.status_code == 200
            assert "telegram:999" in claimed.json()["owner_accounts"]
            assert claimed.json()["unknown"] == []

            # Next message from telegram:999 (not in telegram_allowlist!) is now answered as the owner.
            asyncio.run(tg.handle_update(_tg_update(4, 999, "now it is me")))
            assert len(tg_client.sent) == 1
            assert tg_client.sent[0][0] == 999
            assert tg_client.sent[0][1] == "Hello owner."
            assert list(mgr.active_sessions) == ["telegram:100:owner"]

        # Cap at 20 most recent unknown accounts, archive includes shared/unknown_accounts.db,
        # and DELETE /admin/owner/unknown clears it.
        store = UnknownAccountsStore(cfg.data_dir)
        for idx in range(25):
            store.record("telegram", str(2000 + idx), f"User {idx}", now=1000.0 + idx)
        rows = store.list()
        assert len(rows) == MAX_UNKNOWN_ACCOUNTS
        assert rows[0]["account"] == "telegram:2024"
        assert rows[-1]["account"] == "telegram:2005"

        # Character archive moves and restores shared/unknown_accounts.db alongside other shared stores.
        asyncio.run(mgr.shutdown())
        soul_path = tmp_path / "soul.yaml"
        soul_path.write_text("soul:\n  name: TestChar\n", encoding="utf-8")
        manifest = character_archive.archive_current(cfg.data_dir, soul_file=soul_path, reason="test")
        assert manifest is not None
        assert not store.exists()
        character_archive.restore_archive(
            cfg.data_dir,
            manifest["id"],
            soul_file_in_use=soul_path,
            soul_write_path=soul_path,
        )
        assert len(store.list()) == MAX_UNKNOWN_ACCOUNTS

        with TestClient(interface_api.app) as client:
            cleared = client.delete("/admin/owner/unknown", headers=OWNER_HEADERS)
            assert cleared.status_code == 200
            assert cleared.json()["cleared"] == MAX_UNKNOWN_ACCOUNTS
            assert store.list() == []
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 5. Pinning rule (Agreed Change 2) & 409 conflict everywhere (Agreed Change 3)
# ---------------------------------------------------------------------------


def test_owner_key_pinning_and_409_conflicts_everywhere(monkeypatch, tmp_path: Path):
    data_dir = tmp_path / "data"
    cfg = RuntimeConfig(
        data_dir=str(data_dir),
        owner_token=OWNER_TOKEN,
        owner_only=False,
        owner_chat_id="",
        llm_backend="mock",
    )
    cfg_path = _configure_app(monkeypatch, tmp_path, cfg, None)

    # Create pre-existing stored people for web:b1, web:b2, and telegram:200.
    mgr = _make_manager(cfg)
    try:
        asyncio.run(mgr.handle_message("web", "b1", "c1", "hi from b1"))
        asyncio.run(mgr.handle_message("web", "b2", "c1", "hi from b2"))
        asyncio.run(mgr.handle_message("telegram", "200", "200", "hi from tg200"))
    finally:
        asyncio.run(mgr.shutdown())

    assert has_stored_person(cfg, "web:b1") is True
    assert has_stored_person(cfg, "web:b2") is True
    assert has_stored_person(cfg, "telegram:200") is True
    assert has_stored_person(cfg, "web:fresh") is False

    with TestClient(interface_api.app) as client:
        # First account added (web:b1) pins owner_key = "web:b1"; its own stored person is allowed.
        r1 = client.post("/admin/owner/accounts", json={"account": "web:b1"}, headers=OWNER_HEADERS)
        assert r1.status_code == 200
        assert r1.json()["owner_key"] == "web:b1"
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_key == "web:b1"

        # Linking web:b2 (which has its own stored person != owner_key) is refused with 409 naming web:b2.
        r_conflict = client.post("/admin/owner/accounts", json={"account": "web:b2"}, headers=OWNER_HEADERS)
        assert r_conflict.status_code == 409
        assert "web:b2" in r_conflict.json()["detail"]

        # Setting owner_chat_id="200" through /config and /admin/config is also refused with 409.
        r_cfg = client.post("/config", json={"owner_chat_id": "200"}, headers=OWNER_HEADERS)
        assert r_cfg.status_code == 409
        assert "telegram:200" in r_cfg.json()["detail"]

        r_admin_cfg = client.post("/admin/config", json={"owner_chat_id": "200"}, headers=OWNER_HEADERS)
        assert r_admin_cfg.status_code == 409
        assert "telegram:200" in r_admin_cfg.json()["detail"]

        # Turning Owner only on when a hand-edited YAML has a conflicting owner_chat_id -> 409.
        hand_cfg = RuntimeConfig.from_yaml(str(cfg_path))
        hand_cfg.owner_chat_id = "200"
        hand_cfg.write_yaml(str(cfg_path))
        r_turn_on = client.post("/admin/config", json={"owner_only": True}, headers=OWNER_HEADERS)
        assert r_turn_on.status_code == 409
        assert "telegram:200" in r_turn_on.json()["detail"]

        # Clear the conflicting owner_chat_id, wipe web:b2, then linking web:b2 succeeds.
        hand_cfg.owner_chat_id = ""
        hand_cfg.write_yaml(str(cfg_path))
        r_wipe = client.delete("/v1/users/web/b2", headers=OWNER_HEADERS)
        assert r_wipe.status_code == 200
        r_ok = client.post("/admin/owner/accounts", json={"account": "web:b2"}, headers=OWNER_HEADERS)
        assert r_ok.status_code == 200
        assert r_ok.json()["owner_key"] == "web:b1"  # pinned key never changes

        # Unlinking web:b1 NEVER clears or overwrites owner_key.
        r_del = client.delete("/admin/owner/accounts/web:b1", headers=OWNER_HEADERS)
        assert r_del.status_code == 200
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_key == "web:b1"

        # Turning Owner only on never links a browser by itself.
        r_on = client.post("/admin/config", json={"owner_only": True}, headers=OWNER_HEADERS)
        assert r_on.status_code == 200
        saved = RuntimeConfig.from_yaml(str(cfg_path))
        assert saved.owner_only is True
        assert saved.owner_accounts == ["web:b2"]
        assert saved.owner_key == "web:b1"

    # Loading a YAML file that has accounts but no owner_key pins owner_key immediately.
    no_key_yaml = tmp_path / "no_key.yaml"
    no_key_yaml.write_text(
        f"data_dir: {data_dir}\nowner_only: true\nowner_accounts:\n  - web:first-browser\n",
        encoding="utf-8",
    )
    loaded = RuntimeConfig.from_yaml(str(no_key_yaml))
    assert loaded.owner_key == "web:first-browser"


# ---------------------------------------------------------------------------
# 6. Own messages, reachability (Agreed Change 6), pre-switch rows, and web inbox (Agreed Changes 5 & 7)
# ---------------------------------------------------------------------------


def test_owner_only_own_messages_routing_reachability_preswitch_and_shared_inbox(
    monkeypatch, tmp_path: Path,
):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1", "web:b2"],
        telegram_token="123:abc",
        llm_backend="mock",
    )
    mgr = _make_manager(cfg, reply="Reply text.")
    _configure_app(monkeypatch, tmp_path, cfg, mgr)
    life = mgr._life
    assert life is not None

    tg_running = {"on": True}
    tg_sent: list[tuple[str, str, str]] = []

    async def fake_tg_send(chat_id: str, user_id: str, message: str) -> None:
        tg_sent.append((chat_id, user_id, message))

    life.senders["telegram"] = Channel(fake_tg_send, lambda: tg_running["on"])

    try:
        # Day-one presence in OwnLife.people() (even before chatting), including web-only owner!
        web_only_cfg = RuntimeConfig(
            data_dir=str(tmp_path / "web_only_data"),
            owner_only=True,
            owner_accounts=["web:only-b"],
        )
        web_only_mgr = _make_manager(web_only_cfg)
        try:
            people_day1, _, _ = web_only_mgr._life.people(time.time())
            assert any(p.key == "web:only-b:owner" and p.reachable for p in people_day1)
        finally:
            asyncio.run(web_only_mgr.shutdown())

        # CLI-only OpenRookApp NEVER counts the web inbox as reachable (Agreed Change 6).
        cli_app = OpenRookApp(config=web_only_cfg)
        try:
            assert cli_app.session_manager._life._reachable("web:only-b:owner") is False
        finally:
            asyncio.run(cli_app.session_manager.shutdown())

        # Pre-switch life-store row under telegram:100:100 is read under telegram:100:owner (Agreed Change 6).
        life.store.save_person(
            "telegram:100:100",
            "telegram:100",
            "100",
            {"name": "Owner", "dynamics": {}, "trust": 0.7, "last_exchange_at": time.time() - 60, "unanswered": 0, "matters": []},
        )
        people_pre, _, latest_pre = life.people(time.time())
        assert "telegram:100" in latest_pre
        assert latest_pre["telegram:100"]["key"] == "telegram:100:owner"
        assert any(p.key == "telegram:100:owner" for p in people_pre)

        # Owner writes last on Telegram -> last account recorded -> real wake chooses contact and delivers to Telegram!
        cfg.tools_enabled = False
        cfg.autobiographical_learning = False
        asyncio.run(mgr.handle_message("telegram", "100", "100", "ping from tg"))
        assert accounts_for(cfg, "telegram:100")[0] == ("telegram", "100")

        zeros = lambda n: (0.0,) * n  # noqa: E731
        owner_session = mgr.active_sessions["telegram:100:owner"]
        life._life_pipeline()._draw_source = zeros
        owner_session.pipeline._draw_source = zeros
        owner_session.pipeline._last_external_input_at = time.time() - 3 * 86400
        owner_session.pipeline._follow_ups["follow_up:100:1:c0"] = {
            "id": "follow_up:100:1:c0",
            "description": "The route it put off comparing",
            "strength": 0.95,
            "created_at": time.time() - 60,
            "turn_id": "1",
            "component": "c0",
        }
        wake1 = asyncio.run(life.wake())
        assert wake1["action"] == "contact"
        assert wake1["delivered"] == "Reply text."
        assert tg_sent == [("100", "100", "Reply text.")]
        assert owner_session.pipeline._own_unanswered == 1

        # Now Telegram stops -> real wake choosing contact (own_message -> deliver -> settle_own_message)
        # falls back to linked browser's web inbox and updates the shared conversation history!
        tg_running["on"] = False
        assert life._reachable("telegram:100:owner") is True
        owner_session.pipeline._last_external_input_at = time.time() - 3 * 86400
        owner_session.pipeline._follow_ups["follow_up:100:2:c0"] = {
            "id": "follow_up:100:2:c0",
            "description": "Follow up on the second open point",
            "strength": 0.95,
            "created_at": time.time() - 60,
            "turn_id": "2",
            "component": "c0",
        }
        wake2 = asyncio.run(life.wake())
        assert wake2["action"] == "contact"
        assert wake2["delivered"] == "Reply text."
        assert owner_session.pipeline._own_unanswered == 2
        waiting_msgs = life.store.waiting("telegram:100")
        assert len(waiting_msgs) == 1
        msg_id = waiting_msgs[0]["id"]

        with TestClient(interface_api.app) as client:
            # Both linked browsers see the waiting message with empty chat_id (Agreed Change 5).
            inbox_b1 = client.get("/chat/inbox", params={"user_id": "b1"}).json()["messages"]
            inbox_b2 = client.get("/chat/inbox", params={"user_id": "b2"}).json()["messages"]
            assert len(inbox_b1) == 1 and inbox_b1[0]["id"] == msg_id
            assert inbox_b1[0]["chat_id"] == ""
            assert len(inbox_b2) == 1 and inbox_b2[0]["id"] == msg_id
            assert inbox_b2[0]["chat_id"] == ""

            # Browser 1 acknowledges -> settles once.
            ack1 = client.post("/chat/inbox/ack", json={"user_id": "b1", "ids": [msg_id]}).json()
            assert ack1 == {"acknowledged": 1}

            # Browser 2 ack is a no-op, its inbox is now empty, and history has the settled message (Agreed Change 7).
            ack2 = client.post("/chat/inbox/ack", json={"user_id": "b2", "ids": [msg_id]}).json()
            assert ack2 == {"acknowledged": 0}
            assert client.get("/chat/inbox", params={"user_id": "b2"}).json()["messages"] == []
            hist_b2 = client.get("/session/history", params={"user_id": "b2"}).json()["history"]
            assert any(item["content"] == "Reply text." for item in hist_b2)

            # Owner writes last on web -> accounts_for puts web:b1 first!
            asyncio.run(mgr.handle_message("web", "b1", "tab-1", "ping from web"))
            assert accounts_for(cfg, "telegram:100")[0] == ("web", "b1")
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 7. Offers keep working (Agreed Change 4)
# ---------------------------------------------------------------------------


def test_owner_only_offers_work_before_and_after_chat(monkeypatch, tmp_path: Path):
    from runtime.life_history import LifeHistoryStore

    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        llm_backend="mock",
    )
    mgr = _make_manager(cfg)
    _configure_app(monkeypatch, tmp_path, cfg, mgr)
    try:
        # Before owner has chatted: falls back to exempt service session ("web", "offers").
        assert relationship_for(cfg, "b1") == ("web", "offers", False)
        with LifeHistoryStore(cfg) as store:
            offer = store.offer_document(title="A short note", text="A short note from the owner.")
        res1 = asyncio.run(consider(interface_api, offer["id"], user_id="b1"))
        assert res1["decided"] in {"read", "declined"}

        # After owner chats: relationship_for checks owner_key directly and consider passes session.user_id.
        asyncio.run(mgr.handle_message("web", "b1", "tab-1", "hello"))
        assert relationship_for(cfg, "unlinked-browser") == ("owner", "telegram:100", True)
        with LifeHistoryStore(cfg) as store:
            offer2 = store.offer_document(title="Another note", text="Second short note.")
        res2 = asyncio.run(consider(interface_api, offer2["id"], user_id="b1"))
        assert res2["decided"] in {"read", "declined"}
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 8. Wipe from either account clears everything while keeping accounts & owner_key
# ---------------------------------------------------------------------------


def test_owner_only_wipe_from_linked_browser_clears_owner_person_and_keeps_config(
    monkeypatch, tmp_path: Path,
):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        llm_backend="mock",
    )
    mgr = _make_manager(cfg, reply="Remembering you.")
    cfg_path = _configure_app(monkeypatch, tmp_path, cfg, mgr)
    try:
        asyncio.run(mgr.handle_message("telegram", "100", "100", "first turn on telegram"))
        asyncio.run(mgr.handle_message("web", "b1", "tab-1", "second turn on web"))

        # Add inbox item + person plan under owner so wipe must clear every store.
        life = mgr._life
        life.store.post("telegram:100", "telegram:100:owner", "waiting note", via="inbox")
        plan = TaskPlan(
            id="plan-h1-wipe",
            goal="Follow up later",
            steps=[TaskStep(id="s1", description="step 1", tool_name="", arguments={})],
            status=TaskStatus.PENDING,
            origin_decision_id="dec-1",
        )
        life.store.save_plan(
            PlanRecord(
                id="plan-h1-wipe",
                owner_kind="person",
                rel_key="telegram:100",
                session_key="telegram:100:owner",
                plan=plan,
            )
        )
        assert life.store.get(OWNER_LAST_ACCOUNT_KEY) == "web:b1"

        with TestClient(interface_api.app) as client:
            # Wipe using the linked web browser's platform/user_id!
            res = client.delete("/v1/users/web/b1", headers=OWNER_HEADERS)
            assert res.status_code == 200
            body = res.json()
            assert body["complete"] is True
            assert body["rel_key"] == "telegram:100"
            assert "telegram:100:owner" in body["sessions_evicted"]

            # Nothing left of owner's person, session, inbox, plans, last account, or Study entries.
            assert not mgr.active_sessions
            assert not os.path.exists(cfg.user_data_dir("telegram:100"))
            store = LifeStore(own_life_path(cfg.data_dir), config=cfg)
            assert store.people() == []
            assert store.waiting("telegram:100") == []
            assert store.list_plans(rel_key="telegram:100") == []
            assert store.get(OWNER_LAST_ACCOUNT_KEY) is None
            slog = StudyLog(study_log_path(cfg.data_dir))
            try:
                assert slog.count() == 0
            finally:
                slog.close()

            # Config still holds owner_accounts and pinned owner_key so the next message starts fresh in the same place.
            saved = RuntimeConfig.from_yaml(str(cfg_path))
            assert saved.owner_only is True
            assert saved.owner_accounts == ["web:b1"]
            assert saved.owner_key == "telegram:100"

            asyncio.run(mgr.handle_message("web", "b1", "tab-2", "fresh start"))
            assert list(mgr.active_sessions) == ["telegram:100:owner"]
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 9. Research mode bypasses Owner only completely & omits fields from manifests
# ---------------------------------------------------------------------------


def test_research_mode_ignores_owner_only_and_omits_fields_from_manifest(tmp_path: Path):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "research"),
        research_mode=True,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
    )
    assert cfg.owner_key == ""
    assert pin_owner_key(cfg) == ""
    assert person_for(cfg, "web", "b1") == ("web:b1", "b1")
    assert person_for(cfg, "telegram", "100") == ("telegram:100", "100")
    assert session_key_for(cfg, "web", "b1", "c1") == "web:b1:c1"
    assert answered(cfg, "web", "stranger") is True
    assert accounts_for(cfg, "telegram:100") == [("telegram", "100")]
    assert has_stored_person(cfg, "telegram:100") is False

    manifest = ResearchStore(cfg).initialize_run(cfg)
    for field_name in ("owner_only", "owner_accounts", "owner_key"):
        assert field_name not in manifest["runtime"]
        assert field_name not in manifest["credential_fingerprints"]

    mgr = _make_manager(cfg)
    try:
        asyncio.run(mgr.handle_message("telegram", "100", "100", "research tg"))
        asyncio.run(mgr.handle_message("web", "b1", "c1", "research web"))
        asyncio.run(mgr.handle_message("web", "stranger", "c1", "research stranger"))
        assert set(mgr.active_sessions) == {
            "telegram:100:100",
            "web:b1:c1",
            "web:stranger:c1",
        }
    finally:
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 10. Settings / frontend wiring static smoke checks
# ---------------------------------------------------------------------------


def test_frontend_includes_who_it_talks_to_and_empty_chat_id_arrival_handling():
    html = interface_api.settings_index().body.decode()
    admin_js = interface_api.admin_asset("admin.js").body.decode()
    chat_js = interface_api.brand_asset("chat.js").body.decode()
    arrivals_js = interface_api.brand_asset("arrivals.js").body.decode()

    assert "Who it talks to" in html
    assert 'id="ownerOnlyToggle"' in html
    assert 'id="linkThisBrowserBtn"' in html
    assert 'id="ownerAccountsList"' in html
    assert 'id="unknownAccountsList"' in html
    assert 'id="clearUnknownAccountsBtn"' in html
    assert "/admin/owner/accounts" in admin_js
    assert "/admin/owner/unknown" in admin_js
    assert "This is me" in admin_js
    assert "Unlink" in admin_js
    assert "X-OpenRook-User-Id" in chat_js
    assert "not_linked" in chat_js
    assert "!item.chat_id || item.chat_id === chat.chatId" in arrivals_js


# ---------------------------------------------------------------------------
# 11. Review Finding 1: ensure_session gate, /v1/tools, offers & Testing direct open
# ---------------------------------------------------------------------------


def test_finding1_ensure_session_gate_tools_offers_and_testing_after_unlink(monkeypatch, tmp_path: Path):
    from runtime.life_history import LifeHistoryStore
    from runtime.people import NotAnsweredError
    from runtime.tools import create_tool_executor

    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        llm_backend="mock",
    )
    assert cfg.owner_key == "telegram:100"
    mgr = SessionManager(
        config=cfg,
        backend_factory=lambda: _make_backend(plain, reply="Owner reply."),
        tool_executor_factory=lambda: create_tool_executor(cfg),
    )
    _configure_app(monkeypatch, tmp_path, cfg, mgr)
    try:
        # ensure_session rejects unlinked non-owner accounts with NotAnsweredError.
        with pytest.raises(NotAnsweredError):
            asyncio.run(mgr.ensure_session("web", "stranger", "c1"))
        assert not os.path.exists(cfg.user_data_dir("web:stranger"))

        # Exempt service session ("web", "offers", "offers") opens and stays out of OwnLife.people().
        offers_sess = asyncio.run(mgr.ensure_session("web", "offers", "offers"))
        assert offers_sess.session_key == "web:offers:offers"
        people, _, _ = mgr._life.people(time.time())
        assert all(p.key != "web:offers:offers" and p.rel_key != "web:offers" for p in people)

        with TestClient(interface_api.app) as client:
            # /v1/tools must not create a "web:admin" person or session.
            tools_res = client.get(
                "/v1/tools",
                params={"platform": "web", "user_id": "admin", "chat_id": "admin"},
                headers=OWNER_HEADERS,
            )
            assert tools_res.status_code == 200
            assert tools_res.json()["count"] > 0
            assert "web:admin:admin" not in mgr.active_sessions
            assert not os.path.exists(cfg.user_data_dir("web:admin"))

            # Non-owner calls to inspection / session-end / rest endpoints get 403 and create no data.
            for method, path, kwargs in (
                ("get", "/debug", {"params": {"user_id": "stranger", "chat_id": "c1"}}),
                ("post", "/rest", {"json": {"user_id": "stranger", "chat_id": "c1", "hours": 1}}),
                ("post", "/session/end", {"json": {"user_id": "stranger", "chat_id": "c1"}}),
                ("post", "/v1/sessions/rest", {"json": {"platform": "web", "user_id": "stranger", "chat_id": "c1", "hours": 1}}),
                ("post", "/v1/sessions/end", {"json": {"platform": "web", "user_id": "stranger", "chat_id": "c1"}}),
                ("get", "/v1/profiles/person", {"params": {"platform": "web", "user_id": "stranger"}}),
                ("get", "/v1/memory/relationship", {"params": {"platform": "web", "user_id": "stranger"}}),
            ):
                resp = getattr(client, method)(path, headers=OWNER_HEADERS, **kwargs)
                assert resp.status_code == 403, f"{path} returned {resp.status_code}"
                assert not os.path.exists(cfg.user_data_dir("web:stranger"))

            # Create the owner's stored person via linked web browser, then unlink telegram:100 (the account
            # that originally pinned owner_key="telegram:100").
            asyncio.run(mgr.handle_message("web", "b1", "tab-1", "hi"))
            assert "telegram:100:owner" in mgr.active_sessions
            cfg.owner_chat_id = ""
            interface_api._sync_owner_config(cfg)

            # Offers and Testing rest/end still open <owner_key>:owner directly without splitting owner_key.
            with LifeHistoryStore(cfg) as store:
                offer = store.offer_document(title="Note", text="Short owner note.")
            offer_res = asyncio.run(consider(interface_api, offer["id"], user_id="b1"))
            assert offer_res["decided"] in {"read", "declined"}

            rest_res = client.post(
                "/v1/owner/sessions/rest",
                json={"session_key": "telegram:100:owner", "hours": 1},
                headers=OWNER_HEADERS,
            )
            assert rest_res.status_code == 200
            assert rest_res.json()["session_key"] == "telegram:100:owner"

            end_res = client.post(
                "/v1/owner/sessions/end",
                json={"session_key": "telegram:100:owner"},
                headers=OWNER_HEADERS,
            )
            assert end_res.status_code == 200
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())


# ---------------------------------------------------------------------------
# 12. Review Finding 2: Wake filtering, plan non-mutation, and LifeStore config
# ---------------------------------------------------------------------------


def test_finding2_wake_filters_non_owners_and_preserves_preswitch_plans(tmp_path: Path):
    from runtime.life_history import LifeHistoryStore

    data_dir = tmp_path / "data"
    cfg_off = RuntimeConfig(
        data_dir=str(data_dir),
        owner_only=False,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        autobiographical_learning=True,
        tools_enabled=False,
        llm_backend="mock",
    )
    mgr = _make_manager(cfg_off, reply="Pre-switch reply.")
    try:
        # Pre-switch: stranger and owner (on web:b1) both chat, hold waiting experience, and hold plans.
        asyncio.run(mgr.handle_message("web", "stranger", "s-chat", "stranger message"))
        asyncio.run(mgr.handle_message("web", "b1", "tab-pre", "owner pre-switch message"))
        assert "web:stranger:s-chat" in mgr.active_sessions
        assert "web:b1:tab-pre" in mgr.active_sessions

        life = mgr._life
        assert life is not None
        stranger_plan = PlanRecord(
            id="plan-stranger",
            owner_kind="person",
            rel_key="web:stranger",
            session_key="web:stranger:s-chat",
            plan=TaskPlan(
                id="plan-stranger",
                goal="Stranger task",
                steps=[TaskStep(id="s1", description="step", tool_name="", arguments={})],
                status=TaskStatus.PENDING,
                origin_decision_id="dec-s",
            ),
        )
        owner_pre_plan = PlanRecord(
            id="plan-owner-pre",
            owner_kind="person",
            rel_key="web:b1",
            session_key="web:b1:tab-pre",
            plan=TaskPlan(
                id="plan-owner-pre",
                goal="Owner pre-switch task",
                steps=[TaskStep(id="s1", description="step", tool_name="", arguments={})],
                status=TaskStatus.PENDING,
                origin_decision_id="dec-o",
            ),
        )
        life.store.save_plan(stranger_plan)
        life.store.save_plan(owner_pre_plan)

        with LifeHistoryStore(cfg_off) as lhs:
            lhs.hold_pending_development(
                title="Stranger episode",
                text='{"dialogue":[{"role":"user","content":"stranger"}]}',
                source_ref="session:stranger",
                participants=["OpenRook", "stranger"],
                metadata={"relationship": "web_stranger", "source_person": "web:stranger"},
                reason="offline",
            )
    finally:
        asyncio.run(mgr.shutdown())

    # Turn Owner only ON.
    cfg_on = RuntimeConfig(
        data_dir=str(data_dir),
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        autobiographical_learning=True,
        tools_enabled=False,
        llm_backend="mock",
    )
    mgr_on = _make_manager(cfg_on, reply="Owner wake reply.")
    try:
        life_on = mgr_on._life
        assert life_on is not None
        # pipeline/core.py builds LifeStore with runtime config.
        assert mgr_on._life._life_pipeline()._own_life_store_handle().config is cfg_on

        # OwnLife.people() and waiting_experience() exclude stranger completely.
        people_on, matters_on, records_on = life_on.people(time.time())
        assert all(p.rel_key != "web:stranger" for p in people_on)
        assert all("stranger" not in m.person for m in matters_on)
        assert "web:stranger" not in records_on
        waiting_on = life_on.waiting_experience(records_on)
        assert all("Stranger" not in m.content for m in waiting_on)

        # Wake considers only self and owner: stranger's plan and RelationshipMemory are untouched.
        zeros = lambda n: (0.0,) * n  # noqa: E731
        life_on._life_pipeline()._draw_source = zeros
        wake_out = asyncio.run(life_on.wake())
        assert "web:stranger:s-chat" not in mgr_on.active_sessions
        assert wake_out.get("action") in {"nothing", "rest", "reflect", "contact", "continue_plan", "drop_plan"}

        # Saving progress on owner's pre-switch plan must NEVER overwrite stored session_key / rel_key on disk.
        loaded_owner = life_on.store.get_plan("plan-owner-pre")
        assert loaded_owner is not None
        assert loaded_owner.rel_key == "telegram:100"
        assert loaded_owner.session_key == "telegram:100:owner"
        loaded_owner.plan.status = TaskStatus.IN_PROGRESS
        life_on.store.save_plan(loaded_owner)
    finally:
        asyncio.run(mgr_on.shutdown())

    # Turn Owner only OFF again: stranger's history and owner's pre-switch plan keys are intact!
    cfg_back = RuntimeConfig(
        data_dir=str(data_dir),
        owner_only=False,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        autobiographical_learning=True,
        tools_enabled=False,
        llm_backend="mock",
    )
    mgr_back = _make_manager(cfg_back)
    try:
        life_back = mgr_back._life
        assert life_back is not None
        people_back, _, records_back = life_back.people(time.time())
        assert any(p.rel_key == "web:stranger" for p in people_back)
        waiting_back = life_back.waiting_experience(records_back)
        assert any("Stranger" in m.content for m in waiting_back)

        raw_owner_plan = life_back.store.get_plan("plan-owner-pre")
        assert raw_owner_plan is not None
        assert raw_owner_plan.rel_key == "web:b1"
        assert raw_owner_plan.session_key == "web:b1:tab-pre"
        raw_stranger_plan = life_back.store.get_plan("plan-stranger")
        assert raw_stranger_plan is not None
        assert raw_stranger_plan.rel_key == "web:stranger"
    finally:
        asyncio.run(mgr_back.shutdown())


# ---------------------------------------------------------------------------
# 13. Review Finding 3: Console owner pinning, 409 check, wipe, and reachability/delivery
# ---------------------------------------------------------------------------


def test_finding3_console_pinning_conflict_wipe_and_delivery(monkeypatch, tmp_path: Path):
    # (a) Turning Owner only on with nothing else linked pins owner_key to "console:user" before a console turn.
    cfg_empty = RuntimeConfig(
        data_dir=str(tmp_path / "data_pin"),
        owner_only=True,
        llm_backend="mock",
    )
    assert cfg_empty.owner_key == ""
    mgr_pin = _make_manager(cfg_empty, reply="Console pinned.")
    try:
        reply = asyncio.run(mgr_pin.handle_message("console", "user", "direct", "hello console"))
        assert reply == "Console pinned."
        assert cfg_empty.owner_key == "console:user"
        assert list(mgr_pin.active_sessions) == ["console:user:owner"]
        assert has_stored_person(cfg_empty, "console:user") is True
    finally:
        asyncio.run(mgr_pin.shutdown())

    # (b) Pre-switch console:user stored person causes 409 when linking another account with a different owner_key.
    data_conflict = tmp_path / "data_conflict"
    cfg_pre = RuntimeConfig(
        data_dir=str(data_conflict),
        owner_token=OWNER_TOKEN,
        owner_only=False,
        llm_backend="mock",
    )
    mgr_pre = _make_manager(cfg_pre)
    try:
        asyncio.run(mgr_pre.handle_message("console", "user", "direct", "pre-switch console"))
    finally:
        asyncio.run(mgr_pre.shutdown())
    _configure_app(monkeypatch, tmp_path, cfg_pre, None)
    with TestClient(interface_api.app) as client:
        r_409 = client.post("/admin/owner/accounts", json={"account": "web:b1"}, headers=OWNER_HEADERS)
        assert r_409.status_code == 409
        assert "console:user" in r_409.json()["detail"]

    # (c) Owner wipe & LifeStore queries include pre-switch console rows (preventing resurrection on wake).
    cfg_wipe = RuntimeConfig(
        data_dir=str(tmp_path / "data_wipe"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        llm_backend="mock",
    )
    mgr_wipe = _make_manager(cfg_wipe)
    _configure_app(monkeypatch, tmp_path, cfg_wipe, mgr_wipe)
    try:
        life_w = mgr_wipe._life
        assert life_w is not None
        life_w.store.save_person(
            "console:user:direct",
            "console:user",
            "user",
            {"name": "Owner", "dynamics": {}, "trust": 0.6, "last_exchange_at": time.time(), "unanswered": 0, "matters": []},
        )
        life_w.store.save_plan(
            PlanRecord(
                id="plan-console-pre",
                owner_kind="person",
                rel_key="console:user",
                session_key="console:user:direct",
                plan=TaskPlan(
                    id="plan-console-pre",
                    goal="Console pre-switch plan",
                    steps=[TaskStep(id="s1", description="s1", tool_name="", arguments={})],
                    status=TaskStatus.PENDING,
                    origin_decision_id="dec-c",
                ),
            )
        )
        assert len(life_w.store.list_plans(rel_key="telegram:100")) == 1
        with TestClient(interface_api.app) as client:
            del_res = client.delete("/v1/users/web/b1", headers=OWNER_HEADERS)
            assert del_res.status_code == 200
        assert life_w.store.people() == []
        assert life_w.store.list_plans(rel_key="telegram:100") == []
        people_after, _, latest_after = life_w.people(time.time())
        assert latest_after["telegram:100"]["trust"] == 0.5
        cfg_wipe.owner_chat_id = ""
        cfg_wipe.owner_accounts = []
        people_no_acct, _, _ = life_w.people(time.time())
        assert not any(p.rel_key == "telegram:100" for p in people_no_acct)
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr_wipe.shutdown())

    # (d) Console channel reachability and delivery in OwnLife (CLI OpenRookApp with console running).
    cfg_cli = RuntimeConfig(
        data_dir=str(tmp_path / "data_cli"),
        owner_only=True,
        owner_accounts=["web:b1"],
    )
    app_cli = OpenRookApp(config=cfg_cli)
    try:
        life_cli = app_cli.session_manager._life
        assert life_cli is not None
        # Neither web inbox (CLI app) nor console is running yet.
        assert life_cli._reachable("web:b1:owner") is False
        # When console is running, owner is reachable and deliver sends via console.
        console_sent: list[tuple[str, str, str]] = []

        async def fake_console_send(chat_id: str, user_id: str, msg: str) -> None:
            console_sent.append((chat_id, user_id, msg))

        app_cli._console = object()  # type: ignore[assignment]
        life_cli.senders["console"] = Channel(fake_console_send, lambda: app_cli._console is not None)
        assert life_cli._reachable("web:b1:owner") is True
        rep = asyncio.run(life_cli.deliver("web:b1:owner", "web:b1", "b1", "Console hello"))
        assert rep == {"via": "console", "status": "sent"}
        assert len(console_sent) == 1 and console_sent[0][2] == "Console hello"
    finally:
        asyncio.run(app_cli.session_manager.shutdown())


# ---------------------------------------------------------------------------
# 14. Review Finding 4: _active_owner_config, /chat & /ws overrides, already_linked conflict check
# ---------------------------------------------------------------------------


def test_finding4_overrides_and_already_linked_conflict_check(monkeypatch, tmp_path: Path):
    from pipeline import CognitivePipeline

    # Write a disk config with owner_only=True.
    disk_cfg = RuntimeConfig(
        data_dir=str(tmp_path / "disk_data"),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_chat_id="100",
        llm_backend="mock",
    )
    cfg_path = tmp_path / "runtime_config.yaml"
    disk_cfg.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))

    # (a) set_session_manager(owner_only=False) overrides disk owner_only=True on /chat, /ws, /v1/chat, /chat/status.
    mem_cfg = RuntimeConfig(
        data_dir=str(tmp_path / "mem_data"),
        owner_only=False,
        llm_backend="mock",
    )
    mgr_off = _make_manager(mem_cfg, reply="From session manager.")
    interface_api.set_session_manager(mgr_off)
    try:
        with TestClient(interface_api.app) as client:
            assert "owner_only" not in client.get("/chat/status", params={"user_id": "stranger"}).json()
            assert client.post("/chat", json={"message": "hi", "user_id": "stranger"}).status_code == 200
            assert client.post("/v1/chat", json={"message": "hi", "user_id": "stranger"}).status_code == 200
            with client.websocket_connect("/ws?user_id=stranger") as ws:
                ws.send_text(json.dumps({"user_id": "stranger", "chat_id": "c1", "message": "hi"}))
                assert json.loads(ws.receive_text())["response"] == "From session manager."
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr_off.shutdown())

    # (b) set_pipeline(...) works on /chat and /ws even when disk runtime_config.yaml has owner_only=True.
    pipe = CognitivePipeline(llm_backend=_make_backend(plain, reply="From pipeline override."))
    interface_api.set_pipeline(pipe)
    try:
        with TestClient(interface_api.app) as client:
            r_chat = client.post("/chat", json={"message": "hi", "user_id": "stranger"})
            assert r_chat.status_code == 200
            assert r_chat.json()["response"] == "From pipeline override."
            with client.websocket_connect("/ws?user_id=stranger") as ws:
                ws.send_text(json.dumps({"user_id": "stranger", "chat_id": "c1", "message": "hi"}))
                assert json.loads(ws.receive_text())["response"] == "From pipeline override."
    finally:
        interface_api.set_pipeline(None)
        pipe.close()

    # (c) admin_add_owner_account runs stored_person_conflict BEFORE returning already_linked=True.
    conflict_data = tmp_path / "conflict_data"
    cfg_conflict = RuntimeConfig(
        data_dir=str(conflict_data),
        owner_token=OWNER_TOKEN,
        owner_only=False,
        llm_backend="mock",
    )
    mgr_c = _make_manager(cfg_conflict)
    try:
        asyncio.run(mgr_c.handle_message("web", "b1", "c1", "owner b1"))
        asyncio.run(mgr_c.handle_message("web", "b2", "c1", "separate b2"))
    finally:
        asyncio.run(mgr_c.shutdown())
    hand_cfg = RuntimeConfig(
        data_dir=str(conflict_data),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_key="web:b1",
        owner_accounts=["web:b1", "web:b2"],
        llm_backend="mock",
    )
    _configure_app(monkeypatch, tmp_path, hand_cfg, None)
    with TestClient(interface_api.app) as client:
        res_409 = client.post(
            "/admin/owner/accounts",
            json={"account": "web:b2"},
            headers=OWNER_HEADERS,
        )
        assert res_409.status_code == 409
        assert "web:b2" in res_409.json()["detail"]


# ---------------------------------------------------------------------------
# 15. Re-check leftovers: _digest_backlog owner filtering & injected owner_key
# ---------------------------------------------------------------------------


def test_finding2_leftover_digest_backlog_skips_non_owner_when_owner_only_on(tmp_path: Path):
    from runtime.life_history import LifeHistoryStore

    data_dir = tmp_path / "data"

    class BacklogDigestBackend(ReadingBackend):
        def generate(self, system_prompt: str, user_message: str, **options: Any) -> str:
            if system_prompt.startswith("Interpret the supplied interaction episode"):
                return json.dumps({"summary": "Episode digested.", "confidence": 1.0, "self_updates": []})
            return super().generate(system_prompt, user_message, **options)

    def make_backlog_manager(cfg: RuntimeConfig) -> SessionManager:
        return SessionManager(
            config=cfg,
            backend_factory=lambda: BacklogDigestBackend(
                plain, drafts=("Noted.",), reviews=(passed(),),
            ),
        )

    # Seed pre-switch waiting rows: stranger first (oldest), then owner (newer).
    cfg_seed = RuntimeConfig(
        data_dir=str(data_dir),
        owner_only=False,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        autobiographical_learning=True,
        tools_enabled=False,
        llm_backend="mock",
    )
    with LifeHistoryStore(cfg_seed) as store:
        store.hold_pending_development(
            title="Stranger waiting episode",
            text='{"dialogue":[{"role":"user","content":"stranger secret"}]}',
            source_ref="session:stranger",
            participants=["OpenRook", "stranger"],
            metadata={
                "occurrence_id": "autobiography:stranger-old",
                "relationship": "web_stranger",
                "source_person": "web:stranger",
            },
            reason="offline",
        )
        store.hold_pending_development(
            title="Owner waiting episode",
            text='{"dialogue":[{"role":"user","content":"owner note"}]}',
            source_ref="session:100",
            participants=["OpenRook", "100"],
            metadata={
                "occurrence_id": "autobiography:owner-new",
                "relationship": "telegram_100",
                "source_person": "telegram:100",
            },
            reason="offline",
        )

    # With Owner only ON, an owner chat turn hitting _digest_backlog digests only owner's row.
    cfg_on = RuntimeConfig(
        data_dir=str(data_dir),
        owner_only=True,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        autobiographical_learning=True,
        tools_enabled=False,
        llm_backend="mock",
    )
    mgr_on = make_backlog_manager(cfg_on)
    try:
        asyncio.run(mgr_on.handle_message("web", "b1", "tab-1", "first owner turn"))
        owner_sess = mgr_on.active_sessions["telegram:100:owner"]
        assert owner_sess.last_debug is not None
        # The backlog is digested after the reply is handed over (Round H4).
        assert owner_sess.pipeline.complete_pending_development()
        backlog = (owner_sess.last_debug.self_development or {}).get("backlog") or []
        assert len(backlog) == 1
        assert backlog[0]["title"] == "Owner waiting episode"

        with LifeHistoryStore(cfg_on) as store:
            waiting = store.pending_development(status="waiting")
        assert [row["occurrence_id"] for row in waiting] == ["autobiography:stranger-old"]
        assert waiting[0]["attempts"] == 0
    finally:
        asyncio.run(mgr_on.shutdown())

    # With Owner only OFF, _digest_backlog behaves as before and digests the remaining row.
    cfg_off = RuntimeConfig(
        data_dir=str(data_dir),
        owner_only=False,
        owner_chat_id="100",
        owner_accounts=["web:b1"],
        autobiographical_learning=True,
        tools_enabled=False,
        llm_backend="mock",
    )
    mgr_off = make_backlog_manager(cfg_off)
    try:
        asyncio.run(mgr_off.handle_message("web", "other", "tab-2", "turn with owner only off"))
        other_sess = mgr_off.active_sessions["web:other:tab-2"]
        assert other_sess.last_debug is not None
        assert other_sess.pipeline.complete_pending_development()
        backlog_off = (other_sess.last_debug.self_development or {}).get("backlog") or []
        assert len(backlog_off) == 1
        assert backlog_off[0]["title"] == "Stranger waiting episode"
        with LifeHistoryStore(cfg_off) as store:
            assert store.pending_development(status="waiting") == []
    finally:
        asyncio.run(mgr_off.shutdown())


def test_finding3_leftover_injected_console_owner_key_preserved_across_routes(
    monkeypatch, tmp_path: Path,
):
    data_dir = tmp_path / "data_injected"
    disk_cfg = RuntimeConfig(
        data_dir=str(data_dir),
        owner_token=OWNER_TOKEN,
        owner_only=False,
        owner_key="",
        llm_backend="mock",
    )
    cfg_path = _configure_app(monkeypatch, tmp_path, disk_cfg, None)

    # Inject a SessionManager with no _source_path; a console turn pins owner_key in memory only.
    mem_cfg = RuntimeConfig(
        data_dir=str(data_dir),
        owner_token=OWNER_TOKEN,
        owner_only=True,
        owner_key="",
        llm_backend="mock",
    )
    mgr = _make_manager(mem_cfg, reply="Console pinned.")
    interface_api.set_session_manager(mgr)
    try:
        asyncio.run(mgr.handle_message("console", "user", "direct", "hello console"))
        assert mgr.config.owner_key == "console:user"
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_key == ""
        assert has_stored_person(mgr.config, "console:user") is True

        with TestClient(interface_api.app) as client:
            # 1. admin_add_owner_account uses mgr.config.owner_key for conflict check and saves it.
            r_add = client.post(
                "/admin/owner/accounts",
                json={"account": "web:b1"},
                headers=OWNER_HEADERS,
            )
            assert r_add.status_code == 200
            assert r_add.json()["owner_key"] == "console:user"
            assert RuntimeConfig.from_yaml(str(cfg_path)).owner_key == "console:user"

            # 2. DELETE /v1/users/web/b1 uses get_owner_config() (mgr.config) even if disk lacks owner_only/owner_key.
            disk_cfg.write_yaml(str(cfg_path))
            mgr.config.owner_only = True
            mgr.config.owner_accounts = ["web:b1"]
            mgr.config.owner_key = "console:user"
            r_del = client.delete("/v1/users/web/b1", headers=OWNER_HEADERS)
            assert r_del.status_code == 200
            assert r_del.json()["rel_key"] == "console:user"
            assert has_stored_person(mgr.config, "console:user") is False

            # 3. update_config (/config) uses mgr.config.owner_key for conflict check and saves it.
            asyncio.run(mgr.handle_message("console", "user", "direct", "hello again"))
            assert has_stored_person(mgr.config, "console:user") is True
            assert RuntimeConfig.from_yaml(str(cfg_path)).owner_key == ""
            r_upd = client.post(
                "/config",
                json={"owner_only": True, "owner_accounts": ["web:b2"]},
                headers=OWNER_HEADERS,
            )
            assert r_upd.status_code == 200
            saved = RuntimeConfig.from_yaml(str(cfg_path))
            assert saved.owner_key == "console:user"
            assert saved.owner_accounts == ["web:b2"]
    finally:
        interface_api.set_session_manager(None)
        asyncio.run(mgr.shutdown())
