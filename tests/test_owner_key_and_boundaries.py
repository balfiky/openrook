"""Tests for Task A1: owner token, chat status boundary, debug port, session end, Telegram, and owner reachability."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest
from starlette.websockets import WebSocketDisconnect
import yaml

from config import loader as config_loader
from core.types import ToolCapability, ToolCategory
import interface.api as interface_api
from interface import character_state
from interface import setup as setup_mod
from interface.api import app, set_pipeline, set_session_manager
from interface.client import OpenRookClient
from interface.errors import redact_error
from openrook_tools.heldout_eval.runner import ServerConfig, call_server
from openrook_tools.roleplay_eval.api import PublicAPI
from pipeline import CognitivePipeline
from runtime.app import OpenRookApp
from runtime.channels.telegram import TelegramChannel, TelegramConfig
from runtime.config import RuntimeConfig
from runtime.debug.api import create_debug_app
from runtime.llm.diagnostics import redact_llm_detail
from runtime.own_life import Channel
from runtime.research_store import ResearchStore
from runtime import security as runtime_security
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor
from tests._fakes import VaryingMockLLMBackend
from tests.support.auth import mark_setup_complete, owner_headers

ROOT = Path(__file__).resolve().parents[1]


def _setup_app(
    monkeypatch,
    tmp_path: Path,
    *,
    api_key: str = "",
    owner_token: str = "",
    llm_backend: str = "openai_compatible",
    llm_base_url: str = "http://localhost:11434/v1",
    llm_model: str = "local-model",
    setup_done: bool = False,
) -> tuple[Path, RuntimeConfig]:
    data_dir = tmp_path / "data"
    config = RuntimeConfig(
        data_dir=str(data_dir),
        api_key=api_key,
        owner_token=owner_token,
        llm_backend=llm_backend,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
    )
    cfg_path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(cfg_path))
    if setup_done:
        mark_setup_complete(data_dir)
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(cfg_path))
    monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
    config_loader.reset_config()
    set_pipeline(None)
    monkeypatch.setattr(
        interface_api,
        "create_llm_backend",
        lambda _cfg: VaryingMockLLMBackend(response="Hello back."),
    )
    set_session_manager(
        SessionManager(
            config=config,
            backend_factory=lambda: VaryingMockLLMBackend(response="Hello back."),
        )
    )
    return cfg_path, config


@pytest.fixture(autouse=True)
def _cleanup_api_globals():
    yield
    set_session_manager(None)
    set_pipeline(None)
    config_loader.reset_config()


# ---------------------------------------------------------------------------
# A.2 — Owner token auth, startup generation, scrubbing, setup, rotation
# ---------------------------------------------------------------------------


def test_owner_routes_refuse_missing_wrong_and_chat_tokens_and_empty_owner_token(monkeypatch, tmp_path):
    _setup_app(monkeypatch, tmp_path, api_key="chat-secret", owner_token="owner-secret", setup_done=True)
    client = TestClient(app)

    owner_targets = [
        ("get", "/admin/status", None),
        ("get", "/admin/config", None),
        ("get", "/study/entries", None),
        ("get", "/config", None),
        ("get", "/debug", None),
        ("get", "/v1/sessions", None),
        ("post", "/session/end", {"user_id": "u", "chat_id": "c"}),
        ("post", "/v1/sessions/end", {"user_id": "u"}),
    ]
    for method, path, body in owner_targets:
        kw = {"json": body} if body is not None else {}
        assert getattr(client, method)(path, **kw).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("wrong"), **kw).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("chat-secret"), **kw).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("owner-secret"), **kw).status_code != 401, path

    # Chat token still works for chat and is refused for owner routes; owner token is refused for chat.
    assert client.post("/chat", json={"message": "hi", "user_id": "u", "chat_id": "c"}).status_code == 401
    assert client.post(
        "/chat",
        json={"message": "hi", "user_id": "u", "chat_id": "c"},
        headers=owner_headers("owner-secret"),
    ).status_code == 401
    assert client.post(
        "/chat",
        json={"message": "hi", "user_id": "u", "chat_id": "c"},
        headers=owner_headers("chat-secret"),
    ).status_code == 200

    # Empty owner_token never opens owner routes and never falls back to chat api_key.
    _setup_app(monkeypatch, tmp_path, api_key="chat-secret", owner_token="", setup_done=True)
    for method, path, body in owner_targets:
        kw = {"json": body} if body is not None else {}
        assert getattr(client, method)(path, **kw).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("chat-secret"), **kw).status_code == 401, path


def test_setup_install_without_owner_token_generates_one_on_start_and_never_logs_or_leaks_it(
    monkeypatch, tmp_path, caplog,
):
    cfg_path, _ = _setup_app(monkeypatch, tmp_path, api_key="chat-secret", owner_token="", setup_done=True)

    with caplog.at_level(logging.INFO):
        with TestClient(app) as client:
            saved = RuntimeConfig.from_yaml(str(cfg_path))
            token = saved.owner_token
            assert token and len(token) >= 32
            assert client.get("/admin/status").status_code == 401
            assert client.get("/admin/status", headers=owner_headers("chat-secret")).status_code == 401
            assert client.get("/admin/status", headers=owner_headers(token)).status_code == 200

    warning_lines = [r.getMessage() for r in caplog.records if "owner_token" in r.getMessage()]
    assert len(warning_lines) == 1
    assert str(cfg_path.resolve()) in warning_lines[0]
    assert token not in caplog.text

    # Second startup preserves the persisted token and does not generate or log a new one.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        with TestClient(app):
            assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == token
    assert not [r for r in caplog.records if "Generated an owner token" in r.getMessage()]

    # Error scrubbing strips owner_token from tool errors and API/LLM error details.
    scrub_cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=token, tools_enabled=True)
    assert token not in redact_llm_detail(f"Authorization: Bearer {token} failed", scrub_cfg)
    assert token not in redact_error(f"Bearer {token} leaked", scrub_cfg)
    executor = create_tool_executor(scrub_cfg)
    from core.types import ToolCapability, ToolCategory
    executor.registry.register(ToolCapability(name="test.boom", description="boom", category=ToolCategory.READ_ONLY))
    executor.register_handler("test.boom", lambda _args: (_ for _ in ()).throw(RuntimeError(f"leaked {token} here")))
    result = executor.execute("test.boom", {})
    assert not result.success
    assert token not in (result.error or "")


def test_console_main_generates_owner_token_on_start_for_setup_install_without_logging_it(
    monkeypatch, tmp_path, caplog, capsys,
):
    import main as console_main

    data_dir = tmp_path / "data"
    mark_setup_complete(data_dir)
    cfg_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(data_dir), llm_backend="codex", owner_token="").write_yaml(str(cfg_path))
    monkeypatch.setattr(sys, "argv", ["openrook", "--config", str(cfg_path)])
    monkeypatch.setattr(console_main, "OpenRookApp", lambda config: SimpleNamespace(run=AsyncMock()))

    with caplog.at_level(logging.INFO):
        console_main.main()

    token = RuntimeConfig.from_yaml(str(cfg_path)).owner_token
    assert token and len(token) >= 32
    captured = capsys.readouterr()
    assert token not in caplog.text
    assert token not in captured.out
    assert token not in captured.err


def test_web_main_generates_owner_token_on_start_for_setup_install_without_logging_it(
    monkeypatch, tmp_path, caplog, capsys,
):
    import uvicorn

    data_dir = tmp_path / "data"
    mark_setup_complete(data_dir)
    cfg_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(data_dir), llm_backend="codex", owner_token="").write_yaml(str(cfg_path))
    monkeypatch.setattr(sys, "argv", ["openrook-web", "--config", str(cfg_path)])
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)

    with caplog.at_level(logging.INFO):
        interface_api.main()

    token = RuntimeConfig.from_yaml(str(cfg_path)).owner_token
    assert token and len(token) >= 32
    captured = capsys.readouterr()
    assert token not in caplog.text
    assert token not in captured.out
    assert token not in captured.err


def test_brand_new_install_can_complete_browser_setup_and_ends_with_owner_token(monkeypatch, tmp_path):
    cfg_path, _ = _setup_app(
        monkeypatch,
        tmp_path,
        api_key="",
        owner_token="",
        llm_backend="auto",
        llm_base_url="",
        llm_model="",
        setup_done=False,
    )

    with TestClient(app) as client:
        # Startup must not invent a token before setup runs.
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == ""
        status = client.get("/chat/status")
        assert status.status_code == 200
        assert status.json()["setup_required"] is True

        # Non-setup owner routes stay closed even before setup completes.
        for method, path, body in (
            ("get", "/admin/status", None),
            ("get", "/study/entries", None),
            ("get", "/admin/diagnostics", None),
            ("get", "/v1/sessions", None),
            ("get", "/config", None),
            ("get", "/debug", None),
            ("post", "/admin/owner-token/rotate", None),
            ("post", "/session/end", {"user_id": "u", "chat_id": "c"}),
            ("post", "/v1/sessions/end", {"user_id": "u"}),
        ):
            kw = {"json": body} if body is not None else {}
            assert getattr(client, method)(path, **kw).status_code == 401, path

        # Browser wizard steps succeed without a token before setup completes.
        assert client.get("/admin/config").status_code == 200
        presets = client.get("/admin/soul/presets")
        assert presets.status_code == 200 and presets.json()["presets"]
        save_llm = client.post(
            "/admin/config",
            json={
                "llm_backend": "openai_compatible",
                "llm_base_url": "http://localhost:11434/v1",
                "llm_model": "local-model",
            },
        )
        assert save_llm.status_code == 200
        assert "generated_owner_token" not in save_llm.json()
        save_soul = client.post(
            "/admin/soul",
            json={
                "name": "Wren",
                "identity": "Wren is a test character.",
                "voice": "plain",
                "core_values": {"honesty": 0.8},
                "initial_traits": {"curiosity": 0.7},
            },
        )
        assert save_soul.status_code == 200

        # Finishing the wizard generates and persists the owner token and shows it once.
        finished = client.post(
            "/admin/config",
            json={"setup_completed": True, "consent_acknowledged": True},
        )
        assert finished.status_code == 200
        payload = finished.json()
        token = payload.get("generated_owner_token", "")
        assert token and len(token) >= 32
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == token
        assert payload["setup"]["completed"] is True

        # Afterwards, setup_required is False and /admin/config refuses unauthenticated calls.
        after_status = client.get("/chat/status").json()
        assert after_status == {"name": "Wren", "ready": True, "setup_required": False}
        assert client.get("/admin/config").status_code == 401
        authed_cfg = client.get("/admin/config", headers=owner_headers(token))
        assert authed_cfg.status_code == 200
        assert "generated_owner_token" not in authed_cfg.json()
        assert token not in authed_cfg.text


def test_setup_window_allows_soul_draft_without_token_and_refuses_after_setup(monkeypatch, tmp_path):
    cfg_path, _ = _setup_app(
        monkeypatch,
        tmp_path,
        api_key="",
        owner_token="",
        llm_backend="auto",
        llm_base_url="",
        llm_model="",
        setup_done=False,
    )

    class _DraftBackend:
        def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
            return json.dumps({
                "schema_version": 2,
                "character_seed": 0,
                "name": "Maren",
                "identity": "A quiet archivist.",
                "voice": "Plain.",
                "relational_stance": "Equals.",
                "growth_policy": "Values hold steady.",
                "likes": ["old books"],
                "dislikes": ["haste"],
                "boundaries": ["Be honest."],
                "core_values": {"honesty": 0.9},
                "initial_traits": {"calm": 0.8},
                "dispositions": {"pride": 0.6, "patience": 0.7, "forgiveness": 0.5, "assertiveness": 0.6},
                "self_preservation": 0.7,
                "spontaneity": 0.4,
                "drives": {"curiosity": 0.7},
                "interests": [],
                "opinions": [],
            })

        def close(self) -> None:
            return None

    monkeypatch.setattr(interface_api, "create_llm_backend", lambda _cfg: _DraftBackend())

    with TestClient(app) as client:
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == ""
        save_llm = client.post(
            "/admin/config",
            json={
                "llm_backend": "openai_compatible",
                "llm_base_url": "http://localhost:11434/v1",
                "llm_model": "local-model",
            },
        )
        assert save_llm.status_code == 200
        draft_res = client.post(
            "/admin/soul/draft",
            json={"description": "A quiet archivist who cares about ledgers."},
        )
        assert draft_res.status_code == 200
        assert draft_res.json()["draft"]["name"] == "Maren"

        finished = client.post(
            "/admin/config",
            json={"setup_completed": True, "consent_acknowledged": True},
        )
        assert finished.status_code == 200
        token = finished.json().get("generated_owner_token", "")
        assert token and RuntimeConfig.from_yaml(str(cfg_path)).owner_token == token

        refused = client.post(
            "/admin/soul/draft",
            json={"description": "A quiet archivist who cares about ledgers."},
        )
        assert refused.status_code == 401


def test_cli_setup_generates_owner_token_and_shows_it_once(tmp_path):
    cfg_path = tmp_path / "runtime_config.yaml"
    answers = ["", "2", "", "", "local-test-model", "n", "n", "n", "Wren", "2", ""]
    outputs: list[str] = []
    queue = iter(answers)
    setup_mod._run_terminal_setup(
        config_path=cfg_path,
        data_dir="data",
        force=False,
        input_fn=lambda _prompt: next(queue),
        output_fn=outputs.append,
        environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")},
    )
    saved = RuntimeConfig.from_yaml(str(cfg_path))
    assert saved.owner_token and len(saved.owner_token) >= 32
    joined = "\n".join(outputs)
    assert saved.owner_token in joined
    assert "shown once" in joined.lower()

    # Re-running setup when owner_token is already present keeps it and does not print a new token.
    outputs2: list[str] = []
    queue2 = iter(answers)
    setup_mod._run_terminal_setup(
        config_path=cfg_path,
        data_dir="data",
        force=False,
        input_fn=lambda _prompt: next(queue2),
        output_fn=outputs2.append,
        environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")},
    )
    assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == saved.owner_token
    assert saved.owner_token not in "\n".join(outputs2)


def test_owner_token_rotation_replaces_token_and_token_cannot_be_cleared(monkeypatch, tmp_path):
    cfg_path, _ = _setup_app(
        monkeypatch,
        tmp_path,
        api_key="chat-secret",
        owner_token="initial-owner-token",
        setup_done=True,
    )
    with TestClient(app) as client:
        # Rotate refuses missing, wrong, and chat tokens.
        assert client.post("/admin/owner-token/rotate").status_code == 401
        assert client.post("/admin/owner-token/rotate", headers=owner_headers("wrong")).status_code == 401
        assert client.post("/admin/owner-token/rotate", headers=owner_headers("chat-secret")).status_code == 401

        rotated = client.post("/admin/owner-token/rotate", headers=owner_headers("initial-owner-token"))
        assert rotated.status_code == 200
        new_token = rotated.json()["owner_token"]
        assert new_token and new_token != "initial-owner-token" and len(new_token) >= 32
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == new_token

        # Old token immediately stops working; new token works.
        assert client.get("/admin/status", headers=owner_headers("initial-owner-token")).status_code == 401
        assert client.post("/admin/owner-token/rotate", headers=owner_headers("initial-owner-token")).status_code == 401
        assert client.get("/admin/status", headers=owner_headers(new_token)).status_code == 200

        # Cannot clear via clear_owner_token or blank string.
        assert not hasattr(interface_api.ConfigUpdateRequest.model_fields, "clear_owner_token")
        assert "clear_owner_token" not in interface_api.ConfigUpdateRequest.model_fields
        resp = client.post(
            "/admin/config",
            json={"clear_owner_token": True, "owner_token": "   "},
            headers=owner_headers(new_token),
        )
        assert resp.status_code == 200
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == new_token

        # Owner can still set an explicit typed token through settings.
        typed = client.post(
            "/admin/config",
            json={"owner_token": "owner-chosen-token-1234"},
            headers=owner_headers(new_token),
        )
        assert typed.status_code == 200
        assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == "owner-chosen-token-1234"
        assert client.get("/admin/status", headers=owner_headers(new_token)).status_code == 401
        assert client.get("/admin/status", headers=owner_headers("owner-chosen-token-1234")).status_code == 200

    # Admin UI has rotation button and no clear_owner_token control.
    admin_html = (ROOT / "interface/static/admin.html").read_text(encoding="utf-8")
    admin_js = (ROOT / "interface/static/admin.js").read_text(encoding="utf-8")
    assert "rotateOwnerTokenBtn" in admin_js and "/admin/owner-token/rotate" in admin_js
    assert "clear_owner_token" not in admin_html and "clear_owner_token" not in admin_js


# ---------------------------------------------------------------------------
# A.3 — Chat status route returns only name, readiness, and setup_required
# ---------------------------------------------------------------------------


def test_chat_status_returns_only_name_ready_and_setup_required_without_auth(monkeypatch, tmp_path):
    cfg_path, config = _setup_app(
        monkeypatch,
        tmp_path,
        api_key="chat-secret-xyz",
        owner_token="owner-secret-xyz",
        setup_done=True,
    )
    config.llm_api_key = "provider-secret-xyz"
    config.telegram_token = "999:telegram-secret-xyz"
    config.write_yaml(str(cfg_path))
    soul_dir = tmp_path / "identity"
    soul_dir.mkdir(parents=True, exist_ok=True)
    (soul_dir / "soul.yaml").write_text(
        yaml.safe_dump({
            "soul": {
                "name": "Mira",
                "identity": "Private authored identity sentence.",
                "voice": "Private voice description.",
                "core_values": {"honesty": 0.9},
                "boundaries": ["Private boundary text."],
            }
        }),
        encoding="utf-8",
    )
    config_loader.reset_config()

    with TestClient(app) as client:
        resp = client.get("/chat/status")
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"name", "ready", "setup_required"}
        assert data == {"name": "Mira", "ready": True, "setup_required": False}
        body = resp.text
        for forbidden in (
            "chat-secret-xyz",
            "owner-secret-xyz",
            "provider-secret-xyz",
            "telegram-secret-xyz",
            "Private authored identity",
            "Private voice",
            "Private boundary",
            "honesty",
            "localhost:11434",
            "local-model",
        ):
            assert forbidden not in body, forbidden


# ---------------------------------------------------------------------------
# A.5 — Both session-end routes refuse the chat token
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path,body", [
    ("/session/end", {"user_id": "alice", "chat_id": "c1"}),
    ("/v1/sessions/end", {"user_id": "alice", "chat_id": "c1"}),
])
def test_session_end_routes_refuse_chat_token_and_accept_owner_token(monkeypatch, tmp_path, path, body):
    _setup_app(monkeypatch, tmp_path, api_key="chat-token", owner_token="owner-token", setup_done=True)
    with TestClient(app) as client:
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers=owner_headers("chat-token")).status_code == 401
        assert client.post(path, json=body, headers=owner_headers("wrong")).status_code == 401
        ok = client.post(path, json=body, headers=owner_headers("owner-token"))
        assert ok.status_code == 200


# ---------------------------------------------------------------------------
# A.4 — Debug port requires owner token (and non-loopback check uses it)
# ---------------------------------------------------------------------------


def test_debug_app_refuses_chat_token_and_empty_owner_token_and_accepts_owner_token(tmp_path):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        api_key="chat-token",
        owner_token="owner-token",
    )
    manager = SessionManager(cfg, backend_factory=lambda: VaryingMockLLMBackend(response="ok"))
    debug_app = create_debug_app(manager, owner_token_getter=lambda: cfg.owner_token)
    client = TestClient(debug_app)

    for method, path in (
        ("get", "/sessions"),
        ("get", "/sessions/web:u:c/debug"),
        ("post", "/sessions/web:u:c/reset"),
    ):
        assert getattr(client, method)(path).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("chat-token")).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("wrong")).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("owner-token")).status_code in (200, 404), path
    assert client.get("/sessions", headers=owner_headers("owner-token")).status_code == 200

    # Empty owner_token refuses even with api_key set.
    cfg.owner_token = ""
    for method, path in (
        ("get", "/sessions"),
        ("get", "/sessions/web:u:c/debug"),
        ("post", "/sessions/web:u:c/reset"),
    ):
        assert getattr(client, method)(path).status_code == 401, path
        assert getattr(client, method)(path, headers=owner_headers("chat-token")).status_code == 401, path


def test_debug_server_refuses_non_loopback_without_owner_token_even_when_api_key_set(tmp_path):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        debug_host="0.0.0.0",
        api_key="chat-token-only",
        owner_token="",
    )
    app_runner = OpenRookApp(cfg)
    with pytest.raises(RuntimeError, match="owner_token"):
        asyncio.run(app_runner._start_debug_server())


# ---------------------------------------------------------------------------
# A.6 — Telegram owner commands and help in groups vs private chat
# ---------------------------------------------------------------------------


class _FakeTGClient:
    def __init__(self):
        self.sent: list[tuple[int, str]] = []

    async def send_message(self, chat_id: int, text: str, **_kwargs):
        self.sent.append((chat_id, text))

    async def send_typing(self, chat_id: int):
        pass


def _tg_update(update_id: int, user_id: int, chat_id: int, text: str, chat_type: str) -> dict:
    return {
        "update_id": update_id,
        "message": {
            "from": {"id": user_id},
            "chat": {"id": chat_id, "type": chat_type},
            "text": text,
        },
    }


OWNER_TG_COMMANDS = (
    "/why",
    "/state",
    "/debug",
    "/status",
    "/mental",
    "/mood",
    "/persona",
    "/memory",
    "/loops",
    "/repair",
    "/new",
    "/reset",
)


@pytest.mark.parametrize("chat_type", ["group", "supergroup"])
def test_telegram_owner_commands_in_group_produce_no_inner_state_and_do_not_reset(tmp_path, chat_type):
    async def run():
        cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_chat_id="100")
        manager = SessionManager(cfg, backend_factory=lambda: VaryingMockLLMBackend(response="Fine."))
        tg_client = _FakeTGClient()
        channel = TelegramChannel(tg_client, manager, TelegramConfig(token="tok", allowlist=set()))
        try:
            # Start a real group session first so state/session exist.
            await channel.handle_update(_tg_update(1, 100, -500, "hello group", chat_type))
            group_key = "telegram:100:-500"
            assert group_key in manager.active_sessions

            for idx, cmd in enumerate(OWNER_TG_COMMANDS, start=2):
                tg_client.sent.clear()
                await channel.handle_update(_tg_update(idx, 100, -500, cmd, chat_type))
                assert len(tg_client.sent) == 1
                reply = tg_client.sent[0][1]
                assert "private chat" in reply.lower(), (cmd, reply)
                low = reply.lower()
                for leak in ("energy", "valence", "arousal", "emotion", "memory", "session", "decision", "reset"):
                    assert leak not in low, (cmd, leak, reply)
                assert group_key in manager.active_sessions, cmd
        finally:
            await manager.shutdown()

    asyncio.run(run())



def test_telegram_help_lists_owner_commands_only_to_owner_in_private(tmp_path):
    async def run():
        cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_chat_id="100")
        manager = SessionManager(cfg, backend_factory=lambda: VaryingMockLLMBackend(response="Fine."))
        tg_client = _FakeTGClient()
        channel = TelegramChannel(tg_client, manager, TelegramConfig(token="tok", allowlist=set()))
        try:
            # 1. Owner in a group: no owner commands in help, start, or unknown command.
            for idx, cmd in enumerate(("/help", "/commands", "/start", "/notacommand"), start=1):
                tg_client.sent.clear()
                await channel.handle_update(_tg_update(idx, 100, -500, cmd, "group"))
                reply = tg_client.sent[0][1]
                for owner_cmd in OWNER_TG_COMMANDS:
                    assert owner_cmd not in reply, (cmd, owner_cmd, reply)

            # 2. Non-owner in private: no owner commands listed.
            for idx, cmd in enumerate(("/help", "/commands", "/start", "/notacommand"), start=10):
                tg_client.sent.clear()
                await channel.handle_update(_tg_update(idx, 200, 200, cmd, "private"))
                reply = tg_client.sent[0][1]
                for owner_cmd in OWNER_TG_COMMANDS:
                    assert owner_cmd not in reply, (cmd, owner_cmd, reply)

            # 3. Owner in private: all owner commands listed.
            tg_client.sent.clear()
            await channel.handle_update(_tg_update(20, 100, 100, "/help", "private"))
            owner_help = tg_client.sent[0][1]
            for owner_cmd in OWNER_TG_COMMANDS:
                assert owner_cmd in owner_help, (owner_cmd, owner_help)
        finally:
            await manager.shutdown()

    asyncio.run(run())



# ---------------------------------------------------------------------------
# A.12 — Owner is reachable in OwnLife.people() from day one
# ---------------------------------------------------------------------------


def test_owner_appears_among_reachable_people_when_owner_chat_configured_and_nobody_chatted(tmp_path):
    async def run():
        cfg = RuntimeConfig(
            data_dir=str(tmp_path / "data"),
            owner_chat_id="555123",
            telegram_token="123456:fake-bot-token",
        )
        manager = SessionManager(cfg, backend_factory=lambda: VaryingMockLLMBackend(response="Fine."))
        life = manager._life
        now = 1_700_000_000.0
        try:
            # Before Telegram channel is marked running, owner is listed with reachable=False.
            people_offline, _matters, records_offline = life.people(now)
            assert len(people_offline) == 1
            assert people_offline[0].key == "telegram:555123:555123"
            assert people_offline[0].name == "555123"
            assert people_offline[0].reachable is False
            assert "telegram:555123" in records_offline

            # With Telegram running, owner is reachable without having chatted first.
            async def fake_send(_chat_id: str, _user_id: str, _text: str) -> None:
                return None

            life.senders["telegram"] = Channel(fake_send, lambda: True)
            people_online, _matters, _records = life.people(now)
            assert len(people_online) == 1
            assert people_online[0].key == "telegram:555123:555123"
            assert people_online[0].reachable is True

            # Once the owner chats, their stored record is returned (not duplicated).
            await manager.handle_message("telegram", "555123", "555123", "Hello there.")
            people_after_chat, _matters, records_after = life.people(now + 10.0)
            assert len(people_after_chat) == 1
            assert people_after_chat[0].key == "telegram:555123:555123"
            assert list(records_after) == ["telegram:555123"]
        finally:
            await manager.shutdown()

    asyncio.run(run())



@pytest.mark.parametrize(
    ("owner_chat_id", "telegram_token"),
    [
        ("", "123456:fake-bot-token"),
        ("555123", ""),
        ("", ""),
    ],
)
def test_owner_not_listed_in_people_without_both_owner_chat_id_and_telegram_token(
    tmp_path, owner_chat_id, telegram_token,
):
    async def run():
        cfg = RuntimeConfig(
            data_dir=str(tmp_path / "data"),
            owner_chat_id=owner_chat_id,
            telegram_token=telegram_token,
        )
        manager = SessionManager(cfg, backend_factory=lambda: VaryingMockLLMBackend(response="Fine."))
        try:
            people, _matters, records = manager._life.people(1_700_000_000.0)
            assert people == () and records == {}
        finally:
            await manager.shutdown()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Follow-up fixes: UTF-8 comparison, setup window / on-request token,
# unwritable config, ~ config path, full executor scrubbing, research records,
# and client header separation
# ---------------------------------------------------------------------------


def test_non_ascii_tokens_are_refused_cleanly_on_http_ws_and_debug(monkeypatch, tmp_path):
    _setup_app(
        monkeypatch,
        tmp_path,
        api_key="chat-ascii-key",
        owner_token="owner-ascii-key",
        setup_done=True,
    )
    non_ascii_header = [(b"authorization", "Bearer caf\u00e9-token".encode("utf-8"))]
    non_ascii_latin1 = [(b"authorization", "Bearer caf\u00e9-token".encode("latin-1"))]

    with TestClient(app) as client:
        # HTTP owner routes: non-ASCII bearer header -> 401 (never 500)
        for path in ("/admin/status", "/study/entries", "/v1/sessions"):
            assert client.get(path, headers=non_ascii_header).status_code == 401, path
            assert client.get(path, headers=non_ascii_latin1).status_code == 401, path

        # HTTP chat routes with key set: non-ASCII bearer header -> 401 (never 500)
        assert client.post(
            "/chat", json={"message": "hi"}, headers=non_ascii_header,
        ).status_code == 401
        assert client.post(
            "/v1/chat", json={"message": "hi"}, headers=non_ascii_latin1,
        ).status_code == 401

        # WebSocket: non-ASCII token in handshake header closes with 1008
        with pytest.raises(WebSocketDisconnect) as ws_hdr_exc:
            with client.websocket_connect(
                "/ws", headers={"authorization": "Bearer caf\u00e9-token".encode("utf-8")},
            ) as ws:
                ws.receive_text()
        assert ws_hdr_exc.value.code == 1008

        # WebSocket: non-ASCII token in first JSON frame closes with 1008
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"token": "caf\u00e9-\u2603", "message": "hi"}))
            with pytest.raises(WebSocketDisconnect) as ws_frame_exc:
                ws.receive_text()
            assert ws_frame_exc.value.code == 1008

    # Debug app: non-ASCII header against ASCII token and ASCII header against non-ASCII token
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "debug_data"),
        owner_token="debug-ascii-token",
    )
    manager = SessionManager(cfg, backend_factory=lambda: VaryingMockLLMBackend(response="ok"))
    debug_client = TestClient(create_debug_app(manager, owner_token_getter=lambda: cfg.owner_token))
    assert debug_client.get("/sessions", headers=non_ascii_header).status_code == 401
    assert debug_client.get("/sessions", headers=non_ascii_latin1).status_code == 401
    cfg.owner_token = "t\u00f6k\u00ebn-\u2603"
    assert debug_client.get("/sessions", headers=owner_headers("wrong-ascii")).status_code == 401

    # Also verify non-ASCII expected tokens in config on HTTP + WS
    _setup_app(
        monkeypatch,
        tmp_path / "unicode_expected",
        api_key="ch\u00e4t-\u2603",
        owner_token="\u00f6wner-\u2603",
        setup_done=True,
    )
    with TestClient(app) as client:
        assert client.get("/admin/status", headers=owner_headers("wrong-ascii")).status_code == 401
        assert client.post(
            "/chat", json={"message": "hi"}, headers=owner_headers("wrong-ascii"),
        ).status_code == 401
        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"token": "wrong-ascii", "message": "hi"}))
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_text()
            assert exc.value.code == 1008


def test_lived_install_without_admin_state_or_token_locks_setup_and_generates_token(
    monkeypatch, tmp_path, caplog,
):
    # Case 1: running brand-new install, wizard dismissed and chatted (NO restart).
    cfg_path, config = _setup_app(
        monkeypatch,
        tmp_path / "live_no_restart",
        api_key="",
        owner_token="",
        llm_backend="auto",
        llm_base_url="",
        llm_model="",
        setup_done=False,
    )
    data_dir = Path(config.data_dir)

    with caplog.at_level(logging.INFO):
        with TestClient(app) as client:
            # Untouched install has no token after start.
            assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == ""
            assert client.get("/chat/status").json()["setup_required"] is True

            # Wizard dismissed -> user chats -> character has now lived, still no admin_state.json.
            chat_resp = client.post("/chat", json={"message": "Hello there.", "user_id": "alice", "chat_id": "c1"})
            assert chat_resp.status_code == 200
            assert not (data_dir / "admin_state.json").exists()
            assert character_state.has_lived(str(data_dir))
            assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == ""
            assert client.get("/chat/status").json()["setup_required"] is False

            # First refused owner/setup request generates and saves a token without returning it.
            caplog.clear()
            first = client.post(
                "/admin/soul",
                json={"name": "Intruder", "identity": "Trying to overwrite."},
            )
            assert first.status_code == 401
            detail = first.json()["detail"].lower()
            assert "configuration file" in detail or "owner_token" in detail
            generated = RuntimeConfig.from_yaml(str(cfg_path)).owner_token
            assert generated and len(generated) >= 32
            assert generated not in first.text

            warn_lines = [r.getMessage() for r in caplog.records if "owner_token" in r.getMessage()]
            assert len(warn_lines) == 1
            assert str(cfg_path.resolve()) in warn_lines[0]
            assert generated not in caplog.text

            # Subsequent setup/owner requests stay refused without the token and work with it.
            assert client.get("/admin/config").status_code == 401
            assert client.post("/admin/config", json={"llm_model": "other"}).status_code == 401
            assert client.get("/admin/config", headers=owner_headers(generated)).status_code == 200
            assert client.get("/admin/status", headers=owner_headers(generated)).status_code == 200

    # Case 2: restart on a lived install with no admin_state.json and no token generates one on start.
    cfg_path2, config2 = _setup_app(
        monkeypatch,
        tmp_path / "lived_on_start",
        api_key="",
        owner_token="",
        llm_backend="auto",
        llm_base_url="",
        llm_model="",
        setup_done=False,
    )
    # Seed a lived character folder (no admin_state.json).
    person_dir = Path(config2.data_dir) / "web_alice"
    person_dir.mkdir(parents=True, exist_ok=True)
    (person_dir / "engine_state.json").write_text("{}", encoding="utf-8")
    assert character_state.has_lived(config2.data_dir)
    assert not (Path(config2.data_dir) / "admin_state.json").exists()

    caplog.clear()
    with caplog.at_level(logging.INFO):
        with TestClient(app) as client:
            start_token = RuntimeConfig.from_yaml(str(cfg_path2)).owner_token
            assert start_token and len(start_token) >= 32
            assert client.get("/admin/config").status_code == 401
            assert client.post(
                "/admin/soul", json={"name": "Nope", "identity": "Refused."},
            ).status_code == 401
            assert client.get("/admin/config", headers=owner_headers(start_token)).status_code == 200

    assert start_token not in caplog.text
    assert any(str(cfg_path2.resolve()) in r.getMessage() for r in caplog.records)


def test_hand_configured_install_gets_token_on_start_while_untouched_wizard_stays_open(
    monkeypatch, tmp_path, caplog,
):
    # Hand-configured install (never lived, no admin_state.json, no token) gets a token on start.
    cfg_path, config = _setup_app(
        monkeypatch,
        tmp_path / "hand_configured",
        api_key="",
        owner_token="",
        llm_backend="openai_compatible",
        llm_base_url="http://localhost:11434/v1",
        llm_model="local-model",
        setup_done=False,
    )
    assert not (Path(config.data_dir) / "admin_state.json").exists()
    assert not character_state.has_lived(config.data_dir)

    with caplog.at_level(logging.INFO):
        with TestClient(app) as client:
            token = RuntimeConfig.from_yaml(str(cfg_path)).owner_token
            assert token and len(token) >= 32
            assert client.get("/admin/config").status_code == 401
            assert client.post(
                "/admin/soul", json={"name": "Blocked", "identity": "Needs token."},
            ).status_code == 401
            assert client.get("/admin/config", headers=owner_headers(token)).status_code == 200
    assert token not in caplog.text
    assert any(str(cfg_path.resolve()) in r.getMessage() for r in caplog.records)

    # Untouched default install does NOT get a token on start and its multi-step wizard works.
    cfg_path2, _ = _setup_app(
        monkeypatch,
        tmp_path / "untouched_default",
        api_key="",
        owner_token="",
        llm_backend="auto",
        llm_base_url="",
        llm_model="",
        setup_done=False,
    )
    with TestClient(app) as client:
        assert RuntimeConfig.from_yaml(str(cfg_path2)).owner_token == ""
        assert client.get("/chat/status").json()["setup_required"] is True
        # Step 2 (LLM) changes config so it is no longer untouched default; wizard steps must keep working.
        assert client.post(
            "/admin/config",
            json={
                "llm_backend": "openai_compatible",
                "llm_base_url": "http://localhost:11434/v1",
                "llm_model": "local-model",
            },
        ).status_code == 200
        # Step 3 (Runtime/Tools)
        assert client.post("/admin/config", json={"tools_enabled": True}).status_code == 200
        # Step 4 (Soul)
        assert client.post(
            "/admin/soul",
            json={"name": "Lark", "identity": "A curious test character."},
        ).status_code == 200
        # Step 6 (Finish)
        finished = client.post(
            "/admin/config",
            json={"setup_completed": True, "consent_acknowledged": True},
        )
        assert finished.status_code == 200
        wiz_token = finished.json().get("generated_owner_token", "")
        assert wiz_token and len(wiz_token) >= 32
        assert RuntimeConfig.from_yaml(str(cfg_path2)).owner_token == wiz_token
        assert client.get("/admin/config").status_code == 401
        assert client.get("/admin/config", headers=owner_headers(wiz_token)).status_code == 200


def test_unwritable_config_does_not_crash_keeps_owner_area_closed_and_preserves_token_on_rotation(
    monkeypatch, tmp_path, caplog,
):
    generated_candidates: list[str] = []
    real_generate = runtime_security.generate_owner_token

    def spy_generate() -> str:
        tok = real_generate()
        generated_candidates.append(tok)
        return tok

    monkeypatch.setattr(runtime_security, "generate_owner_token", spy_generate)
    monkeypatch.setattr("interface.routes_admin_config.generate_owner_token", spy_generate)

    # Part 1: unwritable config on start (setup completed, no owner_token).
    cfg_path, _ = _setup_app(
        monkeypatch,
        tmp_path / "unwritable_start",
        api_key="chat-secret",
        owner_token="",
        setup_done=True,
    )
    cfg_path.chmod(0o400)
    try:
        with caplog.at_level(logging.INFO):
            with TestClient(app) as client:
                # Start did not crash; token stays empty on disk and in memory.
                assert RuntimeConfig.from_yaml(str(cfg_path)).owner_token == ""
                assert interface_api.get_session_manager().config.owner_token == ""
                # Owner area stays closed (including setup routes and /v1).
                for method, path in (
                    ("get", "/admin/status"),
                    ("get", "/admin/config"),
                    ("get", "/study/entries"),
                    ("get", "/v1/sessions"),
                ):
                    resp = getattr(client, method)(path)
                    assert resp.status_code == 401, path
                    assert "saved under owner_token" not in resp.text
                    for cand in generated_candidates:
                        assert cand not in resp.text
        assert any(
            r.levelno >= logging.ERROR and str(cfg_path.resolve()) in r.getMessage()
            for r in caplog.records
        )
        for cand in generated_candidates:
            assert cand not in caplog.text
    finally:
        cfg_path.chmod(0o600)

    # Part 2: unwritable config on rotation fails and old token keeps working.
    generated_candidates.clear()
    caplog.clear()
    cfg_path2, _ = _setup_app(
        monkeypatch,
        tmp_path / "unwritable_rotate",
        api_key="chat-secret",
        owner_token="existing-owner-token",
        setup_done=True,
    )
    cfg_path2.chmod(0o400)
    try:
        with caplog.at_level(logging.INFO):
            with TestClient(app) as client:
                rot = client.post(
                    "/admin/owner-token/rotate",
                    headers=owner_headers("existing-owner-token"),
                )
                assert rot.status_code >= 500
                assert str(cfg_path2.resolve()) in rot.text
                for cand in generated_candidates:
                    assert cand not in rot.text
                assert "existing-owner-token" not in rot.text

                # Old token stays on disk and continues working; candidate does not.
                assert RuntimeConfig.from_yaml(str(cfg_path2)).owner_token == "existing-owner-token"
                assert client.get(
                    "/admin/status", headers=owner_headers("existing-owner-token"),
                ).status_code == 200
                for cand in generated_candidates:
                    assert client.get(
                        "/admin/status", headers=owner_headers(cand),
                    ).status_code == 401
        assert any(
            r.levelno >= logging.ERROR and str(cfg_path2.resolve()) in r.getMessage()
            for r in caplog.records
        )
        for cand in generated_candidates:
            assert cand not in caplog.text
        assert "existing-owner-token" not in caplog.text
    finally:
        cfg_path2.chmod(0o600)


def test_web_main_config_with_tilde_writes_token_to_loaded_file(monkeypatch, tmp_path):
    import uvicorn

    fake_home = tmp_path / "home"
    workdir = tmp_path / "workdir"
    fake_home.mkdir()
    workdir.mkdir()
    data_dir = fake_home / "rook_data"
    mark_setup_complete(data_dir)
    cfg_path = fake_home / "custom_rook.yaml"
    RuntimeConfig(
        data_dir=str(data_dir),
        llm_backend="openai_compatible",
        llm_base_url="http://localhost:11434/v1",
        llm_model="local-model",
        owner_token="",
    ).write_yaml(str(cfg_path))

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.chdir(workdir)
    monkeypatch.setattr(sys, "argv", ["openrook-web", "--config", "~/custom_rook.yaml"])
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)

    interface_api.main()

    resolved = str(cfg_path.resolve())
    assert interface_api.RUNTIME_CONFIG_PATH == resolved
    assert os.environ["OPENROOK_RUNTIME_CONFIG"] == resolved
    token = RuntimeConfig.from_yaml(resolved).owner_token
    assert token and len(token) >= 32
    assert not (workdir / "~").exists()


def test_rotation_scrubs_new_token_across_existing_chat_own_life_background_and_override_executors(
    monkeypatch, tmp_path,
):
    cfg_path, config = _setup_app(
        monkeypatch,
        tmp_path / "scrub_live",
        api_key="chat-secret",
        owner_token="initial-owner-token",
        setup_done=True,
    )
    config.tools_enabled = True
    config.write_yaml(str(cfg_path))

    manager = SessionManager(
        config=config,
        backend_factory=lambda: VaryingMockLLMBackend(response="Hello back."),
        tool_executor_factory=lambda: create_tool_executor(config),
    )
    set_session_manager(manager)

    secret_holder = {"token": "initial-owner-token"}

    def _register_boom(executor):
        executor.registry.register(
            ToolCapability(name="test.boom", description="boom", category=ToolCategory.READ_ONLY)
        )
        executor.register_handler(
            "test.boom",
            lambda _args: (_ for _ in ()).throw(
                RuntimeError(f"failed with {secret_holder['token']} inside")
            ),
        )

    with TestClient(app) as client:
        # 1. Existing chat session created before rotation.
        chat_resp = client.post(
            "/chat",
            json={"message": "Hi", "user_id": "alice", "chat_id": "c1"},
            headers=owner_headers("chat-secret"),
        )
        assert chat_resp.status_code == 200
        chat_session = manager.active_sessions["web:alice:c1"]
        chat_executor = chat_session.pipeline.tool_executor
        assert chat_executor is not None
        _register_boom(chat_executor)

        # 2. Own-life session created before rotation.
        life_pipeline = manager._life._life_pipeline()
        life_executor = life_pipeline.tool_executor
        assert life_executor is not None
        _register_boom(life_executor)

        # 3. Also attach a stub research background agent pipeline to verify its executor updates too.
        bg_executor = create_tool_executor(config)
        _register_boom(bg_executor)
        manager._agent = SimpleNamespace(
            config=RuntimeConfig(owner_token="initial-owner-token"),
            _background=SimpleNamespace(tool_executor=bg_executor),
            close=lambda: None,
        )

        # Rotate the owner token while the app is running.
        rotated = client.post(
            "/admin/owner-token/rotate",
            headers=owner_headers("initial-owner-token"),
        )
        assert rotated.status_code == 200
        new_token = rotated.json()["owner_token"]
        assert new_token and new_token != "initial-owner-token"
        secret_holder["token"] = new_token

        for label, executor in (
            ("chat", chat_executor),
            ("own_life", life_executor),
            ("agent_background", bg_executor),
        ):
            res = executor.execute("test.boom", {})
            assert not res.success, label
            assert new_token not in (res.error or ""), label
            assert "[redacted]" in (res.error or ""), label

    # 4. Pipeline override also has its tool executor updated on rotation.
    override_executor = create_tool_executor(RuntimeConfig.from_yaml(str(cfg_path)))
    _register_boom(override_executor)
    override_pipeline = CognitivePipeline(
        llm_backend=VaryingMockLLMBackend(response="ok"),
        tool_executor=override_executor,
        db_path=":memory:",
    )
    set_pipeline(override_pipeline)
    try:
        current_token = RuntimeConfig.from_yaml(str(cfg_path)).owner_token
        with TestClient(app) as client:
            rotated2 = client.post(
                "/admin/owner-token/rotate",
                headers=owner_headers(current_token),
            )
            assert rotated2.status_code == 200
            newest_token = rotated2.json()["owner_token"]
            secret_holder["token"] = newest_token
            res = override_executor.execute("test.boom", {})
            assert not res.success
            assert newest_token not in (res.error or "")
            assert "[redacted]" in (res.error or "")
    finally:
        set_pipeline(None)


def test_owner_token_absent_from_research_manifest_comparison_config_and_export(
    monkeypatch, tmp_path,
):
    from evals.research_comparison import run_comparison

    secret_owner = "owner-secret-must-never-leak-9876"
    secret_chat = "chat-secret-must-never-leak-1234"
    secret_llm = "llm-secret-must-never-leak-5678"
    secret_tg = "99999:tg-secret-must-never-leak"

    # 1. Research manifest
    research_cfg = RuntimeConfig(
        data_dir=str(tmp_path / "research_data"),
        research_mode=True,
        owner_token=secret_owner,
        api_key=secret_chat,
        llm_api_key=secret_llm,
        telegram_token=secret_tg,
    )
    manifest = ResearchStore(research_cfg).initialize_run(research_cfg)
    manifest_json = json.dumps(manifest)
    assert secret_owner not in manifest_json
    assert "owner_token" not in manifest["runtime"]
    assert (
        manifest["credential_fingerprints"]["owner_token"]
        == hashlib.sha256(secret_owner.encode()).hexdigest()
    )

    # 2. Research comparison config.yaml
    async def fake_preflight(*_args, **_kwargs):
        return {"passed": True}

    class FakeProcess:
        returncode = 0
        pid = 99999999

        async def wait(self):
            return 0

    async def fake_launch(*command, **_kwargs):
        out_dir = Path(command[command.index("--output") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "validation.json").write_text(
            json.dumps({"passed": True, "replays": [{"passed": True}]}),
            encoding="utf-8",
        )
        return FakeProcess()

    monkeypatch.setattr("evals.research_comparison.preflight_environment", fake_preflight)
    monkeypatch.setattr("evals.research_comparison.asyncio.create_subprocess_exec", fake_launch)
    design = json.loads(
        (ROOT / "docs/research_framing_comparison.design.json").read_text(encoding="utf-8")
    )
    design["replicates"] = 1
    batch_dir = tmp_path / "comparison_batch"
    asyncio.run(run_comparison(research_cfg, design, str(batch_dir)))
    comparison_cfg_text = (batch_dir / "config.yaml").read_text(encoding="utf-8")
    assert secret_owner not in comparison_cfg_text
    assert yaml.safe_load(comparison_cfg_text)["owner_token"] == ""
    assert all(
        secret_owner.encode() not in path.read_bytes()
        for path in batch_dir.rglob("*")
        if path.is_file()
    )

    # 3. Exported configuration (GET /admin/export/config)
    cfg_path, cfg = _setup_app(
        monkeypatch,
        tmp_path / "export_check",
        api_key=secret_chat,
        owner_token=secret_owner,
        setup_done=True,
    )
    cfg.llm_api_key = secret_llm
    cfg.telegram_token = secret_tg
    cfg.write_yaml(str(cfg_path))
    with TestClient(app) as client:
        exported = client.get("/admin/export/config", headers=owner_headers(secret_owner))
        assert exported.status_code == 200
        assert secret_owner not in exported.text
        assert exported.json()["config"]["owner_token"] == ""


def test_python_clients_never_send_chat_key_to_owner_routes_without_owner_token():
    # 1. OpenRookClient
    captured_sdk: list[tuple[str, str, dict]] = []

    class FakeRequestsSession:
        def __init__(self):
            self.headers: dict[str, str] = {}

        def request(self, method: str, url: str, **kwargs):
            merged = {**self.headers, **(kwargs.get("headers") or {})}
            captured_sdk.append((method, url, merged))
            return SimpleNamespace(status_code=200, content=b"{}", text="{}", json=lambda: {})

        def close(self):
            pass

    sdk = OpenRookClient("http://runtime.invalid", api_key="chat-only-key")
    sdk._session = FakeRequestsSession()
    sdk.chat("hello")
    sdk.list_sessions()
    sdk.end_session()
    sdk.rest_session()
    sdk.get_config()
    sdk.self_profile()
    sdk.list_tools()

    assert captured_sdk[0][1].endswith("/v1/chat")
    assert captured_sdk[0][2].get("Authorization") == "Bearer chat-only-key"
    for _method, url, headers in captured_sdk[1:]:
        assert "Authorization" not in headers, (url, headers)

    captured_sdk.clear()
    sdk_both = OpenRookClient(
        "http://runtime.invalid", api_key="chat-only-key", owner_token="owner-only-key",
    )
    sdk_both._session = FakeRequestsSession()
    sdk_both.chat("hello")
    sdk_both.list_sessions()
    sdk_both.end_session()
    assert captured_sdk[0][2].get("Authorization") == "Bearer chat-only-key"
    assert captured_sdk[1][2].get("Authorization") == "Bearer owner-only-key"
    assert captured_sdk[2][2].get("Authorization") == "Bearer owner-only-key"

    # 2. roleplay_eval.api.PublicAPI
    captured_public: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_public.append((request.method, request.url.path, request.headers.get("authorization")))
        if request.url.path == "/chat":
            return httpx.Response(200, json={"response": "hi"})
        return httpx.Response(200, json={})

    async def exercise_public():
        api = PublicAPI(
            "http://runtime.invalid",
            key="chat-only-key",
            transport=httpx.MockTransport(handler),
        )
        try:
            await api.request("POST", "/chat", json={"message": "hi", "user_id": "u", "chat_id": "c"})
            await api.request("GET", "/admin/status")
            await api.request("POST", "/session/end", json={"user_id": "u", "chat_id": "c"})
            await api.request("POST", "/rest", json={"hours": 1.0})
            await api.request("GET", "/v1/sessions")
        finally:
            await api.close()

    asyncio.run(exercise_public())
    by_path = {path: auth for _method, path, auth in captured_public}
    assert by_path["/chat"] == "Bearer chat-only-key"
    for owner_path in ("/study/last-turn", "/admin/status", "/session/end", "/rest", "/v1/sessions"):
        assert by_path[owner_path] is None, (owner_path, by_path[owner_path])

    # 3. heldout_eval.runner.call_server
    captured_heldout: list[tuple[str, dict]] = []

    class FakeHeldoutSession:
        def post(self, url, **kwargs):
            captured_heldout.append((url, dict(kwargs.get("headers") or {})))
            return SimpleNamespace(status_code=200, json=lambda: {"response": "hi"})

        def get(self, url, **kwargs):
            captured_heldout.append((url, dict(kwargs.get("headers") or {})))
            return SimpleNamespace(status_code=401, json=lambda: {"detail": "Owner token required"})

    outcome = call_server(
        ServerConfig(base_url="http://runtime.invalid", api_key="chat-only-key", owner_key=None),
        "hello",
        session=FakeHeldoutSession(),
    )
    assert outcome["payload"]["response"] == "hi"
    assert outcome["payload"]["owner_record_unavailable"] == "http_401"
    assert captured_heldout[0][0].endswith("/chat")
    assert captured_heldout[0][1].get("Authorization") == "Bearer chat-only-key"
    assert captured_heldout[1][0].endswith("/study/last-turn")
    assert "Authorization" not in captured_heldout[1][1]
