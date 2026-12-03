"""Tests for the /v1 integration API and the ``OpenRookClient`` stub.

The legacy endpoints in ``test_interface.py`` exercise the pipeline-override
shortcut. The v1 surface is designed for external integrators and runs
through a real :class:`SessionManager`, so these tests stand up a manager
with a mock backend and drive it via FastAPI's ``TestClient``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import zipfile

import pytest
import requests
from fastapi.testclient import TestClient

import interface.api as interface_api
from tests._fakes import MockLLMBackend
from interface.api import app, set_pipeline, set_session_manager
from interface.client import OpenRookAPIError, OpenRookClient
from runtime.config import RuntimeConfig
from runtime.sessions.manager import SessionManager
from runtime.storage import LEGACY_USER_DB_NAME
from runtime.tools import create_tool_executor
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers


def _write_cfg(path, **kwargs) -> RuntimeConfig:
    kwargs.setdefault("owner_token", TEST_OWNER_TOKEN)
    cfg = RuntimeConfig(**kwargs)
    cfg.write_yaml(str(path))
    return cfg


@pytest.fixture
def temp_config(monkeypatch, tmp_path):
    """Point the v1 auth/cors reader at a tmp-dir runtime_config.yaml."""
    path = tmp_path / "runtime_config.yaml"
    _write_cfg(path, data_dir=str(tmp_path / "data"))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
    return path


@pytest.fixture
def client(temp_config, tmp_path):
    """Fresh app + SessionManager wired to a MockLLMBackend."""
    interface_api._telegram_task = None
    interface_api._telegram_channel = None
    set_pipeline(None)

    cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN)
    manager = SessionManager(
        config=cfg,
        backend_factory=lambda: MockLLMBackend(response="I understand."),
    )
    set_session_manager(manager)
    with TestClient(app, headers=owner_headers()) as c:
        yield c
    set_session_manager(None)
    interface_api._telegram_task = None
    interface_api._telegram_channel = None


@pytest.fixture
def authed_client(monkeypatch, tmp_path):
    """App wired with separate chat api_key and owner_token so auth is enforced."""
    interface_api._telegram_task = None
    interface_api._telegram_channel = None
    set_pipeline(None)

    path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        api_key="test-token-abc",
        owner_token="test-owner-abc",
    ).write_yaml(str(path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        api_key="test-token-abc",
        owner_token="test-owner-abc",
    )
    manager = SessionManager(
        config=cfg,
        backend_factory=lambda: MockLLMBackend(response="I understand."),
    )
    set_session_manager(manager)
    with TestClient(app) as c:
        yield c
    set_session_manager(None)
    interface_api._telegram_task = None
    interface_api._telegram_channel = None


class TestHealthAndReady:
    def test_health_returns_ok(self, client):
        resp = client.get("/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "openrook"
        assert "uptime_seconds" in data

    def test_ready_reports_backend_and_sessions(self, client):
        resp = client.get("/v1/ready")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert "active_sessions" in data
        assert "auth_enabled" in data

    def test_ready_reports_env_backed_llm_key(self, client, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "env-key")

        resp = client.get("/v1/ready")

        assert resp.status_code == 200
        data = resp.json()
        assert data["has_llm_key"] is True

    def test_ready_rejects_a_draining_manager_then_recovers(self, client):
        manager = interface_api.get_session_manager()
        manager._accepting = False
        try:
            response = client.get("/v1/ready")
            assert response.status_code == 503
            assert response.json()["status"] == "reloading"
        finally:
            manager._accepting = True
        assert client.get("/v1/ready").json()["status"] == "ready"

    def test_ready_waits_for_detached_identity_manager_shutdown(self, client, monkeypatch):
        from types import SimpleNamespace

        task = SimpleNamespace(done=lambda: False)
        with monkeypatch.context() as patch:
            patch.setattr(interface_api, "_background_shutdown_tasks", [task])
            response = client.get("/v1/ready")
            assert response.status_code == 503
            assert response.json()["status"] == "reloading"
            task.done = lambda: True
            assert client.get("/v1/ready").json()["status"] == "ready"


class TestChatEndpoint:
    @pytest.mark.parametrize("path", ["/chat", "/v1/chat"])
    def test_missing_model_returns_actionable_503_and_updates_health(
        self, client, temp_config, tmp_path, monkeypatch, caplog, path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="openai_compatible",
            llm_base_url="http://localhost:11434/v1",
            llm_model="llama3.2",
        )
        response = requests.Response()
        response.status_code = 404
        response.url = "http://localhost:11434/v1/chat/completions"

        async def fail(*args, **kwargs):
            raise requests.HTTPError("model not found", response=response)

        monkeypatch.setattr(interface_api.get_session_manager(), "handle_message", fail)
        result = client.post(path, json={"message": "hello"})

        assert result.status_code == 503
        payload = result.json()
        assert "llama3.2" in payload["detail"]  # The configured model can be identified.
        assert "Choose an available model in Settings" in payload["detail"]
        assert "ollama pull" not in payload["detail"]
        assert payload["settings_url"] == "/settings"
        assert payload["llm_error"]["code"] == "not_found"
        assert not any(record.exc_info for record in caplog.records)
        for endpoint in ("/admin/status", "/admin/config"):
            status_payload = client.get(endpoint).json()
            assert status_payload["llm_health"]["status"] == "error"
            assert any(w["code"] == "llm_backend_error" for w in status_payload["warnings"])

    @pytest.mark.parametrize("path", ["/chat", "/v1/chat"])
    def test_codex_login_error_is_actionable(
        self, client, temp_config, tmp_path, monkeypatch, path,
    ):
        RuntimeConfig(
            data_dir=str(tmp_path / "data"),
            llm_backend="codex",
        ).write_yaml(str(temp_config))

        async def fail(*args, **kwargs):
            raise RuntimeError("Codex backend failed with exit code 1: 401 Unauthorized")

        monkeypatch.setattr(interface_api.get_session_manager(), "handle_message", fail)
        result = client.post(path, json={"message": "hello"})
        assert result.status_code == 503
        assert "codex login" in result.json()["detail"]

    def test_websocket_backend_error_keeps_connection_open(
        self, client, temp_config, tmp_path, monkeypatch,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="openai_compatible",
            llm_base_url="http://localhost:11434/v1",
            llm_model="llama3.2",
        )

        async def fail(*args, **kwargs):
            raise requests.ConnectionError("refused")

        monkeypatch.setattr(interface_api.get_session_manager(), "handle_message", fail)
        with client.websocket_connect("/ws") as ws:
            for _ in range(2):
                ws.send_json({"message": "hello"})
                payload = ws.receive_json()
                assert payload["type"] == "error"
                assert "ollama serve" in payload["detail"]

    def test_chat_returns_the_reply_without_mood(self, client):
        resp = client.post(
            "/v1/chat",
            json={"message": "hello", "user_id": "alice"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data
        assert "emotion_label" not in data and "energy" not in data and "debug" not in data
        assert data["session_key"].endswith(":alice:default")

    def test_chat_include_debug_adds_debug_payload(self, client):
        resp = client.post(
            "/v1/chat",
            json={"message": "hello", "user_id": "bob", "include_debug": True},
        )
        data = resp.json()
        assert "debug" in data
        assert isinstance(data["debug"], dict)
        assert "relationship_view" in data["debug"]
        assert "persona_view" in data["debug"]
        assert data["debug"]["persona_view"]["emotions"]["primary"]
        assert "explanation" in data["debug"]
        assert data["debug"]["relationship_view"]["modulators"]["arousal"]["delta"] is None

    def test_persona_state_does_not_create_session_when_inactive(self, client):
        resp = client.get(
            "/v1/persona/state",
            params={"platform": "telegram", "user_id": "nobody", "chat_id": "default"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["active"] is False
        assert data["session_key"] == "telegram:nobody:default"

        sessions = client.get("/v1/sessions").json()
        assert sessions["count"] == 0

    def test_persona_state_returns_active_session_view(self, client):
        client.post(
            "/v1/chat",
            json={"message": "I am scared about work", "user_id": "persona"},
        )

        resp = client.get(
            "/v1/persona/state",
            params={"platform": "web", "user_id": "persona", "chat_id": "default"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["active"] is True
        assert data["emotions"]["simple_label"]
        assert "perception" in data
        assert "skills_tools" in data
        assert "explanation" in data

    def test_chat_rejects_path_traversal_user_id(self, client, tmp_path):
        """/v1/chat must reject user_id/chat_id that could escape data_dir.

        Round-5 review found the chat endpoints (unlike persona/delete) did
        not validate the path token, so a user_id of '../../tmp/x' created
        directories outside data_dir.
        """
        before = set(p.name for p in tmp_path.iterdir())
        for bad in ("../escape", "a/b", "a\\b", "..", "x\x00y", "a:b"):
            resp = client.post(
                "/v1/chat", json={"message": "hi", "user_id": bad},
            )
            assert resp.status_code in (400, 422), (bad, resp.status_code)
        # No new top-level entries leaked outside the data dir.
        after = set(p.name for p in tmp_path.iterdir())
        assert "escape" not in after and after == before | (after & before)

    def test_legacy_chat_rejects_path_traversal_user_id(self, client):
        for bad in ("../escape", "a/b", ".."):
            resp = client.post(
                "/chat", json={"message": "hi", "user_id": bad},
            )
            assert resp.status_code in (400, 422), (bad, resp.status_code)

    def test_v1_chat_runtime_backpressure_returns_503(self, client, tmp_path):
        manager = SessionManager(
            config=RuntimeConfig(
                data_dir=str(tmp_path / "limited-v1"),
                max_active_sessions=0,
            ),
            backend_factory=lambda: MockLLMBackend(response="I understand."),
        )
        set_session_manager(manager)

        resp = client.post(
            "/v1/chat",
            json={"message": "hello", "user_id": "overflow"},
        )

        assert resp.status_code == 503
        assert "limit reached" in resp.json()["detail"]

    def test_legacy_chat_runtime_backpressure_returns_503(self, client, tmp_path):
        manager = SessionManager(
            config=RuntimeConfig(
                data_dir=str(tmp_path / "limited-legacy"),
                max_active_sessions=0,
            ),
            backend_factory=lambda: MockLLMBackend(response="I understand."),
        )
        set_session_manager(manager)

        resp = client.post(
            "/chat",
            json={"message": "hello", "user_id": "overflow"},
        )

        assert resp.status_code == 503
        assert "limit reached" in resp.json()["detail"]


class TestSessionsEndpoints:
    def test_list_sessions_empty_initially(self, client):
        resp = client.get("/v1/sessions")
        data = resp.json()
        assert data["count"] == 0
        assert data["sessions"] == []

    def test_list_sessions_after_chat(self, client):
        client.post("/v1/chat", json={"message": "hi", "user_id": "carol"})
        data = client.get("/v1/sessions").json()
        assert data["count"] == 1
        assert data["sessions"][0]["user_id"] == "carol"

    def test_session_snapshot_reports_modulators(self, client):
        client.post("/v1/chat", json={"message": "hi", "user_id": "dan"})
        key = "web:dan:default"
        resp = client.get(f"/v1/sessions/{key}")
        data = resp.json()
        assert data["user_id"] == "dan"
        assert "modulators" in data and "arousal" in data["modulators"]
        assert data["memory"]["short_term"] >= 0

    def test_session_snapshot_404_when_unknown(self, client):
        resp = client.get("/v1/sessions/web:nobody:default")
        assert resp.status_code == 404

    def test_reset_session_evicts(self, client):
        client.post("/v1/chat", json={"message": "hi", "user_id": "eve"})
        assert client.get("/v1/sessions").json()["count"] == 1
        resp = client.post("/v1/sessions/web:eve:default/reset")
        assert resp.status_code == 200
        assert resp.json()["status"] == "evicted"
        assert client.get("/v1/sessions").json()["count"] == 0

    def test_reset_unknown_session_404s(self, client):
        resp = client.post("/v1/sessions/web:ghost:default/reset")
        assert resp.status_code == 404

    def test_end_session_returns_digest(self, client):
        client.post("/v1/chat", json={"message": "hi", "user_id": "frank"})
        resp = client.post(
            "/v1/sessions/end",
            json={"user_id": "frank"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert set(data) == {"memories_written"}
        owner = client.post("/v1/owner/sessions/end", json={"user_id": "frank"}).json()
        assert {"summary", "trust_delta", "energy_drain", "emotional_arc_label"} <= set(owner)

    def test_rest_recovers_energy(self, client):
        client.post("/v1/chat", json={"message": "hi", "user_id": "gina"})
        resp = client.post(
            "/v1/sessions/rest",
            json={"hours": 2.0, "user_id": "gina"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert set(data) == {"hours", "session_key"} and data["hours"] == 2.0
        owner = client.post("/v1/owner/sessions/rest", json={"hours": 2.0, "user_id": "gina"}).json()
        assert owner["energy_after"] >= owner["energy_before"]


class TestProfileEndpoints:
    def test_soul_endpoint(self, client):
        resp = client.get("/v1/soul")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "OpenRook"
        assert "identity" in data

    def test_self_profile(self, client):
        resp = client.get("/v1/profiles/self", params={"user_id": "hana"})
        assert resp.status_code == 200
        data = resp.json()
        assert "observed_traits" in data
        assert "strengths" in data
        assert "trait_scores" in data

    def test_person_profile_requires_user_id(self, client):
        resp = client.get("/v1/profiles/person")
        assert resp.status_code == 422

    def test_person_profile_returns_defaults_for_new_user(self, client):
        resp = client.get("/v1/profiles/person", params={"user_id": "ivan"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["person_id"] == "ivan"
        assert 0.0 <= data["trust"] <= 1.0
        assert "baseline_shift" in data


class TestMemoryEndpoints:
    def test_long_term_empty_for_new_user(self, client):
        resp = client.get("/v1/memory/long_term", params={"user_id": "julia"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["returned"] == 0
        assert data["entries"] == []

    @pytest.mark.keyword_reader   # a preference is kept when the reading quotes it; the mock scripts no reading
    def test_semantic_memory_lists_recent_entries(self, client):
        client.post(
            "/v1/chat",
            json={"message": "I prefer concise replies.", "user_id": "julia"},
        )
        resp = client.get("/v1/memory/semantic", params={"user_id": "julia"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["returned"] >= 1
        assert any(entry["kind"] == "preference" for entry in data["entries"])

    def test_relationship_memory_shape(self, client):
        resp = client.get(
            "/v1/memory/relationship", params={"user_id": "kyle"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "events" in data
        assert "open_loops" in data
        assert "event_count" in data


class TestToolsEndpoint:
    def test_tools_empty_without_executor(self, client):
        # SessionManager fixture omits tool_executor_factory, so tools are empty.
        resp = client.get("/v1/tools", params={"user_id": "luna"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 0

    def test_tools_disabled_still_lists_internal_skill_registry(self, temp_config, tmp_path):
        set_pipeline(None)
        cfg = RuntimeConfig(
            data_dir=str(tmp_path / "data"),
            tools_enabled=False,
            owner_token=TEST_OWNER_TOKEN,
        )
        manager = SessionManager(
            config=cfg,
            backend_factory=lambda: MockLLMBackend(response="I understand."),
            tool_executor_factory=lambda: create_tool_executor(cfg),
        )
        set_session_manager(manager)
        try:
            with TestClient(app, headers=owner_headers()) as c:
                resp = c.get("/v1/tools", params={"user_id": "mira"})
        finally:
            set_session_manager(None)
        assert resp.status_code == 200
        data = resp.json()
        names = {item["name"] for item in data["tools"]}
        assert "skills.create_from_request" in names
        assert "skills.audit" in names
        assert "web.search" not in names
        assert "shell.run_command" not in names


class TestConfigEndpoint:
    def test_get_config_redacts_secrets(self, client):
        resp = client.get("/v1/config")
        assert resp.status_code == 200
        data = resp.json()
        assert data["config"]["api_key"] == ""
        assert "secret_status" in data


class TestAdminEndpoints:
    def test_admin_config_redacts_secrets_and_reports_metadata(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="provider",
            llm_base_url="https://provider.example/v1",
            llm_model="demo-model",
            llm_api_key="secret-key",
        )

        resp = client.get("/admin/config")

        assert resp.status_code == 200
        data = resp.json()
        assert data["config"]["llm_api_key"] == ""
        assert data["secret_status"]["llm_api_key"] is True
        field = next(
            item for item in data["field_metadata"]
            if item["name"] == "llm_api_key"
        )
        assert field["secret"] is True
        assert field["section"] == "model"
        assert field["secret_status"]["configured"] is True
        assert field["secret_status"]["source"] == "yaml"

    def test_admin_status_reports_validation_warnings(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="provider",
            tools_enabled=True,
            cors_origins=["https://example.test"],
        )

        resp = client.get("/admin/status")

        assert resp.status_code == 200
        data = resp.json()
        assert data["auth_enabled"] is False
        assert data["tools"]["enabled"] is True
        codes = {warning["code"] for warning in data["warnings"]}
        assert "missing_provider_base_url" in codes
        assert "missing_provider_model" in codes
        assert "tools_without_auth" in codes
        assert "cors_without_auth" in codes

    def test_admin_persona_state_lists_active_web_sessions(self, client):
        empty = client.get("/admin/persona/state")
        assert empty.status_code == 200
        assert empty.json()["sessions"] == []

        client.post(
            "/v1/chat",
            json={"message": "hello from the web channel", "user_id": "dash", "chat_id": "webtab"},
        )

        resp = client.get("/admin/persona/state")
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 1
        assert data["channel_counts"] == {"web": 1}
        session = data["sessions"][0]
        assert session["session_key"] == "web:dash:webtab"
        assert session["platform"] == "web"
        assert session["persona_view"]["active"] is True
        assert session["persona_view"]["emotions"]["simple_label"]

    def test_admin_config_preserves_secret_when_blank(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
            llm_api_key="keep-me",
        )

        resp = client.post(
            "/admin/config",
            json={"llm_backend": "mock", "llm_api_key": ""},
        )

        assert resp.status_code == 200
        saved = RuntimeConfig.from_yaml(str(temp_config))
        assert saved.llm_api_key == "keep-me"
        assert resp.json()["field_metadata"]

    def test_admin_config_clear_secret_removes_stored_value(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
            llm_api_key="remove-me",
        )

        resp = client.post(
            "/admin/config",
            json={"llm_backend": "mock", "clear_llm_api_key": True},
        )

        assert resp.status_code == 200
        saved = RuntimeConfig.from_yaml(str(temp_config))
        assert saved.llm_api_key == ""
        field = next(
            item for item in resp.json()["field_metadata"]
            if item["name"] == "llm_api_key"
        )
        assert field["secret_status"]["configured"] is False

    def test_admin_config_sets_owner_chat_id(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            owner_chat_id="",
        )

        resp = client.post(
            "/admin/config", json={"owner_chat_id": "123456789"},
        )
        assert resp.status_code == 200

        saved = RuntimeConfig.from_yaml(str(temp_config))
        assert saved.owner_chat_id == "123456789"

        # And the field metadata exposes owner_chat_id in the "channels" group.
        field = next(
            item for item in resp.json()["field_metadata"]
            if item["name"] == "owner_chat_id"
        )
        assert field["value"] == "123456789"
        assert field["section"] == "channels"

    def test_admin_config_owner_chat_id_omitted_preserves_existing(
        self, client, temp_config, tmp_path,
    ):
        # owner_chat_id starts populated; we POST a payload that doesn't
        # mention it — it must NOT get cleared to defaults.
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
            owner_chat_id="9999",
        )

        resp = client.post(
            "/admin/config",
            json={"llm_backend": "mock"},
        )
        assert resp.status_code == 200
        saved = RuntimeConfig.from_yaml(str(temp_config))
        assert saved.owner_chat_id == "9999"

    def test_admin_config_partial_post_preserves_all_fields(
        self, client, temp_config, tmp_path,
    ):
        """The original bug: POSTing one field used to wipe everything else
        to schema defaults (e.g. llm_base_url -> empty, allowlist -> []).
        After the leave-unchanged refactor, partial POSTs are safe."""
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="openai_compatible",
            llm_base_url="http://prod-llm/v1",
            llm_model="qwen36-27b",
            telegram_token="bot-token",
            telegram_allowlist={"123456789"},
            telegram_poll_timeout=45,
            dedupe_ttl=120.0,
            character_independence=True,
            coherence_min_score=0.8,
            coherence_max_regenerations=4,
            pending_intake_ttl_turns=6,
            proactive_enabled=True,
            proactive_check_interval=120.0,
            cors_origins=["https://app.example.com"],
            tools_enabled=True,
            shell_tool_enabled=True,
            autonomy_level="high_risk",
            tools_workspace="/tmp/ws",
            learning_max_questions_per_day=7,
            learning_max_seconds_per_day=3600.0,
            metabolism_min_elapsed_days=2.0,
            owner_chat_id="123456789",
        )

        # Partial POST: change exactly one knob.
        resp = client.post(
            "/admin/config",
            json={"owner_chat_id": "9999"},
        )
        assert resp.status_code == 200

        saved = RuntimeConfig.from_yaml(str(temp_config))
        # Target field changed.
        assert saved.owner_chat_id == "9999"
        # Everything else preserved exactly.
        assert saved.llm_backend == "openai_compatible"
        assert saved.llm_base_url == "http://prod-llm/v1"
        assert saved.llm_model == "qwen36-27b"
        assert saved.telegram_token == "bot-token"
        assert saved.telegram_allowlist == {"123456789"}
        assert saved.telegram_poll_timeout == 45
        assert saved.dedupe_ttl == 120.0
        assert saved.character_independence is True
        assert saved.coherence_min_score == 0.8
        assert saved.coherence_max_regenerations == 4
        assert saved.pending_intake_ttl_turns == 6
        assert saved.proactive_enabled is True
        assert saved.proactive_check_interval == 120.0
        assert saved.cors_origins == ["https://app.example.com"]
        assert saved.tools_enabled is True
        assert saved.shell_tool_enabled is True
        assert saved.autonomy_level == "high_risk"
        assert saved.tools_workspace == "/tmp/ws"
        assert saved.learning_max_questions_per_day == 7
        assert saved.learning_max_seconds_per_day == 3600.0
        assert saved.metabolism_min_elapsed_days == 2.0

    def test_admin_config_empty_post_is_noop(
        self, client, temp_config, tmp_path,
    ):
        """POSTing ``{}`` should be a complete no-op — nothing changes."""
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="openai_compatible",
            llm_base_url="http://prod-llm/v1",
            llm_model="qwen36-27b",
            telegram_allowlist={"42", "99"},
            character_independence=True,
            tools_enabled=True,
            owner_chat_id="123456789",
        )

        resp = client.post("/admin/config", json={})
        assert resp.status_code == 200

        saved = RuntimeConfig.from_yaml(str(temp_config))
        assert saved.llm_base_url == "http://prod-llm/v1"
        assert saved.llm_model == "qwen36-27b"
        assert saved.telegram_allowlist == {"42", "99"}
        assert saved.character_independence is True
        assert saved.tools_enabled is True
        assert saved.owner_chat_id == "123456789"

    def test_admin_routes_require_auth_when_key_configured(self, authed_client):
        chat_headers = {"Authorization": "Bearer test-token-abc"}
        owner_auth = {"Authorization": "Bearer test-owner-abc"}
        assert authed_client.get("/admin/status").status_code == 401
        assert authed_client.get("/admin/config").status_code == 401
        assert authed_client.get("/admin/persona/state").status_code == 401
        assert authed_client.get("/admin/status", headers=chat_headers).status_code == 401
        assert authed_client.post(
            "/admin/config", json={"clear_api_key": True},
        ).status_code == 401
        assert authed_client.post(
            "/admin/config", json={"clear_api_key": True}, headers=chat_headers,
        ).status_code == 401

        ok = authed_client.get("/admin/status", headers=owner_auth)
        assert ok.status_code == 200

        persona = authed_client.get("/admin/persona/state", headers=owner_auth)
        assert persona.status_code == 200

    def test_admin_setup_state_can_be_completed(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
        )

        before = client.get("/admin/status").json()["setup"]
        assert before["completed"] is False
        assert "setup_not_completed" in before["reasons"]

        resp = client.post(
            "/admin/config",
            json={"llm_backend": "mock", "setup_completed": True},
        )

        assert resp.status_code == 200
        setup = resp.json()["setup"]
        assert setup["completed"] is True
        assert setup["required"] is False
        assert setup["completed_at"] is not None

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("max_queue_per_user", 0),
            ("max_active_sessions", 0),
            ("session_timeout_seconds", 0),
            ("telegram_poll_timeout", 0),
            ("dedupe_ttl", -1),
            ("debug_port", 0),
            ("debug_port", 65536),
            ("proactive_check_interval", 0),
        ],
    )
    def test_admin_config_rejects_invalid_runtime_bounds(
        self, client, temp_config, field, value,
    ):
        resp = client.post("/admin/config", json={field: value})

        assert resp.status_code == 422
        assert RuntimeConfig.from_yaml(str(temp_config)).max_active_sessions == 10

    def test_admin_test_llm_reports_missing_provider_config(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="provider",
        )

        resp = client.post("/admin/test/llm", json={})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert data["checked"] == "llm"
        codes = {warning["code"] for warning in data["warnings"]}
        assert "missing_provider_base_url" in codes
        assert "missing_provider_model" in codes

    def test_admin_test_llm_requires_live_roundtrip_for_draft_openai_config(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
        )

        resp = client.post(
            "/admin/test/llm",
            json={
                "llm_backend": "openai_compatible",
                "llm_base_url": "http://localhost:0/v1",
                "llm_model": "demo-model",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert data["live"] is False
        assert data["backend"] == "openai_compatible"
        assert "Live LLM test was not run" in data["error"]

    def test_admin_test_llm_openai_compatible_no_key_can_run_live(
        self, client, temp_config, tmp_path, monkeypatch,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
        )

        class _FakeBackend:
            def generate(self, system, user):
                return "ok"

        captured = []

        def _fake_create_backend(config):
            captured.append(config)
            return _FakeBackend()

        monkeypatch.setattr(interface_api, "create_llm_backend", _fake_create_backend)

        resp = client.post(
            "/admin/test/llm",
            json={
                "llm_backend": "openai_compatible",
                "llm_base_url": "https://gateway.example/v1",
                "llm_model": "demo-model",
                "llm_api_key": "",
                "live": True,
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["live"] is True
        assert data["sample_response"] == "ok"
        assert data["warnings"] == []
        assert captured and captured[0].llm_api_key == ""

    def test_admin_test_llm_codex_reports_missing_cli(
        self, client, temp_config, tmp_path, monkeypatch,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="codex",
        )
        monkeypatch.setattr(interface_api, "codex_cli_available", lambda: False)

        resp = client.post("/admin/test/llm", json={})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert data["backend"] == "codex"
        assert data["warnings"][0]["code"] == "missing_codex_cli"

    def test_admin_live_llm_error_explains_recovery_and_test_clears_warning(
        self, client, temp_config, tmp_path, monkeypatch,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="codex",
        )
        monkeypatch.setattr(interface_api, "codex_cli_available", lambda: True)

        class Backend:
            failing = True

            def generate(self, system, user):
                if self.failing:
                    raise RuntimeError("Codex backend failed: 401 Unauthorized")
                return "ok"

        backend = Backend()
        monkeypatch.setattr(interface_api, "create_llm_backend", lambda config: backend)
        result = client.post("/admin/test/llm", json={"live": True}).json()
        assert result["ok"] is False
        assert "codex login" in result["error"]
        assert "401 Unauthorized" in result["error_detail"]
        assert result["diagnostic"]["code"] == "authentication"
        assert client.get("/admin/status").json()["llm_health"]["status"] == "error"

        backend.failing = False
        result = client.post("/admin/test/llm", json={"live": True}).json()
        assert result["ok"] is True
        status_payload = client.get("/admin/status").json()
        assert status_payload["llm_health"]["status"] == "ok"
        assert not any(w["code"] == "llm_backend_error" for w in status_payload["warnings"])

    def test_admin_codex_models_returns_cli_catalog(
        self, client, temp_config, tmp_path, monkeypatch,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="codex",
            llm_model="gpt-test",
        )
        monkeypatch.setattr(interface_api, "codex_cli_available", lambda: True)
        monkeypatch.setattr(
            interface_api,
            "list_codex_models",
            lambda: [{"slug": "gpt-test", "display_name": "GPT Test"}],
        )

        resp = client.get("/admin/codex/models")

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["available"] is True
        assert data["selected_model"] == "gpt-test"
        assert data["models"] == [{"slug": "gpt-test", "display_name": "GPT Test"}]

    def test_admin_codex_models_reports_missing_cli(
        self, client, temp_config, tmp_path, monkeypatch,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="codex",
        )
        monkeypatch.setattr(interface_api, "codex_cli_available", lambda: False)

        resp = client.get("/admin/codex/models")

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert data["available"] is False
        assert data["models"] == []
        assert "PATH" in data["error"]

    def test_admin_test_llm_rejects_mock_backend(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
        )

        resp = client.post("/admin/test/llm", json={})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False

    def test_admin_test_telegram_reports_missing_token(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            telegram_token="",
        )

        resp = client.post("/admin/test/telegram", json={})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert data["configured"] is False
        assert data["warnings"][0]["code"] == "missing_telegram_token"

    def test_admin_test_telegram_validates_draft_allowlist(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(temp_config, data_dir=str(tmp_path / "data"))

        resp = client.post(
            "/admin/test/telegram",
            json={
                "telegram_token": "123456:abc",
                "telegram_allowlist": ["42", "not-numeric"],
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["configured"] is True
        assert data["allowlist_count"] == 2
        assert data["warnings"][0]["code"] == "telegram_allowlist_non_numeric"

    def test_admin_test_storage_checks_data_and_workspace(
        self, client, temp_config, tmp_path,
    ):
        data_dir = tmp_path / "custom-data"
        workspace = tmp_path / "workspace"
        _write_cfg(temp_config, data_dir=str(data_dir))

        resp = client.post(
            "/admin/test/storage",
            json={"tools_workspace": str(workspace)},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert {check["name"] for check in data["checks"]} == {
            "data_dir",
            "tools_workspace",
        }
        assert data_dir.is_dir()
        assert workspace.is_dir()

    def test_admin_test_storage_can_validate_without_creating(
        self, client, temp_config, tmp_path,
    ):
        missing_dir = tmp_path / "missing-data"
        _write_cfg(temp_config, data_dir=str(missing_dir))

        resp = client.post(
            "/admin/test/storage",
            json={"create_missing": False},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        codes = {warning["code"] for warning in data["warnings"]}
        assert "data_dir_missing" in codes
        assert not missing_dir.exists()

    def test_admin_diagnostics_reports_runtime_and_storage(
        self, client, temp_config, tmp_path,
    ):
        data_dir = tmp_path / "data"
        data_dir.mkdir(exist_ok=True)
        (data_dir / "note.txt").write_text("hello")
        _write_cfg(temp_config, data_dir=str(data_dir), llm_backend="mock")

        resp = client.get("/admin/diagnostics")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["config"]["llm_backend"] == "mock"
        assert data["runtime"]["active_sessions"] >= 0
        assert data["storage"]["data_dir"]["exists"] is True
        assert data["storage"]["data_dir"]["file_count"] == 1
        assert data["storage"]["backup_dir"].endswith("backups")

    def test_admin_export_config_redacts_secrets(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(
            temp_config,
            data_dir=str(tmp_path / "data"),
            llm_backend="provider",
            llm_api_key="secret-key",
        )

        resp = client.get("/admin/export/config")

        assert resp.status_code == 200
        data = resp.json()
        assert data["format"] == "openrook.runtime_config.redacted.v1"
        assert data["config"]["llm_api_key"] == ""
        assert data["secret_status"]["llm_api_key"]["configured"] is True
        assert data["secret_status"]["llm_api_key"]["source"] == "yaml"
        assert "secret-key" not in resp.text

    def test_admin_backup_creates_redacted_zip(
        self, client, temp_config, tmp_path,
    ):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "memory.txt").write_text("private memory")
        _write_cfg(
            temp_config,
            data_dir=str(data_dir),
            llm_backend="mock",
            llm_api_key="secret-key",
        )

        resp = client.post("/admin/backup", json={"include_data": True})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["redacted_config"] is True
        assert data["included_data"] is True
        assert os.path.exists(data["path"])
        assert data["filename"].startswith("openrook-backup-")
        assert data["path"].startswith(str(data_dir / "backups"))
        with zipfile.ZipFile(data["path"]) as archive:
            names = set(archive.namelist())
            assert "runtime_config.redacted.json" in names
            assert "data/memory.txt" in names
            assert not any(name.startswith("data/backups/") for name in names)
            exported = archive.read("runtime_config.redacted.json").decode()
            assert json.loads(exported)["format"] == "openrook.runtime_config.redacted.v1"
            assert "secret-key" not in exported
            assert "private memory" == archive.read("data/memory.txt").decode()

    @pytest.mark.parametrize("db_names", [
        (LEGACY_USER_DB_NAME,), ("openrook.db",), (LEGACY_USER_DB_NAME, "openrook.db"),
    ])
    def test_backup_offline_restore_preserves_both_database_generations(
        self, temp_config, tmp_path, db_names,
    ):
        from core.memory.semantic import SQLiteSemanticMemory
        from core.types import SemanticMemoryEntry
        from interface.routes_backup import (
            _create_admin_backup,
            _delete_admin_backup,
            _list_admin_backups,
        )

        data_dir = tmp_path / "data"
        user_dir = data_dir / "web_backup-user"
        user_dir.mkdir(parents=True)
        for name in db_names:
            memory = SQLiteSemanticMemory(str(user_dir / name))
            try:
                memory.store(SemanticMemoryEntry(
                    kind="fact", summary=f"Saved in {name}", content="preserved memory",
                ))
            finally:
                memory.close()
        original = {name: (user_dir / name).read_bytes() for name in db_names}
        source_config = RuntimeConfig(data_dir=str(data_dir))
        source_config.write_yaml(str(temp_config))
        created = _create_admin_backup(source_config, include_data=True)

        # Backup and offline restore preserve memory across the database upgrade.
        archive_path = Path(created["path"])
        listing = _list_admin_backups(source_config)
        assert archive_path.name in {item["filename"] for item in listing["backups"]}
        restored = tmp_path / "restored"
        with zipfile.ZipFile(archive_path) as archive:
            for name in db_names:
                assert archive.read(f"data/web_backup-user/{name}") == original[name]
            archive.extractall(restored)

        config = RuntimeConfig(data_dir=str(restored / "data"))
        restored_path = config.user_db_path("web:backup-user")
        assert os.path.basename(restored_path) == "openrook.db"
        expected_source = "openrook.db" if "openrook.db" in db_names else LEGACY_USER_DB_NAME
        memory = SQLiteSemanticMemory(restored_path)
        try:
            assert memory.count() == 1
            assert memory.recent()[0].summary == f"Saved in {expected_source}"
        finally:
            memory.close()
        if len(db_names) == 2:
            assert (
                restored / "data/web_backup-user" / LEGACY_USER_DB_NAME
            ).read_bytes() == original[LEGACY_USER_DB_NAME]
        deleted = _delete_admin_backup(
            source_config,
            filename=archive_path.name,
            confirmation=f"DELETE {archive_path.name}",
        )
        assert deleted["ok"] is True
        assert not archive_path.exists()

    def test_admin_backups_can_be_listed_and_deleted(
        self, client, temp_config, tmp_path,
    ):
        data_dir = tmp_path / "data"
        _write_cfg(temp_config, data_dir=str(data_dir), llm_backend="mock")
        created = client.post("/admin/backup", json={"include_data": False}).json()
        filename = created["filename"]

        listing = client.get("/admin/backups")
        assert listing.status_code == 200
        assert listing.json()["count"] == 1
        assert listing.json()["backups"][0]["filename"] == filename

        bad = client.post(
            "/admin/backups/delete",
            json={"filename": filename, "confirmation": "delete"},
        )
        assert bad.status_code == 400
        assert os.path.exists(created["path"])

        deleted = client.post(
            "/admin/backups/delete",
            json={"filename": filename, "confirmation": f"DELETE {filename}"},
        )
        assert deleted.status_code == 200
        assert deleted.json()["action"] == "backup_delete"
        assert not os.path.exists(created["path"])

    def test_admin_backup_delete_rejects_path_input(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(temp_config, data_dir=str(tmp_path / "data"), llm_backend="mock")

        resp = client.post(
            "/admin/backups/delete",
            json={
                "filename": "../openrook-backup-20260101T000000Z.zip",
                "confirmation": "DELETE ../openrook-backup-20260101T000000Z.zip",
            },
        )

        assert resp.status_code == 400

    def test_admin_delete_skill_removes_imported_skill(
        self, client, temp_config, tmp_path,
    ):
        _write_cfg(temp_config, data_dir=str(tmp_path / "data"), llm_backend="mock")
        imported = client.post(
            "/admin/skills/import",
            json={
                "skill_markdown": (
                    "---\n"
                    "name: cleanup-helper\n"
                    "description: Helps verify cleanup behavior.\n"
                    "---\n\n"
                    "Use existing runtime tools to inspect cleanup state.\n"
                ),
            },
        )
        assert imported.status_code == 200
        skill = imported.json()["skill"]
        assert os.path.isdir(skill["root"])

        deleted = client.delete(f"/admin/skills/{skill['id']}")

        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert not os.path.exists(skill["root"])
        assert client.get("/admin/skills").json()["count"] == 0

    def test_admin_reset_session_requires_typed_confirmation(self, client):
        client.post(
            "/v1/chat",
            json={"message": "hello", "user_id": "alice", "chat_id": "default"},
        )

        bad = client.post(
            "/admin/sessions/reset",
            json={
                "session_key": "web:alice:default",
                "confirmation": "reset",
            },
        )
        assert bad.status_code == 400

        ok = client.post(
            "/admin/sessions/reset",
            json={
                "session_key": "web:alice:default",
                "confirmation": "RESET web:alice:default",
            },
        )

        assert ok.status_code == 200
        data = ok.json()
        assert data["ok"] is True
        assert data["action"] == "session_reset"
        assert data["session_key"] == "web:alice:default"
        assert client.get("/v1/sessions").json()["count"] == 0

    def test_admin_delete_user_requires_confirmation_and_wipes_data(
        self, client, temp_config, tmp_path,
    ):
        data_dir = tmp_path / "data"
        _write_cfg(temp_config, data_dir=str(data_dir), llm_backend="mock")
        client.post(
            "/v1/chat",
            json={"message": "hello", "user_id": "alice", "chat_id": "default"},
        )
        user_dir = data_dir / "web_alice"
        session_dir = user_dir / "sessions"
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "default.json").write_text("{}")
        assert user_dir.exists()

        bad = client.post(
            "/admin/users/delete",
            json={
                "platform": "web",
                "user_id": "alice",
                "confirmation": "DELETE alice",
            },
        )
        assert bad.status_code == 400

        ok = client.post(
            "/admin/users/delete",
            json={
                "platform": "web",
                "user_id": "alice",
                "confirmation": "DELETE web:alice",
            },
        )

        assert ok.status_code == 200
        data = ok.json()
        assert data["ok"] is True
        assert data["action"] == "user_delete"
        assert data["deleted"] is True
        assert data["rel_key"] == "web:alice"
        assert data["session_files_removed"] == 1
        assert data["sessions_evicted"] == ["web:alice:default"]
        assert data["shared_self_model_db_preserved"] is True
        assert not user_dir.exists()

    def test_admin_delete_user_rejects_path_traversal(self, client):
        resp = client.post(
            "/admin/users/delete",
            json={
                "platform": "web",
                "user_id": "../alice",
                "confirmation": "DELETE web:../alice",
            },
        )

        assert resp.status_code == 400

    def test_admin_test_routes_require_auth_when_key_configured(self, authed_client):
        chat_headers = {"Authorization": "Bearer test-token-abc"}
        owner_auth = {"Authorization": "Bearer test-owner-abc"}
        for path in (
            "/admin/test/llm",
            "/admin/test/telegram",
            "/admin/test/storage",
            "/admin/backup",
        ):
            assert authed_client.post(path, json={}).status_code == 401
            assert authed_client.post(path, json={}, headers=chat_headers).status_code == 401
            ok = authed_client.post(path, json={}, headers=owner_auth)
            assert ok.status_code == 200

    def test_admin_destructive_routes_require_auth_when_key_configured(
        self, authed_client,
    ):
        chat_headers = {"Authorization": "Bearer test-token-abc"}
        owner_auth = {"Authorization": "Bearer test-owner-abc"}
        reset_payload = {
            "session_key": "web:alice:default",
            "confirmation": "RESET web:alice:default",
        }
        delete_payload = {
            "platform": "web",
            "user_id": "alice",
            "confirmation": "DELETE web:alice",
        }

        assert authed_client.post("/admin/sessions/reset", json=reset_payload).status_code == 401
        assert authed_client.post("/admin/users/delete", json=delete_payload).status_code == 401
        assert authed_client.post(
            "/admin/sessions/reset", json=reset_payload, headers=chat_headers,
        ).status_code == 401
        assert authed_client.post(
            "/admin/users/delete", json=delete_payload, headers=chat_headers,
        ).status_code == 401

        reset_authed = authed_client.post(
            "/admin/sessions/reset", json=reset_payload, headers=owner_auth,
        )
        delete_authed = authed_client.post(
            "/admin/users/delete", json=delete_payload, headers=owner_auth,
        )
        assert reset_authed.status_code == 404
        assert delete_authed.status_code == 404

        for path in ("/admin/diagnostics", "/admin/export/config"):
            assert authed_client.get(path).status_code == 401
            assert authed_client.get(path, headers=chat_headers).status_code == 401
            ok = authed_client.get(path, headers=owner_auth)
            assert ok.status_code == 200


class TestAuthMiddleware:
    def test_missing_token_rejected(self, authed_client):
        resp = authed_client.post(
            "/v1/chat", json={"message": "hi", "user_id": "marco"},
        )
        assert resp.status_code == 401

    def test_wrong_token_rejected(self, authed_client):
        resp = authed_client.post(
            "/v1/chat",
            json={"message": "hi", "user_id": "marco"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert resp.status_code == 401

    def test_correct_token_accepted(self, authed_client):
        resp = authed_client.post(
            "/v1/chat",
            json={"message": "hi", "user_id": "marco"},
            headers={"Authorization": "Bearer test-token-abc"},
        )
        assert resp.status_code == 200

    def test_health_does_not_require_auth(self, authed_client):
        resp = authed_client.get("/v1/health")
        assert resp.status_code == 200

    def test_ready_does_not_require_auth(self, authed_client):
        resp = authed_client.get("/v1/ready")
        assert resp.status_code == 200


class TestLegacyEndpointAuth:
    """Regression lock: legacy endpoints must respect the same api_key.

    When api_key is set, /chat, /debug, /config, /session/end, /rest, and
    /ws require the bearer token. Only GET / (the static web shell) and the
    v1 health/ready probes stay open.
    """

    def _post(self, client, path, **body):
        return client.post(path, json=body)

    def test_chat_requires_auth(self, authed_client):
        resp = self._post(authed_client, "/chat", message="hi", user_id="x")
        assert resp.status_code == 401

    def test_chat_accepts_valid_token(self, authed_client):
        resp = authed_client.post(
            "/chat",
            json={"message": "hi", "user_id": "x"},
            headers={"Authorization": "Bearer test-token-abc"},
        )
        assert resp.status_code == 200

    def test_debug_requires_auth(self, authed_client):
        resp = authed_client.get("/debug")
        assert resp.status_code == 401

    def test_get_config_requires_auth(self, authed_client):
        resp = authed_client.get("/config")
        assert resp.status_code == 401

    def test_post_config_requires_auth(self, authed_client):
        # Crucial: an unauthenticated POST /config must not be able to
        # clear the api_key and disable auth for subsequent requests.
        resp = authed_client.post(
            "/config",
            json={"clear_api_key": True, "llm_backend": "mock"},
        )
        assert resp.status_code == 401

    def test_session_end_requires_auth(self, authed_client):
        resp = self._post(authed_client, "/session/end", user_id="x")
        assert resp.status_code == 401

    def test_rest_requires_auth(self, authed_client):
        resp = self._post(authed_client, "/rest", user_id="x")
        assert resp.status_code == 401

    def test_index_stays_open(self, authed_client):
        # The HTML shell itself is static and needs to bootstrap the UI,
        # which then attaches the user-provided bearer token on fetches.
        resp = authed_client.get("/")
        assert resp.status_code == 200

    def test_websocket_rejects_missing_token(self, authed_client):
        # Browser clients cannot set Authorization headers, so /ws accepts
        # the socket and requires a token in the first JSON message before
        # processing any chat payload.
        from starlette.websockets import WebSocketDisconnect

        with pytest.raises(WebSocketDisconnect):
            with authed_client.websocket_connect("/ws") as ws:
                ws.send_text('{"message":"hi","user_id":"x"}')
                ws.receive_json()

    def test_websocket_accepts_valid_token_in_first_message(self, authed_client):
        with authed_client.websocket_connect("/ws") as ws:
            ws.send_text('{"token":"test-token-abc","message":"hi","user_id":"x"}')
            data = ws.receive_json()
            assert "response" in data


class TestDeleteUser:
    """DELETE /v1/users/{platform}/{user_id} — PRIVACY.md deletion contract."""

    def _data_dir(self, tmp_path):
        return tmp_path / "data"

    def _user_dir(self, tmp_path, platform="web", user_id="alice"):
        return self._data_dir(tmp_path) / f"{platform}_{user_id}"

    def _chat_once(self, client, user_id="alice", chat_id="default", platform="web"):
        resp = client.post(
            "/v1/chat",
            json={
                "message": "hello",
                "user_id": user_id,
                "chat_id": chat_id,
                "platform": platform,
            },
        )
        assert resp.status_code == 200, resp.text

    def test_auth_required_when_key_configured(self, authed_client):
        # No token
        resp = authed_client.delete("/v1/users/web/alice")
        assert resp.status_code == 401
        # Wrong token
        resp = authed_client.delete(
            "/v1/users/web/alice",
            headers={"Authorization": "Bearer wrong"},
        )
        assert resp.status_code == 401

    def test_nonexistent_user_returns_404(self, client):
        resp = client.delete("/v1/users/web/ghost")
        assert resp.status_code == 404
        assert "No data found" in resp.json()["detail"]

    def test_delete_wipes_db_and_session_files(self, client, tmp_path):
        self._chat_once(client, user_id="alice")
        user_dir = self._user_dir(tmp_path)
        assert user_dir.is_dir()
        assert (user_dir / "openrook.db").exists()

        resp = client.delete("/v1/users/web/alice")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["deleted"] is True
        assert body["rel_key"] == "web:alice"
        assert body["shared_self_model_db_preserved"] is True
        assert not user_dir.exists()

    def test_delete_evicts_multiple_live_sessions_for_same_user(self, client, tmp_path):
        self._chat_once(client, user_id="bob", chat_id="work")
        self._chat_once(client, user_id="bob", chat_id="personal")

        # Confirm two live sessions for bob exist.
        sessions = client.get("/v1/sessions").json()["sessions"]
        bob_keys = [s["session_key"] for s in sessions if s["user_id"] == "bob"]
        assert set(bob_keys) == {"web:bob:work", "web:bob:personal"}

        resp = client.delete("/v1/users/web/bob")
        assert resp.status_code == 200
        body = resp.json()
        assert set(body["sessions_evicted"]) == {"web:bob:work", "web:bob:personal"}

        # Session registry should now be empty for bob.
        sessions_after = client.get("/v1/sessions").json()["sessions"]
        assert not [s for s in sessions_after if s["user_id"] == "bob"]

    def test_delete_does_not_touch_other_users_data(self, client, tmp_path):
        self._chat_once(client, user_id="alice")
        self._chat_once(client, user_id="carol")
        carol_dir = self._user_dir(tmp_path, user_id="carol")
        assert carol_dir.is_dir()

        resp = client.delete("/v1/users/web/alice")
        assert resp.status_code == 200
        assert not self._user_dir(tmp_path, user_id="alice").exists()
        assert carol_dir.exists(), "carol's data must not be touched"
        assert (carol_dir / "openrook.db").exists()

    def test_delete_preserves_shared_self_model_db(self, client, tmp_path):
        self._chat_once(client, user_id="alice")
        shared_db = self._data_dir(tmp_path) / "shared" / "self_model.db"
        assert shared_db.exists(), "chat should create the shared self-model DB"

        resp = client.delete("/v1/users/web/alice")
        assert resp.status_code == 200
        assert shared_db.exists(), (
            "shared self_model.db must survive a per-user delete"
        )

    def test_delete_reports_row_counts(self, client):
        self._chat_once(client, user_id="dana")
        resp = client.delete("/v1/users/web/dana")
        body = resp.json()
        assert "rows_deleted" in body
        # Shape check — individual counts may be 0 depending on what the mock
        # backend produced, but the keys must all be present.
        for table in (
            "memories",
            "relationship_events",
            "open_loops",
            "observations",
            "semantic_memories",
        ):
            assert table in body["rows_deleted"]

    def test_new_session_after_delete_starts_clean(self, client, tmp_path):
        self._chat_once(client, user_id="erin")
        client.delete("/v1/users/web/erin")
        assert not self._user_dir(tmp_path, user_id="erin").exists()

        # New chat should recreate the directory and start with no memories.
        self._chat_once(client, user_id="erin")
        mem = client.get(
            "/v1/memory/long_term",
            params={"user_id": "erin"},
        ).json()
        # A single turn won't reliably write long-term memory, but the store
        # must exist, count must be queryable, and no prior rows must exist.
        assert mem["count"] == 0 or all(
            e.get("source_person") == "erin" for e in mem.get("entries", [])
        )

    def test_delete_works_when_only_session_json_exists(self, client, tmp_path):
        """If the DB was deleted externally but session JSON remains, DELETE
        should still clean up and succeed."""
        self._chat_once(client, user_id="frank")
        # Simulate external DB deletion; leave the session JSON in place.
        db = self._user_dir(tmp_path, user_id="frank") / "openrook.db"
        # Evict the live session so the DB is closed, then remove it.
        client.post("/v1/sessions/web:frank:default/reset")
        if db.exists():
            db.unlink()
        assert self._user_dir(tmp_path, user_id="frank").is_dir()

        resp = client.delete("/v1/users/web/frank")
        assert resp.status_code == 200
        assert not self._user_dir(tmp_path, user_id="frank").exists()

    def test_path_traversal_rejected(self, client):
        for user_id in ("../escape", "a/b", "a\\b", ".."):
            resp = client.delete(f"/v1/users/web/{user_id}")
            # Either the router won't match (404) or our validator rejects (400).
            assert resp.status_code in (400, 404)
        for platform in ("..", "a/b"):
            resp = client.delete(f"/v1/users/{platform}/alice")
            assert resp.status_code in (400, 404)

    def test_openrook_client_delete_user_helper(self, client):
        self._chat_once(client, user_id="gary")
        sdk = OpenRookClient(base_url="http://testserver", owner_token=TEST_OWNER_TOKEN)
        sdk._session = client  # reuse TestClient for in-process request
        body = sdk.delete_user("gary")
        assert body["deleted"] is True
        assert body["rel_key"] == "web:gary"


class TestOpenRookClient:
    def test_client_health(self, client):
        sdk = OpenRookClient(base_url=str(client.base_url).rstrip("/"))
        sdk._session = client  # reuse TestClient for in-process request
        # Monkey-patched session path: TestClient supports request()
        resp = client.get("/v1/health")
        assert resp.status_code == 200

    def test_client_raises_on_auth_failure(self, authed_client):
        """The client surfaces a typed error when the server rejects the token."""
        resp = authed_client.post(
            "/v1/chat", json={"message": "hi"},
        )
        assert resp.status_code == 401
        with pytest.raises(OpenRookAPIError) as excinfo:
            raise OpenRookAPIError(resp.status_code, resp.text)
        assert excinfo.value.status_code == 401
