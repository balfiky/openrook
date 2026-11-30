"""Tests for the web interface — Phase 7."""

import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
import interface.api as interface_api

from interface.api import (
    AdminSoulUpdateRequest,
    ChatRequest,
    ConfigUpdateRequest,
    EndSessionRequest,
    RestRequest,
    chat,
    debug,
    end_session,
    favicon,
    get_config,
    index,
    rest,
    admin_update_soul,
    set_pipeline,
    set_session_manager,
    update_config,
)
from interface.routes_study import study_last_turn
from pipeline import CognitivePipeline
from tests._fakes import VaryingMockLLMBackend as MockLLMBackend
from runtime.config import RuntimeConfig
from runtime.sessions.manager import SessionManager

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def reset_pipeline():
    """Reset the global pipeline before each test."""
    set_session_manager(None)
    interface_api._telegram_task = None
    interface_api._telegram_channel = None
    backend = MockLLMBackend(response="Test response.")
    pipe = CognitivePipeline(llm_backend=backend)
    set_pipeline(pipe)
    yield
    set_pipeline(None)
    set_session_manager(None)
    interface_api._telegram_task = None
    interface_api._telegram_channel = None


async def _chat(
    message: str,
    *,
    user_id: str = "default",
    chat_id: str = "default",
):
    """The reply, plus the turn record as the owner reads it (a chat response carries only the reply)."""
    reply = await chat(ChatRequest(message=message, user_id=user_id, chat_id=chat_id))
    assert set(reply.model_dump()) == {"response"}
    owner = study_last_turn(user_id=user_id, chat_id=chat_id)
    return SimpleNamespace(response=reply.response, debug=owner["debug"])


async def _debug(*, user_id: str = "default", chat_id: str = "default"):
    return await debug(user_id=user_id, chat_id=chat_id)


async def _end_session(*, user_id: str = "default", chat_id: str = "default"):
    return await end_session(EndSessionRequest(user_id=user_id, chat_id=chat_id))


async def _rest(
    *,
    hours: float,
    user_id: str = "default",
    chat_id: str = "default",
):
    return await rest(RestRequest(hours=hours, user_id=user_id, chat_id=chat_id))


class TestChatEndpoint:
    @pytest.mark.keyword_reader
    async def test_chat_returns_response(self):
        resp = await _chat("Hello", user_id="alice")
        assert resp.response == "Test response."
        assert resp.debug

    async def test_chat_debug_has_modulators(self):
        resp = await _chat("Hello")
        debug = resp.debug
        assert "modulator_snapshot" in debug
        assert "arousal" in debug["modulator_snapshot"]
        assert "energy_after" in debug

    async def test_chat_debug_has_relationship_view_and_explanation(self):
        resp = await _chat("Hello")
        debug = resp.debug
        assert "relationship_view" in debug
        assert "explanation" in debug
        view = debug["relationship_view"]
        assert view["modulators"]["arousal"]["delta"] is None
        assert view["trust"]["delta"] is None
        assert view["memory_used"]["relationship_context_used"] in {True, False}

    @pytest.mark.keyword_reader
    async def test_chat_debug_has_event(self):
        resp = await _chat("I'm so angry!")
        debug = resp.debug
        assert debug["event_classified"] != ""
        assert debug["event_intensity"] > 0

    async def test_chat_debug_has_profiles(self):
        resp = await _chat("Hello", user_id="bob")
        debug = resp.debug
        assert debug["person_profile"] is not None
        assert debug["person_profile"]["person_id"] == "bob"
        assert debug["self_profile"] is not None

    async def test_chat_default_user_id(self):
        resp = await _chat("Hi")
        debug = resp.debug
        assert debug["user_id"] == "default"

    @pytest.mark.keyword_reader
    async def test_session_manager_path_isolates_web_sessions(self):
        set_pipeline(None)
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SessionManager(
                RuntimeConfig(data_dir=tmpdir),
                backend_factory=lambda: MockLLMBackend(response="Test response."),
            )
            set_session_manager(manager)
            try:
                await _chat(
                    "You are useless!",
                    user_id="alice",
                    chat_id="alice-tab",
                )
                await _chat("Hello", user_id="bob", chat_id="bob-tab")

                alice_debug = await _debug(user_id="alice", chat_id="alice-tab")
                bob_debug = await _debug(user_id="bob", chat_id="bob-tab")

                assert alice_debug["last_turn"]["social_state"]["h"] > 0
                assert bob_debug["last_turn"]["social_state"]["h"] == 0
                assert bob_debug["unresolved_count"] == 0
                assert bob_debug["emotion_label"] != "fearful"
            finally:
                await manager.shutdown()


class TestDebugEndpoint:
    async def test_debug_returns_state(self):
        data = await _debug()
        assert "modulator_snapshot" in data
        assert "emotion_label" in data
        assert "energy" in data

    async def test_debug_reflects_chat(self):
        await _chat("Hello")
        data = await _debug()
        assert data["short_term_count"] > 0


class TestSessionEndpoint:
    async def test_end_session(self):
        await _chat("Hello")
        await _chat("Thanks!")
        data = await _end_session()
        assert set(data) == {"memories_written"}

    async def test_owner_end_session_keeps_the_full_digest(self):
        await _chat("Hello")
        data = await interface_api.owner_end_session(EndSessionRequest(user_id="default", chat_id="default"))
        assert {"summary", "trust_delta", "energy_drain", "emotional_arc_label", "memories_written"} <= set(data)

    async def test_end_session_clears_short_term(self):
        await _chat("Hello")
        await _end_session()
        debug_state = await _debug()
        assert debug_state["short_term_count"] == 0


class TestRestEndpoint:
    async def test_rest_recovers_energy(self):
        # Drain some energy
        for i in range(10):
            await _chat(f"Message {i}")
        debug_before = await _debug()
        energy_before = debug_before["energy"]

        data = await _rest(hours=2.0)
        assert data == {"hours": 2.0}  # the chat page is told nothing about modelled energy
        owner = await interface_api.owner_rest(RestRequest(hours=2.0, user_id="default", chat_id="default"))
        assert owner["energy_after"] >= owner["energy_before"] > energy_before


class TestV2DebugFields:
    """Verify v2 debug fields are present in chat and debug endpoints."""

    async def test_chat_has_anticipation(self):
        debug = (await _chat("Hello")).debug
        assert "anticipation" in debug
        ant = debug["anticipation"]
        assert ant is not None
        assert "predicted_topics" in ant
        assert "confidence" in ant
        assert "basis" in ant

    async def test_chat_has_dialogue_trace(self):
        debug = (await _chat("Hello")).debug
        assert "dialogue_trace" in debug
        trace = debug["dialogue_trace"]
        assert trace is not None
        assert "rounds" in trace
        # Calm messages may have 0 rounds (inner dialogue skipped)
        assert isinstance(trace["rounds"], list)
        assert "tension_level" in trace
        assert "dominant_path" in trace
        assert "total_llm_calls" in trace

    async def test_chat_has_defense_field(self):
        debug = (await _chat("Hello")).debug
        assert "defense_activation" in debug
        # Calm message — defense should be None
        assert debug["defense_activation"] is None

    async def test_chat_has_unresolved_count(self):
        debug = (await _chat("Hello")).debug
        assert "unresolved_count" in debug
        assert isinstance(debug["unresolved_count"], int)

    async def test_chat_has_unresolved_items(self):
        debug = (await _chat("Hello")).debug
        assert "unresolved_items" in debug
        assert isinstance(debug["unresolved_items"], list)

    async def test_chat_has_resolution_in_snapshot(self):
        debug = (await _chat("Hello")).debug
        assert "resolution" in debug["modulator_snapshot"]

    async def test_debug_endpoint_has_resolution(self):
        resp = await _debug()
        assert "resolution" in resp["modulator_snapshot"]
        assert "unresolved_count" in resp
        assert "unresolved_items" in resp

    async def test_spike_creates_unresolved_in_debug(self):
        debug = (
            await _chat("You betrayed and deceived me completely!")
        ).debug
        if debug["is_spike"]:
            assert debug["unresolved_count"] > 0
            assert len(debug["unresolved_items"]) > 0
            item = debug["unresolved_items"][0]
            assert "source" in item
            assert "intensity" in item
            assert "decay_rate" in item


class TestIndexPage:
    async def test_serves_html(self):
        resp = index()
        html = resp.body.decode()
        assert resp.status_code == 200
        assert "OpenRook" in html
        assert "<!DOCTYPE html>" in html

    async def test_markdown_renderer_avoids_invalid_lookbehind_regex(self):
        html = index().body.decode()
        assert "(?<!" not in html

    async def test_chat_page_shows_nothing_from_inside(self):
        html = index().body.decode()
        for text in ("Anticipation", "Inner Dialogue", "Why This Response?", "Why this response?",
                     "What OpenRook Remembers", 'id="personaPanel"', 'id="debugPanel"', 'id="whyBtn"',
                     "mood-indicator", "Modeled mood"):
            assert text not in html, text
        assert 'href="/settings" title="Settings"' in html
        assert "Settings" in html
        assert "Save" in html

    async def test_has_admin_console_hooks(self):
        html = index().body.decode()
        js = interface_api.brand_asset("chat.js").body.decode()
        picker = interface_api.brand_asset("lib/llm-model-picker.js").body.decode()
        assert "Admin" in html
        assert "/admin/config" in js
        assert "/admin/test/llm" in js
        assert "/admin/test/telegram" in js
        assert "/admin/test/storage" in js
        assert "/admin/diagnostics" in js
        assert "/admin/export/config" in js
        assert "/admin/backup" in js
        # Reset and memory wipe moved out of the chat into Settings > Testing (Phase 7).
        testing = (Path(__file__).resolve().parents[1] / "interface/static/testing.js").read_text(encoding="utf-8")
        assert "/admin/sessions/reset" in testing and "/admin/users/delete" in testing
        assert "/admin/sessions/reset" not in js and "/admin/users/delete" not in js
        assert "Agentic Tools" in html
        assert "cfg-autonomy_level" in html
        assert "cfg-character_independence" in html
        assert "wiz-character_independence" not in html
        assert "wiz-character_independence" not in js
        assert "High-risk local" in html
        assert "Maintenance" in html
        assert "Delete User Data" not in html  # moved to Settings > Testing
        assert "Mark first-run setup complete" in html
        assert '<link rel="icon" type="image/svg+xml" href="/assets/openrook-icon.svg">' in html
        assert "clearGenericKey" in js
        assert "hosted:      { backend: 'openai_compatible'" in js
        assert "Hosted OpenAI-compatible gateway" in js
        assert "live: true" in js
        assert "['local', 'vllm', 'hosted', 'codex'].includes(wizardPreset)" in js
        assert 'import { attachModelPicker } from "/assets/lib/llm-model-picker.js";' in js
        assert "return attachModelPicker(" in js
        assert "/admin/codex/models" in picker
        assert "/admin/llm/models" in picker
        assert "options.loadSoul !== false" in js
        assert "wiz-soul-archetype" in html and "Show identity file" in html
        assert 'id="wiz-soul-name" type="text" value="OpenRook"' in html
        assert "First Experience" in html
        assert "wizardBuildSoulPayload" in js
        assert "/admin/life/experiences/text" in js
        assert "/admin/life/experiences/upload" in js

    async def test_static_shell_has_accessibility_and_metadata_hooks(self):
        html = index().body.decode()
        js = interface_api.brand_asset("chat.js").body.decode()
        assert '<meta name="description"' in html
        assert '<header class="header">' in html
        assert '<main class="main">' in html
        assert 'href="/settings" title="Settings"' in html
        assert 'aria-label="Open settings"' in html
        assert '<h1 class="empty-title" id="emptyTitle">' in html
        assert 'id="msgInput"' in html
        assert 'aria-label="Message composer"' in html
        assert 'id="sendBtn"' in html
        assert 'aria-label="Send message"' in html
        assert 'id="sendBtn" data-action="send-message" aria-label="Send message" disabled' in html
        assert "function updateSendButtonState()" in js
        assert "mood-indicator" not in html

    def test_rook_brand_assets_are_served(self):
        for name in ("openrook-icon.svg", "openrook-mark.svg"):
            resp = interface_api.brand_asset(name)
            assert resp.status_code == 200
            assert resp.media_type == "image/svg+xml"
            assert resp.body.startswith(b"<svg")

    @pytest.mark.parametrize("extension", ["svg", "css", "js"])
    def test_brand_asset_serves_only_the_validated_canonical_path(
        self, tmp_path, monkeypatch, extension,
    ):
        package = tmp_path / "interface"
        static = package / "static"
        (static / "nested" / "deep").mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / f"probe.{extension}").write_text("outside")
        (static / "nested" / "escape").mkdir()
        (static / "nested" / "escape" / f"probe.{extension}").write_text("inside")
        (static / "alias").symlink_to(static / "nested" / "deep")
        (static / "escape").symlink_to(outside)
        monkeypatch.setattr(interface_api, "__file__", str(package / "api.py"))

        resp = interface_api.brand_asset(f"alias/../escape/probe.{extension}")

        assert resp.body == b"inside"

    @pytest.mark.parametrize("extension", ["svg", "css", "js"])
    def test_brand_asset_rejects_symlink_escape(self, tmp_path, monkeypatch, extension):
        package = tmp_path / "interface"
        static = package / "static"
        static.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / f"probe.{extension}").write_text("outside")
        (static / "escape").symlink_to(outside)
        monkeypatch.setattr(interface_api, "__file__", str(package / "api.py"))

        with pytest.raises(HTTPException) as exc:
            interface_api.brand_asset(f"escape/probe.{extension}")

        assert exc.value.status_code == 404

    @pytest.mark.parametrize("extension", ["svg", "css", "js"])
    def test_missing_brand_asset_returns_404(self, extension):
        with pytest.raises(HTTPException) as exc:
            interface_api.brand_asset(f"missing-brand-asset.{extension}")

        assert exc.value.status_code == 404

    def test_packaged_svg_takes_precedence_over_diagram_fallback(self, tmp_path, monkeypatch):
        package = tmp_path / "interface"
        static = package / "static"
        static.mkdir(parents=True)
        diagrams = tmp_path / "docs" / "diagrams"
        diagrams.mkdir(parents=True)
        (static / "shared.svg").write_text("<svg>packaged</svg>")
        (diagrams / "shared.svg").write_text("<svg>diagram</svg>")
        (diagrams / "legacy.svg").write_text("<svg>legacy</svg>")
        monkeypatch.setattr(interface_api, "__file__", str(package / "api.py"))

        assert interface_api.brand_asset("shared.svg").body == b"<svg>packaged</svg>"
        assert interface_api.brand_asset("legacy.svg").body == b"<svg>legacy</svg>"

    async def test_favicon_returns_body(self):
        resp = await favicon()
        assert resp.status_code == 200
        assert resp.media_type == "image/svg+xml"
        assert resp.body == interface_api.brand_asset("openrook-icon.svg").body

    async def test_admin_route_redirects_to_settings(self):
        resp = interface_api.admin_index()
        assert resp.status_code == 307
        assert resp.headers["location"] == "/settings"

    async def test_persona_route_redirects_to_settings_observability(self):
        resp = interface_api.persona_index()
        assert resp.status_code == 307
        assert resp.headers["location"] == "/settings#observability"


class TestPersonaDashboard:
    async def test_admin_persona_state_observes_all_active_channels(self):
        set_pipeline(None)
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SessionManager(
                RuntimeConfig(data_dir=tmpdir),
                backend_factory=lambda: MockLLMBackend(response="Test response."),
            )
            set_session_manager(manager)
            try:
                await manager.handle_message("web", "alice", "browser", "hello")
                await manager.handle_message("telegram", "alice", "100", "I am worried")

                data = await interface_api.admin_persona_state()

                assert data["count"] == 2
                assert data["channel_counts"] == {"telegram": 1, "web": 1}
                keys = {item["session_key"] for item in data["sessions"]}
                assert keys == {"web:alice:browser", "telegram:alice:100"}
                telegram = next(
                    item for item in data["sessions"]
                    if item["platform"] == "telegram"
                )
                assert telegram["persona_view"]["active"] is True
                assert telegram["persona_view"]["emotions"]["simple_label"]
            finally:
                await manager.shutdown()

    async def test_admin_persona_state_does_not_create_sessions(self):
        set_pipeline(None)
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SessionManager(
                RuntimeConfig(data_dir=tmpdir),
                backend_factory=lambda: MockLLMBackend(response="Test response."),
            )
            set_session_manager(manager)
            try:
                data = await interface_api.admin_persona_state()

                assert data["count"] == 0
                assert data["sessions"] == []
                assert manager.active_sessions == {}
            finally:
                await manager.shutdown()


class TestConfigEndpoint:
    async def test_get_config_hides_secret_values(self, monkeypatch, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(
            telegram_token="secret-token",
            llm_api_key="generic-key",
            telegram_allowlist={"123", "456"},
            llm_backend="openai_compatible",
            llm_model="demo-model",
        ).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        data = await get_config()

        assert data["config"]["telegram_token"] == ""
        assert data["config"]["llm_api_key"] == ""
        assert data["secret_status"]["telegram_token"] is True
        assert data["secret_status"]["llm_api_key"] is True
        assert data["config"]["telegram_allowlist"] == ["123", "456"]

    async def test_update_config_preserves_secret_when_blank(self, monkeypatch, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(
            telegram_token="keep-me",
            llm_backend="mock",
        ).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        await update_config(ConfigUpdateRequest(
            data_dir="custom-data",
            llm_backend="openai_compatible",
            llm_base_url="http://127.0.0.1:8000/v1",
            llm_model="demo-model",
            telegram_token="",
        ))

        saved = RuntimeConfig.from_yaml(str(path))
        assert saved.data_dir == "custom-data"
        assert saved.llm_backend == "openai_compatible"
        assert saved.telegram_token == "keep-me"

    async def test_update_config_can_clear_secret(self, monkeypatch, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(
            telegram_token="remove-me",
            llm_backend="mock",
        ).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        result = await update_config(ConfigUpdateRequest(
            clear_telegram_token=True,
        ))

        saved = RuntimeConfig.from_yaml(str(path))
        assert saved.telegram_token == ""
        assert result["secret_status"]["telegram_token"] is False

    async def test_update_config_preserves_tool_settings_when_omitted(self, monkeypatch, tmp_path):
        """Saving the web Settings form must not silently flip tool flags back.

        The UI form does not surface ``tools_enabled`` /
        ``shell_tool_enabled`` / ``tools_workspace``. Before the fix, a
        plain save wiped them to False/"" because Pydantic defaulted the
        missing fields. Now the handler treats ``None`` as "leave
        unchanged" and only overrides when the client explicitly sets a
        value.
        """
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(
            llm_backend="mock",
            tools_enabled=True,
            autonomy_level="high_risk",
            tools_workspace="/tmp/openrook_ws",
            shell_tool_enabled=True,
            shell_command_allowlist=["git", "ls"],
            mcp_tool_categories={"mcp.github.*": "external_action"},
            mcp_strict_categories=True,
        ).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        await update_config(ConfigUpdateRequest(llm_backend="mock"))

        saved = RuntimeConfig.from_yaml(str(path))
        assert saved.tools_enabled is True
        assert saved.autonomy_level == "high_risk"
        assert saved.tools_workspace == "/tmp/openrook_ws"
        assert saved.shell_tool_enabled is True
        assert saved.shell_command_allowlist == ["git", "ls"]
        assert saved.mcp_tool_categories == {"mcp.github.*": "external_action"}
        assert saved.mcp_strict_categories is True

    async def test_update_config_can_toggle_tool_settings(self, monkeypatch, tmp_path):
        """An explicit value in the request does take effect."""
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(llm_backend="mock").write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        await update_config(ConfigUpdateRequest(
            llm_backend="mock",
            tools_enabled=True,
            autonomy_level="autonomous",
            tools_workspace="/tmp/openrook_ws2",
            shell_command_allowlist=["git", "  rg  ", ""],
            mcp_tool_categories={"mcp.cal.get_hook": "  EXTERNAL_ACTION  "},
            mcp_strict_categories=True,
        ))

        saved = RuntimeConfig.from_yaml(str(path))
        assert saved.tools_enabled is True
        assert saved.autonomy_level == "autonomous"
        assert saved.tools_workspace == "/tmp/openrook_ws2"
        assert saved.shell_command_allowlist == ["git", "rg"]
        # shell_tool_enabled was not specified → remains default False.
        assert saved.shell_tool_enabled is False
        # mcp category values are normalized to lowercase
        assert saved.mcp_tool_categories == {"mcp.cal.get_hook": "external_action"}
        assert saved.mcp_strict_categories is True

    async def test_update_config_rejects_invalid_mcp_category(self, monkeypatch, tmp_path):
        """An invalid mcp_tool_categories value is a 400, not a silent save."""
        from fastapi import HTTPException

        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(llm_backend="mock").write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        with pytest.raises(HTTPException) as exc_info:
            await update_config(ConfigUpdateRequest(
                llm_backend="mock",
                mcp_tool_categories={"tool_x": "harmless"},
            ))
        assert exc_info.value.status_code == 400
        assert "invalid category" in exc_info.value.detail
        # Nothing was persisted
        saved = RuntimeConfig.from_yaml(str(path))
        assert saved.mcp_tool_categories == {}

    async def test_update_config_reloads_web_session_manager(self, monkeypatch, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(llm_backend="mock").write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        set_pipeline(None)
        manager = SessionManager(
            RuntimeConfig(data_dir=str(tmp_path / "data")),
            backend_factory=lambda: MockLLMBackend(response="Test response."),
        )
        set_session_manager(manager)

        result = await update_config(ConfigUpdateRequest(
            llm_backend="mock",
            max_active_sessions=12,
        ))

        assert result["reloaded_web_manager"] is True

    async def test_update_config_reports_restart_required_fields(self, monkeypatch, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(
            llm_backend="mock",
            debug_port=8077,
            llm_model="old-model",
        ).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        async def fake_restart(_config: RuntimeConfig) -> None:
            return None

        monkeypatch.setattr(interface_api, "_restart_telegram_channel", fake_restart)

        result = await update_config(ConfigUpdateRequest(
            llm_backend="mock",
            debug_port=9001,
            llm_model="new-model",
        ))

        apply_state = result["apply_state"]
        assert apply_state["restart_required"] is True
        assert apply_state["restart_required_fields"] == ["debug_port"]
        assert "llm_model" not in apply_state["restart_required_fields"]

    @pytest.mark.parametrize("execution_mode,feedback_mode", [("batch", "legacy"), ("closed_loop", "receipts")])
    async def test_update_config_preserves_every_runtime_config_field(
        self, monkeypatch, tmp_path, execution_mode, feedback_mode
    ):
        """Dynamic completeness guard for the field-by-field reconstruction.

        ``update_config`` rebuilds ``RuntimeConfig`` field-by-field; any
        field added to ``RuntimeConfig`` but forgotten in the handler is
        silently reset to its default on every save. This test iterates the
        live dataclass fields, gives every one a distinctive non-default
        value, sends an *empty* update (everything = "leave unchanged"),
        and asserts each value survives the YAML round trip — so it
        automatically covers fields added in the future without edits here.
        Coupled execution/feedback settings exercise both valid combinations.
        """
        import dataclasses

        # Fields whose values are constrained by validators on the load or
        # save path — hardcode a VALID non-default instead of a synthetic
        # "x_<name>" value.
        constrained: dict[str, object] = {
            # _normalize_autonomy_level: off|assisted|autonomous|high_risk
            # (default "assisted").
            "autonomy_level": "autonomous",
            "research_birth_policy": "uncommitted",
            "research_action_framing": "conversational",
            "research_action_feedback": feedback_mode,
            "research_execution_mode": execution_mode,
            "research_context_mode": "task_only",
            "research_memory_mode": "procedures",
            "research_appraisal_mode": "attention",
            "research_inference_retries": 2,
            # create_llm_backend kinds; "mock" is the test backend
            # (default "auto").
            "llm_backend": "mock",
            "llm_auxiliary_timeout_seconds": 120,
            # None by default; an integer within core.inference.READING_OUTPUT_TOKENS_RANGE.
            "llm_reading_max_output_tokens": 6000,
            "llm_thought_max_output_tokens": 7000,
            # runtime.learning_budget.from_config: local|cloud
            # (default "local").
            "learning_budget_kind": "cloud",
            # normalize_mcp_tool_categories: values must be in
            # VALID_MCP_TOOL_CATEGORIES (default {}).
            "mcp_tool_categories": {"mcp.x.*": "read_only"},
        }
        # Fields update_config intentionally clears/transforms on save.
        # Currently EMPTY on purpose: even the secrets (telegram_token,
        # llm_api_key, api_key) are preserved on an empty request — their
        # clear_* flags default to False and blank strings mean "keep
        # existing" — so they must survive and are asserted like everything
        # else. Add a field here ONLY if the handler deliberately
        # drops/rewrites it on an empty update.
        intentionally_transformed: set[str] = set()

        expected: dict[str, object] = {}
        for f in dataclasses.fields(RuntimeConfig):
            default = (
                f.default
                if f.default is not dataclasses.MISSING
                else f.default_factory()
            )
            if f.name in constrained:
                value = constrained[f.name]
            elif isinstance(default, bool):
                value = not default
            elif isinstance(default, str):
                value = "x_" + f.name
            elif isinstance(default, (int, float)):
                value = default + 7
            elif isinstance(default, list):
                value = ["x_" + f.name]
            elif isinstance(default, set):
                value = {"x_" + f.name}
            elif isinstance(default, dict):
                value = {"x_" + f.name: "x"}
            else:
                pytest.fail(
                    f"RuntimeConfig.{f.name} has unsupported default type "
                    f"{type(default).__name__}; teach this guard test how to "
                    "build a distinctive non-default value for it"
                )
            assert value != default or f.name in {"research_execution_mode", "research_action_feedback"}, (
                f"guard test bug: value for RuntimeConfig.{f.name} must "
                "differ from the field default to detect resets"
            )
            expected[f.name] = value

        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(**expected).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        async def fake_restart(_config: RuntimeConfig) -> None:
            return None

        monkeypatch.setattr(
            interface_api, "_restart_telegram_channel", fake_restart
        )

        await update_config(ConfigUpdateRequest())

        saved = RuntimeConfig.from_yaml(str(path))
        dropped = {
            f.name: (getattr(saved, f.name), expected[f.name])
            for f in dataclasses.fields(RuntimeConfig)
            if f.name not in intentionally_transformed
            and getattr(saved, f.name) != expected[f.name]
        }
        assert not dropped, (
            "update_config reset these RuntimeConfig fields on an empty "
            "save — wire each through ConfigUpdateRequest and the handler "
            "in interface/api.py: "
            + "; ".join(
                f"{name}: saved={got!r}, expected={want!r}"
                for name, (got, want) in sorted(dropped.items())
            )
        )

    async def test_update_config_restarts_telegram_polling(self, monkeypatch, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(
            llm_backend="mock",
            telegram_token="keep-me",
            telegram_allowlist={"123"},
        ).write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        captured: list[RuntimeConfig] = []

        async def fake_restart(config: RuntimeConfig) -> None:
            captured.append(config)

        monkeypatch.setattr(interface_api, "_restart_telegram_channel", fake_restart)

        set_pipeline(None)
        manager = SessionManager(
            RuntimeConfig(data_dir=str(tmp_path / "data")),
            backend_factory=lambda: MockLLMBackend(response="Test response."),
        )
        set_session_manager(manager)

        result = await update_config(ConfigUpdateRequest(
            llm_backend="mock",
            telegram_allowlist=["456", "789"],
        ))

        assert result["reloaded_web_manager"] is True
        assert len(captured) == 1
        assert captured[0].telegram_token == "keep-me"
        assert captured[0].telegram_allowlist == {"456", "789"}

    async def test_restart_telegram_skips_malformed_token(self, monkeypatch):
        started = False

        async def fake_start(_config):
            nonlocal started
            started = True

        monkeypatch.setattr(interface_api, "_start_telegram", fake_start)
        await interface_api._restart_telegram_channel(
            RuntimeConfig(telegram_token="not-a-real-token")
        )

        assert started is False
        assert interface_api._telegram_task is None

    async def test_admin_runtime_reload_applies_saved_config(self, monkeypatch, tmp_path):
        path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(llm_backend="mock").write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))

        captured: list[RuntimeConfig] = []

        async def fake_restart(config: RuntimeConfig) -> None:
            captured.append(config)

        monkeypatch.setattr(interface_api, "_restart_telegram_channel", fake_restart)
        set_pipeline(None)
        manager = SessionManager(
            RuntimeConfig(data_dir=str(tmp_path / "data")),
            backend_factory=lambda: MockLLMBackend(response="Test response."),
        )
        set_session_manager(manager)

        result = await interface_api.admin_reload_runtime()

        assert result["ok"] is True
        assert result["action"] == "runtime_reload"
        assert result["reloaded_web_manager"] is True
        assert captured and captured[0].llm_backend == "mock"

    async def test_admin_runtime_restart_requires_confirmation(self):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc:
            await interface_api.admin_restart_runtime(
                interface_api.AdminRuntimeRestartRequest(confirmation="restart")
            )
        assert exc.value.status_code == 400

    async def test_admin_runtime_restart_schedules_process_restart(self, monkeypatch):
        scheduled: list[bool] = []

        def fake_schedule() -> list[str]:
            scheduled.append(True)
            return ["python", "openrook-web"]

        monkeypatch.setattr(interface_api, "_schedule_process_restart", fake_schedule)

        result = await interface_api.admin_restart_runtime(
            interface_api.AdminRuntimeRestartRequest(confirmation="RESTART")
        )

        assert result["scheduled"] is True
        assert result["runtime_drain"]["telegram_stopped"] is True
        assert result["argv"] == ["python", "openrook-web"]
        assert scheduled == [True]


class TestAdminSoul:
    async def test_get_admin_soul_returns_current_identity(self):
        data = await interface_api.admin_get_soul()
        assert "soul" in data
        assert data["soul"]["name"]  # non-empty
        assert isinstance(data["soul"]["core_values"], dict)
        assert isinstance(data["soul"]["likes"], list)
        assert "is_default_name" in data
        assert "notes" in data and data["notes"]

    async def test_post_admin_soul_writes_yaml(self, monkeypatch, tmp_path):
        import yaml as _yaml
        from interface.api import AdminSoulUpdateRequest

        target = tmp_path / "soul.yaml"
        monkeypatch.setattr(interface_api, "_soul_yaml_path", lambda: str(target))

        req = AdminSoulUpdateRequest(
            name="Iris",
            identity="A precise research companion.",
            voice="calm, direct",
            relational_stance="supportive",
            growth_policy="stable core, drifting voice",
            likes=["clarity", "  ", "honesty"],
            dislikes=["noise"],
            boundaries=["Never fabricate citations."],
            core_values={"honesty": 0.95, "kindness": 0.8},
            initial_traits={"calm": 0.8},
        )
        result = await interface_api.admin_update_soul(req)

        assert result["saved"] is True
        assert result["path"] == str(target)
        assert target.exists()

        loaded = _yaml.safe_load(target.read_text())
        assert loaded["soul"]["name"] == "Iris"
        assert loaded["soul"]["likes"] == ["clarity", "honesty"]
        assert loaded["soul"]["core_values"]["honesty"] == 0.95
        assert loaded["soul"]["initial_traits"]["calm"] == 0.8

    def test_admin_soul_request_rejects_out_of_range_weight(self):
        from pydantic import ValidationError
        from interface.api import AdminSoulUpdateRequest

        with pytest.raises(ValidationError):
            AdminSoulUpdateRequest(name="x", core_values={"k": 1.5})
        with pytest.raises(ValidationError):
            AdminSoulUpdateRequest(name="x", initial_traits={"k": -0.1})

    def test_admin_soul_request_rejects_empty_name(self):
        from pydantic import ValidationError
        from interface.api import AdminSoulUpdateRequest

        with pytest.raises(ValidationError):
            AdminSoulUpdateRequest(name="")
        with pytest.raises(ValidationError):
            AdminSoulUpdateRequest(name="   ")  # stripped to empty

    def test_admin_soul_request_trims_list_entries(self):
        from interface.api import AdminSoulUpdateRequest

        req = AdminSoulUpdateRequest(
            name="x",
            likes=["clarity", "  ", "", " honesty "],
            boundaries=["  Do not pretend certainty when uncertain.  "],
        )
        assert req.likes == ["clarity", "honesty"]
        assert req.boundaries == ["Do not pretend certainty when uncertain."]


class TestAdminSoulImport:
    async def test_import_parses_top_level_soul_yaml(self):
        from interface.api import AdminSoulImportRequest, admin_import_soul

        result = await admin_import_soul(
            AdminSoulImportRequest(
                raw="""
soul:
  name: Jarvis
  identity: Sharp collaborator.
  voice: Sarcastic, concise.
  relational_stance: Works with the user.
  likes:
    - simple code
  core_values:
    clarity: 0.9
"""
            )
        )

        assert result["ok"] is True
        assert result["source"] == "yaml"
        assert result["draft"]["name"] == "Jarvis"
        assert result["draft"]["likes"] == ["simple code"]
        assert result["draft"]["core_values"]["clarity"] == 0.9

    async def test_import_parses_plain_identity_document(self):
        from interface.api import AdminSoulImportRequest, admin_import_soul

        result = await admin_import_soul(
            AdminSoulImportRequest(
                raw="""
Name: Jarvis

You are Jarvis. Not an assistant. Sharp, opinionated, and concise.

Core tone: Sarcasm is your native language. Warm underneath the bite.

Boundaries: Never say as an AI. Never use the word delve.
"""
            )
        )

        assert result["ok"] is True
        assert result["source"] == "text"
        assert result["draft"]["name"] == "Jarvis"
        assert "You are Jarvis" in result["draft"]["identity"]
        assert "Sarcasm" in result["draft"]["voice"]
        assert "Never say as an AI" in result["draft"]["boundaries"]

    async def test_import_preserves_single_text_export_sections(self):
        from interface.api import AdminSoulImportRequest, admin_import_soul

        result = await admin_import_soul(
            AdminSoulImportRequest(
                raw="""
Name: Jarvis

You are Jarvis.

Core tone: Sarcastic, concise.

Relational stance: Works with the user, not for them.

Growth policy: Mood can drift; core stays fixed.

Likes: black coffee, simple code

Dislikes: corporate jargon, overengineering

Boundaries: Never say as an AI. Never use the word delve.
"""
            )
        )

        draft = result["draft"]
        assert draft["voice"] == "Sarcastic, concise."
        assert draft["relational_stance"] == "Works with the user, not for them."
        assert draft["growth_policy"] == "Mood can drift; core stays fixed."
        assert draft["likes"] == ["black coffee", "simple code"]
        assert draft["dislikes"] == ["corporate jargon", "overengineering"]

    async def test_import_rejects_plain_document_without_name(self):
        from fastapi import HTTPException
        from interface.api import AdminSoulImportRequest, admin_import_soul

        with pytest.raises(HTTPException) as exc:
            await admin_import_soul(
                AdminSoulImportRequest(raw="You are a sharp collaborator.")
            )
        assert exc.value.status_code == 400
        assert "Name:" in exc.value.detail


class TestAdminSetupDefaultSoul:
    async def test_default_soul_reason_surfaces_when_name_is_openrook(
        self, monkeypatch, tmp_path
    ):
        """Setup flagged default_soul when soul.name is still the built-in 'OpenRook'."""
        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        RuntimeConfig(data_dir=str(tmp_path / "data")).write_yaml(str(runtime_cfg_path))
        # The real config/soul.yaml ships with name "OpenRook", so default_soul should fire.
        data = await interface_api.admin_status()
        assert "default_soul" in data["setup"]["reasons"]

    async def test_default_soul_reason_clears_when_name_changed(
        self, monkeypatch, tmp_path
    ):
        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        RuntimeConfig(data_dir=str(tmp_path / "data")).write_yaml(str(runtime_cfg_path))
        monkeypatch.setattr(interface_api, "_soul_looks_default", lambda: False)
        data = await interface_api.admin_status()
        assert "default_soul" not in data["setup"]["reasons"]


class TestAdminSoulSave:
    async def test_identity_save_detaches_session_manager_without_waiting(
        self, monkeypatch, tmp_path
    ):
        """Saving identity should return even if old session shutdown is slow."""

        class HangingManager:
            def __init__(self) -> None:
                self.active_sessions = {"web:u:c": object()}
                self.shutdown_started = asyncio.Event()

            async def shutdown(self) -> None:
                self.shutdown_started.set()
                await asyncio.Event().wait()

        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
        RuntimeConfig(data_dir=str(tmp_path / "data")).write_yaml(str(runtime_cfg_path))
        manager = HangingManager()
        set_session_manager(manager)  # type: ignore[arg-type]
        interface_api._background_shutdown_tasks.clear()

        try:
            result = await asyncio.wait_for(
                admin_update_soul(
                    AdminSoulUpdateRequest(
                        name="Baheer",
                        identity="A wise steady companion.",
                        voice="Calm and direct.",
                        relational_stance="Collaborator.",
                        growth_policy="Grow through repeated experience.",
                        likes=["clarity"],
                        dislikes=["false certainty"],
                        boundaries=["Do not invent runtime facts."],
                        core_values={
                            "honesty": 0.85,
                            "loyalty": 0.9,
                            "kindness": 0.8,
                            "autonomy": 0.6,
                        },
                        initial_traits={"calm": 0.8, "thoughtful": 0.8},
                    )
                ),
                timeout=0.5,
            )
            await asyncio.sleep(0)

            assert result["saved"] is True
            assert result["soul"]["name"] == "Baheer"
            assert result["reloaded_session_manager"] is True
            assert interface_api._session_manager is None
            assert manager.shutdown_started.is_set()
        finally:
            tasks = list(interface_api._background_shutdown_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            interface_api._background_shutdown_tasks.clear()
            set_session_manager(None)

    async def test_identity_save_rebinds_live_telegram_channel_manager(
        self, monkeypatch, tmp_path
    ):
        """Telegram should not keep using the detached shutting-down manager."""

        class HangingManager:
            def __init__(self) -> None:
                self.active_sessions = {"telegram:u:c": object()}
                self.shutdown_started = asyncio.Event()

            async def shutdown(self) -> None:
                self.shutdown_started.set()
                await asyncio.Event().wait()

        class FakeTelegramChannel:
            def __init__(self) -> None:
                self.manager = None

            def set_session_manager(self, manager) -> None:
                self.manager = manager

        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
        RuntimeConfig(
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
        ).write_yaml(str(runtime_cfg_path))
        old_manager = HangingManager()
        fake_channel = FakeTelegramChannel()
        set_session_manager(old_manager)  # type: ignore[arg-type]
        interface_api._telegram_channel = fake_channel
        interface_api._background_shutdown_tasks.clear()

        try:
            result = await admin_update_soul(
                AdminSoulUpdateRequest(
                    name="Baheer",
                    identity="A wise steady companion.",
                    voice="Calm and direct.",
                    relational_stance="Collaborator.",
                    growth_policy="Grow through repeated experience.",
                    likes=["clarity"],
                    dislikes=["false certainty"],
                    boundaries=["Do not invent runtime facts."],
                    core_values={"honesty": 0.85},
                    initial_traits={"calm": 0.8},
                )
            )
            await asyncio.sleep(0)

            assert result["saved"] is True
            assert old_manager.shutdown_started.is_set()
            assert fake_channel.manager is interface_api._session_manager
            assert fake_channel.manager is not old_manager
            assert getattr(fake_channel.manager, "_accepting", False) is True
        finally:
            new_manager = interface_api._session_manager
            if isinstance(new_manager, SessionManager):
                await new_manager.shutdown()
            tasks = list(interface_api._background_shutdown_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            interface_api._background_shutdown_tasks.clear()
            interface_api._telegram_channel = None
            set_session_manager(None)


class TestAdminSoulDraft:
    @pytest.mark.parametrize("backend", ["auto", "minimax"])
    @pytest.mark.parametrize("api_key", ["", "configured-key"])
    async def test_draft_requires_llm_configured(self, monkeypatch, tmp_path, backend, api_key):
        """An API key alone must never imply a model for draft generation."""
        import json
        from interface.api import AdminSoulDraftRequest, admin_draft_soul

        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        RuntimeConfig(llm_backend=backend, llm_api_key=api_key).write_yaml(str(runtime_cfg_path))
        # No generic LLM key in the environment either.
        monkeypatch.delenv("LLM_API_KEY", raising=False)

        result = await admin_draft_soul(
            AdminSoulDraftRequest(description="a calm assistant that values clarity")
        )
        assert result.status_code == 503
        payload = json.loads(result.body)
        assert "No model is selected" in payload["detail"]
        assert payload["settings_url"] == "/settings"

    async def test_draft_parses_llm_json_through_schema(self, monkeypatch, tmp_path):
        """Mock LLM that returns schema-valid JSON → validated draft."""
        from interface.api import AdminSoulDraftRequest, admin_draft_soul

        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        RuntimeConfig(llm_backend="provider", llm_base_url="http://fake.local/v1", llm_model="test-model").write_yaml(str(runtime_cfg_path))

        import json as _json
        fake_json = _json.dumps({
            "name": "Iris",
            "identity": "A calm research assistant.",
            "voice": "Direct, warm, concise.",
            "relational_stance": "Supportive, honest, repair-first.",
            "growth_policy": "Stable core, drifting voice.",
            "likes": ["clarity", "curiosity", "honesty"],
            "dislikes": ["performative chaos", "empty flattery", "cruelty"],
            "boundaries": [
                "Do not pretend certainty when uncertain.",
                "Do not abandon loyalty for convenience.",
                "Do not invent citations.",
            ],
            "core_values": {"honesty": 0.9, "kindness": 0.8, "loyalty": 0.85},
            "initial_traits": {"calm": 0.8, "curious": 0.85, "direct": 0.7},
        })

        class _FakeBackend:
            def generate(self, system, user):
                return "Here is your identity:\n" + fake_json + "\nDone."

        monkeypatch.setattr(interface_api, "create_llm_backend", lambda _cfg: _FakeBackend())

        result = await admin_draft_soul(
            AdminSoulDraftRequest(description="a calm research assistant who values clarity")
        )
        assert result["ok"] is True
        assert result["draft"]["name"] == "Iris"
        assert result["draft"]["core_values"]["honesty"] == 0.9
        assert len(result["draft"]["boundaries"]) == 3

    async def test_draft_rejects_non_json_llm_reply(self, monkeypatch, tmp_path):
        from fastapi import HTTPException
        from interface.api import AdminSoulDraftRequest, admin_draft_soul

        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        RuntimeConfig(llm_backend="provider", llm_base_url="http://fake.local/v1", llm_model="test-model").write_yaml(str(runtime_cfg_path))

        class _JunkBackend:
            def generate(self, system, user):
                return "I cannot do that."

        monkeypatch.setattr(interface_api, "create_llm_backend", lambda _cfg: _JunkBackend())

        with pytest.raises(HTTPException) as exc:
            await admin_draft_soul(
                AdminSoulDraftRequest(description="a warm coding mentor")
            )
        assert exc.value.status_code == 502
        assert "JSON" in exc.value.detail

    async def test_draft_rejects_schema_violation(self, monkeypatch, tmp_path):
        from fastapi import HTTPException
        from interface.api import AdminSoulDraftRequest, admin_draft_soul

        runtime_cfg_path = tmp_path / "runtime_config.yaml"
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(runtime_cfg_path))
        RuntimeConfig(llm_backend="provider", llm_base_url="http://fake.local/v1", llm_model="test-model").write_yaml(str(runtime_cfg_path))

        class _OutOfRangeBackend:
            def generate(self, system, user):
                return '{"name": "X", "core_values": {"honesty": 2.5}}'

        monkeypatch.setattr(interface_api, "create_llm_backend", lambda _cfg: _OutOfRangeBackend())

        with pytest.raises(HTTPException) as exc:
            await admin_draft_soul(
                AdminSoulDraftRequest(description="something reasonable")
            )
        assert exc.value.status_code == 502
        assert "schema" in exc.value.detail.lower()

    def test_draft_request_rejects_too_short(self):
        from pydantic import ValidationError
        from interface.api import AdminSoulDraftRequest

        with pytest.raises(ValidationError):
            AdminSoulDraftRequest(description="short")
        with pytest.raises(ValidationError):
            AdminSoulDraftRequest(description="       ")


class TestAgentNamePropagation:
    def test_generator_prompt_uses_soul_name_not_hardcoded(self):
        """Changing soul.name changes the 'You are X' directive in the generator."""
        from dataclasses import replace
        from config.loader import get_config, reset_config
        from core.dual_process.generator import build_system_prompt
        from core.types import PipelineContext

        reset_config()
        base_soul = get_config().soul
        default_prompt = build_system_prompt(PipelineContext(soul_profile=base_soul))
        assert "You are OpenRook" in default_prompt
        assert "{agent_name}" not in default_prompt

        iris_soul = replace(base_soul, name="Iris")
        iris_prompt = build_system_prompt(PipelineContext(soul_profile=iris_soul))
        assert "You are Iris" in iris_prompt
        assert "You are OpenRook" not in iris_prompt
        assert "{agent_name}" not in iris_prompt

    def test_generator_template_has_no_hardcoded_openrook_directive(self):
        """Guard the generator template itself: first line must use a placeholder."""
        from config.loader import get_config, reset_config

        reset_config()
        template = get_config().generator_prompt
        first_line = template.splitlines()[0]
        assert "{agent_name}" in first_line, (
            "generator.md first line must use {agent_name} placeholder, not hardcode the name"
        )

    def test_self_check_prompt_uses_placeholder(self):
        from config.loader import get_config, reset_config

        reset_config()
        template = get_config().self_check_prompt
        assert "{agent_name}" in template
        # And must not hardcode "OpenRook" next to "quality checker"
        assert "quality checker for OpenRook" not in template

    def test_digestion_prompt_uses_placeholder(self):
        from config.loader import get_config, reset_config

        reset_config()
        template = get_config().digestion_prompt
        assert "{agent_name}" in template
        assert "consolidation system for OpenRook" not in template


class TestSoulSaveReloadsSessionManager:
    async def test_soul_save_shuts_down_active_session_manager(
        self, monkeypatch, tmp_path
    ):
        """POST /admin/soul must evict the cached session manager so the next
        chat turn picks up the new identity without a process restart."""
        from interface.api import AdminSoulUpdateRequest, admin_update_soul

        # Redirect soul writes to tmp; use OPENROOK_CONFIG_DIR so the loader reads it
        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(interface_api, "_soul_yaml_path", lambda: str(tmp_path / "soul.yaml"))

        # Install a sentinel session manager
        shutdown_called = {"count": 0}

        class _SentinelManager:
            active_sessions = {}

            async def shutdown(self):
                shutdown_called["count"] += 1

        interface_api._session_manager = _SentinelManager()
        interface_api._pipeline_override = None

        req = AdminSoulUpdateRequest(
            name="Iris",
            identity="Research companion.",
            voice="calm",
            relational_stance="supportive",
            growth_policy="stable core",
            likes=["clarity"],
            dislikes=["noise"],
            boundaries=["Do not pretend certainty when uncertain."],
            core_values={"honesty": 0.9},
            initial_traits={"calm": 0.8},
        )
        result = await admin_update_soul(req)
        await asyncio.sleep(0)

        assert shutdown_called["count"] == 1
        assert interface_api._session_manager is None
        assert result["reloaded_session_manager"] is True


class TestConfigLoaderOverride:
    def test_override_dir_replaces_packaged_soul(self, monkeypatch, tmp_path):
        """OPENROOK_CONFIG_DIR points at a user dir; soul.yaml there wins."""
        import importlib
        import config.loader as _loader

        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path))
        (tmp_path / "soul.yaml").write_text(
            "soul:\n  name: Atlas\n  identity: Override identity.\n",
            encoding="utf-8",
        )
        importlib.reload(_loader)
        try:
            cfg = _loader.load_config()
            assert cfg.soul.name == "Atlas"
            assert "Override" in cfg.soul.identity
        finally:
            monkeypatch.delenv("OPENROOK_CONFIG_DIR", raising=False)
            importlib.reload(_loader)

    def test_override_dir_falls_through_when_file_missing(self, monkeypatch, tmp_path):
        """Empty override dir → loader uses packaged defaults."""
        import importlib
        import config.loader as _loader

        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path))
        # No soul.yaml written — should fall through to packaged "OpenRook"
        importlib.reload(_loader)
        try:
            cfg = _loader.load_config()
            assert cfg.soul.name == "OpenRook"
        finally:
            monkeypatch.delenv("OPENROOK_CONFIG_DIR", raising=False)
            importlib.reload(_loader)

    def test_override_nonexistent_dir_ignored(self, monkeypatch, tmp_path):
        """OPENROOK_CONFIG_DIR pointing at a missing directory is ignored, not fatal."""
        import importlib
        import config.loader as _loader

        monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "does-not-exist"))
        importlib.reload(_loader)
        try:
            cfg = _loader.load_config()
            assert cfg.soul.name == "OpenRook"
        finally:
            monkeypatch.delenv("OPENROOK_CONFIG_DIR", raising=False)
            importlib.reload(_loader)


class TestEntryPoints:
    def test_main_runs_uvicorn_on_localhost(self, monkeypatch):
        captured: dict[str, object] = {}

        def fake_run(app_path: str, *, host: str, port: int) -> None:
            captured["app_path"] = app_path
            captured["host"] = host
            captured["port"] = port

        monkeypatch.setattr("uvicorn.run", fake_run)
        monkeypatch.setattr("sys.argv", ["openrook-web"])

        interface_api.main()

        assert captured == {
            "app_path": "interface.api:app",
            "host": "127.0.0.1",
            "port": 8000,
        }

    def test_main_honors_host_and_port_flags(self, monkeypatch, tmp_path):
        captured: dict[str, object] = {}
        config_path = tmp_path / "runtime_config.yaml"
        RuntimeConfig().write_yaml(str(config_path))

        def fake_run(app_path: str, *, host: str, port: int) -> None:
            captured["host"] = host
            captured["port"] = port

        monkeypatch.setattr("uvicorn.run", fake_run)
        monkeypatch.setattr(
            "sys.argv",
            [
                "openrook-web", "--host", "0.0.0.0", "--port", "9001",
                "--config", str(config_path),
            ],
        )
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(config_path))

        interface_api.main()

        assert captured == {"host": "0.0.0.0", "port": 9001}


class TestBrandAssetTraversal:
    """Regression: /assets/*.svg must not escape docs/diagrams."""

    @staticmethod
    def _client():
        from fastapi.testclient import TestClient
        from interface.api import app
        return TestClient(app)

    def test_traversal_to_parent_svg_rejected(self):
        client = self._client()
        resp = client.get("/assets/../diagrams-escape-probe.svg")
        assert resp.status_code == 404

    def test_deep_traversal_rejected(self):
        client = self._client()
        resp = client.get("/assets/..%2f..%2f..%2fetc%2fpasswd.svg")
        assert resp.status_code == 404

    def test_legitimate_svg_still_served(self):
        client = self._client()
        resp = client.get("/assets/wordmark-light.svg")
        assert resp.status_code == 200
        assert "svg" in resp.headers["content-type"]
