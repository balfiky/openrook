"""Offline tests for task B1 follow-up fixes."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
import os
import sqlite3
import pytest

from core.character_vector import assemble_character_vector
from core.clock import clock as runtime_clock
from core.dual_process.generator import _build_life_history_section
from core.emotional_engine import EmotionalEngine
from core.life_influence import apply_character_vector_to_action_variables
from core.memory.long_term import LongTermMemory
from core.own_life import own_matters
from core.policy_versions import RESEARCH_POLICY_VERSION
from core.self_intent import conversation_proposals, conversation_sources
from core.tool_appraisal import appraise_tool_result
from core.tool_failures import OPERATIONAL_FAILURE_KEY, is_operational_tool_failure
from core.tool_memory import (
    compute_tool_trust_delta,
    create_operational_issue,
    create_tool_event,
    create_tool_unresolved_item,
    is_salient_episode,
)
from core.types import (
    ActionVariables,
    EmotionalEvent,
    EventType,
    ModulatorState,
    PipelineContext,
    ToolCategory,
    ToolResult,
)
from evals.replay import replay_run
from openrook_tools.builtin import browser, calendar, self_actions, web_search
from openrook_tools.executor import ToolExecutor
from openrook_tools.mcp.adapter import register_mcp_tools
from openrook_tools.mcp.client import MCPToolInfo, NullMCPClient
from openrook_tools.registry import ToolRegistry
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.life_history import LifeHistoryStore
from runtime.research_store import ResearchStore
from runtime.sessions.manager import SessionManager
from tests._fakes import MockLLMBackend
from tests.support.readings import ReadingBackend, ScriptedReader, conversation, reading


# =========================================================================
# 1. Operational tool failures come solely from structured metadata codes
# =========================================================================


class TestOperationalToolFailureMetadata:
    def test_operational_code_gives_same_result_across_scripts_and_uncoded_is_ordinary(self):
        state = ModulatorState()
        action_vars = ActionVariables(risk_tolerance=0.8)

        english_op = ToolResult(
            tool_name="web.fetch",
            success=False,
            output="",
            error="Connection timed out while contacting host",
            metadata={OPERATIONAL_FAILURE_KEY: "timeout"},
        )
        arabic_op = ToolResult(
            tool_name="web.fetch",
            success=False,
            output="",
            error="انتهت مهلة الاتصال بالخادم الخارجي",
            metadata={OPERATIONAL_FAILURE_KEY: "timeout"},
        )
        japanese_op = ToolResult(
            tool_name="web.fetch",
            success=False,
            output="",
            error="接続がタイムアウトしました",
            metadata={OPERATIONAL_FAILURE_KEY: "timeout"},
        )
        uncoded_with_english_words = ToolResult(
            tool_name="web.fetch",
            success=False,
            output="",
            error="No browser provider configured; DNS timeout; missing API key; SSL certificate error",
            metadata={},
        )

        obs_en = appraise_tool_result(english_op, ToolCategory.READ_ONLY)
        obs_ar = appraise_tool_result(arabic_op, ToolCategory.READ_ONLY)
        obs_ja = appraise_tool_result(japanese_op, ToolCategory.READ_ONLY)

        for res, obs in ((english_op, obs_en), (arabic_op, obs_ar), (japanese_op, obs_ja)):
            assert is_operational_tool_failure(res) is True
            assert obs.emotional_delta == {}
            assert obs.certainty_delta == 0.0
            assert obs.resolution_delta == 0.0
            assert create_tool_event(res, obs, state).intensity == pytest.approx(0.1)
            assert is_salient_episode(res, obs, ToolCategory.READ_ONLY) is False
            assert create_tool_unresolved_item(res, obs, ToolCategory.READ_ONLY) is None
            assert compute_tool_trust_delta(res, ToolCategory.READ_ONLY, action_vars) == 0.0
            assert create_operational_issue(res) is not None

        assert obs_en.emotional_delta == obs_ar.emotional_delta == obs_ja.emotional_delta
        assert obs_en.certainty_delta == obs_ar.certainty_delta == obs_ja.certainty_delta
        assert obs_en.resolution_delta == obs_ar.resolution_delta == obs_ja.resolution_delta

        # Without the machine code, English wording has zero operational effect.
        assert is_operational_tool_failure(uncoded_with_english_words) is False
        obs_plain = appraise_tool_result(uncoded_with_english_words, ToolCategory.READ_ONLY)
        assert obs_plain.emotional_delta["valence"] < 0
        assert obs_plain.certainty_delta < 0
        assert obs_plain.resolution_delta > 0
        assert create_tool_event(uncoded_with_english_words, obs_plain, state).intensity == pytest.approx(0.6)
        assert is_salient_episode(uncoded_with_english_words, obs_plain, ToolCategory.READ_ONLY) is True
        assert compute_tool_trust_delta(
            uncoded_with_english_words, ToolCategory.READ_ONLY, action_vars,
        ) < 0.0
        assert create_operational_issue(uncoded_with_english_words) is None

        unresolved = create_tool_unresolved_item(
            uncoded_with_english_words, obs_plain, ToolCategory.READ_ONLY,
        )
        assert unresolved is not None
        assert unresolved.source == "tool_failure"

        # EmotionalEngine must keep that unresolved item active regardless of its wording.
        engine = EmotionalEngine()
        engine.add_unresolved(unresolved)
        assert [item.id for item in engine.active_unresolved()] == [unresolved.id]
        assert engine.state.resolution > 0.0

    def test_producers_emit_structured_operational_codes(self):
        reg = ToolRegistry()
        exe = ToolExecutor(reg)

        # Dispatcher: unknown tool & missing handler
        unknown = exe.execute("does.not_exist", {})
        assert unknown.metadata.get(OPERATIONAL_FAILURE_KEY) == "unknown_tool"
        assert is_operational_tool_failure(unknown) is True

        for cap in (*web_search.CAPABILITIES, *browser.CAPABILITIES, *calendar.CAPABILITIES):
            reg.register(cap)
        no_handler = exe.execute("web.search", {"query": "x"})
        assert no_handler.metadata.get(OPERATIONAL_FAILURE_KEY) == "no_handler"

        # Null providers
        for name, handler in {
            **web_search.create_handlers(),
            **browser.create_handlers(),
            **calendar.create_handlers(),
        }.items():
            exe.register_handler(name, handler)

        assert exe.execute("web.search", {"query": "x"}).metadata.get(OPERATIONAL_FAILURE_KEY) == "not_configured"
        assert exe.execute("browser.open_url", {"url": "https://example.com"}).metadata.get(OPERATIONAL_FAILURE_KEY) == "not_configured"
        assert exe.execute("calendar.list_events", {"date": "2026-12-03"}).metadata.get(OPERATIONAL_FAILURE_KEY) == "not_configured"

        # Transport exceptions caught by executor by type, not message text
        exe.register_handler("web.fetch", lambda _args: (_ for _ in ()).throw(TimeoutError("مهلة")))
        timed_out = exe.execute("web.fetch", {"url": "https://example.com"})
        assert timed_out.metadata.get(OPERATIONAL_FAILURE_KEY) == "timeout"

        exe.register_handler("web.extract_text", lambda _args: (_ for _ in ()).throw(ConnectionRefusedError("拒否")))
        net_err = exe.execute("web.extract_text", {"url": "https://example.com"})
        assert net_err.metadata.get(OPERATIONAL_FAILURE_KEY) == "network_error"

        # Ordinary exception carries no operational code even if its text mentions English keywords
        exe.register_handler("web.search", lambda _args: (_ for _ in ()).throw(ValueError("DNS timeout not configured")))
        ordinary = exe.execute("web.search", {"query": "x"})
        assert OPERATIONAL_FAILURE_KEY not in ordinary.metadata
        assert is_operational_tool_failure(ordinary) is False

        # MCP NullMCPClient
        class SingleToolNullMCP(NullMCPClient):
            def discover_tools(self):
                return [MCPToolInfo(name="ping", description="Ping remote")]

        register_mcp_tools(SingleToolNullMCP(), reg, exe, server_name="remote", namespace="remote")
        mcp_res = exe.execute("remote.ping", {})
        assert mcp_res.metadata.get(OPERATIONAL_FAILURE_KEY) == "not_configured"

        # self.alert_owner missing credential / unconfigured
        ctx = self_actions.SelfActionContext(data_dir="", owner_chat_id="", telegram_token="")
        handlers = self_actions.create_handlers(get_context=lambda: ctx)
        r_no_owner = handlers["self.alert_owner"]({"reason": "r", "detail": "d"})
        assert r_no_owner.metadata.get(OPERATIONAL_FAILURE_KEY) == "not_configured"
        ctx.owner_chat_id = "12345"
        r_no_token = handlers["self.alert_owner"]({"reason": "r", "detail": "d"})
        assert r_no_token.metadata.get(OPERATIONAL_FAILURE_KEY) == "missing_credential"


# =========================================================================
# 2. Wake that sends a message writes no fixed self-label in normal mode
# =========================================================================


class TestProactiveWritesNoScriptedSelfLabel:
    def test_normal_wake_sending_message_writes_no_self_label(self):
        backend = ReadingBackend(drafts=["Checking in on that question about maps."])
        pipe = CognitivePipeline(
            llm_backend=backend,
            message_reader=ScriptedReader(reading(conversation("Hello there."))),
            draw_source=lambda n: (1.0,) * n,
        )
        try:
            pipe.process("Hello there.", user_id="alice")
            pipe._last_turn_time = runtime_clock.time() - 6 * 3600   # long enough ago to have something to say again
            pipe._last_external_input_at = pipe._last_turn_time
            pipe._last_state_update_at = pipe._last_turn_time

            response = pipe.process_proactive(user_id="alice")
            assert response is not None
            assert response.response.strip() != ""
            assert pipe.last_own_moment is not None
            assert pipe.last_own_moment.action == "contact"
            assert pipe.self_profile.observation_count == 0
            assert pipe.self_profile.get_trait_scores() == {}
            assert pipe.self_profile.get_profile().observed_traits == []
        finally:
            pipe.close()


# =========================================================================
# 3. Provider-supplied context filtering + grounded formative volatility
# =========================================================================


class TestLifeHistoryFilteringAndVolatility:
    def test_provider_legacy_rows_blocked_and_grounded_event_drives_volatility(self):
        legacy_belief_text = "LEGACY_BELIEF_EVOLUTION_MARKER"
        legacy_future_text = "LEGACY_FUTURE_BEHAVIOR_MARKER"
        legacy_statement = "LEGACY_BELIEF_STATEMENT_MARKER"
        legacy_disposition = "LEGACY_DISPOSITION_MARKER"
        legacy_question = "LEGACY_QUESTION_MARKER"
        grounded_after = "Grounded interest in coastal tides."
        grounded_reason = "Quoted from repeated user discussion of coastal tides."

        def provider():
            return {
                "beliefs": [
                    {"key": "old_b", "statement": legacy_statement, "confidence": 0.9, "evidence": "old"},
                ],
                "dispositions": [legacy_disposition],
                "questions": [
                    {"id": 99, "prompt_text": legacy_question, "status": "open", "priority": 0.9},
                ],
                "drives": [
                    {"name": "curiosity", "value": 0.72, "baseline": 0.5, "delta": 0.22, "description": "Explore."},
                ],
                "all_drives": [
                    {"name": "curiosity", "value": 0.72, "baseline": 0.5, "delta": 0.22},
                ],
                "recent_evolution": [
                    {
                        "domain": "belief",
                        "subject": "old_b",
                        "after_state": legacy_belief_text,
                        "reason": "Legacy belief revision",
                        "confidence": 0.9,
                    },
                    {
                        "domain": "worldview",
                        "subject": "future_behavior",
                        "after_state": legacy_future_text,
                        "reason": "Legacy behavior rule",
                        "confidence": 0.9,
                    },
                    {
                        "domain": "interests",
                        "subject": "coastal_tides",
                        "after_state": grounded_after,
                        "reason": grounded_reason,
                        "confidence": 0.75,
                    },
                ],
            }

        captured_reader_contexts: list[str] = []

        def spy_reader(text, *, backend=None, recent_context=None, agent_context="", research=False):
            captured_reader_contexts.append(agent_context)
            return ScriptedReader(reading(conversation(text)))(
                text, backend=backend, recent_context=recent_context,
                agent_context=agent_context, research=research,
            )

        backend = MockLLMBackend(response="I have been watching the tides closely.")
        pipe = CognitivePipeline(
            llm_backend=backend,
            life_history_provider=provider,
            message_reader=spy_reader,
        )
        try:
            resp = pipe.process("What has caught your interest lately?", user_id="alice")
            assert captured_reader_contexts
            reader_ctx_str = captured_reader_contexts[-1]
            reply_prompt = backend.last_system_prompt

            # None of the legacy rows reach the reader's context or the reply prompt.
            for forbidden in (
                legacy_belief_text,
                legacy_future_text,
                legacy_statement,
                legacy_disposition,
                legacy_question,
            ):
                assert forbidden not in reader_ctx_str
                assert forbidden not in reply_prompt

            # The grounded development event DOES reach both reader context, reply prompt,
            # and CharacterVector.formative_experiences.
            assert grounded_after in reader_ctx_str
            assert grounded_after in reply_prompt
            vec = resp.debug.character_vector
            assert vec is not None
            assert vec.beliefs == []
            assert vec.dispositions == []
            assert [(e["domain"], e["subject"]) for e in vec.formative_experiences] == [
                ("interests", "coastal_tides"),
            ]

            # Volatility is computed from grounded formative_experiences (> 0),
            # whereas a vector with only legacy rows has volatility == 0.
            base_vars = ActionVariables(risk_tolerance=0.6, clarification_threshold=0.4)
            with_grounded = apply_character_vector_to_action_variables(base_vars, vec)
            legacy_only_ctx = PipelineContext(
                life_history_context={
                    "all_drives": [{"name": "curiosity", "value": 0.72, "baseline": 0.5, "delta": 0.22}],
                    "recent_evolution": [
                        {"domain": "belief", "subject": "old_b", "after_state": legacy_belief_text, "confidence": 0.9},
                        {"domain": "worldview", "subject": "future_behavior", "after_state": legacy_future_text, "confidence": 0.9},
                    ],
                },
                research_mode=False,
            )
            vec_legacy_only = assemble_character_vector(legacy_only_ctx)
            assert vec_legacy_only.formative_experiences == []
            without_grounded = apply_character_vector_to_action_variables(base_vars, vec_legacy_only)
            assert with_grounded.clarification_threshold == pytest.approx(
                without_grounded.clarification_threshold + 0.02
            )
            assert with_grounded.risk_tolerance == pytest.approx(
                without_grounded.risk_tolerance - 0.01
            )

            # Direct rendering in normal mode also filters legacy rows even if passed unfiltered.
            raw_ctx = PipelineContext(life_history_context=provider(), research_mode=False)
            section = _build_life_history_section(raw_ctx)
            assert legacy_belief_text not in section
            assert legacy_future_text not in section
            assert legacy_statement not in section
            assert grounded_after in section
        finally:
            pipe.close()


# =========================================================================
# 4. Research mode parity pinned directly from HEAD
# =========================================================================

# Expected values pinned by running the exact same scenario against git HEAD.
_HEAD_FIXED_NOW = 1_800_000_000.0
_HEAD_PROMPT_SECTION = (
    "## Life History / Evolving Worldview\n"
    "Private context from formative experiences.\n"
    "- Recorded belief evidence (current opinions belong to Developing Self):\n"
    "  - fragile: Fragile belief that decays away. (confidence=0.22)\n"
    "- Shifted drives:\n"
    "  - curiosity: 0.20 (-0.30) - Need to encounter, question, and understand more of the world.\n"
    "- Recent evolution:\n"
    "  - belief/clarity: Clarity requires naming assumptions openly.\n"
    "    reason: Direct observation in the note.\n"
    "  - worldview/future_behavior: Name assumptions before agreeing.\n"
    "    reason: Experience suggested a future behavioral tendency.\n"
    "  - belief/clarity: Clarity requires naming assumptions openly.\n"
    "    reason: model evidence verdict: contradicts\n"
)
_HEAD_VECTOR_TRACE_ID = "78c5eeaca0ebf2a5"
_HEAD_TICK_METABOLISM = [
    {
        "consolidation": {"open_questions_emitted": 2, "promoted": 1},
        "decayed": True,
        "elapsed_days": 2.0,
        "result": {"beliefs": 1, "drives": 1, "revoked_beliefs": 0, "themes": 4},
    }
]
_HEAD_IDENTITY_SNAPSHOT = {
    "beliefs": [
        {
            "confidence": 0.1638,
            "key": "clarity",
            "statement": "Clarity requires naming assumptions openly.",
            "status": "revoked",
        },
        {
            "confidence": 0.9070995237148957,
            "key": "evidence",
            "statement": "A recurring theme around evidence has consolidated through repeated experience.",
            "status": "active",
        },
        {
            "confidence": 0.21006515286029162,
            "key": "fragile",
            "statement": "Fragile belief that decays away.",
            "status": "active",
        },
    ],
    "drives": [
        {"name": "attachment", "value": 0.5},
        {"name": "autonomy", "value": 0.5},
        {"name": "caution", "value": 0.5},
        {"name": "competence", "value": 0.5},
        {"name": "continuity", "value": 0.5},
        {"name": "curiosity", "value": 0.21354751882687506},
        {"name": "repair", "value": 0.5},
    ],
    "themes": [
        {
            "accrued_weight": 0.2482588170167083,
            "conflicting_count": 0,
            "reinforcement_count": 1,
            "signature": "clarity:pos:8940c07feb32b354",
        },
        {
            "accrued_weight": 0.9070995237148957,
            "conflicting_count": 0,
            "reinforcement_count": 6,
            "signature": "evidence:pos:aaaa1111bbbb2222",
        },
        {
            "accrued_weight": 0.2482588170167083,
            "conflicting_count": 0,
            "reinforcement_count": 1,
            "signature": "future_behavior:pos:6029379e9a59d387",
        },
        {
            "accrued_weight": 0.5251628821507291,
            "conflicting_count": 0,
            "reinforcement_count": 4,
            "signature": "pacing:pos:cccc3333dddd4444",
        },
    ],
}


class TestResearchModeParityWithHead:
    def test_research_mode_matches_head_pinned_outputs(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runtime_clock, "time", lambda: _HEAD_FIXED_NOW)
        cfg = RuntimeConfig(
            data_dir=str(tmp_path),
            research_mode=True,
            research_birth_policy="uncommitted",
            research_context_mode="full",
            metabolism_min_elapsed_days=1.0,
            llm_backend="mock",
        )

        class ScriptedDigestLLM:
            def __init__(self, payload: dict):
                self.payload = payload

            def generate(self, system_prompt: str, user_message: str) -> str:
                del user_message
                if system_prompt.startswith("You audit whether"):
                    return json.dumps({
                        "verdicts": [{"key": "clarity", "relation": "contradicts", "confidence": 0.9}],
                    })
                return json.dumps(self.payload)

        with LifeHistoryStore(cfg) as store:
            ing1 = store.ingest_external_text(
                title="Clarity note",
                text="Clarity requires naming assumptions openly before agreeing.",
                source_type="admin_pasted_text",
                source_ref="note:1",
                participants=["researcher", "OpenRook"],
                llm_client=ScriptedDigestLLM({
                    "summary": "Clarity note on assumptions.",
                    "salience": 0.8,
                    "emotional_valence": 0.2,
                    "emotional_impact": "Clarifying.",
                    "confidence": 0.9,
                    "beliefs": [{
                        "subject": "clarity",
                        "statement": "Clarity requires naming assumptions openly.",
                        "reason": "Direct observation in the note.",
                        "confidence": 0.9,
                    }],
                    "drive_changes": [],
                    "self_trait_changes": [],
                    "future_behavior": ["Name assumptions before agreeing."],
                    "self_updates": [],
                }),
            )
            assert [(b["key"], round(b["confidence"], 6), b["status"]) for b in ing1["beliefs"]] == [
                ("clarity", 0.234, "active"),
            ]
            assert [(e["domain"], e["subject"]) for e in ing1["evolution_events"]] == [
                ("belief", "clarity"),
                ("worldview", "future_behavior"),
            ]

            ing2 = store.ingest_external_text(
                title="Counter note on clarity",
                text="Naming every assumption can stall clarity when speed matters.",
                source_type="admin_pasted_text",
                source_ref="note:2",
                participants=["researcher", "OpenRook"],
                llm_client=ScriptedDigestLLM({
                    "summary": "Counter note on clarity.",
                    "salience": 0.7,
                    "emotional_valence": -0.1,
                    "emotional_impact": "Nuancing.",
                    "confidence": 0.85,
                    "beliefs": [],
                    "drive_changes": [],
                    "self_trait_changes": [],
                    "future_behavior": [],
                    "self_updates": [],
                }),
            )
            assert ing2["policy"]["belief_revisions_triggered"] == 1

            store._conn.execute(
                """INSERT INTO theme_signatures
                (signature, first_seen, last_seen, reinforcement_count, accrued_weight, conflicting_count)
                VALUES (?, ?, ?, ?, ?, 0)""",
                ("evidence:pos:aaaa1111bbbb2222", _HEAD_FIXED_NOW - 86400 * 5, _HEAD_FIXED_NOW, 6, 0.95),
            )
            store._conn.execute(
                """INSERT INTO theme_signatures
                (signature, first_seen, last_seen, reinforcement_count, accrued_weight, conflicting_count)
                VALUES (?, ?, ?, ?, ?, 0)""",
                ("pacing:pos:cccc3333dddd4444", _HEAD_FIXED_NOW - 86400 * 3, _HEAD_FIXED_NOW, 4, 0.55),
            )
            store._conn.execute(
                """INSERT INTO beliefs
                (key, statement, confidence, status, created_at, updated_at, source_experience_id, evidence)
                VALUES (?, ?, ?, 'active', ?, ?, NULL, 'seed')""",
                ("fragile", "Fragile belief that decays away.", 0.22, _HEAD_FIXED_NOW, _HEAD_FIXED_NOW),
            )
            store._conn.execute(
                "UPDATE drive_states SET value = ?, updated_at = ? WHERE name = ?",
                (0.20, _HEAD_FIXED_NOW, "curiosity"),
            )
            store._conn.execute(
                "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
                (_HEAD_FIXED_NOW - 2.0 * 86400.0,),
            )
            store._conn.commit()

            prompt_ctx = store.prompt_context()

        # Verify normal mode on the exact same DB excludes all legacy data.
        normal_cfg = RuntimeConfig(data_dir=str(tmp_path), research_mode=False, llm_backend="mock")
        with LifeHistoryStore(normal_cfg, read_only=True) as normal_store:
            normal_ctx = normal_store.prompt_context()
        assert normal_ctx["beliefs"] == []
        assert normal_ctx["dispositions"] == []
        assert normal_ctx["questions"] == []
        assert normal_ctx["recent_evolution"] == []

        # Verify research mode matches HEAD pinned outputs exactly.
        ctx = PipelineContext(
            modulator_snapshot={
                "arousal": 0.5, "valence": 0.5, "certainty": 0.5,
                "bonding": 0.5, "energy": 0.8, "resolution": 0.0,
            },
            developing_self=prompt_ctx["developing_self"],
            life_history_context=prompt_ctx,
            research_mode=True,
        )
        assert _build_life_history_section(ctx) == _HEAD_PROMPT_SECTION

        vector = assemble_character_vector(ctx)
        assert [asdict(b) for b in vector.beliefs] == [
            {
                "confidence": 0.22,
                "evidence": "seed",
                "key": "fragile",
                "statement": "Fragile belief that decays away.",
            }
        ]
        assert vector.dispositions == [
            "I tend to interpret things through this belief: Fragile belief that decays away.",
            "I am less driven by curiosity than I was at genesis.",
        ]
        assert [(e["domain"], e["subject"]) for e in vector.formative_experiences] == [
            ("belief", "clarity"),
            ("worldview", "future_behavior"),
            ("belief", "clarity"),
        ]
        assert vector.trace_id == _HEAD_VECTOR_TRACE_ID

        research = {"include_questions": True, "policy_version": RESEARCH_POLICY_VERSION}
        sources = conversation_sources(prompt_ctx["developing_self"], prompt_ctx, 0.8, **research)
        proposals = conversation_proposals(prompt_ctx["developing_self"], prompt_ctx, (), 0.8, **research)
        matters = own_matters(prompt_ctx["developing_self"], prompt_ctx, 0.8, **research)
        assert sorted(sources.keys()) == ["question:1", "resource:energy"]
        assert [p.id for p in proposals] == ["self:pursue:question:1"]
        assert [m.id for m in matters] == ["question:1"]

        # Normal mode (include_questions=False) produces no question sources/proposals/matters.
        assert "question:1" not in conversation_sources(prompt_ctx["developing_self"], prompt_ctx, 0.8)
        assert conversation_proposals(prompt_ctx["developing_self"], prompt_ctx, (), 0.8) == ()
        assert own_matters(prompt_ctx["developing_self"], prompt_ctx, 0.8) == ()

        class IdleTickBackend:
            def generate(self, system_prompt: str, user_message: str) -> str:
                del system_prompt, user_message
                return json.dumps({"action": "wait", "reason": "observing"})

        mgr = SessionManager(cfg, backend_factory=lambda: IdleTickBackend())
        try:
            agent = mgr._agent
            agent._tick()
            tick_obs = [
                o["payload"] for o in agent.store.observations()
                if o["kind"] == "metabolism"
            ]
            assert tick_obs == _HEAD_TICK_METABOLISM
            assert agent.identity_snapshot() == _HEAD_IDENTITY_SNAPSHOT
            with LifeHistoryStore(cfg, read_only=True) as store:
                kinds = [q["source_kind"] for q in store.list_open_questions(status="open")]
                assert set(kinds) == {"contradiction", "low_confidence", "drive_gap"}
        finally:
            asyncio.run(mgr.shutdown())


# =========================================================================
# 5. Stored research manifest carrying the removed quota keys replays
# =========================================================================


class TestResearchManifestReplayWithRemovedKeys:
    def test_manifest_with_removed_learning_budget_keys_replays(self, tmp_path):
        source_dir = tmp_path / "source"
        dest_dir = tmp_path / "replay"

        cfg = RuntimeConfig(
            data_dir=str(source_dir),
            research_mode=True,
            research_birth_policy="uncommitted",
            llm_backend="mock",
            tools_enabled=False,
        )

        class ReplayScriptBackend:
            def generate(self, system_prompt: str, user_message: str) -> str:
                if "request_components" in system_prompt:
                    return json.dumps({
                        "perception": {"target": "none", "move": "inform", "intent": "inform"},
                        "request_components": [
                            {"kind": "conversation", "description": "greeting", "source_span": "Hello replay"}
                        ],
                        "tone": {"arousal": 0.5, "valence": 0.6, "certainty": 0.5, "intensity": 0.2},
                        "language": "en",
                    })
                return "Hello back from research mode."

        async def record():
            mgr = SessionManager(cfg, backend_factory=lambda: ReplayScriptBackend())
            try:
                await mgr.handle_message("web", "alice", "chat", "Hello replay")
            finally:
                await mgr.shutdown()

        asyncio.run(record())

        # Inject the removed B.3 quota keys directly into the recorded SQLite manifest,
        # matching a pre-B1 research run artifact.
        store = ResearchStore(RuntimeConfig(data_dir=str(source_dir)), initialize=False)
        manifest = store.get("run", "manifest")
        assert manifest is not None
        manifest["runtime"]["learning_budget_kind"] = "local"
        manifest["runtime"]["learning_max_questions_per_day"] = 3
        manifest["runtime"]["learning_max_seconds_per_day"] = 1800.0
        with sqlite3.connect(store.path) as conn:
            conn.execute(
                "UPDATE records SET payload = ? WHERE kind = 'run' AND id = 'manifest'",
                (json.dumps(manifest, sort_keys=True),),
            )
            conn.commit()

        report = asyncio.run(replay_run(str(source_dir), str(dest_dir)))
        assert report["passed"] is True, report
        assert report["mismatches"] == []
        assert report["frames"] >= 1


# =========================================================================
# 6. Ending a chat with an unreachable model preserves the episode
# =========================================================================


class TestPendingEndedSessionPersistence:
    def test_ended_chat_with_unreachable_model_survives_restart_and_stays_isolated(self, tmp_path):
        mem_db = str(tmp_path / "alice_memory.db")
        seen_digestion_prompts: list[str] = []

        class ToggleBackend(ReadingBackend):
            def __init__(self, *, drafts: list[str], reachable: bool = True):
                super().__init__(drafts=drafts)
                self.reachable = reachable

            def generate(self, system_prompt: str, user_message: str) -> str:
                if user_message == "Analyze this session.":
                    if not self.reachable:
                        raise ConnectionError("backend offline")
                    seen_digestion_prompts.append(system_prompt)
                    if "lighthouse" in system_prompt:
                        return json.dumps({
                            "summary": "Alice described her grandfather's coastal lighthouse.",
                            "arc_label": "warm recollection",
                            "topics": ["lighthouse"],
                            "unresolved_flags": [],
                        })
                    return json.dumps({
                        "summary": "Alice talked about baking sourdough bread.",
                        "arc_label": "calm chat",
                        "topics": ["sourdough"],
                        "unresolved_flags": [],
                    })
                return super().generate(system_prompt, user_message)

        warm_tone = {"arousal": 0.55, "valence": 0.85, "certainty": 0.6, "intensity": 0.7}

        # 1. Chat while model works, then model becomes unreachable before session ends.
        backend1 = ToggleBackend(
            drafts=["That lighthouse sounds memorable.", "Tell me more about the lantern room."],
            reachable=True,
        )
        pipe1 = CognitivePipeline(
            llm_backend=backend1,
            db_path=mem_db,
            message_reader=ScriptedReader(
                reading(conversation("My grandfather tended a coastal lighthouse."), tone=warm_tone)
            ),
        )
        pipe1.process("My grandfather tended a coastal lighthouse.", user_id="alice")
        # Give the session a consistent upward valence arc so long_term stores the distilled summary.
        for v in (0.65, 0.72, 0.80, 0.88):
            pipe1.short_term.record(
                EmotionalEvent(event_type=EventType.WARMTH, intensity=0.6),
                ModulatorState(valence=v),
            )
        assert len(pipe1.short_term) > 0
        backend1.reachable = False

        ended = pipe1.end_session("alice")
        assert ended.pending is True
        assert ended.summary == ""
        assert pipe1.long_term.count() == 0
        assert len(pipe1.short_term) == 0
        assert pipe1._conversation_history == []

        pending_before_restart = pipe1.long_term.list_pending_sessions()
        assert len(pending_before_restart) == 1
        assert any("lighthouse" in m["content"] for m in pending_before_restart[0]["conversation_history"])
        assert len(pending_before_restart[0]["short_term"]) > 0
        pipe1.close()

        # 2. Simulate restart: fresh pipeline on the same DB.
        backend2 = ToggleBackend(drafts=["Sourdough takes patience."], reachable=False)
        pipe2 = CognitivePipeline(
            llm_backend=backend2,
            db_path=mem_db,
            message_reader=ScriptedReader(
                reading(conversation("Let us bake sourdough bread."), tone=warm_tone)
            ),
        )
        try:
            # Pending episode survived restart with its transcript intact.
            pending_after_restart = pipe2.long_term.list_pending_sessions()
            assert len(pending_after_restart) == 1
            assert any("lighthouse" in m["content"] for m in pending_after_restart[0]["conversation_history"])
            assert pipe2.long_term.count() == 0

            # 3. Same person chats again on a new topic; hot short-term does not absorb the pending episode.
            pipe2.process("Let us bake sourdough bread.", user_id="alice")
            assert all("lighthouse" not in m["content"] for m in pipe2._conversation_history)
            assert len(pipe2.long_term.list_pending_sessions()) == 1
            assert pipe2.long_term.count() == 0

            # 4. Model returns: pending lighthouse episode digests against ITS OWN transcript (not sourdough!).
            backend2.reachable = True
            digested = pipe2.digest_pending_sessions()
            assert len(digested) == 1
            assert digested[0].pending is False
            assert "lighthouse" in digested[0].summary
            assert len(seen_digestion_prompts) == 1
            assert "lighthouse" in seen_digestion_prompts[0]
            assert "sourdough" not in seen_digestion_prompts[0]
            assert pipe2.long_term.list_pending_sessions() == []
            assert pipe2.long_term.count() == 1
            assert "lighthouse" in pipe2.long_term.all()[0].summary

            # 5. Ending the new sourdough chat digests sourdough separately.
            for v in (0.65, 0.72, 0.80, 0.88):
                pipe2.short_term.record(
                    EmotionalEvent(event_type=EventType.WARMTH, intensity=0.6),
                    ModulatorState(valence=v),
                )
            ended2 = pipe2.end_session("alice")
            assert ended2.pending is False
            assert "sourdough" in ended2.summary
            assert pipe2.long_term.count() == 2
        finally:
            pipe2.close()

    def test_session_manager_restart_and_reflection_digests_without_person_returning(self, tmp_path):
        """Even after user_session deletes history.json and Alice never chats again,
        restart + reflection digests Alice's ended episode against its own transcript."""
        cfg = RuntimeConfig(data_dir=str(tmp_path), llm_backend="mock", tools_enabled=False)
        seen_digests: list[str] = []

        class ToggleSessionBackend(ReadingBackend):
            reachable = True

            def generate(self, system_prompt: str, user_message: str) -> str:
                if user_message == "Analyze this session.":
                    if not self.reachable:
                        raise ConnectionError("offline")
                    seen_digests.append(system_prompt)
                    return json.dumps({
                        "summary": "Alice shared her astronomy notebook.",
                        "arc_label": "curious",
                        "topics": ["astronomy"],
                        "unresolved_flags": [],
                    })
                if system_prompt.startswith("Interpret the supplied"):
                    if not self.reachable:
                        raise ConnectionError("offline")
                    return json.dumps({"summary": "Astronomy chat.", "confidence": 1.0, "self_updates": []})
                return super().generate(system_prompt, user_message)

        warm_tone = {"arousal": 0.55, "valence": 0.85, "certainty": 0.6, "intensity": 0.7}
        shared_backend = ToggleSessionBackend(
            lambda text: reading(conversation(text), tone=warm_tone),
            drafts=["Tell me more about your astronomy notebook."],
        )

        async def first_run():
            mgr = SessionManager(cfg, backend_factory=lambda: shared_backend)
            try:
                await mgr.handle_message("web", "alice", "chat", "I keep an astronomy notebook.")
                session = mgr.active_sessions["web:alice:chat"]
                for v in (0.65, 0.72, 0.80, 0.88):
                    session.pipeline.short_term.record(
                        EmotionalEvent(event_type=EventType.WARMTH, intensity=0.6),
                        ModulatorState(valence=v),
                    )
                alice_db = session.pipeline._db_path
                history_path = session.history_path
                # Model goes offline before session ends.
                shared_backend.reachable = False
                await mgr.evict_session("web:alice:chat")
                # user_session deleted history.json on end_session.
                assert not os.path.exists(history_path)
                return alice_db
            finally:
                await mgr.shutdown()

        alice_db = asyncio.run(first_run())

        # Nothing written to Alice's memories table while offline; pending episode is saved.
        lt = LongTermMemory(db_path=alice_db)
        try:
            assert lt.count() == 0
            pending = lt.list_pending_sessions()
            assert len(pending) == 1
            assert any("astronomy notebook" in m["content"] for m in pending[0]["conversation_history"])
        finally:
            lt.close()

        # Mirrored in LifeHistoryStore.pending_development so reflection finds it without Alice returning.
        with LifeHistoryStore(cfg, read_only=True) as store:
            waiting = store.pending_development(status="waiting")
            assert any(item["source_type"] == "pending_session_digest" for item in waiting)

        # Restart with model reachable again; Alice NEVER chats again; reflection digests it.
        shared_backend.reachable = True
        with LifeHistoryStore(cfg) as store:
            results = store.digest_pending_development(shared_backend, limit=5)
            session_results = [r for r in results if r.get("kind") == "pending_session_digest"]
            assert len(session_results) == 1
            assert session_results[0]["status"] == "digested"
            assert "astronomy" in session_results[0]["summary"]
            assert not any(
                item["source_type"] == "pending_session_digest"
                for item in store.pending_development(status="waiting")
            )

        assert len(seen_digests) == 1
        assert "astronomy notebook" in seen_digests[0]

        lt_after = LongTermMemory(db_path=alice_db)
        try:
            assert lt_after.list_pending_sessions() == []
            assert lt_after.count() == 1
            assert "astronomy" in lt_after.all()[0].summary
        finally:
            lt_after.close()

    def test_ten_unreachable_passes_leave_episode_waiting_with_zero_attempts_then_digests(self, tmp_path):
        """Ten passes with an unreachable model count zero attempts; the next working pass digests it."""
        from types import SimpleNamespace
        from core.inference import (
            CallCapReached,
            OptionalInferenceCooldown,
            generate as inference_generate,
            inference_turn,
        )
        from core.memory.digestion import (
            PENDING_MODEL_UNREACHABLE,
            PENDING_UNUSABLE_ANSWER,
            digest_pending_sessions,
            digest_session,
        )
        from core.memory.short_term import ShortTermMemory

        cfg = RuntimeConfig(
            data_dir=str(tmp_path), llm_backend="mock", tools_enabled=False,
            autobiographical_learning=False,
        )
        mem_db = str(tmp_path / "users" / "alice_memory.db")
        os.makedirs(os.path.dirname(mem_db), exist_ok=True)
        warm_tone = {"arousal": 0.55, "valence": 0.85, "certainty": 0.6, "intensity": 0.7}

        class SwitchingBackend(ReadingBackend):
            def __init__(self, *, drafts: list[str]):
                super().__init__(drafts=drafts)
                self.mode: str = "ok"
                self.seen_prompts: list[str] = []

            def generate(self, system_prompt: str, user_message: str) -> str:
                if user_message == "Analyze this session.":
                    if self.mode == "connection_error":
                        # Deliberately include misleading wording: classification must use type only.
                        raise ConnectionError("invalid json empty summary")
                    if self.mode == "timeout":
                        raise TimeoutError("malformed answer")
                    if self.mode == "cooldown":
                        raise OptionalInferenceCooldown("Optional inference is cooling down")
                    if self.mode == "call_cap":
                        raise CallCapReached("hourly cap reached")
                    self.seen_prompts.append(system_prompt)
                    return json.dumps({
                        "summary": "Alice calibrated an antique brass barometer.",
                        "arc_label": "warm focus",
                        "topics": ["barometer"],
                        "unresolved_flags": [],
                    })
                return super().generate(system_prompt, user_message)

        backend = SwitchingBackend(drafts=["An antique brass barometer sounds fascinating."])
        pipe = CognitivePipeline(
            llm_backend=backend,
            db_path=mem_db,
            runtime_config=cfg,
            message_reader=ScriptedReader(
                reading(conversation("I calibrated an antique brass barometer today."), tone=warm_tone)
            ),
        )
        try:
            pipe.process("I calibrated an antique brass barometer today.", user_id="alice")
            for v in (0.65, 0.72, 0.80, 0.88):
                pipe.short_term.record(
                    EmotionalEvent(event_type=EventType.WARMTH, intensity=0.6),
                    ModulatorState(valence=v),
                )
            backend.mode = "connection_error"
            ended = pipe.end_session("alice")
            assert ended.pending is True
            assert ended.pending_reason == PENDING_MODEL_UNREACHABLE
            assert pipe.long_term.count() == 0

            # Initial save from an unreachable model counts zero attempts in both stores.
            pending_lt = pipe.long_term.list_pending_sessions(status="")
            assert len(pending_lt) == 1
            assert pending_lt[0]["status"] == "waiting"
            assert pending_lt[0]["attempts"] == 0
            with LifeHistoryStore(cfg, read_only=True) as store:
                mirrored = [
                    item for item in store.pending_development()
                    if item["source_type"] == "pending_session_digest"
                ]
                assert len(mirrored) == 1
                assert mirrored[0]["status"] == "waiting"
                assert mirrored[0]["attempts"] == 0

            # Ten unreachable passes covering transport error, timeout, no call allowance,
            # paused optional call, and missing backend.
            no_allowance_backend = SimpleNamespace(
                generate=lambda system, user: inference_generate(
                    backend, "session_digestion", system, user, optional=True,
                )
            )
            passes = [
                ("lh", "connection_error"),
                ("lt", "connection_error"),
                ("lh", "timeout"),
                ("lt", "timeout"),
                ("lh", "cooldown"),
                ("lt", "cooldown"),
                ("lh_no_allowance", "ok"),
                ("lt_no_allowance", "ok"),
                ("lh_none", "ok"),
                ("lt_none", "ok"),
            ]
            for kind, mode in passes:
                backend.mode = mode
                if kind == "lh":
                    with LifeHistoryStore(cfg) as store:
                        res = store.digest_pending_development(backend, limit=1)
                        assert len(res) == 1
                        assert res[0]["pending"] is True
                        assert res[0]["pending_reason"] == PENDING_MODEL_UNREACHABLE
                        assert res[0]["attempts"] == 0
                elif kind == "lt":
                    assert digest_pending_sessions(pipe.long_term, llm_client=backend, limit=1) == []
                elif kind == "lh_no_allowance":
                    with inference_turn([], max_calls=0), LifeHistoryStore(cfg) as store:
                        res = store.digest_pending_development(no_allowance_backend, limit=1)
                        assert len(res) == 1
                        assert res[0]["pending_reason"] == PENDING_MODEL_UNREACHABLE
                        assert res[0]["attempts"] == 0
                elif kind == "lt_no_allowance":
                    with inference_turn([], max_calls=0):
                        assert digest_pending_sessions(
                            pipe.long_term, llm_client=no_allowance_backend, limit=1,
                        ) == []
                elif kind == "lh_none":
                    with LifeHistoryStore(cfg) as store:
                        assert store.digest_pending_development(None, limit=1) == []
                elif kind == "lt_none":
                    assert digest_pending_sessions(pipe.long_term, llm_client=None, limit=1) == []

            # Also verify CallCapReached leaves the episode untouched with 0 attempts.
            backend.mode = "call_cap"
            with LifeHistoryStore(cfg) as store:
                with pytest.raises(CallCapReached):
                    store.digest_pending_development(backend, limit=1)

            # Still waiting with 0 counted attempts after all unreachable passes.
            pending_after_10 = pipe.long_term.list_pending_sessions(status="")
            assert len(pending_after_10) == 1
            assert pending_after_10[0]["status"] == "waiting"
            assert pending_after_10[0]["attempts"] == 0
            assert pipe.long_term.count() == 0
            with LifeHistoryStore(cfg, read_only=True) as store:
                mirrored = [
                    item for item in store.pending_development()
                    if item["source_type"] == "pending_session_digest"
                ]
                assert len(mirrored) == 1
                assert mirrored[0]["status"] == "waiting"
                assert mirrored[0]["attempts"] == 0

            # Next pass with a working model digests it against its own transcript.
            backend.mode = "ok"
            with LifeHistoryStore(cfg) as store:
                results = store.digest_pending_development(backend, limit=1)
                session_results = [r for r in results if r.get("kind") == "pending_session_digest"]
                assert len(session_results) == 1
                assert session_results[0]["status"] == "digested"
                assert "barometer" in session_results[0]["summary"]
                assert not any(
                    item["source_type"] == "pending_session_digest"
                    for item in store.pending_development()
                )

            assert len(backend.seen_prompts) == 1
            assert "antique brass barometer" in backend.seen_prompts[0]
            assert pipe.long_term.list_pending_sessions(status="") == []
            assert pipe.long_term.count() == 1
            assert "barometer" in pipe.long_term.all()[0].summary

            # Confirm structured classification never reads answer wording either.
            stm = ShortTermMemory()
            stm.record(EmotionalEvent(event_type=EventType.WARMTH, intensity=0.5), ModulatorState(valence=0.7))
            wording_backend = SimpleNamespace(generate=lambda _s, _u: "ConnectionError timeout offline")
            unusable = digest_session(stm, pipe.long_term, source_person="alice", llm_client=wording_backend)
            assert unusable.pending is True
            assert unusable.pending_reason == PENDING_UNUSABLE_ANSWER
        finally:
            pipe.close()

    def test_three_unusable_answer_passes_mark_episode_failed_and_stop_retrying(self, tmp_path):
        """Three passes where a model returns unusable output mark the episode failed; kept and not tried again."""
        from core.memory.digestion import PENDING_UNUSABLE_ANSWER, digest_pending_sessions
        from runtime.life_history import PENDING_ATTEMPTS

        cfg = RuntimeConfig(
            data_dir=str(tmp_path), llm_backend="mock", tools_enabled=False,
            autobiographical_learning=False,
        )
        mem_db = str(tmp_path / "users" / "alice_memory.db")
        os.makedirs(os.path.dirname(mem_db), exist_ok=True)
        warm_tone = {"arousal": 0.55, "valence": 0.85, "certainty": 0.6, "intensity": 0.7}

        class ScriptedDigestBackend(ReadingBackend):
            def __init__(self, *, drafts: list[str]):
                super().__init__(drafts=drafts)
                self.responses: list[object] = []
                self.digest_calls = 0

            def generate(self, system_prompt: str, user_message: str) -> str:
                if user_message == "Analyze this session.":
                    self.digest_calls += 1
                    item = self.responses.pop(0)
                    if isinstance(item, Exception):
                        raise item
                    return str(item)
                return super().generate(system_prompt, user_message)

        backend = ScriptedDigestBackend(drafts=["Tell me about your ceramics kiln."])
        pipe = CognitivePipeline(
            llm_backend=backend,
            db_path=mem_db,
            runtime_config=cfg,
            message_reader=ScriptedReader(
                reading(conversation("I built a small ceramics kiln in the shed."), tone=warm_tone)
            ),
        )
        try:
            pipe.process("I built a small ceramics kiln in the shed.", user_id="alice")
            for v in (0.65, 0.72, 0.80, 0.88):
                pipe.short_term.record(
                    EmotionalEvent(event_type=EventType.WARMTH, intensity=0.6),
                    ModulatorState(valence=v),
                )
            # End session while unreachable -> saved with 0 attempts.
            backend.responses = [ConnectionError("offline")]
            ended = pipe.end_session("alice")
            assert ended.pending is True
            assert pipe.long_term.list_pending_sessions(status="")[0]["attempts"] == 0

            # Three passes in which the model answers with unusable output.
            backend.responses = ["not json at all", "", '{"summary": "   "}']
            for expected_attempt in range(1, PENDING_ATTEMPTS + 1):
                with LifeHistoryStore(cfg) as store:
                    res = store.digest_pending_development(backend, limit=1)
                    assert len(res) == 1
                    assert res[0]["pending"] is True
                    assert res[0]["pending_reason"] == PENDING_UNUSABLE_ANSWER
                    assert res[0]["attempts"] == expected_attempt
                    expected_status = "failed" if expected_attempt == PENDING_ATTEMPTS else "waiting"
                    assert res[0]["kept"] == expected_status

                lt_rows = pipe.long_term.list_pending_sessions(status="")
                assert len(lt_rows) == 1
                assert lt_rows[0]["attempts"] == expected_attempt
                assert lt_rows[0]["status"] == expected_status
                assert lt_rows[0]["reason"] == PENDING_UNUSABLE_ANSWER

            # Kept as failed in both stores and not tried again even with a working model.
            calls_before = backend.digest_calls
            backend.responses = [
                json.dumps({
                    "summary": "Should never be requested.",
                    "arc_label": "calm",
                    "topics": ["kiln"],
                    "unresolved_flags": [],
                })
            ]
            with LifeHistoryStore(cfg) as store:
                assert store.digest_pending_development(backend, limit=5) == []
                failed_lh = [
                    item for item in store.pending_development(status="failed")
                    if item["source_type"] == "pending_session_digest"
                ]
                assert len(failed_lh) == 1
                assert failed_lh[0]["attempts"] == PENDING_ATTEMPTS
                assert failed_lh[0]["reason"] == PENDING_UNUSABLE_ANSWER

            assert digest_pending_sessions(pipe.long_term, llm_client=backend) == []
            assert backend.digest_calls == calls_before
            assert pipe.long_term.count() == 0
            failed_lt = pipe.long_term.list_pending_sessions(status="failed")
            assert len(failed_lt) == 1
            assert failed_lt[0]["attempts"] == PENDING_ATTEMPTS
        finally:
            pipe.close()

    def test_two_pending_episodes_older_unusable_or_unreachable_does_not_block_younger(self, tmp_path):
        """An older episode that returns unusable output (or times out) does not block a younger one."""
        from core.memory.digestion import digest_pending_sessions
        from runtime.life_history import PENDING_ATTEMPTS

        cfg = RuntimeConfig(
            data_dir=str(tmp_path), llm_backend="mock", tools_enabled=False,
            autobiographical_learning=False,
        )
        mem_db = str(tmp_path / "users" / "alice_memory.db")
        os.makedirs(os.path.dirname(mem_db), exist_ok=True)
        warm_tone = {"arousal": 0.55, "valence": 0.85, "certainty": 0.6, "intensity": 0.7}

        class SelectiveBackend(ReadingBackend):
            def __init__(self, *, drafts: list[str]):
                super().__init__(drafts=drafts)
                self.offline = True
                self.clockwork_mode = "unusable"
                self.calls: list[str] = []

            def generate(self, system_prompt: str, user_message: str) -> str:
                if user_message == "Analyze this session.":
                    if self.offline:
                        raise ConnectionError("offline")
                    self.calls.append(system_prompt)
                    if "clockwork" in system_prompt:
                        if self.clockwork_mode == "timeout":
                            raise TimeoutError("slow episode")
                        return "unparseable garbage response"
                    if "botanical" in system_prompt:
                        return json.dumps({
                            "summary": "Alice catalogued pressed botanical specimens.",
                            "arc_label": "warm curiosity",
                            "topics": ["botany"],
                            "unresolved_flags": [],
                        })
                    if "harbor" in system_prompt:
                        return json.dumps({
                            "summary": "Alice sketched ferries in the harbor.",
                            "arc_label": "calm",
                            "topics": ["harbor"],
                            "unresolved_flags": [],
                        })
                    return "unparseable garbage response"
                return super().generate(system_prompt, user_message)

        def save_offline_episode(pipe_obj: CognitivePipeline, message: str) -> str:
            ep_id = pipe_obj._episode_id
            pipe_obj.process(message, user_id="alice")
            for v in (0.65, 0.72, 0.80, 0.88):
                pipe_obj.short_term.record(
                    EmotionalEvent(event_type=EventType.WARMTH, intensity=0.6),
                    ModulatorState(valence=v),
                )
            ended = pipe_obj.end_session("alice")
            assert ended.pending is True
            return ep_id

        backend = SelectiveBackend(
            drafts=[
                "Clockwork gears are intricate.",
                "Botanical pressing preserves fine detail.",
                "Harbor ferries make a lively sketch.",
            ],
        )
        messages = iter([
            "I restored a brass clockwork escapement.",
            "I pressed three botanical specimens from the meadow.",
            "I sketched ferries crossing the harbor at dusk.",
        ])
        pipe = CognitivePipeline(
            llm_backend=backend,
            db_path=mem_db,
            runtime_config=cfg,
            message_reader=ScriptedReader(lambda text: reading(conversation(text), tone=warm_tone)),
        )
        try:
            # Part 1: Older episode gets unusable output; younger episode is digested in a later pass.
            backend.offline = True
            ep_old = save_offline_episode(pipe, next(messages))
            ep_young = save_offline_episode(pipe, next(messages))
            assert [row["episode_id"] for row in pipe.long_term.list_pending_sessions()] == [ep_old, ep_young]

            backend.offline = False
            backend.clockwork_mode = "unusable"
            # Three passes exhaust PENDING_ATTEMPTS on ep_old (one try per pass).
            for attempt in range(1, PENDING_ATTEMPTS + 1):
                calls_before = len(backend.calls)
                with LifeHistoryStore(cfg) as store:
                    res = store.digest_pending_development(backend, limit=1)
                    assert len(res) == 1
                    assert res[0]["episode_id"] == ep_old
                    assert res[0]["attempts"] == attempt
                assert len(backend.calls) == calls_before + 1

            assert pipe.long_term.get_pending_session(ep_old)["status"] == "failed"
            assert pipe.long_term.get_pending_session(ep_young)["status"] == "waiting"
            assert pipe.long_term.get_pending_session(ep_young)["attempts"] == 0

            # Later pass digests ep_young against its own transcript; ep_old stays failed.
            with LifeHistoryStore(cfg) as store:
                res = store.digest_pending_development(backend, limit=1)
                assert len(res) == 1
                assert res[0]["episode_id"] == ep_young
                assert res[0]["status"] == "digested"
                assert "botanical" in res[0]["summary"]

            assert pipe.long_term.get_pending_session(ep_young) is None
            assert pipe.long_term.get_pending_session(ep_old)["status"] == "failed"
            assert pipe.long_term.count() == 1
            assert "botanical" in pipe.long_term.all()[0].summary

            # Part 2: An older episode that waits for a reachable model (timeout) rotates so a
            # younger episode is not blocked forever, with one try per pass and zero counted attempts.
            pipe.long_term.delete_pending_session(ep_old)
            with LifeHistoryStore(cfg) as store:
                store.clear_pending_session_digest(ep_old)
            backend.offline = True
            ep_timeout = save_offline_episode(pipe, "I restored a brass clockwork escapement again.")
            ep_harbor = save_offline_episode(pipe, next(messages))

            backend.offline = False
            backend.clockwork_mode = "timeout"
            calls_before = len(backend.calls)
            # Pass 1 tries ep_timeout once, leaves it waiting with 0 attempts, and stops the pass.
            assert digest_pending_sessions(pipe.long_term, llm_client=backend) == []
            assert len(backend.calls) == calls_before + 1
            assert pipe.long_term.get_pending_session(ep_timeout)["status"] == "waiting"
            assert pipe.long_term.get_pending_session(ep_timeout)["attempts"] == 0

            # Pass 2 gets ep_harbor next instead of staying blocked behind ep_timeout.
            digested_pass2 = digest_pending_sessions(pipe.long_term, llm_client=backend, limit=1)
            assert len(digested_pass2) == 1
            assert "harbor" in digested_pass2[0][1].summary
            assert pipe.long_term.get_pending_session(ep_harbor) is None
            assert pipe.long_term.get_pending_session(ep_timeout)["status"] == "waiting"
            assert pipe.long_term.get_pending_session(ep_timeout)["attempts"] == 0
        finally:
            pipe.close()
