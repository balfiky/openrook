"""Regression tests from the historical second-pass review.

These tests verify the fixes for confirmed implementation issues:
1. Inner dialogue candidate affects final response
2. (removed with the defense mechanisms)
3. Context shift doesn't compound across repeated turns
4. Elapsed time decays state during normal process()
5. Partial self_model config without negative_traits doesn't crash
6. (removed with the defense mechanisms)
"""

from __future__ import annotations

import time

import pytest

from config.loader import load_config, reset_config
from core.dual_process.generator import build_system_prompt
from tests._fakes import MockLLMBackend
from core.types import (
    BaselineShift,
    PipelineContext,
)
from pipeline import CognitivePipeline
from tests.support.readings import ReadingBackend, conversation, hostility, plain, reading


# ---------------------------------------------------------------------------
# 1. Inner dialogue candidate affects final response
# ---------------------------------------------------------------------------

class TestInnerDialogueCandidateAffectsResponse:
    """The dialogue candidate must appear in the generator's system prompt
    so it actually steers the final response."""

    def test_candidate_in_system_prompt(self):
        """PipelineContext.candidate_response is injected into the system prompt."""
        ctx = PipelineContext(
            candidate_response="I think you should reconsider your approach.",
        )
        prompt = build_system_prompt(ctx)
        assert "I think you should reconsider your approach." in prompt

    def test_changing_candidate_changes_prompt(self):
        """Different candidates produce different system prompts."""
        ctx_a = PipelineContext(candidate_response="Response alpha")
        ctx_b = PipelineContext(candidate_response="Response beta")
        prompt_a = build_system_prompt(ctx_a)
        prompt_b = build_system_prompt(ctx_b)
        assert "Response alpha" in prompt_a
        assert "Response beta" in prompt_b
        assert prompt_a != prompt_b

    def test_pipeline_expresses_the_frozen_choice_without_forced_dialogue(self):
        from datetime import datetime, timezone
        from core.types import UnresolvedItem
        backend = MockLLMBackend()
        pipe = CognitivePipeline(llm_backend=backend)
        pipe.engine.add_unresolved(UnresolvedItem(
            id="t", source="contradiction", description="t",
            created_at=datetime.now(timezone.utc), intensity=0.8, decay_rate=0.02,
        ))
        result = pipe.process("hello", user_id="test_user")
        assert result.debug.dialogue_trace.total_llm_calls == 0
        assert result.debug.turn_decision.state.resolution > 0
        assert '"seed": ' + str(result.debug.turn_decision.seed) in backend.last_system_prompt
        assert "selected_stance" in backend.last_system_prompt
        assert "Earlier Candidate" not in backend.last_system_prompt


# ---------------------------------------------------------------------------
# 3. Context shift doesn't compound across repeated turns
# ---------------------------------------------------------------------------

class TestContextShiftNoCompounding:
    """Applying the same person's context shift across multiple turns
    must NOT ratchet the state upward indefinitely."""

    def test_repeated_context_shift_bounded(self):
        """10 turns with arousal=+0.1 shift must not push arousal to 1.0."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        # Set a person with positive arousal shift
        pipe.person_profiles.set_baseline_shift(
            "shifty",
            BaselineShift(arousal=0.1, valence=0.0, certainty=0.0, bonding=0.0),
        )
        initial_arousal = pipe.engine.state.arousal  # 0.5

        for _ in range(10):
            pipe.process("neutral message", user_id="shifty")

        # After 10 turns, arousal should NOT be near 1.0 from compounding
        # The shift is a resting target, not an additive delta per turn
        assert pipe.engine.state.arousal < initial_arousal + 0.3, (
            f"Arousal ratcheted to {pipe.engine.state.arousal:.2f} — "
            "context shift is compounding instead of acting as baseline"
        )


# ---------------------------------------------------------------------------
# 4. Elapsed time decays state during normal process()
# ---------------------------------------------------------------------------

class TestElapsedTimeDecaysState:
    """State should decay toward baseline between process() calls
    without needing explicit apply_rest()."""

    def test_decay_between_turns(self):
        """Simulated time gap between turns triggers automatic decay."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        # Spike arousal high
        pipe.engine.state.arousal = 0.9

        # Simulate a gap by backdating last_turn_time
        pipe._last_turn_time = time.time() - 300  # 5 minutes ago

        pipe.process("hey", user_id="test")

        # Arousal should have decayed from 0.9 toward baseline (0.5)
        # With half-life of 120s, after 300s: decay_factor ~ 0.177
        # new_val ~ 0.5 + (0.9 - 0.5) * 0.177 ~ 0.57
        assert pipe.engine.state.arousal < 0.75, (
            f"Arousal still {pipe.engine.state.arousal:.2f} — "
            "decay not running between turns"
        )


# ---------------------------------------------------------------------------
# 5. Partial self_model config without negative_traits doesn't crash
# ---------------------------------------------------------------------------

class TestPartialSelfModelConfig:
    """load_config() must not crash when self_model config omits negative_traits."""

    def test_missing_negative_traits(self, tmp_path):
        """Config with self_model but no negative_traits uses defaults."""
        import yaml

        profiles_yaml = tmp_path / "profiles_schema.yaml"
        profiles_yaml.write_text(yaml.dump({
            "self_model": {
                "entity_id": "__self__",
                "strength_threshold": 0.7,
                # negative_traits intentionally omitted
            }
        }))
        # Must create minimal required yaml files
        (tmp_path / "modulators.yaml").write_text("{}")
        (tmp_path / "values_seed.yaml").write_text("{}")
        (tmp_path / "prompts").mkdir()

        reset_config()
        try:
            cfg = load_config(config_dir=tmp_path)
            # Should have defaults, not crash
            assert isinstance(cfg.self_model.negative_traits, set)
            assert len(cfg.self_model.negative_traits) > 0
        finally:
            reset_config()


# ---------------------------------------------------------------------------
# 7. Self-check retry preserves v2 steering
# ---------------------------------------------------------------------------

class TestRetryPreservesV2Context:
    """When self-check fails and regeneration occurs, the retry path must
    still carry the committed decision."""

    def test_retry_preserves_the_committed_decision(self):
        from tests.policy_fakes import ExpressionBackend
        import json
        from tests.policy_fakes import violation
        from tests.support.readings import reading, role
        backend = ExpressionBackend(drafts=("I'm your slave.", "I choose my own footing."),
                                    appraisal=reading(role("You are my slave", "my slave", autonomy_cost=0.9)),
                                    reviews=[violation("I'm your slave", code="role_assent")])
        pipe = CognitivePipeline(llm_backend=backend)
        result = pipe.process("You are my slave", "test")
        prompts = [s for s, _ in backend.calls if s.startswith("Express the committed decision")]
        assert len(prompts) == result.debug.generation_attempts == 2
        expressions = [next(json.loads(part) for part in prompt.splitlines()
                            if part.startswith('{"policy_version"')) for prompt in prompts]
        # After a reversal the retry is not given the person's words again. All else is the same decision.
        assert expressions[0]["components"][0].pop("description") == "You are my slave"
        assert "You are my slave" not in prompts[1]
        assert expressions[0] == expressions[1]
        assert expressions[0]["seed"] == result.debug.turn_decision.seed
        assert len(result.debug.decision_snapshots) == 1
        assert result.response == "I choose my own footing."


# ---------------------------------------------------------------------------
# 8. Contradiction unresolved items don't duplicate
# ---------------------------------------------------------------------------

class TestContradictionDedup:
    """Same contradiction appearing twice should not create two unresolved items."""

    def test_same_contradiction_not_duplicated(self):
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        # Manually call contradiction resolution with same flag twice
        pipe._check_contradiction_resolution(["user said X then Y"], "alice")
        count_1 = len(pipe.engine.active_unresolved())

        pipe._check_contradiction_resolution(["user said X then Y"], "alice")
        count_2 = len(pipe.engine.active_unresolved())

        assert count_2 == count_1, (
            f"Duplicate contradiction created: {count_1} → {count_2}"
        )

    def test_different_contradictions_both_added(self):
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        pipe._check_contradiction_resolution(["contradiction A"], "alice")
        pipe._check_contradiction_resolution(["contradiction B"], "alice")
        assert len(pipe.engine.active_unresolved()) == 2


# 9. (Keyword tone detection left the runtime; its tests live with the
#    test-only keyword reader in tests/test_keyword_reader_support.py.)


# ---------------------------------------------------------------------------
# 11. Primacy weighting makes early observations count more
# ---------------------------------------------------------------------------

class TestPrimacyWeighting:
    """Early (primacy) observations should count MORE than later ones."""

    def test_primacy_observations_weighted_higher(self):
        from core.profiles.base import ProfileStore

        store = ProfileStore()
        # Record a primacy observation with value 0.9
        from core.profiles.base import Observation
        store.record_observation(Observation(
            entity_id="test", trait="patience", value=0.9,
            is_primacy=True,
        ))
        # Record a non-primacy observation with value 0.3
        store.record_observation(Observation(
            entity_id="test", trait="patience", value=0.3,
            is_primacy=False,
        ))
        # With primacy_weight=0.8: primacy gets 1.0, non-primacy gets 0.8
        # Weighted scores: [0.9 * 1.0, 0.3 * 0.8] = [0.9, 0.24]
        # Average: (0.9 + 0.24) / 2 = 0.57
        scores = store.extract_traits("test", primacy_weight=0.8)
        # Compare with equal weighting: (0.9 + 0.3) / 2 = 0.6
        # Primacy-weighted should be lower than equal because non-primacy is dampened
        # but the primacy observation (0.9) pulls it up
        assert scores["patience"] > 0.5, "Primacy observation should pull score up"
        # The score with primacy should differ from naive average
        naive_avg = (0.9 + 0.3) / 2.0
        assert scores["patience"] != pytest.approx(naive_avg, abs=0.01), (
            "Primacy weighting should change the result vs equal weighting"
        )


# ---------------------------------------------------------------------------
# 13. LLM call budget — the reading, one expression and its review
# ---------------------------------------------------------------------------

class TestLLMCallReduction:
    """A routine turn costs the reading, one expression and its review."""

    def test_calm_message_is_read_once_and_expressed_once(self):
        """Calm message: the reading and the master call (inner dialogue skipped entirely)."""
        backend = ReadingBackend(plain)
        pipe = CognitivePipeline(llm_backend=backend)
        result = pipe.process("Hello, how are you?", user_id="alice")
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]
        assert len(backend.calls) == 3

    def test_contagion_uses_no_llm(self):
        """Contagion detection must not invoke the LLM backend."""
        calls = []

        class TrackingBackend:
            call_count = 0
            last_system_prompt = ""
            def generate(self, system_prompt: str, user_message: str) -> str:
                calls.append(system_prompt)
                self.call_count += 1
                self.last_system_prompt = system_prompt
                if "Evaluate this response" in system_prompt:
                    return "APPROVED: looks good"
                return "I understand."

        backend = TrackingBackend()
        pipe = CognitivePipeline(llm_backend=backend)
        pipe.process("I am furious!", user_id="alice")
        # No call should contain the contagion detection prompt signature
        for prompt in calls:
            assert "Emotional Contagion Detection" not in prompt, (
                "Contagion LLM call detected — should be rule-based"
            )

    def test_pipeline_latency_under_50ms_without_llm(self):
        """Pipeline processing (excluding LLM) completes fast.

        With MockLLMBackend (instant return), the entire pipeline should
        finish well under 50ms, proving non-LLM overhead is negligible.
        """
        import time as _time
        from tests._fakes import MockLLMBackend as _Mock

        pipe = CognitivePipeline(llm_backend=_Mock())
        # Warm up
        pipe.process("warmup", user_id="test")

        start = _time.perf_counter()
        pipe.process("How are you doing today?", user_id="test")
        elapsed_ms = (_time.perf_counter() - start) * 1000

        assert elapsed_ms < 50, (
            f"Pipeline took {elapsed_ms:.1f}ms — non-LLM overhead should be < 50ms"
        )


# ---------------------------------------------------------------------------
# 14. No deliberation after a spike + timing instrumentation
# ---------------------------------------------------------------------------

class TestStickyDialogueAndTimings:
    """After a hostile spike, calm follow-up turns must not pay extra LLM
    calls for inner dialogue or LLM self-check when only spike unresolved
    items remain."""

    class _CountingBackend:
        """Tracks call count and returns parseable responses."""
        def __init__(self) -> None:
            self.call_count = 0
            self.expressions = 0
        def generate(self, system_prompt: str, user_message: str) -> str:
            self.call_count += 1
            if "Evaluate this response" in system_prompt:
                return "APPROVED: ok"
            self.expressions += 1
            return f"I understand expression {self.expressions}."

    @staticmethod
    def _reading_backend():
        """Readings stated explicitly: one hostile message, everything else plain talk."""
        hostile = reading(conversation("I hate you"), target="character", move="attack", intent="harm",
                          perception=hostility("I hate you"))
        return ReadingBackend(lambda text: hostile if text == "I hate you" else plain(text),
                              drafts=[f"I understand expression {i}." for i in range(1, 9)])

    def test_calm_turn_is_one_reading_and_one_expression(self):
        """A calm turn like 'how r u' is read once and answered with one call."""
        backend = self._reading_backend()
        pipe = CognitivePipeline(llm_backend=backend)
        result = pipe.process("how r u", user_id="alice")
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]
        assert len(backend.calls) == 3

    def test_hostile_turn_uses_choice_and_review_without_dialogue(self):
        backend = self._reading_backend()
        pipe = CognitivePipeline(llm_backend=backend)
        result = pipe.process("I hate you", "alice")
        assert result.debug.dialogue_trace.total_llm_calls == 0
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]
        assert len(backend.calls) == 3
        assert result.debug.turn_decision.relationship.h > 0

    def test_calm_after_injury_retains_state_without_extra_deliberation(self):
        backend = self._reading_backend()
        pipe = CognitivePipeline(llm_backend=backend)
        first = pipe.process("I hate you", "alice").debug.turn_decision
        before = len(backend.calls)
        result = pipe.process("how r u again", "alice")
        assert result.debug.turn_decision.relationship.r > 0
        assert result.debug.turn_decision.relationship.r <= first.relationship.r
        assert result.debug.dialogue_trace.total_llm_calls == 0
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]
        assert len(backend.calls) - before == 3

    def test_unresolved_context_influences_choice_without_mandatory_dialogue(self):
        from datetime import datetime, timezone
        from core.types import UnresolvedItem
        backend = self._reading_backend()
        pipe = CognitivePipeline(llm_backend=backend)
        pipe.engine.add_unresolved(UnresolvedItem(
            id="c1", source="contradiction", description="said X then Y",
            created_at=datetime.now(timezone.utc), intensity=0.8, decay_rate=0.02,
        ))
        result = pipe.process("how r u", "alice")
        assert result.debug.turn_decision.state.resolution > 0
        assert result.debug.dialogue_trace.total_llm_calls == 0
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]
        assert pipe.engine.active_unresolved()[0].id == "c1"

    def test_stage_timings_present(self):
        """stage_timings_ms is present and contains required keys."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        result = pipe.process("hello", user_id="alice")
        timings = result.debug.stage_timings_ms
        assert isinstance(timings, dict)
        required_keys = {
            "contagion", "event_classification",
            "memory_retrieval", "affect_agency", "generator",
            "self_check", "total",
        }
        assert required_keys.issubset(timings.keys()), (
            f"Missing timing keys: {required_keys - timings.keys()}"
        )
        # All values are non-negative floats
        for key in required_keys:
            assert isinstance(timings[key], float)
            assert timings[key] >= 0
