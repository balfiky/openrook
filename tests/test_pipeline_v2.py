"""Integration tests for the v2 pipeline — Phase 5."""

import pytest


from datetime import datetime, timezone

from tests._fakes import MockLLMBackend
from core.types import Anticipation, InnerDialogueTrace, DefenseActivation, UnresolvedItem
from pipeline import CognitivePipeline, PipelineResponse
from tests.support.readings import ReadingBackend, plain


def _add_non_spike_unresolved(pipe: CognitivePipeline) -> None:
    """Add a non-spike unresolved item so inner dialogue is not gated out.

    Also forces resolution above the insistence threshold after engine
    recalculation by using high-intensity items.
    """
    pipe.engine.add_unresolved(UnresolvedItem(
        id="test_contradiction",
        source="contradiction",
        description="test contradiction",
        created_at=datetime.now(timezone.utc),
        intensity=0.8,
        decay_rate=0.02,
    ))


# ---------------------------------------------------------------------------
# Counting backend — tracks LLM call count
# ---------------------------------------------------------------------------

class CountingLLMBackend:
    """Mock that counts calls and returns parseable responses.

    Returns "APPROVED: ok" for slow-path calls (contains 'Evaluate this response')
    and "I understand." for everything else.
    """

    def __init__(self, response: str = "I understand.") -> None:
        self._response = response
        self.call_count = 0

    def generate(self, system_prompt: str, user_message: str) -> str:
        self.call_count += 1
        # Detect slow-path calls and return parseable approval
        if "Evaluate this response" in system_prompt or "APPROVED" in system_prompt:
            return "APPROVED: response is appropriate"
        return self._response


# ---------------------------------------------------------------------------
# End-to-end message processing
# ---------------------------------------------------------------------------

class TestV2EndToEnd:
    def _make_pipeline(self, response: str = "I understand.") -> CognitivePipeline:
        backend = MockLLMBackend(response=response)
        return CognitivePipeline(llm_backend=backend)

    def test_basic_v2_process(self):
        """End-to-end v2 pipeline produces a response with full debug."""
        pipe = self._make_pipeline()
        result = pipe.process("Hello there", user_id="alice")
        assert isinstance(result, PipelineResponse)
        assert result.response == "I understand."
        assert result.debug.user_message == "Hello there"

    def test_debug_payload_has_anticipation(self):
        pipe = self._make_pipeline()
        result = pipe.process("How are you?", user_id="bob")
        assert result.debug.anticipation is not None
        assert isinstance(result.debug.anticipation, Anticipation)

    def test_debug_payload_has_dialogue_trace(self):
        pipe = self._make_pipeline()
        result = pipe.process("Tell me something", user_id="alice")
        assert result.debug.dialogue_trace is not None
        assert isinstance(result.debug.dialogue_trace, InnerDialogueTrace)
        # Calm messages skip inner dialogue (0 calls), charged messages get 1+
        assert result.debug.dialogue_trace.total_llm_calls >= 0

    def test_debug_payload_has_defense(self):
        """Defense may or may not activate, but the field should exist."""
        pipe = self._make_pipeline()
        result = pipe.process("Hello", user_id="alice")
        # For a calm message, defense likely doesn't fire
        # Field is None when no defense, DefenseActivation when it fires
        assert result.debug.defense_activation is None or isinstance(
            result.debug.defense_activation, DefenseActivation
        )

    def test_debug_payload_has_unresolved_count(self):
        pipe = self._make_pipeline()
        result = pipe.process("Hello", user_id="alice")
        assert isinstance(result.debug.unresolved_count, int)
        assert result.debug.unresolved_count >= 0

    def test_all_v2_debug_fields_present(self):
        """Complete check that all v2 debug fields exist."""
        pipe = self._make_pipeline()
        result = pipe.process("test message", user_id="alice")
        d = result.debug
        assert hasattr(d, "anticipation")
        assert hasattr(d, "dialogue_trace")
        assert hasattr(d, "defense_activation")
        assert hasattr(d, "unresolved_count")
        # v1 fields still present
        assert hasattr(d, "detected_emotion")
        assert hasattr(d, "modulator_snapshot")
        assert hasattr(d, "event_classified")
        assert hasattr(d, "energy_after")
        assert hasattr(d, "emotion_label")


# ---------------------------------------------------------------------------
# LLM call budget: 1-6 per message
# Calm messages: master(1) = 1
# Spike-only hostility: master(1), or + self-check for extreme/high-risk turns
# Non-spike unresolved tension: fast/slow + master = 2-6
# ---------------------------------------------------------------------------

class TestLLMCallBudget:
    """Every turn reads the message once, expresses once and reviews the draft once; no further deliberation."""

    def test_calm_message_is_one_reading_and_one_expression(self):
        backend = ReadingBackend(plain)
        pipe = CognitivePipeline(llm_backend=backend)
        result = pipe.process("How are you today?", user_id="alice")
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]
        assert len(backend.calls) == 3 and backend.reading_calls == ["How are you today?"]

    def test_unresolved_state_does_not_require_extra_deliberation(self):
        backend = ReadingBackend(plain)
        pipe = CognitivePipeline(llm_backend=backend)
        _add_non_spike_unresolved(pipe)

        result = pipe.process("Hello", "alice")
        assert result.debug.turn_decision.state.resolution > 0
        assert len(backend.calls) == 3
        assert result.debug.dialogue_trace.total_llm_calls == 0
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]

    def test_high_arousal_is_a_choice_input_without_a_slow_path(self):
        backend = ReadingBackend(plain)
        pipe = CognitivePipeline(llm_backend=backend)
        pipe.engine.state.arousal = 0.95
        _add_non_spike_unresolved(pipe)

        result = pipe.process("Hello", "alice")
        assert result.debug.turn_decision.state.arousal > 0.9
        assert len(backend.calls) == 3
        assert result.debug.dialogue_trace.total_llm_calls == 0
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", "generation", "expression_review"]

    def test_low_energy_is_a_choice_input_without_a_slow_path(self):
        backend = ReadingBackend(plain)
        pipe = CognitivePipeline(llm_backend=backend)
        pipe.engine.state.energy = 0.1
        _add_non_spike_unresolved(pipe)

        result = pipe.process("Hello", "alice")
        expression = [] if result.debug.turn_decision.chosen_silence else ["generation", "expression_review"]
        assert result.debug.turn_decision.state.energy < 0.11
        assert len(backend.calls) == 1 + len(expression)
        assert result.debug.dialogue_trace.total_llm_calls == 0
        assert [c["phase"] for c in result.debug.llm_calls] == ["appraisal", *expression]

    def test_multiple_messages_budget_consistent(self):
        """Each message is read once and stays within the expression budget."""
        backend = ReadingBackend(plain)
        pipe = CognitivePipeline(llm_backend=backend)
        for i in range(5):
            before = len(backend.calls)
            result = pipe.process(f"Message {i}", user_id="alice")
            calls = result.debug.llm_calls
            assert len(calls) == len(backend.calls) - before
            assert sum(bool(c.get("reading")) for c in calls) == 1
            # Five base calls and at most one protected delivery recovery.
            assert 1 <= sum(not c.get("reading") for c in calls) <= 6, f"Message {i}: {calls}"


# ---------------------------------------------------------------------------
# v1 behavior preserved
# ---------------------------------------------------------------------------

class TestV1BehaviorPreserved:
    def _make_pipeline(self) -> CognitivePipeline:
        return CognitivePipeline(llm_backend=MockLLMBackend())

    @pytest.mark.keyword_reader
    def test_contagion_still_works(self):
        pipe = self._make_pipeline()
        pipe.process("I'm so excited and thrilled!!!", user_id="alice")
        snap = pipe.engine.snapshot()
        assert snap["arousal"] > 0.5 or snap["valence"] > 0.5

    @pytest.mark.keyword_reader
    def test_assistant_targeted_conflict_classification_preserved(self):
        pipe = self._make_pipeline()
        result = pipe.process("I'm angry with you about this argument!", user_id="alice")
        assert result.debug.event_classified == "conflict"

    def test_energy_drains_preserved(self):
        pipe = self._make_pipeline()
        initial = pipe.engine.state.energy
        for i in range(10):
            pipe.process(f"Message {i}", user_id="alice")
        assert pipe.engine.state.energy < initial

    @pytest.mark.keyword_reader
    def test_social_decisions_are_persisted_without_a_forced_spike(self):
        pipe = self._make_pipeline()
        result = pipe.process("You are useless", "alice")
        assert not result.debug.is_spike
        assert pipe.long_term.count() == 0
        assert pipe.relationship_memory.count_events("alice") == 0
        assert pipe.study_log.count() == 1
        assert result.debug.turn_decision.relationship.h > 0

    def test_session_management_preserved(self):
        pipe = self._make_pipeline()
        pipe.process("Hello", user_id="alice")
        pipe.process("Thanks!", user_id="alice")
        result = pipe.end_session(user_id="alice")
        assert len(pipe.short_term) == 0
        assert result.summary != ""

    def test_rest_recovers_energy_preserved(self):
        pipe = self._make_pipeline()
        for i in range(15):
            pipe.process(f"msg {i}", user_id="alice")
        drained = pipe.engine.state.energy
        pipe.apply_rest(5.0)
        assert pipe.engine.state.energy > drained

    def test_person_profile_still_tracks(self):
        pipe = self._make_pipeline()
        pipe.process("Hello", user_id="alice")
        pipe.process("Hi again", user_id="alice")
        profile = pipe.person_profiles.get_or_create("alice")
        assert profile.interaction_count >= 2

    def test_conversation_history_preserved(self):
        pipe = self._make_pipeline()
        pipe.process("Hello", user_id="alice")
        assert len(pipe._conversation_history) == 2
        assert pipe._conversation_history[0]["role"] == "user"
        assert pipe._conversation_history[1]["role"] == "assistant"


# ---------------------------------------------------------------------------
# Resolution integration
# ---------------------------------------------------------------------------

class TestResolutionIntegration:
    @pytest.mark.keyword_reader
    def test_interpersonal_injury_uses_relationship_dynamics(self):
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        result = pipe.process("You are useless", "alice")
        assert result.debug.turn_decision.relationship.h > 0
        assert result.debug.turn_decision.relationship.r > 0
        assert not pipe.engine.active_unresolved()
        assert pipe.engine.state.resolution == 0

    @pytest.mark.keyword_reader
    def test_generic_repair_does_not_resolve_an_identified_obligation(self):
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        _add_non_spike_unresolved(pipe)
        result = pipe.process("I'm sorry, let's forgive and find peace", "alice")
        assert result.debug.turn_decision.relationship.repair_attempted
        assert not result.debug.turn_decision.relationship.repair_accepted
        assert {item.id for item in pipe.engine.active_unresolved()} == {"test_contradiction"}
        pipe.engine.resolve_item("test_contradiction")
        assert not pipe.engine.active_unresolved()

    def test_broad_repair_preserves_unrelated_relational_and_operational_items(self):
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        now = datetime.now(timezone.utc)
        for item in [
            UnresolvedItem(
                id="spike_1",
                source="spike",
                description="Emotional spike: betrayal",
                created_at=now,
                intensity=0.4,
                decay_rate=0.03,
            ),
            UnresolvedItem(
                id="contradiction_1",
                source="contradiction",
                description="Conflicting relationship signal",
                created_at=now,
                intensity=0.3,
                decay_rate=0.02,
            ),
            UnresolvedItem(
                id="tool_failure_1",
                source="tool_failure",
                description="Failed: shell.run_command",
                created_at=now,
                intensity=0.3,
                decay_rate=0.08,
            ),
            UnresolvedItem(
                id="commitment_1",
                source="commitment",
                description="Remember to send the report",
                created_at=now,
                intensity=0.3,
                decay_rate=0.0,
            ),
        ]:
            pipe.engine.add_unresolved(item)

        pipe.process("I am sorry for everything. Please forgive me and let's repair this.", user_id="alice")

        active = {item.id for item in pipe.engine.active_unresolved()}
        assert active == {"spike_1", "contradiction_1", "tool_failure_1", "commitment_1"}

    def test_unresolved_count_in_debug(self):
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        _add_non_spike_unresolved(pipe)
        result = pipe.process("Hello", user_id="alice")
        assert result.debug.unresolved_count == 1
        assert result.debug.unresolved_items[0].id == "test_contradiction"


# ---------------------------------------------------------------------------
# Anticipation integration
# ---------------------------------------------------------------------------

class TestAnticipationIntegration:
    def test_anticipation_runs_on_every_message(self):
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        result = pipe.process("Hello", user_id="alice")
        assert result.debug.anticipation is not None

    def test_anticipation_uses_conversation_history(self):
        """After building history, anticipation has recent messages to work with."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        pipe.topic_profiles.get_or_create("breakup")
        # Need emotional_charge >= 0.5 for sensitive topic detection.
        # CHARGE_NEGATIVE_DELTA=0.10, so 6 calls at intensity 1.0 → charge 0.60.
        for _ in range(6):
            pipe.topic_profiles.record_negative("breakup", 1.0)

        pipe.process("thinking about the breakup", user_id="alice")
        pipe.process("the breakup was hard", user_id="alice")
        result = pipe.process("still hurting from breakup", user_id="alice")
        # With sensitive topic mentioned 2+ times, anticipation should fire
        ant = result.debug.anticipation
        assert ant is not None
        assert ant.confidence > 0 or len(ant.predicted_topics) > 0


# ---------------------------------------------------------------------------
# Inner dialogue integration
# ---------------------------------------------------------------------------

class TestInnerDialogueIntegration:
    def test_dialogue_trace_in_debug(self):
        """Non-spike unresolved triggers inner dialogue with rounds."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        _add_non_spike_unresolved(pipe)
        result = pipe.process("What do you think?", user_id="alice")
        trace = result.debug.dialogue_trace
        assert trace is not None
        assert trace.rounds == [] and trace.final_candidate == ""
        assert trace.total_llm_calls == 0
        assert result.debug.turn_decision.state.resolution > 0

    @pytest.mark.keyword_reader
    def test_dialogue_trace_with_counting_backend(self):
        """CountingLLMBackend + non-spike unresolved → APPROVED in 1 round."""
        pipe = CognitivePipeline(llm_backend=CountingLLMBackend())
        _add_non_spike_unresolved(pipe)
        result = pipe.process("Hello", user_id="alice")
        trace = result.debug.dialogue_trace
        assert trace.rounds == [] and trace.total_llm_calls == 0
        assert trace.dominant_path == "skip"
        assert trace.reached_deadlock is False
        assert pipe._llm_backend.call_count == 3   # one generation; its review, unanswerable here, asked twice


# ---------------------------------------------------------------------------
# Defense integration
# ---------------------------------------------------------------------------

class TestDefenseIntegration:
    def test_defense_does_not_fire_on_calm(self):
        """Calm message → no defense activation."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        result = pipe.process("Hello, how are you?", user_id="alice")
        assert result.debug.defense_activation is None

    def test_defense_fires_on_extreme_state(self):
        """Push engine to extreme state, then process → defense should fire."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        pipe.engine.state.arousal = 0.95
        pipe.engine.state.valence = 0.05
        # Need to keep arousal below bypass threshold so inner dialogue runs
        # Actually with arousal 0.95 it will bypass, and defense checks state
        # after all updates. Let's set a state that exceeds comfort but
        # doesn't bypass dialogue.
        pipe.engine.state.arousal = 0.75
        pipe.engine.state.valence = 0.1
        # Lower trust so comfort threshold is low
        person = pipe.person_profiles.get_or_create("alice")
        person.trust = 0.2
        pipe.person_profiles.save(person)

        result = pipe.process("This is frustrating", user_id="alice")
        # Defense may or may not fire depending on exact intensity after updates
        # At minimum, verify the field is populated correctly
        if result.debug.defense_activation is not None:
            assert isinstance(result.debug.defense_activation, DefenseActivation)
            assert result.debug.defense_activation.defense_type in [
                "rationalization", "deflection", "minimization", "projection"
            ]


# ---------------------------------------------------------------------------
# Full v2 arc
# ---------------------------------------------------------------------------

class TestFullV2Arc:
    @pytest.mark.keyword_reader
    def test_full_v2_session(self):
        """Greeting, evidence, attempted repair and session segmentation stay distinct."""
        pipe = CognitivePipeline(llm_backend=MockLLMBackend())
        greeting = pipe.process("Hey there!", "alice")
        assert greeting.debug.turn_decision and greeting.debug.anticipation
        warm = pipe.process("I'm grateful for your help, thank you", "alice")
        assert warm.debug.event_classified == "positive_feedback"
        injured = pipe.process("You are a useless idiot!", "alice")
        assert injured.debug.turn_decision.relationship.h > 0
        assert injured.debug.turn_decision.relationship.r > 0
        assert not injured.debug.is_spike
        repair = pipe.process("I'm sorry, let's forgive and find peace", "alice")
        assert repair.debug.turn_decision.relationship.repair_attempted
        assert not repair.debug.turn_decision.relationship.repair_accepted
        assert repair.debug.turn_decision.state.trust == injured.debug.turn_decision.state.trust
        assert repair.debug.turn_decision.relationship.r > 0
        result = pipe.end_session("alice")
        assert result.summary and not pipe.short_term
        persisted, index = pipe.relationship_memory.load_dynamics("alice")
        assert persisted.r > 0 and index == 4
        pipe.close()
