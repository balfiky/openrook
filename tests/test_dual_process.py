"""Tests for dual process (generator + self-check) — Phase 5."""

from core.types import (
    AffectSignal,
    AffectState,
    AgencyDecision,
    OpenLoop,
    PersonProfile,
    PipelineContext,
    RelationshipContext,
    RelationshipEvent,
    SemanticMemoryEntry,
    SelfProfile,
    TopicProfile,
    LongTermEntry,
)
from config.loader import get_config
from core.dual_process.generator import (
    GenerationResult,
    ResponseGenerator,
    build_system_prompt,
)
from tests._fakes import MockLLMBackend


# =========================================================================
# System prompt builder
# =========================================================================

class TestBuildSystemPrompt:
    def test_includes_modulator_state(self):
        ctx = PipelineContext(
            modulator_snapshot={"arousal": 0.8, "valence": 0.3, "certainty": 0.5,
                                "bonding": 0.5, "energy": 0.7},
        )
        prompt = build_system_prompt(ctx)
        assert "arousal: 0.80" in prompt
        assert "valence: 0.30" in prompt

    def test_includes_self_profile(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            self_profile=SelfProfile(
                strengths=["empathetic"],
                flaws=["blunt"],
                triggers=["criticism"],
                dissonance=0.4,
            ),
        )
        prompt = build_system_prompt(ctx)
        assert "empathetic" in prompt
        assert "blunt" in prompt
        assert "criticism" in prompt
        assert "Dissonance" in prompt

    def test_includes_person_profile(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            person_profile=PersonProfile(
                person_id="alice", name="Alice", trust=0.8,
                interaction_count=15, stress_response="seeks_support",
            ),
        )
        prompt = build_system_prompt(ctx)
        assert "Alice" in prompt
        assert "0.80" in prompt

    def test_includes_topic_avoidance(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            topic_profiles=[TopicProfile(topic="work", emotional_charge=0.8, avoidance=True)],
        )
        prompt = build_system_prompt(ctx)
        assert "AVOID" in prompt
        assert "work" in prompt

    def test_includes_values(self):
        ctx = PipelineContext(modulator_snapshot={})
        prompt = build_system_prompt(ctx)
        assert "loyalty" in prompt
        assert "honesty" in prompt

    def test_includes_soul_profile(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            soul_profile=get_config().soul,
        )
        prompt = build_system_prompt(ctx)
        assert "Soul Seed" in prompt
        assert get_config().soul.identity in prompt

    def test_includes_semantic_memories(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            semantic_memories=[
                SemanticMemoryEntry(
                    kind="preference",
                    summary="User preference: concise replies",
                ),
            ],
        )
        prompt = build_system_prompt(ctx)
        assert "Semantic Memory" in prompt
        assert "concise replies" in prompt

    def test_includes_life_history_context(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            life_history_context={
                "beliefs": [
                    {
                        "key": "autonomy",
                        "statement": "Autonomy grows through retained experience.",
                        "confidence": 0.74,
                    }
                ],
                "drives": [
                    {
                        "name": "curiosity",
                        "value": 0.62,
                        "delta": 0.12,
                        "description": "Need to encounter and understand more.",
                    }
                ],
                "recent_evolution": [
                    {
                        "domain": "opinions",
                        "subject": "continuity",
                        "after_state": "Grounded opinion shift from experience.",
                        "reason": "Direct quoted evidence.",
                    }
                ],
            },
        )
        prompt = build_system_prompt(ctx)
        assert "Durable Character State" in prompt
        assert "Drive[curiosity]: 0.62" in prompt
        # Grounded evolution stays available; legacy beliefs are no longer injected into prompts.
        assert "Grounded opinion shift from experience." in prompt
        assert "Autonomy grows through retained experience" not in prompt

    def test_includes_only_read_skill_context_with_stance(self):
        unread = PipelineContext(
            modulator_snapshot={},
            skill_context={
                "skills": [
                    {
                        "id": "report-writer",
                        "name": "report-writer",
                        "description": "Write grounded report drafts.",
                        "instructions": "Use a concise outline before drafting.",
                        "required_tools": ["fs.read_file", "web.search"],
                        "risk_flags": ["network_access"],
                    }
                ]
            },
        )
        unread_prompt = build_system_prompt(unread)
        assert "Skills you have read" not in unread_prompt
        assert "Enabled Skills" not in unread_prompt
        assert "Use a concise outline before drafting" not in unread_prompt

        read_ctx = PipelineContext(
            modulator_snapshot={},
            skill_context={
                "skills": [
                    {
                        "id": "report-writer",
                        "name": "report-writer",
                        "description": "Write grounded report drafts.",
                        "instructions": "Use a concise outline before drafting.",
                        "required_tools": ["fs.read_file", "web.search"],
                        "risk_flags": ["network_access"],
                        "read": True,
                        "stance": "Useful for long drafts; I skip outlines for short answers.",
                    }
                ]
            },
        )
        prompt = build_system_prompt(read_ctx)

        assert "## Skills you have read" in prompt
        assert "Write grounded report drafts" in prompt
        assert "Use a concise outline before drafting" in prompt
        assert "what you made of it when you read it: Useful for long drafts; I skip outlines for short answers." in prompt
        assert "fs.read_file" in prompt

    def test_prompt_without_turn_decision_omits_skills_from_durable_state_except_in_research_mode(self):
        life_context = {
            "drives": [
                {
                    "name": "curiosity",
                    "value": 0.62,
                    "baseline": 0.50,
                    "delta": 0.12,
                }
            ]
        }
        skill_payload = {
            "skills": [
                {
                    "id": "report-writer",
                    "name": "report-writer",
                    "description": "Write grounded report drafts.",
                    "instructions": "Use a concise outline before drafting.",
                    "required_tools": ["fs.read_file"],
                    "risk_flags": [],
                    "read": True,
                    "stance": "Useful for long drafts; I skip outlines for short answers.",
                }
            ]
        }

        normal_prompt = build_system_prompt(
            PipelineContext(
                modulator_snapshot={},
                life_history_context=life_context,
                skill_context=skill_payload,
                research_mode=False,
            )
        )
        assert "## Durable Character State" in normal_prompt
        durable_normal = normal_prompt.split("## Durable Character State", 1)[1].split("\n## ", 1)[0]
        assert "Drive[curiosity]: 0.62" in durable_normal
        assert "- Skill:" not in durable_normal
        assert "report-writer" not in durable_normal
        assert "## Skills you have read" in normal_prompt
        assert "what you made of it when you read it: Useful for long drafts; I skip outlines for short answers." in normal_prompt

        research_prompt = build_system_prompt(
            PipelineContext(
                modulator_snapshot={},
                life_history_context=life_context,
                skill_context=skill_payload,
                research_mode=True,
            )
        )
        assert "## Durable Character State" in research_prompt
        durable_research = research_prompt.split("## Durable Character State", 1)[1].split("\n## ", 1)[0]
        assert "- Skill: report-writer - Write grounded report drafts." in durable_research
        assert "## Enabled Skills" in research_prompt

    def test_includes_memories(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            retrieved_memories=[
                LongTermEntry(summary="Big argument last week", emotional_valence=-0.7, spike=True),
            ],
        )
        prompt = build_system_prompt(ctx)
        assert "Big argument" in prompt
        assert "[SPIKE]" in prompt

    def test_includes_relationship_context(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            relationship_context=RelationshipContext(
                summary="Open loops: unresolved tension about deadline.",
                active_loops=[
                    OpenLoop(
                        loop_kind="tension",
                        source_person="alice",
                        topic="deadline",
                        description="unresolved tension about deadline",
                        intensity=0.7,
                    )
                ],
                recent_events=[
                    RelationshipEvent(
                        event_kind="repair",
                        source_person="alice",
                        topic="deadline",
                        summary="Repair around deadline",
                        valence=0.6,
                        intensity=0.6,
                        confidence=0.8,
                    )
                ],
                open_loop_count=1,
            ),
        )
        prompt = build_system_prompt(ctx)
        assert "Relationship context" in prompt
        assert "Open loop" in prompt
        assert "Recent relationship event" in prompt

    def test_includes_contradiction_flags(self):
        ctx = PipelineContext(
            modulator_snapshot={},
            contradiction_flags=["Trust dropped unexpectedly"],
        )
        prompt = build_system_prompt(ctx)
        assert "Trust dropped" in prompt

    def test_a_prompt_names_energy_in_research_mode_only(self):
        mood = {"energy": 0.1, "valence": 0.5, "certainty": 0.5, "arousal": 0.5}
        prompt = build_system_prompt(PipelineContext(modulator_snapshot=mood))
        assert "valence: 0.50" in prompt and "energy" not in prompt.lower()
        research = build_system_prompt(PipelineContext(modulator_snapshot=mood, research_mode=True))
        assert "energy: 0.10" in research and "LOW on energy" not in research

    def test_behavioral_guidance_high_certainty(self):
        ctx = PipelineContext(
            modulator_snapshot={"energy": 0.7, "valence": 0.5, "certainty": 0.9, "arousal": 0.5},
        )
        prompt = build_system_prompt(ctx)
        assert "blunt" in prompt.lower()

    def test_includes_affect_and_agency(self):
        ctx = PipelineContext(
            affect_state=AffectState(
                primary="anger",
                signals=[AffectSignal("anger", 0.72, ["blame"])],
            ),
            agency_decision=AgencyDecision(
                action="resist",
                rationale="anger at low trust",
                response_instruction="Set a boundary.",
                tool_instruction="Require clarity before writes.",
            ),
            autonomy_level="assisted",
        )
        prompt = build_system_prompt(ctx)
        assert "Affect and Agency" in prompt
        assert "anger: 0.72" in prompt
        assert "Agency stance: resist" in prompt
        assert "Autonomy mode: assisted" in prompt

    def test_empty_context(self):
        ctx = PipelineContext()
        prompt = build_system_prompt(ctx)
        assert "OpenRook" in prompt

    def test_prompt_forbids_unverified_runtime_facts(self):
        prompt = build_system_prompt(PipelineContext())
        # One rule covers every kind of execution: receipts are the only evidence.
        assert "Execution receipts are the only evidence that something ran" in prompt
        assert "a choice to undertake something is not evidence that it happened" in prompt
        assert "Receipts are evidence to interpret, not text to copy" in prompt


# =========================================================================
# ResponseGenerator
# =========================================================================

class TestResponseGenerator:
    def test_generate_returns_result(self):
        backend = MockLLMBackend(response="Hello there!")
        gen = ResponseGenerator(backend=backend)
        result = gen.generate(PipelineContext(), "Hi")
        assert isinstance(result, GenerationResult)
        assert result.response == "Hello there!"
        assert result.system_prompt != ""

    def test_empty_backend_response_falls_back_to_candidate(self):
        backend = MockLLMBackend(response="")
        gen = ResponseGenerator(backend=backend)
        result = gen.generate(
            PipelineContext(candidate_response="Use the safe candidate."),
            "Hi",
        )
        assert result.response == ""
        assert result.failure_kind == "backend_failure"
        assert result.failure_kind in {"backend_failure", "expression_failure"}

    def test_empty_backend_response_never_returns_blank(self):
        backend = MockLLMBackend(response="")
        gen = ResponseGenerator(backend=backend)
        result = gen.generate(PipelineContext(), "Hi")
        assert not result.response.strip()
        assert result.failure_kind in {"backend_failure", "expression_failure"}

    def test_passes_context_to_backend(self):
        backend = MockLLMBackend()
        gen = ResponseGenerator(backend=backend)
        ctx = PipelineContext(
            modulator_snapshot={"arousal": 0.9, "valence": 0.5, "certainty": 0.5,
                                "bonding": 0.5, "energy": 0.5},
        )
        gen.generate(ctx, "How are you?")
        assert "arousal: 0.90" in backend.last_system_prompt
        assert "How are you?" in backend.last_user_message

    def test_includes_conversation_history(self):
        backend = MockLLMBackend()
        gen = ResponseGenerator(backend=backend)
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        gen.generate(PipelineContext(), "What's up?", conversation_history=history)
        assert "Hello" in backend.last_user_message
        assert "Hi there" in backend.last_user_message
        assert "What's up?" in backend.last_user_message

    def test_call_count(self):
        backend = MockLLMBackend()
        gen = ResponseGenerator(backend=backend)
        gen.generate(PipelineContext(), "a")
        gen.generate(PipelineContext(), "b")
        assert backend.call_count == 2

    def test_no_backend_raises(self):
        """ResponseGenerator now requires an explicit backend — no fallback."""
        import pytest
        with pytest.raises(ValueError, match="LLMBackend"):
            ResponseGenerator(backend=None)
