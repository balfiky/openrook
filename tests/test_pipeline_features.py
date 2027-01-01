"""Contract tests for ``PipelineFeatures`` toggles used in ablation runs.

Each toggle must satisfy three rules (see core/pipeline_features.py):
1. No state — the component does not record anything.
2. No retrieval — reads return empty results.
3. No prompt injection — the generator sees no section for the component.

These tests guard the ablation contract. If one fails, the corresponding
ablation result is untrustworthy.
"""

from __future__ import annotations


from tests._fakes import MockLLMBackend
from core.memory.relationship import NullRelationshipMemory, RelationshipMemory
from core.memory.semantic import NullSemanticMemory
from core.pipeline_features import PipelineFeatures
from core.types import RelationshipEvent
from pipeline import CognitivePipeline


class TestPipelineFeaturesDataclass:
    def test_default_is_baseline(self):
        assert PipelineFeatures().is_baseline() is True
        assert PipelineFeatures().disabled_labels() == []

    def test_labels_reflect_disabled_components(self):
        f = PipelineFeatures(relationship_memory=False, self_intent=False)
        assert set(f.disabled_labels()) == {"relationship_memory", "self_intent"}
        assert f.is_baseline() is False


class TestRelationshipMemoryToggle:
    def _pipeline(self, *, enabled: bool) -> CognitivePipeline:
        return CognitivePipeline(
            llm_backend=MockLLMBackend(response="I understand."),
            features=PipelineFeatures(relationship_memory=enabled),
        )

    def test_disabled_uses_null_implementation(self):
        pipe = self._pipeline(enabled=False)
        assert isinstance(pipe.relationship_memory, NullRelationshipMemory)
        pipe.close()

    def test_enabled_uses_real_implementation(self):
        pipe = self._pipeline(enabled=True)
        assert isinstance(pipe.relationship_memory, RelationshipMemory)
        pipe.close()

    def test_disabled_writes_are_noops(self):
        pipe = self._pipeline(enabled=False)
        event = RelationshipEvent(
            event_kind="rupture",
            source_person="alice",
            summary="test",
            valence=-0.5,
            intensity=0.6,
            confidence=0.8,
            created_at=1.0,
        )
        assert pipe.relationship_memory.record_event(event) == 0
        assert pipe.relationship_memory.count_events("alice") == 0
        pipe.close()

    def test_disabled_reads_return_empty(self):
        pipe = self._pipeline(enabled=False)
        ctx = pipe.relationship_memory.build_context("alice")
        assert ctx.is_empty()
        assert ctx.active_loops == []
        assert ctx.recent_events == []
        assert ctx.open_loop_count == 0
        assert pipe.relationship_memory.active_loops("alice") == []
        assert pipe.relationship_memory.recent_events("alice") == []
        pipe.close()

    def test_disabled_turn_does_not_write_anything(self):
        pipe = self._pipeline(enabled=False)
        pipe.process("hello", user_id="alice")
        # Even after a turn, the null store still reports zero.
        assert pipe.relationship_memory.count_events("alice") == 0
        assert pipe.relationship_memory.count_open_loops("alice") == 0
        pipe.close()

    def test_disabled_means_no_prompt_section(self):
        """Locks the 'no prompt injection' half of the toggle contract.

        When disabled, the relationship-memory section markers that the
        generator would have injected (see
        ``core.dual_process.generator._build_memory_section``) must never
        appear in the system prompt — even across turns that would
        normally create ruptures, repairs, and open loops.
        """
        pipe = self._pipeline(enabled=False)
        pipe.process("I am really upset about this", user_id="alice")
        pipe.process("I am sorry for getting upset", user_id="alice")
        system_prompt = pipe._llm_backend.last_system_prompt
        for marker in (
            "Relationship context:",
            "Open loop:",
            "Recent relationship event:",
        ):
            assert marker not in system_prompt, (
                f"relationship-memory marker '{marker}' leaked into prompt "
                f"despite feature being disabled"
            )
        pipe.close()


class TestSemanticMemoryToggle:
    def _pipeline(self, *, enabled: bool) -> CognitivePipeline:
        return CognitivePipeline(
            llm_backend=MockLLMBackend(response="I understand."),
            features=PipelineFeatures(semantic_memory=enabled),
        )

    def test_disabled_uses_null_implementation(self):
        pipe = self._pipeline(enabled=False)
        assert isinstance(pipe.semantic_memory, NullSemanticMemory)
        pipe.close()

    def test_disabled_writes_are_noops(self):
        pipe = self._pipeline(enabled=False)
        pipe.process("I prefer concise replies.", user_id="alice")
        assert pipe.semantic_memory.count() == 0
        pipe.close()

    def test_disabled_reads_return_empty(self):
        pipe = self._pipeline(enabled=False)
        assert pipe.semantic_memory.retrieve("anything", source_person="alice") == []
        assert pipe.semantic_memory.standing_preferences("alice") == []
        pipe.close()

    def test_disabled_means_no_prompt_section(self):
        pipe = self._pipeline(enabled=False)
        pipe.process("I prefer concise replies.", user_id="alice")
        system_prompt = pipe._llm_backend.last_system_prompt
        # Even though the user stated a preference, semantic memory wasn't
        # recorded, so there can't be a Semantic Memory section in the prompt.
        assert "Semantic Memory" not in system_prompt
        pipe.close()


class TestMultipleTogglesCombine:
    def test_all_disabled_pipeline_still_runs(self):
        """Turning everything off should not crash — just produce a minimal run."""
        pipe = CognitivePipeline(
            llm_backend=MockLLMBackend(response="ok"),
            features=PipelineFeatures(
                relationship_memory=False,
                semantic_memory=False,
            ),
        )
        result = pipe.process("hello", user_id="alice")
        assert result.response == "ok"
        assert isinstance(pipe.relationship_memory, NullRelationshipMemory)
        assert isinstance(pipe.semantic_memory, NullSemanticMemory)
        pipe.close()


def test_retired_flags_are_still_accepted_and_change_nothing():
    """Stored experiment manifests name the two retired components; they must still load."""
    features = PipelineFeatures(inner_dialogue=False, defense=False)
    assert features.is_baseline() is True
    assert features.disabled_labels() == []
