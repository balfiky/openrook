"""Tests for relationship-arc memory and digestion wiring."""

from __future__ import annotations

from core.memory.digestion import digest_session
from core.memory.long_term import LongTermMemory
from core.memory.relationship import RelationshipMemory
from core.memory.short_term import ShortTermMemory
from core.types import (
    EmotionalEvent,
    EventType,
    ModulatorState,
    OpenLoop,
    RelationshipEvent,
)


def _record_user_event(
    stm: ShortTermMemory,
    event_type: EventType,
    intensity: float,
    *,
    valence: float,
    metadata: dict | None = None,
) -> None:
    stm.record(
        EmotionalEvent(
            event_type=event_type,
            intensity=intensity,
            source="user",
            metadata=metadata or {"targets_assistant": True},
        ),
        ModulatorState(valence=valence),
    )


class TestEventValenceDefaultConsistency:
    """The spike-path and digestion-path _event_valence must agree.

    Round-5 review found pipeline/core.py defaulted ``targets_assistant`` to
    False while core/memory/digestion.py defaulted it to True, so the same
    event (one lacking the key) scored opposite trust deltas on the two
    paths. Both now default True (a 1:1 emotional event targets the
    assistant unless marked otherwise).
    """

    def _event_no_key(self) -> EmotionalEvent:
        return EmotionalEvent(
            event_type=EventType.NEGATIVE_FEEDBACK,
            intensity=0.6,
            source="user",
            metadata={},  # no 'targets_assistant'
        )

    def test_both_paths_default_targets_assistant_true(self):
        from core.memory.digestion import _event_valence as digest_valence
        from pipeline.core import CognitivePipeline

        ev = self._event_no_key()
        spike = CognitivePipeline._event_valence(ev)
        digested = digest_valence(ev)
        # Negative event, default targets_assistant=True → negative valence.
        assert spike == digested
        assert spike < 0

    def test_explicit_false_zeroes_both(self):
        from core.memory.digestion import _event_valence as digest_valence
        from pipeline.core import CognitivePipeline

        ev = self._event_no_key()
        ev.metadata["targets_assistant"] = False
        assert CognitivePipeline._event_valence(ev) == 0.0
        assert digest_valence(ev) == 0.0


class TestRelationshipMemory:
    def test_build_context_summarizes_open_loops_and_events(self):
        rel = RelationshipMemory()
        rel.record_event(
            RelationshipEvent(
                event_kind="rupture",
                source_person="alice",
                topic="deadline",
                summary="Rupture around deadline",
                valence=-0.7,
                intensity=0.7,
                confidence=0.8,
                related_key="deadline",
            )
        )
        rel.upsert_open_loop(
            OpenLoop(
                loop_kind="tension",
                source_person="alice",
                topic="deadline",
                description="unresolved tension about deadline",
                intensity=0.7,
                related_key="deadline",
            )
        )

        ctx = rel.build_context("alice", topic="deadline")
        assert ctx.open_loop_count == 1
        assert "Open loops:" in ctx.summary
        assert ctx.recent_events[0].event_kind == "rupture"
        rel.close()

    def test_resolve_matching_loop_marks_it_resolved(self):
        rel = RelationshipMemory()
        rel.upsert_open_loop(
            OpenLoop(
                loop_kind="tension",
                source_person="alice",
                topic="deadline",
                description="unresolved tension about deadline",
                intensity=0.6,
                related_key="deadline",
            )
        )

        resolved_id = rel.resolve_matching_loop(
            "alice",
            loop_kind="tension",
            topic="deadline",
            related_key="deadline",
        )
        assert resolved_id is not None
        assert rel.count_open_loops("alice") == 0
        rel.close()

    def test_multiple_open_loops_prioritizes_topic_relevant_loop(self):
        rel = RelationshipMemory()
        rel.upsert_open_loop(
            OpenLoop(
                loop_kind="tension",
                source_person="alice",
                topic="deadline",
                description="unresolved tension about deadline",
                intensity=0.8,
                related_key="deadline",
            )
        )
        rel.upsert_open_loop(
            OpenLoop(
                loop_kind="tension",
                source_person="alice",
                topic="tone",
                description="unresolved tension about tone",
                intensity=0.5,
                related_key="tone",
            )
        )

        ctx = rel.build_context("alice", topic="tone")

        assert ctx.open_loop_count == 2
        assert ctx.active_loops[0].topic == "tone"
        rel.close()


class TestRelationshipDigestion:
    def test_session_digestion_adds_nothing_to_relationship_memory_from_wording(self):
        """Session digestion used to find topics, commitments and their resolution by English
        phrases and stop-word lists. It no longer writes relationship memory at all: a turn
        records its arc from its committed decision and its reading."""
        stm = ShortTermMemory()
        ltm = LongTermMemory()
        rel = RelationshipMemory()
        _record_user_event(stm, EventType.CONFLICT, 0.8, valence=0.2)
        _record_user_event(stm, EventType.RESOLUTION, 0.6, valence=0.6,
                           metadata={"targets_assistant": True, "social_move": "apology"})

        result = digest_session(
            stm,
            ltm,
            source_person="alice",
            relationship_memory=rel,
            summarizer=lambda arc, events: ("Deadline discussion.", "tense to resolved", ["deadline"], []),
            conversation_history=[
                {"role": "user", "content": "I'm angry with you about the deadline."},
                {"role": "assistant", "content": "I will follow up on the deadline. We can revisit this."},
                {"role": "user", "content": "I'm sorry about the deadline. That's resolved, done now."},
                {"role": "assistant", "content": "I'll remember that."},
            ],
        )

        assert result.memories_written >= 1          # the session itself is still kept
        ctx = rel.build_context("alice", topic="deadline")
        assert ctx.open_loop_count == 0 and list(ctx.recent_events) == []
        assert rel.active_loops("alice") == []
        ltm.close()
        rel.close()

    def test_the_phrase_and_stop_word_helpers_are_gone(self):
        import core.memory.digestion as digestion

        for name in ("_default_summarizer", "_extract_topic_hint", "_derive_related_key", "_extract_commitment",
                     "_is_commitment_resolution", "_write_relationship_updates"):
            assert not hasattr(digestion, name), name
