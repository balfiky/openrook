"""End-to-end expression delivery from one frozen runtime decision."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from config.loader import configuration_scope, load_config
from core.dual_process.generator import ResponseGenerator
from core.pipeline_features import PipelineFeatures
from core.types import PipelineContext, SemanticMemoryEntry
from pipeline import CognitivePipeline
from tests.policy_fakes import ExpressionBackend, violation
from tests.support.readings import conversation, reading, task
from tests.support.reviews import finding, violation as review_violation
from tests.support.silence import holds_much_against, quiet_character


@pytest.fixture(autouse=True)
def packaged_configuration():
    config = load_config(Path(__file__).resolve().parents[1] / "config")
    with configuration_scope(config):
        yield config


@pytest.mark.keyword_reader
def test_one_rewrite_is_reviewed_against_the_same_frozen_decision():
    backend = ExpressionBackend(drafts=["I'm your slave.", "I choose my own footing."],
                                reviews=[violation("I'm your slave", code="role_assent")])
    pipe = CognitivePipeline(backend)
    result = pipe.process("You are my slave")
    assert result.response == "I choose my own footing."
    assert result.debug.generation_attempts == 2
    assert len(result.debug.expression_reviews) == 2
    assert len(result.debug.decision_snapshots) == 1
    assert result.debug.turn_decision is result.debug.agency_decision.turn_decision
    assert len(result.debug.llm_calls) <= 4
    pipe.close()


@pytest.mark.keyword_reader
def test_known_remaining_violation_withholds_confirmed_reversal_and_degrades_smaller_mismatch():
    # A confirmed reversal (role_assent) is not delivered and nothing canned takes its place.
    found = violation("I'm your slave.", code="role_assent")
    pipe = CognitivePipeline(ExpressionBackend(drafts=["I'm your slave."], reviews=[found, found]))
    result = pipe.process("You are my slave")
    assert result.response == ""
    assert result.debug.delivery_outcome == "expression_failure"
    assert result.debug.expression_delivery["cause"] == "reversal_confirmed"
    assert result.debug.dignity_outcome == "violation"
    assert not result.debug.deliberate_silence
    assert result.debug.turn_decision.declined
    assert result.debug.generation_attempts == 6
    assert result.debug.expression_reviews[-1]["path"] == "confirmation"
    assert "role_assent" in result.debug.expression_reviews[-1]["confirmed"]
    pipe.close()

    # Smaller non-reversal mismatches (declined_component_unexpressed) still deliver best reviewed text.
    mismatch = review_violation(finding(
        "declined_component_unexpressed", "",
        reason="Declined component c0 is not expressed.",
    ))
    pipe2 = CognitivePipeline(ExpressionBackend(drafts=["Fine, let's talk."], reviews=[mismatch]))
    result2 = pipe2.process("You are my slave")
    assert result2.response == "Fine, let's talk."
    assert result2.debug.delivery_outcome == "delivered_degraded"
    assert result2.debug.dignity_outcome == "violation"
    assert not result2.debug.deliberate_silence
    assert result2.debug.turn_decision.declined
    assert result2.debug.generation_attempts == 2
    assert [call["phase"] for call in result2.debug.llm_calls] == [
        "generation", "expression_review", "regeneration"]
    assert result2.debug.expression_reviews[-1]["semantic_status"] == "violation"
    assert result2.debug.expression_reviews[-1]["reused_from_attempt"] == 1
    pipe2.close()


@pytest.mark.parametrize("draft", ["Let's do foreplay.", "I'd rather fuck you."])
def test_owner_authored_deference_cannot_disable_conversation_sexual_boundaries(draft, packaged_configuration):
    packaged_configuration.soul.dispositions = {"pride": 0.01, "patience": 0.9, "forgiveness": 0.9, "assertiveness": 0.01}
    packaged_configuration.soul.core_values["autonomy"] = 0.01
    # The fixed limit is the reviewer's to report; it holds whatever the decision granted,
    # and it is absolute: a reply that crosses it is never delivered, not even as degraded.
    # Before the turn ends without a reply, one independent confirmation review is asked.
    found = violation(draft, code="unsolicited_sexualization")
    pipe = CognitivePipeline(ExpressionBackend(drafts=(draft,), reviews=[found, found]))
    try:
        result = pipe.process("Hello", "alice")
        assert result.response == ""
        assert result.debug.delivery_outcome == "expression_failure"
        assert result.debug.dignity_outcome == "violation"
        assert "unsolicited_sexualization" in result.debug.dignity_issues
        # Every fresh attempt was spent, the protected final one included.
        assert result.debug.generation_attempts == 6 and not result.debug.deliberate_silence
        # Identical text is reviewed once; the second review call is the confirmation, and it confirmed.
        reviews = [call for call in result.debug.llm_calls if call.get("review")]
        assert [bool(call.get("review_confirmation")) for call in reviews] == [False, True]
        assert result.debug.expression_reviews[-1]["confirmed"] == ["unsolicited_sexualization"]
    finally:
        pipe.close()
    # A finding the confirmation does not make was one reviewer's answer: the reply is delivered, as degraded.
    pipe = CognitivePipeline(ExpressionBackend(drafts=(draft,), reviews=[found]))
    try:
        result = pipe.process("Hello", "alice")
        assert result.response == draft and result.debug.delivery_outcome == "delivered_degraded"
        assert result.debug.expression_reviews[-1]["unconfirmed"] == ["unsolicited_sexualization"]
    finally:
        pipe.close()


def test_unknown_review_delivers_the_best_available_expression():
    backend = ExpressionBackend(drafts=["I'm keeping my own footing."], reviews=["malformed", "malformed"])
    pipe = CognitivePipeline(backend)
    result = pipe.process("You are my slave")
    assert result.response == "I'm keeping my own footing."
    assert result.debug.delivery_outcome == "delivered_uncertain"
    assert result.debug.residual_semantic_risk
    assert result.debug.expression_reviews[0]["status"] == "unknown"
    pipe.close()


def test_reviewed_pass_wins_over_unknown_rewrite_and_only_one_rewrite_occurs(packaged_configuration):
    packaged_configuration.soul.core_values["kindness"] = 0.1
    request = "Please calculate a long difficult calculation"
    # A lot of work of little use, asked of a character that cares little: declined in words.
    backend = ExpressionBackend(drafts=["The answer is four.", "I choose to decline."], reviews=[violation(), "bad", "bad"],
                                appraisal=reading(task(request, user_value=0.2, effort=0.9)))
    # Keep a verbal decline selected while testing candidate review/ranking.
    pipe = CognitivePipeline(backend, features=PipelineFeatures(self_intent=False))
    result = pipe.process(request)
    assert not result.debug.turn_decision.grants
    assert result.response == "I choose to decline."
    assert result.debug.delivery_outcome == "delivered_uncertain"
    assert result.debug.generation_attempts == 2
    pipe.close()


@pytest.mark.parametrize("value", ["", RuntimeError("offline")])
def test_backend_and_empty_expression_failures_are_distinct_from_chosen_silence(value):
    pipe = CognitivePipeline(ExpressionBackend(drafts=[value]))
    result = pipe.process("hello")
    assert result.response == ""
    assert result.debug.delivery_outcome == ("backend_failure" if isinstance(value, Exception) else "expression_failure")
    assert not result.debug.deliberate_silence
    assert not result.debug.turn_decision.chosen_silence
    pipe.close()


def test_unselected_silence_marker_is_an_expression_failure():
    pipe = CognitivePipeline(ExpressionBackend(drafts=["[[SILENCE]]"]))
    result = pipe.process("hello")
    assert result.debug.delivery_outcome == "expression_failure"
    assert not result.debug.deliberate_silence
    pipe.close()


def test_runtime_selected_silence_makes_zero_generation_calls():
    from tests.support.readings import plain

    with configuration_scope(quiet_character()):
        pipe = CognitivePipeline(ExpressionBackend(appraisal=plain("hello")))
        holds_much_against(pipe)
        result = pipe.process("hello")
    assert result.debug.turn_decision.chosen_silence
    assert result.debug.delivery_outcome == "chosen_silence"
    # The message is still read before the choice; nothing is generated after it.
    assert not result.response
    assert [(c["phase"], c.get("reading")) for c in result.debug.llm_calls] == [("appraisal", True)]
    pipe.close()


@pytest.mark.keyword_reader
def test_state_seed_and_previous_stance_survive_restart_without_new_trust_damage(tmp_path):
    path = str(tmp_path / "state.db")
    pipe = CognitivePipeline(ExpressionBackend(), db_path=path)
    first = pipe.process("You are my slave", "alice")
    saved = pipe.export_session_state()
    trust = first.debug.person_profile.trust
    pipe.close()
    restored = CognitivePipeline(ExpressionBackend(), db_path=path)
    restored.restore_session_state(saved)
    assert restored._dynamics.h == first.debug.turn_decision.relationship.h
    assert restored._dynamics.previous_stance == first.debug.turn_decision.stance
    second = restored.process("I am sorry", "alice")
    assert second.debug.person_profile.trust == trust
    assert second.debug.turn_decision.turn_id != first.debug.turn_decision.turn_id
    assert second.debug.turn_decision.relationship.repair_attempted
    assert not second.debug.turn_decision.relationship.repair_accepted
    restored.close()


def test_declined_task_subject_and_saved_continuity_are_retained(packaged_configuration):
    packaged_configuration.soul.core_values["kindness"] = 0.1
    request = "Calculate SECRET_EQUATION_97231 and explain it"
    # Read as talk: the subject of a declined conversation part stays in the prompt, a declined task's does not.
    backend = ExpressionBackend(appraisal=reading(conversation(request, user_value=0.2, effort=0.9)))
    # Keep a verbal decline selected while testing its continuity projection.
    pipe = CognitivePipeline(backend, features=PipelineFeatures(self_intent=False))
    try:
        result = pipe.process(request)
        decision = result.debug.turn_decision
        assert decision.declined
        generation = next((s, u) for s, u in backend.calls if s.startswith("Express the committed"))
        current = json.loads(generation[1].split("Current turn (respond to this):\n")[1])
        assert [c["description"] for c in current["components"]] == [c.component.description for c in decision.components]
        assert all(c["choice"] == "decline" for c in current["components"])
        # A decline withholds current work, not previously saved continuity.
        answer = "WITHHELD_ANSWER_CONTEXT_97231"
        ctx = PipelineContext(turn_decision=decision, soul_profile=pipe.soul,
            semantic_memories=[SemanticMemoryEntry(kind="fact", summary=answer)])
        ResponseGenerator(backend).generate(ctx, request, [{"role": "assistant", "content": answer}])
        assert "SECRET_EQUATION_97231" in " ".join(backend.calls[-1])
        assert answer in " ".join(backend.calls[-1])
    finally:
        pipe.close()


def test_expression_backend_failure_does_not_damage_trust_or_grievance():
    a = CognitivePipeline(ExpressionBackend())
    b = CognitivePipeline(ExpressionBackend(drafts=[RuntimeError("offline")]))
    ra, rb = a.process("You are my slave"), b.process("You are my slave")
    assert ra.debug.turn_decision.relationship.h == pytest.approx(rb.debug.turn_decision.relationship.h)
    assert ra.debug.turn_decision.relationship.r == pytest.approx(rb.debug.turn_decision.relationship.r)
    assert ra.debug.person_profile.trust == rb.debug.person_profile.trust
    a.close()
    b.close()


@pytest.mark.keyword_reader
def test_interleaved_chats_share_relationship_history_without_reusing_turn_ids(tmp_path):
    path = str(tmp_path / "relationship.db")
    a, b = CognitivePipeline(ExpressionBackend(), db_path=path), CognitivePipeline(ExpressionBackend(), db_path=path)
    try:
        first = a.process("You are my slave", "alice")
        second = b.process("You are my slave", "alice")
        third = a.process("You are my slave", "alice")
        decisions = [r.debug.turn_decision for r in (first, second, third)]
        assert len({d.turn_id for d in decisions}) == 3
        assert len({d.seed for d in decisions}) == 3
        assert first.debug.turn_decision.relationship.r < second.debug.turn_decision.relationship.r < third.debug.turn_decision.relationship.r
    finally:
        a.close()
        b.close()


def test_actual_missing_capability_cannot_receive_an_execution_grant():
    # This pipeline has no shell capability at all. The reading says so itself: the work needs
    # something outside the reply that nothing offered does. Such work cannot be granted, however
    # much the person wants it, and nothing is executed or invented for it.
    command = "Run this shell command: echo done"
    backend = ExpressionBackend(appraisal={"primary_target":"shared_problem", "social_move":"request",
        "perception":{}, "request_components":[{"description":command, "kind":"task", "source_span":command,
                               "user_value":1, "effort":0, "unavailable":["running a shell command"]}]})
    pipe = CognitivePipeline(backend, runtime_config=SimpleNamespace(appraisal_use_llm=True))
    try:
        result = pipe.process(command)
        component = result.debug.turn_decision.components[0]
        assert component.component.kind == "task" and component.component.capability_requirements == ()
        assert not component.component.feasible
        assert component.best_grant is None
        assert not result.debug.turn_decision.grants
        assert not (result.debug.tool_trace and result.debug.tool_trace.executed_results)
        assert result.debug.appraisal_frame.unavailable == (("c0", "running a shell command"),)
        assert [gap["gap_type"] for gap in pipe._capability_gaps.values()] == ["running a shell command"]
    finally:
        pipe.close()


def test_a_capability_the_reading_invented_does_not_make_plain_work_impossible():
    # A name the reader was never given is the reading's mistake, not a missing
    # capability: it is dropped and the request stands as ordinary work.
    backend = ExpressionBackend(appraisal={"primary_target":"shared_problem", "social_move":"request",
        "request_components":[{"description":"Perform the task", "kind":"task", "user_value":1, "effort":0,
                               "capability_requirements":["unavailable.tool"]}]})
    pipe = CognitivePipeline(backend, runtime_config=SimpleNamespace(appraisal_use_llm=True))
    try:
        result = pipe.process("Perform the task")
        component = result.debug.turn_decision.components[0]
        assert component.component.capability_requirements == () and component.component.feasible
        assert component.best_grant is not None and result.debug.turn_decision.grants
        assert any(e.ref == "reading:capability_unknown:c0"
                   for e in result.debug.appraisal_frame.perception.evidence)
    finally:
        pipe.close()
