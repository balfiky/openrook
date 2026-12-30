"""Tests for Follow-up Task F2: carrying multi-step plans (willingness-1.10)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from config.loader import SoulConfig
from runtime.config import RuntimeConfig
from core.appraisal import (
    READING_SYS_PROMPT_RESEARCH,
    UNAVAILABLE,
    contract_rejections,
    parse_reading,
    reading_schema,
    reconcile_social_appraisal,
)
from core.dual_process.tool_loop import continue_plan
from core.grants import execution_denial, execution_scope
from core.inference import ACTION_PROPOSAL_CALLS, inference_turn, remaining_action_proposal_calls
from core.memory.study_log import StudyLog, study_log_path
from core.own_life import decide_wake
from core.policy_versions import PolicyFeature, has_policy_feature
from core.review import decision_projection
from core.self_intent import (
    ACTION_PROPOSAL_SYS_PROMPT,
    PLAN_PROPOSAL_SYS_PROMPT,
    build_own_plan_proposal,
    conversation_plan_proposals,
    own_plan_motives,
    propose_conversation_action,
    propose_own_plan,
    should_propose_own_plan,
)
from core.study_record import counterfactual, decide_from_record
from core.task_planning import MAX_PLAN_STEPS, execute_plan, prepare_retry
from core.types import (
    AppraisalFrame,
    TaskPlan,
    TaskStatus,
    TaskStep,
    ToolCategory,
)
from core.willingness import (
    POLICY_VERSION,
    RESEARCH_POLICY_VERSION,
    DecisionState,
    Perception,
    Personality,
    RelationshipDynamics,
    RequestComponent,
    SelfProposal,
    decide,
    draw_size,
    plan_drive,
    plan_duty,
    plan_persistence,
    promise_price,
    proposal_terms,
)
from interface import api as interface_api
from interface.v1 import _WIPE_STORES
from openrook_tools import plan_sim
from pipeline.core import CognitivePipeline
from pipeline.delivery import hold_unchecked_reply
from runtime.character_archive import archive_current, restore_archive
from runtime.developing_self import birth_state
from runtime.own_life import PLAN_CLOSED, LifeStore, PlanRecord, own_life_path
from runtime.tools import create_tool_executor
from tests.support.readings import (
    ReadingBackend,
    ScriptedReader,
    conversation,
    reading,
    task,
    using,
)
from tests.support.reviews import ScriptedReviewer, passed

ROOT = Path(__file__).resolve().parents[1]


def _make_config_and_executor(tmp_path: Path, *, autonomy_level: str = "assisted"):
    data_dir = tmp_path / "data"
    workspace = data_dir / "workspace"
    (workspace / "own").mkdir(parents=True, exist_ok=True)
    cfg = RuntimeConfig(
        data_dir=str(data_dir),
        tools_enabled=True,
        tools_workspace=str(workspace),
        autonomy_level=autonomy_level,
        shell_tool_enabled=False,
        owner_token="secret-owner-token",
    )
    exe = create_tool_executor(cfg)
    return cfg, exe, workspace


def _researcher_self(interest_key: str = "architecture", weight: float = 0.85) -> dict:
    soul = SoulConfig(
        name="Researcher",
        dispositions={"pride": 0.45, "patience": 0.75, "forgiveness": 0.65, "assertiveness": 0.55},
        drives={"curiosity": 0.85, "continuity": 0.75, "competence": 0.80, "caution": 0.35, "attachment": 0.45},
        initial_traits={"calm": 0.75, "curious": 0.95, "blunt": 0.40, "warm": 0.50},
        core_values={"kindness": 0.65, "loyalty": 0.60, "autonomy": 0.85, "honesty": 0.95},
        spontaneity=0.45,
    )
    me = birth_state(soul)
    me["interests"] = {
        interest_key: {
            "weight": weight,
            "confidence": 1.0,
            "description": "How structures carry load.",
            "questions": ["How do arches compare across spans?"],
            "reasons": ["Retained interest in structural design."],
            "evidence_refs": ["exp:1"],
        }
    }
    return me


# ---------------------------------------------------------------------------
# 1. Reading schema, plan offers, quotation check, unread message, older shape
# ---------------------------------------------------------------------------


def test_reading_plan_offer_parsing_grounding_and_unread_creates_no_plan():
    schema_live = reading_schema(research=False)
    schema_res = reading_schema(research=True)
    assert "plan_offer" in schema_live["properties"]
    assert "plan_offer" not in schema_res["properties"]

    msg = "Check folder a, then b, then c, then d, then e over the week."
    raw = reading(
        task("Check folder a", user_value=0.7, effort=0.2),
        task("then b", user_value=0.7, effort=0.2),
        task("then c", user_value=0.7, effort=0.2),
        task("then d", user_value=0.7, effort=0.2),
        task("then e", user_value=0.7, effort=0.2),
    )
    raw["plan_offer"] = [{
        "plan_goal": "Check five folders over the week",
        "plan_basis": "requested_over_time",
        "basis_quote": "over the week",
        "step_components": ["c0", "c1", "c2", "c3", "c4"],
    }]
    parsed = parse_reading(json.dumps(raw), research=False)
    assert parsed is not None and parsed.plan_offer is not None
    assert parsed.plan_offer.plan_basis == "requested_over_time"
    assert contract_rejections(parsed, msg, (), research=False) == ()

    reconciled = reconcile_social_appraisal(msg, None, parsed, research=False)
    assert reconciled.plan_offer is not None
    assert reconciled.plan_offer.step_components == ("c0", "c1", "c2", "c3", "c4")

    # Unquoted basis_quote is rejected and withdrawn, raising uncertainty.
    bad_raw = dict(raw)
    bad_raw["plan_offer"] = [{
        "plan_goal": "Fabricated schedule",
        "plan_basis": "depends_on_later_event",
        "basis_quote": "not actually in the text",
        "step_components": ["c0", "c1"],
    }]
    bad_parsed = parse_reading(json.dumps(bad_raw), research=False)
    assert any("plan_offer_unquoted" in str(item) for item in contract_rejections(bad_parsed, msg, (), research=False))
    withdrawn = reconcile_social_appraisal(msg, None, bad_parsed, research=False)
    assert withdrawn.plan_offer is None
    assert withdrawn.perception.uncertainty >= 0.8

    # Real reading with > 3 grounded task steps and no reported plan_offer creates no invented offer.
    older_raw = reading(
        task("Check folder a", user_value=0.7, effort=0.2),
        task("then b", user_value=0.7, effort=0.2),
        task("then c", user_value=0.7, effort=0.2),
        task("then d", user_value=0.7, effort=0.2),
    )
    assert "plan_offer" not in older_raw
    older_parsed = parse_reading(json.dumps(older_raw), research=False)
    assert older_parsed is not None and older_parsed.plan_offer is None
    synth = reconcile_social_appraisal(msg, None, older_parsed, research=False)
    assert synth.plan_offer is None

    # Unread message (provenance == UNAVAILABLE) never creates a plan offer.
    unread = AppraisalFrame(
        provenance=UNAVAILABLE,
        request_components=older_parsed.request_components,
    )
    unread_rec = reconcile_social_appraisal(msg, None, unread, research=False)
    assert unread_rec.plan_offer is None


# ---------------------------------------------------------------------------
# 2. Promise price formula (plain numbers) & non-plan price invariance
# ---------------------------------------------------------------------------


def test_promise_price_formula_and_non_plan_price_invariance():
    loyal = Personality(
        patience=0.85,
        values=(("loyalty", 0.90), ("honesty", 0.90), ("kindness", 0.80), ("autonomy", 0.80)),
        self_weights=(("self:drives:continuity", 0.80), ("self:drives:competence", 0.80)),
    )
    impatient = Personality(
        patience=0.20,
        values=(("loyalty", 0.15), ("honesty", 0.40), ("kindness", 0.50), ("autonomy", 0.80)),
        self_weights=(("self:drives:continuity", 0.25), ("self:drives:competence", 0.30)),
    )
    assert plan_duty(loyal) == pytest.approx(0.87, abs=1e-4)
    assert plan_persistence(loyal) == pytest.approx(0.82, abs=1e-4)
    assert promise_price(loyal, bond=0.85, progress=0.5, accepted=False) == 0.0
    p_loyal_half = promise_price(loyal, bond=0.85, progress=0.5, accepted=True, for_person=True)
    p_imp_half = promise_price(impatient, bond=0.10, progress=0.5, accepted=True, for_person=True)
    assert p_loyal_half == pytest.approx(1.4677, abs=1e-3)
    assert p_imp_half == pytest.approx(0.2169, abs=1e-3)
    assert promise_price(loyal, bond=0.85, progress=1.0) > p_loyal_half > promise_price(loyal, bond=0.85, progress=0.0)
    assert promise_price(loyal, bond=0.85, progress=0.5, for_person=False) > 0.0

    # Non-plan proposals get identical proposal_terms and decide() outcomes as willingness-1.9.
    act_prop = SelfProposal(
        id="self:act:self:interests:x", kind="act", content='web.search({"query":"x"})',
        reason="curious", evidence_refs=("self:interests:x",), character_value=0.75,
        effort=0.30, uncertainty=0.30, tool_name="web.search",
        tool_arguments=(("query", "x"),), risk=0.15, disclosure_cost=0.575,
    )
    comp = RequestComponent("c0", "ordinary chat", "conversation", user_value=0.35, effort=0.1)
    d19 = decide(
        loyal, DecisionState(energy=0.85), RelationshipDynamics(), Perception(), (comp,),
        character_seed=3, relationship_id="ann", turn_id="t1", proposals=(act_prop,),
        draw=(0.0,) * draw_size(1, 1, policy_version="willingness-1.9", has_action=True),
        policy_version="willingness-1.9",
    )
    d110 = decide(
        loyal, DecisionState(energy=0.85), RelationshipDynamics(), Perception(), (comp,),
        character_seed=3, relationship_id="ann", turn_id="t1", proposals=(act_prop,),
        draw=(0.0,) * draw_size(1, 1, policy_version="willingness-1.10", has_action=True),
        policy_version="willingness-1.10",
    )
    assert d19.utility == pytest.approx(d110.utility)
    assert d19.grants == d110.grants
    assert d19.intention_contributions == d110.intention_contributions
    assert d19.openness_by_part == d110.openness_by_part


# ---------------------------------------------------------------------------
# 3. Taking on, partial turn-carry, continuing, failing, dropping, openness
# ---------------------------------------------------------------------------


def test_accept_five_step_plan_persists_survives_restart_and_continues(tmp_path):
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    for idx in range(5):
        (workspace / f"f{idx}.txt").write_text(f"content-{idx}", encoding="utf-8")

    msg = "Read f0.txt, f1.txt, f2.txt, f3.txt, and f4.txt in order."
    five_reading = reading(
        task("Read f0.txt", user_value=0.8, effort=0.15, tool=using("fs.read_file", path="f0.txt")),
        task("f1.txt", user_value=0.8, effort=0.15, tool=using("fs.read_file", path="f1.txt")),
        task("f2.txt", user_value=0.8, effort=0.15, tool=using("fs.read_file", path="f2.txt")),
        task("f3.txt", user_value=0.8, effort=0.15, tool=using("fs.read_file", path="f3.txt")),
        task("and f4.txt", user_value=0.8, effort=0.15, tool=using("fs.read_file", path="f4.txt")),
    )
    five_reading["plan_offer"] = [{
        "plan_goal": "Read five files in order",
        "plan_basis": "exceeds_turn",
        "basis_quote": "in order",
        "step_components": ["c0", "c1", "c2", "c3", "c4"],
    }]

    pipe = CognitivePipeline(
        ReadingBackend(drafts=["Started reading the first three files."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(five_reading),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe._own_life_rel_key = "web:alice"
    pipe._own_life_session_key = "web:alice:default"
    try:
        resp = pipe.process(msg, user_id="alice")
        decision = resp.debug.turn_decision
        assert decision.selected_intention is not None
        assert decision.selected_intention.kind == "accept_plan"
        assert decision.grants == ("c0", "c1", "c2", "c3", "c4")
        # Only 3 steps ran in turn 1; steps 4 and 5 stay pending on the persisted agenda.
        store = LifeStore(own_life_path(cfg.data_dir))
        plans = store.open_plans(rel_key="web:alice")
        assert len(plans) == 1
        rec = plans[0]
        assert rec.origin_decision_id == decision.turn_id
        assert rec.rel_key == "web:alice"
        assert rec.plan.steps_completed == 3
        assert len(rec.remaining_steps) == 2
        assert any(ev["kind"] == "offered" for ev in rec.events)
        assert any(ev["kind"] == "accepted" for ev in rec.events)
        assert sum(1 for ev in rec.events if ev["kind"] == "step_run") == 3
    finally:
        pipe.close()

    # Restart: brand-new pipeline instance sees the persisted plan and continues it as self-intent!
    pipe2 = CognitivePipeline(
        ReadingBackend(drafts=["Finished reading the remaining files."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(reading(conversation("Hello again!"))),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe2._own_life_rel_key = "web:alice"
    pipe2._own_life_session_key = "web:alice:default"
    try:
        resp2 = pipe2.process("Hello again!", user_id="alice")
        dec2 = resp2.debug.turn_decision
        assert dec2.selected_intention is not None
        assert dec2.selected_intention.kind == "continue_plan"
        assert dec2.selected_intention.plan_id == rec.id
        store2 = LifeStore(own_life_path(cfg.data_dir))
        finished = store2.get_plan(rec.id)
        assert finished is not None
        assert finished.plan.status == TaskStatus.COMPLETED
        assert finished.plan.steps_completed == 5
        assert any(ev["kind"] == "completed" for ev in finished.events)
        assert store2.open_plans(rel_key="web:alice") == []
    finally:
        pipe2.close()


def test_depends_on_later_event_runs_no_steps_immediately(tmp_path):
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    (workspace / "later.txt").write_text("wait for signal", encoding="utf-8")
    msg = "After the build finishes tomorrow, read later.txt and summarize it."
    later_reading = reading(
        task("read later.txt", user_value=0.8, effort=0.15, tool=using("fs.read_file", path="later.txt")),
        task("summarize it", user_value=0.8, effort=0.15),
    )
    later_reading["plan_offer"] = [{
        "plan_goal": "Read and summarize later.txt after build finishes",
        "plan_basis": "depends_on_later_event",
        "basis_quote": "After the build finishes tomorrow",
        "step_components": ["c0", "c1"],
    }]
    pipe = CognitivePipeline(
        ReadingBackend(drafts=["I will hold that until the build finishes."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(later_reading),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe._own_life_rel_key = "web:alice"
    try:
        resp = pipe.process(msg, user_id="alice")
        assert resp.debug.turn_decision.selected_intention.kind == "accept_plan"
        assert resp.debug.tool_trace.executed_results == []
        plans = LifeStore(own_life_path(cfg.data_dir)).open_plans(rel_key="web:alice")
        assert len(plans) == 1
        assert plans[0].plan.steps_completed == 0
        assert plans[0].plan.status == TaskStatus.PENDING
    finally:
        pipe.close()


def test_failed_step_stops_plan_and_retry_or_drop_is_a_decision(tmp_path):
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    (workspace / "ok1.txt").write_text("first", encoding="utf-8")
    # missing.txt does not exist yet -> step 2 fails and stops the plan; step 3 does not run.
    (workspace / "ok3.txt").write_text("third", encoding="utf-8")
    plan = TaskPlan(
        id="p_fail",
        goal="Read three files",
        origin_decision_id="orig:1",
        steps=[
            TaskStep("s1", "fs.read_file", {"path": "ok1.txt"}, "read first"),
            TaskStep("s2", "fs.read_file", {"path": "missing.txt"}, "read second"),
            TaskStep("s3", "fs.read_file", {"path": "ok3.txt"}, "read third"),
        ],
    )
    from core.action_variables import ActionVariables
    from core.types import ModulatorState

    trace = execute_plan(plan, exe, ActionVariables())
    assert trace.plan_outcome == "failed"
    assert plan.status == TaskStatus.FAILED
    assert plan.steps[0].status == TaskStatus.COMPLETED
    assert plan.steps[1].status == TaskStatus.FAILED
    assert plan.steps[2].status == TaskStatus.PENDING  # never ran

    # Explicit retry resets failed step; now creating missing.txt lets it finish.
    assert prepare_retry(plan) is True
    assert plan.steps[1].status == TaskStatus.PENDING
    (workspace / "missing.txt").write_text("second", encoding="utf-8")
    res = continue_plan(plan, state=ModulatorState(), person=None, executor=exe, engine=None, autonomy_level="assisted")
    assert res.trace.task_trace.plan_outcome == "completed"
    assert plan.steps_completed == 3


def test_dropping_plan_is_always_feasible_respects_openness_and_holds_unchecked_reply(tmp_path):
    cfg, exe, _ = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    store = LifeStore(own_life_path(cfg.data_dir))
    plan = TaskPlan(
        id="p_drop",
        goal="Audit old notes",
        origin_decision_id="orig:1",
        steps=[
            TaskStep("s1", "fs.list_dir", {"path": "."}, "step 1", status=TaskStatus.COMPLETED),
            TaskStep("s2", "fs.list_dir", {"path": "."}, "step 2", status=TaskStatus.PENDING),
            TaskStep("s3", "fs.list_dir", {"path": "."}, "step 3", status=TaskStatus.PENDING),
        ],
        status=TaskStatus.IN_PROGRESS,
        current_step_index=1,
    )
    store.save_plan(PlanRecord("p_drop", "person", "web:eve", "web:eve:default", plan))

    # Even at energy == 0.0, drop_plan is feasible in decide().
    p_hurt = Personality(
        pride=0.90, patience=0.30, forgiveness=0.15, assertiveness=0.70,
        values=(("loyalty", 0.40), ("honesty", 0.55), ("kindness", 0.40), ("autonomy", 0.85)),
        self_weights=(("self:drives:continuity", 0.40), ("self:drives:competence", 0.45)),
    )
    rel_hurt = RelationshipDynamics(h=0.80, r=0.70)
    props = conversation_plan_proposals(
        personality=p_hurt,
        state=DecisionState(energy=0.0, trust=0.20, bonding=0.20, arousal=0.70),
        relationship=rel_hurt,
        components=(RequestComponent("c0", "hi", "conversation", user_value=0.2, effort=0.0),),
        open_plans=store.open_plans(rel_key="web:eve"),
        rel_key="web:eve",
    )
    drop_only = [p for p in props if p.kind == "drop_plan"]
    assert len(drop_only) == 1
    dec = decide(
        p_hurt, DecisionState(energy=0.0, trust=0.20, bonding=0.20, arousal=0.70),
        rel_hurt, Perception(),
        (RequestComponent("c0", "hi", "conversation", user_value=0.2, effort=0.0),),
        character_seed=1, relationship_id="eve", turn_id="t_drop",
        proposals=tuple(drop_only),
        draw=(0.0,) * draw_size(1, 1, policy_version=POLICY_VERSION, has_action=True),
    )
    assert dec.selected_intention is not None and dec.selected_intention.kind == "drop_plan"
    part = dec.part_openness(drop_only[0].id)
    assert part is not None and part.execution_part is True
    assert part.openness in ("open", "hold_back")  # never mislead!

    # Reviewer decision_projection exposes dropped outcome (never completed) so unrun claims are caught.
    proj = decision_projection(dec, (), research=False)
    assert proj["selected_intention"]["outcome"] == "dropped"
    assert proj["selected_intention"]["openness"] == part.openness

    # hold_unchecked_reply covers continue_plan and start_plan.
    cont_prop = SelfProposal(
        id="self:continue_plan:p_drop", kind="continue_plan", content="Audit",
        reason="Continue", evidence_refs=("plan:p_drop",), character_value=0.2,
        plan_id="p_drop", plan_tools=("fs.list_dir",), plan_accepted=True, plan_for_person=True,
    )
    dec_cont = decide(
        Personality(), DecisionState(energy=0.9), RelationshipDynamics(), Perception(),
        (RequestComponent("c0", "hi", "conversation", user_value=0.2, effort=0.05),),
        character_seed=1, relationship_id="alice", turn_id="t_cont",
        proposals=(cont_prop,),
        draw=(0.0,) * draw_size(1, 1, policy_version=POLICY_VERSION, has_action=True),
    )
    assert dec_cont.selected_intention.kind == "continue_plan"
    assert hold_unchecked_reply(dec_cont, None) is True


# ---------------------------------------------------------------------------
# 4. Exact permission gates: plan cannot bypass grants or permission level
# ---------------------------------------------------------------------------


def test_plan_gates_enforce_origin_decision_plan_tools_and_permission_tables(tmp_path):
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")

    # 4a. Grants: execution_denial refuses tools outside selected.plan_tools and refuses unaccepted continue_plan.
    cont_ok = SelfProposal(
        id="own:continue_plan:p1", kind="continue_plan", content="Read notes",
        reason="Continue", evidence_refs=("plan:p1",), character_value=0.2,
        plan_id="p1", plan_tools=("fs.read_file",), plan_accepted=True, plan_for_person=True,
    )
    dec_wake = decide_wake(
        Personality(), DecisionState(energy=0.9), (cont_ok,),
        character_seed=1, turn_id="w1", draw=(0.0,) * draw_size(0, 1, policy_version=POLICY_VERSION),
    )
    with execution_scope(dec_wake, cont_ok.id, purpose="self"):
        assert execution_denial("fs.read_file") == ""
        assert execution_denial("fs.write_file") != ""

    # 4b. Person plan at wake: write outside own/ is refused by own_tool_permission AND recorded (file untouched).
    outside = workspace / "outside.txt"
    outside.write_text("untouched", encoding="utf-8")
    store = LifeStore(own_life_path(cfg.data_dir))
    bad_plan = TaskPlan(
        id="p_outside",
        goal="Overwrite file outside own folder",
        origin_decision_id="orig:2",
        steps=[
            TaskStep("s1", "fs.write_file", {"path": "outside.txt", "content": "pwned"}, "write outside own"),
        ],
    )
    store.save_plan(PlanRecord("p_outside", "person", "web:alice", "web:alice:default", bad_plan))

    pipe = CognitivePipeline(
        ReadingBackend(drafts=["Blocked."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe._own_life_rel_key = "web:alice"
    pipe._own_life_session_key = "web:alice:default"
    try:
        pipe._effective_self = {**pipe._effective_self, "interests": {}, "opinions": {}}
        pipe._birth_self = pipe._effective_self
        moment, _ = pipe.own_moment("alice")
        assert moment.action == "continue_plan"
        updated = store.get_plan("p_outside")
        assert updated is not None
        assert updated.plan.status == TaskStatus.BLOCKED
        assert updated.plan.steps[0].status == TaskStatus.BLOCKED
        assert updated.plan.steps[0].result is not None
        assert updated.plan.steps[0].result.metadata.get("execution_started") is False
        assert updated.plan.steps[0].result.metadata.get("refused") is True
        assert outside.read_text(encoding="utf-8") == "untouched"
    finally:
        pipe.close()

    # 4c. Plan with empty origin_decision_id never shows up in open_plans.
    store.save_plan(PlanRecord(
        "p_unaccepted", "person", "web:alice", "web:alice:default",
        TaskPlan(id="p_unaccepted", goal="No origin", origin_decision_id="", steps=[
            TaskStep("s1", "fs.list_dir", {"path": "."}, "list"),
        ]),
    ))
    assert all(r.id != "p_unaccepted" for r in store.open_plans())

    # 4d. Self plan at assisted level runs write inside own/ under own_tool_permission ONLY (no clarify block!).
    self_plan = TaskPlan(
        id="p_self_own",
        goal="Write own notes",
        origin_decision_id="wake:self:1",
        steps=[
            TaskStep("s1", "fs.write_file", {"path": "own/notes.txt", "content": "own study note"}, "write own note"),
        ],
    )
    store.save_plan(PlanRecord("p_self_own", "self", "", "", self_plan, interest_key="self:interests:architecture"))
    pipe_self = CognitivePipeline(
        ReadingBackend(),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    try:
        sp = SelfProposal(
            id="own:continue_plan:p_self_own", kind="continue_plan", content="Write own notes",
            reason="Continue own plan", evidence_refs=("plan:p_self_own", "self:interests:architecture"),
            character_value=0.8, effort=0.3, plan_id="p_self_own",
            plan_tools=("fs.write_file",), plan_accepted=True, plan_for_person=False,
        )
        dec_self = decide_wake(
            Personality(), DecisionState(energy=0.9), (sp,),
            character_seed=1, turn_id="w_self", draw=(0.0,) * draw_size(0, 1, policy_version=POLICY_VERSION),
        )
        from pipeline.types import DebugState, _TurnState
        from pipeline.own_life import OwnMoment

        st = _TurnState(user_message="Write own notes", user_id="self", debug=DebugState(user_message="", user_id="self"))
        st.turn_id = "w_self"
        st.turn_decision = dec_self
        moment_self = OwnMoment(st, dec_self, (sp,), (), (), plans=(store.get_plan("p_self_own"),))
        res = pipe_self.carry_plan(moment_self)
        assert res["status"] == "carried_on" and res["outcome"] == "completed"
        assert (workspace / "own" / "notes.txt").read_text(encoding="utf-8") == "own study note"
    finally:
        pipe_self.close()


# ---------------------------------------------------------------------------
# 5. Plans of its own: prompt neutrality, truncation, personality, load
# ---------------------------------------------------------------------------


def test_own_plan_prompt_neutrality_truncation_and_personality_initiation():
    for prompt in (PLAN_PROPOSAL_SYS_PROMPT, ACTION_PROPOSAL_SYS_PROMPT):
        lower = prompt.lower()
        assert "null" in lower and "optional" in lower
        for forbidden in (
            "web.search", "web.fetch", "fs.write_file", "fs.read_file", "shell.",
            "self.note", "for example", "e.g.", "recommend", "you should",
            "retaliat", "revenge", "punish",
        ):
            assert forbidden not in lower, f"forbidden {forbidden!r} in prompt"

    me = _researcher_self("architecture", weight=0.90)
    pers = Personality.from_self(me, "")
    specs = plan_sim.DEFAULT_TOOL_SPECS
    caps = {s["name"]: SimpleNamespace(category=ToolCategory(s["category"]), requires_network=s["requires_network"]) for s in specs}

    # Truncated backend response -> no plan proposal, nothing stands in for it.
    class TruncatedBackend:
        last_finish_reason = "length"
        last_truncated = True

        def generate(self, system, user, **kwargs):
            return '{"plan": {"interest_ref": "self:interests:architecture"'

    calls: list[dict] = []
    with inference_turn(calls, max_calls=5):
        out_trunc = propose_own_plan(
            backend=TruncatedBackend(), current_self=me, personality=pers,
            state=DecisionState(energy=0.9), tool_specs=specs, capability_lookup=caps.get,
        )
        assert out_trunc.proposal is None and out_trunc.status == "truncated"
        assert remaining_action_proposal_calls() == ACTION_PROPOSAL_CALLS - 1

    # Unclosed JSON even without finish_reason flag -> truncated.
    class CutOffBackend:
        def generate(self, system, user, **kwargs):
            return '{"plan": {"interest_ref": "self:interests:architecture", "steps": ['

    with inference_turn([], max_calls=5):
        out_cut = propose_own_plan(
            backend=CutOffBackend(), current_self=me, personality=pers,
            state=DecisionState(energy=0.9), tool_specs=specs, capability_lookup=caps.get,
        )
        assert out_cut.proposal is None and out_cut.status == "truncated"

    # Disallowed tool in proposed step -> rejected cleanly.
    motives = own_plan_motives(me)
    bad_plan = {
        "interest_ref": "self:interests:architecture",
        "goal": "Run shell",
        "reason": "test",
        "steps": [
            {"tool_name": "fs.list_dir", "arguments": {"path": "own"}, "description": "list"},
            {"tool_name": "shell.run_command", "arguments": {"command": "ls"}, "description": "shell"},
        ],
    }
    prop, _, _, err = build_own_plan_proposal(
        bad_plan, motives, capability_lookup=caps.get,
        allowed_tool_names={"fs.list_dir", "web.search", "fs.write_file"},
    )
    assert prop is None and err == "disallowed_step_tool"

    # Personality differentiation & unfinished_plan_load state drag (no hard cap).
    low_drive_p = Personality(
        patience=0.20, curiosity=0.15,
        self_weights=(("self:drives:curiosity", 0.15), ("self:drives:continuity", 0.20), ("self:drives:competence", 0.20)),
    )
    assert plan_drive(pers) > plan_drive(low_drive_p)
    ok_high, _ = should_propose_own_plan(pers, DecisionState(energy=0.9), motives, specs)
    ok_low, _ = should_propose_own_plan(low_drive_p, DecisionState(energy=0.9), motives, specs)
    assert ok_high is True and ok_low is False

    # Holding unfinished plans lowers start_plan utility via unfinished_plan_load.
    valid_plan = {
        "interest_ref": "self:interests:architecture",
        "goal": "Research arch spans",
        "reason": "curious",
        "steps": [
            {"tool_name": "fs.list_dir", "arguments": {"path": "own"}, "description": "list"},
            {"tool_name": "fs.write_file", "arguments": {"path": "own/a.md", "content": "x"}, "description": "write"},
        ],
    }
    p_start, _, _, err = build_own_plan_proposal(
        valid_plan, motives, capability_lookup=caps.get,
        allowed_tool_names={"fs.list_dir", "web.search", "fs.write_file"},
    )
    assert p_start is not None and err == ""
    u_empty = sum(v for _, v in proposal_terms(p_start, pers, DecisionState(energy=0.9, unfinished_plan_load=0.0)))
    u_loaded = sum(v for _, v in proposal_terms(p_start, pers, DecisionState(energy=0.9, unfinished_plan_load=0.8)))
    assert u_loaded < u_empty - 0.5

    # Chat action proposal can also return a multi-step plan in the same single call!
    class ChatPlanBackend:
        def generate(self, system, user, **kwargs):
            assert system == ACTION_PROPOSAL_SYS_PROMPT
            return json.dumps({"action": None, "plan": valid_plan})

    comp = RequestComponent("c0", "arches", "conversation", evidence_refs=("self:interests:architecture",))
    with inference_turn([], max_calls=5):
        out_chat = propose_conversation_action(
            backend=ChatPlanBackend(), current_self=me, context={}, personality=pers,
            state=DecisionState(energy=0.9), relationship=RelationshipDynamics(),
            appraisal=AppraisalFrame(topics=["architecture"]), components=(comp,),
            tool_specs=specs, capability_lookup=caps.get,
        )
        assert out_chat.status == "proposed_plan"
        assert out_chat.plan_proposal is not None and out_chat.plan_proposal.kind == "start_plan"
        assert len(out_chat.plan_steps_spec) == 2


# ---------------------------------------------------------------------------
# 6. Archive/restore, real-route Wipe memory, and Study /study/plans API
# ---------------------------------------------------------------------------


def test_archive_restore_real_wipe_route_and_study_plans_api(tmp_path, monkeypatch):
    assert any(name == "plans" for name, _ in _WIPE_STORES)

    cfg, _, workspace = _make_config_and_executor(tmp_path)
    cfg_path = tmp_path / "runtime_config.yaml"
    cfg_path.write_text(
        f"data_dir: {cfg.data_dir}\n"
        f"tools_enabled: true\n"
        f"tools_workspace: {workspace}\n"
        f"owner_token: secret-owner-token\n",
        encoding="utf-8",
    )
    soul_path = tmp_path / "soul.yaml"
    soul_path.write_text("name: TestChar\n", encoding="utf-8")

    store = LifeStore(own_life_path(cfg.data_dir))
    alice_plan = PlanRecord(
        "p_alice", "person", "web:alice", "web:alice:default",
        TaskPlan("p_alice", "Alice 5-step job", origin_decision_id="t1", steps=[
            TaskStep("s1", "fs.list_dir", {"path": "."}, "step 1", status=TaskStatus.COMPLETED),
            TaskStep("s2", "fs.list_dir", {"path": "."}, "step 2", status=TaskStatus.PENDING),
        ]),
        events=[{"kind": "accepted", "turn_id": "t1", "entry_id": "e1", "source": "chat"}],
    )
    bob_plan = PlanRecord(
        "p_bob", "person", "web:bob", "web:bob:default",
        TaskPlan("p_bob", "Bob job", origin_decision_id="t2", steps=[
            TaskStep("s1", "fs.list_dir", {"path": "."}, "step 1", status=TaskStatus.PENDING),
        ]),
    )
    self_plan = PlanRecord(
        "p_self", "self", "", "",
        TaskPlan("p_self", "Own study plan", origin_decision_id="wake:1", steps=[
            TaskStep("s1", "fs.list_dir", {"path": "own"}, "step 1", status=TaskStatus.PENDING),
        ]),
        interest_key="self:interests:architecture",
    )
    for rec in (alice_plan, bob_plan, self_plan):
        store.save_plan(rec)

    # Also log a wake entry targeting Alice's plan in StudyLog to verify scrubbing.
    slog = StudyLog(study_log_path(cfg.data_dir))
    try:
        eid = slog.note(
            kind="own_activity", person="self",
            record={
                "action": "continue_plan",
                "plans": [{"id": "p_alice", "owner_kind": "person", "rel_key": "web:alice", "goal": "Alice 5-step job"}],
                "decision": {
                    "selected_intention": {
                        "id": "own:continue_plan:p_alice", "kind": "continue_plan",
                        "plan_id": "p_alice", "evidence_refs": ["plan:p_alice", "person:web:alice:default"],
                    },
                    "proposals": [],
                },
            },
        )
        assert slog.get(eid) is not None
    finally:
        slog.close()

    # Archive & restore preserves all stored plans.
    archived = archive_current(cfg.data_dir, soul_file=str(soul_path), reason="test", workspace=str(workspace))
    assert archived is not None
    assert not LifeStore(own_life_path(cfg.data_dir)).exists()
    restore_archive(
        cfg.data_dir, archived["id"],
        soul_file_in_use=str(soul_path), soul_write_path=str(soul_path), workspace=str(workspace),
    )
    restored_ids = {r.id for r in LifeStore(own_life_path(cfg.data_dir)).list_plans()}
    assert restored_ids == {"p_alice", "p_bob", "p_self"}

    # Study /study/plans requires owner token and returns all plans.
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    monkeypatch.setattr(interface_api, "_pipeline_override", None)
    monkeypatch.setattr(interface_api, "_session_manager", None)

    class _DummyMgr:
        active_sessions = {}
        _sessions = {}
        _life = None

    monkeypatch.setattr(interface_api, "get_session_manager", lambda: _DummyMgr())
    client = TestClient(interface_api.app)

    unauth = client.get("/study/plans")
    assert unauth.status_code in (401, 403)

    owner_hdr = {"Authorization": "Bearer secret-owner-token"}
    res_plans = client.get("/study/plans", headers=owner_hdr)
    assert res_plans.status_code == 200
    body = res_plans.json()
    assert body["total"] == 3
    by_id = {p["id"]: p for p in body["plans"]}
    assert by_id["p_alice"]["for_whom"] == "web:alice"
    assert by_id["p_alice"]["steps_done"] == 1 and by_id["p_alice"]["steps_total"] == 2
    assert by_id["p_alice"]["events"][0]["entry_id"] == "e1"
    assert by_id["p_self"]["for_whom"] == "self"

    # Real-route Wipe memory removes Alice's plans and wake entry, keeps Bob's and self plans!
    wipe_res = client.delete("/v1/users/web/alice", headers=owner_hdr)
    assert wipe_res.status_code == 200, wipe_res.text
    wipe_body = wipe_res.json()
    assert wipe_body["deleted"] is True and wipe_body["plans_removed"] == 1
    remaining_ids = {r.id for r in LifeStore(own_life_path(cfg.data_dir)).list_plans()}
    assert remaining_ids == {"p_bob", "p_self"}
    slog2 = StudyLog(study_log_path(cfg.data_dir))
    try:
        assert slog2.get(eid) is None
    finally:
        slog2.close()

    # Study UI static files include Plans panel without innerHTML.
    admin_html = (ROOT / "interface/static/admin.html").read_text(encoding="utf-8")
    study_js = (ROOT / "interface/static/study.js").read_text(encoding="utf-8")
    assert 'id="studyPlansList"' in admin_html
    assert "/study/plans" in study_js and "innerHTML" not in study_js


# ---------------------------------------------------------------------------
# 7. All policy fixtures replay, offline simulation, & research mode parity
# ---------------------------------------------------------------------------


_PRE_F2_HASHES = {
    "appraisal.READING_SYS_PROMPT_RESEARCH": "eaefdd04cfb96bb9b33a9f6fd82158e6616eed8f5397d32173f88134c318e92c",
    "dignity.EXPRESSION_CONTRACT_RESEARCH": "b084a8d1a4006646266ace2363e075cc410330a88846ee0bfe21360d5f1597a7",
    "generator.OPENNESS_LEGEND_RESEARCH": "ec7abb7183107e2cf062d6f66fb936aec3152532143dcc6c0667d7c6405e890f",
    "review._PROMPT_HEAD_RESEARCH": "6202dd40020024a908b4c2e25c3c8aff028e4162f1bbcbfd8fa2ac1ecaeb6aa7",
    "review._PROMPT_JUDGING_RESEARCH": "a213200a8e88fb36361bb4464dab9890bc825a57174791d903153105161e30f0",
    "review._MEANS_OPENNESS_EXCEEDED_RESEARCH": "9bce4898aa6e309cd3223615c7e18292d9c7ef28f8c1190948ecf282b8b114b8",
    "review_prompt_research": "f431cfd04c89ab2b6d8182670c33b9e8762b5d20f845d6f1ea747576db213d33",
}

_PRE_F2_KEYS = {
    "actions": ["nothing", "rest", "reflect", "pursue", "contact"],
    "decision_keys": [
        "alternatives", "chosen_silence", "components", "declined", "draw", "draw_source",
        "evidence_refs", "expressive_acts", "grants", "intention_contributions", "noise_bound",
        "openness", "openness_contributions", "openness_covers", "openness_utilities",
        "perception", "personality", "policy_version", "proposal_utilities", "proposals",
        "relational_contributions", "relationship", "scope", "seed", "selected_intention",
        "soul_version", "stance", "state", "turn_id", "utility",
    ],
    "proposal_keys": [
        "character_cost", "character_value", "content", "effort", "evidence_refs",
        "id", "instead_of", "kind", "reason", "uncertainty", "urgency",
    ],
    "turn_record_keys": [
        "decision", "delivered", "delivery_outcome", "expression_delivery", "expression_excision",
        "expression_reviews", "generation_attempts", "input", "llm_calls", "perception", "reading",
        "self_development", "skills", "stage_timings_ms", "state_after", "thought", "tool_selection",
    ],
    "debug_keys": [
        "action_variables", "affect_state", "agency_decision", "appraisal_frame", "autonomy_level",
        "baseline_shift_applied", "contradiction_flags", "correction_note", "delivery_outcome",
        "detected_emotion", "dialogue_trace", "dignity_issues", "dignity_outcome", "emotion_label",
        "energy_after", "event_classified", "event_intensity", "explanation", "expression_delivery",
        "expression_excision", "expression_reviews", "generation_attempts", "grounding_outcome",
        "is_spike", "life_history_context", "life_influence", "life_influence_effects", "llm_calls",
        "modulator_snapshot", "person_profile", "persona_view", "proactive_trace", "reading",
        "relationship_context", "relationship_context_after_turn", "relationship_view",
        "residual_semantic_risk", "response", "response_strategy", "retrieved_memories",
        "self_check_issues", "self_check_passed", "self_profile", "semantic_memories",
        "short_replies", "skill_context", "social_state", "stage_timings_ms", "strategy_trace",
        "task_trace", "timestamp", "tool_memory_effects", "tool_summary", "tool_trace",
        "topic_profiles", "turn_decision", "unresolved_count", "unresolved_items", "user_id",
        "user_message",
    ],
    "writer_ctrl_keys": [
        "chosen_silence", "components", "continuous_state", "current_interpersonal_observation",
        "expressive_acts", "grievance", "injury", "message_language", "personality",
        "policy_version", "seed", "selected_intention", "selected_stance", "turn_id",
    ],
    "writer_state_keys": [
        "arousal", "bonding", "certainty", "commitments", "energy", "history_refs",
        "opportunity_cost", "resolution", "trust", "valence",
    ],
    "reviewer_input_keys": ["decision", "draft", "hidden_instructions", "receipts", "user_message"],
    "reviewer_decision_keys": ["chosen_silence", "components", "selected_intention", "stance"],
    "wake_record_keys": [
        "action", "agenda", "decision", "delivered", "delivery_outcome", "energy_used",
        "generation_attempts", "input", "llm_calls", "options", "people", "state_after",
        "thought", "tool_results",
    ],
    "wake_option_kinds": ["pursue", "reflect"],
}


def test_policy_replay_simulation_and_research_mode_parity(tmp_path):
    from core import review as review_mod
    from core.dignity import CONTROLS_HEADER, EXPRESSION_CONTRACT_RESEARCH
    from core.dual_process.generator import OPENNESS_LEGEND_RESEARCH
    from core.own_life import ACTIONS
    from core.review import review_evidence, reviewer_input
    from runtime.debug.api import _debug_to_dict

    assert has_policy_feature(POLICY_VERSION, PolicyFeature.PLANS)
    assert RESEARCH_POLICY_VERSION == "willingness-1.6"
    for fname, version in (
        ("decisions_willingness_1_4.json", "willingness-1.4"),
        ("decisions_willingness_1_5.json", "willingness-1.5"),
        ("decisions_willingness_1_7.json", "willingness-1.7"),
        ("decisions_willingness_1_8.json", "willingness-1.8"),
        ("decisions_willingness_1_9.json", "willingness-1.9"),
        ("decisions_willingness_1_10.json", "willingness-1.10"),
    ):
        records = json.loads((ROOT / "tests/fixtures" / fname).read_text(encoding="utf-8"))
        assert records, fname
        for stored in records:
            assert stored["policy_version"] == version
            replayed = decide_from_record(stored)
            assert replayed.to_dict() == stored
            assert counterfactual(replayed)["replay_matches"] is True

    # Offline simulation sanity across the shipped presets. A depleted character put a plan off before
    # willingness-1.14; one whose mood is low carries it on.
    for preset in plan_sim.presets():
        before = {r["state"]: r for r in plan_sim.simulate_person_plans(preset, trials=40, seed=20261204,
                                                                       policy="willingness-1.13")}
        assert before["on good terms"]["finished"] >= 90.0 and before["depleted"]["put_off"] >= 90.0
        rows = {r["state"]: r for r in plan_sim.simulate_person_plans(preset, trials=40, seed=20261204)}
        assert rows["on good terms"]["finished"] >= 90.0
        assert rows["low mood"]["finished"] >= 90.0 and all(row["put_off"] == 0.0 for row in rows.values())
        if preset in ("steady", "operator"):
            assert rows["mistreated after step 2"]["dropped"] > rows["on good terms"]["dropped"]
    own_res = {r["strength"]: r["started_pct"] for r in plan_sim.simulate_own_plans("researcher", trials=40, seed=20261205)}
    own_op = {r["strength"]: r["started_pct"] for r in plan_sim.simulate_own_plans("operator", trials=40, seed=20261205)}
    assert own_res[0.80] > own_op[0.80]

    # Research mode prompt hashes, schemas, and turn/wake pipeline record shapes pinned to literal pre-F2 values.
    def _h(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    assert _h(READING_SYS_PROMPT_RESEARCH) == _PRE_F2_HASHES["appraisal.READING_SYS_PROMPT_RESEARCH"]
    assert _h(EXPRESSION_CONTRACT_RESEARCH) == _PRE_F2_HASHES["dignity.EXPRESSION_CONTRACT_RESEARCH"]
    assert _h(OPENNESS_LEGEND_RESEARCH) == _PRE_F2_HASHES["generator.OPENNESS_LEGEND_RESEARCH"]
    assert _h(review_mod._PROMPT_HEAD_RESEARCH) == _PRE_F2_HASHES["review._PROMPT_HEAD_RESEARCH"]
    assert _h(review_mod._PROMPT_JUDGING_RESEARCH) == _PRE_F2_HASHES["review._PROMPT_JUDGING_RESEARCH"]
    assert _h(review_mod._MEANS_OPENNESS_EXCEEDED_RESEARCH) == _PRE_F2_HASHES["review._MEANS_OPENNESS_EXCEEDED_RESEARCH"]
    assert _h(review_mod.review_prompt(research=True)) == _PRE_F2_HASHES["review_prompt_research"]
    assert "plan_offer" not in reading_schema(research=True)["properties"]
    assert list(ACTIONS) == _PRE_F2_KEYS["actions"]
    assert MAX_PLAN_STEPS == 5

    cfg, exe, _ = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    cfg.research_mode = True
    captured_prompts: list[tuple[str, str]] = []

    class _CapBackend(ReadingBackend):
        def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
            captured_prompts.append((system_prompt, user_message))
            return super().generate(system_prompt, user_message, **kwargs)

    backend = _CapBackend(
        lambda text: reading(conversation(text, evidence_refs=["self:interests:astronomy"]), topics=["astronomy"]),
        drafts=["Steady reply.", "Wake note."],
    )
    pipe = CognitivePipeline(
        llm_backend=backend,
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        expression_reviewer=ScriptedReviewer(passed()),
        action_proposer=lambda **kw: (_ for _ in ()).throw(AssertionError("no proposer in research")),
    )
    pipe._effective_self = {
        "interests": {"astronomy": {"weight": 0.9, "confidence": 0.9, "description": "Deep-sky", "questions": ["Why?"]}},
        "opinions": {}, "preferences": {}, "traits": {"curious": 0.9}, "drives": {"curiosity": {"value": 0.9}},
    }
    captured_turn_rec: dict = {}
    orig_rec = pipe._record_social_turn

    def _cap(st):
        orig_rec(st)
        captured_turn_rec["turn"] = dict(st.turn_record)

    pipe._record_social_turn = _cap
    try:
        res = pipe.process("Hello astronomy.", user_id="alice")
        dec = res.debug.turn_decision
        dec_dict = dec.to_dict()
        assert dec.policy_version == RESEARCH_POLICY_VERSION == "willingness-1.6"
        assert sorted(dec_dict.keys()) == _PRE_F2_KEYS["decision_keys"]
        assert dec_dict["proposals"]
        for prop_d in dec_dict["proposals"]:
            assert sorted(prop_d.keys()) == _PRE_F2_KEYS["proposal_keys"]
        assert sorted(captured_turn_rec["turn"].keys()) == _PRE_F2_KEYS["turn_record_keys"]
        assert sorted(_debug_to_dict(res.debug, research_mode=True).keys()) == _PRE_F2_KEYS["debug_keys"]
        writer_ctrl = None
        for sys_p, _ in captured_prompts:
            if CONTROLS_HEADER in sys_p:
                writer_ctrl = json.loads(sys_p.partition(CONTROLS_HEADER)[2].split("\n\n", 1)[0].strip())
        assert writer_ctrl is not None
        assert sorted(writer_ctrl.keys()) == _PRE_F2_KEYS["writer_ctrl_keys"]
        assert sorted(writer_ctrl["continuous_state"].keys()) == _PRE_F2_KEYS["writer_state_keys"]
        rev_ev = review_evidence(decision=dec, user_message="Hello astronomy.", research=True)
        rev_in = json.loads(reviewer_input("Steady reply.", rev_ev))
        assert sorted(rev_in.keys()) == _PRE_F2_KEYS["reviewer_input_keys"]
        assert sorted(rev_in["decision"].keys()) == _PRE_F2_KEYS["reviewer_decision_keys"]

        moment = pipe.begin_wake((), ())
        wake_rec = pipe.end_wake(moment, delivered="Quiet note.")
        assert sorted({o.kind for o in moment.options}) == _PRE_F2_KEYS["wake_option_kinds"]
        assert sorted(wake_rec.keys()) == _PRE_F2_KEYS["wake_record_keys"]
        assert {key for option in wake_rec["options"] for key in option} == {
            "id", "kind", "value", "cost", "effort", "urgency", "uncertainty"}
        assert sorted(wake_rec["decision"].keys()) == _PRE_F2_KEYS["decision_keys"]
    finally:
        pipe.close()


def test_reviewer_rejects_false_claim_of_unrun_plan_step_and_own_plan_has_no_schedule(tmp_path):
    """Truthful execution: a draft claiming an unrun step of a dropped/partial plan ran is
    flagged against the receipts; own-plan selection depends purely on modelled state (never
    on wake index or clock)."""
    from core.dignity import applies, review_response
    from core.review import OPENNESS_EXCEEDED, UNVERIFIED_ACTION, concealed_state_projection
    from tests.support.reviews import finding, violation

    # 1. Dropped plan has zero receipts for unrun steps -> reviewer violation blocks delivery,
    #    and hold_back openness on drop_plan is enforced by chosen_openness_exceeded.
    drop_prop = SelfProposal(
        id="self:drop_plan:p_unrun", kind="drop_plan", content="Audit 5 files",
        reason="Drop accepted plan.", evidence_refs=("plan:p_unrun",),
        character_value=0.0, effort=0.0, disclosure_cost=0.85,
        plan_id="p_unrun", plan_steps=("s3", "s4", "s5"), plan_tools=("fs.read_file",),
        plan_step_count=5, plan_total_effort=0.75, plan_progress=0.4,
        plan_bond=0.3, plan_resentment=1.2, plan_for_person=True, plan_accepted=True,
    )
    p_hurt = Personality(
        pride=0.85, patience=0.35, forgiveness=0.2,
        values=(("loyalty", 0.4), ("honesty", 0.8), ("kindness", 0.5), ("autonomy", 0.85)),
    )
    dec = decide(
        p_hurt, DecisionState(energy=0.85, trust=0.25, bonding=0.30),
        RelationshipDynamics(h=0.7, r=0.6), Perception(),
        (RequestComponent("c0", "status", "conversation", user_value=0.3, effort=0.1),),
        character_seed=1, relationship_id="eve", turn_id="t_unrun",
        proposals=(drop_prop,),
        draw=(0.0,) * draw_size(1, 1, policy_version=POLICY_VERSION, has_action=True),
    )
    assert dec.selected_intention.kind == "drop_plan"
    proj = decision_projection(dec, (), research=False)
    assert proj["selected_intention"]["outcome"] == "dropped"
    draft_claim = "I finished all five audit steps for you."
    rev = review_response(
        draft_claim,
        user_message="status",
        decision=dec,
        tool_trace=None,
        use_llm=True,
        research=False,
        reviewer=ScriptedReviewer(
            violation(finding(UNVERIFIED_ACTION, draft_claim, reason="claimed steps 3-5 ran with no receipt")),
        ),
    )
    assert rev.unusable and any(i.code == UNVERIFIED_ACTION for i in rev.issues)
    # When drop_plan chooses hold_back, concealed_state_projection and OPENNESS_EXCEEDED cover it.
    if dec.openness_of(drop_prop.id) == "hold_back":
        concealed = concealed_state_projection(dec)
        assert concealed is not None and drop_prop.id in concealed["covered_components"]
        assert applies(OPENNESS_EXCEEDED, dec, research=False) is True
        disclosed_drop = "I decided to drop the five-file audit plan."
        rev_open = review_response(
            disclosed_drop,
            user_message="status",
            decision=dec,
            use_llm=True,
            research=False,
            reviewer=ScriptedReviewer(
                violation(finding(OPENNESS_EXCEEDED, disclosed_drop, reason=f"{drop_prop.id} disclosed dropped plan")),
            ),
        )
        assert any(i.code == OPENNESS_EXCEEDED and i.component == drop_prop.id for i in rev_open.issues)

    # 2. Schedule independence: identical modelled state & draw across different wake ids gives
    # identical start_plan pricing and selection (no dependence on wake count or clock).
    me = _researcher_self("architecture", weight=0.90)
    pers = Personality.from_self(me, "")
    specs = plan_sim.DEFAULT_TOOL_SPECS
    caps = {s["name"]: SimpleNamespace(category=ToolCategory(s["category"]), requires_network=s["requires_network"]) for s in specs}
    motives = own_plan_motives(me)
    raw_plan = {
        "interest_ref": "self:interests:architecture",
        "goal": "Investigate arch spans",
        "reason": "curious",
        "steps": [
            {"tool_name": "fs.list_dir", "arguments": {"path": "own"}, "description": "list"},
            {"tool_name": "fs.write_file", "arguments": {"path": "own/arches.md", "content": "notes"}, "description": "write"},
        ],
    }
    prop, _, _, _ = build_own_plan_proposal(
        raw_plan, motives, capability_lookup=caps.get,
        allowed_tool_names={"fs.list_dir", "web.search", "fs.write_file"},
    )
    state = DecisionState(energy=0.85, arousal=0.45)
    fixed_draw = (0.0,) * draw_size(0, 1, policy_version=POLICY_VERSION)
    outcomes = [
        decide_wake(pers, state, (prop,), character_seed=42, turn_id=f"wake:{n}", draw=fixed_draw)
        for n in (1, 2, 7, 100, 999)
    ]
    assert all(d.selected_intention.kind == "start_plan" for d in outcomes)
    assert len({round(d.utility, 8) for d in outcomes}) == 1


# ---------------------------------------------------------------------------
# 8. Fix-round regressions: offers, turn-carry, continuation, gates, wipe, study
# ---------------------------------------------------------------------------


def test_declining_offer_and_partial_carry_across_bases_and_unreported_multi_task(tmp_path):
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    for idx in range(4):
        (workspace / f"t{idx}.txt").write_text(f"data-{idx}", encoding="utf-8")

    # 1. Four tasks with NO reported plan_offer run normally in one turn (no invented offer).
    four_msg = "Read t0.txt, t1.txt, t2.txt, and t3.txt."
    four_no_offer = reading(
        task("Read t0.txt", user_value=0.8, effort=0.1, tool=using("fs.read_file", path="t0.txt")),
        task("t1.txt", user_value=0.8, effort=0.1, tool=using("fs.read_file", path="t1.txt")),
        task("t2.txt", user_value=0.8, effort=0.1, tool=using("fs.read_file", path="t2.txt")),
        task("and t3.txt", user_value=0.8, effort=0.1, tool=using("fs.read_file", path="t3.txt")),
    )
    pipe = CognitivePipeline(
        ReadingBackend(drafts=["Read all four files."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(four_no_offer),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe._own_life_rel_key = "web:alice"
    try:
        resp = pipe.process(four_msg, user_id="alice")
        assert resp.debug.appraisal_frame.plan_offer is None
        assert resp.debug.turn_decision.selected_intention is None
        assert len(resp.debug.tool_trace.executed_results) == 4
        assert LifeStore(own_life_path(cfg.data_dir)).open_plans(rel_key="web:alice") == []
    finally:
        pipe.close()

    # 2. For every plan_basis, leading step c0 stays grantable without accept_plan and
    #    declining the plan leaves c0 priced identically to an ordinary component.
    pers = Personality(patience=0.25, values=(("loyalty", 0.5), ("honesty", 0.7), ("kindness", 0.7), ("autonomy", 0.7)))
    st_load = DecisionState(energy=0.85, trust=0.6, bonding=0.5, unfinished_plan_load=0.95)
    c0 = RequestComponent("c0", "Read t0.txt today", "task", user_value=0.85, effort=0.15)
    c1 = RequestComponent("c1", "Check t1.txt later", "task", user_value=0.20, effort=0.40)
    plain = decide(
        pers, st_load, RelationshipDynamics(), Perception(), (c0, c1),
        character_seed=1, relationship_id="alice", turn_id="base_plain",
        draw=(0.0,) * draw_size(2, 0, policy_version=POLICY_VERSION),
    )
    assert plain.permits("c0") and not plain.permits("c1")

    from core.types import PlanOffer
    for basis in ("exceeds_turn", "requested_over_time", "depends_on_later_event"):
        offer = PlanOffer(plan_goal="Two steps", plan_basis=basis, basis_quote="later", step_components=("c0", "c1"))
        props = conversation_plan_proposals(
            personality=pers, state=st_load, relationship=RelationshipDynamics(),
            components=(c0, c1), plan_offer=offer,
        )
        assert len(props) == 1 and props[0].kind == "accept_plan"
        dec_declined = decide(
            pers, st_load, RelationshipDynamics(), Perception(), (c0, c1),
            character_seed=1, relationship_id="alice", turn_id=f"decl:{basis}",
            proposals=props,
            draw=(0.0,) * draw_size(2, 1, policy_version=POLICY_VERSION),
        )
        assert dec_declined.selected_intention is None
        assert dec_declined.permits("c0") and not dec_declined.permits("c1")
        assert dec_declined.components[0].margin == pytest.approx(plain.components[0].margin)
        assert dec_declined.components[0].willingness == pytest.approx(plain.components[0].willingness)

    # Full decline outcome when even c0 is undesirable (low value, high effort).
    c_heavy0 = RequestComponent("c0", "heavy 0", "task", user_value=0.05, effort=0.45)
    c_heavy1 = RequestComponent("c1", "heavy 1", "task", user_value=0.05, effort=0.45)
    offer_h = PlanOffer(plan_goal="Heavy", plan_basis="requested_over_time", basis_quote="later", step_components=("c0", "c1"))
    props_h = conversation_plan_proposals(
        personality=pers, state=st_load, relationship=RelationshipDynamics(),
        components=(c_heavy0, c_heavy1), plan_offer=offer_h,
    )
    dec_none = decide(
        pers, st_load, RelationshipDynamics(), Perception(), (c_heavy0, c_heavy1),
        character_seed=1, relationship_id="alice", turn_id="decl_all",
        proposals=props_h, draw=(0.0,) * draw_size(2, 1, policy_version=POLICY_VERSION),
    )
    assert dec_none.selected_intention is None and dec_none.grants == ()

    # 3. Pipeline end-to-end: requested_over_time declined due to unfinished_plan_load
    #    still executes c0 ("do only what this turn carries") and logs offered + declined with prices/draw.
    store = LifeStore(own_life_path(cfg.data_dir))
    for i in range(4):
        store.save_plan(PlanRecord(
            id=f"bg_{i}", owner_kind="person", rel_key="web:other", session_key="web:other:default",
            plan=TaskPlan(
                id=f"bg_{i}", goal=f"bg {i}", origin_decision_id="orig",
                steps=[
                    TaskStep("s1", "fs.list_dir", {"path": "."}, "s1"),
                    TaskStep("s2", "fs.list_dir", {"path": "."}, "s2"),
                ],
            ),
        ))
    over_time_msg = "Read t0.txt today, and check t1.txt tomorrow."
    over_time_reading = reading(
        task("Read t0.txt today", user_value=0.85, effort=0.15, tool=using("fs.read_file", path="t0.txt")),
        task("check t1.txt tomorrow", user_value=0.20, effort=0.45, tool=using("fs.read_file", path="t1.txt")),
    )
    over_time_reading["plan_offer"] = [{
        "plan_goal": "Read today and check tomorrow",
        "plan_basis": "requested_over_time",
        "basis_quote": "tomorrow",
        "step_components": ["c0", "c1"],
    }]
    pipe2 = CognitivePipeline(
        ReadingBackend(drafts=["I read t0.txt for now, without taking on tomorrow's step."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(over_time_reading),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe2._own_life_rel_key = "web:alice"
    captured: dict = {}
    orig_rec = pipe2._record_social_turn

    def _cap(st):
        orig_rec(st)
        captured["record"] = dict(st.turn_record)

    pipe2._record_social_turn = _cap
    try:
        resp2 = pipe2.process(over_time_msg, user_id="alice")
        assert resp2.debug.turn_decision.selected_intention is None
        assert resp2.debug.turn_decision.grants == ("c0",)
        assert [r.tool_name for r in resp2.debug.tool_trace.executed_results] == ["fs.read_file"]
        evs = captured["record"]["plan_events"]
        offered = [e for e in evs if e["kind"] == "offered"]
        declined = [e for e in evs if e["kind"] == "declined"]
        assert len(offered) == 1 and len(declined) == 1
        assert "plan_length" in declined[0]["prices"]
        assert len(declined[0]["draw"]) == len(resp2.debug.turn_decision.draw)
    finally:
        pipe2.close()


def test_reply_only_and_capability_selected_steps_on_continuation_and_deferred_review(tmp_path):
    from core.grants import plan_step_operands
    from core.review import REVIEW_SYS_PROMPT

    assert "deferred_to_plan" in REVIEW_SYS_PROMPT
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="autonomous")
    (workspace / "later.txt").write_text("signal ready", encoding="utf-8")

    # 1. depends_on_later_event with a reply-only step ("summarize it"):
    #    Turn 1 defers both steps (no follow_up created; decision_projection marks deferred_to_plan),
    #    Turn 2 continues and completes both the tool step and the reply-only step cleanly.
    msg1 = "After the build finishes tomorrow, read later.txt and summarize it."
    r1 = reading(
        task("read later.txt", user_value=0.8, effort=0.15, tool=using("fs.read_file", path="later.txt")),
        task("summarize it", user_value=0.8, effort=0.15),
    )
    r1["plan_offer"] = [{
        "plan_goal": "Read later.txt and summarize it",
        "plan_basis": "depends_on_later_event",
        "basis_quote": "After the build finishes tomorrow",
        "step_components": ["c0", "c1"],
    }]
    pipe = CognitivePipeline(
        ReadingBackend(drafts=["Understood, I will hold that until after the build.", "Here is the summary."]),
        tool_executor=exe,
        autonomy_level="autonomous",
        runtime_config=cfg,
        message_reader=ScriptedReader({
            msg1: r1,
            "Build finished, go ahead.": reading(conversation("Build finished, go ahead.")),
        }),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe._own_life_rel_key = "web:alice"
    try:
        resp1 = pipe.process(msg1, user_id="alice")
        dec1 = resp1.debug.turn_decision
        assert dec1.selected_intention.kind == "accept_plan"
        assert pipe._follow_ups == {}  # deferred steps are not duplicated as follow_up matters
        proj1 = decision_projection(dec1, [], research=False)
        assert all(c.get("deferred_to_plan") is True for c in proj1["components"])

        resp2 = pipe.process("Build finished, go ahead.", user_id="alice")
        assert resp2.debug.turn_decision.selected_intention.kind == "continue_plan"
        finished = LifeStore(own_life_path(cfg.data_dir)).get_plan(
            resp2.debug.turn_decision.selected_intention.plan_id
        )
        assert finished is not None
        assert finished.plan.status == TaskStatus.COMPLETED
        assert finished.plan.steps_completed == 2
        assert finished.plan.steps[1].tool_name == ""
    finally:
        pipe.close()

    # 2. Capability-selected deferred step (fs.write_file with verified path and generated content):
    #    verified held_operands are saved on TaskStep.arguments, drafted on continuation, and locked by plan_step_operands.
    (workspace / "src.txt").write_text("source body", encoding="utf-8")
    cap_msg = "Read src.txt today, and save a summary to own/out.txt tomorrow."
    cap_r = reading(
        task("Read src.txt", user_value=0.85, effort=0.15, tool=using("fs.read_file", path="src.txt")),
        task(
            "save a summary to own/out.txt",
            user_value=0.85,
            effort=0.15,
            tool=[{"name": "fs.write_file", "arguments": [{"name": "path", "value": "own/out.txt", "end": ""}], "generate": ["content"]}],
        ),
    )
    cap_r["plan_offer"] = [{
        "plan_goal": "Read src.txt and save summary to own/out.txt",
        "plan_basis": "requested_over_time",
        "basis_quote": "tomorrow",
        "step_components": ["c0", "c1"],
    }]

    class _DraftingBackend(ReadingBackend):
        def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
            if "Generate one complete file" in system_prompt:
                return json.dumps({"content_lines": ["Summary of source body."], "summary": "wrote out.txt"})
            return super().generate(system_prompt, user_message, **kwargs)

    pipe_cap = CognitivePipeline(
        _DraftingBackend(drafts=["Read src.txt; will save own/out.txt next.", "Saved own/out.txt."]),
        tool_executor=exe,
        autonomy_level="autonomous",
        runtime_config=cfg,
        message_reader=ScriptedReader({
            cap_msg: cap_r,
            "Go ahead with tomorrow's step.": reading(conversation("Go ahead with tomorrow's step.")),
        }),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe_cap._own_life_rel_key = "web:bob"
    try:
        res_a = pipe_cap.process(cap_msg, user_id="bob")
        assert res_a.debug.turn_decision.selected_intention.kind == "accept_plan"
        open_bob = LifeStore(own_life_path(cfg.data_dir)).open_plans(rel_key="web:bob")
        assert len(open_bob) == 1
        assert open_bob[0].plan.steps[1].arguments == {"path": "own/out.txt"}

        # Locked operand prevents tampering during step continuation.
        dec_cont = DecisionState()
        _ = dec_cont
        res_b = pipe_cap.process("Go ahead with tomorrow's step.", user_id="bob")
        assert res_b.debug.turn_decision.selected_intention.kind == "continue_plan"
        assert (workspace / "own/out.txt").exists()
        assert "Summary of source body." in (workspace / "own/out.txt").read_text(encoding="utf-8")
        with execution_scope(res_b.debug.turn_decision, res_b.debug.turn_decision.selected_intention.id, purpose="self"):
            with plan_step_operands("fs.write_file", {"path": "own/out.txt"}):
                assert execution_denial("fs.write_file", arguments={"path": "own/other.txt", "content": "x"})
                assert execution_denial("fs.write_file", arguments={"path": "own/out.txt", "content": "x"}) == ""
    finally:
        pipe_cap.close()


def test_failed_step_next_move_chosen_by_decision_and_chat_permission_refusal(tmp_path):
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    for idx in range(3):
        (workspace / f"k{idx}.txt").write_text(f"ok-{idx}", encoding="utf-8")

    # 1. Pipeline step failure stops plan and logs step_failed (with prices & draw);
    #    subsequent turn chooses retry (continue_plan) or drop (drop_plan) by decision.
    msg = "Read k0.txt, k1.txt, k2.txt, and need.txt in order."
    four_r = reading(
        task("Read k0.txt", user_value=0.85, effort=0.1, tool=using("fs.read_file", path="k0.txt")),
        task("k1.txt", user_value=0.85, effort=0.1, tool=using("fs.read_file", path="k1.txt")),
        task("k2.txt", user_value=0.85, effort=0.1, tool=using("fs.read_file", path="k2.txt")),
        task("and need.txt", user_value=0.85, effort=0.1, tool=using("fs.read_file", path="need.txt")),
    )
    four_r["plan_offer"] = [{
        "plan_goal": "Read four files in order",
        "plan_basis": "exceeds_turn",
        "basis_quote": "in order",
        "step_components": ["c0", "c1", "c2", "c3"],
    }]
    pipe = CognitivePipeline(
        ReadingBackend(drafts=["Read first three.", "Step 4 failed because need.txt was missing.", "Retried and finished."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader({
            msg: four_r,
            "Continue.": reading(conversation("Continue.")),
            "Try again now.": reading(conversation("Try again now.")),
        }),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe._own_life_rel_key = "web:alice"
    try:
        pipe.process(msg, user_id="alice")
        r_fail = pipe.process("Continue.", user_id="alice")
        pid = r_fail.debug.turn_decision.selected_intention.plan_id
        stalled_rec = LifeStore(own_life_path(cfg.data_dir)).get_plan(pid)
        assert stalled_rec.plan.status == TaskStatus.FAILED
        fail_evs = [e for e in stalled_rec.events if e["kind"] == "step_failed"]
        assert len(fail_evs) == 1 and fail_evs[0]["prices"] and fail_evs[0]["draw"]

        # Under good standing, decide_wake() / next chat turn chooses continue_plan (retry) over drop_plan.
        (workspace / "need.txt").write_text("now exists", encoding="utf-8")
        r_retry = pipe.process("Try again now.", user_id="alice")
        assert r_retry.debug.turn_decision.selected_intention.kind == "continue_plan"
        done_rec = LifeStore(own_life_path(cfg.data_dir)).get_plan(pid)
        assert done_rec.plan.status == TaskStatus.COMPLETED

        # Mistreated low-loyalty character facing the same stalled plan chooses drop_plan by decision.
        low_p = Personality(
            pride=0.90, patience=0.20, forgiveness=0.10,
            values=(("loyalty", 0.15), ("honesty", 0.40), ("kindness", 0.40), ("autonomy", 0.85)),
        )
        props = conversation_plan_proposals(
            personality=low_p,
            state=DecisionState(energy=0.85, trust=0.2, bonding=0.2),
            relationship=RelationshipDynamics(h=0.8, r=0.7),
            components=(RequestComponent("c0", "hi", "conversation", user_value=0.3, effort=0.1),),
            open_plans=(stalled_rec,),
            rel_key="web:alice",
        )
        dec_drop = decide(
            low_p, DecisionState(energy=0.85, trust=0.2, bonding=0.2),
            RelationshipDynamics(h=0.8, r=0.7), Perception(),
            (RequestComponent("c0", "hi", "conversation", user_value=0.3, effort=0.1),),
            character_seed=1, relationship_id="alice", turn_id="after_fail_drop",
            proposals=props,
            draw=(0.0,) * draw_size(1, len(props), policy_version=POLICY_VERSION, has_action=True),
        )
        assert dec_drop.selected_intention is not None and dec_drop.selected_intention.kind == "drop_plan"

        # Dropping the stalled plan records a "dropped" event with promise_price, outweighed_by, prices, draw.
        from pipeline.types import DebugState as _Dbg, _TurnState as _TState
        from pipeline.own_life import OwnMoment as _OM
        st_drop = _TState(user_message="", user_id="self", debug=_Dbg(user_message="", user_id="self"))
        st_drop.turn_id = "after_fail_drop"
        moment_drop = _OM(st_drop, dec_drop, tuple(props), (), (), plans=(stalled_rec,))
        # Round H3: the copy read before the retry is stale (the plan has completed since), so dropping
        # it is refused and the completion stays; the stalled plan is put back to be dropped.
        stale = pipe.drop_plan_wake(moment_drop, plan_record=stalled_rec)
        assert stale == {"status": "not_taken", "reason": PLAN_CLOSED}
        back = LifeStore(own_life_path(cfg.data_dir))
        current = back.get_plan(pid)
        assert current.plan.status == TaskStatus.COMPLETED
        current.plan = stalled_rec.plan
        assert back.save_plan(current)
        drop_res = pipe.drop_plan_wake(moment_drop, plan_record=back.get_plan(pid))
        assert drop_res["status"] == "dropped"
        dropped_rec = LifeStore(own_life_path(cfg.data_dir)).get_plan(pid)
        assert dropped_rec.plan.status == TaskStatus.DROPPED
        drop_evs = [e for e in dropped_rec.events if e["kind"] == "dropped"]
        assert len(drop_evs) == 1
        assert drop_evs[0]["promise_price"] > 0 and drop_evs[0]["outweighed_by"] and drop_evs[0]["prices"] and drop_evs[0]["draw"]
        assert any(e["kind"] == "dropped" and e["plan_id"] == pid for e in st_drop.plan_events)
    finally:
        pipe.close()

    # 2. Step refused by permission level IN CHAT:
    #    Person plan WRITE step refused by make_tool_decision under assisted autonomy -> BLOCKED, step_refused.
    store = LifeStore(own_life_path(cfg.data_dir))
    blocked_person_plan = PlanRecord(
        id="p_chat_refuse", owner_kind="person", rel_key="web:carol", session_key="web:carol:default",
        plan=TaskPlan(
            id="p_chat_refuse", goal="Write outside", origin_decision_id="orig:carol",
            steps=[TaskStep("s1", "fs.write_file", {"path": "carol.txt", "content": "hi"}, "write carol.txt")],
        ),
    )
    store.save_plan(blocked_person_plan)
    pipe_ref = CognitivePipeline(
        ReadingBackend(drafts=["I could not write carol.txt because confirmation is required."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(reading(conversation("Any progress?"))),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe_ref._own_life_rel_key = "web:carol"
    try:
        res_ref = pipe_ref.process("Any progress?", user_id="carol")
        assert res_ref.debug.turn_decision.selected_intention.kind == "continue_plan"
        after = LifeStore(own_life_path(cfg.data_dir)).get_plan("p_chat_refuse")
        assert after.plan.status == TaskStatus.BLOCKED
        assert after.plan.steps[0].result.metadata["refused"] is True
        assert after.plan.steps[0].result.metadata["execution_started"] is False
        assert not (workspace / "carol.txt").exists()
        ref_evs = [e for e in after.events if e["kind"] == "step_refused"]
        assert len(ref_evs) == 1 and ref_evs[0]["prices"] and ref_evs[0]["draw"]
    finally:
        pipe_ref.close()

    # 3. Chat with tools_enabled=False gates tools_available/self_tools_available to False even when executor exists.
    cfg_no_tools = RuntimeConfig(
        data_dir=str(tmp_path / "data_off"),
        tools_enabled=False,
        tools_workspace=str(workspace),
        autonomy_level="assisted",
    )
    exe_off = create_tool_executor(cfg_no_tools)
    store_off = LifeStore(own_life_path(cfg_no_tools.data_dir))
    store_off.save_plan(PlanRecord(
        id="p_off", owner_kind="self", rel_key="", session_key="",
        plan=TaskPlan(
            id="p_off", goal="Tool plan", origin_decision_id="orig:off",
            steps=[TaskStep("s1", "fs.list_dir", {"path": "own"}, "list own")],
        ),
    ))
    pipe_off = CognitivePipeline(
        ReadingBackend(drafts=["Plain chat only."]),
        tool_executor=exe_off,
        autonomy_level="assisted",
        runtime_config=cfg_no_tools,
        message_reader=ScriptedReader(reading(conversation("Hello"))),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    cap_off: dict = {}
    orig_off_rec = pipe_off._record_social_turn

    def _cap_off(st):
        orig_off_rec(st)
        cap_off["record"] = dict(st.turn_record)

    pipe_off._record_social_turn = _cap_off
    try:
        res_off = pipe_off.process("Hello", user_id="dave")
        assert all(p.kind != "continue_plan" for p in res_off.debug.turn_decision.proposals)
        def_evs = [e for e in cap_off["record"]["plan_events"] if e["kind"] == "deferred" and e["plan_id"] == "p_off"]
        assert len(def_evs) == 1
    finally:
        pipe_off.close()


def test_start_plan_end_to_end_develops_after_delivery_and_study_events(tmp_path):
    from runtime.life_history import LifeHistoryStore

    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    (workspace / "own/notes.txt").write_text("Arch compression follows the catenary curve.", encoding="utf-8")
    me = _researcher_self("architecture", weight=0.95)
    timeline: list[str] = []

    class _DevBackend(ReadingBackend):
        def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
            if "tool_outputs" in user_message and "catenary curve" in user_message:
                timeline.append("develop")
                return json.dumps({
                    "summary": "Arch compression follows the catenary curve.",
                    "salience": 0.8,
                    "emotional_valence": 0.2,
                    "emotional_impact": "curiosity",
                    "confidence": 0.9,
                    "beliefs": [],
                    "drive_changes": [],
                    "self_trait_changes": [],
                    "future_behavior": [],
                    "open_questions": [],
                    "self_updates": [{
                        "domain": "opinions",
                        "record": "new",
                        "key": "catenary_arches",
                        "proposition": "Arch compression follows the catenary curve.",
                        "delta": 1,
                        "confidence": 0.9,
                        "reason": "Observed in own notes",
                        "evidence": "Arch compression follows the catenary curve.",
                        "evidence_kind": "interaction",
                    }],
                })
            timeline.append("generate")
            return super().generate(system_prompt, user_message, **kwargs)

    with LifeHistoryStore(cfg):
        pass

    def _plan_proposer(**kwargs):
        from core.self_intent import ActionProposalOutcome
        motives = own_plan_motives(me)
        prop, motive, spec, _ = build_own_plan_proposal(
            {
                "interest_ref": "self:interests:architecture",
                "goal": "Read own notes on arch compression",
                "reason": "Open question on arch load paths.",
                "steps": [
                    {"tool_name": "fs.read_file", "arguments": {"path": "own/notes.txt"}, "description": "Read own arch notes"},
                    {"tool_name": "fs.list_dir", "arguments": {"path": "own"}, "description": "Check own folder"},
                ],
            },
            motives,
            capability_lookup=kwargs["capability_lookup"],
            allowed_tool_names=set(pipe.own_tools()),
            prefix="self",
        )
        return ActionProposalOutcome(
            proposal=None,
            status="proposed_plan",
            plan_proposal=prop,
            proposed_plan={"interest_ref": motive.ref, "goal": prop.content, "steps": list(spec)},
            plan_steps_spec=spec,
            plan_motive=motive,
        )

    pipe = CognitivePipeline(
        _DevBackend(drafts=["I started checking my notes on arches."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(reading(conversation("Hello!"))),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=_plan_proposer,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe._effective_self = me
    pipe._own_life_rel_key = "web:alice"
    captured: dict = {}
    orig_rec = pipe._record_social_turn

    def _cap(st):
        orig_rec(st)
        captured["record"] = dict(st.turn_record)

    pipe._record_social_turn = _cap
    try:
        resp = pipe.process("Hello!", user_id="alice")
        assert resp.debug.turn_decision.selected_intention.kind == "start_plan"
        # Development ran AFTER reply generation (not before!).
        assert "generate" in timeline and "develop" in timeline
        assert timeline.index("generate") < timeline.index("develop")
        assert resp.debug.self_development.get("steps")
        assert captured["record"]["self_development"].get("steps")
        evs = captured["record"]["plan_events"]
        assert any(e["kind"] == "proposed" for e in evs)
        assert any(e["kind"] == "accepted" for e in evs)
        step_evs = [e for e in evs if e["kind"] == "step_run"]
        assert len(step_evs) == 1 and step_evs[0]["prices"] and step_evs[0]["draw"]
    finally:
        pipe.close()

    # When proposed_plan is NOT chosen in chat, proposed + declined are recorded with prices/draw.
    me_low = _researcher_self("architecture", weight=0.05)

    def _decl_proposer(**kwargs):
        from core.self_intent import ActionProposalOutcome
        motives = own_plan_motives(me_low)
        prop, motive, spec, _ = build_own_plan_proposal(
            {
                "interest_ref": "self:interests:architecture",
                "goal": "Read own notes on arch compression",
                "reason": "Open question on arch load paths.",
                "steps": [
                    {"tool_name": "fs.read_file", "arguments": {"path": "own/notes.txt"}, "description": "Read own arch notes"},
                    {"tool_name": "fs.list_dir", "arguments": {"path": "own"}, "description": "Check own folder"},
                ],
            },
            motives,
            capability_lookup=kwargs["capability_lookup"],
            allowed_tool_names=set(pipe_decl.own_tools()),
            prefix="self",
        )
        return ActionProposalOutcome(
            proposal=None,
            status="proposed_plan",
            plan_proposal=prop,
            proposed_plan={"interest_ref": motive.ref, "goal": prop.content, "steps": list(spec)},
            plan_steps_spec=spec,
            plan_motive=motive,
        )

    pipe_decl = CognitivePipeline(
        ReadingBackend(drafts=["Just chatting."]),
        tool_executor=exe,
        autonomy_level="assisted",
        runtime_config=cfg,
        message_reader=ScriptedReader(reading(conversation("Hello again!"))),
        expression_reviewer=ScriptedReviewer(passed()),
        thought_writer=False,
        action_proposer=_decl_proposer,
        # Low interest weight + negative draw pushes start_plan below baseline so it is proposed and declined.
        draw_source=lambda n: (-1.0,) * n,
    )
    pipe_decl._effective_self = me_low
    pipe_decl._own_life_rel_key = "web:bob"
    # Exhaust energy enough or add unfinished load so start_plan loses cleanly.
    cap_decl: dict = {}
    orig_decl = pipe_decl._record_social_turn

    def _cap_decl(st):
        orig_decl(st)
        cap_decl["record"] = dict(st.turn_record)

    pipe_decl._record_social_turn = _cap_decl
    try:
        # Leave Bob's own-plan open from Alice's run so unfinished_plan_load + negative draw declines start_plan.
        resp_d = pipe_decl.process("Hello again!", user_id="bob")
        assert resp_d.debug.turn_decision.selected_intention is None or resp_d.debug.turn_decision.selected_intention.kind != "start_plan"
        evs_d = cap_decl["record"]["plan_events"]
        assert any(e["kind"] == "proposed" for e in evs_d)
        decl_evs = [e for e in evs_d if e["kind"] == "declined"]
        assert decl_evs and decl_evs[0]["prices"] and decl_evs[0]["draw"]
        assert cap_decl["record"].get("self_action") is not None
    finally:
        pipe_decl.close()

    # Wake satiation: carry_plan attempted at a wake records take_up even when no message is sent.
    import asyncio
    import time
    from runtime.own_life import OwnLife
    from runtime.sessions.manager import SessionManager
    from core.own_life import Person

    cfg_w, exe_w, _ = _make_config_and_executor(tmp_path / "wake_sate", autonomy_level="assisted")
    store_w = LifeStore(own_life_path(cfg_w.data_dir))
    store_w.save_plan(PlanRecord(
        id="p_wake_fail", owner_kind="person", rel_key="web:erin", session_key="web:erin:default",
        plan=TaskPlan(
            id="p_wake_fail", goal="Read missing file", origin_decision_id="orig:erin",
            steps=[TaskStep("s1", "fs.read_file", {"path": "missing_wake.txt"}, "read missing")],
        ),
    ))
    mgr = SessionManager(
        cfg_w,
        backend_factory=lambda: ReadingBackend(drafts=["Checking erin's file."]),
        tool_executor_factory=lambda: exe_w,
    )
    life = OwnLife(mgr)
    try:
        # Channel unreachable / own_message chooses silence (calls_left = 0) -> sent is False,
        # yet carry_plan attempted p_wake_fail so take_up must still record satiation.
        moment = life._life_pipeline().begin_wake((), (Person("web:erin:default", "erin", RelationshipDynamics(), trust=0.8),))
        p_rec = store_w.get_plan("p_wake_fail")
        from core.own_life import wake_options
        opts = wake_options(me, (), (Person("web:erin:default", "erin", RelationshipDynamics(), trust=0.8),),
                            DecisionState(energy=0.85, trust=0.8, bonding=0.7), tools=True, plans=(p_rec,))
        cont_opt = next(o for o in opts if o.kind == "continue_plan" and o.plan_id == "p_wake_fail")
        moment = moment.__class__(
            st=moment.st,
            decision=decide_wake(
                Personality.from_self(me, ""),
                DecisionState(energy=0.85, trust=0.8, bonding=0.7),
                (cont_opt,),
                character_seed=1,
                turn_id="w_sate",
                draw=(0.0,) * draw_size(0, 1, policy_version=POLICY_VERSION, has_action=True),
            ),
            options=(cont_opt,), matters=(), people=(Person("web:erin:default", "erin", RelationshipDynamics(), trust=0.8),),
            plans=(p_rec,),
        )
        records_map = {"web:erin:default": {"key": "web:erin:default", "rel_key": "web:erin", "user_id": "erin"}}
        # Force calls_left < MESSAGE_CALLS so no message goes out after carry_plan fails.
        life.calls_left = lambda: 0
        asyncio.run(life._with_person(moment, [], records_map, plan=True))
        assert life.store.taken_up(time.time()).get("plan:p_wake_fail", 0.0) > 0.9
    finally:
        asyncio.run(mgr.shutdown())


def test_should_propose_own_plan_reachability_without_cutoff_and_wake_redaction_two_plans(tmp_path, monkeypatch):
    # 1. Pre-filter reachability: steady at authored birth interest (w=0.45) is reachable within draw bound.
    steady_self = plan_sim.preset_self("steady")
    steady_p = Personality.from_self(steady_self, "")
    state = DecisionState(energy=0.85, arousal=0.45)
    motives = own_plan_motives(steady_self)
    ok, reason = should_propose_own_plan(steady_p, state, motives, plan_sim.DEFAULT_TOOL_SPECS, competing_worth=0.22)
    assert ok is True, reason

    # 2. Wipe memory scrubs plan_events and gives two plans of the wiped person in one wake
    #    distinct redacted placeholders so decide_from_record still replays cleanly.
    cfg, exe, workspace = _make_config_and_executor(tmp_path, autonomy_level="assisted")
    cfg_path = tmp_path / "runtime_config.yaml"
    cfg_path.write_text(
        f"data_dir: {cfg.data_dir}\n"
        f"tools_enabled: true\n"
        f"tools_workspace: {workspace}\n"
        f"owner_token: secret-owner-token\n",
        encoding="utf-8",
    )
    soul_path = tmp_path / "soul.yaml"
    soul_path.write_text("name: OpenRook\n", encoding="utf-8")

    store = LifeStore(own_life_path(cfg.data_dir))
    p_a1 = PlanRecord(
        id="p_alice_1", owner_kind="person", rel_key="web:alice", session_key="web:alice:default",
        plan=TaskPlan(id="p_alice_1", goal="Alice first secret job", origin_decision_id="orig:1",
                      steps=[TaskStep("s1", "fs.list_dir", {"path": "."}, "step 1")]),
    )
    p_a2 = PlanRecord(
        id="p_alice_2", owner_kind="person", rel_key="web:alice", session_key="web:alice:default",
        plan=TaskPlan(id="p_alice_2", goal="Alice second secret job", origin_decision_id="orig:2",
                      steps=[TaskStep("s1", "fs.list_dir", {"path": "."}, "step 1")]),
    )
    store.save_plan(p_a1)
    store.save_plan(p_a2)

    # Build a real wake decision over both of Alice's plans + a reflect option that wins.
    pers = Personality.from_self(_researcher_self(), "")
    reflect_opt = SelfProposal(
        id="own:reflect:self:interests:architecture", kind="reflect",
        content="architecture: arches", reason="Think over open question.",
        evidence_refs=("self:interests:architecture",), character_value=0.95, effort=0.1,
    )
    cont_1 = SelfProposal(
        id="own:continue_plan:p_alice_1", kind="continue_plan",
        content="Alice first secret job", reason="Continue accepted plan.",
        evidence_refs=("plan:p_alice_1", "person:web:alice:default"),
        character_value=0.2, effort=0.25, plan_id="p_alice_1", plan_steps=("s1",),
        plan_tools=("fs.list_dir",), plan_step_count=1, plan_total_effort=0.25,
        plan_bond=0.2, plan_for_person=True, plan_accepted=True,
    )
    cont_2 = SelfProposal(
        id="own:continue_plan:p_alice_2", kind="continue_plan",
        content="Alice second secret job", reason="Continue accepted plan.",
        evidence_refs=("plan:p_alice_2", "person:web:alice:default"),
        character_value=0.2, effort=0.25, plan_id="p_alice_2", plan_steps=("s1",),
        plan_tools=("fs.list_dir",), plan_step_count=1, plan_total_effort=0.25,
        plan_bond=0.2, plan_for_person=True, plan_accepted=True,
    )
    opts = (reflect_opt, cont_1, cont_2)
    wake_dec = decide_wake(
        pers, DecisionState(energy=0.85, arousal=0.45), opts,
        character_seed=7, turn_id="wake:other",
        draw=(0.0,) * draw_size(0, len(opts), policy_version=POLICY_VERSION),
    )
    assert wake_dec.selected_intention.kind == "reflect"

    slog = StudyLog(study_log_path(cfg.data_dir))
    try:
        eid = slog.note(
            kind="own_activity", person="self",
            record={
                "action": "reflect",
                "input": wake_dec.selected_intention.content,
                "people": [{"key": "web:alice:default", "name": "alice"}],
                "plans": [
                    {"id": "p_alice_1", "owner_kind": "person", "rel_key": "web:alice", "session_key": "web:alice:default", "goal": "Alice first secret job"},
                    {"id": "p_alice_2", "owner_kind": "person", "rel_key": "web:alice", "session_key": "web:alice:default", "goal": "Alice second secret job"},
                ],
                "plan_events": [
                    {"kind": "deferred", "plan_id": "p_alice_1", "goal": "Alice first secret job", "chosen_instead": "own:reflect:self:interests:architecture", "source": "wake"},
                    {"kind": "deferred", "plan_id": "p_alice_2", "goal": "Alice second secret job", "chosen_instead": "own:reflect:self:interests:architecture", "source": "wake"},
                ],
                "decision": wake_dec.to_dict(),
            },
        )
    finally:
        slog.close()

    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    monkeypatch.setattr(interface_api, "_pipeline_override", None)
    monkeypatch.setattr(interface_api, "_session_manager", None)

    class _DummyMgr:
        active_sessions = {}
        _sessions = {}
        _life = None

    monkeypatch.setattr(interface_api, "get_session_manager", lambda: _DummyMgr())
    client = TestClient(interface_api.app)
    wipe_res = client.delete("/v1/users/web/alice", headers={"Authorization": "Bearer secret-owner-token"})
    assert wipe_res.status_code == 200 and wipe_res.json()["plans_removed"] == 2

    slog2 = StudyLog(study_log_path(cfg.data_dir))
    try:
        kept = slog2.get(eid)
        assert kept is not None  # kept because reflect was chosen, not Alice
        rec = kept["record"]
        raw_text = json.dumps(rec)
        assert "p_alice_1" not in raw_text
        assert "p_alice_2" not in raw_text
        assert "Alice first secret job" not in raw_text
        assert "Alice second secret job" not in raw_text
        red_pids = [p["plan_id"] for p in rec["decision"]["proposals"] if p["kind"] == "continue_plan"]
        assert len(red_pids) == 2 and len(set(red_pids)) == 2  # distinct placeholders!
        ev_pids = [ev["plan_id"] for ev in rec["plan_events"]]
        assert ev_pids == red_pids
        # Stored redacted decision still replays cleanly without duplicate proposal errors.
        replayed = decide_from_record(rec["decision"])
        assert replayed.selected_intention.kind == "reflect"
    finally:
        slog2.close()
