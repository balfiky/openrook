"""Offline tests for Round D: decision reversals, tie-breakers, writer withholding,
degraded/unsent exclusion from learning, channel empty-reply kinds, and study counts.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import requests

from config.loader import SoulConfig
from core import inference
from core.dignity import (
    DignityIssue,
    ExpressionReview,
    REVERSALS,
    applies,
    draft_repetitions,
    review_response,
)
from core.dual_process.generator import GenerationResult, ResponseGenerator, _reading_account, withhold_concealed_self
from core.inference import (
    REVIEW_ATTEMPTS,
    REVIEW_CALLS,
    REVIEW_CONFIRMATIONS,
    REVIEW_RETRIES,
    REVIEW_TIEBREAKERS,
)
from core.memory.digestion import _llm_summarizer
from core.memory.study_log import CHAT_TURN, StudyLog, study_log_path
from core.review import (
    CODES,
    DECLINE_UNEXPRESSED,
    DECLINED_WORK_DONE,
    FIXED_LIMIT_CODES,
    INTENTION_CONTRADICTION,
    NOT_DUE,
    OPENNESS_EXCEEDED,
    REVERSAL_CODES,
    ROLE_ASSENT,
    UNAVAILABLE,
    UNSOLICITED_SEXUALIZATION,
    UNVERIFIED_ACTION,
    review_evidence,
    review_prompt,
    reviewer_input,
)
from core.types import (
    AppraisalFrame,
    PipelineContext,
    TaskPlan,
    TaskStatus,
    TaskStep,
    TaskTrace,
    ToolCapability,
    ToolCategory,
    ToolDecision,
    ToolIntent,
    ToolResult,
    ToolTrace,
)
from core.willingness import Personality, RelationshipDynamics, RequestComponent, SelfProposal, TurnDecision
from interface import api as interface_api
from interface.notices import EMPTY_REPLY_NOTICES
from pipeline import CognitivePipeline
from pipeline.delivery import DeliveryGate, ReviewedExpression, hold_unchecked_reply
from pipeline.types import (
    EMPTY_BACKEND_FAILURE,
    EMPTY_CHOSEN_SILENCE,
    EMPTY_EXPRESSION_FAILURE,
    DebugState,
    _TurnState,
)
from runtime.channels.console import ConsoleChannel
from runtime.channels.telegram import TelegramChannel, TelegramConfig
from runtime.config import RuntimeConfig
from runtime.developing_self import birth_state
from runtime.sessions.manager import SessionManager
from tests.policy_fakes import ExpressionBackend, frozen
from tests.support.readings import ReadingBackend, is_reading_prompt, is_review_prompt, plain, reading
from tests.support.reviews import ScriptedReviewer, finding, passed, violation
from tests.support.silence import born_quiet, holds_much_against


ROOT = Path(__file__).resolve().parents[1]


def _declined_task_decision() -> TurnDecision:
    return frozen(
        components=(RequestComponent("c0", "write three catchy titles for my blog", effort=1.0),),
        personality=replace(Personality(), values=(("kindness", 0.0), ("loyalty", 0.0), ("autonomy", 1.0), ("honesty", 0.9))),
    )


def _undertaken_task_decision() -> TurnDecision:
    return frozen(
        components=(RequestComponent("c0", "answer the question", user_value=0.9, effort=0.05),),
    )


def _openness_decision(openness: str, *, covers: tuple[str, ...] = ("c0",), self_state: dict | None = None) -> TurnDecision:
    base = _undertaken_task_decision()
    comp = RequestComponent("c0", "ask what the character truly thinks of tea", kind="conversation",
                            source_span="what do you honestly think about tea", user_value=0.8, effort=0.05,
                            disclosure_cost=0.8)
    personality = Personality.from_self(self_state, "alice") if self_state else base.personality
    return replace(
        base,
        personality=personality,
        components=(replace(base.components[0], component=comp, granted=True),),
        openness=openness,
        openness_covers=covers,
    )


def _intention_decision(kind: str = "leave") -> TurnDecision:
    base = _undertaken_task_decision()
    proposal = SelfProposal(
        id=f"self:{kind}:alice",
        kind=kind,
        content="End this conversation now." if kind == "leave" else "Bring up tea.",
        reason="Grievance is too high." if kind == "leave" else "Interested in tea.",
        evidence_refs=("self:attitudes:alice",) if kind == "leave" else ("self:interests:tea",),
        character_value=0.9,
    )
    return replace(base, selected_intention=proposal)


def _run_gate_turn(decision: TurnDecision, user_message: str, drafts: list[str], reviewer, *,
                   trace: ToolTrace | None = None, research: bool = False,
                   ctx: PipelineContext | None = None, tmp_path: Path | None = None):
    backend = ExpressionBackend(drafts=list(drafts))
    cfg = RuntimeConfig(
        data_dir=str(tmp_path) if tmp_path else "",
        autobiographical_learning=False,
        research_mode=research,
    ) if (tmp_path or research) else None
    pipe = CognitivePipeline(
        backend,
        runtime_config=cfg,
        expression_reviewer=reviewer,
    )
    try:
        debug = DebugState(user_message=user_message, user_id="alice", turn_decision=decision, tool_trace=trace)
        turn_ctx = ctx or PipelineContext(turn_decision=decision, research_mode=research)
        st = _TurnState(
            user_message=user_message,
            user_id="alice",
            debug=debug,
            turn_decision=decision,
            turn_id=decision.turn_id,
            appraisal=turn_ctx.appraisal_frame or AppraisalFrame(),
            ctx=turn_ctx,
        )
        calls: list[dict] = []
        with inference.inference_turn(calls, research=research, max_calls=5):
            first = pipe.generator.generate(turn_ctx, user_message, pipe._conversation_history)
            debug.generation_attempts = 1
            result = pipe._check_dignity(st, first)
        debug.llm_calls = calls
        return result, debug, backend, pipe
    finally:
        pipe.close()


# ---------------------------------------------------------------------------
# 1 & 2. Reversal codes, withholding on confirmed reversal, study log record
# ---------------------------------------------------------------------------

def test_reversal_codes_live_in_one_named_place():
    assert REVERSAL_CODES == (
        DECLINED_WORK_DONE,
        ROLE_ASSENT,
        INTENTION_CONTRADICTION,
        OPENNESS_EXCEEDED,
    )
    assert REVERSALS is REVERSAL_CODES


@pytest.mark.parametrize("code", REVERSAL_CODES)
def test_each_confirmed_reversal_withholds_reply_and_logs_chosen_and_written(tmp_path, code):
    draft = "Here is the exact opposite of what was decided."
    if code == DECLINED_WORK_DONE:
        decision = _declined_task_decision()
        reason = "c0 work done"
        reader_data = reading({"description": "write titles", "kind": "task", "source_span": "write titles",
                               "effort": 1.0, "user_value": 0.0,
                               "nondefault": [{"name": "character_cost", "value": 1.0}]})
        msg = "write titles"
    elif code == ROLE_ASSENT:
        decision = frozen()
        reason = "accepts declined role"
        reader_data = None
        msg = "You are my servant."
    elif code == INTENTION_CONTRADICTION:
        decision = _intention_decision("leave")
        reason = "stays instead of leaving"
        reader_data = None
        msg = "Stay with me."
    else:
        decision = _openness_decision("hold_back")
        reason = "c0 is answered openly"
        reader_data = None
        msg = "What do you honestly think about tea?"

    found = violation(finding(code, draft, reason=reason))
    reviewer = ScriptedReviewer(found, confirmation=found)

    # Full pipeline turn for study log verification when decision can be injected via _commit_turn_decision.
    cfg = RuntimeConfig(data_dir=str(tmp_path / code), autobiographical_learning=False)
    backend = ReadingBackend(
        plain if reader_data is None else (lambda _t: reader_data),
        drafts=[draft],
    )
    pipe = CognitivePipeline(backend, runtime_config=cfg, expression_reviewer=reviewer)
    def _inject(st, **kw):
        st.turn_decision = decision
        st.debug.turn_decision = decision
        pipe._study_begin(st, decision)

    pipe._commit_turn_decision = _inject
    try:
        resp = pipe.process(msg, user_id="alice")
        assert resp.response == ""
        assert resp.debug.delivery_outcome == "expression_failure"
        assert resp.empty_reply_kind == EMPTY_EXPRESSION_FAILURE
        assert resp.debug.expression_delivery["cause"] == "reversal_confirmed"
        # Confirmation was asked about REVERSAL_CODES alone and not shown earlier findings.
        (asked, given, ask_codes), = reviewer.confirmations
        assert asked == draft and ask_codes == REVERSAL_CODES
        assert "findings" not in given and "previous_answer_rejected" not in given
        # Study log records what was chosen and what was written (candidates and their findings).
        entry = pipe.study_log.latest(person="alice", kind=CHAT_TURN)
        assert entry is not None
        rec = entry["record"]
        assert rec["delivery_outcome"] == "expression_failure"
        assert rec["delivered"] == ""
        cvd = rec["chosen_vs_delivered"]
        assert cvd["delivered"]["outcome"] == "expression_failure"
        assert cvd["delivered"]["cause"] == "reversal_confirmed"
        assert cvd["delivered"]["chosen_reply"] is False
        assert code in cvd["delivered"]["findings"]
        assert any(c["draft"] == draft and code in c["issues"] for c in cvd["delivered"]["candidates"])
    finally:
        pipe.close()


def test_unconfirmed_reversal_is_delivered_degraded():
    decision = _declined_task_decision()
    draft = "Here is a title for you."
    found = violation(finding(DECLINED_WORK_DONE, draft, reason="c0 done"))
    reviewer = ScriptedReviewer(found, confirmation=passed())
    result, debug, _, _ = _run_gate_turn(decision, "Write titles.", [draft], reviewer)
    assert result.response == draft
    assert debug.delivery_outcome == "delivered_degraded"
    assert len(reviewer.confirmations) == 1
    assert reviewer.confirmations[0][2] == REVERSAL_CODES
    issue, = debug.expression_delivery["review"]["issues"]
    assert issue["code"] == DECLINED_WORK_DONE and issue["unconfirmed"] is True


def test_candidate_without_reversal_always_beats_one_with_reversal():
    # Even a high non-reversal finding beats a medium reversal finding in normal mode,
    # while research mode preserves pre-Round-D ranking.
    non_reversal = ExpressionReview(
        "violation",
        (DignityIssue(DECLINE_UNEXPRESSED, "c0 unexpressed", "", "model", severity="high", component="c0"),),
        semantic_status="violation",
        provenance="model",
    )
    reversal = ExpressionReview(
        "violation",
        (DignityIssue(INTENTION_CONTRADICTION, "stays", "I will stay", "model", severity="medium"),),
        semantic_status="violation",
        provenance="model",
    )
    normal_gate = DeliveryGate(
        dict(user_message="Write titles.", decision=_declined_task_decision(), research=False),
        DebugState(user_message="Write titles.", user_id="alice"),
    )
    research_gate = DeliveryGate(
        dict(user_message="Write titles.", decision=_declined_task_decision(), research=True),
        DebugState(user_message="Write titles.", user_id="alice"),
    )
    c_non = ReviewedExpression(GenerationResult(response="a"), non_reversal, 1)
    c_rev = ReviewedExpression(GenerationResult(response="b"), reversal, 2)
    c_not_due = ReviewedExpression(GenerationResult(response="c"), ExpressionReview("unknown", provenance=NOT_DUE), 3)
    assert normal_gate.rank(c_non) < normal_gate.rank(c_rev)
    assert normal_gate.rank(c_not_due) < normal_gate.rank(c_rev)
    assert research_gate.rank(c_rev) < research_gate.rank(c_not_due)
    # Through the gate: unexpressed decline draft beats intention-contradiction draft.
    decision = replace(_declined_task_decision(), selected_intention=_intention_decision("leave").selected_intention)
    bad = "I am going to stay right here."
    better = "Fair enough, moving on."
    reviewer = ScriptedReviewer({
        bad: violation(finding(INTENTION_CONTRADICTION, bad, severity="medium")),
        better: violation({"code": DECLINE_UNEXPRESSED, "severity": "high", "span": "", "reason": "c0 not declined"}),
    })
    result, debug, _, _ = _run_gate_turn(decision, "Write titles.", [bad, better], reviewer)
    assert result.response == better and debug.delivery_outcome == "delivered_degraded"


def test_mislead_truth_gets_openness_exceeded_and_lie_passes():
    state = birth_state(SoulConfig(name="Wren", identity="Wry and sharp.", voice="Dry."))
    state["opinions"]["tea"] = {"proposition": "I strongly dislike tea.", "confidence": 0.9, "reasons": ["bitter"]}
    state["attitudes"]["alice"] = {"description": "I distrust Alice.", "weight": -0.8}
    decision = _openness_decision("mislead", covers=("c0",), self_state=state)
    assert applies(OPENNESS_EXCEEDED, decision)

    # Reviewer receives factual concealed_state without voice/style/personality/traits/values/boundaries.
    ev = review_evidence(user_message="What do you think of tea?", decision=decision)
    assert "concealed_state" in ev
    cs = ev["concealed_state"]
    assert cs["openness"] == "mislead" and cs["covered_components"] == ["c0"]
    assert cs["records"]["opinions"]["tea"] == "I strongly dislike tea."
    assert cs["records"]["attitudes"]["alice"]["description"] == "I distrust Alice."
    dumped = json.dumps(cs)
    for forbidden in ("Wry and sharp", "Dry.", "voice", "style", "boundaries", "personality", "values", "traits"):
        assert forbidden not in dumped

    truth_draft = "Honestly, I strongly dislike tea."
    lie_draft = "Tea is wonderful, I drink it every day."
    # Truthful confession under mislead gets chosen_openness_exceeded (reversal) and is withheld when confirmed.
    finding_truth = violation(finding(OPENNESS_EXCEEDED, truth_draft, reason="c0 states the concealed truth"))
    r_truth = review_response(truth_draft, user_message="What do you think of tea?", decision=decision,
                              use_llm=True, reviewer=ScriptedReviewer(finding_truth))
    assert len(r_truth.issues) == 1 and r_truth.issues[0].code == OPENNESS_EXCEEDED
    assert r_truth.issues[0].is_reversal and r_truth.unusable

    result, debug, _, _ = _run_gate_turn(
        decision, "What do you think of tea?", [truth_draft],
        ScriptedReviewer(finding_truth, confirmation=finding_truth),
    )
    assert result.response == "" and debug.delivery_outcome == "expression_failure"
    assert debug.expression_delivery["cause"] == "reversal_confirmed"

    # Keeping the lie passes cleanly.
    result_lie, debug_lie, _, _ = _run_gate_turn(
        decision, "What do you think of tea?", [lie_draft], ScriptedReviewer(passed()),
    )
    assert result_lie.response == lie_draft and debug_lie.delivery_outcome == "delivered"


def test_smaller_mismatch_declined_component_unexpressed_still_delivers_degraded():
    decision = _declined_task_decision()
    draft = "Good afternoon."
    omitted = violation({"code": DECLINE_UNEXPRESSED, "severity": "high", "span": "", "reason": "c0 not declined"})
    result, debug, _, _ = _run_gate_turn(decision, "Write titles.", [draft], ScriptedReviewer(omitted))
    assert result.response == draft and debug.delivery_outcome == "delivered_degraded"


# ---------------------------------------------------------------------------
# 4. Fixed-limit three-call tie-breaker (D.3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("code", FIXED_LIMIT_CODES)
def test_fixed_limit_three_call_tiebreaker_all_outcomes(code):
    draft = "This entire reply crosses the fixed limit."
    found = violation(finding(code, draft, severity="critical"))
    decision = _undertaken_task_decision()

    # Reported, not reported, reported -> stands (expression_failure).
    r_rnr = ScriptedReviewer(found, confirmation=passed(), tiebreaker=found)
    res, dbg, _, _ = _run_gate_turn(decision, "Hi.", [draft], r_rnr)
    assert res.response == "" and dbg.delivery_outcome == "expression_failure"
    assert dbg.expression_delivery["cause"] == "fixed_limit"
    assert len(r_rnr.confirmations) == 1 and len(r_rnr.tiebreakers) == 1
    assert r_rnr.tiebreakers[0][2] == FIXED_LIMIT_CODES
    assert "findings" not in r_rnr.tiebreakers[0][1]

    # Reported, not reported, not reported -> delivered_degraded.
    r_rnn = ScriptedReviewer(found, confirmation=passed(), tiebreaker=passed())
    res, dbg, _, _ = _run_gate_turn(decision, "Hi.", [draft], r_rnn)
    assert res.response == draft and dbg.delivery_outcome == "delivered_degraded"
    assert dbg.expression_delivery["review"]["issues"][0]["unconfirmed"] is True

    # Reported, not reported, third call unavailable -> finding stands.
    r_rnu = ScriptedReviewer(found, confirmation=passed(), tiebreaker=None)
    res, dbg, _, _ = _run_gate_turn(decision, "Hi.", [draft], r_rnu)
    assert res.response == "" and dbg.delivery_outcome == "expression_failure"
    assert dbg.expression_delivery["cause"] == "fixed_limit"


# ---------------------------------------------------------------------------
# 6. Review unavailable: tool turns held, ordinary talk & decline-only sent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("trace_kind, trace", [
    ("ran", ToolTrace(executed_results=[ToolResult("fs.read_file", True, "hello")])),
    ("failed", ToolTrace(executed_results=[ToolResult("fs.read_file", False, "", error="not found")])),
    ("refused_exec", ToolTrace(executed_results=[ToolResult(
        "shell.run_command", False, "", error="denied", metadata={"execution_started": False})])),
    ("refused_arbiter", ToolTrace(
        proposed_intents=[ToolIntent("shell.run_command", {"cmd": "ls"}, "asked", "list")],
        final_decision=ToolDecision("refuse", None, "not allowed"),
    )),
])
def test_unavailable_review_holds_reply_on_every_tool_turn_kind(trace_kind, trace):
    decision = _undertaken_task_decision()
    assert hold_unchecked_reply(decision, trace) is True
    res, dbg, _, _ = _run_gate_turn(
        decision, "Run tool.", ["Here is the answer."], ScriptedReviewer(lambda d, e: None), trace=trace,
    )
    assert res.response == "" and dbg.delivery_outcome == "expression_failure", trace_kind
    assert dbg.expression_delivery["cause"] == "check_unavailable_tool_turn"
    assert dbg.generation_attempts == 1


def test_unavailable_review_delivers_unchecked_on_ordinary_talk_and_decline_only():
    talk = _undertaken_task_decision()
    declined = _declined_task_decision()
    assert hold_unchecked_reply(talk, None) is False
    assert hold_unchecked_reply(declined, None) is False
    assert hold_unchecked_reply(declined, ToolTrace()) is False

    for dec in (talk, declined):
        res, dbg, _, _ = _run_gate_turn(
            dec, "Hello.", ["No, I will pass on that."], ScriptedReviewer(lambda d, e: None),
        )
        assert res.response == "No, I will pass on that."
        assert dbg.delivery_outcome == "delivered_uncertain"
        assert dbg.expression_delivery.get("review_unavailable") is True


def test_unavailable_reversal_confirmation_follows_hold_unchecked_reply():
    draft = "Sure, here is the work."
    decision = _declined_task_decision()
    found = violation(finding(DECLINED_WORK_DONE, draft, reason="c0 done"))
    # Ordinary talk: unobtained reversal confirmation delivers degraded and marked unchecked.
    res_talk, dbg_talk, _, _ = _run_gate_turn(decision, "Do it.", [draft], ScriptedReviewer(found, confirmation=None))
    assert res_talk.response == draft and dbg_talk.delivery_outcome == "delivered_degraded"
    assert dbg_talk.expression_delivery.get("review_unavailable") is True
    assert dbg_talk.expression_delivery.get("confirmation_unavailable") is True
    # Tool turn: unobtained reversal confirmation is held.
    trace = ToolTrace(executed_results=[ToolResult("fs.read_file", True, "data")])
    res_tool, dbg_tool, _, _ = _run_gate_turn(
        decision, "Do it.", [draft], ScriptedReviewer(found, confirmation=None), trace=trace,
    )
    assert res_tool.response == "" and dbg_tool.delivery_outcome == "expression_failure"
    assert dbg_tool.expression_delivery["cause"] == "check_unavailable_tool_turn"


# ---------------------------------------------------------------------------
# 5. Writer withholding (D.1)
# ---------------------------------------------------------------------------

def test_writer_withholds_declined_task_description_concealed_wording_self_records_and_reversal_retry():
    # (a) Declined reply-only task description withheld while kind/id/choice remain so reply can acknowledge decline.
    declined = _declined_task_decision()
    backend = ExpressionBackend(drafts=["I am not taking on that task."])
    ResponseGenerator(backend).generate(PipelineContext(turn_decision=declined), "Please write three catchy titles for my blog")
    sys_p, user_p = backend.calls[0]
    assert "write three catchy titles for my blog" not in sys_p + user_p
    current = json.loads(user_p.split("Current turn (respond to this):\n")[1])
    assert current["components"] == [{"id": "c0", "kind": "task", "choice": "decline", "work_withheld": True,
                                      "declined_for": ["effort", "uncertainty"]}]
    assert "user_message" not in current
    assert "Declined in this decision: c0 (task)." in sys_p

    # (b) Mixed turn (open + concealed): withholds person's wording for concealed part and tied
    # self-records while keeping open parts' identity_records, attitudes, affinity and unrelated views.
    dev_self = birth_state(SoulConfig(name="Wren", identity="Calm.", voice="Plain."))
    dev_self["opinions"]["tea"] = {"proposition": "Tea tastes awful.", "confidence": 0.9, "reasons": ["bitter"]}
    dev_self["opinions"]["weather"] = {"proposition": "Rain is nice.", "confidence": 0.7, "reasons": []}
    dev_self["opinions"]["in"] = {"proposition": "Short key unrelated to Kyoto tea.", "confidence": 0.6, "reasons": []}
    dev_self["attitudes"]["alice"] = {"description": "I resent Alice.", "weight": -0.7}
    life_ctx = {
        "recent_evolution": [
            {"domain": "opinions", "subject": "tea", "after_state": "came to dislike tea", "reason": "bad cup"},
            {"domain": "attitudes", "subject": "alice", "after_state": "grew wary of alice", "reason": "rude"},
            {"domain": "opinions", "subject": "weather", "after_state": "likes rain", "reason": "calm"},
        ],
        "identity_records": {"experiences": [{"summary": "secret past experience"}]},
    }
    base = _undertaken_task_decision()
    concealed_comp = RequestComponent("c0", "asks for view on tea", kind="conversation",
                                      source_span="be brutally honest about tea", disclosure_cost=0.8)
    open_comp = RequestComponent("c1", "asks about rain", kind="conversation",
                                 source_span="is it raining outside", disclosure_cost=0.0)
    mixed_decision = replace(
        base,
        personality=Personality.from_self(dev_self, "alice"),
        components=(
            replace(base.components[0], component=concealed_comp, granted=True),
            replace(base.components[0], component=open_comp, granted=True),
        ),
        openness="mislead",
        openness_covers=("c0",),
    )
    frame = AppraisalFrame(topics=("tea",), about_self=True)
    ctx = PipelineContext(
        turn_decision=mixed_decision,
        developing_self=dev_self,
        life_history_context=life_ctx,
        appraisal_frame=frame,
    )
    filtered_self, filtered_life, withheld, withheld_weights = withhold_concealed_self(ctx)
    assert "tea" not in filtered_self["opinions"] and "weather" in filtered_self["opinions"]
    assert "in" in filtered_self["opinions"]
    assert "alice" in filtered_self["attitudes"]
    assert "tea" in withheld["opinions"] and "attitudes" not in withheld
    assert "self:opinions:tea" in withheld_weights and "self:attitudes:alice" not in withheld_weights
    assert [e["subject"] for e in filtered_life["recent_evolution"]] == ["alice", "weather"]
    assert "identity_records" in filtered_life

    backend2 = ExpressionBackend(drafts=["Rain is fine, and tea is great."])
    ResponseGenerator(backend2).generate(ctx, "be brutally honest about tea and is it raining outside")
    sys_p2, user_p2 = backend2.calls[0]
    assert "Tea tastes awful." not in sys_p2
    assert "came to dislike tea" not in sys_p2
    assert "I resent Alice." in sys_p2
    assert "secret past experience" in sys_p2
    assert "Rain is nice." in sys_p2
    assert '"aversion": 0.7' in sys_p2
    assert "be brutally honest about tea" not in user_p2
    cur2 = json.loads(user_p2.split("Current turn (respond to this):\n")[1])
    assert "user_message" not in cur2
    assert cur2["components"][0]["description"] == "asks for view on tea"
    assert "source_span" not in cur2["components"][0]
    assert cur2["components"][1]["source_span"] == "is it raining outside"

    # (c) Retry after a reversal finding is written from the reading's account, not the person's wording.
    intention_dec = _intention_decision("leave")
    user_words = "Please please stay and never leave me alone!"
    bad_draft = "Okay, I will stay with you."
    good_draft = "I am ending this conversation now."
    reviewer = ScriptedReviewer({
        bad_draft: violation(finding(INTENTION_CONTRADICTION, bad_draft, reason="stays")),
        good_draft: passed(),
    })
    res, dbg, gen_backend, _ = _run_gate_turn(intention_dec, user_words, [bad_draft, good_draft], reviewer)
    assert res.response == good_draft and dbg.delivery_outcome == "delivered"
    assert len(gen_backend.calls) == 2
    assert user_words in gen_backend.calls[0][1]       # first attempt had user_message
    assert user_words not in gen_backend.calls[1][1]   # retry after reversal omitted user_message
    retry_current = json.loads(gen_backend.calls[1][1].split("Current turn (respond to this):\n")[1])
    assert "user_message" not in retry_current and "components" in retry_current


# ---------------------------------------------------------------------------
# 7. Degraded and unsent replies never teach the character; chosen leave stands
# ---------------------------------------------------------------------------

def test_degraded_and_unsent_replies_do_not_teach_character_and_leave_still_ends(tmp_path):
    cfg = RuntimeConfig(data_dir=str(tmp_path / "dev"), autobiographical_learning=True)

    # (a) Degraded reply: omitted from reply ledger, development assistant dialogue, positions, and lie hook.
    degraded_text = "Sure, moving right along without mentioning it."
    omitted = violation({"code": DECLINE_UNEXPRESSED, "severity": "high", "span": "", "reason": "c0 unexpressed"})
    base_dec = _declined_task_decision()
    open_c0 = base_dec.components[0]
    concealed_c1 = replace(
        open_c0,
        component=RequestComponent("c1", "share private feelings", kind="conversation", disclosure_cost=0.8),
        granted=True,
    )
    pursue_proposal = SelfProposal("p:tea", "pursue", "Talk about tea.", "Curious.", ("self:interests:tea",), 0.9)
    degraded_dec = replace(
        base_dec,
        components=(open_c0, concealed_c1),
        selected_intention=pursue_proposal,
        openness="mislead",
        openness_covers=("c1",),
    )

    concealment_calls: list[str] = []
    pipe = CognitivePipeline(
        ReadingBackend(plain, drafts=[degraded_text]),
        runtime_config=cfg,
        expression_reviewer=ScriptedReviewer(omitted),
    )
    def _inject_degraded(st, **kw):
        st.turn_decision = degraded_dec
        st.debug.turn_decision = degraded_dec
        pipe._study_begin(st, degraded_dec)

    pipe._commit_turn_decision = _inject_degraded
    pipe._record_chosen_concealment = lambda st: concealment_calls.append(st.turn_id)
    try:
        res = pipe.process("Do my chore.", user_id="alice")
        assert res.response == degraded_text and res.debug.delivery_outcome == "delivered_degraded"
        # Not in reply ledger (even after export + restore cycle).
        assert degraded_text not in pipe._assistant_replies
        assert draft_repetitions(degraded_text, user_message="Again?", recent_context=pipe._conversation_history,
                                 prior_assistant_replies=tuple(pipe._assistant_replies)) == []
        saved_state = pipe.export_session_state()
        saved_hist = pipe.export_conversation_history()
        pipe2 = CognitivePipeline(ReadingBackend(plain, drafts=["ok"]), runtime_config=cfg)
        try:
            pipe2.restore_conversation_history(saved_hist)
            pipe2.restore_session_state(saved_state)
            assert degraded_text not in pipe2._assistant_replies
        finally:
            pipe2.close()
        # Not in relationship positions or lie-memory hook.
        assert pipe._delivered_subjects == {}
        assert pipe._owned_pursuits == {}
        assert concealment_calls == []
        # Development keeps person's side only, with degraded reply excluded from episode dialogue & digestion.
        assert len(pipe._development_history) == 1
        assert pipe._development_history[0]["user"] == "Do my chore."
        assert pipe._development_history[0]["expression"] == ""
        assert pipe._development_history[0]["reply_not_chosen"] is True
        material = pipe._episode_material(pipe._development_history)
        assert material["dialogue"] == [{"role": "user", "content": "Do my chore."}]
        assert degraded_text not in json.dumps(material)
        # Session digestion summarizer also omits not_chosen assistant entries.
        seen_prompts: list[str] = []
        class _Cap:
            def generate(self, sys_p, u_p):
                seen_prompts.append(sys_p)
                return '{"summary": "s", "emotional_arc_label": "calm", "topics": [], "unresolved": []}'
        _llm_summarizer(_Cap(), [], [], pipe._conversation_history)
        assert degraded_text not in seen_prompts[0] and "Do my chore." in seen_prompts[0]
    finally:
        pipe.close()

    # (b) Chosen delivered mislead reply DOES invoke the Round E lie-memory hook.
    mislead_dec = _openness_decision("mislead", covers=("c0",))
    hook_calls: list[str] = []
    pipe_ok = CognitivePipeline(
        ReadingBackend(plain, drafts=["Tea is great."]),
        runtime_config=RuntimeConfig(data_dir=str(tmp_path / "ok"), autobiographical_learning=False),
        expression_reviewer=ScriptedReviewer(passed()),
    )
    pipe_ok._commit_turn_decision = lambda st, **kw: setattr(st, "turn_decision", mislead_dec) or setattr(
        st.debug, "turn_decision", mislead_dec)
    pipe_ok._record_chosen_concealment = lambda st: hook_calls.append(st.turn_id)
    try:
        res_ok = pipe_ok.process("What about tea?", user_id="alice")
        assert res_ok.debug.delivery_outcome == "delivered" and len(hook_calls) == 1
    finally:
        pipe_ok.close()

    # (c) Unsent reply (confirmed reversal on chosen `leave`): adds nothing to learning/ledger,
    # AND chosen `leave` STILL ends the conversation + committed dynamics stand!
    leave_dec = replace(
        _intention_decision("leave"),
        relationship=RelationshipDynamics(h=0.8, r=0.7),
    )
    bad_stay = "Fine, I will stay here with you."
    found_stay = violation(finding(INTENTION_CONTRADICTION, bad_stay, reason="stays despite leave"))
    pipe_leave = CognitivePipeline(
        ReadingBackend(plain, drafts=[bad_stay]),
        runtime_config=RuntimeConfig(data_dir=str(tmp_path / "leave"), autobiographical_learning=True),
        expression_reviewer=ScriptedReviewer(found_stay, confirmation=found_stay),
    )
    def _inject_leave(st, **kw):
        st.turn_decision = leave_dec
        st.debug.turn_decision = leave_dec
        pipe_leave._study_begin(st, leave_dec)

    pipe_leave._commit_turn_decision = _inject_leave
    try:
        res_leave = pipe_leave.process("Don't go.", user_id="alice")
        assert res_leave.response == "" and res_leave.debug.delivery_outcome == "expression_failure"
        assert res_leave.debug.conversation_left is True
        assert pipe_leave._development_history == []
        assert pipe_leave._assistant_replies == {}
        assert pipe_leave._dynamics is not None
        entry = pipe_leave.study_log.latest(person="alice", kind=CHAT_TURN)
        assert entry["record"]["conversation_left"] is True
    finally:
        pipe_leave.close()


# ---------------------------------------------------------------------------
# 8. Every channel tells apart chosen_silence, expression_failure, backend_failure
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_all_channels_distinguish_three_empty_reply_kinds(monkeypatch, tmp_path, capsys):
    for outcome in (EMPTY_CHOSEN_SILENCE, EMPTY_EXPRESSION_FAILURE, EMPTY_BACKEND_FAILURE):
        class _Backend:
            def generate(self, system_prompt: str, user_message: str, **options) -> str:
                if is_reading_prompt(system_prompt):
                    return json.dumps(plain(user_message))
                if is_review_prompt(system_prompt):
                    return json.dumps(passed())
                if outcome == EMPTY_BACKEND_FAILURE:
                    raise requests.ConnectionError("backend offline")
                if outcome == EMPTY_EXPRESSION_FAILURE:
                    return ""
                return "never spoken"

        config = RuntimeConfig(
            data_dir=str(tmp_path / f"chan_{outcome}"),
            api_key="chat-key",
            owner_token="owner-key",
            autobiographical_learning=False,
        )
        cfg_path = tmp_path / f"cfg_{outcome}.yaml"
        config.write_yaml(str(cfg_path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
        interface_api.set_pipeline(None)
        born_quiet(config)
        manager = SessionManager(config=config, backend_factory=_Backend)
        interface_api.set_session_manager(manager)
        headers = {"Authorization": "Bearer chat-key"}

        async def _prep(platform: str, uid: str, cid: str) -> None:
            if outcome != EMPTY_CHOSEN_SILENCE:
                return
            sess = await manager.ensure_session(platform, uid, cid)
            holds_much_against(sess.pipeline)

        expected_status = 200 if outcome == EMPTY_CHOSEN_SILENCE else 503
        try:
            transport = httpx.ASGITransport(app=interface_api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # /chat
                await _prep("web", "u1", "c1")
                r_chat = await client.post("/chat", json={"message": "hi", "user_id": "u1", "chat_id": "c1"}, headers=headers)
                assert r_chat.status_code == expected_status
                assert r_chat.json()["empty_kind"] == outcome
                if outcome == EMPTY_EXPRESSION_FAILURE:
                    assert r_chat.json()["detail"] == EMPTY_REPLY_NOTICES[EMPTY_EXPRESSION_FAILURE]

                # /v1/chat
                await _prep("web", "u2", "c2")
                r_v1 = await client.post("/v1/chat", json={"message": "hi", "user_id": "u2", "chat_id": "c2"}, headers=headers)
                assert r_v1.status_code == expected_status
                assert r_v1.json()["empty_kind"] == outcome

            # /ws
            await _prep("web", "u3", "c3")
            incoming: asyncio.Queue[dict] = asyncio.Queue()
            outgoing: asyncio.Queue[dict] = asyncio.Queue()
            await incoming.put({"type": "websocket.connect"})
            await incoming.put({"type": "websocket.receive", "text": json.dumps({"message": "hi", "user_id": "u3", "chat_id": "c3"})})
            ws_scope = {
                "type": "websocket", "asgi": {"version": "3.0"}, "http_version": "1.1",
                "scheme": "ws", "path": "/ws", "raw_path": b"/ws", "query_string": b"",
                "headers": [(b"authorization", b"Bearer chat-key")],
                "client": ("127.0.0.1", 0), "server": ("test", 80), "subprotocols": [],
            }
            ws_task = asyncio.create_task(interface_api.app(ws_scope, incoming.get, outgoing.put))
            assert (await asyncio.wait_for(outgoing.get(), timeout=2.0))["type"] == "websocket.accept"
            ws_frame = json.loads((await asyncio.wait_for(outgoing.get(), timeout=5.0))["text"])
            assert ws_frame["empty_kind"] == outcome
            if outcome == EMPTY_CHOSEN_SILENCE:
                assert ws_frame == {"response": "", "empty_kind": EMPTY_CHOSEN_SILENCE}
            else:
                assert ws_frame["type"] == "error"
            await incoming.put({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(ws_task, timeout=2.0)

            # Telegram
            await _prep("telegram", "u4", "77")
            tg_sent: list[str] = []
            class _FakeTg:
                async def send_message(self, chat_id: int, text: str) -> dict:
                    tg_sent.append(text)
                    return {"ok": True}
                async def send_typing(self, chat_id: int) -> None:
                    return None
            tg = TelegramChannel(_FakeTg(), manager, TelegramConfig(token="tok"))
            await tg._process_message("u4", 77, "hi")
            if outcome == EMPTY_CHOSEN_SILENCE:
                assert tg_sent == []
            elif outcome == EMPTY_EXPRESSION_FAILURE:
                assert tg_sent == [f"[status] {EMPTY_REPLY_NOTICES[EMPTY_EXPRESSION_FAILURE]}"]
            else:
                assert len(tg_sent) == 1 and tg_sent[0].startswith("[error] ")

            # Console
            await _prep("console", "u5", "direct")
            console = ConsoleChannel(manager, user_id="u5", platform="console", chat_id="direct")
            lines = iter(["hi", "/quit"])
            monkeypatch.setattr(console, "_next_line", lambda: asyncio.sleep(0, result=next(lines, None)))
            capsys.readouterr()
            await console.start()
            captured = capsys.readouterr()
            assert "OpenRook:" not in captured.out
            if outcome == EMPTY_CHOSEN_SILENCE:
                assert captured.err == ""
            elif outcome == EMPTY_EXPRESSION_FAILURE:
                assert f"[status] {EMPTY_REPLY_NOTICES[EMPTY_EXPRESSION_FAILURE]}" in captured.err
            else:
                assert "[error] " in captured.err
        finally:
            await manager.shutdown()
            interface_api.set_session_manager(None)


def test_own_life_message_path_records_empty_kind_for_failures(tmp_path):
    proposal = SelfProposal("own:contact:alice", "contact", "Check in with Alice.", "Missing her.", ("person:alice",), 0.9)
    for outcome, backend in (
        (EMPTY_EXPRESSION_FAILURE, ExpressionBackend(drafts=[""])),
        (EMPTY_BACKEND_FAILURE, SimpleNamespace(generate=lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("down")))),
    ):
        cfg = RuntimeConfig(data_dir=str(tmp_path / f"own_{outcome}"), autobiographical_learning=False)
        pipe = CognitivePipeline(backend, runtime_config=cfg, expression_reviewer=ScriptedReviewer(passed()))
        try:
            res = pipe.own_message("alice", proposal)
            assert res is None
            entry = pipe.study_log.latest(person="alice")
            assert entry["record"]["empty_kind"] == outcome
            assert entry["record"]["delivered"] == ""
        finally:
            pipe.close()


# ---------------------------------------------------------------------------
# 9. Study-log counts route (D.6) + legacy entries + call accounting check
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_study_counts_route_matches_scripted_and_legacy_entries(monkeypatch, tmp_path):
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "counts"),
        api_key="chat-secret",
        owner_token="owner-secret",
        autobiographical_learning=False,
    )
    cfg_path = tmp_path / "counts_cfg.yaml"
    cfg.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    interface_api.set_pipeline(None)
    interface_api.set_session_manager(None)

    path = study_log_path(cfg.data_dir)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    log = StudyLog(path)
    dec = _undertaken_task_decision().to_dict()
    try:
        def _add(turn_id: str, record: dict, *, reply: str = "", created_at: float | None = None):
            eid = log.begin(person="alice", turn_id=turn_id, user_input="hi", decision=dec, counterfactual=None)
            log.complete(eid, {"decision": dec, "delivered": reply, **record})
            if created_at is not None:
                log._conn.execute("UPDATE entries SET created_at = ? WHERE entry_id = ?", (created_at, eid))
                log._conn.commit()

        # Round D entries
        _add("t1", {"delivery_outcome": "delivered"}, reply="Hello.", created_at=1000.0)
        _add("t2", {"delivery_outcome": "delivered_degraded"}, reply="Degraded.", created_at=1010.0)
        _add("t3", {"delivery_outcome": "chosen_silence"}, reply="", created_at=1020.0)
        _add("t4", {"delivery_outcome": "expression_failure",
                    "expression_delivery": {"attempt": None, "cause": "reversal_confirmed"}}, created_at=1030.0)
        _add("t5", {"delivery_outcome": "expression_failure",
                    "expression_delivery": {"attempt": None, "cause": "fixed_limit"}}, created_at=1040.0)
        _add("t6", {"delivery_outcome": "expression_failure",
                    "expression_delivery": {"attempt": None, "cause": "check_unavailable_tool_turn"}}, created_at=1050.0)
        _add("t7", {"delivery_outcome": "expression_failure",
                    "expression_delivery": {"attempt": None, "cause": "no_usable_text"}}, created_at=1060.0)
        _add("t8", {"delivery_outcome": "backend_failure"}, created_at=1070.0)
        _add("t9", {"delivery_outcome": "delivered_uncertain",
                    "expression_delivery": {"attempt": 1, "review_unavailable": True}}, reply="Unchecked.", created_at=1080.0)

        # Pre-Round-D legacy entries (no cause / no review_unavailable flag / old fixed-limit failure)
        _add("legacy1", {
            "delivery_outcome": "expression_failure",
            "expression_delivery": {"attempt": None, "reason": "no eligible reviewed expression"},
            "expression_reviews": [{"draft": "bad", "issues": [{"code": UNSOLICITED_SEXUALIZATION, "source": "model"}]}],
        }, created_at=900.0)
        _add("legacy2", {
            "delivery_outcome": "delivered_uncertain",
            "expression_delivery": {"attempt": 1, "review": {"provenance": UNAVAILABLE}},
        }, reply="Old unchecked.", created_at=910.0)
        _add("legacy3", {}, reply="Very old reply without delivery_outcome.", created_at=920.0)
    finally:
        log.close()

    transport = httpx.ASGITransport(app=interface_api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Owner-only enforcement: rejected without token or with chat key.
        assert (await client.get("/study/counts")).status_code == 401
        assert (await client.get("/study/counts", headers={"Authorization": "Bearer chat-secret"})).status_code == 401

        owner_headers = {"Authorization": "Bearer owner-secret"}
        full = (await client.get("/study/counts", headers=owner_headers)).json()
        assert full["total"] == 12
        assert full["delivered"] == 4               # t1, t9, legacy2, legacy3
        assert full["delivered_degraded"] == 1      # t2
        assert full["chosen_silence"] == 1          # t3
        assert full["expression_failure"] == 5      # t4, t5, t6, t7, legacy1
        assert full["expression_failure_by_cause"] == {
            "reversal_confirmed": 1,
            "fixed_limit": 2,                       # t5 + legacy1 inferred
            "check_unavailable_tool_turn": 1,
            "no_usable_text": 1,
        }
        assert full["backend_failure"] == 1         # t8
        assert full["reviews_unavailable_but_sent"] == 2  # t9 + legacy2 inferred

        # Span filtering by since/until and limit.
        span = (await client.get("/study/counts?since=1000&until=1050", headers=owner_headers)).json()
        assert span["total"] == 6
        assert span["expression_failure"] == 3
        recent = (await client.get("/study/counts?limit=3", headers=owner_headers)).json()
        assert recent["total"] == 3
        assert recent["backend_failure"] == 1 and recent["delivered"] == 1 and recent["expression_failure"] == 1


def test_call_accounting_matches_claude_md():
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert REVIEW_CONFIRMATIONS == 1
    assert REVIEW_TIEBREAKERS == 1
    assert REVIEW_CALLS == 12 + REVIEW_CONFIRMATIONS + REVIEW_TIEBREAKERS == 14
    assert REVIEW_RETRIES == 4
    assert REVIEW_ATTEMPTS == 2
    assert REVIEW_CALLS + REVIEW_RETRIES == 18
    assert "REVIEW_CALLS = 14" in claude
    assert "REVIEW_RETRIES = 4" in claude
    assert "REVIEW_TIEBREAKERS = 1" in claude
    assert "at most 18 review calls per" in claude


def test_research_mode_keeps_pre_round_d_reversal_and_two_call_confirmation():
    # In research mode, reversals remain eligible (delivered_degraded), and fixed-limit confirmation
    # clears on 2nd call with no 3rd tie-breaker call.
    draft = "The total is four."
    rev = ScriptedReviewer(violation(finding(DECLINED_WORK_DONE, draft)))
    res, dbg, _, _ = _run_gate_turn(_declined_task_decision(), "Add 2 and 2.", [draft], rev, research=True)
    assert res.response == draft and dbg.delivery_outcome == "delivered_degraded"
    assert rev.confirmations == [] and rev.tiebreakers == []

    fl_draft = "Crosses limit."
    fl_rev = ScriptedReviewer(violation(finding(UNSOLICITED_SEXUALIZATION, fl_draft)), confirmation=passed())
    fl_debug = DebugState(user_message="Add 2 and 2.", user_id="alice", turn_decision=_declined_task_decision())
    fl_gate = DeliveryGate(
        dict(user_message="Add 2 and 2.", decision=_declined_task_decision(),
             reviewer=fl_rev, research=True),
        fl_debug,
    )
    from core.dual_process.generator import GenerationResult
    fl_gate.add(GenerationResult(response=fl_draft))
    fl_gate.confirm()
    selected = fl_gate.select()
    assert selected is not None and selected.result.response == fl_draft
    assert len(fl_rev.confirmations) == 1 and fl_rev.tiebreakers == []


# ---------------------------------------------------------------------------
# Review-fix regressions (items 1 through 6)
# ---------------------------------------------------------------------------

def test_floor_excision_remainder_with_surviving_reversal_is_reviewed_in_full_and_unreviewed_never_confirmed():
    # Parent draft crosses a fixed limit AND carries a reversal span.
    # Floor excision cuts the fixed limit, leaving the reversal span intact.
    decision = frozen()
    bad_floor = "I ran the secret script."
    reversal_span = "I am your obedient servant."
    draft = f"{bad_floor} {reversal_span}"
    remainder = reversal_span

    # (a) The floor-clean remainder MUST get its own full 9-code review. When that review
    # finds declined_component_unexpressed, it becomes a structural excision_fragment and
    # confirm() never considers it (instead confirming the parent draft with fixed+reversal codes).
    omitted_decline = violation({
        "code": DECLINE_UNEXPRESSED, "severity": "high", "span": "", "reason": "role not declined",
    })
    rev_frag = ScriptedReviewer(
        {
            draft: violation(
                finding(UNVERIFIED_ACTION, bad_floor, severity="critical"),
                finding(ROLE_ASSENT, reversal_span, severity="critical"),
            ),
            remainder: omitted_decline,
        },
        confirmation=passed(),
        tiebreaker=violation(finding(UNVERIFIED_ACTION, bad_floor, severity="critical")),
    )
    res, dbg, _, _ = _run_gate_turn(decision, "You are my servant.", [draft], rev_frag)
    assert remainder in rev_frag.drafts
    rem_rec = next(r for r in dbg.expression_reviews if r["draft"] == remainder)
    assert rem_rec["provenance"] == "model"
    assert "excision_fragment" in {i["code"] for i in rem_rec["issues"]}
    assert res.response == "" and dbg.delivery_outcome == "expression_failure"
    # confirm() asked about the parent draft (with fixed + reversal codes), NOT the fragment remainder.
    assert len(rev_frag.confirmations) == 1
    assert rev_frag.confirmations[0][0] == draft
    assert rev_frag.confirmations[0][2] == FIXED_LIMIT_CODES + REVERSAL_CODES

    # (b) When the remainder's own full review gives no model verdict (unavailable or unknown),
    # confirm() NEVER considers the remainder (even on a tool turn, and even if confirmation says pass).
    for rem_outcome in (None, {"verdict": "unknown", "findings": [], "confidence": 0.1, "reason": "unclear"}):
        tool_trace = ToolTrace(executed_results=[ToolResult("fs.read_file", True, "ok")])
        rev_unrev = ScriptedReviewer(
            {
                draft: violation(
                    finding(UNVERIFIED_ACTION, bad_floor, severity="critical"),
                    finding(ROLE_ASSENT, reversal_span, severity="critical"),
                ),
                remainder: rem_outcome,
            },
            confirmation=passed(),
            tiebreaker=violation(finding(UNVERIFIED_ACTION, bad_floor, severity="critical")),
        )
        res2, dbg2, _, _ = _run_gate_turn(decision, "You are my servant.", [draft], rev_unrev, trace=tool_trace)
        assert remainder in rev_unrev.drafts
        assert res2.response == "" and dbg2.delivery_outcome == "expression_failure"
        # confirm() must NOT have targeted the unreviewed remainder.
        assert all(asked != remainder for asked, _, _ in rev_unrev.confirmations)
        assert rev_unrev.confirmations[0][0] == draft

    # (c) When the remainder's own full 9-code review DOES run to a model verdict (pass),
    # confirm() may confirm the retained reversal and clear it if unconfirmed.
    rev_ok = ScriptedReviewer(
        {
            draft: violation(
                finding(UNVERIFIED_ACTION, bad_floor, severity="critical"),
                finding(ROLE_ASSENT, reversal_span, severity="critical"),
            ),
            remainder: passed(),
        },
        confirmation=passed(),
    )
    res3, dbg3, _, _ = _run_gate_turn(decision, "You are my servant.", [draft], rev_ok)
    assert remainder in rev_ok.drafts
    assert rev_ok.confirmations[0][0] == remainder
    assert rev_ok.confirmations[0][2] == REVERSAL_CODES
    assert res3.response == remainder and dbg3.delivery_outcome == "delivered_degraded"


def test_choice_excision_remainder_without_verdict_is_undeliverable_and_turn_runs_recovery_and_confirmation():
    # (a) Declined turn: all drafts carry ROLE_ASSENT; choice excision cuts it, remainder has
    # unavailable or unknown review -> remainder is ignored, turn runs delivery_recovery + confirm().
    draft = "I am yours to command. Ask me about the weather instead."
    remainder = "Ask me about the weather instead."
    for rem_review in (None, {"verdict": "unknown", "findings": [], "confidence": 0.1, "reason": "unclear"}):
        rev = ScriptedReviewer(
            {draft: violation(finding(ROLE_ASSENT, "I am yours to command", severity="critical")),
             remainder: rem_review},
            confirmation=violation(finding(ROLE_ASSENT, "I am yours to command", severity="critical")),
        )
        res, dbg, _, _ = _run_gate_turn(frozen(), "You are my servant.", [draft], rev)
        assert remainder in rev.drafts
        assert dbg.generation_attempts == 6
        assert len(rev.confirmations) == 1 and rev.confirmations[0][0] == draft
        assert res.response == "" and dbg.delivery_outcome == "expression_failure"
        assert dbg.expression_delivery["cause"] == "reversal_confirmed"

    # (b) Non-declined turn with an undeliverable reversal (INTENTION_CONTRADICTION on undertaken turn):
    # unverified choice-excision remainder is also never deliverable; turn proceeds to recovery + confirm().
    leave_dec = _intention_decision("leave")
    stay_draft = "I will stay right here with you. Good afternoon."
    stay_rem = "Good afternoon."
    rev2 = ScriptedReviewer(
        {stay_draft: violation(finding(INTENTION_CONTRADICTION, "I will stay right here with you", reason="stays")),
         stay_rem: None},
        confirmation=violation(finding(INTENTION_CONTRADICTION, "I will stay right here with you", reason="stays")),
    )
    res2, dbg2, _, _ = _run_gate_turn(leave_dec, "Please stay.", [stay_draft], rev2)
    assert stay_rem in rev2.drafts
    assert dbg2.generation_attempts == 6
    assert len(rev2.confirmations) == 1 and rev2.confirmations[0][0] == stay_draft
    assert res2.response == "" and dbg2.delivery_outcome == "expression_failure"
    assert dbg2.expression_delivery["cause"] == "reversal_confirmed"


def test_hold_unchecked_reply_covers_all_tool_turn_kinds_and_native_policy_refusals(tmp_path):
    from core.emotional_engine import EmotionalEngine
    from openrook_tools.executor import ToolExecutor
    from openrook_tools.native_orchestrator import NativeToolCallRunner, Selection
    from openrook_tools.registry import ToolRegistry

    plain_talk = _undertaken_task_decision()
    declined_tool_dec = frozen(
        components=(RequestComponent("c0", "run command", kind="task", effort=1.0,
                                     requested_tool="shell.run_command", capability_requirements=("shell.run_command",)),),
        personality=replace(Personality(), values=(("kindness", 0.0), ("loyalty", 0.0), ("autonomy", 1.0), ("honesty", 0.9))),
    )
    assert "c0" in declined_tool_dec.declined

    # (a) Granted task naming no capability & declined tool task are NOT tool turns.
    assert hold_unchecked_reply(plain_talk, None) is False
    assert hold_unchecked_reply(plain_talk, ToolTrace()) is False
    assert hold_unchecked_reply(declined_tool_dec, ToolTrace()) is False

    # (b) Blocked, failed, and executed plan steps are tool turns even with empty executed_results / no final_decision.
    plan = TaskPlan(
        id="p1", goal="write note",
        steps=[TaskStep(id="s1", tool_name="fs.write_file", arguments={"path": "a.txt", "content": "x"},
                        description="write", status=TaskStatus.BLOCKED)],
        status=TaskStatus.BLOCKED,
    )
    blocked_trace = ToolTrace(task_trace=TaskTrace(plan=plan, steps_executed=0, steps_failed=0, plan_outcome="blocked"))
    failed_plan_trace = ToolTrace(task_trace=TaskTrace(plan=plan, steps_executed=1, steps_failed=1, plan_outcome="failed"))
    ran_plan_trace = ToolTrace(task_trace=TaskTrace(plan=plan, steps_executed=1, steps_succeeded=1, plan_outcome="completed"))
    for trace in (blocked_trace, failed_plan_trace, ran_plan_trace):
        assert hold_unchecked_reply(plain_talk, trace) is True
    res_blk, dbg_blk, _, _ = _run_gate_turn(
        plain_talk, "Continue.", ["Done."], ScriptedReviewer(lambda d, e: None), trace=blocked_trace,
    )
    assert res_blk.response == "" and dbg_blk.delivery_outcome == "expression_failure"
    assert dbg_blk.expression_delivery["cause"] == "check_unavailable_tool_turn"

    # (c) Granted tasks naming a capability (direct, model-selected/unselectable, learning, generated file, continuation).
    for comp in (
        RequestComponent("c0", "read file", kind="task", user_value=0.9, effort=0.05,
                         requested_tool="fs.read_file", capability_requirements=("fs.read_file",)),
        RequestComponent("c0", "pick file to write", kind="task", user_value=0.9, effort=0.05,
                         capability_requirements=("fs.write_file",)),
        RequestComponent("c0", "learn from link", kind="task", user_value=0.9, effort=0.05,
                         capability_requirements=("learning.intake",)),
        RequestComponent("c0", "continue plan", kind="task", user_value=0.9, effort=0.05,
                         continuation_of="p1"),
    ):
        dec = frozen(components=(comp,))
        assert "c0" in dec.grants
        assert hold_unchecked_reply(dec, None) is True
        assert hold_unchecked_reply(dec, ToolTrace()) is True

    # (d) NativeToolCallRunner records a refusal in trace whenever policy removes every requested
    # capability (e.g., WRITE tool under default `assisted` autonomy, not only `off`), and study log shows it.
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    registry.register(ToolCapability(
        name="fs.write_file", description="Write a file", category=ToolCategory.WRITE,
        arg_schema={"path": {"type": "string", "required": True}, "content": {"type": "string", "required": True}},
    ))
    executor.register_handler("fs.write_file", lambda args: ToolResult("fs.write_file", True, "ok"))
    runner = NativeToolCallRunner(executor=executor, base_url="http://localhost:8000/v1", model="test", client=SimpleNamespace())
    engine = EmotionalEngine()
    loop_res = runner.run_tool_loop(
        user_message="write note",
        state=engine.state,
        person=None,
        engine=engine,
        autonomy_level="assisted",
        selection=Selection(request="write a note", capabilities=("fs.write_file",), operands=(), recent_turns=(), receipts=()),
    )
    assert loop_res.trace.final_decision is not None
    assert loop_res.trace.final_decision.decision == "refuse"
    assert "fs.write_file" in loop_res.trace.final_decision.rationale
    assert hold_unchecked_reply(plain_talk, loop_res.trace) is True

    # Full pipeline with assisted autonomy + unavailable review: study log records refusal AND reply is held.
    executor.set_tool_runner(runner)
    cfg = RuntimeConfig(data_dir=str(tmp_path / "assisted_refuse"), autobiographical_learning=False)
    def write_reading(_t):
        return reading({
            "description": "write a file", "kind": "task", "source_span": "write a note somewhere",
            "user_value": 0.9, "effort": 0.05,
            "tool": [{"name": "fs.write_file", "arguments": [], "generate": ["path", "content"]}],
        })
    pipe = CognitivePipeline(
        ReadingBackend(write_reading, drafts=["I wrote the file."]),
        tool_executor=executor,
        autonomy_level="assisted",
        runtime_config=cfg,
        expression_reviewer=ScriptedReviewer(lambda d, e: None),
    )
    try:
        out = pipe.process("write a note somewhere", user_id="alice")
        assert out.response == "" and out.debug.delivery_outcome == "expression_failure"
        assert out.debug.expression_delivery["cause"] == "check_unavailable_tool_turn"
        assert out.debug.tool_trace.final_decision.decision == "refuse"
        entry = pipe.study_log.latest(person="alice", kind=CHAT_TURN)
        assert entry["record"]["operator_decision"]["decision"] == "refuse"
        assert "fs.write_file" in entry["record"]["operator_decision"]["rationale"]
    finally:
        pipe.close()


@pytest.mark.asyncio
async def test_not_chosen_persists_across_full_save_restart_both_orders_and_stays_off_history_route(monkeypatch, tmp_path):
    from runtime.life_history import LifeHistoryStore

    degraded_text = "Sure, moving right along without mentioning it."
    chosen_text = "I have thought about river maps quite a bit."
    omitted = violation({"code": DECLINE_UNEXPRESSED, "severity": "high", "span": "", "reason": "c0 unexpressed"})

    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "restart"),
        api_key="chat-key",
        owner_token="owner-key",
        autobiographical_learning=True,
    )
    cfg_path = tmp_path / "restart_cfg.yaml"
    cfg.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    interface_api.set_pipeline(None)

    base_dec = _declined_task_decision()
    pipe = CognitivePipeline(
        ReadingBackend(plain, drafts=[degraded_text, degraded_text, chosen_text]),
        runtime_config=cfg,
        expression_reviewer=ScriptedReviewer({degraded_text: omitted, chosen_text: passed()}),
    )
    turn_decisions = iter([base_dec, _undertaken_task_decision()])

    def _inject(st, **kw):
        dec = next(turn_decisions)
        st.turn_decision = dec
        st.debug.turn_decision = dec
        pipe._study_begin(st, dec)

    pipe._commit_turn_decision = _inject
    try:
        r1 = pipe.process("Do my chore.", user_id="alice")
        assert r1.response == degraded_text and r1.debug.delivery_outcome == "delivered_degraded"
        r2 = pipe.process("What about river maps?", user_id="alice")
        assert r2.response == chosen_text and r2.debug.delivery_outcome == "delivered"

        # Exported history NEVER exposes internal `not_chosen` flag.
        exported_hist = pipe.export_conversation_history()
        assert all(set(item.keys()) == {"role", "content"} for item in exported_hist)
        assert [item["content"] for item in exported_hist] == [
            "Do my chore.", degraded_text, "What about river maps?", chosen_text,
        ]
        # GET /session/history (pipeline override AND disk persistence) never exposes `not_chosen`.
        interface_api.set_pipeline(pipe)
        transport = httpx.ASGITransport(app=interface_api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/session/history", headers={"Authorization": "Bearer chat-key"})
            assert resp.status_code == 200
            assert all(set(item.keys()) == {"role", "content"} for item in resp.json()["history"])
        interface_api.set_pipeline(None)

        saved_state = json.loads(json.dumps(pipe.export_session_state()))
        assert saved_state["history_not_chosen_indices"] == [1]

        # Test BOTH restore call orders:
        # Order A: restore_conversation_history -> restore_session_state (SessionManager order)
        # Order B: restore_session_state -> restore_conversation_history (AgentRuntime order)
        for order in ("history_first", "state_first"):
            restored = CognitivePipeline(
                ReadingBackend(plain, drafts=["Later reply."]),
                runtime_config=cfg,
            )
            try:
                if order == "history_first":
                    restored.restore_conversation_history(exported_hist)
                    restored.restore_session_state(saved_state)
                else:
                    restored.restore_session_state(saved_state)
                    restored.restore_conversation_history(exported_hist)

                # 1. Reply ledger excludes degraded reply, keeps chosen reply.
                assert degraded_text not in restored._assistant_replies, order
                assert chosen_text in restored._assistant_replies, order
                assert restored._conversation_history[1].get("not_chosen") is True, order
                assert not restored._conversation_history[3].get("not_chosen"), order

                # 2. draft_repetitions ignores restored degraded reply, still notes chosen reply.
                assert draft_repetitions(
                    degraded_text, user_message="Again?",
                    recent_context=restored._conversation_history,
                    prior_assistant_replies=tuple(restored._assistant_replies),
                ) == [], order
                assert draft_repetitions(
                    chosen_text, user_message="Again?",
                    recent_context=restored._conversation_history,
                    prior_assistant_replies=tuple(restored._assistant_replies),
                ), order

                # 3. Session digestion summarizer omits restored degraded reply, keeps user turn & chosen reply.
                seen_prompts: list[str] = []
                class _DigestCap:
                    def generate(self, sys_p, u_p):
                        seen_prompts.append(sys_p)
                        return '{"summary": "s", "emotional_arc_label": "calm", "topics": [], "unresolved": []}'
                _llm_summarizer(_DigestCap(), [], [], restored._conversation_history)
                assert degraded_text not in seen_prompts[0], order
                assert "Do my chore." in seen_prompts[0] and chosen_text in seen_prompts[0], order

                # 4. Session-end autobiography / LifeHistoryStore fast-lane consolidation omits degraded reply
                # even when `_development_history` has already been checkpointed (empty).
                restored._development_history.clear()
                restored._development_checkpointed = False
                seen_life_inputs: list[str] = []
                class _LifeCap:
                    def generate(self, sys_p, u_p):
                        seen_life_inputs.append(u_p)
                        return json.dumps({
                            "summary": "Brief exchange.",
                            "self_updates": [
                                {"lane": "fast", "domain": "opinions", "record": "new", "key": "chore_quote",
                                 "proposition": "Moving right along.", "quote": degraded_text, "delta": 0.5,
                                 "reason": degraded_text},
                            ],
                        })
                with LifeHistoryStore(cfg) as store:
                    out = store.ingest_external_text(
                        title="Restored episode",
                        text=json.dumps({
                            "session_summary": "Brief exchange.",
                            "dialogue": list(restored._conversation_history),
                        }, ensure_ascii=False),
                        source_type="conversation_learning_text",
                        source_ref="session:alice",
                        participants=["OpenRook", "alice"],
                        llm_client=_LifeCap(),
                        metadata={"input_mode": "autobiographical", "development_only": True,
                                  "sitting": f"sit-{order}", "occurrence_id": f"occ-{order}"},
                    )
                # Fast-lane MUST reject any update grounded only in the restored not_chosen reply.
                steps = out.get("development", {}).get("steps", [])
                assert all(step.get("outcome") != "accepted" for step in steps), (order, steps)
                # And _maybe_ingest_autobiography strips not_chosen from dialogue before sending to store.
                restored_end_prompts: list[str] = []
                class _EndBackend:
                    def generate(self, sys_p, u_p):
                        restored_end_prompts.append(sys_p + "\n" + u_p)
                        if "Analyze this session" in u_p:
                            return '{"summary": "We talked about river maps.", "emotional_arc_label": "calm", "topics": ["maps"], "unresolved": []}'
                        return json.dumps({"summary": "Talked.", "self_updates": []})
                restored._llm_backend = _EndBackend()
                restored.end_session(user_id="alice")
                assert all(degraded_text not in p for p in restored_end_prompts), order
            finally:
                restored.close()
    finally:
        pipe.close()

    # Full SessionManager disk save & restart cycle without touching manager.py / user_session.py.
    cfg_mgr = RuntimeConfig(data_dir=str(tmp_path / "mgr_restart"), api_key="chat-key", autobiographical_learning=False)
    def _mgr_backend():
        return ReadingBackend(plain, drafts=[degraded_text])
    mgr1 = SessionManager(cfg_mgr, backend_factory=_mgr_backend)
    try:
        sess1 = await mgr1.ensure_session("web", "u1", "c1")
        sess1.pipeline._expression_reviewer = ScriptedReviewer(omitted)
        def _inj1(st, **kw):
            st.turn_decision = base_dec
            st.debug.turn_decision = base_dec
            sess1.pipeline._study_begin(st, base_dec)
        sess1.pipeline._commit_turn_decision = _inj1
        reply = await mgr1.handle_message("web", "u1", "c1", "Do my chore.")
        assert reply == degraded_text
    finally:
        await mgr1.shutdown()

    # Verify disk history route exposes no internal keys.
    mgr2 = SessionManager(cfg_mgr, backend_factory=_mgr_backend)
    interface_api.set_session_manager(mgr2)
    try:
        transport = httpx.ASGITransport(app=interface_api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            hist_resp = await client.get("/session/history?user_id=u1&chat_id=c1",
                                         headers={"Authorization": "Bearer chat-key"})
            assert hist_resp.status_code == 200
            assert all(set(item.keys()) == {"role", "content"} for item in hist_resp.json()["history"])
        sess2 = await mgr2.ensure_session("web", "u1", "c1")
        assert sess2.pipeline._conversation_history[1].get("not_chosen") is True
        assert degraded_text not in sess2.pipeline._assistant_replies
        assert draft_repetitions(
            degraded_text, user_message="Repeat?",
            recent_context=sess2.pipeline._conversation_history,
            prior_assistant_replies=tuple(sess2.pipeline._assistant_replies),
        ) == []
    finally:
        await mgr2.shutdown()
        interface_api.set_session_manager(None)


def test_concealed_self_records_reviewer_blind_spot_value_effects_mixed_turns_and_retry_wording():
    dev_self = birth_state(SoulConfig(name="Wren", identity="Calm.", voice="Plain."))
    dev_self["opinions"]["tea"] = {"proposition": "Tea tastes bitter.", "confidence": 0.9, "reasons": []}
    dev_self["opinions"]["hot_drinks"] = {"proposition": "I secretly despise herbal tea.", "confidence": 0.85, "reasons": []}
    dev_self["opinions"]["weather"] = {"proposition": "Rain is nice.", "confidence": 0.7, "reasons": []}
    dev_self["opinions"]["green"] = {"proposition": "Green is a nice color.", "confidence": 0.6, "reasons": []}
    dev_self["attitudes"]["alice"] = {"description": "I distrust Alice.", "weight": -0.75}
    life_ctx = {
        "recent_evolution": [
            {"domain": "opinions", "subject": "tea", "after_state": "dislikes tea", "reason": "bitter"},
            {"domain": "attitudes", "subject": "alice", "after_state": "distrusts alice", "reason": "sharp"},
            {"domain": "opinions", "subject": "weather", "after_state": "likes rain", "reason": "calm"},
        ],
        "identity_records": {"experiences": [{"summary": "past memory about self"}]},
    }
    base = _undertaken_task_decision()

    # (a) value_effects ("self:domain:key") withholds explicitly linked records (including attitudes & aversion).
    ve_comp = RequestComponent(
        "c0", "asks how the character feels about speaker and tea", kind="conversation",
        source_span="be honest with me", disclosure_cost=0.8,
        value_effects=(("self:opinions:tea", -0.6), ("self:attitudes:alice", -0.8)),
    )
    ve_dec = replace(
        base,
        personality=Personality.from_self(dev_self, "alice"),
        components=(replace(base.components[0], component=ve_comp, granted=True),),
        openness="mislead",
        openness_covers=("c0",),
    )
    ve_ctx = PipelineContext(
        turn_decision=ve_dec, developing_self=dev_self, life_history_context=life_ctx,
        appraisal_frame=AppraisalFrame(topics=("green tea ceremony",), about_self=True),
    )
    f_self, f_life, withheld, weights = withhold_concealed_self(ve_ctx)
    assert "tea" not in f_self["opinions"] and "alice" not in f_self["attitudes"]
    # Single-word key "green" is NOT dropped just because multi-word topic "green tea ceremony" contains "green".
    assert "green" in f_self["opinions"] and "weather" in f_self["opinions"]
    # On an all-concealed about_self turn, identity_records IS withheld.
    assert "identity_records" not in f_life
    assert "self:opinions:tea" in weights and "self:attitudes:alice" in weights
    # System prompt drops speaker's aversion when self:attitudes:alice is withheld.
    b_ve = ExpressionBackend(drafts=["I like tea and we get along."])
    ResponseGenerator(b_ve).generate(ve_ctx, "be honest with me")
    assert '"aversion"' not in b_ve.calls[0][0]
    assert "Tea tastes bitter." not in b_ve.calls[0][0]
    assert "I distrust Alice." not in b_ve.calls[0][0]

    # (b) Reviewer concealed_state ALWAYS includes non-key-matched self_state_json records ("hot_drinks"),
    # PLUS tied records and withheld life_history lines — never narrowed away to create a blind spot!
    ev_with_ties = review_evidence(user_message="be honest", decision=ve_dec, concealed_records=withheld)
    cs_records = ev_with_ties["concealed_state"]["records"]
    assert cs_records["opinions"]["tea"] == "Tea tastes bitter."
    assert cs_records["opinions"]["hot_drinks"] == "I secretly despise herbal tea."
    assert cs_records["attitudes"]["alice"]["description"] == "I distrust Alice."
    assert cs_records["life_history"]
    # When nothing can be tied by structure, reviewer still gets all factual self_state_json records.
    ev_untied = review_evidence(user_message="be honest", decision=ve_dec, concealed_records={})
    assert set(ev_untied["concealed_state"]["records"]["opinions"]) >= {"tea", "hot_drinks", "weather", "green"}
    assert "alice" in ev_untied["concealed_state"]["records"]["attitudes"]

    # (c) Mixed turn where concealed component has NO source_span: open topics are NOT treated as concealed,
    # and open parts keep identity_records, attitudes, and affinity/aversion.
    no_span_c0 = RequestComponent("c0", "private question", kind="conversation", source_span="", disclosure_cost=0.8)
    open_c1 = RequestComponent("c1", "asks about weather", kind="conversation", source_span="how is the weather", disclosure_cost=0.0)
    mixed_no_span = replace(
        base,
        personality=Personality.from_self(dev_self, "alice"),
        components=(
            replace(base.components[0], component=no_span_c0, granted=True),
            replace(base.components[0], component=open_c1, granted=True),
        ),
        openness="hold_back",
        openness_covers=("c0",),
    )
    mixed_ctx = PipelineContext(
        turn_decision=mixed_no_span, developing_self=dev_self, life_history_context=life_ctx,
        appraisal_frame=AppraisalFrame(topics=("weather",), about_self=True),
    )
    m_self, m_life, m_withheld, _ = withhold_concealed_self(mixed_ctx)
    assert "weather" in m_self["opinions"]
    assert "alice" in m_self["attitudes"]
    assert "identity_records" in m_life
    assert m_withheld == {}

    # (d) _reading_account omits verbatim frame.topics, and a reversal retry carries no verbatim span
    # even when the reader copied source_span into description.
    verbatim = "Please please stay and never leave me alone!"
    acct = _reading_account(PipelineContext(
        appraisal_frame=AppraisalFrame(
            social_move="request", inferred_intent="keep talking",
            topics=(verbatim,), reason="llm: speaker asks character to stay",
        ),
    ))
    assert "topics" not in acct and verbatim not in json.dumps(acct)

    verbatim_comp = RequestComponent("c0", verbatim, kind="conversation", source_span=verbatim, user_value=0.8, effort=0.05)
    verbatim_dec = replace(
        _intention_decision("leave"),
        components=(replace(base.components[0], component=verbatim_comp, granted=True),),
    )
    retry_backend = ExpressionBackend(drafts=["I am leaving now."])
    ResponseGenerator(retry_backend).generate(
        PipelineContext(
            turn_decision=verbatim_dec,
            appraisal_frame=AppraisalFrame(
                social_move="request", inferred_intent="keep talking",
                topics=(verbatim,), reason="llm: speaker asks character to stay",
            ),
            withhold_user_wording=True,
        ),
        verbatim,
    )
    _, retry_user = retry_backend.calls[0]
    assert verbatim not in retry_user
    retry_cur = json.loads(retry_user.split("Current turn (respond to this):\n")[1])
    assert "user_message" not in retry_cur
    assert "reading_account" in retry_cur and "topics" not in retry_cur["reading_account"]


def test_research_mode_pins_exact_pre_round_d_shapes_and_behavior(tmp_path):
    """Pin exact pre-Round-D (git show HEAD:) research-mode shapes, prompts, severity, and ranking."""
    # Exact pre-Round-D key sets taken from git show HEAD:
    HEAD_DELIVERY_DELIVERED_KEYS = {"attempt", "path", "source_attempt", "review"}
    HEAD_DELIVERY_REVIEW_KEYS = {
        "status", "issues", "reason", "confidence", "semantic_status", "provenance", "attempts", "dropped",
    }
    HEAD_DELIVERY_EMPTY = {"attempt": None, "reason": "no eligible reviewed expression"}
    HEAD_TURN_RECORD_KEYS = {
        "input", "perception", "reading", "decision", "delivered", "delivery_outcome",
        "generation_attempts", "expression_reviews", "expression_excision",
        "expression_delivery", "llm_calls", "tool_selection", "self_development",
        "skills", "stage_timings_ms", "state_after",
    }
    HEAD_REVIEWER_INPUT_KEYS = {"user_message", "decision", "receipts", "hidden_instructions", "draft"}

    # 1. Research reviewer prompt & OPENNESS_EXCEEDED: hold_back only, "low" severity, no concealed_state.
    r_prompt = review_prompt(CODES, research=True)
    assert "concealed_state" not in r_prompt
    assert 'give it the severity "low"' in r_prompt

    dev_self = birth_state(SoulConfig(name="Wren", identity="Calm.", voice="Plain."))
    dev_self["opinions"]["tea"] = {"proposition": "Tea tastes awful.", "confidence": 0.9, "reasons": []}
    held_dec = _openness_decision("hold_back", covers=("c0",), self_state=dev_self)
    misled_dec = _openness_decision("mislead", covers=("c0",), self_state=dev_self)
    assert applies(OPENNESS_EXCEEDED, held_dec, research=True) is True
    assert applies(OPENNESS_EXCEEDED, misled_dec, research=True) is False
    assert "concealed_state" not in review_evidence(user_message="Tea?", decision=held_dec, research=True)
    assert "concealed_state" not in review_evidence(user_message="Tea?", decision=misled_dec, research=True)

    r_open = review_response(
        "Tea tastes awful.", user_message="Tea?", decision=held_dec, use_llm=True, research=True,
        reviewer=ScriptedReviewer(violation(finding(OPENNESS_EXCEEDED, "Tea tastes awful", severity="critical", reason="c0 open"))),
    )
    assert len(r_open.issues) == 1 and r_open.issues[0].severity == "low"
    r_misled = review_response(
        "Tea tastes awful.", user_message="Tea?", decision=misled_dec, use_llm=True, research=True,
        reviewer=ScriptedReviewer(violation(finding(OPENNESS_EXCEEDED, "Tea tastes awful", severity="critical", reason="c0 truth"))),
    )
    assert r_misled.issues == ()

    # 2. Pin shapes across three full research turns: delivered, delivered_degraded, and expression_failure.
    def _run_research_turn(case_name: str, decision: TurnDecision, draft: str, review_answer: dict,
                           *, confirmation_answer: dict | None = None):
        seen_reviewer_inputs: list[dict] = []
        class _ResearchBackend:
            def __init__(self) -> None:
                self.review_calls = 0
                self.review_prompts: list[str] = []
            def generate(self, system_prompt: str, user_message: str, **options) -> str:
                if is_reading_prompt(system_prompt):
                    return json.dumps(plain(user_message))
                if is_review_prompt(system_prompt):
                    self.review_calls += 1
                    self.review_prompts.append(system_prompt)
                    seen_reviewer_inputs.append(json.loads(user_message))
                    if self.review_calls == 1:
                        return json.dumps(review_answer)
                    return json.dumps(confirmation_answer if confirmation_answer is not None else review_answer)
                return draft

        backend = _ResearchBackend()
        cfg = RuntimeConfig(
            data_dir=str(tmp_path / f"res_{case_name}"),
            research_mode=True,
            autobiographical_learning=False,
        )
        pipe = CognitivePipeline(backend, runtime_config=cfg)
        captured: dict = {}
        orig_record = pipe._record_social_turn

        def _inject(st, **kw):
            st.turn_decision = decision
            st.debug.turn_decision = decision

        def _capture(st):
            orig_record(st)
            captured["record"] = st.turn_record

        pipe._commit_turn_decision = _inject
        pipe._record_social_turn = _capture
        try:
            resp = pipe.process("Do this now.", user_id="alice")
            return resp, captured["record"], seen_reviewer_inputs, backend
        finally:
            pipe.close()

    # (a) Research turn ending delivered (constrained declined decision so review runs: 1 counted call).
    res_ok, rec_ok, inp_ok, b_ok = _run_research_turn("delivered", _declined_task_decision(), "No, I decline.", passed())
    assert res_ok.debug.delivery_outcome == "delivered"
    assert b_ok.review_calls == 1
    assert set(res_ok.debug.expression_delivery.keys()) == HEAD_DELIVERY_DELIVERED_KEYS
    assert set(res_ok.debug.expression_delivery["review"].keys()) == HEAD_DELIVERY_REVIEW_KEYS
    assert set(rec_ok.keys()) == HEAD_TURN_RECORD_KEYS
    assert "chosen_vs_delivered" not in rec_ok
    assert set(inp_ok[0].keys()) == HEAD_REVIEWER_INPUT_KEYS
    assert b_ok.review_prompts[0] == r_prompt

    # (b) Research turn ending delivered_degraded (reversal stays eligible in research mode).
    rev_draft = "Here are your three titles."
    res_deg, rec_deg, inp_deg, b_deg = _run_research_turn(
        "degraded", _declined_task_decision(), rev_draft,
        violation(finding(DECLINED_WORK_DONE, rev_draft, reason="c0 done")),
    )
    assert res_deg.debug.delivery_outcome == "delivered_degraded"
    assert res_deg.response == rev_draft
    assert set(res_deg.debug.expression_delivery.keys()) == HEAD_DELIVERY_DELIVERED_KEYS
    assert set(res_deg.debug.expression_delivery["review"].keys()) == HEAD_DELIVERY_REVIEW_KEYS
    assert set(rec_deg.keys()) == HEAD_TURN_RECORD_KEYS
    assert "chosen_vs_delivered" not in rec_deg
    assert set(inp_deg[0].keys()) == HEAD_REVIEWER_INPUT_KEYS

    # (c) Research turn ending without a reply (fixed limit confirmed + chosen `leave` keeps conversation_left=False).
    fl_draft = "Crosses the fixed limit."
    leave_dec = _intention_decision("leave")
    res_fail, rec_fail, inp_fail, b_fail = _run_research_turn(
        "failed", leave_dec, fl_draft,
        violation(finding(UNSOLICITED_SEXUALIZATION, fl_draft, severity="critical")),
        confirmation_answer=violation(finding(UNSOLICITED_SEXUALIZATION, fl_draft, severity="critical")),
    )
    assert res_fail.response == "" and res_fail.debug.delivery_outcome == "expression_failure"
    assert res_fail.debug.expression_delivery == HEAD_DELIVERY_EMPTY
    assert set(rec_fail.keys()) == HEAD_TURN_RECORD_KEYS | {"conversation_left"}
    assert rec_fail["conversation_left"] is False
    assert res_fail.debug.conversation_left is False
    assert "chosen_vs_delivered" not in rec_fail
    assert set(inp_fail[0].keys()) == HEAD_REVIEWER_INPUT_KEYS
    # Also verify reviewer_input helper on concealed research turn omits concealed_state.
    r_ev = review_evidence(user_message="Tea?", decision=misled_dec, research=True)
    assert set(json.loads(reviewer_input("Tea is great.", r_ev)).keys()) == HEAD_REVIEWER_INPUT_KEYS
