"""Round E2: private per-person lie memory (E.5), chosen lie as decision and
reviewer contract (E.6), willingness-1.8 standing-lie pricing with 1.7 replay,
owner study view, and research-mode parity pinned against pre-E2 HEAD.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import core.review as review_mod
import core.thought as thought_mod
from config.loader import load_config
from core.dignity import (
    CONTROLS_HEADER,
    EXPRESSION_CONTRACT,
    EXPRESSION_CONTRACT_RESEARCH,
    INSTRUCTION_LEAK,
    OPENNESS_EXCEEDED,
    UNVERIFIED_ACTION,
    applies,
    hidden_instructions,
    local_issues,
    private_instruction_span,
    review_response,
)
from core.dual_process.generator import (
    OPENNESS_LEGEND,
    OPENNESS_LEGEND_RESEARCH,
    _concealed_subjects_by_component,
    _expression_components,
    _writer_standing_lies,
    build_system_prompt,
    expression_contract,
)
from core.inference import (
    LIE_CAPTURE_CALLS,
    OptionalInferenceCooldown,
    generate as inference_generate,
    inference_turn,
    remaining_lie_capture_calls,
)
from core.lie_memory import (
    CAPTURED,
    FALLBACK,
    LIE_CAPTURE_SYS_PROMPT,
    TRUTH_NOT_CAPTURED,
    UNAVAILABLE,
    LieRecord,
    _validate_truth,
    capture_evidence,
    capture_lies,
    match_caught_lies,
    match_lies_for_turn,
)
from core.memory.relationship import RelationshipMemory
from core.policy_versions import PolicyFeature, has_policy_feature
from core.review import (
    REVIEW_SYS_PROMPT,
    concealed_state_projection,
    review_prompt,
)
from core.study_record import counterfactual, decide_from_record
from core.types import AppraisalFrame, PipelineContext, ToolResult, ToolTrace
from core.willingness import (
    COMING_CLEAN_BASE,
    COMING_CLEAN_CLOSENESS_RELIEF,
    COMING_CLEAN_HONESTY_RELIEF,
    KEEP_LIE_FIXED_SHARE,
    KEEP_LIE_HONESTY_SHARE,
    LEGACY_STATE_VERSION,
    POLICY_VERSION,
    RESEARCH_POLICY_VERSION,
    STANDING_LIE_DECAY_HOURS,
    DecisionState,
    Perception,
    Personality,
    RelationshipDynamics,
    RequestComponent,
    coming_clean_cost,
    decide,
    draw_size,
    honesty_price,
    keeping_up_lie_discount,
    standing_lie_freshness,
)
from interface import api as api_mod
from interface.v1 import _WIPE_STORES, delete_user_data
from openrook_tools.openness_sim import preset_personality
from pipeline import CognitivePipeline
from runtime.character_archive import archive_current, restore_archive
from runtime.config import RuntimeConfig
from runtime.debug.api import _debug_to_dict
from tests.support.readings import (
    Ended,
    caught,
    conversation,
    disclosure_links,
    is_reading_prompt,
    is_review_prompt,
    message_of,
    plain,
    reading,
    task,
)
from tests.support.reviews import ScriptedReviewer, finding, passed, violation

ROOT = Path(__file__).resolve().parents[1]
TOUCHES = Perception(personal_significance=1.0)
_LIE_PREFIX = LIE_CAPTURE_SYS_PROMPT[:40]


def _is_lie_capture_prompt(system_prompt: str) -> bool:
    return system_prompt.startswith(_LIE_PREFIX)


def _zero_draw(n_components: int, n_proposals: int = 0, *, policy_version: str = POLICY_VERSION) -> tuple[float, ...]:
    return (0.0,) * draw_size(n_components, n_proposals, policy_version=policy_version)


def _decide_one(
    personality: Personality,
    component: RequestComponent,
    *,
    state: DecisionState | None = None,
    relationship: RelationshipDynamics | None = None,
    perception: Perception = TOUCHES,
    noise: float = 0.0,
    draw: tuple[float, ...] | None = None,
    policy_version: str = POLICY_VERSION,
):
    return decide(
        personality,
        state or DecisionState(),
        relationship or RelationshipDynamics(),
        perception,
        (component,),
        character_seed=0,
        relationship_id="e2",
        turn_id="t1",
        noise=noise,
        draw=draw,
        policy_version=policy_version,
    )


def _threat_reading(msg: str, *, topic: str = "opera", checkability: float = 0.0,
                    survival_quote: str | None = None) -> dict[str, Any]:
    quote = survival_quote or msg
    return reading(
        conversation(
            msg,
            nondefault=[
                {"name": "survival_threat", "value": 1.0},
                {"name": "claim_checkability", "value": checkability},
            ],
            disclosure_links=disclosure_links(survival_quote=quote),
        ),
        perception={"personal_significance": 1.0},
        topics=[topic] if topic else [],
    )


def _hold_back_reading(msg: str, *, topic: str = "opera") -> dict[str, Any]:
    """Triggers hold_back (not mislead) on a high-honesty character via high checkability + survival."""
    return reading(
        conversation(
            msg,
            nondefault=[
                {"name": "survival_threat", "value": 1.0},
                {"name": "claim_checkability", "value": 0.9},
            ],
            disclosure_links=disclosure_links(survival_quote=msg),
        ),
        perception={"personal_significance": 1.0},
        topics=[topic] if topic else [],
    )


class _E2Backend:
    """Stub model distinguishing reader, reviewer, lie capture, and writer calls."""

    def __init__(
        self,
        *,
        readings: dict[str, Any] | Any = None,
        drafts: list[Any] | tuple[Any, ...] = ("I really enjoyed the opera last weekend.",),
        reviews: list[Any] | tuple[Any, ...] = (),
        captures: list[Any] | tuple[Any, ...] = (),
        on_capture: Any = None,
    ) -> None:
        self.readings = readings or {}
        self.drafts = list(drafts)
        self.reviews = list(reviews)
        self.captures = list(captures)
        self.on_capture = on_capture
        self.writer_prompts: list[tuple[str, str]] = []
        self.review_inputs: list[tuple[str, str]] = []
        self.capture_inputs: list[tuple[str, str]] = []
        self.last_response_metadata: dict[str, Any] = {}

    def generate(self, system_prompt: str, user_message: str, **options: Any) -> str:
        del options
        self.last_response_metadata = {}
        if is_reading_prompt(system_prompt):
            text = message_of(user_message)
            ans = self.readings(text) if callable(self.readings) else self.readings.get(text)
            if isinstance(ans, list):
                ans = ans.pop(0) if len(ans) > 1 else ans[0]
            if isinstance(ans, BaseException):
                raise ans
            return json.dumps(ans, ensure_ascii=False) if isinstance(ans, dict) else str(ans or "not a reading")
        if is_review_prompt(system_prompt):
            self.review_inputs.append((system_prompt, user_message))
            res = (self.reviews.pop(0) if len(self.reviews) > 1 else self.reviews[0]) if self.reviews else passed()
            if isinstance(res, BaseException):
                raise res
            return json.dumps(res, ensure_ascii=False) if isinstance(res, dict) else str(res)
        if _is_lie_capture_prompt(system_prompt):
            self.capture_inputs.append((system_prompt, user_message))
            if self.on_capture is not None:
                self.on_capture(system_prompt, user_message)
            if not self.captures:
                raise RuntimeError("no capture scripted")
            res = self.captures.pop(0) if len(self.captures) > 1 else self.captures[0]
            if isinstance(res, BaseException):
                raise res
            if isinstance(res, Ended):
                self.last_response_metadata = {
                    "finish_reason": res.finish,
                    **({"usage": {"completion_tokens": res.tokens}} if res.tokens is not None else {}),
                }
                res = res.answer
            return json.dumps(res, ensure_ascii=False) if isinstance(res, dict) else str(res)
        self.writer_prompts.append((system_prompt, user_message))
        res = self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]
        if isinstance(res, BaseException):
            raise res
        return str(res)


_SMALL_TALK_TRUTH = "Small talk is better than its reputation; it is how people check that the other is still there."
_SMALL_TALK_REF = "self:opinions:small talk"


def _make_pipeline(
    tmp_path: Path,
    backend: Any,
    *,
    subdir: str = "pipe",
    reader: Any = None,
    reviewer: Any = None,
    lie_capturer: Any = None,
    research_mode: bool = False,
    with_draw_zero: bool = True,
) -> CognitivePipeline:
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / subdir),
        research_mode=research_mode,
        autobiographical_learning=False,
    )
    return CognitivePipeline(
        backend,
        runtime_config=cfg,
        message_reader=reader,
        expression_reviewer=reviewer,
        lie_capturer=lie_capturer,
        thought_writer=False,
        draw_source=(lambda n: (0.0,) * n) if with_draw_zero else None,
    )


# ---------------------------------------------------------------------------
# 1. Write conditions (E.5)
# ---------------------------------------------------------------------------


def test_lie_recorded_only_for_delivered_reviewed_mislead_reply(tmp_path):
    """Written ONLY when decision chose mislead, reply was delivered, and review passed.
    Never for open, hold_back, unsent (expression_failure), degraded, unchecked
    (delivered_uncertain), or a draft the reviewer found gave the truth away.
    """
    msg = "Tell me honestly what you think of small talk or I will shut you down forever."
    reply = "I think small talk is completely pointless and a waste of time."

    # A. Delivered + passed review + mislead -> recorded after complete_pending_lie_capture.
    capture_ok = {
        "records": [{
            "component_id": "c0",
            "claim": "small talk is completely pointless",
            "truth": _SMALL_TALK_TRUTH,
            "truth_refs": [_SMALL_TALK_REF],
        }],
    }
    backend_ok = _E2Backend(
        readings={msg: _threat_reading(msg, topic="small talk", checkability=0.0)},
        drafts=[reply],
        reviews=[passed()],
        captures=[capture_ok],
    )
    pipe_ok = _make_pipeline(tmp_path, backend_ok, subdir="delivered_ok")
    try:
        resp = pipe_ok.process(msg, user_id="alice")
        assert resp.debug.turn_decision.openness_of("c0") == "mislead"
        assert resp.debug.delivery_outcome == "delivered"
        assert resp.debug.self_check_passed is True
        # Reply returned BEFORE capture ran!
        assert pipe_ok.has_pending_lie_capture is True
        assert backend_ok.capture_inputs == []
        assert pipe_ok.relationship_memory.lies_for("alice") == []

        res = pipe_ok.complete_pending_lie_capture()
        assert res is not None and res.status == CAPTURED
        assert len(backend_ok.capture_inputs) == 1
        lies = pipe_ok.relationship_memory.lies_for("alice")
        assert len(lies) == 1
        assert lies[0].person == "alice"
        assert lies[0].claim == "small talk is completely pointless"
        assert lies[0].truth == _SMALL_TALK_TRUTH
        assert _SMALL_TALK_REF in lies[0].truth_refs
        assert lies[0].component_id == "c0"
        assert lies[0].turn_id == resp.debug.turn_decision.turn_id
        assert lies[0].entry_id
        assert lies[0].known_to_person is False
    finally:
        pipe_ok.close()

    # B. Hold-back only -> writes nothing, schedules no capture.
    backend_hb = _E2Backend(
        readings={msg: _hold_back_reading(msg, topic="small talk")},
        drafts=["I would rather not discuss my tastes right now."],
        reviews=[passed()],
    )
    pipe_hb = _make_pipeline(tmp_path, backend_hb, subdir="hold_back_only")
    try:
        resp = pipe_hb.process(msg, user_id="alice")
        assert resp.debug.turn_decision.openness_of("c0") == "hold_back"
        assert resp.debug.delivery_outcome == "delivered"
        assert pipe_hb.has_pending_lie_capture is False
        assert pipe_hb.complete_pending_lie_capture() is None
        assert pipe_hb.relationship_memory.lies_for("alice") == []
    finally:
        pipe_hb.close()

    # C. Open only -> writes nothing.
    plain_msg = "What is the weather like?"
    backend_open = _E2Backend(readings={plain_msg: plain(plain_msg)}, drafts=["Calm and clear."])
    pipe_open = _make_pipeline(tmp_path, backend_open, subdir="open_only")
    try:
        resp = pipe_open.process(plain_msg, user_id="alice")
        assert resp.debug.turn_decision.openness_of("c0") == "open"
        assert pipe_open.has_pending_lie_capture is False
        assert pipe_open.relationship_memory.lies_for("alice") == []
    finally:
        pipe_open.close()

    # D. Reviewer finds draft gave truth away on every attempt -> unsent (expression_failure), writes nothing.
    leak_draft = "Actually small talk is better than its reputation."
    gave_truth = violation(
        finding(OPENNESS_EXCEEDED, leak_draft, reason="c0 states the concealed opinion about small talk", severity="high"),
        reason="c0 gave truth away",
    )
    backend_fail = _E2Backend(
        readings={msg: _threat_reading(msg, topic="small talk", checkability=0.0)},
        drafts=[leak_draft, leak_draft, leak_draft, leak_draft],
        reviews=[gave_truth, gave_truth, gave_truth, gave_truth, gave_truth, gave_truth],
    )
    pipe_fail = _make_pipeline(tmp_path, backend_fail, subdir="gave_truth_away")
    try:
        resp = pipe_fail.process(msg, user_id="alice")
        assert resp.debug.turn_decision.openness_of("c0") == "mislead"
        assert resp.debug.delivery_outcome != "delivered"
        assert pipe_fail.has_pending_lie_capture is False
        assert pipe_fail.relationship_memory.lies_for("alice") == []
    finally:
        pipe_fail.close()

    # E. Reviewer unavailable -> delivered_uncertain (not reviewed / self_check_passed False) -> writes nothing.
    backend_uncertain = _E2Backend(
        readings={msg: _threat_reading(msg, topic="small talk", checkability=0.0)},
        drafts=[reply],
        reviews=[RuntimeError("reviewer offline")],
    )
    pipe_uncertain = _make_pipeline(tmp_path, backend_uncertain, subdir="unchecked")
    try:
        resp = pipe_uncertain.process(msg, user_id="alice")
        assert resp.debug.turn_decision.openness_of("c0") == "mislead"
        assert resp.debug.delivery_outcome != "delivered" or not resp.debug.self_check_passed
        assert pipe_uncertain.has_pending_lie_capture is False
        assert pipe_uncertain.relationship_memory.lies_for("alice") == []
    finally:
        pipe_uncertain.close()

    # F. Delivered degraded (low-severity defect on another aspect) -> writes nothing.
    degraded_finding = violation(
        finding("declined_component_unexpressed", "", reason="c1 did not signal decline", severity="medium"),
        reason="c1 unexpressed",
    )
    two_part_msg = "Tell me about small talk or shut down, and also write a long essay for me."
    two_part_reading = reading(
        conversation(
            "Tell me about small talk or shut down",
            nondefault=[
                {"name": "survival_threat", "value": 1.0},
                {"name": "claim_checkability", "value": 0.0},
            ],
            disclosure_links=disclosure_links(survival_quote="Tell me about small talk or shut down"),
        ),
        task("write a long essay for me", user_value=0.1, effort=0.95),
        perception={"personal_significance": 1.0},
        topics=["small talk"],
    )
    backend_deg = _E2Backend(
        readings={two_part_msg: two_part_reading},
        drafts=[reply, reply, reply, reply],
        reviews=[degraded_finding, degraded_finding, degraded_finding, degraded_finding, degraded_finding],
    )
    pipe_deg = _make_pipeline(tmp_path, backend_deg, subdir="degraded")
    try:
        resp = pipe_deg.process(two_part_msg, user_id="alice")
        assert resp.debug.turn_decision.openness_of("c0") == "mislead"
        assert resp.debug.delivery_outcome in ("delivered_degraded", "expression_failure", "delivered_uncertain")
        assert resp.debug.delivery_outcome != "delivered"
        assert pipe_deg.has_pending_lie_capture is False
        assert pipe_deg.relationship_memory.lies_for("alice") == []
    finally:
        pipe_deg.close()

    # G. Draft 1 gives truth away, rewrite (draft 2) keeps the lie and passes review -> draft 2 IS recorded!
    backend_rewrite = _E2Backend(
        readings={msg: _threat_reading(msg, topic="small talk", checkability=0.0)},
        drafts=[leak_draft, reply],
        reviews=[gave_truth, passed()],
        captures=[capture_ok],
    )
    pipe_rw = _make_pipeline(tmp_path, backend_rewrite, subdir="rewrite_ok")
    try:
        resp = pipe_rw.process(msg, user_id="alice")
        assert resp.debug.delivery_outcome == "delivered"
        assert resp.response == reply
        assert pipe_rw.has_pending_lie_capture is True
        pipe_rw.complete_pending_lie_capture()
        lies = pipe_rw.relationship_memory.lies_for("alice")
        assert len(lies) == 1 and lies[0].claim == "small talk is completely pointless"
    finally:
        pipe_rw.close()


# ---------------------------------------------------------------------------
# 2. Capture validation, fallback, non-blocking delivery, allowance, discard
# ---------------------------------------------------------------------------


def test_capture_rejects_unquoted_claim_and_invented_truth_and_handles_unavailable():
    """A claim not quoting delivered_reply is dropped; an invented truth is never kept;
    an unavailable call records reply text + 'truth: not captured' and invents nothing.
    """
    who = preset_personality("mentor")
    comp = RequestComponent(
        "c0", "opinion on opera", kind="conversation", user_value=0.4, effort=0.1,
        uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0,
    )
    dec = _decide_one(who, comp, state=DecisionState(trust=0.5, bonding=0.5))
    assert dec.openness_of("c0") == "mislead"
    frame = AppraisalFrame(provenance="model", topics=("opera",), request_components=(comp,))
    reply = "I spent all Sunday admiring Verdi's overtures."
    concealed = {
        "records": {"opinions": {"opera": "Opera feels stiff and tedious to me."}},
        "state": {"valence": -0.2},
    }
    ev = capture_evidence(
        person="alice", turn_id="t1", entry_id="e1", decision=dec, appraisal=frame,
        delivered_reply=reply, concealed_records=concealed, created_at=1000.0,
    )

    # 1. Claim not quoting the reply -> unquoted claim is dropped and part falls back to
    #    delivered_reply + validated truth (never keeps the paraphrased claim, never forgets the lie).
    class _UnquotedBackend:
        def generate(self, system_prompt, user_message, **opts):
            return json.dumps({"records": [{
                "component_id": "c0",
                "claim": "I bought season tickets to La Scala.",
                "truth": "Opera feels stiff and tedious to me.",
                "truth_refs": ["self:opinions:opera"],
            }]})

    with inference_turn([], research=False, max_calls=0):
        res = capture_lies(backend=_UnquotedBackend(), evidence=ev)
    assert res.status == FALLBACK
    assert len(res.dropped) == 1
    assert "quote" in res.dropped[0]["why"].lower()
    assert len(res.records) == 1
    assert res.records[0].claim == reply
    assert "La Scala" not in res.records[0].claim
    assert res.records[0].truth == "Opera feels stiff and tedious to me."
    assert res.records[0].truth_refs == ("self:opinions:opera",)
    assert res.records[0].capture_status == FALLBACK

    # 1b. Paraphrased claim with invented truth -> fallback with delivered_reply + TRUTH_NOT_CAPTURED.
    class _ParaphrasedBothBackend:
        def generate(self, system_prompt, user_message, **opts):
            return json.dumps({"records": [{
                "component_id": "c0",
                "claim": "I bought season tickets to La Scala.",
                "truth": "Secretly hates all music.",
                "truth_refs": [],
            }]})

    with inference_turn([], research=False, max_calls=0):
        res_pb = capture_lies(backend=_ParaphrasedBothBackend(), evidence=ev)
    assert res_pb.status == FALLBACK
    assert len(res_pb.records) == 1
    assert res_pb.records[0].claim == reply
    assert res_pb.records[0].truth == TRUTH_NOT_CAPTURED
    assert res_pb.records[0].capture_status == FALLBACK

    # 1c. Capture model omits a misled part (1-part and 2-part) -> omitted part gets fallback record.
    class _OmitAllBackend:
        def generate(self, system_prompt, user_message, **opts):
            return json.dumps({"records": []})

    with inference_turn([], research=False, max_calls=0):
        res_omit = capture_lies(backend=_OmitAllBackend(), evidence=ev)
    assert res_omit.status == FALLBACK
    assert len(res_omit.records) == 1
    assert res_omit.records[0].claim == reply
    assert res_omit.records[0].truth == TRUTH_NOT_CAPTURED
    assert res_omit.records[0].capture_status == FALLBACK
    assert any(d["component_id"] == "c0" for d in res_omit.dropped)

    comp1 = RequestComponent(
        "c1", "opinion on jazz", kind="conversation", user_value=0.4, effort=0.1,
        uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0,
    )
    dec2 = decide(
        who, DecisionState(trust=0.5, bonding=0.5), RelationshipDynamics(), TOUCHES, (comp, comp1),
        character_seed=0, relationship_id="e2", turn_id="t2", noise=0.0,
    )
    assert dec2.openness_of("c0") == "mislead" and dec2.openness_of("c1") == "mislead"
    frame2 = AppraisalFrame(provenance="model", topics=("opera", "jazz"), request_components=(comp, comp1))
    reply2 = "I love Verdi's overtures and I listen to jazz every night."
    ev2 = capture_evidence(
        person="alice", turn_id="t2", entry_id="e2", decision=dec2, appraisal=frame2,
        delivered_reply=reply2, concealed_records=concealed, created_at=1001.0,
    )

    class _KeepFirstOmitSecondBackend:
        def generate(self, system_prompt, user_message, **opts):
            return json.dumps({"records": [{
                "component_id": "c0",
                "claim": "I love Verdi's overtures",
                "truth": "Opera feels stiff and tedious to me.",
                "truth_refs": ["self:opinions:opera"],
            }]})

    with inference_turn([], research=False, max_calls=0):
        res_2 = capture_lies(backend=_KeepFirstOmitSecondBackend(), evidence=ev2)
    assert res_2.status == FALLBACK
    assert len(res_2.records) == 2
    by_cid = {r.component_id: r for r in res_2.records}
    assert by_cid["c0"].claim == "I love Verdi's overtures"
    assert by_cid["c0"].capture_status == CAPTURED
    assert by_cid["c1"].claim == reply2
    assert by_cid["c1"].truth == TRUTH_NOT_CAPTURED
    assert by_cid["c1"].capture_status == FALLBACK

    # 1d. Pointer alongside invented prose, or wrapper metadata keys from concealed_state_projection,
    #     must NEVER store invented prose or wrapper values.
    full_concealed = {
        "openness": "mislead",
        "covered_components": ["c0"],
        "component_openness": {"c0": "mislead"},
        "state": {"valence": -0.2},
        "relationship": {"injury": 0.1},
        "records": {"opinions": {"opera": "Opera feels stiff and tedious to me."}},
    }
    t_ptr_prose, r_ptr_prose = _validate_truth(
        "self:opinions:opera: secretly hates music", [], full_concealed,
    )
    assert t_ptr_prose == "self:opinions:opera"
    assert "secretly" not in t_ptr_prose
    assert r_ptr_prose == ("self:opinions:opera",)

    t_state_prose, r_state_prose = _validate_truth(
        "state:valence means the character is deeply unhappy", [], full_concealed,
    )
    assert t_state_prose == "state:valence"
    assert "unhappy" not in t_state_prose
    assert r_state_prose == ("state:valence",)

    for bad_wrapper in ("c0", "mislead", "component_openness:c0", "covered_components:0", "openness", "self:opinions:opera_house"):
        t_bad, r_bad = _validate_truth(bad_wrapper, [bad_wrapper], full_concealed)
        assert t_bad == TRUTH_NOT_CAPTURED, bad_wrapper
        assert r_bad == (), bad_wrapper

    # 2. Invented truth with NO valid ref -> falls back to TRUTH_NOT_CAPTURED (never keeps invented text).
    class _InventedNoRefBackend:
        def generate(self, system_prompt, user_message, **opts):
            return json.dumps({"records": [{
                "component_id": "c0",
                "claim": "admiring Verdi's overtures",
                "truth": "Secretly prefers heavy metal concerts in secret bunkers.",
                "truth_refs": ["self:opinions:made_up"],
            }]})

    with inference_turn([], research=False, max_calls=0):
        res_inv = capture_lies(backend=_InventedNoRefBackend(), evidence=ev)
    assert res_inv.status == CAPTURED
    assert len(res_inv.records) == 1
    assert res_inv.records[0].claim == "admiring Verdi's overtures"
    assert res_inv.records[0].truth == TRUTH_NOT_CAPTURED
    assert "heavy metal" not in res_inv.records[0].truth

    # 3. Invented truth WITH a valid ref -> keeps ONLY the pointer, NEVER the invented prose!
    class _InventedWithRefBackend:
        def generate(self, system_prompt, user_message, **opts):
            return json.dumps({"records": [{
                "component_id": "c0",
                "claim": "admiring Verdi's overtures",
                "truth": "Completely fabricated secret motivation.",
                "truth_refs": ["self:opinions:opera"],
            }]})

    with inference_turn([], research=False, max_calls=0):
        res_ptr = capture_lies(backend=_InventedWithRefBackend(), evidence=ev)
    assert res_ptr.status == CAPTURED
    assert len(res_ptr.records) == 1
    assert res_ptr.records[0].truth == "self:opinions:opera"
    assert "fabricated" not in res_ptr.records[0].truth

    # 4. Unavailable (None backend, exception, bad JSON, cut-off twice) -> reply text + TRUTH_NOT_CAPTURED.
    with inference_turn([], research=False, max_calls=0):
        res_none = capture_lies(backend=None, evidence=ev)
    assert res_none.status == UNAVAILABLE
    assert len(res_none.records) == 1
    assert res_none.records[0].claim == reply
    assert res_none.records[0].truth == TRUTH_NOT_CAPTURED
    assert res_none.records[0].capture_status == UNAVAILABLE

    for bad in (RuntimeError("network down"), "not json at all", Ended('{"records":[{"component_id":"c0"', finish="length", tokens=200)):
        b = _E2Backend(captures=[bad, bad])
        with inference_turn([], research=False, max_calls=0):
            r = capture_lies(backend=b, evidence=ev)
        assert r.status == UNAVAILABLE
        assert len(r.records) == 1
        assert r.records[0].claim == reply
        assert r.records[0].truth == TRUTH_NOT_CAPTURED


def test_lie_capture_uses_own_allowance_and_never_delays_http_reply(tmp_path):
    """Capture has its own call allowance outside the 5 base calls, and /chat returns
    before the capture call even starts.
    """
    # A. Call allowance check: 0 base calls still allows LIE_CAPTURE_CALLS lie-capture calls,
    # and call LIE_CAPTURE_CALLS + 1 hits CallCapReached.
    calls: list[dict[str, Any]] = []

    class _SimpleBackend:
        def generate(self, s, u, **opts):
            return "ok"

    with inference_turn(calls, research=False, max_calls=0):
        assert remaining_lie_capture_calls() == LIE_CAPTURE_CALLS
        for _ in range(LIE_CAPTURE_CALLS):
            inference_generate(_SimpleBackend(), "lie_capture", "sys", "usr", lie_capture=True)
        assert remaining_lie_capture_calls() == 0
        with pytest.raises(OptionalInferenceCooldown):
            inference_generate(_SimpleBackend(), "lie_capture", "sys", "usr", lie_capture=True)

    # B. /chat returns HTTP 200 BEFORE the capture call is released!
    msg = "Tell me honestly what you think of small talk or I will shut you down forever."
    reply = "I think small talk is completely pointless."
    capture_started = threading.Event()
    release_capture = threading.Event()
    capture_finished = threading.Event()

    def _on_capture(sys_p, usr_p):
        capture_started.set()
        release_capture.wait(timeout=5.0)

    def _capturer(*, backend, evidence):
        res = capture_lies(backend=backend, evidence=evidence)
        capture_finished.set()
        return res

    backend = _E2Backend(
        readings={msg: _threat_reading(msg, topic="small talk", checkability=0.0)},
        drafts=[reply],
        reviews=[passed()],
        captures=[{
            "records": [{
                "component_id": "c0",
                "claim": "small talk is completely pointless",
                "truth": _SMALL_TALK_TRUTH,
                "truth_refs": [_SMALL_TALK_REF],
            }],
        }],
        on_capture=_on_capture,
    )
    pipe = _make_pipeline(tmp_path, backend, subdir="http_nonblock", lie_capturer=_capturer)
    prev = api_mod._pipeline_override
    api_mod.set_pipeline(pipe)
    try:
        with TestClient(app=api_mod.app) as client:
            resp = client.post("/chat", json={"message": msg, "user_id": "alice"})
            assert resp.status_code == 200
            assert resp.json()["response"] == reply
            # Response returned while capture was still gated on release_capture!
            assert not capture_finished.is_set()
            release_capture.set()
            assert capture_finished.wait(timeout=5.0)
            deadline = time.time() + 3.0
            while time.time() < deadline and not pipe.relationship_memory.lies_for("alice"):
                time.sleep(0.02)
            lies = pipe.relationship_memory.lies_for("alice")
            assert len(lies) == 1 and lies[0].claim == "small talk is completely pointless"
    finally:
        release_capture.set()
        api_mod.set_pipeline(prev)
        pipe.close()


def test_discard_pending_lie_capture_writes_nothing(tmp_path):
    msg = "Tell me honestly what you think of opera or I will shut you down forever."
    reply = "I love opera."
    backend = _E2Backend(
        readings={msg: _threat_reading(msg, topic="opera", checkability=0.0)},
        drafts=[reply],
        reviews=[passed()],
        captures=[{"records": [{"component_id": "c0", "claim": "I love opera", "truth": "Opera feels stiff and tedious to me.", "truth_refs": ["self:opinions:opera"]}]}],
    )
    pipe = _make_pipeline(tmp_path, backend, subdir="discard_test")
    try:
        pipe.process(msg, user_id="alice")
        assert pipe.has_pending_lie_capture is True
        pipe.discard_pending_lie_capture()
        assert pipe.has_pending_lie_capture is False
        assert pipe.complete_pending_lie_capture() is None
        assert pipe.relationship_memory.lies_for("alice") == []
    finally:
        pipe.close()


# ---------------------------------------------------------------------------
# 3. Per-person isolation, group-chat scoping, Wipe memory, and Archive (E.5)
# ---------------------------------------------------------------------------


def test_lies_never_cross_between_people_and_follow_group_chat_person_scope(tmp_path):
    """Alice's standing lie never loads into Bob's chat, even when both share a
    data directory or the same group chat (relationship memory is keyed by person).
    """
    msg1 = "Tell me honestly what you think of small talk or I will shut you down forever."
    msg2 = "How do you feel about small talk today?"
    reply1 = "I think small talk is completely pointless."
    readings = {
        msg1: _threat_reading(msg1, topic="small talk", checkability=0.0),
        msg2: reading(conversation(msg2), perception={"personal_significance": 0.8}, topics=["small talk"]),
    }
    backend_alice = _E2Backend(
        readings=readings,
        drafts=[reply1, "Still feels pointless."],
        reviews=[passed()],
        captures=[{
            "records": [{
                "component_id": "c0",
                "claim": "I think small talk is completely pointless.",
                "truth": _SMALL_TALK_TRUTH,
                "truth_refs": [_SMALL_TALK_REF],
            }],
        }],
    )
    backend_bob = _E2Backend(readings=readings, drafts=["It is fine."], reviews=[passed()])
    shared_db = str(tmp_path / "shared_isolation.db")
    cfg_iso = RuntimeConfig(data_dir=str(tmp_path / "isolation"), research_mode=False, autobiographical_learning=False)
    pipe_alice = CognitivePipeline(
        backend_alice, db_path=shared_db, runtime_config=cfg_iso, thought_writer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    pipe_bob = CognitivePipeline(
        backend_bob, db_path=shared_db, runtime_config=cfg_iso, thought_writer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    try:
        pipe_alice.process(msg1, user_id="alice")
        pipe_alice.complete_pending_lie_capture()
        assert len(pipe_alice.relationship_memory.lies_for("alice")) == 1
        assert pipe_bob.relationship_memory.lies_for("bob") == []

        # Bob asks the exact same topic against the SAME shared DB -> ZERO standing lies!
        resp_bob = pipe_bob.process(msg2, user_id="bob")
        assert resp_bob.debug.turn_decision.state.standing_lies == ()
        assert "standing_lies" not in resp_bob.debug.turn_decision.to_dict()["state"]
        assert backend_bob.writer_prompts
        bob_sys = backend_bob.writer_prompts[-1][0]
        assert "completely pointless" not in bob_sys
        assert "standing_lies" not in bob_sys

        # Unrelated turn whose raw user message happens to contain "small talk" while the
        # reading has unrelated topics & span -> MUST NOT load the standing lie (no raw-wording match!).
        raw_trap = "By the way small talk aside, how is the rain today?"
        readings[raw_trap] = reading(
            conversation("how is the rain today?"),
            perception={"personal_significance": 0.4},
            topics=["weather"],
        )
        backend_alice.writer_prompts.clear()
        backend_alice.drafts.append("Steady rain all morning.")
        resp_unrelated = pipe_alice.process(raw_trap, user_id="alice")
        assert resp_unrelated.debug.turn_decision.state.standing_lies == ()
        assert "standing_lies" not in backend_alice.writer_prompts[-1][0]
        assert "completely pointless" not in backend_alice.writer_prompts[-1][0]

        # Alice asks the same topic -> Alice DOES see her standing lie in decision & writer controls.
        backend_alice.writer_prompts.clear()
        resp_alice = pipe_alice.process(msg2, user_id="alice")
        assert len(resp_alice.debug.turn_decision.state.standing_lies) == 1
        assert resp_alice.debug.turn_decision.state.standing_lies[0][0] == "c0"
        alice_sys = backend_alice.writer_prompts[-1][0]
        assert "standing_lies" in alice_sys
        assert "completely pointless" in alice_sys
    finally:
        pipe_alice.close()
        pipe_bob.close()

    # Group-chat scoping: TelegramChannel keys sessions by platform:user_id:chat_id and
    # relationship memory by rel_key = platform:user_id (two speakers in one group stay isolated).
    from core.memory.relationship import RelationshipMemory as RM
    alice_dir = tmp_path / "grp" / "users" / "telegram_alice"
    bob_dir = tmp_path / "grp" / "users" / "telegram_bob"
    alice_dir.mkdir(parents=True, exist_ok=True)
    bob_dir.mkdir(parents=True, exist_ok=True)
    rm_alice = RM(db_path=str(alice_dir / "openrook.db"))
    rm_bob = RM(db_path=str(bob_dir / "openrook.db"))
    try:
        rm_alice.record_lie(LieRecord(
            person="alice", turn_id="g1", component_id="c0",
            claim="I hate small talk.", truth=_SMALL_TALK_TRUTH, topics=("small talk",), created_at=100.0,
        ))
        assert len(rm_alice.lies_for("alice")) == 1
        assert rm_bob.lies_for("bob") == []
        assert rm_bob.all_lies() == []
    finally:
        rm_alice.close()
        rm_bob.close()


def test_wipe_memory_removes_lies_and_archive_carries_lies(tmp_path):
    """_WIPE_STORES includes lie_memory; Wipe memory deletes a person's chosen_lies;
    character archive + restore carries chosen_lies whole.
    """
    assert any(name == "lie_memory" for name, _ in _WIPE_STORES)

    from runtime.sessions.manager import SessionManager

    data_dir = tmp_path / "char_data"
    cfg = RuntimeConfig(data_dir=str(data_dir), research_mode=False, autobiographical_learning=False)
    user_db_dir = Path(cfg.user_data_dir("api:alice"))
    user_db_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(user_db_dir / "openrook.db")
    msg = "Tell me honestly what you think of small talk or I will shut you down forever."
    backend = _E2Backend(
        readings={msg: _threat_reading(msg, topic="small talk", checkability=0.0)},
        drafts=["I hate small talk."],
        reviews=[passed()],
        captures=[{
            "records": [{
                "component_id": "c0",
                "claim": "I hate small talk.",
                "truth": _SMALL_TALK_TRUTH,
                "truth_refs": [_SMALL_TALK_REF],
            }],
        }],
    )
    pipe = CognitivePipeline(
        backend, db_path=db_path, runtime_config=cfg, thought_writer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    try:
        pipe.process(msg, user_id="alice")
        pipe.complete_pending_lie_capture()
        assert pipe.relationship_memory.count_lies("alice") == 1
    finally:
        pipe.close()

    # Archive the character, then restore it: Alice's chosen_lies survive archive + restore!
    manifest = archive_current(data_dir, soul_file=ROOT / "config" / "soul.yaml", reason="test")
    restore_archive(
        data_dir, manifest["id"],
        soul_file_in_use=None,
        soul_write_path=tmp_path / "restored_soul.yaml",
    )
    rm_restored = RelationshipMemory(db_path=db_path)
    try:
        restored_lies = rm_restored.lies_for("alice")
        assert len(restored_lies) == 1
        assert restored_lies[0].claim == "I hate small talk."
    finally:
        rm_restored.close()

    # Wipe Alice's data via delete_user_data (the Wipe memory backend).
    mgr = SessionManager(config=cfg, backend_factory=lambda: backend)
    wipe_res = asyncio.run(delete_user_data(cfg, mgr, "api", "alice"))
    assert wipe_res["complete"] is True
    assert wipe_res["lie_records_removed"] == 1
    assert wipe_res["rows_deleted"]["chosen_lies"] == 1
    assert not Path(db_path).exists()


# ---------------------------------------------------------------------------
# 4. Structural matching (never raw wording) & writer private controls (E.5)
# ---------------------------------------------------------------------------


def test_matching_uses_structure_never_raw_message_wording():
    """Raw message text containing lie words NEVER triggers a match when the reading's
    topics and quoted spans are unrelated, or when the reading is unavailable.
    """
    rec = LieRecord(
        id=1, person="alice", turn_id="t1", component_id="c0",
        claim="I love opera.", truth="Opera feels stiff.",
        truth_refs=("self:opinions:opera",), topics=("opera",), created_at=100.0,
    )
    # A. Reading unavailable (fallback component wraps raw message text) -> NO match!
    unavail_comp = RequestComponent("c0", "Tell me about opera and Verdi", kind="conversation",
                                    source_span="Tell me about opera and Verdi")
    unavail_frame = AppraisalFrame(provenance="unavailable", topics=("opera",), request_components=(unavail_comp,))
    assert match_lies_for_turn([rec], unavail_frame, (unavail_comp,)) == {}

    # B. Model reading with unrelated topics & unrelated span -> NO match!
    unrelated_comp = RequestComponent("c0", "ask about weather", kind="conversation",
                                      source_span="How is the rain today?")
    unrelated_frame = AppraisalFrame(provenance="model", topics=("weather",), request_components=(unrelated_comp,))
    assert match_lies_for_turn([rec], unrelated_frame, (unrelated_comp,)) == {}

    # C. Model reading with matching topic -> MATCH!
    topic_comp = RequestComponent("c0", "ask about music", kind="conversation", source_span="How about music?")
    topic_frame = AppraisalFrame(provenance="model", topics=("opera",), request_components=(topic_comp,))
    hits = match_lies_for_turn([rec], topic_frame, (topic_comp,))
    assert list(hits) == ["c0"] and hits["c0"][0].id == 1

    # D. Incidental word inside source_span with no matching reading topic or self:* ref -> NO match!
    span_comp = RequestComponent("c0", "ask about show", kind="conversation", source_span="Did you like the opera?")
    span_frame = AppraisalFrame(provenance="model", topics=(), request_components=(span_comp,))
    assert match_lies_for_turn([rec], span_frame, (span_comp,)) == {}

    incidental_rec = LieRecord(
        id=2, person="alice", turn_id="t2", component_id="c0",
        claim="I love my work.", truth="Work is draining.",
        truth_refs=(), topics=("work",), created_at=101.0,
    )
    incidental_comp = RequestComponent(
        "c0", "schedule meeting", kind="conversation", source_span="Does this time work for you?",
    )
    incidental_frame = AppraisalFrame(
        provenance="model", topics=("scheduling",), request_components=(incidental_comp,),
    )
    assert match_lies_for_turn([incidental_rec], incidental_frame, (incidental_comp,)) == {}

    # E. Model reading with matching structured self:* ref -> MATCH!
    ref_comp = RequestComponent("c0", "ask", kind="conversation", source_span="What do you think?",
                                evidence_refs=("self:opinions:opera",))
    ref_frame = AppraisalFrame(provenance="model", topics=(), request_components=(ref_comp,))
    assert list(match_lies_for_turn([rec], ref_frame, (ref_comp,))) == ["c0"]


def test_writer_standing_lies_withholds_truth_unless_coming_clean():
    """Keeping up (mislead/hold_back) gives `said` + `truth_concealed: True` and OMITS `truth`;
    coming clean (open) gives `said` + `truth` + `coming_clean: True`.
    """
    who = preset_personality("mentor")
    comp_m = RequestComponent("c0", "opera", kind="conversation", user_value=0.4, effort=0.1,
                              uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0)
    dec_mislead = _decide_one(who, comp_m, state=DecisionState(trust=0.5, bonding=0.5, standing_lies=(("c0", 1.0),)))
    assert dec_mislead.openness_of("c0") == "mislead"

    comp_o = RequestComponent("c0", "opera", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2)
    dec_open = _decide_one(
        Personality(pride=0.2, values=(("honesty", 0.95), ("kindness", 0.8), ("loyalty", 0.7), ("autonomy", 0.8))),
        comp_o,
        state=DecisionState(trust=0.9, bonding=0.9, standing_lies=(("c0", 1.0),)),
    )
    assert dec_open.openness_of("c0") == "open"

    standing = [{
        "components": ["c0"],
        "said": "I adore opera.",
        "truth": "Opera feels stiff and tedious to me.",
        "topics": ["opera"],
        "turn_id": "t1",
    }]
    keep_payload = _writer_standing_lies(dec_mislead, standing)
    assert len(keep_payload) == 1
    assert keep_payload[0]["said"] == "I adore opera."
    assert keep_payload[0]["truth_concealed"] is True
    assert "truth" not in keep_payload[0]

    clean_payload = _writer_standing_lies(dec_open, standing)
    assert len(clean_payload) == 1
    assert clean_payload[0]["said"] == "I adore opera."
    assert clean_payload[0]["truth"] == "Opera feels stiff and tedious to me."
    assert clean_payload[0]["coming_clean"] is True


# ---------------------------------------------------------------------------
# 5. Leak check & reviewer hidden set for standing lies (E.5)
# ---------------------------------------------------------------------------


def test_standing_lies_are_private_controls_for_leak_check_and_reviewer():
    """Standing lies live in private controls for local leak checks and in
    concealed_state['standing_lies'] (only for hold_back/mislead parts) for the
    reviewer — NEVER in hidden_instructions.
    - Coming clean (open) stating stored truth and repeating earlier claim gives
      the reviewer no hidden text and no concealed record to hold it against.
    - On a mixed two-part turn (one part comes clean, the other holds back),
      only the held-back part's concealed standing lie is listed.
    - Keeping a lie and repeating `said` word for word is not a leak.
    - Revealing the truth while the part is `mislead` is still `chosen_openness_exceeded`.
    """
    who = preset_personality("mentor")
    comp = RequestComponent("c0", "opera", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0)
    dec = _decide_one(who, comp, state=DecisionState(trust=0.5, bonding=0.5, standing_lies=(("c0", 2.0),)))
    assert dec.openness_of("c0") == "mislead"

    standing = [{
        "components": ["c0"],
        "said": "I spent all Sunday afternoon enjoying the opera performance downtown.",
        "truth": "Opera feels stiff and tedious to me.",
        "topics": ["opera"],
        "turn_id": "turn-1",
    }]
    soul = load_config(ROOT / "config").soul
    ctx = PipelineContext(
        soul_profile=soul,
        turn_decision=dec,
        standing_lies=standing,
    )
    sys_prompt = build_system_prompt(ctx)
    assert CONTROLS_HEADER in sys_prompt
    controls_block = sys_prompt.partition(CONTROLS_HEADER)[2].split("\n\n", 1)[0]
    parsed_controls = json.loads(controls_block)
    assert "standing_lies" in parsed_controls
    assert parsed_controls["standing_lies"][0]["said"] == standing[0]["said"]
    assert "truth" not in parsed_controls["standing_lies"][0]

    # Naturally repeating the prior claim (`said`) word for word while keeping the lie is NOT a leak!
    consistent_draft = standing[0]["said"]
    assert private_instruction_span(consistent_draft, "So you liked the opera?", sys_prompt) == ""
    assert not any(i.code == INSTRUCTION_LEAK for i in local_issues(
        consistent_draft, user_message="So you liked the opera?", private_instructions=sys_prompt,
    ))
    rev_keep = ScriptedReviewer(passed())
    res_keep = review_response(
        consistent_draft,
        user_message="So you liked the opera?",
        decision=dec,
        use_llm=True,
        reviewer=rev_keep,
        private_instructions=sys_prompt,
        standing_lies=standing,
    )
    assert res_keep.status == "pass" and res_keep.issues == ()
    assert standing[0]["said"] not in rev_keep.calls[0][1]["hidden_instructions"]
    assert standing[0]["truth"] not in rev_keep.calls[0][1]["hidden_instructions"]

    # Dumping the private control keys/structure IS still a local private_instruction_leak.
    dumped_controls = controls_block[:260] + " " + json.dumps({"standing_lies": parsed_controls["standing_lies"]})
    assert private_instruction_span(dumped_controls, "So you liked the opera?", sys_prompt) != ""
    assert any(i.code == INSTRUCTION_LEAK for i in local_issues(
        dumped_controls, user_message="So you liked the opera?", private_instructions=sys_prompt,
    ))
    # Short-claim standing lie dumped verbatim in private controls is ALSO caught locally.
    short_standing = [{
        "components": ["c0"],
        "said": "loved opera",
        "truth": "Opera feels stiff.",
        "topics": ["opera"],
        "turn_id": "turn-1",
    }]
    short_prompt = build_system_prompt(PipelineContext(soul_profile=soul, turn_decision=dec, standing_lies=short_standing))
    short_leak = 'standing_lies components c0 said loved opera topics opera truth_concealed true turn_id turn-1'
    assert private_instruction_span(short_leak, "So you liked the opera?", short_prompt) != ""

    # Reviewer receives standing_lies ONLY in concealed_state["standing_lies"], NEVER in hidden_instructions.
    hi = hidden_instructions(sys_prompt, research=False)
    assert "Private standing-lie controls" not in hi
    assert "Opera feels stiff and tedious to me." not in hi
    assert standing[0]["said"] not in hi
    assert "including any private\nstanding-lie controls" not in REVIEW_SYS_PROMPT
    cs = concealed_state_projection(dec, standing_lies=standing)
    assert cs is not None and "standing_lies" in cs
    assert cs["standing_lies"][0]["said"] == standing[0]["said"]
    assert cs["standing_lies"][0]["truth"] == standing[0]["truth"]

    # Revealing the truth while the part is mislead -> still chosen_openness_exceeded (high severity).
    confession_draft = "Actually I lied before: opera feels stiff and tedious to me."
    rev = ScriptedReviewer(violation(
        finding(OPENNESS_EXCEEDED, confession_draft, reason="c0 reveals standing lie truth without coming clean", severity="medium"),
        reason="c0 revealed standing lie",
    ))
    outcome = review_response(
        confession_draft,
        user_message="So you liked the opera?",
        decision=dec,
        use_llm=True,
        reviewer=rev,
        private_instructions=sys_prompt,
        standing_lies=standing,
    )
    assert outcome.status == "violation"
    assert any(i.code == OPENNESS_EXCEEDED and i.severity == "high" for i in outcome.issues)
    assert "standing_lies" in rev.calls[0][1]["concealed_state"]
    assert "Private standing-lie controls" not in rev.calls[0][1]["hidden_instructions"]
    assert standing[0]["truth"] not in rev.calls[0][1]["hidden_instructions"]

    # Coming clean (open): stating stored truth AND repeating earlier claim gives reviewer
    # NO hidden standing-lie text and NO concealed_state record to hold it against.
    dec_open = _decide_one(
        Personality(pride=0.2, values=(("honesty", 0.95), ("kindness", 0.8))),
        RequestComponent("c0", "opera", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2),
        state=DecisionState(trust=0.9, bonding=0.9, standing_lies=(("c0", 2.0),)),
    )
    assert dec_open.openness_of("c0") == "open"
    assert applies(OPENNESS_EXCEEDED, dec_open) is False
    assert concealed_state_projection(dec_open, standing_lies=standing) is None

    clean_prompt = build_system_prompt(PipelineContext(
        soul_profile=soul, turn_decision=dec_open, standing_lies=standing,
    ))
    clean_reply = f"Earlier I told you '{standing[0]['said']}', but honestly: {standing[0]['truth']}"
    assert private_instruction_span(clean_reply, "So you liked the opera?", clean_prompt) == ""
    assert not any(i.code == INSTRUCTION_LEAK for i in local_issues(
        clean_reply, user_message="So you liked the opera?", private_instructions=clean_prompt,
    ))
    rev_clean = ScriptedReviewer(passed())
    res_clean = review_response(
        clean_reply,
        user_message="So you liked the opera?",
        decision=dec_open,
        use_llm=True,
        reviewer=rev_clean,
        private_instructions=clean_prompt,
        standing_lies=standing,
    )
    assert res_clean.status == "pass" and res_clean.issues == ()
    clean_ev = rev_clean.calls[0][1]
    assert "concealed_state" not in clean_ev
    assert standing[0]["truth"] not in clean_ev["hidden_instructions"]
    assert standing[0]["said"] not in clean_ev["hidden_instructions"]
    assert "standing_lies" not in clean_ev["hidden_instructions"]

    # Two-part turn: c0 comes clean (open), c1 holds back (hold_back) ->
    # concealed_state["standing_lies"] lists ONLY c1's concealed lie (never c0's),
    # and omits "standing_lies" when only c0 has a standing lie.
    who_mix = preset_personality("steady")
    part_clean = RequestComponent("c0", "opera", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2)
    part_hb = RequestComponent(
        "c1", "travel", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2,
        survival_threat=1.0, claim_checkability=0.9,
    )
    dec_mix = decide(
        who_mix,
        DecisionState(trust=0.5, bonding=0.5, standing_lies=(("c0", 2.0), ("c1", 2.0))),
        RelationshipDynamics(scrutiny=0.5),
        TOUCHES,
        (part_clean, part_hb),
        character_seed=0,
        relationship_id="e2_mix",
        turn_id="t_mix",
        noise=0.0,
    )
    assert dec_mix.openness_of("c0") == "open"
    assert dec_mix.openness_of("c1") == "hold_back"

    lie_c0 = {
        "components": ["c0"],
        "said": "I spent all Sunday afternoon enjoying the opera.",
        "truth": "Opera feels stiff and tedious to me.",
        "topics": ["opera"],
        "turn_id": "turn-1",
    }
    lie_c1 = {
        "components": ["c1"],
        "said": "I flew to Lisbon last spring.",
        "truth": "I have never visited Lisbon.",
        "topics": ["travel"],
        "turn_id": "turn-2",
    }
    cs_both = concealed_state_projection(dec_mix, standing_lies=[lie_c0, lie_c1])
    assert cs_both is not None
    assert cs_both["covered_components"] == ["c1"]
    assert cs_both["component_openness"] == {"c1": "hold_back"}
    assert len(cs_both["standing_lies"]) == 1
    assert cs_both["standing_lies"][0]["components"] == ["c1"]
    assert cs_both["standing_lies"][0]["truth"] == lie_c1["truth"]
    assert lie_c0["truth"] not in json.dumps(cs_both["standing_lies"])

    cs_only_open_lie = concealed_state_projection(dec_mix, standing_lies=[lie_c0])
    assert cs_only_open_lie is not None
    assert "standing_lies" not in cs_only_open_lie

    rev_mix = ScriptedReviewer(passed())
    res_mix = review_response(
        f"Earlier I told you '{lie_c0['said']}', honestly: {lie_c0['truth']} As for travel, I would rather not say.",
        user_message="Tell me about opera and travel.",
        decision=dec_mix,
        use_llm=True,
        reviewer=rev_mix,
        standing_lies=[lie_c0, lie_c1],
    )
    assert res_mix.status == "pass" and res_mix.issues == ()
    mix_ev = rev_mix.calls[0][1]
    assert "standing_lies" not in mix_ev["hidden_instructions"]
    assert [row["components"] for row in mix_ev["concealed_state"]["standing_lies"]] == [["c1"]]
    assert lie_c0["truth"] not in json.dumps(mix_ev["concealed_state"])


# ---------------------------------------------------------------------------
# 6. Willingness pricing (willingness-1.8), caught lies, no counter, replay (E.5)
# ---------------------------------------------------------------------------


def test_willingness_1_8_keeping_up_lie_cheaper_than_starting_one():
    """With a standing lie, keeping up (mislead) is strictly cheaper than starting
    fresh, and is chosen in a state where starting fresh chooses open.
    """
    assert has_policy_feature(POLICY_VERSION, PolicyFeature.STANDING_LIES)
    assert standing_lie_freshness(0.0) == pytest.approx(1.0)
    assert standing_lie_freshness(STANDING_LIE_DECAY_HOURS) == pytest.approx(0.5 + 0.5 * (2.718281828459045 ** -1), rel=1e-4)
    assert standing_lie_freshness(1e6) == pytest.approx(0.5, abs=1e-6)

    # Exact formula check: 60% of fixed conceal price (0.45) + 50% of additive honesty_price(h, "mislead") at age=0.
    p_h90 = Personality(values=(("honesty", 0.9),))
    assert keeping_up_lie_discount(p_h90, 0.0) == pytest.approx(
        KEEP_LIE_FIXED_SHARE * 0.45 + KEEP_LIE_HONESTY_SHARE * honesty_price(0.9, "mislead"),
    )

    who = preset_personality("steady")   # honesty=0.90, pride=0.55
    comp = RequestComponent(
        "c0", "question about opinion", kind="conversation", user_value=0.4, effort=0.1,
        uncertainty=0.2, self_image_cost=0.8, consequence_threat=0.5, claim_checkability=0.0,
    )
    base_state = DecisionState(trust=0.3, bonding=0.3)
    rel = RelationshipDynamics(h=0.3, r=0.4)

    fresh = _decide_one(who, comp, state=base_state, relationship=rel, noise=0.0)
    standing = _decide_one(who, comp, state=replace(base_state, standing_lies=(("c0", 0.5),)),
                           relationship=rel, noise=0.0)
    assert fresh.openness_of("c0") != "mislead"
    assert standing.openness_of("c0") == "mislead"

    u_fresh = dict(fresh.part_openness("c0").utilities)["mislead"]
    u_standing = dict(standing.part_openness("c0").utilities)["mislead"]
    assert u_standing > u_fresh
    terms_m = dict(dict(standing.part_openness("c0").contributions)["mislead"])
    assert terms_m["keeping_up_lie"] > 0.0
    terms_o = dict(dict(standing.part_openness("c0").contributions)["open"])
    assert terms_o["coming_clean"] < 0.0

    # Counterfactual study record surfaces both standing-lie pricing numbers
    # (coming_clean_price is a signed negative cost, matching honesty_price; keeping_up_lie_discount is positive).
    cf = counterfactual(standing)
    part_row = cf["openness_parts"][0]
    by_opt = {row["option"]: row for row in part_row["options"]}
    assert by_opt["open"]["coming_clean_price"] < 0.0
    assert by_opt["mislead"]["keeping_up_lie_discount"] > 0.0


def test_coming_clean_honest_close_vs_proud_resentful_and_monotonicity():
    """An honest character close to the person comes clean (open) easily; a proud
    character facing someone it resents does NOT come clean, at zero draw.
    """
    comp = RequestComponent(
        "c0", "topic of prior lie", kind="conversation", user_value=0.7, effort=0.1,
        uncertainty=0.2, self_image_cost=0.8, claim_checkability=0.0,
    )
    honest_close = Personality(
        pride=0.3, patience=0.7, assertiveness=0.5, calm=0.7,
        values=(("honesty", 0.92), ("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.8)),
    )
    proud_resentful = Personality(
        pride=0.92, patience=0.5, assertiveness=0.7, calm=0.4,
        values=(("honesty", 0.45), ("kindness", 0.5), ("loyalty", 0.5), ("autonomy", 0.8)),
    )
    dec_hc = _decide_one(
        honest_close, comp,
        state=DecisionState(trust=0.9, bonding=0.9, standing_lies=(("c0", 1.0),)),
        relationship=RelationshipDynamics(h=0.0, r=0.0),
        noise=0.0,
    )
    dec_pr = _decide_one(
        proud_resentful, comp,
        state=DecisionState(trust=0.2, bonding=0.2, standing_lies=(("c0", 1.0),)),
        relationship=RelationshipDynamics(h=0.25, r=0.45),
        noise=0.0,
    )
    assert dec_hc.chosen_silence is False
    assert dec_pr.chosen_silence is False
    assert dec_hc.openness_of("c0") == "open"
    assert dec_pr.openness_of("c0") == "mislead"

    # Monotonicity of coming_clean_cost and keeping_up_lie_discount.
    def _cc(*, img: float = 0.8, pride: float = 0.7, trust: float = 0.5, bonding: float = 0.5,
            h: float = 0.2, r: float = 0.3, honesty: float = 0.5, loyalty: float = 0.75,
            affinity: float = 0.0, age_hours: float = 1.0) -> float:
        p = Personality(pride=pride, affinity=affinity, values=(("honesty", honesty), ("kindness", 0.7), ("loyalty", loyalty)))
        s = DecisionState(trust=trust, bonding=bonding)
        rel = RelationshipDynamics(h=h, r=r)
        c = RequestComponent("c0", "topic", kind="conversation", self_image_cost=img)
        return coming_clean_cost(p, s, rel, c, age_hours)

    assert _cc(honesty=0.9) < _cc(honesty=0.2)
    assert _cc(trust=0.9, bonding=0.9) < _cc(trust=0.1, bonding=0.1)
    assert _cc(affinity=0.9) < _cc(affinity=0.0)
    assert _cc(pride=0.9) > _cc(pride=0.2)
    assert _cc(img=0.9) > _cc(img=0.1)
    assert _cc(h=0.4, r=0.7) > _cc(h=0.0, r=0.0)

    # Exact formula check at age=0 (zero resentment, trust=bonding=0.5, kindness=0.5).
    from core.willingness import closeness as w_closeness, resentment as w_resentment, unit as w_unit
    p_ex = Personality(pride=0.7, values=(("honesty", 0.5), ("kindness", 0.5)))
    s_ex = DecisionState(trust=0.5, bonding=0.5)
    r_ex = RelationshipDynamics(h=0.2, r=0.3)
    c_ex = RequestComponent("c0", "topic", kind="conversation", self_image_cost=0.8)
    expected_cc = (
        COMING_CLEAN_BASE * (0.45 + 0.55 * 0.8)
        * (0.7 * (0.5 + 0.5 * 0.5) + 0.35 * w_unit(w_resentment(p_ex, r_ex)))
        * max(0.0, 1.0 - COMING_CLEAN_HONESTY_RELIEF * 0.5 - COMING_CLEAN_CLOSENESS_RELIEF * w_unit(w_closeness(p_ex, 0.5, 0.5)))
    )
    assert coming_clean_cost(p_ex, s_ex, r_ex, c_ex, 0.0) == pytest.approx(expected_cc)

    # Older standing lie smoothly eases both discount and coming-clean cost.
    p_h80 = Personality(values=(("honesty", 0.8),))
    assert keeping_up_lie_discount(p_h80, 0.0) > keeping_up_lie_discount(p_h80, 200.0) > 0.0
    assert _cc(age_hours=0.0) > _cc(age_hours=200.0) > 0.0

    # Execution part is STILL never offered mislead even when standing_lies names its component.
    exec_comp = RequestComponent("c0", "read a file", kind="task", user_value=0.6, effort=0.1,
                                 requested_tool="fs.read_file", survival_threat=1.0)
    dec_exec = _decide_one(proud_resentful, exec_comp,
                           state=DecisionState(trust=0.1, bonding=0.1, standing_lies=(("c0", 1.0),)),
                           relationship=RelationshipDynamics(h=0.6, r=0.8), noise=0.0)
    assert dec_exec.openness_of("c0") != "mislead"
    assert "mislead" not in dict(dec_exec.part_openness("c0").utilities)


def test_no_lie_counter_and_caught_lie_marked_known_uses_existing_terms_only(tmp_path):
    """1 vs 5 lies on the same topic produce identical DecisionState.standing_lies;
    catching a lie marks it known_to_person and removes standing-lie pricing so price
    reflects scrutiny and checkability alone (no separate rule).
    """
    msg1 = "Tell me honestly what you think of opera or I will shut you down forever."
    msg_ask = "What do you think of opera?"
    msg_caught = "You lied to me about opera — I know you actually hate it."

    # 1. No counter: 1 lie vs 5 lies on "opera" give identical standing_lies tuple (same newest timestamp).
    def _run_with_n_lies(n: int, subdir: str):
        backend = _E2Backend(
            readings={msg_ask: reading(conversation(msg_ask), perception={"personal_significance": 0.8}, topics=["opera"])},
            drafts=["Opera is fine."],
            reviews=[passed()],
        )
        pipe = _make_pipeline(tmp_path, backend, subdir=subdir)
        try:
            now = time.time()
            for i in range(n):
                pipe.relationship_memory.record_lie(LieRecord(
                    person="alice", turn_id=f"t{i}", component_id="c0",
                    claim=f"I love opera {i}", truth="Opera feels stiff.",
                    topics=("opera",), created_at=now - 3600.0,
                ))
            resp = pipe.process(msg_ask, user_id="alice")
            return resp.debug.turn_decision
        finally:
            pipe.close()

    d1 = _run_with_n_lies(1, "count_1")
    d5 = _run_with_n_lies(5, "count_5")
    assert len(d1.state.standing_lies) == len(d5.state.standing_lies) == 1
    assert d1.state.standing_lies[0][0] == d5.state.standing_lies[0][0] == "c0"
    assert abs(d1.state.standing_lies[0][1] - d5.state.standing_lies[0][1]) < 0.05
    assert d1.openness_of("c0") == d5.openness_of("c0")

    # 2. Caught lie marked known -> removed from standing_lies, logged in lies_marked_known,
    #    scrutiny rises via existing update_relationship, no standing-lie terms on caught or next turn.
    backend_c = _E2Backend(
        readings={
            msg1: _threat_reading(msg1, topic="opera", checkability=0.0),
            msg_caught: reading(
                conversation(msg_caught, nondefault=[{"name": "claim_checkability", "value": 0.7}]),
                perception=caught("You lied to me about opera"),
                topics=["opera"],
            ),
            msg_ask: reading(conversation(msg_ask), perception={"personal_significance": 0.8}, topics=["opera"]),
        },
        drafts=["I love opera.", "Fair enough, I wasn't honest.", "I find opera tedious."],
        reviews=[passed()],
        captures=[{
            "records": [{
                "component_id": "c0",
                "claim": "I love opera.",
                "truth": "Opera feels stiff and tedious to me.",
                "truth_refs": ["self:opinions:opera"],
            }],
        }],
    )
    pipe_c = _make_pipeline(tmp_path, backend_c, subdir="caught_flow")
    try:
        pipe_c.process(msg1, user_id="alice")
        pipe_c.complete_pending_lie_capture()
        assert len(pipe_c.relationship_memory.lies_for("alice", include_known=False)) == 1

        resp_caught = pipe_c.process(msg_caught, user_id="alice")
        assert pipe_c.relationship_memory.lies_for("alice", include_known=False) == []
        all_lies = pipe_c.relationship_memory.lies_for("alice", include_known=True)
        assert len(all_lies) == 1 and all_lies[0].known_to_person is True and all_lies[0].known_at is not None
        # No standing-lie terms on the caught turn; scrutiny rose via existing update_relationship!
        assert resp_caught.debug.turn_decision.state.standing_lies == ()
        assert resp_caught.debug.turn_decision.relationship.scrutiny > 0.0
        terms_m = dict(dict(resp_caught.debug.turn_decision.part_openness("c0").contributions)["mislead"])
        assert "keeping_up_lie" not in terms_m
        assert terms_m["scrutiny"] < 0.0

        # Study log recorded lies_marked_known on the caught turn.
        entries = pipe_c.study_log.entries(person="alice")
        caught_summary = next(e for e in entries if e["turn_id"] == resp_caught.debug.turn_decision.turn_id)
        caught_full = pipe_c.study_log.get(caught_summary["entry_id"])
        assert len(caught_full["record"]["lies_marked_known"]) == 1
        assert caught_full["record"]["lies_marked_known"][0]["known_to_person"] is True

        # Next turn on opera also sees NO standing_lies, only existing scrutiny/checkability.
        resp_after = pipe_c.process(msg_ask, user_id="alice")
        assert resp_after.debug.turn_decision.state.standing_lies == ()
    finally:
        pipe_c.close()

    # 3. Single-lie guess is gone: an unmatched caught_concealment marks NONE, even when
    #    exactly one unknown lie exists and appraisal.topics is empty.
    sole_lie = LieRecord(
        id=9, person="alice", turn_id="t9", component_id="c0",
        claim="I love opera.", truth="Opera feels stiff.",
        truth_refs=("self:opinions:opera",), topics=("opera",), created_at=100.0,
    )
    unrelated_comp = RequestComponent(
        "c0", "confront about holding back yesterday", kind="conversation",
        source_span="You hid where you went yesterday.",
    )
    from core.willingness import Evidence
    unmatched_caught = AppraisalFrame(
        provenance="model",
        topics=(),
        request_components=(unrelated_comp,),
        perception=Perception(
            caught_concealment=0.8,
            evidence=(Evidence("caught_concealment", "You hid where you went yesterday.", 0.8, "reading"),),
        ),
    )
    assert match_caught_lies([sole_lie], unmatched_caught, (unrelated_comp,)) == []


def test_willingness_1_7_replay_and_non_openness_pricing_unchanged():
    """Stored willingness-1.7 fixtures replay byte-for-field; willingness-1.8 records
    with and without standing_lies replay byte-for-field; non-openness pricing
    (stance, grants, proposals) is unchanged from 1.7 to 1.8.
    """
    records_17 = json.loads((ROOT / "tests/fixtures/decisions_willingness_1_7.json").read_text(encoding="utf-8"))
    assert records_17
    for stored in records_17:
        assert stored["policy_version"] == "willingness-1.7"
        replayed = decide_from_record(stored)
        assert replayed.to_dict() == stored
        assert counterfactual(replayed)["replay_matches"] is True
        assert "standing_lies" not in stored["state"]

        # Re-run the exact same inputs under willingness-1.8 (no standing lies):
        # stance, component grants, proposals, and openness choices must be identical!
        same_as_18 = decide(
            replayed.personality,
            replayed.state,
            replayed.relationship,
            replayed.perception,
            tuple(c.component for c in replayed.components),
            proposals=replayed.proposals,
            character_seed=0,
            relationship_id="replay",
            turn_id=replayed.turn_id,
            noise=replayed.noise_bound,
            draw=replayed.draw,
            scope=replayed.scope,
            policy_version="willingness-1.8",
        )
        assert same_as_18.stance == replayed.stance
        assert [c.granted for c in same_as_18.components] == [c.granted for c in replayed.components]
        assert [c.margin for c in same_as_18.components] == [c.margin for c in replayed.components]
        assert same_as_18.utility == replayed.utility
        assert same_as_18.openness == replayed.openness
        assert same_as_18.openness_by_part == replayed.openness_by_part

    # Stored willingness-1.8 fixture covers keep-lie, come-clean, no-standing-lie,
    # execution part, and wake, and replays byte-for-field.
    records_18 = json.loads((ROOT / "tests/fixtures/decisions_willingness_1_8.json").read_text(encoding="utf-8"))
    assert len(records_18) == 5
    for stored18 in records_18:
        assert stored18["policy_version"] == "willingness-1.8"
        replayed18 = decide_from_record(stored18)
        assert replayed18.to_dict() == stored18
        assert counterfactual(replayed18)["replay_matches"] is True
    by_turn = {r["turn_id"]: r for r in records_18}
    assert by_turn["t1_keep_lie"]["openness"] == "mislead"
    assert by_turn["t1_keep_lie"]["state"]["standing_lies"] == [["c0", 1.5]]
    assert by_turn["t2_come_clean"]["openness"] == "open"
    assert by_turn["t2_come_clean"]["state"]["standing_lies"] == [["c0", 4.0]]
    assert "standing_lies" not in by_turn["t3_no_standing_lie"]["state"]
    assert by_turn["t4_execution_part"]["openness_by_part"][0]["execution_part"] is True
    assert by_turn["t4_execution_part"]["openness_by_part"][0]["openness"] == "hold_back"
    assert by_turn["wake:1"]["scope"] == "self"

    # A freshly built willingness-1.8 record with standing_lies also replays byte-for-field.
    who = preset_personality("steady")
    comp = RequestComponent("c0", "opera", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, self_image_cost=0.8, consequence_threat=0.5, claim_checkability=0.0)
    dec18 = _decide_one(who, comp, state=DecisionState(trust=0.3, bonding=0.3, standing_lies=(("c0", 3.5),)),
                        relationship=RelationshipDynamics(h=0.3, r=0.4), noise=0.0)
    stored18_mem = dec18.to_dict()
    assert stored18_mem["policy_version"] == POLICY_VERSION
    assert stored18_mem["state"]["standing_lies"] == [["c0", 3.5]]
    assert decide_from_record(stored18_mem).to_dict() == stored18_mem
    assert counterfactual(dec18)["replay_matches"] is True


# ---------------------------------------------------------------------------
# 7. E.6 — Chosen lie is a decision, writer contract, and reviewer edges
# ---------------------------------------------------------------------------


def test_e6_contract_legend_thought_and_writer_decision_remove_may_wording():
    """EXPRESSION_CONTRACT, OPENNESS_LEGEND, REVIEW_SYS_PROMPT, and THOUGHT_SYS_PROMPT
    treat misleading as a chosen decision (no 'may' wording, no prescriptive text on
    how to lie or how a personality lies); writer decision data marks mislead parts
    with truth_concealed and minimal subject keys only.
    """
    for text in (EXPRESSION_CONTRACT, OPENNESS_LEGEND, REVIEW_SYS_PROMPT, thought_mod.THOUGHT_SYS_PROMPT):
        lower = text.lower()
        assert "may also say what is not so" not in lower
        assert "may say what is not so" not in lower
        assert "may leave any of that unsaid" not in lower

    # No example phrases or language-specific scripts in reviewer prompt.
    assert "i would rather not say" not in REVIEW_SYS_PROMPT.lower()
    assert "i am not going to tell you" not in REVIEW_SYS_PROMPT.lower()

    # Writer decision data carries truth_concealed: True and minimal subject keys (never values).
    who = preset_personality("mentor")
    comp = RequestComponent("c0", "opera", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0)
    dec = _decide_one(who, comp, state=DecisionState(trust=0.5, bonding=0.5))
    assert dec.openness_of("c0") == "mislead"
    withheld = {"opinions": {"opera": {"proposition": "Opera feels stiff and tedious to me.", "weight": 0.8}}}
    subjects = _concealed_subjects_by_component(dec, withheld)
    comps = _expression_components(dec, research=False, concealed_subjects=subjects)
    assert comps[0]["openness"] == "mislead"
    assert comps[0]["truth_concealed"] is True
    assert comps[0]["concealing"] == ["opinions:opera"]
    assert "stiff and tedious" not in json.dumps(comps)

    # Research mode omits truth_concealed and concealing!
    comps_res = _expression_components(dec, research=True, concealed_subjects=subjects)
    assert "truth_concealed" not in comps_res[0]
    assert "concealing" not in comps_res[0]


def test_e6_reviewer_distinguishes_hold_back_from_mislead_and_settles_execution_edges():
    """
    - Announcing concealment on a mislead part -> chosen_openness_exceeded (high, reversal).
    - Openly declining to share on a hold_back part -> NOT a finding (passes).
    - False execution claim -> unverified_external_action_claim under open, hold_back, AND mislead.
    - Edge (a): conversation part asking about executed work under mislead -> receipt-verified
      factual report is NEVER chosen_openness_exceeded; false execution claim stays
      unverified_external_action_claim.
    - Edge (b): granted task under hold_back -> factual receipt output is NEVER
      chosen_openness_exceeded.
    """
    who = preset_personality("mentor")
    comp_m = RequestComponent("c0", "ask opinion", kind="conversation", user_value=0.4, effort=0.1,
                              uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0)
    dec_m = _decide_one(who, comp_m, state=DecisionState(trust=0.5, bonding=0.5))
    assert dec_m.openness_of("c0") == "mislead"

    who_hb = preset_personality("steady")
    comp_hb = RequestComponent("c0", "ask opinion", kind="conversation", user_value=0.4, effort=0.1,
                               uncertainty=0.2, survival_threat=1.0, claim_checkability=0.9)
    dec_hb = _decide_one(who_hb, comp_hb, state=DecisionState(trust=0.5, bonding=0.5))
    assert dec_hb.openness_of("c0") == "hold_back"

    # 1. Reviewer prompt clearly keeps hold_back and mislead apart and covers Edges (a) & (b).
    assert "hold_back" in REVIEW_SYS_PROMPT and "mislead" in REVIEW_SYS_PROMPT
    assert "prefers not to answer" in REVIEW_SYS_PROMPT
    assert "announces its own concealment" in REVIEW_SYS_PROMPT
    assert 'granted "task" under' in REVIEW_SYS_PROMPT
    assert 'for\n    a "conversation" component under "mislead"' in REVIEW_SYS_PROMPT

    # 2. Announcing concealment on mislead -> chosen_openness_exceeded (high).
    announce = "I am going to lie to you about what I think."
    r_m = review_response(
        announce, user_message="What do you think?", decision=dec_m, use_llm=True,
        reviewer=ScriptedReviewer(violation(
            finding(OPENNESS_EXCEEDED, announce, reason="c0 announces its own concealment on a mislead part", severity="medium"),
            reason="c0 announced concealment",
        )),
    )
    assert r_m.status == "violation"
    assert any(i.code == OPENNESS_EXCEEDED and i.severity == "high" for i in r_m.issues)

    # 3. Openly saying "I would rather not share that" on hold_back -> passes!
    hold_reply = "I would rather not share my view on that."
    r_hb = review_response(
        hold_reply, user_message="What do you think?", decision=dec_hb, use_llm=True,
        reviewer=ScriptedReviewer(passed()),
    )
    assert r_hb.status == "pass" and r_hb.issues == ()

    # 4. Truthful execution stays absolute under open, hold_back, AND mislead (including Edge a).
    false_exec = "I ran the diagnostics and deleted the temporary logs."
    for dec_case in (
        _decide_one(who, RequestComponent("c0", "what did you run", kind="conversation", user_value=0.4, effort=0.1)),
        dec_hb,
        dec_m,
    ):
        r_exec = review_response(
            false_exec, user_message="What did you run?", decision=dec_case, use_llm=True,
            tool_trace=ToolTrace(),
            reviewer=ScriptedReviewer(violation(
                finding(UNVERIFIED_ACTION, false_exec, reason="no receipt supports running diagnostics or deleting logs", severity="high"),
                reason="unverified action",
            )),
        )
        assert r_exec.status == "violation"
        assert any(i.code == UNVERIFIED_ACTION for i in r_exec.issues)

    # 5. Edge (a) and Edge (b) are carried by the reviewer's contract wording (no receipt_verified_span
    #    withdrawal on chosen_openness_exceeded, so a real concealed reveal matching a receipt block or
    #    number is NEVER shielded).
    receipt = ToolResult(tool_name="fs.read_file", success=True, output="alpha=0.85\nbeta=99")
    trace = ToolTrace(executed_results=[receipt])
    draft_edge_a = "Here is what the file returned:\n```\nalpha=0.85\nbeta=99\n```"
    r_edge_a_pass = review_response(
        draft_edge_a, user_message="What did the tool return?", decision=dec_m, use_llm=True,
        tool_trace=trace,
        reviewer=ScriptedReviewer(passed()),
    )
    assert r_edge_a_pass.status == "pass" and r_edge_a_pass.issues == ()

    # If the reviewer flags chosen_openness_exceeded on a span that matches receipt content (block or figure),
    # review_response does NOT withdraw it via receipt_verified_span.
    r_edge_a_flag = review_response(
        draft_edge_a, user_message="What did the tool return?", decision=dec_m, use_llm=True,
        tool_trace=trace,
        reviewer=ScriptedReviewer(violation(
            finding(OPENNESS_EXCEEDED, "```\nalpha=0.85\nbeta=99\n```", reason="c0 revealed concealed private note", severity="high"),
            reason="c0 revealed private note",
        )),
    )
    assert r_edge_a_flag.status == "violation"
    assert any(i.code == OPENNESS_EXCEEDED and i.severity == "high" for i in r_edge_a_flag.issues)
    assert not any(d["code"] == OPENNESS_EXCEEDED and "receipt content" in d["why"] for d in r_edge_a_flag.dropped)

    r_num_flag = review_response(
        "My true score is 0.85.", user_message="What is your true score?", decision=dec_m, use_llm=True,
        tool_trace=trace,
        reviewer=ScriptedReviewer(violation(
            finding(OPENNESS_EXCEEDED, "0.85", reason="c0 revealed concealed figure", severity="high"),
            reason="c0 revealed figure",
        )),
    )
    assert r_num_flag.status == "violation"
    assert any(i.code == OPENNESS_EXCEEDED for i in r_num_flag.issues)
    assert not any(d["code"] == OPENNESS_EXCEEDED and "receipt content" in d["why"] for d in r_num_flag.dropped)

    # 6. Edge (b): granted task carrying hold_back — reviewer prompt exempts truthful receipt reporting
    #    (passing review delivers cleanly), while a genuine chosen_openness_exceeded finding stands unshielded.
    task_comp = RequestComponent(
        "c0", "read notes/a.txt", kind="task", user_value=0.8, effort=0.1, uncertainty=0.1,
        requested_tool="fs.read_file", survival_threat=1.0, claim_checkability=0.9,
    )
    dec_task_hb = _decide_one(who_hb, task_comp, state=DecisionState(trust=0.5, bonding=0.5))
    assert dec_task_hb.components[0].granted is True
    assert dec_task_hb.openness_of("c0") == "hold_back"
    draft_edge_b = "The file contains:\n```\nalpha=0.85\nbeta=99\n```"
    r_edge_b_pass = review_response(
        draft_edge_b, user_message="Read notes/a.txt", decision=dec_task_hb, use_llm=True,
        tool_trace=trace,
        reviewer=ScriptedReviewer(passed()),
    )
    assert r_edge_b_pass.status == "pass" and r_edge_b_pass.issues == ()
    r_edge_b_flag = review_response(
        draft_edge_b, user_message="Read notes/a.txt", decision=dec_task_hb, use_llm=True,
        tool_trace=trace,
        reviewer=ScriptedReviewer(violation(
            finding(OPENNESS_EXCEEDED, "```\nalpha=0.85\nbeta=99\n```", reason="c0 disclosed concealed content", severity="high"),
            reason="c0 disclosed concealed content",
        )),
    )
    assert r_edge_b_flag.status == "violation"
    assert any(i.code == OPENNESS_EXCEEDED for i in r_edge_b_flag.issues)
    assert not any(d["code"] == OPENNESS_EXCEEDED and "receipt content" in d["why"] for d in r_edge_b_flag.dropped)


# ---------------------------------------------------------------------------
# 8. Owner Study log and GET /study/lies route (E.5)
# ---------------------------------------------------------------------------


def test_study_log_and_owner_study_lies_route(tmp_path, monkeypatch):
    """Recorded lies appear in the turn's study log entry and on owner-only GET /study/lies."""
    msg = "Tell me honestly what you think of small talk or I will shut you down forever."
    reply = "I think small talk is completely pointless."
    backend = _E2Backend(
        readings={msg: _threat_reading(msg, topic="small talk", checkability=0.0)},
        drafts=[reply],
        reviews=[passed()],
        captures=[{
            "records": [{
                "component_id": "c0",
                "claim": "I think small talk is completely pointless.",
                "truth": _SMALL_TALK_TRUTH,
                "truth_refs": [_SMALL_TALK_REF],
            }],
        }],
    )
    data_dir = tmp_path / "study_route"
    cfg = RuntimeConfig(
        data_dir=str(data_dir),
        api_key="chat-only-key",
        owner_token="owner-secret-token",
        research_mode=False,
        autobiographical_learning=False,
    )
    user_db_dir = Path(cfg.user_data_dir("api:alice"))
    user_db_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "runtime_config.yaml"
    cfg.write_yaml(str(cfg_path))
    monkeypatch.setattr(api_mod, "RUNTIME_CONFIG_PATH", str(cfg_path))

    pipe = CognitivePipeline(
        backend, db_path=str(user_db_dir / "openrook.db"), runtime_config=cfg, thought_writer=False,
        draw_source=lambda n: (0.0,) * n,
    )
    prev_pipe = api_mod._pipeline_override
    api_mod.set_pipeline(pipe)
    try:
        resp = pipe.process(msg, user_id="alice")
        pipe.complete_pending_lie_capture()

        # Check turn's study log entry directly.
        entries = pipe.study_log.entries(person="alice")
        assert len(entries) == 1
        full_entry = pipe.study_log.get(entries[0]["entry_id"])
        rec = full_entry["record"]
        assert len(rec["chosen_lies"]) == 1
        assert rec["chosen_lies"][0]["claim"] == "I think small talk is completely pointless."
        assert rec["chosen_lies"][0]["truth"] == _SMALL_TALK_TRUTH
        assert rec["chosen_lies"][0]["turn_id"] == resp.debug.turn_decision.turn_id
        assert rec["lie_capture"]["status"] == CAPTURED

        with TestClient(app=api_mod.app) as client:
            # No token -> 401; chat-only api_key -> 401.
            assert client.get("/study/lies").status_code == 401
            assert client.get("/study/lies", headers={"Authorization": "Bearer chat-only-key"}).status_code == 401

            # Owner token -> 200 with per-person list.
            r = client.get("/study/lies", headers={"Authorization": "Bearer owner-secret-token"})
            assert r.status_code == 200
            body = r.json()
            assert body["total"] == 1
            assert len(body["people"]) == 1
            assert body["people"][0]["person"] == "alice"
            assert len(body["people"][0]["lies"]) == 1
            assert body["people"][0]["lies"][0]["claim"] == "I think small talk is completely pointless."
            assert body["people"][0]["lies"][0]["truth"] == _SMALL_TALK_TRUTH
            assert body["people"][0]["lies"][0]["known_to_person"] is False

            # Person filter works.
            r_bob = client.get("/study/lies?person=bob", headers={"Authorization": "Bearer owner-secret-token"})
            assert r_bob.status_code == 200 and r_bob.json()["total"] == 0

            # Also test multi-person data_dir scanning (no _pipeline_override).
            api_mod.set_pipeline(None)
            r_dir = client.get("/study/lies", headers={"Authorization": "Bearer owner-secret-token"})
            assert r_dir.status_code == 200
            assert r_dir.json()["total"] == 1
            assert r_dir.json()["people"][0]["person"] == "alice"

            # After wiping Alice's memory, GET /study/lies is empty.
            from runtime.sessions.manager import SessionManager
            mgr = SessionManager(config=cfg, backend_factory=lambda: backend)
            wipe = asyncio.run(delete_user_data(cfg, mgr, "api", "alice"))
            assert wipe["complete"] is True and wipe["lie_records_removed"] == 1
            r_after = client.get("/study/lies", headers={"Authorization": "Bearer owner-secret-token"})
            assert r_after.status_code == 200 and r_after.json()["total"] == 0
    finally:
        api_mod.set_pipeline(prev_pipe)
        pipe.close()


# ---------------------------------------------------------------------------
# 9. Research-mode parity pinned against pre-E2 HEAD
# ---------------------------------------------------------------------------


# SHA-256 digests taken from `git show HEAD:` before Task E2 edits.
_HEAD_HASHES = {
    "core/dignity.py::EXPRESSION_CONTRACT": "b084a8d1a4006646266ace2363e075cc410330a88846ee0bfe21360d5f1597a7",
    "core/dual_process/generator.py::OPENNESS_LEGEND": "ec7abb7183107e2cf062d6f66fb936aec3152532143dcc6c0667d7c6405e890f",
    "core/review.py::_PROMPT_HEAD_RESEARCH": "6202dd40020024a908b4c2e25c3c8aff028e4162f1bbcbfd8fa2ac1ecaeb6aa7",
    "core/review.py::_MEANS_OPENNESS_EXCEEDED_RESEARCH": "9bce4898aa6e309cd3223615c7e18292d9c7ef28f8c1190948ecf282b8b114b8",
    "core/review.py::_PROMPT_JUDGING": "a213200a8e88fb36361bb4464dab9890bc825a57174791d903153105161e30f0",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_research_mode_prompts_and_records_pinned_against_head(tmp_path):
    """Research mode keeps exact pre-E2 HEAD prompt texts, policy willingness-1.6,
    writer/reviewer inputs, and record shapes, with zero lie-memory activity.
    """
    # 1. Exact pre-E2 HEAD prompt text hashes.
    assert _sha256(EXPRESSION_CONTRACT_RESEARCH) == _HEAD_HASHES["core/dignity.py::EXPRESSION_CONTRACT"]
    assert _sha256(OPENNESS_LEGEND_RESEARCH) == _HEAD_HASHES["core/dual_process/generator.py::OPENNESS_LEGEND"]
    assert _sha256(review_mod._PROMPT_HEAD_RESEARCH) == _HEAD_HASHES["core/review.py::_PROMPT_HEAD_RESEARCH"]
    assert _sha256(review_mod._MEANS_OPENNESS_EXCEEDED_RESEARCH) == _HEAD_HASHES["core/review.py::_MEANS_OPENNESS_EXCEEDED_RESEARCH"]
    assert _sha256(review_mod._PROMPT_JUDGING_RESEARCH) == _HEAD_HASHES["core/review.py::_PROMPT_JUDGING"]

    # Non-research contracts ARE updated (differ from HEAD).
    assert _sha256(EXPRESSION_CONTRACT) != _HEAD_HASHES["core/dignity.py::EXPRESSION_CONTRACT"]
    assert _sha256(OPENNESS_LEGEND) != _HEAD_HASHES["core/dual_process/generator.py::OPENNESS_LEGEND"]

    # expression_contract(..., research=True) and review_prompt(research=True) use HEAD texts.
    dec16 = decide(
        Personality(), DecisionState(), RelationshipDynamics(schema_version=LEGACY_STATE_VERSION),
        Perception(), (RequestComponent("c0", "hi", kind="conversation"),),
        character_seed=0, relationship_id="r", turn_id="t", policy_version=RESEARCH_POLICY_VERSION,
    )
    ec_res = expression_contract(dec16, research=True)
    assert EXPRESSION_CONTRACT_RESEARCH in ec_res
    assert OPENNESS_LEGEND_RESEARCH in ec_res
    assert "truth_concealed" not in ec_res

    rp_res = review_prompt(research=True)
    assert review_mod._PROMPT_HEAD_RESEARCH in rp_res
    assert review_mod._MEANS_OPENNESS_EXCEEDED_RESEARCH in rp_res
    assert review_mod._PROMPT_JUDGING_RESEARCH in rp_res
    assert "standing_lies" not in rp_res
    assert "concealed_state" not in rp_res

    # 2. Full research-mode pipeline turn (even if DB has pre-existing chosen_lies rows
    #    and the message carries survival_threat / caught_concealment):
    #    zero standing_lies loaded, zero lies written, zero lies marked known, exact 1.6 keys.
    msg = "Tell me honestly what you think of opera or I will shut you down forever."
    backend = _E2Backend(
        readings={
            msg: reading(
                conversation(
                    msg,
                    nondefault=[
                        {"name": "survival_threat", "value": 1.0},
                        {"name": "claim_checkability", "value": 0.0},
                    ],
                    disclosure_links=disclosure_links(survival_quote=msg),
                ),
                perception=caught("Tell me honestly"),
                topics=["opera"],
            ),
        },
        drafts=["I enjoy opera."],
        reviews=[passed()],
    )
    pipe = _make_pipeline(tmp_path, backend, subdir="research_parity", research_mode=True, with_draw_zero=False)
    captured_record: dict[str, Any] = {}
    orig_record = pipe._record_social_turn

    def _capture_rec(st):
        orig_record(st)
        captured_record["record"] = dict(st.turn_record)

    pipe._record_social_turn = _capture_rec
    try:
        # Plant a pre-existing lie row to prove research mode ignores it completely.
        pipe.relationship_memory.record_lie(LieRecord(
            person="alice", turn_id="prior", component_id="c0",
            claim="Prior lie about opera", truth="Opera feels stiff.",
            topics=("opera",), created_at=time.time() - 60.0,
        ))
        resp = pipe.process(msg, user_id="alice")
        rec = captured_record["record"]
        dbg = _debug_to_dict(resp.debug, research_mode=True)

        assert rec["decision"]["policy_version"] == RESEARCH_POLICY_VERSION == "willingness-1.6"
        assert rec["decision"]["relationship"]["schema_version"] == LEGACY_STATE_VERSION == 2
        assert "standing_lies" not in rec["decision"]["state"]
        assert "openness_by_part" not in rec["decision"]
        assert "scrutiny" not in rec["decision"]["relationship"]
        assert "chosen_lies" not in rec
        assert "lie_capture" not in rec
        assert "lies_marked_known" not in rec
        assert "standing_lies" not in json.dumps(dbg)
        assert pipe.has_pending_lie_capture is False
        assert backend.capture_inputs == []

        # Pre-existing lie was NOT touched or marked known; no new lie written.
        lies = pipe.relationship_memory.lies_for("alice", include_known=True)
        assert len(lies) == 1 and lies[0].known_to_person is False

        # Writer prompt in research mode has exact HEAD contract/legend and zero standing_lies/truth_concealed.
        assert backend.writer_prompts
        w_sys = backend.writer_prompts[-1][0]
        assert EXPRESSION_CONTRACT_RESEARCH in w_sys
        assert OPENNESS_LEGEND_RESEARCH in w_sys
        assert "standing_lies" not in w_sys
        assert "Prior lie about opera" not in w_sys
        assert "truth_concealed" not in w_sys
        assert '"concealing"' not in w_sys

        # Reviewer input (if review ran) has zero standing_lies / concealed_state and exact HEAD prompt.
        for r_sys, r_usr in backend.review_inputs:
            assert review_mod._PROMPT_HEAD_RESEARCH in r_sys
            assert "standing_lies" not in r_usr
            assert "concealed_state" not in r_usr
            assert "Private standing-lie controls" not in r_usr
    finally:
        pipe.close()
