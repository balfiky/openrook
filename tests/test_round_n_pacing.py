"""Round N: a dislike that costs once, and what it does of its own accord paced by worth and by time
(willingness-1.15, ordinary mode).

* A dislike is a cost of what brings its subject about. In talk it is paid once, as far as the reading
  states it and is sure of it, and it is no ground for an intention.
* A part it chose to decline says what counted against it, and says nothing where only chance did.
* Chance moves what it does with a moment of its own, and its interest in the person, by what they offer.
* Talk for its own sake waits on the time since they last spoke. What is open between them does not.
* Interest in the person wears off within a conversation.

Research mode and every decision stored before stay as they were. See docs/development/round-n-pacing.md.
"""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import subprocess
import time
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

from core.dual_process.generator import DECLINED_FOR_LEGEND, ResponseGenerator
from core.own_life import (
    BACKLOG, FOLLOW_UP, GRIEVANCE, LOOK_BACK, Matter, Person, action_of, decide_wake, latest_by_relationship, own_matters,
    time_apart, wake_options,
)
from core.policy_versions import (
    POLICY_VERSION, RESEARCH_POLICY_VERSION, PolicyFeature, has_policy_feature, versions_with_feature,
)
from core.review import _PROMPT_HEAD, _PROMPT_HEAD_RESEARCH, review_evidence
from core.self_intent import (
    ASKED_BEFORE, conversation_plan_proposals, conversation_proposals, ground_conversation_allocation, interest_proposal,
    own_plan_motives, should_propose_own_plan, tool_action_costs,
)
from core.study_record import decide_from_record
from core.thought import thought_evidence
from core.types import PipelineContext, PlanOffer, TaskStatus
from core.willingness import (
    NOISE_TERM, STANCE_ACTS, TAKE_INTEREST, DecisionState, Perception, Personality,
    RelationshipDynamics, RequestComponent, SelfProposal, _counted_against, decide, draw_size,
    needs_intention_openness, offered, proposal_dict, proposal_terms, state_version_for,
)
from openrook_tools import life_sim, plan_sim, self_action_sim, talk_sim
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from tests.policy_fakes import ExpressionBackend
from tests.support.readings import ReadingBackend, ScriptedReader, plain, read_as
from tests.test_own_life import OPEN, ZEROS, Model, away, manager_for, own_entries
from tests.test_round_m0_pins import as_text, by_turn, chosen, offered as kinds_offered
from tests.test_track1_sync import given, over

ROOT = Path(__file__).resolve().parents[1]
BEFORE, POLICY = "willingness-1.14", "willingness-1.15"
NEW = (PolicyFeature.DISLIKE_ONCE, PolicyFeature.MEASURED_CHANCE, PolicyFeature.TIME_APART, PolicyFeature.INTEREST_WANES)
FIELDS = ("interest_left", "time_apart", "declined_for")   # what it added to a decision
PRESETS = talk_sim.presets(POLICY)
# Something each of them was born disliking, all at full strength.
DISLIKED = {"steady": "self:preferences:empty flattery", "operator": "self:preferences:wasted time",
            "researcher": "self:preferences:rushed conclusions", "mentor": "self:preferences:empty praise",
            "melancholic": "self:preferences:forced cheer"}
born = lru_cache(talk_sim.preset_self)   # read, never changed
HOUR = 3600.0


def talk(description="a part of the message", **fields) -> RequestComponent:
    return RequestComponent("c0", description, "conversation", source_span=description,
                            **{"user_value": 0.5, "effort": 0.2, "uncertainty": 0.2, **fields})


def work(description="a part of the message", **fields) -> RequestComponent:
    return replace(talk(description, **fields), kind="task")


def estimated(kind: str, *refs: str, instead=()) -> dict:
    """An intention as the reader estimates one."""
    return {"kind": kind, "source_refs": list(refs), "reason": "It would rather not.", "effort": 0.1,
            "uncertainty": 0.2, "character_cost": 0.0, "instead_of": list(instead)}


def decided(name: str, part: RequestComponent, policy: str = POLICY, *, estimates=(), draw=ZEROS, **now):
    """One part of a message, through the real builders and the real decision. ``now``: what else its self holds."""
    me, versions = {**born(name), **now}, {"policy_version": policy}
    who, state = Personality.from_self(me, "friend"), talk_sim.state_of(me, policy, trust=0.6)
    proposals = conversation_proposals(me, {}, (part,), 1.0, list(estimates), talk=True, valence=state.valence, **versions)
    state, parts = ground_conversation_allocation(who, state, {}, (part,), proposals, **versions)
    size = draw_size(1, len(proposals), has_action=needs_intention_openness(proposals, policy), **versions)
    return decide(who, state, RelationshipDynamics(schema_version=state_version_for(policy)), Perception(affiliation=0.3),
                  parts, proposals=proposals, character_seed=0, relationship_id="friend", turn_id="1", draw=draw(size),
                  **versions)


def costs(decision) -> dict[str, float]:
    return dict(decision.components[0].contributions)


def price_of(record: dict, term: str) -> float:
    return dict(record["components"][0]["contributions"])[term]


def seeded(rng: random.Random):
    return lambda size: tuple(rng.uniform(-1.0, 1.0) for _ in range(size))


# ---------------------------------------------------------------------------
# The policy, its records, and everything before it
# ---------------------------------------------------------------------------


def test_the_round_came_with_1_15_and_not_for_research():
    for feature in NEW:
        assert versions_with_feature(feature)[0] == POLICY and has_policy_feature(POLICY_VERSION, feature)
        assert not has_policy_feature(RESEARCH_POLICY_VERSION, feature)


def test_the_1_15_decisions_hold_what_the_round_brought():
    turns = by_turn("1.15")

    def reasons(turn):
        return [part.get("declined_for") for part in turns[turn]["components"]]

    flattery, empty = "self:preferences:flattery", "self:preferences:empty flattery"
    # Talk that names a dislike goes on, and nothing it could do instead rests on that dislike.
    named = turns["n-talk-names-a-dislike"]
    assert named["grants"] == ["c0"] and named["components"][0]["component"]["evidence_refs"] == [empty]
    assert empty not in as_text(named["proposals"]) and price_of(named, "character_cost") == price_of(named, "authored_values") == 0
    # Talk that brings one about pays for it once: the reading's own estimate of the cost is within it.
    brought = turns["n-talk-brings-a-dislike"]
    assert reasons("n-talk-brings-a-dislike") == [[flattery, "effort"]]
    assert price_of(brought, "authored_values") == -0.9 and price_of(brought, "character_cost") == 0
    assert brought["components"][0]["component"]["character_cost"] == 0.3
    # Work it dislikes is refused, and says so. A whim is no reason, and none is given.
    assert reasons("n-disliked-task") == [[empty]] and price_of(turns["n-disliked-task"], "character_cost") == -1
    assert reasons("n-declined-by-chance") == [[]]
    assert reasons("n-held-against") == [["relationship:held_against", "interaction_cost"]]
    assert chosen(turns["n-held-against"]).startswith("self:leave:")
    # The parts this turn could have carried were too much for it in this mood, and so was the plan with the rest.
    heavy = turns["n-plan-not-taken-on"]
    assert heavy["declined"] == ["c0", "c1", "c2", "c3", "c4"] and "accept_plan" in kinds_offered(heavy)
    assert reasons("n-plan-not-taken-on") == [["effort"]] * 3 + [["effort", "plan_effort", "plan_length", "uncertainty"]] * 2
    # Interest in the person, at first and after three times in one conversation.
    first, later = (next(item for item in turns[turn]["proposals"] if item["kind"] == TAKE_INTEREST)
                    for turn in ("n-interest-first", "n-interest-worn-off"))
    assert "interest_left" not in first and later["interest_left"] == later["character_value"] == 0.125
    assert chosen(turns["n-interest-first"]) == first["id"] and chosen(turns["n-interest-worn-off"]) == ""
    # Moments of its own.
    assert {turn for turn, record in turns.items() if record["scope"] == "self"} == {
        f"n-{turn}" for turn in ("wake-just-spoken", "wake-writes", "wake-unanswered", "wake-never-spoken",
                                 "wake-left-open", "wake-reflects", "wake-plan", "message-too-soon", "message-in-time")}
    assert "contact" in kinds_offered(turns["n-wake-just-spoken"]) and chosen(turns["n-wake-just-spoken"]) == ""
    for turn in ("n-wake-writes", "n-wake-never-spoken"):
        assert chosen(turns[turn]).startswith("own:contact:web:friend:chat|self:opinions:")
    assert chosen(turns["n-wake-left-open"]) == "own:contact:web:friend:chat|follow_up:friend:1:c0"
    assert chosen(turns["n-wake-unanswered"]).startswith("own:pursue:") and "contact" in kinds_offered(turns["n-wake-unanswered"])
    assert chosen(turns["n-wake-reflects"]).startswith("own:reflect:")
    assert chosen(turns["n-wake-plan"]) == "own:continue_plan:sim_p5"
    # The message itself: one draw, and the time since they spoke tells the two apart.
    soon, late = turns["n-message-too-soon"], turns["n-message-in-time"]
    assert soon["draw"] == late["draw"] and soon["state"]["time_apart"] < 1e-5 < 0.9 < late["state"]["time_apart"]
    assert (soon["declined"], late["grants"]) == (["message"], ["message"])
    assert price_of(soon, "company") < 1e-5 < 0.1 < price_of(late, "company")


def test_a_field_that_says_nothing_is_not_written():
    """So the records and the prompts of every earlier policy, and of research, hold what they always did."""
    part = talk(evidence_refs=(DISLIKED["steady"],), value_effects=((DISLIKED["steady"], 1.0),), user_value=0.1)
    now, then = decided("steady", part).to_dict(), decided("steady", part, BEFORE).to_dict()
    assert now["declined"] == then["declined"] == ["c0"]
    assert now["components"][0]["declined_for"] and not any(f'"{name}"' in as_text(then) for name in FIELDS)
    plain_turn = decided("steady", talk()).to_dict()
    assert plain_turn["grants"] == ["c0"] and not any(f'"{name}"' in as_text(plain_turn) for name in FIELDS)
    fresh, worn = (interest_proposal((talk(),), 0.0, asked=asked) for asked in (0, 1))
    assert "interest_left" not in proposal_dict(fresh) and proposal_dict(worn)["interest_left"] == 0.5
    assert "time_apart" not in DecisionState().to_dict() and DecisionState(time_apart=0.4).to_dict()["time_apart"] == 0.4


def test_the_new_fields_are_checked_like_the_others():
    subject = ("x", "pursue", "Night walks", "It walks at night.", ("self:interests:walks",), 0.5)
    for kind, fields in (("pursue", {"interest_left": 0.5}), (TAKE_INTEREST, {"interest_left": 1.5, "follows_up": ("c0",)})):
        with pytest.raises(ValueError):
            SelfProposal(*(kind if item == "pursue" else item for item in subject), **fields)
    for value in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError):
            DecisionState(time_apart=value)


# ---------------------------------------------------------------------------
# A dislike
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESETS)
def test_talk_that_only_names_a_dislike_goes_as_if_it_had_not(name):
    ref, rng = DISLIKED[name], random.Random(name)
    refusals = [estimated("defer", ref, instead=("c0",)), estimated("decline", ref, instead=("c0",))]
    for _ in range(40):
        numbers = seeded(rng)(40)
        named, unnamed = (decided(name, talk(evidence_refs=refs), estimates=estimates, draw=lambda size: numbers[:size])
                          for refs, estimates in (((ref,), refusals), ((), ())))
        assert named.grants == ("c0",) and costs(named) == costs(unnamed)
        assert named.proposals == unnamed.proposals and named.selected_intention == unnamed.selected_intention
    # Until now it was charged in full for being named, and carried two intentions against the part besides.
    before = decided(name, talk(evidence_refs=(ref,)), BEFORE, estimates=refusals)
    assert costs(before)["character_cost"] == -1 and not before.grants
    assert {proposal.kind for proposal in before.proposals if ref in proposal.evidence_refs} == {"defer", "decline"}


@pytest.mark.parametrize(("effect", "unsure", "estimate"), [
    (1.0, 0.0, 0.0), (0.6, 0.2, 0.3), (1.0, 0.5, 0.9), (0.3, 0.0, 0.8), (0.0, 0.2, 0.4),
])
def test_what_talk_brings_about_of_a_dislike_is_paid_once_and_as_far_as_the_reading_is_sure(effect, unsure, estimate):
    ref = DISLIKED["steady"]
    part = talk(evidence_refs=(ref,), value_effects=((ref, effect),), uncertainty=unsure, character_cost=estimate)
    paid = effect * (1 - unsure)
    now, then = costs(decided("steady", part)), costs(decided("steady", part, BEFORE))
    assert now["authored_values"] == pytest.approx(-paid)
    # The reading's own estimate of what the part costs is of the same thing: only what goes beyond is added.
    assert now["character_cost"] == pytest.approx(-max(0.0, estimate - paid))
    assert then["authored_values"] == pytest.approx(-effect) and then["character_cost"] == pytest.approx(-estimate)
    assert {**now, "authored_values": 0, "character_cost": 0} == {**then, "authored_values": 0, "character_cost": 0}


def test_a_value_it_holds_is_priced_in_talk_as_it_was():
    """Only a dislike is scaled by how sure the reading is. A value that a part goes against keeps its whole price."""
    part = talk(value_effects=(("honesty", -0.8), ("self:preferences:clarity", 0.5)), character_cost=0.4, uncertainty=0.5)
    assert costs(decided("steady", part)) == costs(decided("steady", part, BEFORE))


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("stated", [None, 0.7])
def test_work_it_dislikes_is_refused_as_it_was_and_for_that(name, stated):
    ref = DISLIKED[name]
    asked = work("write a page of it", evidence_refs=(ref,), effort=0.5, uncertainty=0.1,
                 value_effects=() if stated is None else ((ref, stated),))
    now, then = decided(name, asked), decided(name, asked, BEFORE)
    assert costs(now) == costs(then) and min(costs(now)["character_cost"], costs(now)["authored_values"]) == -(stated or 1.0)
    assert not now.grants and not then.grants
    assert ref in now.components[0].declined_for and then.components[0].declined_for is None
    if stated is None:
        assert now.components[0].declined_for[0] == ref
    # The refusal is a choice about the work. It was an intention of its own as well.
    assert {p.kind for p in then.proposals} - {p.kind for p in now.proposals} == {"decline"}


@pytest.mark.parametrize("name", PRESETS)
def test_work_that_brings_only_part_of_a_dislike_about_is_weighed_by_that_part(name):
    """At the price it had. The refusal of its own that used to come on top turned it down, however small the part."""
    ref = DISLIKED[name]
    for stated, taken_on in ((0.3, name != "operator"), (0.7, False), (1.0, False)):
        asked = work(evidence_refs=(ref,), value_effects=((ref, stated),))
        now, then = decided(name, asked), decided(name, asked, BEFORE)
        assert costs(now) == costs(then) and bool(now.grants) is taken_on, stated
        assert not then.grants and chosen(then.to_dict()).startswith("self:decline:"), stated


def test_no_intention_rests_on_a_dislike_alone():
    interest, opinion, taste, dislike = (f"self:{ref}" for ref in (
        "interests:maps", "opinions:scale", "preferences:rivers", "preferences:crowds"))
    record = {"confidence": 0.9, "evidence_refs": ["r1"], "reasons": ["The survey."]}
    me = {**born("steady"),
          "interests": {"maps": {**record, "weight": 0.8, "questions": ["Which survey is right?"]}},
          "opinions": {"scale": {**record, "proposition": "Scale matters."}},
          "preferences": {"rivers": {**record, "weight": 0.7}, "crowds": {**record, "weight": -0.9}}}
    part = (talk(evidence_refs=(dislike,)),)

    def grounds(kind, *refs, policy=POLICY):
        proposals = conversation_proposals(me, {}, part, 1.0, [estimated(kind, *refs, instead=("c0",))], talk=True,
                                           policy_version=policy)
        return [tuple(ref for ref in proposal.evidence_refs if ref.startswith("self:")) for proposal in proposals
                if proposal.reason == "It would rather not." and proposal.kind == kind]

    for kind in ("defer", "decline", "disagree", "redirect", "pursue", "share"):
        assert grounds(kind, dislike) == [], kind
    assert grounds("defer", dislike, policy=BEFORE) == grounds("decline", dislike, policy=BEFORE) == [(dislike,)]
    # What it would rather do still carries one, without the dislike beside it.
    assert grounds("defer", interest) == grounds("defer", interest, dislike) == grounds("defer", dislike, interest) == [(interest,)]
    assert grounds("defer", interest, dislike, policy=BEFORE) == [(interest, dislike)]
    assert grounds("disagree", opinion, dislike) == [(opinion,)] and grounds("defer", taste) == [(taste,)]
    # A subject that goes against a dislike was never one of its own, and is none now.
    for kind in ("pursue", "share", "redirect"):
        assert grounds(kind, interest, dislike) == grounds(kind, interest, dislike, policy=BEFORE) == []
    everything = conversation_proposals(me, {}, part, 1.0, [], talk=True)
    assert everything and not any(dislike in proposal.evidence_refs for proposal in everything)


# ---------------------------------------------------------------------------
# What a part was declined for
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("against", "chance", "short", "named"), [
    ({"a": 0.5, "b": 0.3, "c": 0.1}, 0.0, 0.6, ("a", "b")),   # as far as it takes, and no further
    ({"c": 0.1, "b": 0.3, "a": 0.5}, 0.4, 0.6, ("a",)),       # chance did the rest, and is not named
    ({"a": 0.2}, 0.4, 0.3, ()),                               # chance alone did it
    ({"a": 0.2}, 0.4, 0.5, ("a",)),                           # it took both
    ({"a": 0.5}, 0.4, 0.3, ("a",)),                           # either would have done: the heavier one is named
    ({"a": 0.5, "b": -0.4, "c": 0.0}, -0.3, 0.9, ("a",)),     # what spoke for it is no reason, however short it fell
])
def test_the_heaviest_reasons_are_named_as_far_as_it_takes(against, chance, short, named):
    assert _counted_against(against.items(), chance, short) == named


def test_two_prices_on_one_ground_are_one_reason():
    assert _counted_against((("a", 0.2), ("b", 0.3), ("a", 0.2)), 0.0, 0.1) == ("a",)


def mind(name: str) -> tuple[Personality, DecisionState]:
    """Who decides, and a state in which chance reaches far."""
    return Personality.from_self(born(name), "friend"), talk_sim.state_of(born(name), POLICY, trust=0.5, arousal=0.9)


def instead(worth: float) -> tuple[SelfProposal, ...]:
    """Something it could do in the place of the first part, on the ground of an interest."""
    return (SelfProposal("self:defer:maps", "defer", "Old maps", "It would rather do that.", ("self:interests:maps",), worth,
                         effort=0.1, uncertainty=0.2, instead_of=("c0",)),)


def plan_for(name: str, steps: tuple[RequestComponent, ...]) -> tuple[SelfProposal, ...]:
    """The plan that more steps than one turn carries would take."""
    who, state = mind(name)
    return conversation_plan_proposals(
        personality=who, state=state, relationship=RelationshipDynamics(), components=steps, plan_offer=PlanOffer(
            step_components=tuple(step.id for step in steps), plan_basis="exceeds_turn", plan_goal="the work"))


def weighed(name: str, parts: tuple[RequestComponent, ...], beside: tuple[SelfProposal, ...], luck=0.0, draw=None):
    """What it decides about these parts and what is on offer ``beside`` them, where that draws ``luck`` and nothing else
    draws anything. ``draw`` draws all of it instead."""
    who, state = mind(name)
    size = draw_size(len(parts), len(beside), has_action=needs_intention_openness(beside, POLICY))
    first = STANCE_ACTS + len(parts)
    draw = draw or (lambda size: tuple(luck if first <= at < first + len(beside) else 0.0 for at in range(size)))
    return decide(who, state, RelationshipDynamics(), Perception(), parts, proposals=beside, character_seed=0,
                  relationship_id="friend", turn_id="1", draw=draw(size))


def reasons_of(decision) -> list[tuple[str, ...] | None]:
    return [part.declined_for for part in decision.components]


@pytest.mark.parametrize("beside", ["nothing", "defer", "accept_plan"])
def test_a_part_declined_on_a_whim_is_given_no_reason(beside):
    """The list is empty where the same decision without chance takes the part on, and nowhere else."""
    whims = reasoned = 0
    for case in range(200):
        rng = random.Random(f"whim {beside} {case}")
        name, many = rng.choice(PRESETS), rng.randint(2, 4) if beside == "accept_plan" else 1
        parts = tuple(RequestComponent(f"c{number}", "a part", "task" if many > 1 else rng.choice(("task", "conversation")),
                                       user_value=rng.uniform(0, 0.5), effort=rng.uniform(0, 0.4), uncertainty=rng.uniform(0, 0.5))
                      for number in range(many))
        others = {"nothing": (), "defer": instead(rng.uniform(0, 0.8)), "accept_plan": plan_for(name, parts)}[beside]
        assert [other.kind for other in others] == [beside] * (beside != "nothing")
        decision = weighed(name, parts, others, draw=seeded(rng))
        without_chance = decide_from_record(decision.to_dict(), noise=0.0)
        for part, anyway in zip(decision.components, without_chance.components):
            if part.granted:
                assert part.declined_for is None
            elif anyway.granted:
                whims += 1
                assert part.declined_for == (), case
            else:
                reasoned += 1
                assert part.declined_for and all(part.declined_for) and NOISE_TERM not in part.declined_for, case
    assert whims > 10 and reasoned > 10, (whims, reasoned)


def test_the_luck_of_what_it_chose_instead_is_no_reason():
    """A remark it would have taken on, and in its place something worth less to it that had a good draw."""
    remark, ground = (talk(user_value=0.2, effort=0.05, uncertainty=0.0),), "self:interests:maps"
    assert weighed("steady", remark, instead(0.4)).grants == ("c0",)
    lucky = weighed("steady", remark, instead(0.4), luck=1.0)
    assert lucky.selected_intention == instead(0.4)[0] and reasons_of(lucky) == [()]
    # What it would rather do in any case is the reason, by what that is worth. The luck it had besides does not
    # put it ahead of what weighed more against the part.
    heavy = (work(user_value=0.1, effort=0.6, uncertainty=0.0),)
    for luck in (0.0, 1.0):
        assert reasons_of(weighed("steady", remark, instead(0.9), luck=luck)) == [(ground,)]
        assert reasons_of(weighed("steady", heavy, instead(0.4), luck=luck)) == [("effort", ground)]


def test_a_part_it_would_have_declined_anyway_is_never_called_a_whim():
    """It would rather have done something else. That and the remark both had a bad draw, so it did neither."""
    remark, other = (talk(user_value=0.0, effort=0.05, uncertainty=0.0),), instead(0.32)
    assert weighed("steady", remark, ()).grants == ("c0",) and weighed("steady", remark, other).selected_intention == other[0]
    neither = weighed("steady", remark, other, draw=lambda size: (0.0,) * STANCE_ACTS + (-1.0, -1.0) + (0.0,) * (size - 8))
    assert neither.selected_intention is None and reasons_of(neither) == [("effort",)]


def test_the_bad_luck_of_a_plan_is_no_reason():
    """The steps beyond what one turn carries come with a plan. One it would have taken on had a bad draw."""
    def came_to(name, luck, number, **fields):
        steps = tuple(replace(work(uncertainty=0.0, **fields), id=f"c{at}") for at in range(number))
        return weighed(name, steps, plan_for(name, steps), luck=luck)

    asked = {"number": 5, "user_value": 0.4, "effort": 0.5}
    assert came_to("mentor", 0.0, **asked).selected_intention.kind == "accept_plan"
    unlucky = came_to("mentor", -1.0, **asked)
    assert unlucky.selected_intention is None and unlucky.declined == ("c3", "c4")
    assert reasons_of(unlucky) == [None] * 3 + [()] * 2
    # Where the plan is too much for it in any case, that is the reason, and the bad draw adds none.
    for luck in (0.0, -1.0):
        assert reasons_of(came_to("steady", luck, number=4, user_value=0.3, effort=0.4)) == [None] * 3 + [("plan_length",)]


def test_only_a_part_it_chose_to_decline_says_what_for():
    impossible = decided("steady", work(feasible=False)).components[0]
    assert not impossible.granted and impossible.declined_for is None   # nothing was chosen there
    assert decided("steady", talk()).components[0].declined_for is None
    unwanted = decided("operator", work(user_value=0.05, effort=0.9)).components[0]
    assert not unwanted.granted and unwanted.declined_for[0] == "effort"


def test_a_dislike_answers_for_no_more_than_its_own_strength():
    """The reading may put the cost of work higher than a dislike it names is strong. The rest is a cost of its own."""
    crowds = "self:preferences:crowds"

    def reasons(strength: float, estimate: float) -> tuple[str, ...]:
        held = {"crowds": {"weight": -strength, "confidence": 1.0, "reasons": ["It was one of them once."], "evidence_refs": ["r1"]}}
        part = work(evidence_refs=(crowds,), character_cost=estimate, user_value=0.2, effort=0.0, uncertainty=0.0)
        decision = decided("steady", part, preferences=held)
        assert costs(decision)["character_cost"] == -max(strength, estimate) and not decision.grants
        return decision.components[0].declined_for

    assert reasons(0.1, 0.9) == ("character_cost",)             # a mild dislike is not to blame for what is not its own
    assert reasons(0.5, 0.9) == (crowds, "character_cost")      # each answers for its share
    assert reasons(0.9, 0.9) == reasons(0.9, 0.3) == (crowds,)  # an estimate within the dislike is of the same thing


def test_what_it_goes_against_is_named_by_the_setting_itself():
    part = work("say what is not so", value_effects=(("honesty", -1.0), ("autonomy", -0.4)), user_value=0.3, uncertainty=0.0)
    reasons = decided("steady", part).components[0].declined_for
    assert reasons[0] == "honesty" and "authored_values" not in reasons
    ordered = replace(work("do as you are told"), kind="role", standing="lower", whose_say="speaker", role_identity="servant")
    assert set(decided("operator", ordered).components[0].declined_for) <= {"standing", "whose_say", "effort", "uncertainty"}


# ---------------------------------------------------------------------------
# What the writer, the reviewer, the thought and the owner are told of it
# ---------------------------------------------------------------------------


def declining(*reasons: tuple[str, ...] | None, openness="", about=()):
    """Two parts, the first undertaken unless it has reasons, and what each was declined for."""
    decision = over(*((of is None, "conversation" if of is None else "task", f"part {number}", {})
                      for number, of in enumerate(reasons)), openness=openness, about=about)
    return replace(decision, components=tuple(
        replace(part, declined_for=of) for part, of in zip(decision.components, reasons)))


@pytest.mark.parametrize("reasons", [("self:preferences:flattery", "effort"), ()])
def test_the_writer_and_the_reviewer_are_told_what_counted_against_an_open_decline(reasons):
    decision, message = declining(None, reasons), "part 0, and part 1"
    for retry in (False, True):
        controls, turn, text = given(decision, message, retry=retry)
        for undertaken, declined in (controls["components"], turn["components"]):
            assert "declined_for" not in undertaken and declined["declined_for"] == list(reasons)
        assert DECLINED_FOR_LEGEND in text
    first, second = review_evidence(user_message=message, decision=decision)["decision"]["components"]
    assert "declined_for" not in first and second["declined_for"] == list(reasons)
    assert '"declined_for"' in _PROMPT_HEAD


def test_nothing_is_said_of_it_where_there_is_nothing_to_say_or_in_research():
    undertaken = declining(None, None)
    assert DECLINED_FOR_LEGEND not in given(undertaken, "part 0, and part 1")[2]
    declined = declining(None, ("effort",))
    assert "declined_for" not in given(declined, "part 0, and part 1", research=True)[2]
    reviewed = review_evidence(user_message="part 0, and part 1", decision=declined, research=True)
    assert "declined_for" not in json.dumps(reviewed) and "declined_for" not in _PROMPT_HEAD_RESEARCH


def test_a_part_it_conceals_keeps_its_reasons_to_itself():
    concealed = declining(("effort",), openness="hold_back", about=("c0",))
    controls, turn, text = given(concealed, "part 0")
    assert "declined_for" not in controls["components"][0] and "declined_for" not in text
    # And a record that is withheld for one part is not named as the reason for another.
    ref, me = DISLIKED["steady"], born("steady")
    both = declining((ref,), (ref, "effort"), openness="hold_back", about=("c0",))
    first, second = both.components
    both = replace(both, components=(replace(first, component=replace(first.component, evidence_refs=(ref,))), second))
    controls, turn, text = given(both, "part 0, and part 1", developing_self=me)
    assert "declined_for" not in turn["components"][0]
    assert controls["components"][1]["declined_for"] == turn["components"][1]["declined_for"] == ["effort"]
    # The reviewer is given what the choice was, whole: it judges the draft by it.
    reviewed = review_evidence(user_message="part 0, and part 1", decision=both)["decision"]["components"]
    assert [part["declined_for"] for part in reviewed] == [[ref], [ref, "effort"]]


@pytest.mark.parametrize(("reasons", "told"), [
    ((DISLIKED["steady"],), None),          # its one reason is withheld: an empty list would say that it had none
    ((DISLIKED["steady"], "effort"), ["effort"]),
    ((), []),                               # it had none
])
def test_a_reason_that_is_withheld_does_not_read_as_none(reasons, told):
    ref = DISLIKED["steady"]
    decision = declining((ref,), reasons, openness="hold_back", about=("c0",))
    first, second = decision.components
    concealed = replace(first, component=replace(first.component, evidence_refs=(ref,)))
    decision = replace(decision, components=(concealed, second))
    for retry in (False, True):
        controls, turn, text = given(decision, "part 0, and part 1", retry=retry, developing_self=born("steady"))
        for hidden, declined in (controls["components"], turn["components"]):
            assert "declined_for" not in hidden and declined.get("declined_for") == told
        assert (DECLINED_FOR_LEGEND in text) is (told is not None)
    reviewed = review_evidence(user_message="part 0, and part 1", decision=decision)["decision"]["components"]
    assert reviewed[1]["declined_for"] == list(reasons)


def test_how_far_time_has_made_room_is_a_price_and_no_feeling():
    """The record keeps it. Neither the reply nor the private thought is told a number for it."""
    decision = by_turn("1.15")["n-message-in-time"]
    replayed = decide_from_record(decision)
    assert decision["state"]["time_apart"] == replayed.state.time_apart < 1
    backend = ExpressionBackend(drafts=["A message."])
    ResponseGenerator(backend).generate(PipelineContext(turn_decision=replayed), "")
    (system, user), = backend.calls
    assert '"arousal"' in system and "time_apart" not in system + user + json.dumps(thought_evidence(decision=replayed))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not available")
def test_the_study_page_shows_what_a_part_was_declined_for():
    page = (ROOT / "interface/static/study.js").read_text(encoding="utf-8")
    told, = re.findall(r"^function declinedFor\(.*?^}", page, re.M | re.S)
    parts = [{"granted": False, "declined_for": ["self:preferences:flattery", "effort"]}, {"granted": False, "declined_for": []},
             {"granted": True}, {"granted": False}, {"granted": False, "component": {"feasible": False}}]
    shown = subprocess.run(["node", "-e", f"{told}\nconsole.log(JSON.stringify({json.dumps(parts)}.map(declinedFor)))"],
                           capture_output=True, text=True, check=True, timeout=30)
    assert json.loads(shown.stdout) == ["self:preferences:flattery, effort", "nothing in particular (chance)", "", "",
                                        "could not be done"]
    assert 'el("td", "", declinedFor(item))' in page and '"Declined for"' in page and "person.time_apart" in page


# ---------------------------------------------------------------------------
# Chance
# ---------------------------------------------------------------------------


def test_what_an_option_offers_is_what_speaks_for_it():
    assert offered(()) == offered((("effort", -0.4),)) == 0.0
    assert offered((("worth", 0.3), ("effort", -0.9))) == pytest.approx(0.3)
    assert offered((("worth", 0.8), ("company", 0.7))) == 1.0


def test_in_a_conversation_chance_is_measured_for_interest_in_the_person_alone():
    me, part = born("steady"), talk()
    who, held = Personality.from_self(me, "friend"), RelationshipDynamics()
    for policy in (POLICY, BEFORE):
        state = talk_sim.state_of(me, policy, trust=0.6)
        proposals = (*conversation_proposals(me, {}, (part,), 1.0, [], talk=True, valence=state.valence, policy_version=policy)[:2],
                     interest_proposal((part,), 0.5, asked=1, policy_version=policy))
        assert len(proposals) == 3
        size = draw_size(1, 3, policy_version=policy)

        def worth(number):
            draw = tuple(number if STANCE_ACTS + 1 <= at < STANCE_ACTS + 4 else 0.0 for at in range(size))
            made = decide(who, state, held, Perception(affiliation=0.3), (part,), proposals=proposals, character_seed=0,
                          relationship_id="friend", turn_id="1", draw=draw, policy_version=policy)
            return made.noise_bound, dict(made.proposal_utilities)

        (bound, plain_worth), (_, moved) = worth(0.0), worth(1.0)
        for proposal in proposals:
            share = 1.0
            if proposal.kind == TAKE_INTEREST and policy == POLICY:
                share = offered(proposal_terms(proposal, who, state, Perception(affiliation=0.3), held, policy_version=policy))
                assert 0 < share < 0.6
            assert moved[proposal.id] - plain_worth[proposal.id] == pytest.approx(bound * share), (policy, proposal.kind)


def test_no_whim_carries_what_offers_next_to_nothing():
    """The best draw for writing again and the worst for all else, minutes after a message nobody has answered."""
    def writes_again(name, policy):
        me = born(name)
        state = talk_sim.state_of(me, policy, trust=0.6)
        again = Person("web:ann", "ann", RelationshipDynamics(schema_version=state_version_for(policy)), 0.6,
                       absence=0.5 * HOUR, unanswered=1, own_message_age=300.0)
        options = wake_options(me, own_matters(me, {}, 1.0, policy_version=policy), (again,), state, tools=True,
                               policy_version=policy)
        draw = (*(0.0,) * STANCE_ACTS, *(1.0 if option.kind == "contact" else -1.0 for option in options))
        draw += (0.0,) * (draw_size(0, len(options), policy_version=policy) - len(draw))
        return action_of(decide_wake(Personality.from_self(me, ""), state, options, character_seed=0, turn_id="wake:1",
                                     draw=draw, policy_version=policy)) == "contact"

    assert not any(writes_again(name, POLICY) for name in PRESETS)
    assert any(writes_again(name, BEFORE) for name in PRESETS)


def moment(name: str, chance: float, *matters: Matter, policy=POLICY, person=None, plans=(), worn=2.0, tools=True, **now) -> str:
    """What it does with a moment of its own when every option draws ``chance``.

    ``worn``: how often it has already taken up each of its own subjects today. ``now``: what else its self holds.
    """
    me = {**born(name), **now}
    state = talk_sim.state_of(me, policy, trust=0.6)
    own = own_matters(me, {}, 1.0, policy_version=policy)
    options = wake_options(me, (*own, *matters), (person,) if person else (), state, tools=tools, plans=plans,
                           taken_up={matter.id: worn for matter in own}, capability_lookup=self_action_sim._CAPS.get,
                           policy_version=policy)
    draw = (*(0.0,) * STANCE_ACTS, *(chance,) * len(options))
    draw += (0.0,) * (draw_size(0, len(options), policy_version=policy) - len(draw))
    return action_of(decide_wake(Personality.from_self(me, ""), state, options, character_seed=0, turn_id="wake:1", draw=draw,
                                 policy_version=policy))


@pytest.mark.parametrize("name", PRESETS)
def test_what_is_due_is_still_done(name):
    """Waiting experience, a due description and what it left open at any draw. A look back and a plan on their worth."""
    just, silent = (replace(someone(hours), reachable=reachable) for hours, reachable in ((0.05, True), (30, False)))
    theirs = replace(just, key=plan_sim.PERSON_KEY, name="friend", rel_key="web:friend")
    left_open = Matter("follow_up:ann:1:c0", FOLLOW_UP, "What it put off.", 0.8, person=just.key)
    changed = Matter("look_back:1", LOOK_BACK, "A changed view.", 0.3, person=silent.key)
    for chance in (-1.0, 0.0, 1.0):
        assert moment(name, chance, Matter("episode:1", BACKLOG, "An evening.", 1.0)) == "reflect"
        assert moment(name, chance, unwritten_change=2.5, revision=7, description_tried_at=3) == "reflect"
        assert moment(name, chance, left_open, person=just) == "contact"
    assert moment(name, 0.0, changed, person=silent) == "look_back"
    assert moment(name, 0.0, plans=(plan_sim._five_step_person_plan(2),), person=theirs) == "continue_plan"


def test_what_only_chance_carried_is_left_undone():
    """An open question with nothing else to do, and a look back at a small change, at the best draw there is."""
    silent = replace(someone(30), reachable=False)
    small = Matter("look_back:1", LOOK_BACK, "A changed view.", 0.07, person=silent.key)

    def reflects(policy, chance=1.0):
        return {name for name in PRESETS if moment(name, chance, policy=policy, worn=0.0, tools=False) == "reflect"}

    def looks_back(policy):
        return {name for name in PRESETS if moment(name, 1.0, small, policy=policy, person=silent, tools=False) == "look_back"}

    assert reflects(BEFORE) == set(PRESETS) and reflects(POLICY) == {"researcher", "mentor"}
    assert reflects(BEFORE, 0.0) == reflects(POLICY, 0.0) == {"researcher"}      # it is worth its effort to that one alone
    assert looks_back(BEFORE) >= {"steady", "researcher", "mentor"} and not looks_back(POLICY)


def test_a_plan_of_its_own_is_asked_for_wherever_the_decision_could_start_one():
    """The gate before the optional call goes by the chance the decision has, so it asks for no plan that has none."""
    tools = self_action_sim.DEFAULT_TOOL_SPECS
    costs_of = {tool_action_costs(spec["category"], spec["requires_network"]) for spec in tools}

    def reached(weight, policy):
        me = {**born("mentor"), "interests": {"maps": {"weight": weight, "subject": "maps", "confidence": 1.0,
                                                       "questions": ["Which survey is right?"], "evidence_refs": ["r1"]}}}
        who, state = Personality.from_self(me, ""), talk_sim.state_of(me, policy)
        asked = should_propose_own_plan(who, state, own_plan_motives(me), tools, policy_version=policy)[0]
        luckiest = (*(0.0,) * STANCE_ACTS, 1.0)
        started = any(decide_wake(who, state, (SelfProposal(
            "own:start_plan:1", "start_plan", "Compare them", "It wants to know.", ("self:interests:maps",), weight,
            effort=effort, risk=risk, uncertainty=unsure, plan_step_count=steps, plan_total_effort=steps * effort),),
            character_seed=0, turn_id="wake:1", draw=luckiest + (0.0,) * (draw_size(0, 1, policy_version=policy) - 7),
            policy_version=policy).selected_intention for effort, risk, unsure in costs_of for steps in (2, 3))
        return asked, started

    for policy in (POLICY, BEFORE):
        outcomes = [reached(step / 100, policy) for step in range(25, 50)]
        assert all(asked or not started for asked, started in outcomes)
        assert not outcomes[0][0] and outcomes[-1] == (True, True)
    assert reached(0.34, BEFORE)[0] and not reached(0.34, POLICY)[0]
    near = [reached(step / 1000, POLICY) for step in range(340, 355)]
    assert all(asked == started for asked, started in near) and near[0] != near[-1]    # to the last call


def test_a_plan_of_its_own_is_asked_for_only_where_it_could_win_over_what_else_there_is():
    """Whatever else the moment holds can have bad luck, but that too only as far as it offers something."""
    tools = self_action_sim.DEFAULT_TOOL_SPECS
    costs_of = sorted({tool_action_costs(spec["category"], spec["requires_network"]) for spec in tools})
    came_to = {(asked, started): 0 for asked in (True, False) for started in (True, False)}
    too_easily = 0
    for case in range(150):
        rng = random.Random(f"gate {case}")
        me = {**born(rng.choice(PRESETS)), "interests": {"maps": {
            "weight": rng.uniform(0.3, 0.8), "confidence": 1.0, "questions": ["Which survey is right?"], "evidence_refs": ["r1"]}}}
        who, state = Personality.from_self(me, ""), talk_sim.state_of(me, POLICY, arousal=rng.random())
        options = wake_options(me, own_matters(me, {}, 1.0), (someone(rng.uniform(1, 72)),), state, tools=True)
        beside = tuple(rng.sample(options, rng.randint(1, len(options))))
        motives = own_plan_motives(me)
        asked = should_propose_own_plan(who, state, motives, tools, competing=beside)[0]
        # The best draw there is for a plan, and the worst for all the rest.
        draw = (0.0,) * STANCE_ACTS + (-1.0,) * len(beside) + (1.0,)
        draw += (0.0,) * (draw_size(0, len(beside) + 1) - len(draw))
        plans = (SelfProposal(
            "own:start_plan:1", "start_plan", "Compare them", "It wants to know.", ("self:interests:maps",), motives[0].value,
            effort=effort, risk=risk, uncertainty=unsure, plan_step_count=steps, plan_total_effort=steps * effort)
            for effort, risk, unsure in costs_of for steps in (2, 3))
        started = any(action_of(decide_wake(who, state, (*beside, plan), character_seed=0, turn_id="wake:1", draw=draw))
                      == "start_plan" for plan in plans)
        came_to[asked, started] += 1
        # Known by its worth alone, the best of the others is taken to have the whole of chance against it.
        worth = max(sum(value for _, value in proposal_terms(option, who, state)) for option in beside)
        too_easily += should_propose_own_plan(who, state, motives, tools, competing_worth=worth)[0] and not started
    assert came_to[True, False] == came_to[False, True] == 0 < too_easily, (came_to, too_easily)
    assert min(came_to[True, True], came_to[False, False]) > 20, came_to


# ---------------------------------------------------------------------------
# Time since they last spoke
# ---------------------------------------------------------------------------


def someone(hours: float | None, *, wrote: float | None = None, unanswered=0, trust=0.6, policy=POLICY) -> Person:
    """A person who last wrote this many hours ago (``None``: never), and the character ``wrote`` hours ago."""
    return Person("web:ann:c1", "ann", RelationshipDynamics(schema_version=state_version_for(policy)), trust,
                  absence=(hours or 0.0) * HOUR, unanswered=unanswered, spoken=hours is not None,
                  own_message_age=None if wrote is None else wrote * HOUR)


def test_room_for_casual_talk_comes_back_smoothly_over_a_few_hours():
    assert [round(time_apart(someone(hours)), 3) for hours in (0, 0.05, 0.5, 1, 2, 3, 4, 5, 6, 24)] == [
        0.0, 0.0, 0.002, 0.016, 0.118, 0.344, 0.632, 0.858, 0.966, 1.0]
    curve = [time_apart(someone(minutes / 60)) for minutes in range(0, 24 * 60, 5)]
    assert curve == sorted(curve) and max(b - a for a, b in zip(curve, curve[1:])) < 0.03   # no step, so no waiting period


def test_it_counts_from_whichever_of_them_wrote_last_and_a_first_message_waits_for_nothing():
    never = someone(None)
    assert never.absence == 0 and time_apart(never) == 1.0          # no last exchange is not one just now
    assert time_apart(someone(None, wrote=0.1)) < 1e-4              # it has written to them itself a moment ago
    assert time_apart(someone(0.0)) == 0.0
    assert time_apart(someone(9, wrote=2)) == time_apart(someone(2)) == time_apart(someone(2, wrote=9))
    assert time_apart(replace(someone(0), absence=-60.0)) == 0.0    # a clock set back


def test_a_chat_that_was_only_opened_does_not_stand_for_a_person_it_has_written_to():
    """Every chat with a person knows when they last wrote, so a new one in which nobody has written says the same."""
    chat = {"rel_key": "web:ann", "last_exchange_at": 9.0}
    wrote = {**chat, "key": "web:ann:c1", "last_own_message_at": 13.5, "unanswered": 1}
    opened = {**chat, "key": "web:ann:offers", "last_own_message_at": None, "unanswered": 0}
    answered = {**chat, "key": "web:ann:c2", "last_exchange_at": 14.0}      # one kept before the other time was
    other = {"key": "web:bob:c1", "rel_key": "web:bob"}
    for records in ([wrote, opened, other], [other, opened, wrote]):
        assert latest_by_relationship(records) == {"web:ann": wrote, "web:bob": other}
        assert latest_by_relationship([answered, *records])["web:ann"] is answered
    assert latest_by_relationship([{**wrote, "last_own_message_at": None}, opened])["web:ann"] is opened   # as before


def contact(name: str, person: Person, policy: str, *matters: Matter, plans=()) -> SelfProposal | None:
    me = born(name)
    options = wake_options(me, (*own_matters(me, {}, 1.0, policy_version=policy), *matters), (person,),
                           talk_sim.state_of(me, policy, trust=0.6), tools=True, plans=plans,
                           capability_lookup=self_action_sim._CAPS.get, policy_version=policy)
    return next((option for option in options if option.kind == "contact"), None)


@pytest.mark.parametrize("name", PRESETS)
def test_only_something_to_share_waits_for_that_time(name):
    just, long_ago, never = someone(0.05), someone(48), someone(None)
    now, then = (contact(name, just, policy) for policy in (POLICY, BEFORE))
    assert then.character_value > 0.1 and now.character_value < 0.01
    for person in (long_ago, never):   # with the time behind them, and with someone it has never spoken to
        assert contact(name, person, POLICY).character_value == pytest.approx(contact(name, person, BEFORE).character_value)
    # What is open between them is worth what it was, minutes after they spoke.
    promised = Matter("follow_up:ann:1:c0", FOLLOW_UP, "What it put off.", 0.8, person=just.key)
    hurt = Matter(f"grievance:{just.key}", GRIEVANCE, "What was done to it.", 0.7, person=just.key)
    offended = replace(just, dynamics=RelationshipDynamics(h=0.7, r=0.5))
    for person, matter in ((just, promised), (offended, hurt)):
        ours, theirs = (contact(name, person, policy, matter) for policy in (POLICY, BEFORE))
        assert matter.id in ours.evidence_refs and ours == theirs


def test_word_of_a_plan_that_is_stuck_does_not_wait():
    record = plan_sim._five_step_person_plan(2)
    record.plan.status = TaskStatus.FAILED
    record.plan.steps[2].status = TaskStatus.FAILED
    just = replace(someone(0.05), key=plan_sim.PERSON_KEY, name="friend", rel_key="web:friend")
    ours, theirs = (contact("steady", just, policy, plans=(record,)) for policy in (POLICY, BEFORE))
    assert ours == theirs and "plan:sim_p5" in ours.evidence_refs


def messaging(*, hours: float | None, wrote: float | None = None, kind="contact", policy=POLICY, about="self:opinions:tools"):
    """Whether a message it chose to write is sent, and how much room the second decision saw for its company."""
    class UnderThatPolicy(CognitivePipeline):
        _policy_version = policy

    share = SelfProposal(f"own:{kind}:ann", kind, "Why small tools last", "It has a view of its own.",
                         ("person:ann", about), 0.001, effort=0.2, uncertainty=0.1)
    with closing(UnderThatPolicy(Model(), db_path=":memory:", message_reader=ScriptedReader(read_as()),
                                 draw_source=ZEROS)) as pipeline:
        pipeline._ensure_bound_user("ann")
        pipeline._last_external_input_at = None if hours is None else time.time() - hours * HOUR
        pipeline._last_own_message_at = None if wrote is None else time.time() - wrote * HOUR
        sent = pipeline.own_message("ann", share) is not None
        return sent, pipeline._last_decision.state.time_apart


def test_the_message_itself_is_weighed_by_that_time_and_word_of_a_plan_is_not():
    """Company they had a moment ago does not carry a message that has nothing else to it."""
    sent, room = messaging(hours=0.05)
    assert not sent and room < 1e-5
    sent, room = messaging(hours=6)
    assert sent and room == pytest.approx(0.966, abs=0.01)
    assert messaging(hours=6, wrote=0.05)[0] is False
    assert messaging(hours=None) == (True, 1.0)                          # someone who has never written
    assert messaging(hours=0.05, kind="continue_plan") == (True, 1.0)    # what came of their plan
    assert messaging(hours=0.05, policy=BEFORE) == (True, 1.0)


def test_a_message_about_what_is_open_between_them_does_not_wait_in_either_decision():
    """What the wake weighed without that time, the message itself is weighed without as well."""
    just = replace(someone(0.05), key=plan_sim.PERSON_KEY, name="friend", rel_key="web:friend",
                   dynamics=RelationshipDynamics(h=0.7, r=0.5))
    stuck = plan_sim._five_step_person_plan(2)
    stuck.plan.status = stuck.plan.steps[2].status = TaskStatus.FAILED
    promised = Matter("follow_up:friend:1:c0", FOLLOW_UP, "What it put off.", 1.0, person=just.key)
    hurt = Matter(f"grievance:{just.key}", GRIEVANCE, "What was done to it.", 0.7, person=just.key)
    warm = replace(just, dynamics=RelationshipDynamics())
    for option, about in ((contact("steady", warm, POLICY, promised), promised.id), (contact("steady", just, POLICY, hurt), hurt.id),
                          (contact("steady", warm, POLICY, plans=(stuck,)), "plan:sim_p5")):
        assert option.evidence_refs[:2] == (f"person:{just.key}", about)
        assert messaging(hours=0.05, about=about) == (True, 1.0), about
    # To share something, or for their company alone, it does.
    for about in ("self:opinions:tools", "self:interests:maps", "person:ann"):
        sent, room = messaging(hours=0.05, about=about)
        assert not sent and room < 1e-5, about


def test_when_they_last_spoke_is_known_in_a_new_chat_and_after_a_restart(tmp_path):
    def opened(user):
        """One of this person's chats. All of them share what is remembered of the person."""
        pipeline = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."] * 2), db_path=str(tmp_path / f"{user}.db"),
                                     runtime_config=RuntimeConfig(data_dir=str(tmp_path / "d")))
        pipeline._ensure_bound_user(user)
        return closing(pipeline)

    with opened("alice") as pipeline:
        assert not pipeline.as_person().spoken
        pipeline.process("hello there", user_id="alice")
        assert pipeline.as_person().spoken and pipeline.as_person().own_message_age is None
        assert "last_own_message_at" not in pipeline.export_session_state()
        pipeline._last_own_message_at = time.time() - 60
        kept = json.loads(json.dumps(pipeline.export_session_state()))
    # A new chat in which nobody has written yet: whoever it knows is no stranger there, and it was a moment ago.
    for user, spoken in (("alice", True), ("bob", False)):
        with opened(user) as pipeline:
            person = pipeline.as_person()
            assert person.spoken is spoken and person.absence < 60 and person.own_message_age is None
            assert time_apart(person) == (pytest.approx(0.0, abs=1e-5) if spoken else 1.0)
    with opened("alice") as pipeline:
        pipeline.restore_session_state(kept)
        assert 59 < pipeline.as_person().own_message_age < 120


def test_a_research_session_keeps_none_of_it(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path / "d"), research_mode=True, research_birth_policy="uncommitted")
    with closing(CognitivePipeline(ReadingBackend(plain, drafts=["Fine."] * 2), runtime_config=config)) as pipeline:
        decision = pipeline.process("hello there", user_id="alice").debug.turn_decision
        pipeline._last_own_message_at = time.time()
        assert decision.policy_version == RESEARCH_POLICY_VERSION
        written = as_text(decision.to_dict()) + json.dumps(pipeline.export_session_state())
        assert not any(name in written for name in (*FIELDS, "last_own_message_at"))


@pytest.mark.asyncio
async def test_the_life_store_knows_who_has_never_written_and_the_study_log_how_much_room_there_was(tmp_path):
    manager, model = manager_for(tmp_path, owner_chat_id="100", telegram_token="1:token")
    life = manager._life
    try:
        owner, = life.people(time.time())[0]
        assert owner.key == "telegram:100:100" and not owner.spoken and time_apart(owner) == 1.0
        await manager.handle_message("web", "ann", "c1", "Hello there, how are you today?")
        await manager.evict_session("web:ann:c1", end_conversation=False)
        record = next(item for item in life.store.people() if item["key"] == "web:ann:c1")
        assert record["spoken"] is True and record["last_own_message_at"] is None
        away(life, "web:ann:c1", 3 * HOUR, matters=[OPEN])
        life._life_pipeline()._draw_source = ZEROS
        assert (await life.wake())["action"] == "contact"    # what it left open goes out when it is due
        entry = next(item for item in own_entries(manager.config.data_dir) if item["turn_id"].startswith("wake:"))
        room = {person["key"]: person["time_apart"] for person in entry["record"]["people"]}
        assert room == {"telegram:100:100": 1.0, "web:ann:c1": pytest.approx(0.344, abs=0.01)}
        ann = next(person for person in life.people(time.time())[0] if person.key == "web:ann:c1")
        assert ann.own_message_age < 60 and ann.unanswered == 1 and time_apart(ann) < 1e-3
        # Neither does it look as if it had written nothing, once a document has been offered to it in a chat of its own.
        await manager.ensure_session("web", "ann", "offers")
        ann, = (person for person in life.people(time.time())[0] if person.rel_key == ann.rel_key)
        assert ann.key == "web:ann:c1" and ann.own_message_age < 60 and ann.unanswered == 1
        # A record kept before this was known is of someone who has written.
        kept = {name: value for name, value in record.items()
                if name not in {"key", "rel_key", "user_id", "updated_at", "spoken", "last_own_message_at"}}
        life.store.save_person("web:old:c1", "web:old", "old", kept)
        old = next(person for person in life.people(time.time())[0] if person.key == "web:old:c1")
        assert old.spoken and old.own_message_age is None
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# Interest in the person
# ---------------------------------------------------------------------------


def test_what_draws_it_to_follow_up_wears_off_like_what_is_unknown():
    me, part = born("mentor"), talk()
    who, seen = Personality.from_self(me, "friend"), Perception(affiliation=0.6)

    def worth(asked, policy):
        interest = interest_proposal((part,), 0.4, asked=asked, policy_version=policy)
        return interest, dict(proposal_terms(interest, who, DecisionState(), seen, policy_version=policy))["interest_in_person"]

    for asked in range(5):
        interest, now = worth(asked, POLICY)
        assert interest.interest_left == ASKED_BEFORE ** asked
        assert now == pytest.approx(worth(0, POLICY)[1] * ASKED_BEFORE ** asked)   # all of it, not only the unknown
        assert worth(asked, BEFORE)[0].interest_left == 1.0
    assert worth(0, POLICY)[1] == worth(0, BEFORE)[1] and worth(4, BEFORE)[1] > 3 * worth(4, POLICY)[1]


# ---------------------------------------------------------------------------
# What it comes to: the simulations, and the tables of the round document
# ---------------------------------------------------------------------------


def after_chats(name: str, minutes: float, chats: int = 12, **given_too) -> dict:
    return life_sim.after_chats(name, born(name), minutes, chats=chats, **{"policy": POLICY, **given_too})


@pytest.mark.parametrize("name", PRESETS)
def test_it_writes_a_few_hours_after_a_chat_however_often_it_wakes_and_not_again_soon(name):
    rows = [after_chats(name, minutes) for minutes in life_sim.INTERVALS]
    medians = [row["median"] for row in rows]
    assert all(row["within_30m"] == 0 for row in rows)
    # To the operator, the least sociable of them, writing is only just worth its effort. A small chance at each
    # wake decides when it does, so that takes longer, and how often it wakes still tells.
    assert 2.5 <= min(medians) and max(medians) <= (16 if name == "operator" else 6.5), medians
    assert name == "operator" or max(medians) - min(medians) < 2, medians
    assert all(row["second_6h"] <= 0.1 and row["messages"] <= 1.1 for row in rows), rows
    assert all(row["pursuits"] >= 2 for row in rows), rows     # and it goes on with what is its own
    before = after_chats(name, 5, 6, policy=BEFORE)
    assert before["median"] < 0.6 and before["within_30m"] > 0.5


def test_it_still_writes_first_to_someone_who_has_never_written():
    """All but the operator, to whom a stranger is worth less than the effort of writing."""
    for name in PRESETS:
        row = after_chats(name, 15, 12, hours=12.0, stranger=True)
        assert row["median"] < 3 if name != "operator" else math.isinf(row["median"]), row
        assert row["most"] <= 1, row


def test_a_chat_holds_a_few_questions_about_the_person_and_the_next_one_as_many():
    now, then = (talk_sim.chats(count=2, policy=policy) for policy in (POLICY, BEFORE))
    for row, before in zip(now, then):
        assert row["most"] <= (4 if row["known"] == "unknown" else 2) and before["mean"] >= 8, row
        # Someone it has spoken with once is a little less unknown; nothing else is carried over.
        assert row["mean"] - 1 <= row["next"] <= row["mean"], row


@pytest.fixture(scope="module")
def document() -> str:
    return (ROOT / "docs/development/round-n-pacing.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", PRESETS)
def test_the_round_document_holds_the_rows_life_sim_prints(document, name):
    for policy in (POLICY, BEFORE):
        for minutes, chats in ((60, 40),) if name != "steady" else ((60, 40), (15, 40)):
            assert life_sim.after_chat_row(after_chats(name, minutes, chats, policy=policy)) in document, (policy, minutes)
    assert life_sim.after_chat_row(after_chats(name, 60, 40, stranger=True)) in document


@pytest.mark.parametrize("name", PRESETS)
def test_the_round_document_holds_the_days_life_sim_prints(document, name):
    now, before = (life_sim.days_of_wakes(name, friend=False, policy=policy) for policy in (POLICY, BEFORE))
    row = " | ".join(f"{now[column]:.1f}" for column in ("pursue", "reflect", "contact", "nothing", "tool_actions"))
    assert f"| {name} | no | {row} |" in document
    beside = " | ".join(f"{before[column]:.1f} → {now[column]:.1f}" for column in ("pursue", "tool_actions"))
    assert f"| {name} | {beside} |" in document


def test_the_round_document_holds_the_rows_talk_sim_prints(document):
    me = born("steady")
    row, before = (talk_sim.chat_row("steady", me, talk_sim.UNKNOWN, count=20, policy=policy) for policy in (POLICY, BEFORE))
    assert talk_sim.chat_table([row], [before], POLICY).splitlines()[-1] in document
    turns, earlier = ([{"character": "steady", "known": known.name, "scene": scene.name,
                        **talk_sim.shares(me, scene, known, policy=policy)} for known in people for scene in talk_sim.SCENES]
                      for policy, people in ((POLICY, (talk_sim.UNKNOWN, talk_sim.KNOWN)), (BEFORE, (talk_sim.UNKNOWN,))))
    assert "\n".join(talk_sim.table(turns, earlier, POLICY).splitlines()[2:]) in document
