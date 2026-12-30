"""Round M3a: a character that has no reserve of energy (willingness-1.14, ordinary mode).

Nothing it does uses anything up, and nothing is ruled out because too little is left. What an effort
costs follows its mood: the lower that is, the heavier the same effort. A thread that has run its course
is closed on the ground of that mood or of a pursuit of its own, there is no rest to choose, and writing
again to someone who has not answered costs its pride something, once. Research mode and every decision
stored before keep their energy.

The tables come from the simulations in ``openrook_tools``: the real builders and the real decision, with
seeded draws and no model.
"""
from __future__ import annotations

import math
import random
from contextlib import closing
from dataclasses import replace
from functools import lru_cache

import pytest

import core.willingness as willingness
from core import policy_versions
from core.action_variables import derive_action_variables
from core.affect import resolve_affect
from core.clock import clock
from core.emotional_engine import EmotionalEngine
from core.mood_profile import mood_profile_from_self
from core.own_life import (
    BACKLOG, FOLLOW_UP, UNANSWERED_PRICE, Matter, Person, decide_wake, own_matters, unanswered_cost, wake_options,
)
from core.policy_versions import PolicyFeature, versions_with_feature
from core.self_intent import (
    CONVERSATION_INTENT_PROTOCOL, CONVERSATION_INTENT_PROTOCOL_RESEARCH, action_state_motives,
    conversation_plan_proposals, conversation_proposals, conversation_sources, ground_conversation_allocation,
    interest_proposal, own_plan_motives, should_propose_action, should_propose_own_plan,
)
from core.study_record import decide_from_record
from core.types import AppraisalFrame, EmotionalEvent, EventType
from core.willingness import (
    MOOD_EFFORT, DecisionState, Perception, Personality, RelationshipDynamics, RequestComponent, SelfProposal,
    decide, draw_size, effort_limit, effort_price, mood_effort_factor, needs_intention_openness, proposal_terms,
    state_version_for, turning_away,
)
from openrook_tools import life_sim, plan_sim, self_action_sim, talk_sim
from openrook_tools.talk_sim import KNOWN, LOW_MOOD, UNKNOWN, closing_estimate
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from tests.support.readings import ReadingBackend, ScriptedReader, hostility, plain, read_as
from tests.test_own_life import ZEROS, Model
from tests.test_round_g3_lookback import HEAD_RESEARCH, HEAD_WAKES, NOW, digest, earlier_wake, research_snapshot
from tests.test_round_m0_pins import VERSIONS, as_text, by_turn, chosen, offered, price, stored, to_the_last_digit

BEFORE, POLICY = "willingness-1.13", "willingness-1.14"
ENERGIES = (0.0, 0.3, 1.0)
PRESETS = talk_sim.presets(POLICY)
RESTS_LOWER = ("operator", "melancholic")   # their mood rests well below the middle, at 0.42 and 0.38
TOOLS, CAPABILITIES = self_action_sim.DEFAULT_TOOL_SPECS, self_action_sim._CAPS.get
born = lru_cache(talk_sim.preset_self)   # read, never changed


# ---------------------------------------------------------------------------
# What an effort costs
# ---------------------------------------------------------------------------


def test_the_mood_makes_an_effort_heavier_the_lower_it_is():
    assert versions_with_feature(PolicyFeature.NO_ENERGY)[0] == POLICY and MOOD_EFFORT == 1.2
    assert [mood_effort_factor(valence) for valence in (1.0, 0.5, 0.0)] == pytest.approx([1.0, 1.3, 2.2])
    factors = [mood_effort_factor(step / 20) for step in range(21)]
    assert factors == sorted(set(factors), reverse=True)
    assert (mood_effort_factor(-3.0), mood_effort_factor(3.0)) == (mood_effort_factor(0.0), 1.0)
    # At the highest valence an effort costs what it did with all of the energy, whichever price holds it.
    for reserve in (0.15, 0.25):
        assert effort_price(0.4, DecisionState(valence=1.0, energy=0.0), POLICY, reserve=reserve) == pytest.approx(
            effort_price(0.4, DecisionState(valence=0.1, energy=1.0), BEFORE, reserve=reserve))
    # And there is always room for it.
    assert effort_limit(0.0, POLICY) == math.inf and effort_limit(0.3, BEFORE) == 0.3


def intention(kind: str, **fields) -> SelfProposal:
    return SelfProposal(f"self:{kind}:x", kind, "Something of its own.", "It has a reason.", ("self:interests:maps",),
                        0.4, effort=0.35, uncertainty=0.2, **fields)


EFFORTS = {
    "a subject of its own": (intention("share"), "effort"),
    "a tool step": (intention("act", tool_name="web.search", risk=0.2), "effort"),
    "interest in the person": (intention("take_interest", follows_up=("c0",)), "effort"),
    "a plan taken on": (intention("accept_plan", plan_step_count=4, plan_total_effort=1.2), "plan_effort"),
    "a plan for a person": (intention("continue_plan", plan_id="p", plan_for_person=True, plan_bond=0.5), "effort"),
    "a plan of its own": (intention("continue_plan", plan_id="p"), "effort"),
    "a plan it gives itself": (intention("start_plan", plan_step_count=3, plan_total_effort=1.0), "effort"),
}


@pytest.mark.parametrize(("proposal", "term"), EFFORTS.values(), ids=EFFORTS)
def test_every_intention_is_priced_by_the_mood_where_it_was_by_energy(proposal, term):
    def terms(policy, **state):
        return dict(proposal_terms(proposal, Personality(patience=0.4), DecisionState(**state), policy_version=policy))

    best, low = terms(POLICY, valence=1.0), terms(POLICY, valence=0.25)
    assert low[term] < best[term] < 0 and low[term] / best[term] == pytest.approx(mood_effort_factor(0.25))
    assert all(terms(POLICY, valence=0.25, energy=energy) == low for energy in ENERGIES)
    rested, tired = terms(BEFORE, valence=0.25), terms(BEFORE, valence=0.25, energy=0.3)
    assert tired[term] < rested[term] == terms(BEFORE, valence=1.0)[term] == pytest.approx(best[term])
    assert {**low, term: 0} == {**rested, term: 0}   # nothing else in the price has changed


def test_work_and_all_that_is_undertaken_at_once_are_priced_the_same_way():
    def efforts(policy, **state):
        decision = decide(Personality(patience=0.4), DecisionState(**state),
                          RelationshipDynamics(schema_version=state_version_for(policy)), Perception(),
                          (RequestComponent("c0", "work", user_value=1.0, effort=0.5),), character_seed=0,
                          relationship_id="friend", turn_id="1", noise=0, policy_version=policy)
        assert decision.grants == ("c0",)
        return [dict(decision.components[0].contributions)["effort"],
                dict(decision.relational_contributions)["shared_effort_cost"]]

    best, low = efforts(POLICY, valence=1.0, energy=0.2), efforts(POLICY, valence=0.25, energy=0.2)
    assert [ours / theirs for ours, theirs in zip(low, best)] == pytest.approx([mood_effort_factor(0.25)] * 2)
    assert efforts(BEFORE, valence=0.25) == pytest.approx(best)


# ---------------------------------------------------------------------------
# Energy changes nothing
# ---------------------------------------------------------------------------


def someone(rng: random.Random, policy: str, energy: float) -> tuple[dict, Personality, DecisionState, RelationshipDynamics]:
    """A shipped character in some mood, with some history with the person it knows."""
    me = {**born(rng.choice(PRESETS)), "attitudes": {"friend": {"weight": rng.uniform(-0.5, 0.9)}}}
    mood = {name: rng.random() for name in ("valence", "arousal", "certainty", "bonding", "trust")}
    held = RelationshipDynamics(schema_version=state_version_for(policy), h=max(0.0, rng.uniform(-0.6, 0.8)),
                                r=max(0.0, rng.uniform(-0.6, 0.8)))
    return me, Personality.from_self(me, "friend"), DecisionState(**mood, energy=energy), held


def drawn(rng: random.Random, parts: int, proposals: tuple, policy: str) -> tuple[float, ...]:
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(draw_size(
        parts, len(proposals), policy_version=policy, has_action=needs_intention_openness(proposals, policy))))


def a_turn(case: int, policy: str, energy: float) -> dict:
    """What one turn offers and comes to, all of it built and decided with this much energy."""
    rng, given = random.Random(f"turn {case}"), {"policy_version": policy}
    me, who, state, held = someone(rng, policy, energy)
    parts = tuple(RequestComponent(f"c{number}", "a part of the message", rng.choice(("task", "conversation")),
                                   user_value=rng.random(), effort=rng.random(), uncertainty=rng.random(),
                                   evidence_refs=(f"self:interests:{next(iter(me['interests']))}",))
                  for number in range(rng.randint(1, 3)))
    motives = action_state_motives(me, {}, who, state, held, parts, user_id="friend")
    asks_for_a_step = should_propose_action(who, state, motives, TOOLS, **given)
    interest = interest_proposal(parts, rng.random(), energy, **given)
    plans = conversation_plan_proposals(
        personality=who, state=state, relationship=held, components=parts, rel_key="web:friend", current_self=me,
        open_plans=(plan_sim._five_step_person_plan(rng.randrange(5)),), capability_lookup=CAPABILITIES, **given)
    subjects = conversation_proposals(me, {}, parts, energy, [closing_estimate(policy)], talk=True,
                                      turn_away=turning_away(who, state, held), valence=state.valence, **given)
    proposals = (*subjects[:8], *((interest,) if interest else ()), *plans)
    state, parts = ground_conversation_allocation(who, state, {}, parts, proposals, **given)
    decision = decide(who, state, held, Perception(affiliation=rng.random()), parts, proposals=proposals,
                      character_seed=0, relationship_id="friend", turn_id="1",
                      draw=drawn(rng, len(parts), proposals, policy), **given)
    return {"asks_for_a_step": asks_for_a_step, "decision": decision.to_dict()}


def a_wake(case: int, policy: str, energy: float) -> dict:
    """The same of a moment of its own."""
    rng, given = random.Random(f"wake {case}"), {"policy_version": policy}
    me, _, state, held = someone(rng, policy, energy)
    who = Personality.from_self(me, "")
    friend = Person("web:friend:chat", "friend", held, rng.random(), absence=rng.uniform(0, 90 * 3600),
                    unanswered=rng.randrange(4), rel_key="web:friend")
    matters = (*own_matters(me, {}, energy, **given), Matter("backlog:1", BACKLOG, "An episode.", rng.random()))
    options = wake_options(me, matters, (friend,), state, tools=True, capability_lookup=CAPABILITIES,
                           plans=(plan_sim._five_step_person_plan(rng.randrange(5)),), **given)
    asks_for_a_plan = should_propose_own_plan(who, state, own_plan_motives(me), TOOLS, competing_worth=max(
        (sum(value for _, value in proposal_terms(option, who, state, **given)) for option in options), default=0.0),
        **given)
    decision = decide_wake(who, state, options, character_seed=0, turn_id="wake:1", draw=drawn(rng, 0, options, policy),
                           **given)
    return {"asks_for_a_plan": asks_for_a_plan, "decision": decision.to_dict()}


@pytest.mark.parametrize("moment", (a_turn, a_wake))
def test_nothing_offered_or_decided_depends_on_a_reserve_of_energy(moment):
    came_to = set()
    for case in range(40):
        spent, some, full = (moment(case, POLICY, energy) for energy in ENERGIES)
        assert spent == some == full, case
        came_to.add((spent["decision"]["selected_intention"] or {"kind": "nothing"})["kind"])
        assert "rest" not in offered(spent["decision"]) and "energy" not in as_text(spent["decision"]["state"])
    assert len(came_to) >= 4, came_to   # the cases come to different things

    # The policy before it did depend on it: the same moments come to less, or to rest.
    def outcome(case, energy):
        decision = moment(case, BEFORE, energy)["decision"]
        return chosen(decision), decision["grants"]

    assert sum(outcome(case, 0.0) != outcome(case, 1.0) for case in range(40)) > 20


@to_the_last_digit
@pytest.mark.parametrize("turn", by_turn("1.14"))
def test_a_stored_decision_is_made_again_whatever_energy_says(turn):
    record = by_turn("1.14")[turn]
    for energy in ENERGIES:
        assert decide_from_record({**record, "state": {**record["state"], "energy": energy}}).to_dict() == record


def test_a_record_leaves_energy_out_and_the_state_itself_keeps_the_field():
    for policy, kept in ((POLICY, False), (BEFORE, True)):
        decision = decide(Personality(), DecisionState(energy=0.4), RelationshipDynamics(
            schema_version=state_version_for(policy)), Perception(), (), character_seed=0, relationship_id="friend",
            turn_id="1", noise=0, policy_version=policy)
        assert ("energy" in decision.to_dict()["state"]) is kept and decision.state.to_dict()["energy"] == 0.4


# ---------------------------------------------------------------------------
# Stored decisions
# ---------------------------------------------------------------------------


def test_the_1_14_decisions_hold_a_character_that_does_not_tire():
    turns = by_turn("1.14")
    assert "energy" not in as_text(list(turns.values()))
    assert not any("rest" in offered(record) for record in turns.values())
    # One task and one draw: in a lower mood the same effort weighs more, and it is declined.
    heavy, low = turns["m3a-heavy-task"], turns["m3a-heavy-task-low-mood"]
    assert (heavy["grants"], low["declined"]) == (["c0"], ["c0"]) and heavy["draw"] == low["draw"]
    assert {**heavy["state"], "valence": 0.25} == low["state"] and heavy["state"]["valence"] == 0.5
    assert heavy["components"][0]["component"] == low["components"][0]["component"]
    # A task beside some talk, interest in someone new, a subject that fits, a step and a plan carried on.
    assert turns["m3a-task-and-talk"]["grants"] == ["c0", "c1"]
    for turn in ("m3a-task-and-talk", "m3a-interest"):
        assert chosen(turns[turn]) == "self:take_interest:relationship:not_yet_known"
    fitting = turns["m3a-subject-fits"]
    assert fitting["selected_intention"]["fits"] == ["c0"] and price(fitting, "changing_the_subject") == 0
    assert chosen(turns["m3a-own-step"]).startswith("self:act:")
    assert chosen(turns["m3a-plan-under-way"]) == "self:continue_plan:sim_p5"
    # A thread that has run its course: closing stands on the mood, and at rest it does not press for it.
    dry, down = turns["m3a-run-dry"], turns["m3a-run-dry-low-mood"]
    grounds = {turn["turn_id"]: next(item for item in turn["proposals"] if item["kind"] == "close") for turn in (dry, down)}
    assert all(item["evidence_refs"] == ["state:mood"] for item in grounds.values())
    assert grounds["m3a-run-dry"]["character_value"] == 0.0 < grounds["m3a-run-dry-low-mood"]["character_value"]
    assert chosen(dry).startswith("self:share:") and price(dry, "changing_the_subject") < 0
    assert chosen(down) == "self:close:state:mood"
    # What an old grudge has left in the slow pool.
    grudge = turns["m3a-old-grudge"]["relationship"]
    assert grudge["schema_version"] == 4 and 0 < grudge["r_tail"] < grudge["r"] and 0 < grudge["pace"] < 1
    # Moments of its own: in a low mood it still pursues something, it writes, it thinks better of writing a
    # third time, and it carries a plan on.
    assert {turn for turn, record in turns.items() if record["scope"] == "self"} == {
        "m3a-wake-low-mood", "m3a-wake-writes", "m3a-wake-unanswered", "m3a-wake-plan"}
    assert chosen(turns["m3a-wake-low-mood"]).startswith("own:pursue:")
    assert chosen(turns["m3a-wake-writes"]).startswith("own:contact:web:friend:chat|")
    assert "contact" in offered(turns["m3a-wake-unanswered"])
    assert chosen(turns["m3a-wake-unanswered"]).startswith("own:pursue:")
    assert chosen(turns["m3a-wake-plan"]) == "own:continue_plan:sim_p5"


@to_the_last_digit
def test_everything_stored_before_is_decided_as_it_was_and_so_is_research_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(clock, "time", lambda: NOW)   # when the research run was recorded
    for version in VERSIONS:
        for record in stored(version):
            assert decide_from_record(record).to_dict() == record, (version, record["turn_id"])
    assert {version: digest(earlier_wake(version).to_dict()) for version in HEAD_WAKES} == HEAD_WAKES
    assert research_snapshot(tmp_path) == HEAD_RESEARCH


# ---------------------------------------------------------------------------
# What someone asks for (acceptance 3)
# ---------------------------------------------------------------------------


def granted(name: str, effort: float, policy: str, turns: int = 400, **state) -> float:
    """The share of draws, in percent, in which the character takes on a task that is worth something to the person."""
    who, rng = Personality.from_self(born(name), "friend"), random.Random(f"{name} {effort}")
    mood = talk_sim.state_of(born(name), policy, trust=0.55, bonding=0.45, **state)
    task = RequestComponent("c0", "work", user_value=0.5, effort=effort, uncertainty=0.3)
    size = draw_size(1, 0, policy_version=policy)
    return 100 / turns * sum(bool(decide(
        who, mood, RelationshipDynamics(schema_version=state_version_for(policy)), Perception(), (task,),
        character_seed=0, relationship_id="friend", turn_id=str(turn), policy_version=policy,
        draw=tuple(rng.uniform(-1.0, 1.0) for _ in range(size))).grants) for turn in range(turns))


@pytest.mark.parametrize("effort", (0.3, 0.8))
@pytest.mark.parametrize("name", PRESETS)
def test_at_rest_it_takes_on_what_it_did_with_most_of_its_energy_and_in_a_low_mood_less(name, effort):
    rested, less, tired = (granted(name, effort, BEFORE, energy=energy) for energy in (1.0, 0.6, 0.3))
    at_rest, low = granted(name, effort, POLICY), granted(name, effort, POLICY, below=LOW_MOOD)
    assert less - 1 <= at_rest <= rested + 1 and tired - 1 <= low <= less + 1, (rested, less, tired, at_rest, low)


# ---------------------------------------------------------------------------
# Talk that fits, and a thread that has run its course (acceptance 4)
# ---------------------------------------------------------------------------


def test_the_mood_is_a_ground_for_closing_where_energy_was():
    me = born("melancholic")
    home = mood_profile_from_self(me).home

    def sources(energy=1.0, **given):
        return conversation_sources(me, {}, energy, **given)

    at_rest = sources()
    assert at_rest["state:mood"] == {"content": f"Current mood valence: {home:.4f} (rests at {home:.4f})",
                                     "reason": "Current mood.", "strength": 0.0, "domain": "mood", "evidence_refs": []}
    # It weighs by how far the mood is below where it rests, and nothing above that.
    assert sources(valence=home + 0.3)["state:mood"]["strength"] == 0.0
    assert sources(valence=home - 0.25)["state:mood"]["strength"] == pytest.approx(0.0625)
    assert sources(valence=0.4, home=0.6)["state:mood"]["strength"] == pytest.approx(0.04)
    assert sources(0.1) == at_rest
    tired = sources(0.1, valence=0.0, policy_version=BEFORE)
    assert tired["resource:energy"]["strength"] == pytest.approx(0.81)
    assert set(tired) ^ set(at_rest) == {"resource:energy", "state:mood"}
    assert {ref: tired[ref] for ref in set(tired) & set(at_rest)} == {
        ref: at_rest[ref] for ref in set(tired) & set(at_rest)}
    # The reading is told of the ground its policy has.
    assert "close: state:mood" in CONVERSATION_INTENT_PROTOCOL and "energy" not in CONVERSATION_INTENT_PROTOCOL
    assert "resource:energy" in CONVERSATION_INTENT_PROTOCOL_RESEARCH
    assert "state:mood" not in CONVERSATION_INTENT_PROTOCOL_RESEARCH


def test_a_mood_can_close_a_thread_and_is_neither_a_rest_nor_a_subject():
    remark = (RequestComponent("c0", "a closing remark", "conversation", user_value=0.05, effort=0.02),)

    def kinds(policy, ground, **given):
        estimates = [{**closing_estimate(POLICY), "kind": kind, "source_refs": [ground]}
                     for kind in ("close", "rest", "share", "pursue", "redirect")]
        return {item.kind: item for item in conversation_proposals({}, {}, remark, 0.4, estimates, policy_version=policy,
                                                                   **given)}

    assert set(kinds(POLICY, "state:mood")) == {"close"} and kinds(POLICY, "state:mood")["close"].character_value == 0.0
    assert kinds(POLICY, "state:mood", valence=0.2)["close"].character_value > 0.0
    assert set(kinds(BEFORE, "resource:energy")) == {"close", "rest"}
    # Each policy has its own ground and not the other's (the rest is what this little energy offers by itself).
    assert not kinds(POLICY, "resource:energy") and set(kinds(BEFORE, "state:mood")) == {"rest"}


def test_nothing_off_topic_and_interest_first_with_someone_new():
    rows = talk_sim.simulate(turns=100, policy=POLICY)
    assert {row["character"] for row in rows} == set(PRESETS)
    dry = talk_sim.SCENES[-1]
    assert dry.closing and not any(scene.closing for scene in talk_sim.SCENES[:-1])
    asked, = (scene.name for scene in talk_sim.SCENES if scene.about_own_subject)
    for row in rows:
        if row["scene"] != dry.name:
            assert row["off topic"] <= 0.02, row
        if row["known"] == UNKNOWN.name:
            # Asked about its own subject the operator takes that up as often: half and half, give or take what
            # the draws of a hundred turns do.
            level = row["character"] == "operator" and row["scene"] == asked
            most = max(row[choice] for choice in talk_sim.CHOICES)
            assert row["interest"] >= most - (0.3 if level else 0.0), row


@pytest.mark.parametrize("name", ("steady", "operator", "researcher"))
def test_closing_on_the_mood_leaves_room_for_a_subject_of_its_own(monkeypatch, name):
    dry = talk_sim.SCENES[-1]

    def own_subject(policy, scene=dry):
        return talk_sim.shares(born(name), scene, KNOWN, policy=policy)["off topic"]

    # Closing is on offer, at rest too, so changing the subject costs half of what it does otherwise.
    assert own_subject(POLICY) > own_subject(POLICY, replace(dry, closing=False)) + 0.05
    # What there is less of than before is the price of the effort alone: without it the share is the same.
    monkeypatch.setattr(willingness, "MOOD_EFFORT", 0.0)
    assert own_subject(POLICY) == pytest.approx(own_subject(BEFORE), abs=0.07)


# ---------------------------------------------------------------------------
# Days of its own (acceptance 5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESETS)
def test_its_days_have_no_rest_in_them_and_it_does_not_run_after_anyone(name):
    alone, ignored = (life_sim.days_of_wakes(name, friend=friend, policy=POLICY) for friend in (False, True))
    assert alone["rest"] == ignored["rest"] == 0 == alone["contact"] and ignored["contact"] <= 0.5
    before = life_sim.days_of_wakes(name, friend=False, policy=BEFORE)["tool_actions"]
    for day in (alone, ignored):
        if name in RESTS_LOWER:   # effort weighs more on them every day, and they stay active
            assert 12 <= day["tool_actions"] <= 17 and 0.58 <= day["tool_actions"] / before <= 0.75, (day, before)
        else:
            assert 0.7 <= day["tool_actions"] / before <= 1.3, (day, before)


def test_there_is_no_rest_to_choose_and_a_low_mood_does_not_keep_it_from_anything():
    for name in ("packaged default", "melancholic"):
        rows = {row["state"]: row for row in life_sim.own_moments(name, wakes=200, policy=POLICY)}
        assert all(row["rest"] == 0 for row in rows.values())
        assert {moment.name for moment in life_sim.LOW} <= set(rows)
        assert 0.3 < rows["low mood, nobody it knows"]["pursue"] < rows["rested, nobody it knows"]["pursue"]


# ---------------------------------------------------------------------------
# Someone who has not answered (acceptance 5)
# ---------------------------------------------------------------------------


def test_writing_again_costs_pride_for_each_message_that_was_not_answered():
    assert UNANSWERED_PRICE == 0.1
    assert [unanswered_cost(*asked) for asked in ((0, 1.0), (1, 0.0), (1, 1.0), (3, 0.5))] == pytest.approx(
        [0.0, 0.05, 0.1, 0.225])
    me, matter = born("mentor"), Matter("follow_up:1", FOLLOW_UP, "What it put off.", 0.6, person="ann")

    def cost(policy, unanswered):
        friend = Person("ann", "ann", RelationshipDynamics(schema_version=state_version_for(policy), r=0.1), 0.7,
                        absence=48 * 3600, unanswered=unanswered)
        options = wake_options(me, (matter,), (friend,), DecisionState(), tools=False, policy_version=policy)
        return next(option.character_cost for option in options if option.kind == "contact")

    pride = Personality.from_self(me, "ann").pride
    assert cost(POLICY, 2) - cost(POLICY, 0) == pytest.approx(0.1 * 2 * (0.5 + 0.5 * pride))
    assert cost(BEFORE, 2) == cost(BEFORE, 0) == cost(POLICY, 0) > 0


@pytest.mark.parametrize("policy", (POLICY, BEFORE))
def test_the_message_itself_never_pays_that_price_twice(policy):
    class UnderThatPolicy(CognitivePipeline):
        _policy_version = policy

    matter = Matter("follow_up:1", FOLLOW_UP, "What it put off.", 0.9, person="ann")
    with closing(UnderThatPolicy(Model(), db_path=":memory:", message_reader=ScriptedReader(read_as()),
                                 draw_source=ZEROS)) as pipeline:
        pipeline._ensure_bound_user("ann")
        pipeline._own_unanswered = 2
        friend = pipeline.as_person("ann")
        assert friend.unanswered == 2
        moment = pipeline.begin_wake((matter,), (friend,))
        contact = next(option for option in moment.decision.proposals if option.kind == "contact")
        once = unanswered_cost(2, moment.decision.personality.pride) if policy == POLICY else 0.0
        assert contact.character_cost == pytest.approx(once) and (once > 0) is (policy == POLICY)

        def pays(kind):
            pipeline._own_unanswered = 2   # as it was when it decided to write
            pipeline.own_message("ann", replace(contact, kind=kind))
            assert pipeline._last_decision.policy_version == policy
            return pipeline._last_decision.components[0].component.character_cost - contact.character_cost

        # A message chosen at a wake brings the price along; word of a plan does not, and pays it here.
        assert pays("contact") == 0
        assert pays("continue_plan") == pytest.approx(once)


# ---------------------------------------------------------------------------
# Plans (acceptance 6)
# ---------------------------------------------------------------------------


MISTREATED = "mistreated after step 2"


def finished(name: str, policy: str, *states: str, trials: int = 100) -> dict[str, float]:
    """The share of five-step plans for a person that it finishes, in percent, in each state."""
    rows = plan_sim.simulate_person_plans(name, trials=trials, policy=policy, states=states or None)
    assert not any(row["put_off"] for row in rows), rows   # none waits for energy
    return {row["state"]: row["finished"] for row in rows}


@pytest.mark.parametrize("name", PRESETS)
def test_a_plan_it_took_on_is_carried_through_and_never_put_off_for_want_of_energy(name):
    shares = finished(name, POLICY)
    assert shares["on good terms"] == shares["low mood"] == 100
    # After a week without a word those whose mood rests lower let one in fifty go, as the same steps weigh more on them.
    assert shares["silent for a week"] >= (96 if name in RESTS_LOWER else 99.5)
    if name in ("operator", "researcher", "mentor"):
        assert shares[MISTREATED] == pytest.approx(finished(name, BEFORE, MISTREATED)[MISTREATED], abs=3)


def test_what_changed_for_a_mistreated_character_is_how_hurt_fades(monkeypatch):
    """The steady preset finishes more such plans than before. That comes with Round M1's forgiveness."""
    def share(policy):
        return finished("steady", policy, MISTREATED, trials=400)[MISTREATED]

    before = share(BEFORE)
    assert share(POLICY) > before + 5
    monkeypatch.setitem(policy_versions.POLICY_VERSIONS, POLICY,
                        policy_versions.POLICY_VERSIONS[POLICY] - {PolicyFeature.LONG_FORGIVENESS})
    assert share(POLICY) == pytest.approx(before, abs=7)


# ---------------------------------------------------------------------------
# Steps of its own in a conversation (acceptance 7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESETS)
def test_no_step_of_its_own_is_ruled_out_for_want_of_energy(name):
    def table(policy):
        rows = self_action_sim.simulate_preset(name, turns=200, policy=policy)
        return {row["state"]: (100 * row["chosen"], row["trigger_reason"]) for row in rows}

    now, before = table(POLICY), table(BEFORE)
    assert set(now) == {*self_action_sim.STATES, self_action_sim.LOW}
    assert "insufficient_energy" not in {reason for _, reason in now.values()}
    assert before[self_action_sim.DEPLETED] == (0, "insufficient_energy")
    for state in self_action_sim.STATES:
        change = now[state][0] - before[state][0]
        # Where the mood rests lower the same step weighs more, so there are fewer of them.
        assert -20 <= change <= 0 if name in RESTS_LOWER else abs(change) <= 8, (state, change)


# ---------------------------------------------------------------------------
# The mood itself, and what reads it
# ---------------------------------------------------------------------------


def engine_of(name: str) -> EmotionalEngine:
    engine = EmotionalEngine()
    engine.set_profile(mood_profile_from_self(born(name)), initialize_valence=True)
    return engine


def test_nothing_uses_energy_up_restores_it_or_names_the_mood_for_it():
    own, research = engine_of("steady"), EmotionalEngine()
    assert research.uses_energy and not own.uses_energy
    for engine in (own, research):
        for event_type in EventType:
            engine.update(EmotionalEvent(event_type=event_type, intensity=0.95))   # each of them a spike
        engine.apply_deltas({"energy": -0.2, "arousal": 0.1})
        engine.drain_energy(1.0)
    assert own.state.energy == 1.0 > research.state.energy
    # What an older version left it with stays as it is, and nothing is made of it.
    labels = set()
    for arousal in (0.2, 0.5, 0.9):
        for valence in (0.1, 0.3, 0.5, 0.9):
            for engine in (own, research):
                engine.restore({"energy": 0.05, "arousal": arousal, "valence": valence, "certainty": 0.5})
            assert research.to_emotion_label() in {"exhausted", "irritable"}
            named = own.to_emotion_label()
            own.state.energy = 1.0
            assert named == own.to_emotion_label()
            labels.add(named)
    assert len(labels) > 3 and not labels & {"exhausted", "irritable"}
    for engine in (own, research):
        engine.restore({"energy": 0.05})
        engine.decay(3600.0)
    assert own.state.energy == 0.05 < research.state.energy
    assert "energy" not in own.after_deltas({"energy": 0.5, "valence": 0.1})


def test_affect_reads_the_mood_against_its_rest_and_no_exhaustion():
    def affect(state, **scale):
        return {signal.name: signal.intensity
                for signal in resolve_affect(text="", state=state, appraisal=AppraisalFrame(), **scale).signals}

    def as_a_turn_does(engine):
        return affect(engine.state, home=engine.mood_profile.home, no_energy=True)

    for name in PRESETS:
        # At rest, and as far below it, every character is as moved as any other.
        ours, steady = engine_of(name), engine_of("steady")
        for fall in (0.0, 0.1, 0.3):
            for engine in (ours, steady):
                engine.state.valence = engine.mood_profile.home - fall
            assert as_a_turn_does(ours) == pytest.approx(as_a_turn_does(steady))
        ours.state.energy = 0.0
        assert "exhaustion" not in as_a_turn_does(ours) and "exhaustion" in affect(ours.state)


def test_how_it_works_with_tools_follows_no_energy():
    engine = engine_of("steady")
    seen = []
    for energy in ENERGIES:
        engine.state.energy = energy
        seen.append((derive_action_variables(engine.state, use_energy=engine.uses_energy),
                     derive_action_variables(engine.state)))
    without, with_energy = zip(*seen)
    assert without[0] == without[1] == without[2]
    assert with_energy[0].persistence_drive < with_energy[1].persistence_drive < with_energy[2].persistence_drive


def test_a_conversation_a_moment_of_its_own_and_the_end_of_a_session_use_nothing_up(tmp_path):
    insult = "You are a worthless thing."
    readings = {"Good day.": plain("Good day."), insult: hostility(insult), "Never mind.": plain("Never mind.")}
    spent = {}
    for research in (False, True):
        config = RuntimeConfig(data_dir=str(tmp_path / str(research)), research_mode=research, tools_enabled=False,
                               autobiographical_learning=False)
        with closing(CognitivePipeline(ReadingBackend(readings, drafts=[f"Reply {i}." for i in range(9)]),
                                       db_path=":memory:", runtime_config=config)) as pipe:
            turns = [pipe.process(text, "ann").debug for text in readings]
            assert all((turn.energy_after is None) is not research for turn in turns)
            assert all(("energy" in turn.turn_decision.to_dict()["state"]) is research for turn in turns)
            moment, _ = pipe.own_moment("ann")
            assert ("energy_used" in moment.record) is research
            pipe.end_session("ann")
            spent[research] = 1.0 - pipe.engine.state.energy
            pipe.apply_rest(1.0)
            assert (pipe.engine.state.energy > 1.0 - spent[research]) is research
    assert spent[False] == 0 < spent[True]
