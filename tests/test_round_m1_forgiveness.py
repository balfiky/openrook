"""Round M1: a hurt fades along the logarithm of time, faster with a person who matters more.

Injury and grievance are each kept in a fast and a slow pool, so the same time takes off the same
amount however often the state is looked at. A hurt stored before willingness-1.14 fades by the law it
was stored under until a decision writes it again: what time had taken off by then does not come back.
Research mode keeps its version of the state and its law.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from config.loader import configuration_scope
from core.clock import clock
from core.memory.relationship import RelationshipMemory
from core.own_life import LOOK_BACK, settle, settled_dynamics
from core.policy_versions import PolicyFeature, has_policy_feature, versions_with_feature
from core.study_record import counterfactual, decide_from_record
from core.willingness import (
    FAST_SHARE, LEGACY_STATE_VERSION, PACE_FLOOR, POLICY_VERSION, POOL_FIELDS, POOL_STATE_VERSION,
    RESEARCH_POLICY_VERSION, SCRUTINY_STATE_VERSION, VALUE_REF, DecisionState, Evidence, Perception, Personality,
    RelationshipDynamics, RequestComponent, closeness, decay_injury_pools, decide, injury_signal, reconcile_injury_tail,
    relationship_pace, state_version_for, update_relationship,
)
from openrook_tools import mood_sim
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.look_back import apply_hindsight
from runtime.sessions.manager import SessionManager
from tests.support.readings import ReadingBackend, plain
from tests.test_round_g3_lookback import EXCERPT, Model, authored, learn, remember, store_episodes, study, wake_pipe

ROOT = Path(__file__).resolve().parents[1]
NOW = 1_810_000_000.0
HOUR, DAY = 3600.0, 86400.0
SLOW_SHARE = 1.0 - FAST_SHARE
WHO, STATE = Personality(), DecisionState(trust=0.6, bonding=0.5)
HARM = Perception(target_probability=0.9, hostile_intent=0.9, intensity=0.7, personal_significance=0.6,
                  expectation_violation=0.5, uncertainty=0.1, evidence=(Evidence("m1", "useless", 0.9),))
APOLOGY = Perception(repair_attempt=0.9, repair_credibility=0.8, repair_relevance=0.8, uncertainty=0.1)
POOLS = (("h", "h_tail"), ("r", "r_tail"))


@pytest.fixture(autouse=True)
def time_at(monkeypatch):
    now = [NOW]
    monkeypatch.setattr(clock, "time", lambda: now[0])
    return now


def grievance_scale(who: Personality) -> float:
    """The character's own time constant for a grievance, in hours."""
    return 4 + 100 * (1 - who.forgiveness) + 30 * who.pride


def after(seconds: float, held: RelationshipDynamics, perception: Perception = Perception(), *, turn: str = "next",
          who: Personality = WHO, state: DecisionState = STATE, **options) -> RelationshipDynamics:
    """The state a turn writes this long after ``held``."""
    return update_relationship(held, who, perception, state, elapsed=seconds, now=held.updated_at + seconds,
                               turn_id=turn, **options)[0]


def within(held: RelationshipDynamics) -> bool:
    return all(0 <= getattr(held, tail) <= getattr(held, total) <= 1 for total, tail in POOLS)


# ---------------------------------------------------------------------------
# The policy and the version of the state it decides with
# ---------------------------------------------------------------------------


def test_long_forgiveness_came_with_1_14_and_brought_its_own_version_of_the_state():
    assert versions_with_feature(PolicyFeature.LONG_FORGIVENESS)[0] == "willingness-1.14"
    assert has_policy_feature(POLICY_VERSION, PolicyFeature.LONG_FORGIVENESS)
    assert [state_version_for(f"willingness-1.{number}") for number in (6, 7, 13, 14)] == [2, 3, 3, 4]


@pytest.mark.parametrize("policy", [RESEARCH_POLICY_VERSION, "willingness-1.13", "willingness-1.14"])
def test_a_decision_records_the_state_as_its_own_policy_holds_it(policy):
    held = after(HOUR, after(0, RelationshipDynamics(updated_at=NOW), HARM, turn="harm"))
    assert held.schema_version == POOL_STATE_VERSION and held.r_tail > 0 and held.pace != 1
    decision = decide(WHO, STATE, held, Perception(), (RequestComponent("c0", "talk of the day", kind="conversation"),),
                      character_seed=0, relationship_id="alice", turn_id="t1", noise=0, policy_version=policy)
    record = json.loads(json.dumps(decision.to_dict()))
    stored = record["relationship"]
    assert stored["schema_version"] == state_version_for(policy)
    assert set(POOL_FIELDS) & set(stored) == (set(POOL_FIELDS) if policy == "willingness-1.14" else set())
    assert ("scrutiny" in stored) is (policy != RESEARCH_POLICY_VERSION)
    replayed = decide_from_record(record)
    assert replayed.to_dict() == record and counterfactual(replayed)["replay_matches"] is True


@pytest.mark.parametrize("version", [LEGACY_STATE_VERSION, SCRUTINY_STATE_VERSION, POOL_STATE_VERSION])
def test_a_stored_state_keeps_its_version_and_can_be_brought_to_another(version):
    pools = {"h_tail": 0.1, "r_tail": 0.4, "pace": 1.3} if version == POOL_STATE_VERSION else {}
    scrutiny = 0.0 if version == LEGACY_STATE_VERSION else 0.3
    held = RelationshipDynamics(schema_version=version, h=0.2, r=0.5, scrutiny=scrutiny, updated_at=NOW, **pools)
    stored = held.to_dict()
    assert set(POOL_FIELDS) & set(stored) == set(pools)
    assert RelationshipDynamics.from_dict(stored, keep_version=True) == held

    newest = RelationshipDynamics.from_dict(stored)
    assert newest.schema_version == POOL_STATE_VERSION and newest.scrutiny == scrutiny
    split = tuple(pools.values()) or (SLOW_SHARE * 0.2, SLOW_SHARE * 0.5, 1.0)
    assert (newest.h_tail, newest.r_tail, newest.pace) == pytest.approx(split)
    for target in (LEGACY_STATE_VERSION, SCRUTINY_STATE_VERSION):
        earlier = RelationshipDynamics.from_dict(stored, version=target)
        assert earlier.schema_version == target and (earlier.h, earlier.r) == (0.2, 0.5)
        assert earlier.scrutiny == (scrutiny if target == SCRUTINY_STATE_VERSION else 0.0)
        assert (earlier.h_tail, earlier.r_tail, earlier.pace) == (0.0, 0.0, 1.0)
        assert held.in_version(target) == earlier


def test_a_damaged_pool_is_brought_back_within_its_total_and_an_impossible_state_is_refused():
    loaded = RelationshipDynamics.from_dict({"schema_version": 4, "h": 0.3, "r": 0.2, "h_tail": 0.9, "r_tail": -0.4, "pace": 0.1})
    assert (loaded.h_tail, loaded.r_tail, loaded.pace) == (0.3, 0.0, PACE_FLOOR)
    # Rounding may leave a pool a hair above its total. More than that is a mistake.
    assert RelationshipDynamics(h=0.3, h_tail=0.3 + 1e-13).h_tail == 0.3
    assert RelationshipDynamics(schema_version=3, pace=0.4).pace == 0.4
    for wrong in ({"h": 0.3, "h_tail": 0.31}, {"r": 0.3, "r_tail": -0.01}, {"h": 0.3, "h_tail": math.nan},
                  {"r": 0.3, "r_tail": math.inf}, {"pace": math.nan}, {"pace": math.inf}, {"pace": PACE_FLOOR - 0.01},
                  {"schema_version": 3, "pace": 0.0}, {"schema_version": 1}, {"schema_version": 5}):
        with pytest.raises(ValueError):
            RelationshipDynamics(**wrong)


# ---------------------------------------------------------------------------
# How a hurt fades
# ---------------------------------------------------------------------------


def test_the_two_pools_follow_the_logarithm_of_time():
    """McCullough et al. (2010): what is left of a hurt falls on a line in the logarithm of the time since."""
    def left(scales):
        return decay_injury_pools(1.0, SLOW_SHARE, scales * 7.0, 7.0, 1.0)[0]

    def logarithm(scales):
        return max(0.0, 1 - math.log(1 + scales / 0.0558) / math.log(1 + 10 / 0.0558))

    apart = [abs(left(step / 100) - logarithm(step / 100)) for step in range(1, 1501)]
    mean = math.sqrt(sum(value * value for value in apart) / len(apart))
    assert mean <= 0.015 and max(apart) <= 0.025
    assert left(0.698) == pytest.approx(0.5, abs=1e-3)   # as before, half is gone after about ln 2 time scales
    assert left(0.1) < math.exp(-0.1) and left(5.0) > 10 * math.exp(-5.0)   # sooner at first, and then for longer
    assert mood_sim.fit() == pytest.approx((mean, max(apart), 0.698), abs=1e-3)


@pytest.mark.parametrize("attachment", [0.0, 0.5, 1.0])
def test_hurt_fades_faster_the_more_the_person_means_to_the_character(attachment):
    who = replace(WHO, self_weights=(("self:drives:attachment", attachment),))

    def pace(trust, bonding, affinity=0.0):
        return relationship_pace(replace(who, affinity=affinity), DecisionState(trust=trust, bonding=bonding))

    even = VALUE_REF / closeness(who, 1.0, 1.0)   # as much trust as bonding, and a closeness of VALUE_REF
    assert pace(even, even) == pytest.approx(1.0)
    paces = [pace(0, 0), pace(0.2, 0.3), pace(even, even), pace(0.9, 0.4), pace(0.9, 0.9), pace(0.9, 0.9, 0.6)]
    assert paces == sorted(set(paces))
    assert paces[0] == pytest.approx(max(PACE_FLOOR, 1 - (0.5 + attachment) * VALUE_REF))
    assert paces[-2] == pytest.approx(1 + (0.5 + attachment) * (closeness(who, 0.9, 0.9) - VALUE_REF))

    distant, close = DecisionState(trust=0.1, bonding=0.2), DecisionState(trust=0.9, bonding=0.9)
    left = [settle(mood_sim.stored_hurt(who, state, injury=0.6, grievance=0.8, at=NOW), who, state, NOW + DAY)
            for state in (distant, close)]
    assert left[0].h > left[1].h and left[0].r > left[1].r


def test_the_attachment_drive_says_how_much_that_is_and_no_relationship_more_than_halves_the_pace():
    def pace(attachment, state):
        return relationship_pace(replace(WHO, self_weights=(("self:drives:attachment", attachment),)), state)

    close, nobody = DecisionState(trust=0.9, bonding=0.9), DecisionState(trust=0.0, bonding=0.0)
    assert pace(0.0, close) < pace(0.5, close) < pace(1.0, close)
    assert pace(0.0, nobody) > pace(0.5, nobody) > pace(1.0, nobody) == PACE_FLOOR == 0.5
    assert pace(-0.8, close) == pace(0.0, close)   # a drive below nothing counts as none


def test_settling_every_minute_for_thirty_days_is_settling_once():
    held = stepped = mood_sim.stored_hurt(WHO, STATE, injury=0.9, grievance=0.8, at=NOW)
    assert held.pace != 1
    for minute in range(1, 30 * 24 * 60 + 1):
        # Trust and bonding move meanwhile. The pace was set when the hurt was written.
        stepped = settle(stepped, WHO, DecisionState(trust=0.5, bonding=(minute % 100) / 100), NOW + 60 * minute)
        if minute % 720 == 0:
            once = settle(held, WHO, STATE, NOW + 60 * minute)
            for name in ("h", "h_tail", "r", "r_tail"):
                assert abs(getattr(stepped, name) - getattr(once, name)) < 1e-12, (name, minute)
    assert (stepped.schema_version, stepped.pace) == (POOL_STATE_VERSION, held.pace)
    # A decision that writes it sets the pace of what the relationship is worth then.
    closer = DecisionState(trust=0.9, bonding=0.9)
    assert after(HOUR, stepped, state=closer).pace == relationship_pace(WHO, closer) > held.pace


@pytest.mark.parametrize(("held", "tail", "total", "expected"), [
    (0.0, 0.0, 0.0, 0.0),                        # nothing, and nothing new
    (0.0, 0.0, 0.5, SLOW_SHARE * 0.5),           # a first hurt enters both pools by their shares
    (0.5, 0.4, 0.7, 0.4 + SLOW_SHARE * 0.2),     # and so does more of it, on top of what was left
    (0.5, 0.4, 0.5, 0.4),
    (0.5, 0.4, 0.25, 0.2),                       # a partial repair takes the same part of each pool
    (0.5, 0.4, 0.0, 0.0),                        # a full one leaves neither
    (0.5, 0.4, -0.2, 0.0),
    (0.5, 0.9, 0.5, 0.5),                        # a pool is never more than its total
    (0.5, -0.3, 0.7, SLOW_SHARE * 0.2),          # nor less than nothing
    (-0.1, 0.2, 0.4, SLOW_SHARE * 0.4),
    (0.9, 0.8, 1.7, 0.8 + SLOW_SHARE * 0.1),     # and a total is at most 1
])
def test_a_change_of_the_total_reaches_the_slow_pool(held, tail, total, expected):
    assert reconcile_injury_tail(held, tail, total) == pytest.approx(expected)


def test_repeated_harm_settles_into_the_slow_pool_and_an_apology_takes_from_both():
    first = after(0, RelationshipDynamics(updated_at=NOW), HARM, turn="harm:0")
    assert (first.h_tail / first.h, first.r_tail / first.r) == pytest.approx((SLOW_SHARE, SLOW_SHARE))
    held = first
    for count in range(1, 12):
        held = after(6 * HOUR, held, HARM, turn=f"harm:{count}")
        assert within(held)
    assert held.r > first.r and held.r_tail / held.r > first.r_tail / first.r   # what keeps happening fades for longer
    rested = after(HOUR, held, turn="an hour")
    forgiven = after(HOUR, held, APOLOGY, turn="an hour")
    assert within(forgiven) and forgiven.r < rested.r
    assert forgiven.r_tail / forgiven.r == pytest.approx(rested.r_tail / rested.r)


@pytest.mark.parametrize("apart", [HOUR, 6 * HOUR, 3 * DAY, 30 * DAY], ids=["an hour", "six hours", "three days", "a month"])
def test_a_second_insult_weighs_the_same_however_often_the_first_was_looked_at(apart):
    first = after(0, RelationshipDynamics(updated_at=NOW), HARM, turn="first")
    straight = after(apart, first, HARM, turn="second")
    looks = first
    for step in range(1, 101):
        looks = settle(looks, WHO, STATE, NOW + apart * step / 100)
    meanwhile = {
        "a look just before": settle(first, WHO, STATE, NOW + apart),
        "a look on the way": settle(first, WHO, STATE, NOW + apart / 3),
        "a hundred looks": looks,
        "a message that says nothing of it": after(apart / 3, first, turn="Hello again."),
    }
    for what, held in meanwhile.items():
        again = after(NOW + apart - held.updated_at, held, HARM, turn="second")
        assert (again.h, again.h_tail, again.r, again.r_tail) == pytest.approx(
            (straight.h, straight.h_tail, straight.r, straight.r_tail), abs=1e-12), what


def test_a_second_insult_comes_on_top_of_what_is_left_of_the_first():
    first = after(0, RelationshipDynamics(updated_at=NOW), HARM, turn="first")
    added = []
    for apart in (0, HOUR, 6 * HOUR, DAY, 30 * DAY):
        left = settle(first, WHO, STATE, NOW + apart)
        added.append((after(apart, first, HARM, turn="second").r - left.r) / (1 - left.r))
    # Straight away it adds about twice what the first did, and a month later just what the first did.
    assert added == sorted(added, reverse=True) and added[0] > 1.5 * first.r
    assert added[-1] == pytest.approx(first.r)


@pytest.mark.parametrize("version", [LEGACY_STATE_VERSION, SCRUTINY_STATE_VERSION, POOL_STATE_VERSION])
def test_the_law_of_earlier_policies_still_charges_a_second_insult_for_the_whole_of_the_first(version):
    first = after(0, RelationshipDynamics(schema_version=version, updated_at=NOW), HARM, turn="first")
    second = after(6 * HOUR, first, HARM, turn="second")
    left = settle(first, WHO, STATE, NOW + 6 * HOUR)
    assert left.h < 0.25 * first.h
    held = left.h if version == POOL_STATE_VERSION else first.h
    injury = injury_signal(HARM)
    build_up = (0.08 + 0.25 * WHO.pride + 0.2 * (1 - WHO.forgiveness)) * injury * (held + injury)
    assert second.r == pytest.approx(left.r + build_up * (1 - left.r), abs=1e-15)
    assert second.schema_version == version


# ---------------------------------------------------------------------------
# A hurt stored before
# ---------------------------------------------------------------------------

OLD = RelationshipDynamics(schema_version=SCRUTINY_STATE_VERSION, h=0.6, r=0.8, scrutiny=0.4, updated_at=NOW)
LATER = NOW + 14 * DAY
LEFT = 0.8 * math.exp(-14 * 24 / grievance_scale(WHO))   # what the law it was stored under leaves of it


def test_an_old_grudge_does_not_come_back_when_it_is_brought_to_the_new_law():
    assert LEFT == pytest.approx(0.006, abs=5e-4)
    # What splitting it before the time is taken off would bring back.
    assert settle(OLD.in_version(POOL_STATE_VERSION), WHO, STATE, LATER).r == pytest.approx(0.093, abs=1e-3)

    looked = settle(OLD, WHO, STATE, LATER)
    assert looked.schema_version == SCRUTINY_STATE_VERSION and looked.r == pytest.approx(LEFT)
    assert not set(POOL_FIELDS) & set(looked.to_dict())
    for held in (OLD, looked):   # written straight away, or after it was looked at
        written = after(LATER - held.updated_at, held, target_version=POOL_STATE_VERSION)
        assert written.schema_version == POOL_STATE_VERSION
        assert (written.r, written.r_tail) == pytest.approx((LEFT, SLOW_SHARE * LEFT))
        assert written.pace == relationship_pace(WHO, STATE) and written.scrutiny == pytest.approx(looked.scrutiny)
    # From there on it fades from its two pools.
    pools = decay_injury_pools(LEFT, SLOW_SHARE * LEFT, 48, grievance_scale(WHO), written.pace)
    assert settle(written, WHO, STATE, LATER + 2 * DAY).r == pytest.approx(pools[0])


def test_the_first_write_puts_the_time_before_the_new_harm():
    written = after(14 * DAY, OLD, HARM, target_version=POOL_STATE_VERSION)
    single = after(14 * DAY, OLD, HARM)
    assert single.schema_version == SCRUTINY_STATE_VERSION
    assert (written.h, written.scrutiny) == (single.h, single.scrutiny)
    # The new harm meets what two weeks have left of the old one. The law it was stored under charges it for the whole.
    looked = after(0, settle(OLD, WHO, STATE, LATER), HARM, target_version=POOL_STATE_VERSION)
    assert written.r == pytest.approx(looked.r, abs=1e-12) and written.r < 0.5 * single.r
    assert written.r_tail == pytest.approx(SLOW_SHARE * written.r)
    # The same turn again changes nothing, the version included: its time has not been taken off yet.
    seen = replace(OLD, last_turn_id="again")
    assert after(DAY, seen, HARM, turn="again", target_version=POOL_STATE_VERSION) is seen


def test_research_keeps_its_law_and_a_new_relationship_tracks_scrutiny_from_its_first_write():
    caught = Perception(caught_concealment=0.8, uncertainty=0.2)
    legacy = RelationshipDynamics(schema_version=LEGACY_STATE_VERSION, h=0.6, r=0.8, updated_at=NOW)
    kept = after(14 * DAY, legacy, caught, target_version=state_version_for(RESEARCH_POLICY_VERSION))
    assert kept == after(14 * DAY, legacy, caught)
    assert (kept.schema_version, kept.scrutiny, kept.r) == (LEGACY_STATE_VERSION, 0.0, pytest.approx(LEFT))
    assert after(14 * DAY, legacy, caught, target_version=POOL_STATE_VERSION).scrutiny > 0


def test_a_stored_hurt_is_loaded_in_the_version_it_was_stored_in(tmp_path):
    with closing(RelationshipMemory(str(tmp_path / "person.db"))) as ledger:
        ledger.save_dynamics("alice", OLD, 3)
        assert ledger.load_dynamics("alice") == (OLD, 3)
    assert settled_dynamics({"dynamics": OLD.to_dict()}, WHO, STATE, LATER).r == pytest.approx(LEFT)

    config = RuntimeConfig(data_dir=str(tmp_path / "data"), tools_enabled=False)

    def conversation(name):
        return closing(CognitivePipeline(ReadingBackend(plain), db_path=str(tmp_path / name), runtime_config=config))

    with configuration_scope(authored()):
        with conversation("before.db") as pipe:
            pipe._dynamics = OLD
            saved = json.loads(json.dumps(pipe.export_session_state()))
        with conversation("restarted.db") as pipe:
            pipe.restore_session_state(saved)
            assert pipe._dynamics == OLD


@pytest.mark.asyncio
async def test_what_it_holds_against_the_other_people_it_knows_eases_by_the_law_it_was_stored_under(tmp_path, time_at):
    with configuration_scope(authored()):
        manager = SessionManager(RuntimeConfig(data_dir=str(tmp_path), tools_enabled=False),
                                 backend_factory=lambda: ReadingBackend(plain))
        try:
            life = manager._life
            life.store.save_person("console:bob:chat", "console:bob", "bob", {
                "name": "bob", "trust": 0.5, "dynamics": OLD.to_dict(), "last_exchange_at": NOW})
            time_at[0] = LATER
            known, = life.other_known_people("console:alice", "alice", None, personality=WHO)
            assert (known["id"], known["dynamics"].schema_version) == ("bob", SCRUTINY_STATE_VERSION)
            assert known["dynamics"].r == pytest.approx(LEFT)
        finally:
            await manager.shutdown()


@pytest.mark.parametrize("own", [False, True], ids=["turn", "own activity"])
@pytest.mark.parametrize("research", [False, True], ids=["ordinary", "research"])
def test_a_decision_writes_what_is_left_of_an_old_grudge_in_the_version_of_its_mode(tmp_path, time_at, research, own):
    version = LEGACY_STATE_VERSION if research else POOL_STATE_VERSION
    config = RuntimeConfig(data_dir=str(tmp_path), research_mode=research, tools_enabled=False, autobiographical_learning=False)
    with configuration_scope(authored()), closing(CognitivePipeline(
            ReadingBackend(plain), db_path=str(tmp_path / "person.db"), runtime_config=config)) as pipe:
        old = OLD.in_version(LEGACY_STATE_VERSION) if research else OLD
        pipe.relationship_memory.save_dynamics("self" if own else "alice", old, 0)

        def decide_again():
            return (pipe.process_autonomous("Compare the tide tables.", []) if own else pipe.process("Good day.", "alice")).debug

        time_at[0] = LATER
        debug = decide_again()
        scale = grievance_scale(debug.turn_decision.personality)
        left = 0.8 * math.exp(-14 * 24 / scale)
        payload, = pipe.relationship_memory._conn.execute("SELECT payload FROM relationship_dynamics").fetchone()
        records = [json.loads(payload), debug.turn_decision.to_dict()["relationship"], pipe._dynamics.to_dict(),
                   debug.research_record()["turn_decision"]["relationship"]]
        for record in records:
            assert record["schema_version"] == version and record["r"] == pytest.approx(left)
            assert set(POOL_FIELDS) & set(record) == (set() if research else set(POOL_FIELDS))
        if not research:
            assert records[0]["r_tail"] == pytest.approx(SLOW_SHARE * left)
            time_at[0] += 5 * DAY
            held = pipe._dynamics
            decide_again()
            pools = decay_injury_pools(held.r, held.r_tail, 5 * 24, scale, held.pace)
            assert (pipe._dynamics.r, pipe._dynamics.r_tail) == pytest.approx(pools)


# ---------------------------------------------------------------------------
# Looking back
# ---------------------------------------------------------------------------


def hindsight(reading: str, count: int = 3, **fields) -> list[dict]:
    return [{"stood": True, "reading": reading, "episode_id": f"e{number}", "confidence": 1.0, "target_probability": 1.0,
             "hostile_intent": 0.9 if reading == "more_hostile" else 0.05, "intensity": 0.9, "personal_significance": 0.9,
             "expectation_violation": 0.9, **fields} for number in range(count)]


@pytest.mark.parametrize("reading", ["more_hostile", "less_hostile"])
def test_hindsight_moves_the_slow_pools_with_their_totals(reading):
    # Hours after the hurt, most of what is left of it is in the slow pools.
    held = settle(mood_sim.stored_hurt(WHO, STATE, injury=0.5, grievance=0.6, at=NOW), WHO, STATE, NOW + 5 * HOUR)
    fact, = facts = hindsight(reading, 1)
    moved, state = apply_hindsight(facts, held, WHO, STATE, standing=0.8, now=held.updated_at, matter="m",
                                   target_version=POOL_STATE_VERSION)
    for total, tail in POOLS:
        now, before = getattr(moved, total), getattr(held, total)
        assert (now > before) is (reading == "more_hostile") and now != before
        # What hindsight adds enters by the shares, and what it takes comes from both pools alike.
        expected = getattr(held, tail) + SLOW_SHARE * (now - before) if now > before else getattr(held, tail) * now / before
        assert getattr(moved, tail) == pytest.approx(expected)
    assert (state.trust < STATE.trust) is (reading == "more_hostile") and fact["weight"] > 0
    assert (moved.schema_version, moved.pace) == (POOL_STATE_VERSION, relationship_pace(WHO, state))

    many, _ = apply_hindsight(hindsight(reading, 30), held, WHO, STATE, standing=1.0, now=held.updated_at, matter="m",
                              target_version=POOL_STATE_VERSION)
    assert within(many) and abs(many.r - held.r) > abs(moved.r - held.r)


def test_hindsight_brings_an_older_state_to_the_pools_only_where_something_moved():
    held = settle(OLD, WHO, STATE, NOW + DAY)
    options = {"standing": 0.8, "now": held.updated_at, "matter": "m"}
    for reading in ("more_hostile", "less_hostile"):
        moved, _ = apply_hindsight(hindsight(reading), held, WHO, STATE, target_version=POOL_STATE_VERSION, **options)
        single, _ = apply_hindsight(hindsight(reading), held, WHO, STATE, **options)
        assert (moved.schema_version, single.schema_version) == (POOL_STATE_VERSION, SCRUTINY_STATE_VERSION)
        assert (moved.h, moved.r) == (single.h, single.r)
        assert (moved.h_tail, moved.r_tail) == pytest.approx((SLOW_SHARE * moved.h, SLOW_SHARE * moved.r))
        assert (single.h_tail, single.r_tail, single.pace) == (0.0, 0.0, 1.0)
    for facts in ([], hindsight("unchanged"), hindsight("more_hostile", stood=False)):
        same, state = apply_hindsight(facts, held, WHO, STATE, target_version=POOL_STATE_VERSION, **options)
        assert same is held and state == STATE


@pytest.mark.asyncio
async def test_a_look_back_at_a_wake_writes_an_old_grudge_after_its_time(tmp_path, time_at):
    model = Model("more_hostile")
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), tools_enabled=False)
    with configuration_scope(authored()):
        manager = SessionManager(config, backend_factory=lambda: model)
        try:
            pipe = await remember(manager)
            wake_pipe(manager)
            learn(config, store_episodes(config), quote=EXCERPT)
            pipe.relationship_memory.save_dynamics("alice", OLD, 1)
            time_at[0] += DAY
            assert (await manager._life.wake())["action"] == LOOK_BACK
            result = study(config, LOOK_BACK)[0]["record"]["look_back"]
            who = Personality.from_self(pipe._load_life_history_context()["developing_self"], "alice")
            assert result["before"]["grievance"] == pytest.approx(0.8 * math.exp(-24 / grievance_scale(who)))
            written, _ = pipe.relationship_memory.load_dynamics("alice")
            assert written.r == result["after"]["grievance"] > result["before"]["grievance"]
            assert (written.schema_version, written.updated_at) == (POOL_STATE_VERSION, time_at[0])
            assert written.r_tail == pytest.approx(SLOW_SHARE * written.r)
        finally:
            await manager.shutdown()


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------


def test_the_simulation_prints_the_curve_what_is_left_and_the_settling_error():
    ran = subprocess.run([sys.executable, "openrook_tools/mood_sim.py", "--forgiveness"], cwd=ROOT, capture_output=True,
                         text=True, timeout=300)
    assert ran.returncode == 0 and not ran.stderr, ran.stderr
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in ran.stdout.splitlines() if line.startswith("| ")]
    assert ["5.00", "0.132", "0.112", "0.007"] in rows   # the logarithm, the pools, and the law before

    shares = {(who, worth): [int(share.rstrip("%")) for share in left]
              for who, worth, _, _, *left in (row for row in rows if len(row) == 9 and row[-1].endswith("%"))}
    assert len(shares) == 4 * len(mood_sim.PRESETS)
    before = "any, before willingness-1.14"
    for who in mood_sim.PRESETS:
        low, default, high, earlier = (shares[who, worth] for worth in ("low", "default", "high", before))
        assert all(kept == sorted(kept, reverse=True) for kept in (low, default, high, earlier))
        assert all(least <= middle <= most for least, middle, most in zip(high, default, low))
        assert high[1] < low[1]
        assert default[0] < earlier[0] and default[2] > earlier[2]   # sooner at first, and then for longer
    assert shares["steady", "low"] == [97, 63, 31, 15, 3] and shares["steady", before] == [99, 70, 9, 1, 0]
    assert "(it has to stay below 1e-12)" in ran.stdout


def test_the_simulation_shows_it_without_a_flag_too_and_fails_when_settling_is_not_exact(monkeypatch, capsys):
    monkeypatch.setattr(mood_sim, "passing_error", lambda: 1e-15)
    monkeypatch.setattr(mood_sim, "settling_error", lambda: 3e-14)
    printed = [(mood_sim.main(arguments), capsys.readouterr().out)[1] for arguments in ([], ["--forgiveness"])]
    assert printed[0].endswith(printed[1]) and "3.0e-14" in printed[1]
    monkeypatch.setattr(mood_sim, "settling_error", lambda: mood_sim.EXACT)
    with pytest.raises(SystemExit, match="away from settling once"):
        mood_sim.main([])
