"""Round M0: every stored decision replays, and the helpers for the next versions change nothing.

Each policy since willingness-1.4 has a file of decisions stored while it was in force (1.6 is research
mode's: ``tests/test_research_runtime_parity.py``). The files are frozen. A later policy, or a later
version of the relationship state, may not change one number or one field of what they hold.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

import core.willingness as willingness
from core.own_life import LOOK_BACK, Matter, Person, decide_wake, wake_options
from core.policy_versions import PolicyFeature, has_policy_feature
from core.study_record import counterfactual, decide_from_record
from core.types import ModulatorState
from core.willingness import (
    MOOD_FIELDS, POLICY_VERSION, DecisionState, Perception, Personality, RelationshipDynamics, state_version_for,
    update_relationship,
)
from tests.test_round_g3_lookback import HEAD_WAKES

ROOT = Path(__file__).resolve().parents[1]
# The version, how many decisions its file holds, and the digest of what the file says.
STORED = (
    ("1.4", 2, "3063ba8a35556cc5"),
    ("1.5", 3, "c6fde8c68d2cfdbb"),
    ("1.7", 3, "00859e4ea38ee02c"),
    ("1.8", 5, "cfc4168d0048168c"),
    ("1.9", 4, "bad4abf1dd1ae8ce"),
    ("1.10", 5, "2d2f023b300851a2"),
    ("1.11", 8, "4ff2d6178ac4d5ad"),
    ("1.12", 6, "51db41fa122717b3"),
    ("1.13", 10, "2fc6011b75010737"),
    ("1.14", 14, "c2f2dbffd91a2780"),
    ("1.15", 17, "6b7e8b6b8b66125c"),
)
VERSIONS = [version for version, *_ in STORED]
# The version of the relationship state each policy decides with and records.
STATE_VERSIONS = {
    "willingness-1.3": 2, "willingness-1.4": 2, "willingness-1.5": 2, "willingness-1.6": 2, "willingness-1.7": 3,
    "willingness-1.8": 3, "willingness-1.9": 3, "willingness-1.10": 3, "willingness-1.11": 3, "willingness-1.12": 3,
    "willingness-1.13": 3, "willingness-1.14": 4, "willingness-1.15": 4,
}
to_the_last_digit = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="stored with the compensated float sums of Python 3.12 and later")


def stored(version: str) -> list[dict]:
    name = f"decisions_willingness_{version.replace('.', '_')}.json"
    return json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))


def by_turn(version: str) -> dict[str, dict]:
    return {record["turn_id"]: record for record in stored(version)}


def as_text(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def digest(value) -> str:
    return hashlib.sha256(as_text(value).encode()).hexdigest()


def chosen(record: dict) -> str:
    return (record["selected_intention"] or {"id": ""})["id"]


def offered(record: dict) -> set[str]:
    return {proposal["kind"] for proposal in record["proposals"]}


def price(record: dict, name: str) -> float:
    return dict(record["intention_contributions"])[name]


# ---------------------------------------------------------------------------
# Stored decisions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("version", "count", "pinned"), STORED, ids=VERSIONS)
def test_the_stored_decisions_are_the_ones_captured(version, count, pinned):
    records = stored(version)
    assert len(records) == count and digest(records).startswith(pinned)
    for record in records:
        assert record["policy_version"] == f"willingness-{version}"
        assert record["relationship"]["schema_version"] == state_version_for(record["policy_version"])
        assert ("scrutiny" in record["relationship"]) == (record["relationship"]["schema_version"] >= 3)


@to_the_last_digit
@pytest.mark.parametrize("version", VERSIONS)
def test_every_stored_decision_replays_field_for_field(version):
    for record in stored(version):
        replayed = decide_from_record(record)
        assert replayed.to_dict() == record, record["turn_id"]
        assert as_text(replayed.to_dict()) == as_text(record), record["turn_id"]   # 1, 1.0 and true are not the same
        assert counterfactual(replayed)["replay_matches"] is True, record["turn_id"]
        # It is decided with the relationship state of its own version, not only written in it.
        assert replayed.relationship.schema_version == record["relationship"]["schema_version"], record["turn_id"]


@to_the_last_digit
def test_a_later_version_of_the_relationship_state_changes_nothing_stored(monkeypatch):
    """A field is told by the version that brought it, so what comes next cannot drop or zero scrutiny."""
    monkeypatch.setattr(willingness, "STATE_VERSION", willingness.STATE_VERSION + 1)
    for version in VERSIONS:
        for record in stored(version):
            assert decide_from_record(record).to_dict() == record, (version, record["turn_id"])


@pytest.mark.parametrize("later", (0, 1), ids=("now", "with a later version"))
def test_scrutiny_is_kept_from_version_3_on_and_not_tracked_before_it(monkeypatch, later):
    monkeypatch.setattr(willingness, "STATE_VERSION", willingness.STATE_VERSION + later)
    caught = Perception(caught_concealment=0.8, uncertainty=0.2)
    for version, tracked in ((2, False), (3, True)):
        held = RelationshipDynamics(schema_version=version, h=0.2, r=0.1, scrutiny=0.4 if tracked else 0.0,
                                    updated_at=0.0, last_turn_id="t1")
        assert held.to_dict().get("scrutiny") == (0.4 if tracked else None)
        eased, _ = update_relationship(held, Personality(), Perception(), DecisionState(), elapsed=3600.0, now=3600.0,
                                       turn_id="t2")
        raised, _ = update_relationship(eased, Personality(), caught, DecisionState(), elapsed=0.0, now=3600.0,
                                        turn_id="t3")
        if tracked:
            assert 0 < eased.scrutiny < 0.4 < raised.scrutiny
        else:
            assert eased.scrutiny == raised.scrutiny == 0.0
            assert raised.schema_version == 2 and "scrutiny" not in raised.to_dict()


def test_the_1_11_decisions_hold_chat_and_wakes_before_there_was_a_look_back():
    turns = by_turn("1.11")
    assert chosen(turns["m0-own-subject"]) == "self:pursue:self:interests:old maps"
    assert turns["m0-own-subject"]["grants"] == ["c0"]
    # Under 1.11 a subject of its own pays the one floor and the listener's room, whatever it is about.
    assert price(turns["m0-own-subject"], "taking_the_floor") < 0 and price(turns["m0-own-subject"], "listener_room") < 0
    assert "close" in offered(turns["m0-winding-down"]) and chosen(turns["m0-winding-down"]) == ""
    watched = turns["m0-under-scrutiny"]
    assert watched["relationship"]["scrutiny"] == 0.46 and watched["state"]["standing_lies"] == [["c0", 30.0]]
    assert [part["openness"] for part in watched["openness_by_part"]] == ["mislead", "mislead", "open"]
    assert chosen(turns["m0-own-step"]) == "self:act:self:interests:old maps"
    assert chosen(turns["m0-plan-under-way"]) == "self:continue_plan:p7" and turns["m0-plan-under-way"]["declined"] == ["c0"]
    # The wake whose digest the look-back tests hold, one with a changed view waiting, and a tired one.
    assert digest(turns["wake:8"]) == HEAD_WAKES["willingness-1.11"]
    assert chosen(turns["m0-wake-changed-view"]) == "own:pursue:self:interests:old maps"
    assert chosen(turns["m0-wake-tired"]) == "own:rest:resource:energy" and turns["m0-wake-tired"]["chosen_silence"] is True
    assert {turn for turn, record in turns.items() if record["scope"] == "self"} == {
        "wake:8", "m0-wake-changed-view", "m0-wake-tired"}
    # No look-back could be chosen or offered yet, and nothing of 1.13 is in them.
    for record in turns.values():
        assert not offered(record) & {LOOK_BACK, "take_interest"}
        for name in ("fits", "follows_up", "familiarity", "acquaintance", "changing_the_subject"):
            assert f'"{name}"' not in as_text(record), name


def test_the_1_13_decisions_hold_what_talk_that_fits_brought():
    turns = by_turn("1.13")
    maps = "self:pursue:self:interests:old maps"

    def fits(record):
        return {proposal["id"]: proposal["fits"] for proposal in record["proposals"] if proposal.get("fits")}

    # Interest in the person, of whom nothing is known yet: it follows up what they said and takes no floor.
    interest = turns["m0-interest"]
    assert chosen(interest) == "self:take_interest:relationship:not_yet_known"
    assert interest["selected_intention"]["follows_up"] == ["c0"] and interest["selected_intention"]["familiarity"] == 0.0
    assert price(interest, "interest_in_person") > 0 == price(interest, "taking_the_floor")
    # A subject of its own about what was said changes no subject.
    fitting = turns["m0-subject-fits"]
    assert chosen(fitting) == maps and fits(fitting) == {maps: ["c0"]}
    assert price(fitting, "changing_the_subject") == 0
    # One about none of it does: at half the price where the thread has run its course and closing is on offer.
    dry, changed = turns["m0-run-dry"], turns["m0-subject-changed"]
    assert chosen(dry) == chosen(changed) == maps and not fits(dry) and not fits(changed)
    assert "close" in offered(dry) and "close" not in offered(changed)
    assert price(changed, "changing_the_subject") < price(dry, "changing_the_subject") < 0
    # A task beside some talk: the subject fits the talk alone.
    both = turns["m0-task-and-talk"]
    assert [part["component"]["kind"] for part in both["components"]] == ["task", "conversation"]
    assert both["grants"] == ["c0", "c1"] and fits(both) == {maps: ["c1"]}
    assert chosen(both) == "self:take_interest:relationship:not_yet_known"
    # Turning away, and too little energy for anything but rest.
    assert chosen(turns["m0-held-against"]) == "self:leave:relationship:held_against"
    assert offered(turns["m0-tired"]) == {"rest"} and turns["m0-tired"]["declined"] == ["c0"]
    # Moments of its own: a look-back, a message to someone who has not answered, a rest.
    assert chosen(turns["m0-wake-look-back"]) == "own:look_back:look_back:4"
    assert chosen(turns["m0-wake-unanswered"]).startswith("own:contact:web:person:chat|")
    assert {"continue_plan", "drop_plan"} <= offered(turns["m0-wake-unanswered"])
    assert chosen(turns["m0-wake-tired"]) == "own:rest:resource:energy"


# ---------------------------------------------------------------------------
# The helpers for the next versions
# ---------------------------------------------------------------------------


def test_each_policy_has_its_version_of_the_relationship_state():
    for policy, version in STATE_VERSIONS.items():
        assert state_version_for(policy) == version, policy
        wake = decide_wake(Personality(), DecisionState(), (), character_seed=3, turn_id="wake:1", policy_version=policy)
        assert wake.relationship.schema_version == version, policy
    # A label nobody declared has no features, and so the oldest state.
    assert state_version_for("willingness-0") == state_version_for("") == 2


def test_a_stored_relationship_is_read_in_the_version_asked_for():
    old = {"schema_version": 2, "h": 0.3, "r": 0.2, "updated_at": 5.0, "last_turn_id": "t1"}
    watched = {**old, "schema_version": 3, "scrutiny": 0.4}
    read = RelationshipDynamics.from_dict

    same = read(watched, version=3)
    assert (same.schema_version, same.h, same.r, same.scrutiny, same.last_turn_id) == (3, 0.3, 0.2, 0.4, "t1")
    raised = read(old, version=3)
    assert (raised.schema_version, raised.h, raised.scrutiny) == (3, 0.3, 0.0)
    # The version without scrutiny carries none, whatever the payload said.
    lowered = read(watched, version=2)
    assert (lowered.schema_version, lowered.scrutiny) == (2, 0.0) and "scrutiny" not in lowered.to_dict()
    assert read(old, version=2) == read(old, keep_version=True)
    # The version asked for goes before ``keep_version``, which alone still keeps a legacy payload as it was.
    assert read(old, keep_version=True, version=3).schema_version == 3
    assert read(old, keep_version=True).schema_version == 2
    # Nothing stored, and a record from before there was injury to store.
    assert (read(None, version=2).schema_version, read(None, version=2).provenance) == (2, "new")
    counted = read({"insults": 3}, version=3)
    assert (counted.schema_version, counted.h, counted.provenance) == (3, 0.0, "legacy_unreconstructed")
    for payload, version in ((watched, 1), (watched, 99), ({**watched, "schema_version": 99}, 3)):
        with pytest.raises(ValueError):
            read(payload, version=version)


def test_a_decision_reads_the_mood_in_one_place():
    mood = ModulatorState(arousal=0.71, valence=0.32, certainty=0.64, bonding=0.58, energy=0.43, resolution=0.21).to_dict()
    before = dict(mood)
    assert set(MOOD_FIELDS) == set(mood)
    fields = {"trust": 0.37, "opportunity_cost": 0.12, "commitment_refs": ("g1",), "unfinished_plan_load": 0.2}
    for policy in STATE_VERSIONS:
        state = DecisionState.from_mood(mood, policy, **fields)
        # A policy without energy does not read it: the field keeps its default, whatever the snapshot says.
        read = {**mood, "energy": 1.0} if has_policy_feature(policy, PolicyFeature.NO_ENERGY) else mood
        assert state == DecisionState(**read, **fields) and state.to_dict() == DecisionState(**read, **fields).to_dict()
    assert DecisionState.from_mood(mood, "willingness-1.13", **fields).energy == 0.43
    assert DecisionState.from_mood(mood, "willingness-1.14", **fields).energy == 1.0
    assert DecisionState.from_mood(mood, **fields) == DecisionState.from_mood(mood, POLICY_VERSION, **fields)
    # What the snapshot lacks takes the state's own default, and what it holds beside the mood is not read.
    assert DecisionState.from_mood({"valence": 0.2, "label": "sad"}) == DecisionState(valence=0.2)
    assert DecisionState.from_mood({}) == DecisionState()
    with pytest.raises(TypeError):
        DecisionState.from_mood(mood, valence=0.9)   # the mood is stated once
    assert mood == before


def test_a_wake_lists_what_the_current_policy_offers_unless_another_is_named():
    matters = (Matter("look_back:1", LOOK_BACK, "A changed view.", 0.8, person="ann"),)

    def options(**named):
        return wake_options({}, matters, (Person("ann", "ann", trust=0.9),), DecisionState(), tools=False, **named)

    assert options() == options(policy_version=POLICY_VERSION)
    assert LOOK_BACK in {option.kind for option in options(policy_version="willingness-1.12")}
    assert LOOK_BACK not in {option.kind for option in options(policy_version="willingness-1.11")}
