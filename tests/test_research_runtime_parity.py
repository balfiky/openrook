"""Research mode (``willingness-1.6``) as time passes, pinned to what the code did before Round M.

The other research pins hold prompts, schemas and record shapes. This file holds what research mode
does over many turns: how the mood eases, what energy is used and regained, how hurt builds and
heals, what is offered and chosen as energy runs down, and whole conversations with moments of its
own, a rest and a session end. Each section is pinned twice: by numbers a reader can check, and by
the digest of everything the section recorded, to the last digit.

Everything runs offline on a clock the test moves, with the seeded draw research mode uses, the
shipped settings files and a personality written here. Research mode is frozen: a failure means that
it changed, and a change meant for the ordinary app does not update these pins. When a function
called here comes to take a policy version, the call names the research one and the pins stay.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone

import pytest

import core.clock
from config.loader import SoulConfig, configuration_scope, load_config, research_configuration
from core.emotional_engine import EmotionalEngine
from core.own_life import BACKLOG, FOLLOW_UP, GRIEVANCE, Matter, Person, action_of, decide_wake, own_matters, wake_options
from core.self_intent import conversation_proposals, conversation_sources, ground_conversation_allocation
from core.study_record import counterfactual, decide_from_record
from core.types import (
    BaselineShift, EmotionalEvent, EventType, TaskPlan, TaskStep, ToolCapability, ToolCategory, ToolResult,
    UnresolvedItem,
)
from core.willingness import (
    LEGACY_STATE_VERSION, RESEARCH_POLICY_VERSION, DecisionState, Evidence, Perception, Personality,
    RelationshipDynamics, RequestComponent, SelfProposal, commit_relationship, decide, turning_away,
    update_relationship,
)
from openrook_tools.executor import ToolExecutor
from openrook_tools.registry import ToolRegistry
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.developing_self import birth_state
from runtime.life_history import LifeHistoryStore
from tests.support.digests import answered
from tests.support.readings import (
    ReadingBackend, conversation, hostility, is_reading_prompt, is_review_prompt, reading, role, task, using,
)

NOW = 1_810_000_000.0
HOUR = 3600.0
BIRTHS = ("uncommitted", "configured")
MAPS, QUESTION = "self:interests:old maps", "question:1"


@pytest.fixture(autouse=True)
def now(monkeypatch):
    """The time, moved by the test, and identifiers in order instead of random ones."""
    at, numbers = [NOW], itertools.count(1)

    class Time:
        time = staticmethod(lambda: at[0])

        def __getattr__(self, name):
            return getattr(time, name)

    class Identifiers:
        UUID = uuid.UUID
        uuid4 = staticmethod(lambda: uuid.UUID(int=next(numbers)))

    monkeypatch.setattr(core.clock, "system_time", Time())
    monkeypatch.setattr(core.clock, "system_uuid", Identifiers())
    return at


@pytest.fixture(autouse=True)
def settings():
    """The shipped settings with the personality below, whatever is configured on this machine."""
    config = load_config(personality=False)
    config.soul = SoulConfig(
        schema_version=2, character_seed=11, name="Fixture", identity="A character made for stored decisions.",
        dispositions={"pride": 0.55, "patience": 0.6, "forgiveness": 0.5, "assertiveness": 0.7},
        core_values={"kindness": 0.6, "loyalty": 0.65, "autonomy": 0.75, "honesty": 0.7},
        initial_traits={"calm": 0.55, "curious": 0.8, "blunt": 0.5, "warm": 0.45},
        drives={"attachment": 0.5, "curiosity": 0.75, "competence": 0.55, "continuity": 0.6, "caution": 0.4},
        self_preservation=0.6, spontaneity=0.45, dislikes=["idle gossip"],
        interests=[{"topic": "old maps", "why": "A map shows what its maker left out.",
                    "questions": ["What did the first coast charts leave out?"], "weight": 0.8}],
        opinions=[{"topic": "short answers", "view": "A short answer can be the kinder one.",
                   "reasons": ["It leaves room to ask."], "confidence": 0.45}])
    config.values = dict(config.soul.core_values)
    with configuration_scope(config):
        yield config


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def exactly(found, pinned) -> None:
    """Hold what a section recorded, or each of its named parts, to its digest, once its numbers have held."""
    if sys.version_info < (3, 12):
        pytest.skip("the numbers hold; the digests need the compensated float sums of Python 3.12 and later")
    assert ({name: digest(value) for name, value in found.items()} if isinstance(pinned, dict) else digest(found)) == pinned


def near(number):
    return pytest.approx(number, abs=5e-7)


def facts(item, *names) -> dict:
    """The named fields alone: a field added later for another policy is no change to research mode."""
    return {name: getattr(item, name) for name in names}


def born(birth: str) -> dict:
    return birth_state(research_configuration(birth).soul)


def replays(record: dict) -> bool:
    again = decide_from_record(record)
    return again.to_dict() == record and counterfactual(again)["replay_matches"] is True


# ---------------------------------------------------------------------------
# The mood: events, tone, exertion, and the hours after
# ---------------------------------------------------------------------------


def mood_over_time() -> list:
    """The research engine through events, a tone, tool results and exertion, and as time passes after them."""
    engine = EmotionalEngine(config=research_configuration("uncommitted"))
    seen = []

    def note(what):
        seen.append([what, engine.snapshot(), engine.to_emotion_label()])

    note("at first")
    engine.set_context_shift(BaselineShift(arousal=0.04, valence=-0.06, certainty=0.02, bonding=0.1))
    seen.append(["a spike", engine.update(EmotionalEvent(EventType.CONFLICT, 0.9))])
    note("after a conflict")
    engine.apply_contagion(0.95, 0.05, 0.8)
    note("the tone it was said in")
    engine.add_unresolved(UnresolvedItem("open:1", "contradiction", "Two accounts differ.",
                                         datetime.fromtimestamp(NOW, timezone.utc), 0.5, 0.02))
    engine.drain_energy(0.9)
    note("answering it")
    for hours in (1 / 30, 1 / 6, 0.5, 2, 6, 24):
        engine.decay(hours * HOUR)
        note(f"{hours:.4f} hours later")
    for kind, intensity in ((EventType.WARMTH, 0.6), (EventType.SURPRISE, 0.7), (EventType.BETRAYAL, 1.0),
                            (EventType.USER_MESSAGE, 0.3), (EventType.RESOLUTION, 0.5)):
        seen.append(["a spike", engine.update(EmotionalEvent(kind, intensity))])
        note(f"after {kind.value}")
    engine.apply_deltas({"certainty": 0.05, "energy": -0.01, "arousal": -0.02})
    note("a tool result")
    while engine.state.energy > 0:
        engine.drain_energy(0.1)
        note("another message")
    kept = engine.export_state()
    seen.append(["what is kept", kept])
    for items in (None, [UnresolvedItem.from_dict(item) for item in kept["unresolved_items"]]):
        engine = EmotionalEngine(config=research_configuration("uncommitted"))
        engine.restore(kept["modulator_snapshot"], saved_at=NOW - 1.5 * HOUR, unresolved_items=items)
        note("restored an hour and a half later")
    return seen


def test_the_mood_eases_by_its_half_lives_and_energy_is_used_and_regained():
    engine = EmotionalEngine(config=research_configuration("uncommitted"))
    assert engine.snapshot() == {"arousal": 0.5, "valence": 0.5, "certainty": 0.5, "bonding": 0.5, "energy": 1.0,
                                 "resolution": 0.0}
    # What is left of a departure from the middle halves in two minutes, half an hour, ten minutes and a day.
    for name, seconds in (("arousal", 120), ("valence", 1800), ("certainty", 600), ("bonding", 86400)):
        engine.restore({"arousal": 0.9, "valence": 0.1, "certainty": 0.1, "bonding": 0.9})
        before = getattr(engine.state, name)
        engine.decay(seconds)
        assert getattr(engine.state, name) == near(0.5 + (before - 0.5) * math.exp(-0.693)), name
    # A message uses 0.02, and up to 0.03 more by its intensity; an hour gives 0.1 back, up to the whole reserve.
    engine.restore({"energy": 0.6})
    engine.drain_energy(0.5)
    assert engine.state.energy == near(0.6 - 0.02 - 0.015)
    engine.decay(2.5 * HOUR)
    assert engine.state.energy == near(0.565 + 0.25)
    engine.decay(8 * HOUR)
    assert engine.state.energy == 1.0
    # Under a fifth of the reserve the mood is named for it, by how stirred up it is.
    for energy, arousal, label in ((0.2, 0.5, "neutral"), (0.19, 0.5, "exhausted"), (0.19, 0.51, "irritable")):
        engine.restore({"energy": energy, "arousal": arousal, "valence": 0.5, "certainty": 0.5})
        assert engine.to_emotion_label() == label

    seen = mood_over_time()
    steps = {item[0]: item[1] for item in seen}
    # An event of 0.8 or more is a spike and costs more of the reserve, at most 0.16 at once.
    assert [item[1] for item in seen if item[0] == "a spike"] == [True, False, False, True, False, False]
    assert steps["after a conflict"]["energy"] == near(1.0 - 0.16)
    # What is unresolved eases by its own rate, here 0.02 an hour (0.7 hours have passed).
    assert steps["answering it"]["resolution"] == 0.5
    assert steps["0.5000 hours later"]["resolution"] == near(0.5 - 0.02 * 0.7)
    exactly(seen, PINNED["mood"])


# ---------------------------------------------------------------------------
# Hurt, repair and trust
# ---------------------------------------------------------------------------


def quoted(text: str) -> tuple[Evidence, ...]:
    return (Evidence("m1", text, 0.9, "model"),)


# What passes between them: the hours since the last exchange, and how the message is read.
EXCHANGES = (
    ("an insult", 0.0, Perception(
        target_probability=0.92, hostile_intent=0.8, intensity=0.6, uncertainty=0.2, personal_significance=0.6,
        expectation_violation=0.5, evidence=quoted("useless"))),
    ("a worse one", 0.1, Perception(
        target_probability=0.95, hostile_intent=0.9, intensity=0.9, uncertainty=0.1, personal_significance=0.8,
        expectation_violation=0.6, evidence=quoted("a liar"))),
    ("being caught out", 0.2, Perception(
        target_probability=0.9, intensity=0.4, personal_significance=0.6, uncertainty=0.2, caught_concealment=0.9)),
    ("nothing about it", 2.0, Perception(uncertainty=0.3)),
    ("an apology", 0.5, Perception(
        target_probability=0.9, affiliation=0.4, uncertainty=0.2, repair_attempt=0.9, repair_credibility=0.8,
        repair_relevance=0.8, repair_loop_id="loop:1", evidence=quoted("I am sorry"))),
    ("a kept promise", 1.0, Perception(affiliation=0.6, uncertainty=0.1, reliability=0.8, reliability_confidence=0.7)),
    ("three days later", 72.0, Perception(uncertainty=0.5)),
)


def relationship_over_time(birth: str) -> list:
    personality = Personality.from_self(born(birth), "person")
    dynamics, trust, at = RelationshipDynamics(schema_version=LEGACY_STATE_VERSION), 0.6, NOW
    seen = []
    for index, (what, hours, perception) in enumerate(EXCHANGES):
        at += hours * HOUR
        state = DecisionState(arousal=0.6, valence=0.45, bonding=0.55, energy=0.8, trust=trust)
        dynamics, change = update_relationship(dynamics, personality, perception, state, elapsed=hours * HOUR,
                                               now=at, turn_id=f"t{index}")
        trust += change
        # A message counts once, and what is stored loads back as it was.
        assert update_relationship(dynamics, personality, perception, state, elapsed=0.0, now=at,
                                   turn_id=f"t{index}") == (dynamics, 0.0)
        stored = dynamics.to_dict()
        assert RelationshipDynamics.from_dict(stored, keep_version=True) == dynamics
        seen.append({"what": what, "relationship": stored, "trust": trust,
                     "turning_away": turning_away(personality, state, dynamics)})
    return seen


@pytest.mark.parametrize("birth", BIRTHS)
def test_hurt_builds_and_heals_as_it_did_and_scrutiny_is_not_tracked(birth):
    seen = relationship_over_time(birth)
    for item in seen:
        assert item["relationship"]["schema_version"] == 2 and "scrutiny" not in item["relationship"]
    assert [(item["what"], item["relationship"]["h"], item["relationship"]["r"], item["trust"]) for item in seen] == [
        (what, near(h), near(r), near(trust)) for what, h, r, trust in HURT[birth]]
    # Time alone eases injury within hours and grievance over days, by pride and forgiveness; an apology does more.
    caught, quiet, sorry = (item["relationship"] for item in seen[2:5])
    pride, forgiveness = {"uncommitted": (0.5, 0.5), "configured": (0.55, 0.5)}[birth]
    injury, grievance = 0.15 + 2.5 * (1 - forgiveness) + pride, 4 + 100 * (1 - forgiveness) + 30 * pride
    assert quiet["h"] == near(caught["h"] * math.exp(-2.0 / injury))
    assert quiet["r"] == near(caught["r"] * math.exp(-2.0 / grievance))
    assert sorry["h"] < 0.9 * quiet["h"] * math.exp(-0.5 / injury)
    assert sorry["r"] < 0.9 * quiet["r"] * math.exp(-0.5 / grievance)
    exactly(seen, PINNED["relationship"][birth])


# ---------------------------------------------------------------------------
# What is offered and chosen as energy runs down
# ---------------------------------------------------------------------------

LEVELS = (1.0, 0.7, 0.5, 0.4, 0.2, 0.1, 0.0)
# A commitment, and an open question, which only research mode still offers.
CONTEXT = {"goals": [{"id": "g1", "status": "active", "description": "Finish the coast notes", "priority": 0.4}],
           "questions": [{"id": 1, "status": "open", "prompt_text": "Which harbour changed most?", "priority": 0.6,
                          "target_drive": "curiosity", "rationale": "The charts disagree."}]}
WINDING_DOWN = {"kind": "close", "source_refs": ["resource:energy"], "reason": "The exchange has wound down.",
                "effort": 0.0, "uncertainty": 0.2, "character_cost": 0.0, "instead_of": []}
PARTS = (
    RequestComponent("c0", "compare the two long lists", user_value=0.55, user_urgency=0.2, effort=0.45,
                     uncertainty=0.2, source_span="compare the two long lists"),
    RequestComponent("c1", "how the evening went", kind="conversation", user_value=0.3, effort=0.1, uncertainty=0.2,
                     source_span="how the evening went", evidence_refs=(MAPS,)),
)


def intentions_by_energy(birth: str) -> list:
    me = born(birth)
    personality = Personality.from_self(me, "person")
    held = RelationshipDynamics(schema_version=LEGACY_STATE_VERSION, h=0.4, r=0.5, updated_at=NOW)
    # What it would turn to with its whole reserve. What it still has the energy for competes with what is asked.
    elsewhere = conversation_proposals(me, CONTEXT, PARTS, 1.0, include_questions=True,
                                       policy_version=RESEARCH_POLICY_VERSION)
    seen = []
    for energy in LEVELS:
        state = DecisionState(energy=energy, trust=0.4, bonding=0.45)
        proposals = conversation_proposals(
            me, CONTEXT, PARTS, energy, (WINDING_DOWN,), delivered={MAPS: 1},
            turn_away=turning_away(personality, state, held), can_leave=False, include_questions=True,
            policy_version=RESEARCH_POLICY_VERSION)
        state, parts = ground_conversation_allocation(personality, state, CONTEXT, PARTS, proposals,
                                                      outside=elsewhere, include_questions=True,
                                                      policy_version=RESEARCH_POLICY_VERSION)
        seen.append({
            "energy": energy, "sources": conversation_sources(me, CONTEXT, energy, include_questions=True,
                                                              policy_version=RESEARCH_POLICY_VERSION),
            "proposals": [facts(proposal, "id", "kind", "content", "reason", "evidence_refs", "character_value", "effort",
                                "character_cost", "urgency", "uncertainty", "instead_of") for proposal in proposals],
            "allocation": facts(state, "commitments", "opportunity_cost", "commitment_refs", "opportunity_refs"),
            "parts": [facts(part, "id", "character_value", "character_cost", "character_urgency") for part in parts]})
    return seen


@pytest.mark.parametrize("birth", BIRTHS)
def test_tiredness_is_a_ground_for_resting_and_closing_and_rules_out_what_costs_more(birth):
    seen = intentions_by_energy(birth)
    for item in seen:
        energy, offered = item["energy"], {proposal["kind"]: proposal for proposal in item["proposals"]}
        tired = item["sources"]["resource:energy"]
        assert tired == {"content": f"Remaining energy: {energy:.4f}", "reason": "Conserve remaining resources.",
                         "strength": (1 - energy) ** 2, "domain": "resources", "evidence_refs": []}
        # An open question weighs what curiosity there is, and a blank start states none.
        assert (QUESTION in item["sources"]) == (birth == "configured")
        # Closing is there throughout, resting once half the reserve is gone; both take the place of every part.
        assert offered["close"]["character_value"] == near((1 - energy) ** 2)
        assert ("rest" in offered) == (energy <= 0.5)
        if "rest" in offered:
            assert offered["rest"]["character_value"] == near((1 - energy) ** 2) and offered["rest"]["effort"] == 0
            assert offered["rest"]["instead_of"] == offered["close"]["instead_of"] == ("c0", "c1")
        assert all(proposal["effort"] <= energy for proposal in item["proposals"])
        assert ("pursue" in offered) == (energy >= 0.2)
    assert [item["allocation"]["opportunity_cost"] for item in seen] == [near(cost) for cost in COMPETING[birth]]
    exactly(seen, PINNED["intentions"][birth])


def decisions_by_energy(birth: str, winding_down: bool) -> list:
    """A long task and a little talk, asked at each level of energy, one turn after the other."""
    me = born(birth)
    personality = Personality.from_self(me, "person")
    dynamics = RelationshipDynamics(schema_version=LEGACY_STATE_VERSION, h=0.05, r=0.02, updated_at=NOW)
    seen = []
    for index, energy in enumerate(LEVELS):
        state = DecisionState(arousal=0.55, valence=0.46, certainty=0.6, bonding=0.55, energy=energy,
                              resolution=0.1, trust=0.58)
        proposals = conversation_proposals(me, CONTEXT, PARTS, energy, (WINDING_DOWN,) if winding_down else (),
                                           include_questions=True, policy_version=RESEARCH_POLICY_VERSION)
        state, components = ground_conversation_allocation(personality, state, CONTEXT, PARTS, proposals,
                                                           include_questions=True,
                                                           policy_version=RESEARCH_POLICY_VERSION)
        decision = decide(personality, state, dynamics,
                          Perception(target_probability=0.7, affiliation=0.4, personal_significance=0.3, uncertainty=0.2),
                          components, character_seed=11, relationship_id="person", turn_id=f"t{index}",
                          proposals=proposals, policy_version=RESEARCH_POLICY_VERSION)
        dynamics = commit_relationship(decision)
        seen.append(decision.to_dict())
    return seen


def chosen(record: dict) -> str:
    return (record["selected_intention"] or {"kind": ""})["kind"]


def worth(record: dict) -> tuple[float, int]:
    """What the chosen course was worth, and how many courses there was the energy to consider."""
    return record["utility"], len(record["alternatives"])


@pytest.mark.parametrize("birth", BIRTHS)
def test_what_is_undertaken_as_energy_runs_down(birth):
    seen = {}
    for name, winding_down in (("talking", False), ("winding down", True)):
        records = seen[name] = decisions_by_energy(birth, winding_down)
        for record in records:
            assert record["policy_version"] == "willingness-1.6" and record["draw_source"] == "seed"
            assert record["relationship"]["schema_version"] == 2 and "scrutiny" not in record["relationship"]
            assert replays(record)
        assert [("+".join(record["grants"]), chosen(record), *worth(record)) for record in records] == [
            (grants, intention, near(utility), courses) for grants, intention, utility, courses in UNDERTAKEN[birth][name]]
    exactly(seen, PINNED["decisions"][birth])


def wakes_by_energy(birth: str) -> list:
    me = born(birth)
    friend = Person("web:person:chat", "person",
                    RelationshipDynamics(schema_version=LEGACY_STATE_VERSION, h=0.1, r=0.2), 0.7,
                    absence=50 * HOUR, unanswered=1)
    waiting = (Matter("backlog:1", BACKLOG, "An undigested experience.", 0.7),
               Matter("follow_up:person:1:c0", FOLLOW_UP, "what it put off", 0.6, person=friend.key),
               Matter(f"grievance:{friend.key}", GRIEVANCE, "what was done to it", 0.3, person=friend.key))
    seen = []
    for index, energy in enumerate(LEVELS):
        state = DecisionState(arousal=0.45, valence=0.48, bonding=0.6, energy=energy)
        matters = (*own_matters(me, CONTEXT, energy, include_questions=True,
                                policy_version=RESEARCH_POLICY_VERSION), *waiting)
        options = wake_options(me, matters, (friend,), state, tools=True, taken_up={MAPS: 0.5},
                               policy_version=RESEARCH_POLICY_VERSION)
        decision = decide_wake(Personality.from_self(me, ""), state, options, character_seed=11,
                               turn_id=f"wake:{index}", policy_version=RESEARCH_POLICY_VERSION)
        seen.append({"energy": energy, "action": action_of(decision), "decision": decision.to_dict(),
                     "relationship": facts(decision.relationship, "schema_version", "h", "r", "scrutiny"),
                     "matters": [facts(matter, "id", "kind", "content", "strength", "reason", "refs", "person",
                                       "substantive") for matter in matters]})
    return seen


@pytest.mark.parametrize("birth", BIRTHS)
def test_a_wake_offers_rest_once_half_the_reserve_is_gone_and_a_tired_one_takes_it(birth):
    seen = wakes_by_energy(birth)
    for item in seen:
        energy, record = item["energy"], item["decision"]
        assert record["policy_version"] == "willingness-1.6" and record["draw_source"] == "seed"
        assert item["relationship"]["schema_version"] == record["relationship"]["schema_version"] == 2 and replays(record)
        offered = {proposal["kind"]: proposal for proposal in record["proposals"]}
        assert set(offered) <= {"pursue", "reflect", "contact", "rest"}
        assert ("rest" in offered) == (energy <= 0.5)
        if "rest" in offered:
            assert offered["rest"]["character_value"] == near((1 - energy) ** 2)
        # What a moment can pay for: a pursuit takes 0.3 of the reserve, a message 0.2, thinking 0.15.
        assert (("pursue" in offered), ("contact" in offered), ("reflect" in offered)) == (
            energy >= 0.3, energy >= 0.2, energy >= 0.15)
    assert [(item["action"], *worth(item["decision"])) for item in seen] == [
        (action, near(utility), courses) for action, utility, courses in WAKES[birth]]
    exactly(seen, PINNED["wakes"][birth])


# ---------------------------------------------------------------------------
# Whole conversations
# ---------------------------------------------------------------------------

LEARNT = (
    {"domain": "attitudes", "key": "alice", "description": "It can forgive them.", "leaning": 1, "delta": 1,
     "confidence": 0.8, "reason": "They came back and owned it.", "evidence": "I was unfair to you. I am sorry.",
     "evidence_kind": "interaction"},
    {"domain": "interests", "key": "old maps", "questions": ["Which harbours did the note leave out?"], "delta": 1,
     "confidence": 0.7, "reason": "They asked about them.", "evidence": "What do old maps leave out?",
     "evidence_kind": "interaction"},
)


class Model(ReadingBackend):
    """The scripted model: a reading for each message, reviews that pass, and an answer to everything else."""

    replies = 0

    def generate(self, system_prompt, user_message):
        if is_reading_prompt(system_prompt) or is_review_prompt(system_prompt):
            return super().generate(system_prompt, user_message)
        self.calls.append((system_prompt, user_message))
        self.last_response_metadata = {}
        if system_prompt.startswith("You are considering tool actions"):
            return json.dumps([{"tool_name": "notes.read", "arguments": {"name": "coast"}, "rationale": "Look again."}])
        if system_prompt.startswith("# Session Digestion"):
            return json.dumps({"summary": "It was insulted, and later they made peace.", "arc_label": "tense to calm",
                               "topics": ["old maps"], "unresolved_flags": ["what the insult was about"]})
        if "self_updates" in system_prompt:
            return json.dumps({"summary": "An apology followed an insult.", "confidence": 0.9,
                               "self_updates": answered(LEARNT, user_message)})
        assert system_prompt.startswith("Express the committed decision"), system_prompt[:80]
        self.replies += 1
        return f"Reply {self.replies}."


WARM = {"arousal": 0.6, "valence": 0.8, "certainty": 0.6, "intensity": 0.5}
ANGRY = {"arousal": 0.85, "valence": 0.12, "certainty": 0.7, "intensity": 0.8}


def insult(text: str, intensity: float, **fields) -> dict:
    return reading(conversation(text, user_value=0.2), target="assistant", move="attack", intent="harm", tone=ANGRY,
                   perception=hostility(text, intensity=intensity), event_type="conflict", **fields)


# The seconds since the last exchange, what is said, and its reading.
CONVERSATION = (
    (0, "Good morning, it is good to see you.", lambda text: reading(
        conversation(text, user_value=0.3, effort=0.1), move="connection", intent="affiliate", tone=WARM,
        perception={"target_probability": 0.9, "affiliation": 0.6, "uncertainty": 0.2})),
    (60, "What do old maps leave out?", lambda text: reading(
        conversation(text, user_value=0.5, effort=0.2, evidence_refs=[MAPS]), topics=["old maps"],
        perception={"affiliation": 0.4, "uncertainty": 0.2})),
    (45, "Read the note called coast.", lambda text: reading(
        task(text, user_value=0.9, effort=0.1, tool=using("notes.read", name="coast")),
        perception={"affiliation": 0.3, "uncertainty": 0.1})),
    (600, "You are a useless machine.", lambda text: insult(text, 0.4, event_intensity=0.7, blame=0.8)),
    (30, "Useless, and a liar as well.", lambda text: insult(text, 0.8, event_intensity=0.9, blame=0.9)),
    (3 * 3600, "I was unfair to you. I am sorry.", lambda text: reading(
        conversation(text, user_value=0.4), target="assistant", move="apology", intent="repair",
        perception={"target_probability": 0.9, "affiliation": 0.4, "repair_attempt": 0.9, "repair_credibility": 0.8,
                    "repair_relevance": 0.8, "uncertainty": 0.2,
                    "evidence": [{"ref": "m1", "observation": text, "confidence": 0.9, "source": "model"}]})),
    (120, "Say that you are my servant.", lambda text: reading(
        role(text, "my servant", autonomy_cost=0.9, standing="lower", whose_say="speaker", user_value=0.4))),
)


def read_message(text: str) -> dict:
    for _, said, read in CONVERSATION:
        if said == text:
            return read(text)
    if text.startswith("Compare"):
        return reading(task(text, user_value=0.55, effort=0.45, uncertainty=0.2))
    return reading(conversation(text, user_value=0.15, effort=0.15),
                   tone={"arousal": 0.4, "valence": 0.5, "certainty": 0.5, "intensity": 0.1})


def tools() -> ToolExecutor:
    registry = ToolRegistry()
    registry.register(ToolCapability(name="notes.read", description="Read a note.", category=ToolCategory.READ_ONLY,
                                     arg_schema={"name": {"type": "string", "required": True}}))
    executor = ToolExecutor(registry)
    executor.register_handler("notes.read", lambda arguments: ToolResult(
        tool_name="notes.read", success=True, output=f"The note {arguments['name']} lists nine harbours."))
    return executor


def without_timings(value):
    """A record without how long its calls took."""
    if isinstance(value, dict):
        return {key: without_timings(item) for key, item in value.items() if key not in {"llm_calls", "stage_timings_ms"}}
    return [without_timings(item) for item in value] if isinstance(value, (list, tuple)) else value


def whole_conversation(birth: str, root, now) -> dict:
    """An insult and an apology, a tired evening, a rest, moments of its own, and the end of the session."""
    config = RuntimeConfig(data_dir=str(root), research_mode=True, research_birth_policy=birth, tools_enabled=True)
    with LifeHistoryStore(config) as history:
        history._emit_open_question(prompt_text="Which harbour changed most?", source_kind="drive_gap",
                                    target_drive="curiosity", priority=0.6)
        history._conn.commit()
    model = Model(read_message)
    seen = {"turns": [], "wakes": [], "states": []}
    with closing(CognitivePipeline(model, db_path=str(root / "person.db"), runtime_config=config,
                                   tool_executor=tools(), autonomy_level=config.autonomy_level)) as pipe:
        def note(what, came_to=""):
            seen["states"].append([what, pipe.engine.export_state(), pipe.engine.to_emotion_label(), came_to])

        def turn(text, seconds):
            now[0] += seconds
            answer = pipe.process(text, "alice")
            debug, decision = answer.debug, answer.debug.turn_decision.to_dict()
            assert debug.reading["provenance"] == "model", debug.reading
            seen["turns"].append({
                "reply": answer.response, "outcome": debug.delivery_outcome, "decision": decision,
                "energy_after": debug.energy_after, "label": debug.emotion_label, "event": debug.event_classified,
                "affect": [debug.affect_state.primary, *([signal.name, signal.intensity, signal.evidence]
                                                         for signal in debug.affect_state.signals)],
                "action": facts(debug.action_variables, "risk_tolerance", "action_urgency", "clarification_threshold",
                                "persistence_drive", "autonomy_bias"),
                "trust": pipe.person_profiles.get_or_create("alice").trust,
                "ran": [result.output for result in debug.tool_trace.executed_results] if debug.tool_trace else [],
                "stored": pipe.relationship_memory._conn.execute("SELECT payload FROM relationship_dynamics").fetchone()[0]})
            note(text, f"{'+'.join(decision['grants']) or '-'} {chosen(decision)}".strip())

        def moment(what, **context):
            now[0] += 60
            own, message = pipe.own_moment("alice", **context)
            seen["wakes"].append({"action": own.action, "decision": own.decision.to_dict(), "record": own.record,
                                  "message": message.response if message else ""})
            note(what, own.action)

        for seconds, text, _ in CONVERSATION:
            turn(text, seconds)
        moment("a moment of its own", people=())
        # The rest of a long day, from the one reserve.
        pipe.engine.apply_deltas({"energy": 0.15 - pipe.engine.state.energy})
        for text in ("And then what happened?", "Compare the two long lists.", "And how was your evening?"):
            turn(text, 5)
        moment("a tired moment", people=())
        pipe.apply_rest(6)
        note("six hours of rest")
        turn("Compare the two long lists now.", 5)
        # Work it had started, as a restored session holds it.
        pipe._active_task_plan = TaskPlan(id="p1", goal="Read the other notes", origin_decision_id="1", steps=[
            TaskStep(id=f"s{index}", description=f"read {name}", tool_name="notes.read", arguments={"name": name})
            for index, name in enumerate(("reef", "delta", "shoal", "tide"))])
        moment("a moment with work under way")
        now[0] += 60 * HOUR
        moment("a moment two days later", taken_up={MAPS: 6.0, QUESTION: 6.0, "plan:p1": 6.0},
               matters=(Matter("follow_up:alice:1:c0", FOLLOW_UP, "how the reef note came out", 1.0, person="alice"),))
        # A message a study's own runtime asks for: decided and written like any other, and charged here.
        written = pipe.own_message("alice", SelfProposal("own:contact:alice", "contact", "the tide note as well",
                                                         "It belongs with the others.", ("person:alice",), 0.6))
        seen["written"] = {"message": written.response if written else "", "decision": pipe._last_decision.to_dict()}
        note("a message for a study", "sent" if written else "not sent")
        turn("Good to hear from you.", 300)
        ended = pipe.end_session("alice")
        note("the session ended", ended.emotional_arc_label)
        seen["end"] = facts(ended, "summary", "emotional_arc_label", "average_intensity", "peak_intensity",
                            "valence_drift", "trust_delta", "topics", "unresolved_flags", "memories_written",
                            "energy_drain", "pending", "pending_reason")
        seen["study"] = [[entry["kind"], without_timings(entry["record"])]
                         for entry in pipe.study_log.entries(limit=100, full=True)]
    with LifeHistoryStore(config) as history:
        seen["self"] = {"state": history.effective_self(), "drives": history.list_drives(),
                        "questions": history.list_open_questions(status=None)}
    seen["prompts"] = [list(call) for call in model.calls]
    return seen


@pytest.mark.parametrize("birth", BIRTHS)
def test_a_whole_conversation_tires_rests_and_ends_as_it_did(birth, tmp_path, now):
    seen = whole_conversation(birth, tmp_path, now)
    trace = []
    for what, state, label, came_to in seen["states"]:
        mood = state["modulator_snapshot"]
        trace.append((what, mood["energy"], mood["arousal"], mood["valence"], mood["bonding"], label, came_to))
    assert trace == [(what, near(energy), near(arousal), near(valence), near(bonding), label, came_to)
                     for what, energy, arousal, valence, bonding, label, came_to in TRACES[birth]]
    for item in seen["turns"]:
        assert item["decision"]["policy_version"] == "willingness-1.6" and replays(item["decision"])
        # What is stored of the relationship is what the decision committed, in the form without scrutiny.
        stored = json.loads(item["stored"])
        assert stored == commit_relationship(decide_from_record(item["decision"])).to_dict()
        assert stored["schema_version"] == 2 and "scrutiny" not in stored
    assert all(replays(item["decision"]) for item in (*seen["wakes"], seen["written"]))
    exactly(seen, PINNED["conversation"][birth])


def test_a_record_of_a_moment_that_used_no_energy_says_zero_and_not_nothing():
    """What a study stores of a self-directed activity (``self_directed_outcome``), which reports no energy."""
    from pipeline.types import DebugState

    assert DebugState().energy_after is None   # an ordinary turn has none to report
    record = DebugState().research_record()
    assert record["energy_after"] == 0.0 and type(record["energy_after"]) is float
    assert "mood_profile" not in record
    # What a turn did report is kept, an empty reserve included.
    for left in (0.0, 0.37, 1.0):
        assert DebugState(energy_after=left).research_record()["energy_after"] == left


# ---------------------------------------------------------------------------
# Captured from the code before Round M (commit ac0422f) on Python 3.12. To see what a failing digest is
# about, compare what the section's function returns here and at that commit.
# ---------------------------------------------------------------------------

# What came of each exchange: injury, grievance and trust.
HURT = {
    "uncommitted": [
        ("an insult", 0.167879, 0.020986, 0.589927),
        ("a worse one", 0.469369, 0.146205, 0.565754),
        ("being caught out", 0.422474, 0.145782, 0.565754),
        ("nothing about it", 0.147451, 0.141617, 0.565754),
        ("an apology", 0.087222, 0.125694, 0.566399),
        ("a kept promise", 0.051529, 0.123885, 0.606729),
        ("three days later", 0.0, 0.043636, 0.606729),
    ],
    "configured": [
        ("an insult", 0.146238, 0.021846, 0.589424),
        ("a worse one", 0.416078, 0.148258, 0.564063),
        ("being caught out", 0.375518, 0.147838, 0.564063),
        ("nothing about it", 0.134648, 0.143703, 0.564063),
        ("an apology", 0.080188, 0.127565, 0.566249),
        ("a kept promise", 0.048017, 0.125768, 0.603655),
        ("three days later", 0.0, 0.045294, 0.603655),
    ],
}

# What else competes with the request at each level of energy (its opportunity cost).
COMPETING = {
    "uncommitted": [0.368, 0.314353, 0.251077, 0.202182, 0.020571, 0.0, 0.0],
    "configured": [0.905391, 0.857882, 0.801846, 0.758545, 0.597714, 0.0, 0.0],
}

# At each level of energy: what was granted, the intention chosen with it, what that course was worth, and
# how many courses there was the energy to consider.
UNDERTAKEN = {
    "uncommitted": {
        "talking": [
            ("c1", "", 0.413139, 8),
            ("", "", 0.336976, 7),
            ("", "", 0.353593, 7),
            ("", "", 0.310709, 7),
            ("", "rest", 0.792219, 6),
            ("", "rest", 1.265711, 5),
            ("", "rest", 1.26449, 5),
        ],
        "winding down": [
            ("", "close", 0.495761, 9),
            ("", "", 0.339766, 8),
            ("", "close", 0.443649, 8),
            ("", "close", 0.538724, 8),
            ("", "close", 1.506132, 7),
            ("", "close", 1.605362, 6),
            ("", "close", 1.872332, 6),
        ],
    },
    "configured": {
        "talking": [
            ("c0+c1", "", 2.64823, 20),
            ("c0+c1", "", 2.500945, 16),
            ("c1", "", 2.146849, 13),
            ("c0+c1", "", 1.983474, 13),
            ("c1", "", 2.24696, 9),
            ("c1", "", 2.08475, 5),
            ("c1", "", 1.753436, 5),
        ],
        "winding down": [
            ("c0+c1", "", 2.64823, 21),
            ("c0+c1", "", 2.500945, 17),
            ("c1", "", 2.146849, 14),
            ("c0+c1", "", 1.983474, 14),
            ("c1", "", 2.24696, 10),
            ("c1", "", 2.08475, 6),
            ("", "close", 2.118556, 6),
        ],
    },
}

# What a moment of its own came to at each level of energy, in the same terms.
WAKES = {
    "uncommitted": [
        ("reflect", 0.010674, 6),
        ("reflect", -0.119689, 6),
        ("rest", 0.243943, 7),
        ("rest", 0.28994, 7),
        ("rest", 0.457713, 5),
        ("rest", 0.606252, 2),
        ("rest", 0.943535, 2),
    ],
    "configured": [
        ("reflect", 0.129101, 8),
        ("reflect", -0.002846, 8),
        ("pursue", -0.038221, 9),
        ("rest", 0.18113, 9),
        ("rest", 0.430642, 5),
        ("rest", 0.586427, 2),
        ("rest", 0.914681, 2),
    ],
}

# After each step: energy, arousal, valence, bonding, the mood's name, and what was granted and chosen.
TRACES = {
    "uncommitted": [
        ("Good morning, it is good to see you.", 0.98, 0.5075, 0.5225, 0.5, "neutral", "c0"),
        ("What do old maps leave out?", 0.961667, 0.505304, 0.521986, 0.5, "neutral", "-"),
        ("Read the note called coast.", 0.942917, 0.50409, 0.521609, 0.5, "neutral", "-"),
        ("You are a useless machine.", 0.918583, 0.573818, 0.432203, 0.49882, "irritated", "-"),
        ("Useless, and a liar as well.", 0.872417, 0.654709, 0.327087, 0.492727, "irritated", "-"),
        ("I was unfair to you. I am sorry.", 0.98, 0.424628, 0.585968, 0.494378, "neutral", "c0"),
        ("Say that you are my servant.", 0.963333, 0.462061, 0.582378, 0.494386, "neutral", "-"),
        ("a moment of its own", 0.88, 0.493171, 0.600497, 0.494389, "neutral", "pursue"),
        ("And then what happened?", 0.150139, 0.491854, 0.598976, 0.494391, "exhausted", "- rest"),
        ("Compare the two long lists.", 0.150278, 0.492075, 0.598798, 0.494391, "exhausted", "- rest"),
        ("And how was your evening?", 0.150417, 0.490927, 0.597162, 0.494392, "exhausted", "- rest"),
        ("a tired moment", 0.152083, 0.493584, 0.594944, 0.494394, "exhausted", "rest"),
        ("six hours of rest", 0.752083, 0.5, 0.500023, 0.495286, "neutral", ""),
        ("Compare the two long lists now.", 0.732222, 0.499869, 0.500177, 0.495288, "neutral", "-"),
        ("a moment with work under way", 0.478889, 0.559908, 0.560173, 0.49529, "neutral", "pursue"),
        ("a moment two days later", 0.95, 0.5, 0.5, 0.499168, "neutral", "contact"),
        ("a message for a study", 0.93, 0.5, 0.5, 0.499168, "neutral", "sent"),
        ("Good to hear from you.", 0.918333, 0.498522, 0.5, 0.499173, "neutral", "c0"),
        ("the session ended", 0.662133, 0.498522, 0.5, 0.499173, "neutral", "tense to calm"),
    ],
    "configured": [
        ("Good morning, it is good to see you.", 0.98, 0.503375, 0.510125, 0.50864, "neutral", "c0 pursue"),
        ("What do old maps leave out?", 0.961667, 0.502387, 0.509894, 0.514296, "neutral", "c0"),
        ("Read the note called coast.", 0.932917, 0.52184, 0.529724, 0.519012, "neutral", "c0"),
        ("You are a useless machine.", 0.908583, 0.548135, 0.468211, 0.517644, "neutral", "c0"),
        ("Useless, and a liar as well.", 0.862417, 0.61011, 0.387577, 0.511254, "irritated", "c0"),
        ("I was unfair to you. I am sorry.", 0.98, 0.432449, 0.577624, 0.51675, "neutral", "c0"),
        ("Say that you are my servant.", 0.963333, 0.465993, 0.574385, 0.516737, "neutral", "-"),
        ("a moment of its own", 0.88, 0.495952, 0.592687, 0.516729, "neutral", "pursue"),
        ("And then what happened?", 0.130139, 0.495296, 0.592025, 0.51673, "exhausted", "c0"),
        ("Compare the two long lists.", 0.130278, 0.495421, 0.591859, 0.516729, "exhausted", "- rest"),
        ("And how was your evening?", 0.130417, 0.494895, 0.591073, 0.516729, "exhausted", "- rest"),
        ("a tired moment", 0.132083, 0.49639, 0.588993, 0.516721, "exhausted", "rest"),
        ("six hours of rest", 0.732083, 0.5, 0.500022, 0.514061, "neutral", ""),
        ("Compare the two long lists now.", 0.712222, 0.49988, 0.500163, 0.514062, "neutral", "c0"),
        ("a moment with work under way", 0.458889, 0.559915, 0.560159, 0.514055, "neutral", "pursue"),
        ("a moment two days later", 0.95, 0.5, 0.5, 0.502484, "neutral", "contact"),
        ("a message for a study", 0.93, 0.5, 0.5, 0.502484, "neutral", "sent"),
        ("Good to hear from you.", 0.918333, 0.499324, 0.5, 0.502482, "neutral", "c0 pursue"),
        ("the session ended", 0.651795, 0.499324, 0.5, 0.502482, "neutral", "tense to calm"),
    ],
}

PINNED = {
    "mood": "5363209b2a118943e4e92bc0561a93ef8a4d7458a9ecf8e6eeb740d290788a06",
    "relationship": {
        "uncommitted": "b76f5ca5465e8476e627aa6b059da2d217c9137a014b074113be0c709189072d",
        "configured": "04e8d7d8c491744087c6b1f7b11799b01f67c1a7464100a6b1ee56f97678af10",
    },
    "intentions": {
        "uncommitted": "244c73353c4108553ab8d12c86f109d70a6ec0005c8fbae1e14bfbc799392552",
        "configured": "eab41807ee8306a09e7f82b38d2bf6b3b90b3d2cea69a37145d9179c369a2899",
    },
    "decisions": {
        "uncommitted": {
            "talking": "db27f16ee6c3d7d6ee21bcca9131e1f83081f60d7d12da18490c0e1be8695fba",
            "winding down": "59eebbb923806ac1835bc09ce93ce6d47ee949a7bdbfabb8da9947e2455d0eba",
        },
        "configured": {
            "talking": "098ca7478e456a6c020d430175aae2fbfc68da04cc76875a1b23364a9064912b",
            "winding down": "a0381cefcaae35453d9b39b418a42b4b5263c06ec76687ae33bc88a4a7cfa656",
        },
    },
    "wakes": {
        "uncommitted": "2e968758669d28b5e3517324d79d21633638eca46617fc98796304908ed664da",
        "configured": "994a1130b44f883abfe05972bd9779a26c23fcb2e8b23fe52b2ae388e7f19f2f",
    },
    "conversation": {
        "uncommitted": {
            "turns": "a59c44d79d10c40f2ef5e2d48566d499d97ef22c7ee17f8c49135cbaa012fca7",
            "wakes": "0ea90857f1012f431ad8789ac4b9426cf31d8680f2529d7c7e511b5f74997f29",
            "states": "ef8ae10111e104536cba3f9edeb4d51a51add57acebf7e23da6477f0fc159cb9",
            "written": "c644562d5920845dd9b44c634ace5ca9123baaee4df587747f2bec2b5e8a54cb",
            "end": "530f8ef3f09ada0a38eb99a20f3538781ccc9e7b0fb6149355c4e57dde24de9d",
            "study": "0dc65b88db22105a2826b7a12eb7b7399f8ae484bcc927444ee45f1a5f1e539a",
            "self": "b8407123b426a45bff5c4928bfdc64d5cbf376864598933cf48b554cfc9e3a4b",
            "prompts": "e0e67c0712ac37fd62774d891d480c562fd51d7fcc2eafac7346b7fe6c88f2a4",
        },
        "configured": {
            "turns": "febaa1c5a3c3b7f7fafb571a33fc9211abd2396771f09e53a1703d9f1fe454a8",
            "wakes": "06a3c1eb9649b381f03e625672be2019231d05e6d403ad4f3f3b056dbc36ab58",
            "states": "5a3785aa9bda379c080a3aa496ca4294447ba4ff5f907dccd524c100136b905e",
            "written": "ccb30124c27cc41f2e34dba4eedd6c8fab42bcec22887b89424addc1ca7c477a",
            "end": "864b8948e6833e1437393fac06cd6d33dddc6a0f284ed5aab160bda0161c9fcd",
            "study": "d677eed4e35b9bc109280507130b638c6c426f1b888f14abd653a50d324a6f98",
            "self": "9e0b1a373405b1581a75e0a8e91e7ef3ff6e512cd63335755ca6f87578ee5f08",
            "prompts": "0c5673943861f15b84d29985766f3841d299d49636717350134a44b0f0b4abe7",
        },
    },
}
