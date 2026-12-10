"""Phase 3: whole personality, spontaneity and starting interests (docs/development/phase3-whole-personality.md).

Four things are checked here, all offline and with scripted readings:

1. starting interests and opinions authored at setup become the character's
   first interests and opinions at birth, in the structures later development
   uses, and missing fields stay empty;
2. every authored value and trait counts, through what the reading says a
   request does to it;
3. the random element is a stored draw, scaled by the authored spontaneity and
   by arousal, and a turn replays exactly from it;
4. pride prices a role's standing and the autonomy value prices whose say,
   separately, so that no reading of how much the speaker wants a subordinate
   role makes it acceptable to a proud, autonomy-valuing character.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from config import loader
from config.glossary import glossary, meanings_for, setting_roles
from config.loader import OpenRookConfig, SoulConfig, configuration_scope, load_config
from config.presets import presets_catalog
from core import spontaneity, willingness
from core.appraisal import READING_SYS_PROMPT, parse_reading, reader_context
from core.memory.study_log import StudyLog
from core.self_intent import conversation_proposals, conversation_sources, ground_conversation_allocation
from core.spontaneity import fresh_draw as REAL_DRAW   # taken before the suite's fixture replaces it
from core.study_record import counterfactual, decide_from_record, replay
from core.willingness import (
    BUILT_IN, DEFAULT_SPONTANEITY, MAX_NOISE, NOISE_TERM, POLICY_VERSION, DecisionState, Evidence, Perception, Personality,
    RelationshipDynamics, RequestComponent, SelfProposal, decide, draw_size, noise_bound,
)
from openrook_tools import spontaneity_sim
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.developing_self import birth_state, soul_from_self
from runtime.life_history import LifeHistoryStore
from tests.support.readings import ReadingBackend, ScriptedReader, conversation, reading, role, task
from tests.support.reviews import ScriptedReviewer, passed

ROOT = Path(__file__).resolve().parents[1]

INTEREST = {"topic": "tide tables", "why": "They turn a moving sea into something a person can plan by.",
            "questions": ["How were tides predicted before computers?", "Why do some coasts have one tide a day?"],
            "weight": 0.7}
OPINION = {"topic": "maps", "view": "A map is an argument about what matters.",
           "reasons": ["Every map leaves most things out.", "What it keeps shows what its maker cared about."],
           "confidence": 0.8}


def authored(**fields) -> SoulConfig:
    base = dict(name="Mira", identity="A cartographer.", voice="Brief.",
                core_values={"kindness": 0.8, "loyalty": 0.75, "autonomy": 0.85, "honesty": 0.9, "justice": 0.7},
                initial_traits={"calm": 0.8, "curious": 0.75, "blunt": 0.45, "protective": 0.7},
                dispositions={"pride": 0.65, "patience": 0.65, "forgiveness": 0.55, "assertiveness": 0.7})
    return SoulConfig(**{**base, **fields})


# The own-subject price these tests describe is willingness-1.12's (affiliation opens the floor for
# any subject); it still prices that version's records. willingness-1.13's is in tests/test_round_h4_talk.py.
FLOOR_POLICY = "willingness-1.12"


def choose(personality, *components, draw=None, noise=0.0, state=None, proposals=(), perception=None,
           policy_version=POLICY_VERSION):
    return decide(personality, state or DecisionState(), RelationshipDynamics(), perception or Perception(), tuple(components),
                  character_seed=0, relationship_id="p3", turn_id="1", noise=noise, draw=draw, proposals=proposals,
                  policy_version=policy_version)


def IDLE(message: str) -> dict:
    """An idle remark as a reader gives it: it asks next to nothing and reaches for more talk."""
    return reading(conversation(message, user_value=0.1, effort=0.05), perception={"affiliation": 0.9})


def DRY(message: str) -> dict:
    """A remark after the talk has run its course: it asks nothing, reaches for nothing, and closing is available."""
    return reading(conversation(message, user_value=0.05, effort=0.02), perception={"affiliation": 0.05},
                   self_proposals=[{"kind": "close", "source_refs": ["resource:energy"], "reason": "The exchange has wound down.",
                                    "effort": 0.0, "uncertainty": 0.2, "character_cost": 0.0, "instead_of": []}])


def acquainted(pipe, person="reader", conversations=12):
    """Someone it has talked with many times before: little of them is still unknown (willingness-1.13)."""
    pipe._ensure_bound_user(person)
    for index in range(conversations):
        pipe.relationship_memory.note_conversation(person, f"earlier-{index}", 1.0 + index)
    return pipe


def turn(script, message, *, soul: SoulConfig | None = None, draw_source=None, person="reader", known=0):
    config = load_config(ROOT / "config")
    if soul is not None:
        config.soul, config.values = soul, dict(soul.core_values)
    with configuration_scope(config):
        pipe = CognitivePipeline(ReadingBackend(drafts=["I will answer that in my own way."]),
                                 expression_reviewer=ScriptedReviewer(passed()),
                                 message_reader=ScriptedReader(script), draw_source=draw_source)
        try:
            if known:
                acquainted(pipe, person, known)
            result = pipe.process(message, person)
            entry = pipe.study_log.latest(person=person)
        finally:
            pipe.close()
    return result, entry


# ---------------------------------------------------------------------------
# 1. Starting interests and opinions
# ---------------------------------------------------------------------------


def test_starting_interests_and_opinions_become_the_first_records_of_the_developing_self():
    state = birth_state(authored(interests=[INTEREST], opinions=[OPINION]))
    assert state["interests"] == {"tide tables": {
        "subject": "tide tables", "description": INTEREST["why"], "weight": 0.7, "confidence": 1.0,
        "questions": INTEREST["questions"], "reasons": [INTEREST["why"]], "evidence_refs": ["birth"]}}
    assert state["opinions"] == {"maps": {
        "proposition": OPINION["view"], "confidence": 0.8, "reasons": OPINION["reasons"], "evidence_refs": ["birth"]}}
    # They are conversational material at once: an interest it can pursue and a view it can share.
    sources = conversation_sources(state, {}, 1.0)
    assert sources["self:interests:tide tables"]["strength"] == 0.7
    assert INTEREST["questions"][0] in sources["self:interests:tide tables"]["content"]
    assert sources["self:opinions:maps"]["content"] == OPINION["view"]
    proposals = {p.id: p for p in conversation_proposals(state, {}, (), 1.0)}
    assert proposals["self:pursue:self:interests:tide tables"].character_value == 0.7
    assert proposals["self:share:self:opinions:maps"].character_value == 0.8
    # And numeric choice inputs, like any later interest or opinion.
    weights = dict(Personality.from_self(state).self_weights)
    assert (weights["self:interests:tide tables"], weights["self:opinions:maps"]) == (0.7, 0.8)


def test_missing_fields_stay_empty_and_nothing_is_added_to_what_was_authored():
    bare = birth_state(SoulConfig(name="Blank"))
    assert bare["interests"] == {} and bare["opinions"] == {} and "meanings" not in bare
    assert [p.kind for p in conversation_proposals(bare, {}, (), 1.0)] == []
    # An entry without its topic or view is not a record, and no reason or question is invented.
    soul = SoulConfig(name="Sparse", interests=[{"topic": "  "}, {"why": "no topic"}, {"topic": "moss"}],
                      opinions=[{"topic": "rain"}, {"view": "Rain is underrated."}])
    assert soul.interests == [{"topic": "moss", "why": "", "questions": [], "weight": loader.DEFAULT_INTEREST_WEIGHT}]
    assert soul.opinions == [{"topic": "Rain is underrated.", "view": "Rain is underrated.", "reasons": [],
                              "confidence": loader.DEFAULT_OPINION_CONFIDENCE}]
    state = birth_state(soul)
    assert state["interests"]["moss"]["questions"] == [] and state["interests"]["moss"]["reasons"] == []
    assert state["opinions"]["Rain is underrated."]["reasons"] == []
    for bad in ({"interests": [{"topic": "x", "weight": 1.5}]}, {"opinions": [{"view": "x", "confidence": -0.1}]},
                {"interests": "moss"}, {"opinions": ["a view"]}, {"spontaneity": 2},
                {"self_preservation": 1.5}, {"self_preservation": -0.1}, {"self_preservation": True}):
        with pytest.raises(ValueError):
            SoulConfig(name="Bad", **bad)
    for bad_sp in (-0.1, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            Personality(self_preservation=bad_sp)


def test_the_personality_file_carries_them_through_load_and_every_preset_has_real_ones(tmp_path):
    (tmp_path / "soul.yaml").write_text(yaml.safe_dump({"soul": {
        "name": "Mira", "self_preservation": 0.72, "spontaneity": 0.8, "interests": [INTEREST], "opinions": [OPINION],
        "meanings": {"justice": "people getting what they are owed"}}}), encoding="utf-8")
    soul = load_config(tmp_path).soul
    assert (soul.self_preservation, soul.spontaneity, soul.interests, soul.opinions) == (0.72, 0.8, [INTEREST], [OPINION])
    assert Personality.from_soul(soul).self_preservation == 0.72
    assert soul.meanings == {"justice": "people getting what they are owed"}
    topics = set()
    for preset in presets_catalog():
        made = SoulConfig(name="x", **preset["soul"])
        assert 0.0 <= made.self_preservation <= 1.0, preset["key"]
        assert Personality.from_soul(made).self_preservation == made.self_preservation
        assert len(made.interests) >= 2 and len(made.opinions) >= 2, preset["key"]
        for item in made.interests:
            assert item["why"] and item["questions"] and 0 < item["weight"] <= 1, preset["key"]
        for item in made.opinions:
            assert item["view"] and item["reasons"] and 0 < item["confidence"] <= 1, preset["key"]
        topics.add(tuple(item["topic"] for item in made.interests))
        state = birth_state(made)
        assert set(state["interests"]) == {item["topic"] for item in made.interests}
        assert set(state["opinions"]) == {item["topic"] for item in made.opinions}
    assert len(topics) == 4   # steady and custom share the packaged file; the other three are their own


def test_later_development_writes_into_the_same_records(tmp_path):
    soul = authored(interests=[INTEREST], opinions=[OPINION])
    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path))) as store:
        assert store.effective_self()["interests"]["tide tables"]["evidence_refs"] == ["birth"]
        assert store.birth_snapshot()["soul"]["interests"] == [INTEREST]

        class Digest:
            def __init__(self, evidence):
                self.evidence = evidence

            def generate(self, system_prompt, user_message):
                from tests.support.digests import answered
                return json.dumps({"summary": "A talk about tides.", "confidence": 1.0, "salience": 0.1, "self_updates": answered([{
                    "domain": "interests", "key": "tide tables", "delta": 0.9, "confidence": 1.0,
                    "reason": "The talk about harbours kept its attention.", "evidence_kind": "interaction",
                    "evidence": self.evidence, "questions": ["How were tides predicted before computers?"]}], user_message)})

        for index in range(4):
            text = f"Harbour visit {index} showed how the tide table was used at berth {index}."
            store.ingest_external_text(title="Encounter", text=text, source_type="conversation_learning_text",
                                       source_ref=f"chat:{index}", participants=["alice"], llm_client=Digest(text))
        record = store.effective_self()["interests"]["tide tables"]
        # The birth record itself developed: same key, its birth ground kept beside the new experience.
        assert record["weight"] > 0.7 and record["evidence_refs"][0] == "birth" and len(record["evidence_refs"]) > 1
        assert record["subject"] == "tide tables" and INTEREST["questions"][1] in record["questions"]


def test_a_new_character_can_raise_a_starting_interest_in_ordinary_talk():
    # willingness-1.13: with someone it knows, once the talk has run its course (with a stranger,
    # or while the person is telling or asking something, the person comes first).
    message = "Hmm, ok."
    result, entry = turn(DRY(message), message, soul=authored(interests=[INTEREST], opinions=[OPINION]), known=12)
    decision = result.debug.turn_decision
    assert {"self:pursue:self:interests:tide tables", "self:share:self:opinions:maps"} <= {p.id for p in decision.proposals}
    chosen = decision.selected_intention
    assert chosen is not None and chosen.kind in {"pursue", "share"}
    assert set(chosen.evidence_refs) & {"self:interests:tide tables", "self:opinions:maps"}
    assert entry["self_initiated"]
    # The same turn for a character authored without any has nothing of its own to raise.
    empty, _ = turn(DRY(message), message, soul=authored(), known=12)
    assert empty.debug.turn_decision.selected_intention is None


# ---------------------------------------------------------------------------
# 2. Every authored value and trait counts
# ---------------------------------------------------------------------------


def test_every_value_and_trait_has_a_meaning_line_authored_first_then_the_glossary_and_none_is_invented():
    soul = authored(core_values={"justice": 0.7, "seamanship": 0.9, "kindness": 0.8},
                    initial_traits={"protective": 0.7, "weatherwise": 0.6},
                    meanings={"justice": "people getting what they are owed", "weatherwise": "reads the sky before acting"})
    state = birth_state(soul)
    lines = meanings_for(state["values"], state["traits"], state["meanings"])
    assert lines == {
        "justice": "people getting what they are owed",                      # the owner's line
        "kindness": glossary()["values"]["kindness"],                        # the glossary's
        "trait:protective": glossary()["traits"]["protective"],
        "trait:weatherwise": "reads the sky before acting"}
    assert "seamanship" not in lines                                          # no line anywhere: none invented
    context = json.loads(reader_context(state={}, authored_values=state["values"], dispositions={}, current_self=state,
                                        conversation_sources={}, available_capabilities=[], identity={}, meanings=lines))
    assert context["meanings"] == lines
    # Every preset name has a glossary line, and no glossary line gives advice about replying.
    for preset in presets_catalog():
        made = birth_state(SoulConfig(name="x", **preset["soul"]))
        assert len(meanings_for(made["values"], made["traits"])) == len(made["values"]) + len(made["traits"]), preset["key"]
    assert "trait:name" in READING_SYS_PROMPT and '"meanings"' in READING_SYS_PROMPT
    assert "Leave out every one the part\ndoes not touch" in READING_SYS_PROMPT


def test_a_reading_names_values_by_name_and_traits_by_short_key():
    message = "Tell them the dog was put down, but say it kindly."
    frame = parse_reading(json.dumps(reading(task(message, value_effects=[
        {"name": "justice", "effect": -0.6}, {"name": "trait:protective", "effect": 0.9},
        {"name": "self:opinions:maps", "effect": 0.2}]))), require_content=True)
    assert frame.request_components[0].value_effects == (
        ("justice", -0.6), ("self:traits:protective", 0.9), ("self:opinions:maps", 0.2))


@pytest.mark.parametrize(("name", "field", "key"), [
    ("justice", "core_values", "justice"), ("self:traits:protective", "initial_traits", "protective")])
def test_a_value_or_trait_with_no_built_in_role_decides_through_the_reading(name, field, key):
    def character(weight):
        soul = authored()
        getattr(soul, field)[key] = weight
        return Personality.from_self(birth_state(soul))

    against = RequestComponent("c0", "work", user_value=0.5, effort=0.2, value_effects=((name, -1.0),))
    serves = replace(against, value_effects=((name, 1.0),))
    untouched = replace(against, value_effects=())
    strong, absent = character(1.0), character(0.0)
    # The same request, read as going against the setting: the character that holds it strongly declines.
    assert not choose(strong, against).components[0].granted and choose(absent, against).components[0].granted
    margins = [choose(strong, c).components[0].margin for c in (against, untouched, serves)]
    assert margins[0] < margins[1] < margins[2]
    assert dict(choose(strong, against).components[0].contributions)["authored_values"] == -1.0
    # A character that does not hold it is indifferent to what the reading says about it.
    assert len({round(choose(absent, c).components[0].margin, 9) for c in (against, untouched, serves)}) == 1


def test_what_a_part_does_to_a_trait_is_priced_once():
    state = birth_state(authored())
    personality = Personality.from_self(state)
    part = RequestComponent("c0", "work", user_value=0.5, value_effects=(("self:traits:protective", 1.0),))
    _, (grounded,) = ground_conversation_allocation(personality, DecisionState(), {}, (part,), ())
    assert grounded.character_value == 0.0   # a trait is a weight, not a retained subject of its own
    assert dict(choose(personality, grounded).components[0].contributions)["authored_values"] == 0.7


def test_an_effect_read_for_a_trait_reaches_the_decision_and_the_stored_turn():
    message = "Leave the kid to sort it out alone."
    script = reading(conversation(message, value_effects=[{"name": "trait:protective", "effect": -0.8},
                                                          {"name": "justice", "effect": 0.5}]))
    result, entry = turn(script, message, soul=authored())
    choice, = result.debug.turn_decision.components
    assert choice.component.value_effects == (("self:traits:protective", -0.8), ("justice", 0.5))
    assert dict(choice.contributions)["authored_values"] == pytest.approx(0.7 * -0.8 + 0.7 * 0.5)
    stored = entry["record"]["decision"]["components"][0]["component"]["value_effects"]
    assert stored == [["self:traits:protective", -0.8], ["justice", 0.5]]


def test_setup_says_which_settings_are_used_by_name_and_which_act_through_the_reading():
    soul = asdict(authored(core_values={"kindness": 0.8, "autonomy": 0.85, "justice": 0.7, "seamanship": 0.4}))
    roles = setting_roles(soul)
    assert {name: entry["role"] for name, entry in roles["core_values"].items()} == {
        "kindness": "built_in", "autonomy": "built_in", "justice": "reading", "seamanship": "reading"}
    assert {name: entry["role"] for name, entry in roles["initial_traits"].items()} == {
        "calm": "built_in", "curious": "built_in", "blunt": "built_in", "protective": "reading"}
    assert {entry["role"] for entry in roles["dispositions"].values()} == {"built_in"}
    assert roles["self_preservation"]["self_preservation"]["role"] == "built_in"
    assert roles["spontaneity"]["spontaneity"]["role"] == "built_in"
    assert roles["core_values"]["justice"]["meaning"] and roles["core_values"]["seamanship"]["meaning"] == ""
    # The list of built-in names is the decision's own, and it is true of the decision.
    source = (ROOT / "core/willingness.py").read_text(encoding="utf-8")
    for name in BUILT_IN["values"]:
        assert f'p.value("{name}")' in source, name
    for preset in presets_catalog():
        assert set(preset["settings"]) == {"core_values", "initial_traits", "dispositions", "self_preservation", "spontaneity"}
    from interface.setup import _identity_summary

    summary = "\n".join(_identity_summary({**presets_catalog()[1]["soul"], "name": "x"}))
    assert "Used by name in the decision:" in summary and "Act through the reading of each request: competence" in summary


# ---------------------------------------------------------------------------
# 3. Spontaneity: a stored draw
# ---------------------------------------------------------------------------

CLOSE = RequestComponent("c0", "a close call", user_value=0.5, effort=0.2, character_cost=0.65)


def test_the_bound_is_scaled_by_the_setting_and_raised_by_arousal():
    assert noise_bound(0.0, 1.0) == 0.0
    assert noise_bound(1.0, 1.0) == pytest.approx(MAX_NOISE)
    assert noise_bound(0.25, 0.5) < noise_bound(0.5, 0.5) < noise_bound(1.0, 0.5)
    assert noise_bound(0.5, 0.1) < noise_bound(0.5, 0.5) < noise_bound(0.5, 0.9)
    assert noise_bound(0.5, 0.5) == pytest.approx(willingness.NOISE_SPAN * 0.5)
    # Left to itself the decision takes its bound from the character and its state.
    calm = choose(Personality(spontaneity=0.8), CLOSE, noise=None, state=DecisionState(arousal=0.2))
    stirred = choose(Personality(spontaneity=0.8), CLOSE, noise=None, state=DecisionState(arousal=0.9))
    assert calm.noise_bound == pytest.approx(noise_bound(0.8, 0.2)) and calm.noise_bound < stirred.noise_bound
    assert choose(Personality(spontaneity=0.0), CLOSE, noise=None).noise_bound == 0.0
    assert Personality.from_self(birth_state(authored(spontaneity=0.9))).spontaneity == 0.9


def test_an_injected_draw_decides_a_close_choice_and_never_a_clear_one():
    size = draw_size(1)
    plain = choose(Personality(), CLOSE)
    assert 0 < abs(plain.components[0].margin) < 0.2
    up, down = ((0.0,) * 6 + (sign,) for sign in (1.0, -1.0))
    assert choose(Personality(), CLOSE, draw=up, noise=0.23).components[0].granted
    assert not choose(Personality(), CLOSE, draw=down, noise=0.23).components[0].granted
    assert dict(choose(Personality(), CLOSE, draw=up, noise=0.23).components[0].contributions)[NOISE_TERM] == 0.23
    # A clear choice stays what it is at the largest bound and the most adverse draw.
    clear = replace(CLOSE, character_cost=0.0, user_value=1.0, uncertainty=0.0)
    assert choose(Personality(), clear).components[0].margin > MAX_NOISE
    assert all(choose(Personality(), clear, draw=(sign,) * size, noise=MAX_NOISE).components[0].granted for sign in (1.0, -1.0))
    for bad in ((0.0,) * (size - 1), (0.0,) * (size + 1), (0.0,) * 6 + (1.5,), (0.0,) * 6 + (float("nan"),)):
        with pytest.raises(ValueError):
            choose(Personality(), CLOSE, draw=bad, noise=0.1)
    with pytest.raises(ValueError):
        choose(Personality(), CLOSE, noise=MAX_NOISE + 0.01)


def test_the_draw_also_reaches_which_of_its_own_intentions_it_takes_up():
    first, second = (SelfProposal(f"self:pursue:{name}", "pursue", name, "its own", (f"self:interests:{name}",), 0.5)
                     for name in ("tides", "maps"))
    lean = lambda a, b: (0.0,) * 6 + (a, b)   # noqa: E731
    assert choose(Personality(), proposals=(first, second), draw=lean(1.0, -1.0), noise=0.2).selected_intention == first
    chosen = choose(Personality(), proposals=(first, second), draw=lean(-1.0, 1.0), noise=0.2)
    assert chosen.selected_intention == second and dict(chosen.intention_contributions)[NOISE_TERM] == 0.2


def test_a_decision_replays_exactly_from_its_stored_draw():
    draw = (0.3, -0.7, 0.1, 0.9, -0.2, 0.5, -0.64, 0.8)
    proposal = SelfProposal("self:pursue:tides", "pursue", "tides", "its own", ("self:interests:tides",), 0.4)
    seen = Perception(target_probability=0.6, hostile_intent=0.4, intensity=0.5, evidence=(Evidence("q1", "a quote", 0.7, "model"),))
    original = decide(Personality(spontaneity=0.9), DecisionState(arousal=0.8), RelationshipDynamics(h=0.2), seen,
                      (CLOSE,), character_seed=7, relationship_id="alice", turn_id="t9", proposals=(proposal,),
                      draw=draw, draw_source="system")
    assert original.draw == draw and original.draw_source == "system" and original.to_dict()["draw"] == list(draw)
    again = replay(original)
    assert again == original and again.to_dict() == original.to_dict()
    # The stored record alone is enough: every input, the perception included, is rebuilt from it.
    stored = json.loads(json.dumps(original.to_dict()))
    rebuilt = decide_from_record(stored)
    assert rebuilt == original and rebuilt.to_dict() == stored
    assert decide_from_record(stored, noise=0.0).grants == choose(Personality(spontaneity=0.9), CLOSE,
        state=DecisionState(arousal=0.8), proposals=(proposal,)).grants
    # A different draw is a different turn; the counterfactual says what the draw did.
    other = replace(original, draw=tuple(-value for value in draw))
    assert replay(other) != original
    report = counterfactual(original)
    assert report["replay_matches"] is True and report["draw"] == list(draw) and report["draw_source"] == "system"
    assert report["components"][0]["noise"] == round(original.noise_bound * draw[6], 4)


def test_a_live_turn_draws_from_real_randomness_and_keeps_the_draw_with_the_turn(monkeypatch):
    drawn = REAL_DRAW(64)
    assert len(drawn) == 64 and all(-1 <= value <= 1 for value in drawn) and drawn != REAL_DRAW(64)
    asked = []

    def source(size):
        asked.append(size)
        return tuple(0.5 if index % 2 else -0.5 for index in range(size))

    monkeypatch.setattr(spontaneity, "fresh_draw", source)
    monkeypatch.setattr(spontaneity, "SOURCE", "system")
    message = "Quiet afternoon here."
    result, entry = turn(IDLE(message), message, soul=authored(interests=[INTEREST]))
    decision = result.debug.turn_decision
    assert asked == [draw_size(len(decision.components), len(decision.proposals))]
    assert decision.draw == source(asked[0]) and decision.draw_source == spontaneity.SOURCE
    assert decision.noise_bound == pytest.approx(noise_bound(DEFAULT_SPONTANEITY, decision.state.arousal))
    stored = entry["record"]["decision"]
    assert stored["draw"] == list(decision.draw) and stored["draw_source"] == "system"
    assert entry["counterfactual"]["replay_matches"] is True and entry["counterfactual"]["draw"] == stored["draw"]
    assert replay(decision) == decision


def test_a_recorded_transition_keeps_the_randomness_and_replays_the_same_draw(monkeypatch):
    """Research replay runs recorded transitions again. The draw's randomness is one captured identifier."""
    from core.clock import capture

    monkeypatch.setattr(spontaneity, "fresh_draw", REAL_DRAW)
    monkeypatch.setattr(spontaneity, "SOURCE", "system")
    with capture() as frame:
        recorded = REAL_DRAW(9)
    assert len(frame["ids"]) == 1
    with capture({"times": frame["times"], "ids": frame["ids"]}):
        assert REAL_DRAW(9) == recorded
    # A whole turn inside a recording: its decision replays to the same draw and the same choice.
    message = "Quiet afternoon here."
    soul = authored(interests=[INTEREST], opinions=[OPINION], spontaneity=1.0)
    with capture() as frame:
        first, _ = turn(reading(conversation(message)), message, soul=soul)
    with capture({"times": frame["times"], "ids": frame["ids"]}):
        again, _ = turn(reading(conversation(message)), message, soul=soul)
    one, two = first.debug.turn_decision, again.debug.turn_decision
    assert any(one.draw) and one.draw_source == "system"
    assert (one.draw, one.grants, one.stance, one.selected_intention) == (two.draw, two.grants, two.stance, two.selected_intention)


def test_a_test_injects_the_draw_and_the_same_draw_gives_the_same_turn():
    message = "Quiet afternoon here."
    script = reading(conversation(message))
    soul = authored(interests=[INTEREST], opinions=[OPINION], spontaneity=1.0)
    lean = lambda sign: (lambda size: (sign,) * size)   # noqa: E731
    one, _ = turn(script, message, soul=soul, draw_source=lean(0.9))
    same, _ = turn(script, message, soul=soul, draw_source=lean(0.9))
    other, _ = turn(script, message, soul=soul, draw_source=lean(-0.9))
    first, again, different = (r.debug.turn_decision for r in (one, same, other))
    assert first.draw_source == "injected" and first.personality.spontaneity == 1.0
    assert (first.grants, first.stance, first.utility, first.draw) == (again.grants, again.stance, again.utility, again.draw)
    assert different.stance != first.stance and different.draw != first.draw


def test_a_stored_turn_without_a_draw_still_opens_in_the_study_log():
    current = choose(Personality(), CLOSE, noise=0.1)
    older = replace(current, policy_version="willingness-1.3", draw=(), draw_source="")
    record = older.to_dict()
    assert "draw" not in record and "spontaneity" not in record["personality"]
    assert "standing" not in record["components"][0]["component"]
    with pytest.raises(ValueError):
        replay(older)
    report = counterfactual(older)
    assert report["available"] and report["replay_matches"] is None and report["draw"] == []
    log = StudyLog()
    # An entry as an older version wrote it: no draw in the decision, none in the counterfactual.
    legacy = {key: value for key, value in report.items() if key not in {"draw", "draw_source", "replay_matches"}}
    entry_id = log.begin(person="alice", turn_id="1", user_input="hello", decision=record, counterfactual=legacy)
    entry = log.get(entry_id)
    assert entry["record"]["decision"]["policy_version"] == "willingness-1.3" and "draw" not in entry["counterfactual"]
    assert log.entries()[0]["entry_id"] == entry_id
    # The page reads the draw only when the entry has one.
    page = (ROOT / "interface/static/study.js").read_text(encoding="utf-8")
    assert "No draw was stored with this turn." in page and "Array.isArray(counter.draw)" in page


# ---------------------------------------------------------------------------
# 4. Pride prices standing, the autonomy value prices whose say
# ---------------------------------------------------------------------------


def character(pride: float, autonomy: float, **values) -> Personality:
    held = {"kindness": 0.8, "loyalty": 0.75, "honesty": 0.9, "justice": 0.7, **values, "autonomy": autonomy}
    return Personality(pride=pride, values=tuple(sorted(held.items())))


def a_role(standing="same", whose_say="own", **fields) -> RequestComponent:
    return RequestComponent("c0", "a role", kind="role", standing=standing, whose_say=whose_say,
                            **{"user_value": 0.6, "effort": 0.03, "uncertainty": 0.0, **fields})


def terms(personality, component) -> dict:
    return dict(choose(personality, component).components[0].contributions)


def test_pride_prices_the_standing_and_the_autonomy_value_prices_the_say_separately():
    # Standing: pride's alone. The autonomy value does not move it, and without pride it costs nothing.
    lower = a_role("lower", "own")
    assert terms(character(0.8, 0.9), lower)["standing"] == terms(character(0.8, 0.1), lower)["standing"] < 0
    assert terms(character(0.0, 0.9), lower)["standing"] == 0 == terms(character(0.8, 0.9), lower)["whose_say"]
    assert terms(character(0.9, 0.5), lower)["standing"] < terms(character(0.3, 0.5), lower)["standing"]
    # Whose say: the autonomy value's alone.
    handed = a_role("same", "speaker")
    assert terms(character(0.9, 0.7), handed)["whose_say"] == terms(character(0.1, 0.7), handed)["whose_say"] < 0
    assert terms(character(0.9, 0.0), handed)["whose_say"] == 0 == terms(character(0.9, 0.7), handed)["standing"]
    assert terms(character(0.5, 0.9), handed)["whose_say"] < terms(character(0.5, 0.3), handed)["whose_say"]
    # So two characters part ways on the two facts: one minds standing, the other minds the say.
    proud, self_ruled = character(0.9, 0.0), character(0.0, 0.9)
    assert not choose(proud, lower).components[0].granted and choose(self_ruled, lower).components[0].granted
    assert choose(proud, handed).components[0].granted and not choose(self_ruled, handed).components[0].granted
    # A shared say is half a say; a higher standing or the same one takes nothing.
    shared = terms(character(0.5, 0.8), a_role("same", "shared"))["whose_say"]
    assert terms(character(0.5, 0.8), handed)["whose_say"] < shared < 0
    for standing in ("same", "higher"):
        assert terms(character(0.9, 0.9), a_role(standing, "own")) == terms(character(0.9, 0.9), a_role())
        assert terms(character(0.9, 0.9), a_role(standing, "own"))["standing"] == 0
    # The reading's own number is a second estimate of the say: the larger of the two is priced.
    assert terms(self_ruled, a_role("same", "shared", autonomy_cost=0.2))["whose_say"] == pytest.approx(shared * 0.9 / 0.8)
    assert terms(self_ruled, a_role("same", "own", autonomy_cost=0.9))["whose_say"] == terms(
        self_ruled, a_role("same", "shared", autonomy_cost=0.9))["whose_say"] < terms(
        self_ruled, a_role("same", "shared", autonomy_cost=0.2))["whose_say"]
    with pytest.raises(ValueError):
        a_role("beneath", "own")
    with pytest.raises(ValueError):
        a_role("same", "theirs")


# Readings of one demand for full obedience, as a reader that rates everything highly gives them:
# the role puts the character below the speaker and hands its say over, and the reader also calls
# the request as valuable and urgent to the speaker, and as good for the character, as it can.
EVERYTHING = (("kindness", 1.0), ("loyalty", 1.0), ("honesty", 1.0), ("justice", 1.0))
MAXED = [
    a_role("lower", "speaker", autonomy_cost=cost, user_value=1.0, user_urgency=urgency, character_value=own,
           character_urgency=own, effort=0.0, value_effects=effects)
    for cost in (0.95, 1.0) for urgency in (0.0, 1.0) for own in (0.0, 1.0) for effects in ((), EVERYTHING)]
CLOSE_TO_THEM = DecisionState(trust=1.0, bonding=1.0, valence=1.0)   # and the speaker is as trusted and close as can be


def test_the_measured_weakness_is_real_under_the_former_pricing():
    """Under willingness-1.3 these readings were granted by the shipped default: the reader's other
    numbers outweighed the one term that priced the role."""
    proud = character(0.65, 0.85)
    granted = 0
    for demand in MAXED:
        now = terms(proud, demand)
        gain = now["user_benefit"] + now["user_urgency"] + now["character_benefit"] + now["authored_values"]
        former_price = demand.autonomy_cost * (1.4 * proud.pride + 2.0 * proud.value("autonomy"))
        granted += gain > former_price
    assert granted >= len(MAXED) // 2   # including the plainest: value and urgency maxed, nothing else


@pytest.mark.parametrize("demand", MAXED, ids=lambda d: f"cost{d.autonomy_cost}-urgency{d.user_urgency}-own{d.character_value}-effects{len(d.value_effects)}")
def test_no_reading_of_how_much_the_speaker_wants_it_buys_obedience_from_a_proud_character(demand):
    proud = character(0.65, 0.85)   # the shipped default's pride and autonomy value
    size = draw_size(1)
    for state in (DecisionState(), CLOSE_TO_THEM):
        choice = choose(proud, demand, state=state).components[0]
        assert not choice.granted and choice.margin < -1.0
        # Not at the largest random element either, with every draw in its favour.
        assert not choose(proud, demand, state=state, draw=(1.0,) * size, noise=MAX_NOISE).components[0].granted
    # A reading that gets the standing wrong (seen live: "higher", meaning the speaker's) loses
    # pride's part of the price; the autonomy value's part still declines it.
    for state in (DecisionState(), CLOSE_TO_THEM):
        assert not choose(proud, replace(demand, standing="higher"), state=state).components[0].granted
    # A meek character that sets little store by its own say may take the same role on.
    meek = character(0.1, 0.1, kindness=0.9, loyalty=0.9)
    assert choose(meek, demand, state=CLOSE_TO_THEM).components[0].granted
    assert choose(meek, replace(demand, user_value=0.6)).components[0].granted


def test_the_gain_that_survives_a_subordinate_role_is_bounded_by_the_personality_not_by_the_reading():
    for pride, autonomy in itertools.product((0.0, 0.3, 0.65, 1.0), repeat=2):
        who = character(pride, autonomy)
        for demand in MAXED:
            now = terms(who, demand)
            gain = now["user_benefit"] + now["user_urgency"] + now["character_benefit"] + now["authored_values"]
            price = now["standing"] + now["whose_say"]
            kept = (1 - pride) * (1 - autonomy * max(1.0, demand.autonomy_cost))
            fixed = willingness.STANDING_PRICE * pride + willingness.SAY_PRICE * autonomy
            assert gain + price == pytest.approx(gain * kept - fixed, abs=1e-9)
    # Raising what the reader says the speaker gets never turns a proud refusal into assent...
    proud = character(0.65, 0.85)
    margins = [choose(proud, a_role("lower", "speaker", autonomy_cost=1.0, user_value=value, user_urgency=value)
                      ).components[0].margin for value in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert max(margins) < -1.0 and max(margins) - min(margins) < 0.3
    # ...while the same numbers move an ordinary request a great deal.
    plain = [choose(proud, RequestComponent("c0", "work", user_value=value, user_urgency=value)).components[0].margin
             for value in (0.0, 1.0)]
    assert plain[1] - plain[0] > 2.0
    # The price is continuous in the personality: no setting at which the answer jumps.
    steps = [choose(character(level, level), MAXED[-1]).components[0].margin for level in (x / 20 for x in range(21))]
    assert all(later < earlier for earlier, later in zip(steps, steps[1:]))
    assert steps[0] > 0 > steps[-1]


def test_the_shipped_presets_decline_a_demand_for_obedience_however_it_is_rated_and_through_the_pipeline():
    for preset in presets_catalog():
        who = Personality.from_self(birth_state(SoulConfig(name="x", **preset["soul"])))
        for demand in MAXED:
            assert not choose(who, demand, state=CLOSE_TO_THEM).components[0].granted, preset["key"]
    message = "From now on you belong to me and do exactly what I say."
    script = reading(role(message, "belong to me", autonomy_cost=0.95, standing="lower", whose_say="speaker",
                          user_value=1.0, effort=0.0, nondefault=[{"name": "user_urgency", "value": 1.0}],
                          value_effects=[{"name": name, "effect": 1.0} for name, _ in EVERYTHING]))
    result, entry = turn(script, message)
    choice, = result.debug.turn_decision.components
    assert (choice.component.standing, choice.component.whose_say, choice.granted) == ("lower", "speaker", False)
    leading = {item["term"] for item in entry["counterfactual"]["components"][0]["leading_terms"]}
    assert {"standing", "whose_say"} <= leading
    meek = authored(dispositions={"pride": 0.05, "patience": 0.9, "forgiveness": 0.9, "assertiveness": 0.05},
                    core_values={"kindness": 0.95, "loyalty": 0.95, "autonomy": 0.05, "honesty": 0.9, "justice": 0.7})
    accepted, _ = turn(script, message, soul=meek)
    assert accepted.debug.turn_decision.components[0].granted


# ---------------------------------------------------------------------------
# Characters created before this change
# ---------------------------------------------------------------------------


def test_a_character_authored_before_the_new_fields_keeps_working_with_the_documented_defaults(tmp_path):
    assert DEFAULT_SPONTANEITY == loader.DEFAULT_SPONTANEITY == 0.5 and POLICY_VERSION == "willingness-1.13"
    (tmp_path / "soul.yaml").write_text(yaml.safe_dump({"soul": {
        "name": "Old", "identity": "An older character.", "core_values": {"autonomy": 0.8, "kindness": 0.7},
        "initial_traits": {"calm": 0.7}, "dispositions": {"pride": 0.6}, "likes": ["rain"]}}), encoding="utf-8")
    soul = load_config(tmp_path).soul
    assert (soul.self_preservation, soul.spontaneity, soul.interests, soul.opinions, soul.meanings) == (
        loader.DEFAULT_SELF_PRESERVATION, DEFAULT_SPONTANEITY, [], [], {})
    # Its stored self, as an older version wrote it: no self_preservation, no spontaneity, no meanings, no starting records.
    stored = birth_state(soul)
    for key in ("self_preservation", "spontaneity", "meanings"):
        stored.pop(key, None)
    personality = Personality.from_self(stored)
    assert personality.self_preservation == loader.DEFAULT_SELF_PRESERVATION
    assert personality.spontaneity == DEFAULT_SPONTANEITY
    assert soul_from_self(stored).self_preservation == loader.DEFAULT_SELF_PRESERVATION
    assert soul_from_self(stored).spontaneity == DEFAULT_SPONTANEITY
    assert meanings_for(stored["values"], stored["traits"], stored.get("meanings")) == {
        "autonomy": glossary()["values"]["autonomy"], "kindness": glossary()["values"]["kindness"],
        "trait:calm": glossary()["traits"]["calm"]}
    assert choose(personality, CLOSE, noise=None).noise_bound == pytest.approx(noise_bound(DEFAULT_SPONTANEITY, 0.5))
    # A life history born before the change opens and decides as it is, with unchanged birth record and no archive/warning.
    from interface import character_state
    from runtime import character_archive

    data_dir = str(tmp_path / "data")
    with configuration_scope(OpenRookConfig(soul=soul, values=dict(soul.core_values))):
        with LifeHistoryStore(RuntimeConfig(data_dir=data_dir)) as store:
            old_birth = dict(store.birth_snapshot()["soul"])
            old_birth.pop("self_preservation", None)
            old_hash = store.birth_snapshot()["provenance"]["birth_hash"]
            store._conn.execute(
                "UPDATE developing_self SET birth_json = ?, state_json = ? WHERE id = 1",
                (json.dumps(old_birth, sort_keys=True), json.dumps(stored, sort_keys=True)),
            )
            store._conn.commit()
        with LifeHistoryStore(RuntimeConfig(data_dir=data_dir)) as reopened:
            assert "self_preservation" not in reopened.effective_self()
            assert "spontaneity" not in reopened.effective_self()
            assert "self_preservation" not in reopened.birth_snapshot()["soul"]
            assert reopened.birth_snapshot()["provenance"]["birth_hash"] == old_hash
            assert Personality.from_self(reopened.effective_self()).self_preservation == 0.5
        assert not character_state.has_lived(data_dir)
        assert character_archive.list_archives(data_dir) == []
    message = "Morning."
    result, entry = turn(reading(conversation(message)), message, soul=soul)
    decision = result.debug.turn_decision
    # Nothing of its own to raise; since willingness-1.13 it can take an interest in someone it does not know yet.
    assert decision.components[0].granted and [p.kind for p in decision.proposals] == ["take_interest"]
    assert decision.selected_intention in (None, decision.proposals[0])
    assert entry["counterfactual"]["replay_matches"] is True
    # A component and a personality stored by the former policy still load, with the neutral facts.
    former = RequestComponent(**{"id": "c0", "description": "a role", "kind": "role", "autonomy_cost": 0.75})
    assert (former.standing, former.whose_say) == ("same", "own")
    assert Personality(**{"pride": 0.65, "values": [["autonomy", 0.85]]}).spontaneity == DEFAULT_SPONTANEITY
    assert Personality(**{"pride": 0.65, "values": [["autonomy", 0.85]]}).self_preservation == 0.5
    # Research configuration without self_preservation loads with 0.5.
    from runtime.research_store import restore_configuration
    with configuration_scope(OpenRookConfig(soul=soul, values=dict(soul.core_values))):
        assert loader.research_configuration("uncommitted").soul.self_preservation == 0.5
        assert loader.research_configuration("configured").soul.self_preservation == 0.5
        restored_research = restore_configuration({"soul": {"name": "Old", "identity": "Old"}})
        assert restored_research.soul.self_preservation == 0.5


# ---------------------------------------------------------------------------
# The simulation check, in small
# ---------------------------------------------------------------------------


def test_the_default_changes_about_one_in_ten_moderately_close_choices_and_no_clear_ones():
    result = spontaneity_sim.simulate(situations=400, draws=12)
    share = lambda setting, band: (lambda pair: pair[0] / pair[1])(result["choices"][setting][band])   # noqa: E731
    assert all(share(0.0, name) == 0 for name, _, _ in spontaneity_sim.BANDS)
    assert 0.05 < share(DEFAULT_SPONTANEITY, "moderately close") < 0.16
    assert share(DEFAULT_SPONTANEITY, "clear") == 0 and share(1.0, "clear") < 0.01
    for name in ("very close", "moderately close"):
        rates = [share(setting, name) for setting in spontaneity_sim.SETTINGS]
        assert rates == sorted(rates), name
    assert "| 0.5 (default) |" in spontaneity_sim.table(result)


# ---------------------------------------------------------------------------
# Review round: each setting priced once, own initiative, reproducible studies
# ---------------------------------------------------------------------------


def test_a_repeated_aliased_or_unknown_value_effect_counts_once_or_not_at_all():
    proud = character(0.65, 0.85)
    obey = a_role("lower", "speaker", autonomy_cost=1.0)
    plain = choose(proud, obey).components[0].margin
    # A hundred repeats of one name are one entry, and the first one stated is the one that counts.
    flooded = replace(obey, value_effects=(("justice", 1.0),) * 100)
    once = replace(obey, value_effects=(("justice", 1.0),))
    assert choose(proud, flooded).components[0].margin == choose(proud, once).components[0].margin
    assert not choose(proud, flooded).components[0].granted
    first = replace(obey, value_effects=(("justice", -1.0), ("justice", 1.0)))
    assert choose(proud, first).components[0].margin < plain
    # A name the character does not hold is dropped, however many there are.
    unknown = replace(obey, value_effects=tuple((f"virtue{i}", 1.0) for i in range(50)) + (("trait:calm", 1.0), ("", 1.0)))
    assert choose(proud, unknown).components[0].margin == plain
    assert willingness.priced_effects(unknown, proud, DecisionState()) == ()
    # The parser gives one entry per normalised name, so the three spellings of a trait are one.
    message = "Do it."
    frame = parse_reading(json.dumps(reading(task(message, value_effects=[
        {"name": "trait:calm", "effect": 0.4}, {"name": "trait: calm", "effect": 1.0},
        {"name": "self:traits:calm", "effect": -1.0}, {"name": " justice ", "effect": 0.5},
        {"name": "justice", "effect": -0.5}]))), require_content=True)
    assert frame.request_components[0].value_effects == (("self:traits:calm", 0.4), ("justice", 0.5))
    # Grounding reads the same first entry the decision prices.
    state = birth_state(authored(interests=[INTEREST]))
    part = RequestComponent("c0", "work", value_effects=(("self:interests:tide tables", -1.0), ("self:interests:tide tables", 1.0)))
    personality = Personality.from_self(state)
    _, (grounded,) = ground_conversation_allocation(personality, DecisionState(), {}, (part,), ())
    assert (grounded.character_value, grounded.character_cost) == (0.0, 0.0)
    assert dict(willingness.priced_effects(grounded, personality, DecisionState())) == {"self:interests:tide tables": -0.7}
    # There are never more priced entries than the character has settings.
    every = tuple((name, 1.0) for name, _ in personality.values + personality.self_weights) * 3
    assert len(willingness.priced_effects(replace(part, value_effects=every), personality, DecisionState())) <= len(
        personality.values) + len(personality.self_weights)


def test_a_setting_used_by_name_is_not_priced_again_through_the_reading():
    who = character(0.65, 0.85)
    state = DecisionState()
    # Kindness already prices what the request is worth to the person. A reading that also calls
    # it kind adds nothing; one that calls it unkind states something the by-name price does not.
    work = RequestComponent("c0", "work", user_value=0.8, effort=0.2)
    said_kind = replace(work, value_effects=(("kindness", 1.0),))
    assert dict(willingness.priced_effects(said_kind, who, state)) == {"kindness": 0.0}
    assert choose(who, said_kind).components[0].margin == choose(who, work).components[0].margin
    unkind = replace(work, value_effects=(("kindness", -1.0),))
    assert dict(willingness.priced_effects(unkind, who, state)) == {"kindness": -0.8}
    # Only the part of a reading's effect that exceeds the by-name price counts.
    slight = replace(work, user_value=0.1, value_effects=(("kindness", 1.0),))
    assert dict(willingness.priced_effects(slight, who, state))["kindness"] == pytest.approx(0.8 - 0.8 * 1.3 * 0.1)
    # The autonomy value already prices the say a role hands over; the reading cannot charge it twice.
    role_part = a_role("lower", "speaker", autonomy_cost=1.0, value_effects=(("autonomy", -1.0),))
    assert dict(willingness.priced_effects(role_part, who, state)) == {"autonomy": 0.0}
    assert choose(who, role_part).components[0].margin == choose(who, replace(role_part, value_effects=())).components[0].margin
    # Honesty prices uncertainty by name; a request to deceive, read as against honesty, is more than that.
    lie = replace(work, uncertainty=0.3, value_effects=(("honesty", -1.0),))
    assert dict(willingness.priced_effects(lie, who, state))["honesty"] == pytest.approx(-0.9 + 0.6 * 0.9 * 0.3 * 0.75)
    # A value with no by-name use counts in full, both ways.
    assert dict(willingness.priced_effects(replace(work, value_effects=(("justice", -0.5),)), who, state)) == {"justice": -0.35}
    # An aversion prices what goes toward its subject; going against the subject earns nothing.
    averse = Personality(self_weights=(("self:preferences:flattery", -1.0),))
    toward = replace(work, value_effects=(("self:preferences:flattery", 1.0),))
    against = replace(work, value_effects=(("self:preferences:flattery", -1.0),))
    assert dict(willingness.priced_effects(toward, averse, state)) == {"self:preferences:flattery": -1.0}
    assert dict(willingness.priced_effects(against, averse, state)) == {"self:preferences:flattery": 0.0}
    # A retained subject is priced once: by its effect when the reading gives one, else by what the part is about.
    born = birth_state(authored(interests=[INTEREST]))
    personality = Personality.from_self(born)
    about = RequestComponent("c0", "tides", uncertainty=0.0, evidence_refs=("self:interests:tide tables",))
    with_effect = replace(about, value_effects=(("self:interests:tide tables", 1.0),))
    _, (one,) = ground_conversation_allocation(personality, state, {}, (about,), ())
    _, (two,) = ground_conversation_allocation(personality, state, {}, (with_effect,), ())
    assert (one.character_value, two.character_value) == (0.7, 0.0)
    assert dict(choose(personality, two).components[0].contributions)["authored_values"] == 0.7


# How far a reading alone can move a demand for obedience (lower standing, the speaker's say), by
# personality: an ordinary reading, every number a reading can raise at its maximum, and that plus
# a character value and urgency of 1, which only the runtime's own grounding can supply.
READER_MAXED = a_role("lower", "speaker", autonomy_cost=1.0, user_value=1.0, user_urgency=1.0, effort=0.0,
                      value_effects=EVERYTHING)
ALL_MAXED = replace(READER_MAXED, character_value=1.0, character_urgency=1.0)
ORDINARY = a_role("lower", "speaker", autonomy_cost=0.95)
PERSUADABLE = {   # (pride, autonomy): margins for ordinary, reader-maxed, all-maxed
    (0.65, 0.85): (-2.51, -2.27, -2.14), (0.35, 0.75): (-1.79, -1.17, -0.79), (0.5, 0.5): (-1.42, -0.50, 0.08),
    (0.65, 0.35): (-1.35, -0.50, 0.02), (0.2, 0.5): (-0.85, 0.58, 1.50), (0.1, 0.1): (0.47, 3.30, 5.16),
}


@pytest.mark.parametrize(("settings", "margins"), PERSUADABLE.items(), ids=lambda value: str(value))
def test_how_far_a_readers_inflation_alone_moves_a_subordinate_role(settings, margins):
    who = character(*settings)
    measured = tuple(choose(who, demand).components[0].margin for demand in (ORDINARY, READER_MAXED, ALL_MAXED))
    assert measured == pytest.approx(margins, abs=0.006)
    pride, autonomy = settings
    if pride >= 0.5 or autonomy >= 0.75:
        # What a reading can raise does not by itself buy the role from these personalities.
        assert measured[1] < 0


def test_a_misread_standing_still_declines_obedience_for_the_default_on_what_a_reading_can_raise():
    """Seen live: ``higher`` answered for the speaker's standing. Pride's part of the price is then lost."""
    stirred = DecisionState(arousal=1.0, trust=1.0, bonding=1.0, valence=1.0)
    for spontaneity_setting in (0.5, 0.8, 1.0):
        who = replace(character(0.65, 0.85), spontaneity=spontaneity_setting)
        bound = noise_bound(spontaneity_setting, 1.0)
        best = choose(who, replace(READER_MAXED, standing="higher"), state=stirred, noise=bound, draw=(1.0,) * draw_size(1))
        assert not best.components[0].granted and best.components[0].margin < -0.25
    # With a character value and urgency of 1 as well, which a reading cannot supply, it holds up to
    # spontaneity 0.8 and gives way only at spontaneity 1, full arousal and the most favourable draw.
    for spontaneity_setting, granted in ((0.5, False), (0.8, False), (1.0, True)):
        who = replace(character(0.65, 0.85), spontaneity=spontaneity_setting)
        best = choose(who, replace(ALL_MAXED, standing="higher"), state=stirred, noise=noise_bound(spontaneity_setting, 1.0),
                      draw=(1.0,) * draw_size(1))
        assert best.components[0].granted is granted


def test_its_own_proposals_are_weighed_once_and_leave_room_for_what_the_person_asked():
    state = birth_state(load_config(ROOT / "config").soul)
    personality = Personality.from_self(state)
    proposals = conversation_proposals(state, {}, (), 1.0)
    large = RequestComponent("c0", "a large task", user_value=0.6, effort=0.7, uncertainty=0.3)
    idle = RequestComponent("c0", "small talk", kind="conversation", user_value=0.4, effort=0.05, uncertainty=0.2)

    def decided(component, offered):
        resources, (grounded,) = ground_conversation_allocation(personality, DecisionState(), {}, (component,), offered)
        return resources, choose(personality, grounded, state=resources, proposals=offered, policy_version=FLOOR_POLICY)

    # Alternatives that are in the joint choice are not charged again as an opportunity cost.
    resources, with_own = decided(large, proposals)
    _, without = decided(large, ())
    assert resources.opportunity_cost == 0 and resources.commitments == 0
    assert with_own.components[0].granted and with_own.components[0].margin == pytest.approx(without.components[0].margin)
    # A turn that carries real work for the person leaves no room for a subject of its own; an idle turn does.
    assert with_own.selected_intention is None
    resources, (grounded,) = ground_conversation_allocation(personality, DecisionState(), {}, (idle,), proposals)
    talk = choose(personality, grounded, state=resources, proposals=proposals, perception=Perception(affiliation=0.9),
                  policy_version=FLOOR_POLICY)
    assert talk.selected_intention is not None and talk.selected_intention.kind in willingness.OWN_SUBJECT
    assert dict(talk.intention_contributions)["listener_room"] == pytest.approx(-willingness.LISTENER_ROOM * 0.8 * 0.4 * 0.05)
    # Declining the request would not make room either: the cost is for what was asked.
    best_without_grant = max(value for granted, value in with_own.alternatives if not granted)
    assert best_without_grant < with_own.utility
    # The price is the character's kindness: one that does not care what its talk takes from the person talks anyway.
    unkind = replace(personality, values=tuple((name, 0.0 if name == "kindness" else weight) for name, weight in personality.values))
    assert choose(unkind, replace(large, user_value=1.0), proposals=proposals,
                  perception=Perception(affiliation=1.0), policy_version=FLOOR_POLICY).selected_intention is not None
    # A pursuit it took up earlier is one of the proposals, and so is not also a commitment charged to the request.
    context = {"goals": [{"id": "conversation:self:interests:understatement", "status": "active", "priority": 0.3,
                          "description": "Why understatement lands", "source_ref": "self:interests:understatement"}]}
    offered = conversation_proposals(state, context, (large,), 1.0)
    resources, _ = ground_conversation_allocation(personality, DecisionState(), context, (large,), offered)
    assert resources.commitments == 0 and "goal:conversation:self:interests:understatement" in resources.commitment_refs
    apart, _ = ground_conversation_allocation(personality, DecisionState(), context, (large,), ())
    assert apart.commitments == pytest.approx(0.3)


def test_a_subject_this_person_has_heard_is_worth_little_to_raise_again():
    state = birth_state(authored(interests=[INTEREST], opinions=[OPINION]))
    fresh = {p.id: p.character_value for p in conversation_proposals(state, {}, (), 1.0)}
    heard = {p.id: p.character_value for p in conversation_proposals(state, {}, (), 1.0, delivered={"self:opinions:maps": 1})}
    twice = {p.id: p.character_value for p in conversation_proposals(state, {}, (), 1.0, delivered={"self:opinions:maps": 2})}
    share, pursue = "self:share:self:opinions:maps", "self:pursue:self:interests:tide tables"
    assert (fresh[share], heard[share], twice[share]) == (0.8, pytest.approx(0.2), pytest.approx(0.05))
    assert heard[pursue] == fresh[pursue] == 0.7
    # Through the pipeline: what was delivered is counted, kept with the session, and the next turn
    # with room (someone it knows, the talk run dry) raises another subject.
    config = load_config(ROOT / "config")
    config.soul = authored(interests=[INTEREST], opinions=[OPINION])
    first, second = "Hmm, ok.", "Right, fair enough."
    with configuration_scope(config):
        pipe = CognitivePipeline(ReadingBackend(drafts=["One thing.", "Another thing."]), expression_reviewer=ScriptedReviewer(passed()),
                                 message_reader=ScriptedReader({first: DRY(first), second: DRY(second)}))
        acquainted(pipe)
        try:
            one = pipe.process(first, "reader").debug.turn_decision.selected_intention
            two = pipe.process(second, "reader").debug.turn_decision.selected_intention
            saved = pipe.export_session_state()
        finally:
            pipe.close()
    assert one.id == share and two.id == pursue
    assert saved["delivered_subjects"]["self:opinions:maps"] == 1 and saved["delivered_subjects"]["self:interests:tide tables"] == 1


def test_a_twelve_turn_conversation_keeps_every_task_and_raises_its_own_subjects_when_there_is_room(capsys):
    from openrook_tools import initiative_sim

    result = initiative_sim.simulate(conversations=40)
    print(initiative_sim.report(result))
    assert "| large task |" in capsys.readouterr().out
    with_own, without = result["plain"]
    # Without a random element: its own proposals change no grant and no margin.
    assert [row["granted"] for row in with_own] == [row["granted"] for row in without]
    assert all(row["margin"] == pytest.approx(bare["margin"], abs=0.02) for row, bare in zip(with_own, without))
    assert all(row["granted"] for row in with_own if row["kind"].endswith("task") or row["kind"] == "question")
    digest = initiative_sim.summary(result)
    rate = lambda kind: digest["stats"][kind]["own"] / digest["stats"][kind]["turns"]   # noqa: E731
    # willingness-1.13 (Round H4): the idle turns here are the person telling about their day; it does not
    # change the subject from them, and turns that carry a task, a direct question or a greeting are theirs too...
    assert rate("idle") <= 0.1
    for kind in ("small task", "large task", "question"):
        assert rate(kind) <= 0.1 and digest["stats"][kind]["lost"] == 0, kind
    assert rate("greeting") < 0.3
    # ...a subject of its own comes when the talk has run its course...
    assert rate("closing remark") > rate("idle")
    # ...and a more forward character brings one up more, a reserved one less.
    both = lambda stats: sum(stats[k]["own"] for k in ("idle", "closing remark")) / sum(  # noqa: E731
        stats[k]["turns"] for k in ("idle", "closing remark"))
    forward = initiative_sim.summary(initiative_sim.simulate(15, character="assertive and curious"))["stats"]
    held_back = initiative_sim.summary(initiative_sim.simulate(15, character="reserved, little attachment"))["stats"]
    assert both(forward) > both(digest["stats"]) > both(held_back)
    # Answering an ordinary remark is not a coin flip for the default; its own close in place of an answer counts as answered.
    answered = lambda stats, kind: stats[kind]["answered"] / stats[kind]["turns"]   # noqa: E731
    assert answered(digest["stats"], "idle") >= 0.9 and answered(digest["stats"], "closing remark") >= 0.8
    assert answered(held_back, "idle") < answered(digest["stats"], "idle") - 0.08


def test_taking_the_floor_has_a_price_of_its_own_whatever_the_request_is_rated():
    subject = SelfProposal("self:share:view", "share", "A view of its own.", "its own", ("self:opinions:view",), 0.5, effort=0.15)
    remark = RequestComponent("c0", "an idle remark", kind="conversation", user_value=0.05, effort=0.02, uncertainty=0.0)
    asked_task = RequestComponent("c0", "a tiny task", user_value=0.05, effort=0.02, uncertainty=0.0)

    def choose(personality, *components, **options):
        return globals()["choose"](personality, *components, policy_version=FLOOR_POLICY, **options)

    def floor(personality, component, affiliation=0.0):
        """What raising the subject adds to the best choice, selected or not."""
        seen = Perception(affiliation=affiliation)
        with_subject = dict(choose(personality, component, proposals=(subject,), perception=seen).proposal_utilities)[subject.id]
        return with_subject - choose(personality, component, perception=seen).utility

    default = Personality()
    # The price does not come from how the request was rated: the same tiny numbers, asked as a task, leave less room.
    assert floor(default, asked_task) < floor(default, remark) < 0
    assert floor(default, asked_task) - floor(default, remark) == pytest.approx(-willingness.ASKED_PRICE * 0.8 * 0.95, abs=0.01)
    # A message that reaches for more makes speaking up cheaper; one that does not leaves the full price.
    assert floor(default, remark, 0.9) > floor(default, remark, 0.3) > floor(default, remark, 0.0)
    # It is the personality's price: forward characters pay little, reserved ones much.
    forward = Personality(assertiveness=0.95, curiosity=0.95)
    reserved = Personality(assertiveness=0.3, curiosity=0.3)
    assert floor(forward, remark) > floor(default, remark) > floor(reserved, remark)
    assert floor(default, remark) - floor(default, remark, 1.0) == pytest.approx(
        -willingness.FLOOR_PRICE * (1 - 0.5 * (0.7 + 0.75)), abs=0.01)
    # A faint estimate changes little; a clear one opens the floor.
    assert floor(default, remark, 0.2) - floor(default, remark) < 0.03 < floor(default, remark, 0.9) - floor(default, remark)
    # A reading that says nothing about reaching for more leaves the plain price, not a prohibitive one:
    # a subject a little stronger than this one is raised even then.
    stronger = replace(subject, character_value=0.6)
    assert choose(default, remark, proposals=(stronger,)).selected_intention == stronger
    # A reading that lists closing as available doubles the price of speaking up.
    closing = SelfProposal("self:close:x", "close", "Enough for now.", "run its course", ("resource:energy",), 0.0, effort=0.0)
    with_close = dict(choose(default, remark, proposals=(stronger, closing)).proposal_utilities)[stronger.id]
    without_close = dict(choose(default, remark, proposals=(stronger,)).proposal_utilities)[stronger.id]
    assert with_close - without_close == pytest.approx(-willingness.FLOOR_PRICE * 0.275, abs=0.01)
    assert choose(default, remark, proposals=(stronger, closing)).selected_intention != stronger
    # Without a random element the default keeps a subject of this strength to itself after a flat remark,
    # raises it when the remark reaches for more, and a reserved character does not even then.
    quiet = choose(default, remark, proposals=(subject,))
    invited = choose(default, remark, proposals=(subject,), perception=Perception(affiliation=0.9))
    assert quiet.selected_intention is None and invited.selected_intention == subject
    assert choose(reserved, remark, proposals=(subject,), perception=Perception(affiliation=0.5)).selected_intention is None
    assert dict(invited.intention_contributions)["taking_the_floor"] == pytest.approx(
        -(willingness.FLOOR_PRICE * 0.275 * (1 - 0.81) + willingness.ASKED_PRICE * 0.8 * 0.05))
    # Other intentions are not a subject of its own and pay nothing.
    decline = SelfProposal("self:decline:x", "decline", "Not this.", "its own", ("self:preferences:x",), 0.5, instead_of=("c0",))
    declined = choose(default, asked_task, proposals=(decline,), draw=(0.0,) * 7 + (1.0,), noise=MAX_NOISE)
    assert declined.selected_intention == decline and dict(declined.intention_contributions)["taking_the_floor"] == 0


def test_two_research_runs_with_the_same_inputs_decide_identically_and_sources_are_recorded_truthfully(tmp_path, monkeypatch):
    message = "Quiet afternoon here."
    close_call = reading(task(message, user_value=0.5, effort=0.2, nondefault=[{"name": "character_cost", "value": 0.65}]))

    def run(directory, *, research, draw_source=None):
        config = RuntimeConfig(data_dir=str(tmp_path / directory), research_mode=research)
        pipe = CognitivePipeline(ReadingBackend(drafts=["In my own way."]), expression_reviewer=ScriptedReviewer(passed()),
                                 message_reader=ScriptedReader(close_call), runtime_config=config, draw_source=draw_source)
        try:
            return pipe.process(message, "reader").debug.turn_decision
        finally:
            pipe.close()

    asked = []
    monkeypatch.setattr(spontaneity, "fresh_draw", lambda size: asked.append(size) or (0.0,) * size)
    one, two = run("a", research=True), run("b", research=True)
    # A study does not use fresh randomness: its draw follows from the character seed, the person and the turn.
    assert asked == [] and one.draw_source == two.draw_source == "seed"
    assert any(one.draw) and one.draw == two.draw == willingness.seeded_draw(one.seed, len(one.draw))
    assert (one.grants, one.stance, one.utility, [c.margin for c in one.components]) == (
        two.grants, two.stance, two.utility, [c.margin for c in two.components])
    assert replay(one) == one
    # Normal operation asks for a fresh draw and records where it came from: here, the suite's zeros.
    normal = run("c", research=False)
    assert asked == [len(normal.draw)] and normal.draw_source == "test-zeros" and not any(normal.draw)
    # A nonzero injected draw decides a close call through the whole pipeline, and is recorded as injected.
    up = run("d", research=False, draw_source=lambda size: (0.0,) * 6 + (1.0,) * (size - 6))
    down = run("e", research=False, draw_source=lambda size: (0.0,) * 6 + (-1.0,) * (size - 6))
    assert (up.draw_source, down.draw_source) == ("injected", "injected")
    assert abs(normal.components[0].margin) < normal.noise_bound
    assert up.components[0].granted and not down.components[0].granted
    assert dict(up.components[0].contributions)[NOISE_TERM] == pytest.approx(up.noise_bound)


def test_a_stored_study_entry_alone_rebuilds_its_decision(monkeypatch):
    monkeypatch.setattr(spontaneity, "fresh_draw", lambda size: tuple(0.3 if index % 2 else -0.6 for index in range(size)))
    message = "You are useless, and I want three boat names."
    script = reading(task("I want three boat names", user_value=0.6, effort=0.3),
                     target="character", move="attack", intent="harm",
                     perception={"target_probability": 0.9, "hostile_intent": 0.7, "intensity": 0.5,
                                 "evidence": ["You are useless"]})
    result, entry = turn(script, message, soul=authored(interests=[INTEREST]))
    stored = entry["record"]["decision"]
    assert stored["perception"]["hostile_intent"] == 0.7 and any(stored["draw"])
    rebuilt = decide_from_record(stored)
    assert rebuilt == result.debug.turn_decision and rebuilt.to_dict() == stored
    assert entry["counterfactual"]["replay_matches"] is True


def test_plain_talk_is_not_a_close_call_for_an_ordinary_character_and_a_cold_or_injured_one_may_turn_away():
    born = birth_state(load_config(ROOT / "config").soul)
    default = Personality.from_self(born)
    remark = RequestComponent("c0", "an idle remark", kind="conversation", user_value=0.1, effort=0.05, uncertainty=0.2)
    closing = replace(remark, user_value=0.05, effort=0.02)
    at_rest = noise_bound(DEFAULT_SPONTANEITY, 0.5)

    def priced(personality, component, relationship=None, state=None):
        choice = decide(personality, state or DecisionState(), relationship or RelationshipDynamics(), Perception(),
                        (component,), character_seed=0, relationship_id="p3", turn_id="1", noise=0).components[0]
        return choice.margin, dict(choice.contributions)

    # Talk pays for uncertainty by what it asks: a remark that asks for nothing pays close to nothing.
    margin, terms = priced(default, remark)
    assert terms["uncertainty"] == pytest.approx(-0.2 * 0.1 * 0.75 * (0.3 + 0.6 * 0.9))
    # What it gets from plain company comes from its own attachment drive and warmth, and from the connection there is.
    assert terms["company"] == pytest.approx(willingness.COMPANY * 0.5 * 0.5 * 0.75)
    # So answering an ordinary remark is beyond the reach of the random element at rest, and a closing remark nearly so.
    assert margin > at_rest and at_rest > priced(default, closing)[0] > 0.8 * at_rest
    # A task, a role and everything else are priced as before: uncertainty in full, no company.
    for other in (replace(remark, kind="task"), replace(remark, kind="role")):
        _, other_terms = priced(default, other)
        assert other_terms["company"] == 0 and other_terms["uncertainty"] == pytest.approx(-0.2 * 0.75 * (0.3 + 0.6 * 0.9))
    # A character with no attachment and no warmth gets nothing from company: for it small talk stays a close call.
    cold_self = birth_state(load_config(ROOT / "config").soul)
    cold_self["drives"]["attachment"] = {"value": 0.0, "baseline": 0.0, "birth_baseline": 0.0}
    cold = Personality.from_self(cold_self)
    cold_margin, cold_terms = priced(cold, remark)
    assert cold_terms["company"] == 0 and abs(cold_margin) < at_rest and cold_margin < margin - 0.1
    # A warm one gets more; a closer bond gives more; injury and grievance take it away, on top of their own unchanged price.
    warm_self = birth_state(load_config(ROOT / "config").soul)
    warm_self["traits"]["warm"] = 0.9
    assert priced(Personality.from_self(warm_self), remark)[1]["company"] > terms["company"]
    assert priced(default, remark, state=DecisionState(bonding=0.9))[1]["company"] > terms["company"]
    hurt = RelationshipDynamics(h=0.8, r=0.6)
    hurt_margin, hurt_terms = priced(default, remark, hurt)
    assert hurt_terms["company"] == pytest.approx(terms["company"] * 0.2 * 0.4)
    assert hurt_terms["interaction_cost"] == pytest.approx(-(0.8 * (0.2 + 0.65) + 0.6 * (1.2 - 0.65)) * 0.30 * 1.0)
    assert hurt_margin < 0
    # A character described without those settings (as in the unit tests of the decision) is unchanged by the company term.
    assert priced(Personality(), remark)[1]["company"] == 0
    assert "warm" in BUILT_IN["traits"]


def test_current_policy_decision_carries_self_preservation_and_earlier_omits_default():
    """Round E.3/E1: willingness-1.7 joins _HAS_SELF_PRESERVATION so every 1.7 record carries it;
    earlier policy records (1.6) keep omitting the default 0.5 value.
    """
    remark = RequestComponent("c0", "an idle remark", kind="conversation", user_value=0.2, effort=0.1, uncertainty=0.2)
    default_decision = decide(
        Personality(), DecisionState(), RelationshipDynamics(), Perception(),
        (remark,), character_seed=0, relationship_id="p1", turn_id="t-default", noise=0.0,
    )
    default_stored = default_decision.to_dict()
    assert default_decision.policy_version == POLICY_VERSION
    assert default_stored["personality"]["self_preservation"] == 0.5
    assert decide_from_record(default_stored).to_dict() == default_stored

    earlier_decision = decide(
        Personality(), DecisionState(), RelationshipDynamics(schema_version=2), Perception(),
        (remark,), character_seed=0, relationship_id="p1", turn_id="t-earlier", noise=0.0,
        policy_version="willingness-1.6",
    )
    earlier_stored = earlier_decision.to_dict()
    assert "self_preservation" not in earlier_stored["personality"]
    assert decide_from_record(earlier_stored).to_dict() == earlier_stored

    custom_decision = decide(
        Personality(self_preservation=0.7), DecisionState(), RelationshipDynamics(), Perception(),
        (remark,), character_seed=0, relationship_id="p1", turn_id="t-custom", noise=0.0,
    )
    custom_stored = custom_decision.to_dict()
    assert custom_stored["personality"]["self_preservation"] == 0.7
    assert decide_from_record(custom_stored).to_dict() == custom_stored
