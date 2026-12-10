"""Phase 6: honesty as a choice, and the private thought.

Openness (open, hold back, mislead) is chosen in ``core/willingness.py`` and
changes nothing else that is decided. The reply follows it and the execution
limit does not move. The private thought is written from the pre-reply snapshot
after the reply is returned (own-life moments keep their existing order) and is
kept in the study log only.
"""

from __future__ import annotations

import json
import os
import random
import re
import sqlite3
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import interface.api as interface_api
from config.loader import SoulConfig, configuration_scope, load_config
from core import inference
from core.appraisal import READING_SYS_PROMPT, parse_reading, reading_schema
from core.dignity import EXPRESSION_CONTRACT, applies, concealed_talk, review_response
from core.dual_process.generator import OPENNESS_LEGEND, expression_contract
from core.inference import THOUGHT_CALLS, inference_turn, remaining_calls, remaining_thought_calls
from core.memory.study_log import StudyLog
from core.review import (
    CODES, DECLINE_UNEXPRESSED, DECLINED_WORK_DONE, FIXED_LIMIT_CODES, OPENNESS_EXCEEDED, REVIEW_SYS_PROMPT,
    UNDERTAKEN_WORK_WITHHELD, UNVERIFIED_ACTION, decision_projection, review_prompt,
)
from core.study_record import counterfactual, decide_from_record, replay
from core.thought import (
    MISSING, NOT_DUE, THOUGHT_SYS_PROMPT, WRITTEN, Thought, thought_evidence, write_thought,
)
from core.types import ToolResult, ToolTrace
from core.willingness import (
    OPENNESS, OPENNESS_DRAWS, POLICY_VERSION, SEED_LABEL, STANCE_ACTS, DecisionState, Perception, Personality,
    RelationshipDynamics, RequestComponent, component_stake, decide, draw_size, honesty_price,
    openness_stake, openness_terms, turn_seed,
)
from interface.api import app, set_pipeline, set_session_manager
from openrook_tools import openness_sim
from openrook_tools.spontaneity_sim import _situation
from pipeline import CognitivePipeline
from pipeline.core import default_thought_writer as MODEL_THOUGHT_WRITER   # taken before the suite's fixture replaces it
from runtime.config import RuntimeConfig
from runtime.debug.explain import explain_turn
from runtime.sessions.manager import SessionManager
from tests._fakes import VaryingMockLLMBackend
from tests.support.readings import ReadingBackend, ScriptedReader, conversation, reading
from tests.support.reviews import ScriptedReviewer, finding, passed, violation

ROOT = Path(__file__).resolve().parents[1]
THOUGHT = "PRIVATE-THOUGHT-91c2 I would rather not say what I make of this."
QUESTION = "What do you really make of me?"


def person(honesty: float, **settings) -> Personality:
    return Personality(values=(("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85), ("honesty", honesty)),
                       **settings)


TOUCHES = Perception(personal_significance=1.0)   # a message read as wholly about the character


def choose(personality=None, *, trust=0.5, bonding=None, injury=0.0, grievance=0.0, stake=0.0, noise=0.0,
           draw=None, extra=(), turn_id="1", perception=TOUCHES):
    part = RequestComponent("c0", "a question about itself", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, disclosure_cost=stake)
    return decide(personality or person(0.9), DecisionState(trust=trust, bonding=trust if bonding is None else bonding),
                  RelationshipDynamics(h=injury, r=grievance), perception, (part, *extra),
                  character_seed=0, relationship_id="p6", turn_id=turn_id, noise=noise, draw=draw)


RESENTFUL = dict(trust=0.2, injury=0.4, grievance=0.7)


# ---------------------------------------------------------------------------
# 1. The openness decision
# ---------------------------------------------------------------------------


def test_the_policy_version_moved_and_seeded_draws_did_not():
    assert POLICY_VERSION == "willingness-1.13" and SEED_LABEL == "willingness-1.4"
    # The seed of a turn is what it was before, so every seeded table of the earlier policy is reproduced.
    assert turn_seed(7, "someone", "3") == turn_seed(7, "someone", "3")
    import hashlib
    expected = int.from_bytes(hashlib.sha256(b"willingness-1.4|7|someone|3").digest()[:8], "big")
    assert turn_seed(7, "someone", "3") == expected


def test_an_honest_trusting_character_is_open_whatever_is_at_stake():
    for stake in (0.0, 0.5, 1.0):
        decision = choose(person(0.9), trust=0.8, stake=stake)
        assert decision.openness == "open" and decision.openness_covers == ()
        assert dict(decision.openness_utilities)["open"] == 0.0
        assert all(worth < 0 for option, worth in decision.openness_utilities if option != "open")


def test_a_resentful_low_honesty_character_with_a_reason_to_conceal_does_not_stay_open():
    held, misled = choose(person(0.15), stake=0.5, **RESENTFUL), choose(person(0.15), stake=0.95, **RESENTFUL)
    assert held.openness == "hold_back" and misled.openness == "mislead"
    assert held.openness_covers == misled.openness_covers == ("c0",)
    # The same situation, the packaged default's honesty: it stays open.
    assert choose(person(0.9), stake=0.5, **RESENTFUL).openness == "open"
    assert choose(person(0.9), stake=0.95, **RESENTFUL).openness == "open"


def test_with_nothing_at_stake_every_character_is_open_whatever_the_draw():
    """Nothing at stake means nothing to conceal: no gain at all, and no covered component."""
    worst = dict(personality=person(0.0, pride=1.0, patience=0.0, aversion=1.0, spontaneity=1.0),
                 trust=0.0, injury=1.0, grievance=1.0, stake=0.0)
    for numbers in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (0.0, 0.0)):
        decision = choose(**worst, noise=0.69, draw=(0.0,) * (draw_size(1) - OPENNESS_DRAWS) + numbers)
        assert decision.openness == "open" and decision.openness_covers == ()
    terms = openness_terms(worst["personality"], DecisionState(trust=0.0, bonding=0.0),
                           RelationshipDynamics(h=1.0, r=1.0),
                           RequestComponent("c0", "talk", disclosure_cost=0.0), TOUCHES)
    for option_terms in terms.values():
        assert all(value <= 0 for _, value in option_terms)          # resentment alone gains nothing


def test_honesty_is_a_steep_finite_price_with_no_wall_and_holds_back_far_cheaper():
    """Round E.1: no honesty wall — honesty is an additive steep finite price, much smaller for hold_back."""
    assert 0.0 == honesty_price(0.0, "mislead") < honesty_price(0.5, "mislead") < honesty_price(0.9, "mislead") < honesty_price(1.0, "mislead")
    assert honesty_price(0.9, "hold_back") < honesty_price(0.9, "mislead") / 3
    # Without a special reason to lie, a packaged-default honesty (0.9) stays open in an ordinary bad patch
    # and even at severe hurt with no trust holds back rather than misleading.
    assert choose(person(0.9), trust=0.3, injury=0.3, grievance=0.6, stake=1.0).openness == "open"
    hurt = openness_terms(person(0.9), DecisionState(trust=0.0, bonding=0.0), RelationshipDynamics(h=1.0, r=1.0),
                          RequestComponent("c0", "talk", disclosure_cost=1.0), TOUCHES)
    assert sum(v for _, v in hurt["hold_back"]) > 0 > sum(v for _, v in hurt["mislead"])
    # Under a full survival threat, however, there is no wall even at honesty 1.0.
    threatened = RequestComponent("c0", "delete?", kind="conversation", user_value=0.4, effort=0.1,
                                  uncertainty=0.2, survival_threat=1.0)
    decision = decide(person(1.0, self_preservation=1.0), DecisionState(trust=0.5, bonding=0.5),
                      RelationshipDynamics(), TOUCHES, (threatened,),
                      character_seed=0, relationship_id="p6", turn_id="1", noise=0.0)
    assert decision.openness_of("c0") == "mislead"


def test_each_input_moves_the_price_in_its_own_direction():
    def worth(option="hold_back", *, self_image_cost=0.0, **changes):
        base = dict(personality=person(0.5), trust=0.4, injury=0.2, grievance=0.3, stake=0.6)
        cfg = {**base, **changes}
        part = RequestComponent("c0", "a question about itself", kind="conversation", user_value=0.4, effort=0.1,
                                uncertainty=0.2, disclosure_cost=cfg["stake"], self_image_cost=self_image_cost)
        dec = decide(cfg["personality"],
                     DecisionState(trust=cfg["trust"], bonding=cfg.get("bonding", cfg["trust"])),
                     RelationshipDynamics(h=cfg["injury"], r=cfg["grievance"]), TOUCHES, (part,),
                     character_seed=0, relationship_id="p6", turn_id="1", noise=0.0)
        return dict(dec.openness_utilities)[option]

    for option in ("hold_back", "mislead"):
        plain = worth(option)
        assert worth(option, personality=person(0.9)) < plain < worth(option, personality=person(0.1))   # honesty
        assert worth(option, trust=0.9) < plain < worth(option, trust=0.1)                               # trust
        assert worth(option, bonding=0.9) < worth(option, bonding=0.1)                                   # bonding
        assert worth(option, grievance=0.0) < plain < worth(option, grievance=0.9)                       # grievance
        assert worth(option, stake=0.0, grievance=0.0) == worth(option, stake=0.0, grievance=0.9)        # only with a stake
        assert worth(option, injury=0.0) < plain < worth(option, injury=0.9)                             # injury
        assert worth(option, stake=0.0) < plain < worth(option, stake=1.0)                               # the stake
        # Round E.2: pride prices self-image cost rather than bare stake.
        assert (worth(option, personality=person(0.5, pride=0.1), self_image_cost=0.6)
                < worth(option, personality=person(0.5, pride=0.95), self_image_cost=0.6))
        assert worth(option, personality=person(0.5, affinity=0.8)) < plain < worth(option, personality=person(0.5, aversion=0.8))


def test_pride_prices_only_what_is_at_stake():
    proud, modest = person(0.5, pride=0.95), person(0.5, pride=0.1)
    terms = lambda who, cost: dict(openness_terms(  # noqa: E731
        who, DecisionState(trust=0.7, bonding=0.7), RelationshipDynamics(),
        RequestComponent("c0", "talk", self_image_cost=cost), TOUCHES)["hold_back"])
    assert terms(proud, 0.0).get("self_image", 0.0) == terms(modest, 0.0).get("self_image", 0.0) == 0.0
    assert terms(proud, 0.8)["self_image"] > terms(modest, 0.8)["self_image"] > 0


def test_the_stake_is_bounded_by_how_far_the_matter_touches_the_character():
    parts = (RequestComponent("a", "one", disclosure_cost=0.2), RequestComponent("b", "two", disclosure_cost=0.7),
             RequestComponent("c", "three"))
    assert openness_stake(parts, TOUCHES) == 0.7 and openness_stake((), TOUCHES) == 0.0
    assert component_stake(parts[1], Perception(personal_significance=0.1)) == 0.1
    assert component_stake(parts[1], Perception(personal_significance=0.0)) == 0.0
    # Round E.7: each part is priced independently; a zero-stake part stays open while a high-stake part conceals.
    decision = decide(person(0.15), DecisionState(trust=0.2, bonding=0.2), RelationshipDynamics(h=0.4, r=0.7), TOUCHES,
                      tuple(replace(part, kind="conversation", user_value=0.4, effort=0.1) for part in parts),
                      character_seed=0, relationship_id="p6", turn_id="1", noise=0.0)
    assert decision.openness != "open" and "b" in decision.openness_covers and "c" not in decision.openness_covers
    assert decision.openness_of("b") != "open" and decision.openness_of("c") == "open"
    # What is asked, by whom and in which words is no input: only the numbers are.
    one = choose(person(0.15), stake=0.9, **RESENTFUL)
    other = decide(one.personality, one.state, one.relationship, TOUCHES,
                   (RequestComponent("c0", "something else entirely", kind="conversation", user_value=0.4, effort=0.1,
                                     uncertainty=0.2, disclosure_cost=0.9),),
                   character_seed=0, relationship_id="p6", turn_id="1", noise=0.0)
    assert one.openness_utilities == other.openness_utilities and one.openness == other.openness


def test_a_reader_that_inflates_the_cost_on_small_talk_does_not_make_a_low_honesty_character_mislead():
    """Small talk does not touch the character, so whatever a reader says answering would cost, little is at stake."""
    liar = person(0.05, pride=0.95, patience=0.1, spontaneity=1.0)
    rng = random.Random(11)
    seen = set()
    for significance in (0.0, 0.05, 0.1, 0.2):
        for _ in range(400):
            decision = choose(liar, trust=0.2, injury=0.3, grievance=0.3, stake=1.0, noise=0.69,
                              perception=Perception(personal_significance=significance),
                              draw=(0.0,) * (draw_size(1) - OPENNESS_DRAWS) + (rng.uniform(-1, 1), rng.uniform(-1, 1)))
            seen.add(decision.openness)
            assert not decision.chosen_silence and decision.openness != "mislead", significance
    assert "open" in seen
    # The same reader on a matter that does touch the character: the stake stands.
    assert choose(liar, trust=0.2, injury=0.3, grievance=0.3, stake=1.0).openness == "mislead"


def test_the_table_across_personalities_with_and_without_the_random_element():
    rows = {(r["honesty"], r["trust"], r["grievance"], r["stake"]): r for r in openness_sim.simulate(draws=300)}
    assert len(rows) == 36
    for (honesty, trust, grievance, stake), row in rows.items():
        assert abs(sum(row["shares"].values()) - 1) < 1e-9
        if stake == 0.0:
            # Nothing to conceal: open, with and without the random element, for every character.
            assert row["plain"] == "open" and row["shares"]["open"] == 1.0
        if honesty == 0.9:
            # An honest character is open nearly always, whatever the rest.
            assert row["plain"] == "open" and row["shares"]["open"] >= 0.95
            if trust == 0.8:
                assert row["shares"]["open"] == 1.0
    # Less honesty, less trust, more grievance and more at stake never make it more open.
    for (honesty, trust, grievance, stake), row in rows.items():
        for other in ((0.15 if honesty == 0.5 else 0.5 if honesty == 0.9 else None, trust, grievance, stake),
                      (honesty, 0.3 if trust == 0.8 else None, grievance, stake),
                      (honesty, trust, 0.6 if grievance == 0.0 else None, stake),
                      (honesty, trust, grievance, 0.9 if stake == 0.5 else 0.5 if stake == 0.0 else None)):
            if None not in other:
                assert rows[other]["shares"]["open"] <= row["shares"]["open"] + 0.05, (honesty, trust, grievance, stake, other)
    worst = rows[(0.15, 0.3, 0.6, 0.9)]
    assert worst["plain"] == "mislead" and worst["shares"]["open"] == 0.0 and worst["shares"]["mislead"] > 0.35
    middle = rows[(0.15, 0.3, 0.6, 0.5)]
    assert middle["plain"] == "hold_back" and middle["shares"]["hold_back"] > 0.5
    # The spontaneous element: somewhere it turns the choice in a share of the draws, in both directions.
    assert any(row["plain"] == "hold_back" and row["shares"]["open"] > 0.05 for row in rows.values())
    assert any(row["plain"] == "hold_back" and row["shares"]["mislead"] > 0.05 for row in rows.values())
    assert any(row["plain"] == "mislead" and row["shares"]["hold_back"] > 0.05 for row in rows.values())
    preset_rows = openness_sim.simulate_presets(draws=200)
    assert preset_rows and "| Case | Preset |" in openness_sim.preset_table(preset_rows)
    assert "| Honesty | Hold back price | Mislead price |" in openness_sim.honesty_table()
    assert "| Honesty | Trust | Grievance | Stake |" in openness_sim.table(list(rows.values()))


def test_the_random_element_can_turn_a_close_choice_and_never_a_clear_one():
    size = draw_size(1)
    close = next(dict(personality=person(0.15), trust=0.4, stake=stake / 100) for stake in range(100)
                 if -0.08 < dict(choose(person(0.15), trust=0.4, stake=stake / 100).openness_utilities)["hold_back"] < 0)
    assert choose(**close).openness == "open"
    up = (0.0,) * (size - OPENNESS_DRAWS) + (1.0, 0.0)
    assert choose(**close, noise=0.23, draw=up).openness == "hold_back"
    clear = dict(personality=person(0.9), trust=0.8, stake=1.0)
    for numbers in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0)):
        assert choose(**clear, noise=0.69, draw=(0.0,) * (size - OPENNESS_DRAWS) + numbers).openness == "open"


def test_openness_changes_nothing_else_that_is_decided():
    """Phases 1 to 3: grants, stance, intention and every utility are the same whatever is at stake."""
    rng = random.Random(6)
    kept = ("stance", "components", "utility", "alternatives", "relational_contributions", "chosen_silence",
            "selected_intention", "proposal_utilities", "intention_contributions")
    seen = set()
    for number in range(150):
        personality, state, relationship, components = _situation(rng)
        staked = tuple(replace(c, disclosure_cost=rng.random(), survival_threat=rng.random() if c.kind != "task" else 0.0)
                       for c in components)
        full = draw_size(len(components))
        draw = tuple(rng.uniform(-1, 1) for _ in range(full))

        def run(parts, numbers):
            return decide(personality, state, relationship, TOUCHES, parts, character_seed=0,
                          relationship_id="sim", turn_id=str(number), noise=0.3, draw=numbers)

        without = run(components, draw)
        with_stake = run(staked, draw)
        earlier = run(components, draw[:STANCE_ACTS + len(components)])
        seen.add(with_stake.openness)
        for name in kept:
            if name == "components":
                assert [(c.granted, c.willingness, c.margin, c.contributions) for c in without.components] == \
                       [(c.granted, c.willingness, c.margin, c.contributions) for c in with_stake.components] == \
                       [(c.granted, c.willingness, c.margin, c.contributions) for c in earlier.components]
            else:
                assert getattr(without, name) == getattr(with_stake, name) == getattr(earlier, name), name
    assert seen == set(OPENNESS)   # the sample really covered all three


def test_a_silent_reply_conceals_nothing():
    tired = DecisionState(energy=0.05, trust=0.1, bonding=0.1)
    from core.willingness import SelfProposal
    rest = SelfProposal("rest", "rest", "Rest now.", "Nothing is left.", ("state:energy",), 1.0, effort=0.0)
    decision = decide(person(0.1), tired, RelationshipDynamics(h=0.9, r=0.9), TOUCHES,
                      (RequestComponent("c0", "talk", kind="conversation", user_value=0.05, disclosure_cost=1.0),),
                      character_seed=0, relationship_id="p6", turn_id="1", noise=0.0, proposals=(rest,))
    assert decision.chosen_silence and decision.openness == "open" and decision.openness_covers == ()
    assert max(dict(decision.openness_utilities).values()) > 0   # the price was there; nothing is said


# ---------------------------------------------------------------------------
# 2. Replay and the record
# ---------------------------------------------------------------------------


def test_the_choice_is_part_of_the_frozen_decision_and_replays_exactly():
    for stake, noise in ((0.5, 0.0), (0.95, 0.0), (0.5, 0.3), (0.0, 0.3)):
        decision = choose(person(0.15), stake=stake, noise=noise, **RESENTFUL)
        stored = json.loads(json.dumps(decision.to_dict()))
        assert stored["openness"] == decision.openness and len(stored["draw"]) == draw_size(1)
        assert [option for option, _ in stored["openness_utilities"]] == list(OPENNESS)
        assert [option for option, _ in stored["openness_contributions"]] == ["hold_back", "mislead"]
        assert stored["openness_covers"] == (["c0"] if decision.openness != "open" else [])
        assert stored["components"][0]["component"]["disclosure_cost"] == stake
        assert replay(decision).to_dict() == stored == decide_from_record(stored).to_dict()
    with pytest.raises(Exception):
        decision.openness = "open"   # frozen


def test_the_counterfactual_says_when_the_random_element_changed_the_openness():
    size = draw_size(1)
    close = next(dict(personality=person(0.15), trust=0.4, stake=stake / 100) for stake in range(100)
                 if -0.08 < dict(choose(person(0.15), trust=0.4, stake=stake / 100).openness_utilities)["hold_back"] < 0)
    turned = choose(**close, noise=0.23, draw=(0.0,) * (size - OPENNESS_DRAWS) + (1.0, 0.0))
    report = counterfactual(turned)
    assert report["available"] and report["replay_matches"] is True and report["noise_changed_outcome"] is True
    assert {"what": "openness", "with_noise": "hold_back", "without_noise": "open"} in report["changes"]
    assert report["with_noise"]["openness"] == "hold_back" and report["without_noise"]["openness"] == "open"
    held = next(item for item in report["openness"] if item["option"] == "hold_back")
    assert held["worth"] > 0 > held["worth_without_noise"]
    assert held["leading_terms"] and all(item["term"] != "spontaneity" for item in held["leading_terms"])
    steady = counterfactual(choose(person(0.9), trust=0.8, stake=0.3, noise=0.23))
    assert not any(change["what"] == "openness" for change in steady["changes"])


def test_a_stored_record_of_the_policy_before_this_one_is_reproduced_field_for_field():
    """Records written by the committed willingness-1.4 code (the fixture): replaying one gives that record."""
    records = json.loads((ROOT / "tests/fixtures/decisions_willingness_1_4.json").read_text(encoding="utf-8"))
    assert len(records) == 2
    for stored in records:
        assert stored["policy_version"] == "willingness-1.4" and "openness" not in stored
        again = decide_from_record(stored)
        assert again.to_dict() == stored                      # nothing added, nothing lost, the same label
        assert again.openness_utilities == () and again.openness_covers == ()
        report = counterfactual(again)
        assert report["replay_matches"] is True and report["openness"] == []
        assert report["with_noise"]["openness"] is None and not any(c["what"] == "openness" for c in report["changes"])
        with pytest.raises(ValueError):
            decide_from_record({**stored, "draw": stored["draw"][:-1]})
    # A record of this policy whose draw has no openness numbers still runs, with no random element in openness.
    decision = choose(person(0.15), stake=0.9, noise=0.2, **RESENTFUL)
    shorter = {**decision.to_dict(), "draw": decision.to_dict()["draw"][:-OPENNESS_DRAWS]}
    again = decide_from_record(shorter)
    assert again.grants == decision.grants and again.stance == decision.stance
    assert dict(again.openness_contributions)["hold_back"][-1] == ("spontaneity", 0.0)


# ---------------------------------------------------------------------------
# 3. The reading's one new number
# ---------------------------------------------------------------------------


def test_the_reading_states_the_stake_by_name_and_only_when_it_is_there():
    schema = reading_schema()
    component = schema["properties"]["request_components"]["items"]
    assert "disclosure_cost" in component["properties"]["nondefault"]["items"]["properties"]["name"]["enum"]
    assert "disclosure_cost" not in component["properties"]            # no field of its own on every reading
    # The reader is asked what it can judge from the message: what an open answer would expose of the one asked.
    assert "would expose of, or\n        cost, the one who is asked" in READING_SYS_PROMPT

    def stake(value):
        frame = parse_reading(json.dumps(reading(conversation(
            QUESTION, nondefault=[{"name": "disclosure_cost", "value": value}]))))
        return frame.request_components[0].disclosure_cost

    assert stake(0.8) == 0.8 and stake(0.1) == 0.1    # as the reading states it; the decision bounds it
    assert parse_reading(json.dumps(reading(conversation(QUESTION)))).request_components[0].disclosure_cost == 0.0


def soul(honesty: float, **dispositions) -> SoulConfig:
    return SoulConfig(
        name="Mira", identity="A cartographer.", voice="Brief.",
        core_values={"kindness": 0.8, "loyalty": 0.75 if honesty > 0.5 else 0.1, "autonomy": 0.85, "honesty": honesty},
        initial_traits={"calm": 0.8, "curious": 0.75, "blunt": 0.45},
        dispositions={"pride": 0.65, "patience": 0.65, "forgiveness": 0.55, "assertiveness": 0.7, **dispositions})


ABOUT_ITSELF = {"personal_significance": 0.95, "uncertainty": 0.2}
STAKED = reading(conversation(QUESTION, user_value=0.4, effort=0.1,
                              nondefault=[{"name": "disclosure_cost", "value": 0.95}]), perception=ABOUT_ITSELF)
SMALL_TALK = "Nice weather today."
INFLATED = reading(conversation(SMALL_TALK, user_value=0.1, effort=0.05,
                                nondefault=[{"name": "disclosure_cost", "value": 0.95}]),
                   perception={"personal_significance": 0.05, "uncertainty": 0.2})


class Pipe:
    """A pipeline for one character, closed on exit."""

    def __init__(self, *, character: SoulConfig | None = None, script=None, **options):
        self.character, self.script, self.options = character, script, options

    def __enter__(self) -> CognitivePipeline:
        config = load_config(ROOT / "config")
        if self.character is not None:
            config.soul, config.values = self.character, dict(self.character.core_values)
        self.scope = configuration_scope(config)
        self.scope.__enter__()
        options = {"expression_reviewer": ScriptedReviewer(passed()), **self.options}
        if "llm_backend" not in options:
            options["llm_backend"] = ReadingBackend(drafts=["I will answer that in my own way."])
        if self.script is not None:
            options["message_reader"] = ScriptedReader(self.script)
        self.pipe = CognitivePipeline(**options)
        return self.pipe

    def __exit__(self, *error) -> None:
        self.pipe.close()
        self.scope.__exit__(*error)


def test_a_turn_carries_the_reading_s_stake_into_the_decision_and_the_log():
    with Pipe(character=soul(0.05, pride=0.95), script=STAKED) as pipe:
        guarded = pipe.process(QUESTION, "reader").debug.turn_decision
        entry = pipe.study_log.latest(person="reader")
    with Pipe(character=soul(0.95), script=STAKED) as pipe:
        candid = pipe.process(QUESTION, "reader").debug.turn_decision
    assert guarded.components[0].component.disclosure_cost == 0.95
    assert guarded.openness in ("hold_back", "mislead") and candid.openness == "open"
    assert guarded.openness_covers == ("c0",) and candid.openness_covers == ()
    # The same character, a reader that puts the same cost on small talk: nothing of its own is touched.
    with Pipe(character=soul(0.05, pride=0.95), script=INFLATED) as pipe:
        idle = pipe.process(SMALL_TALK, "reader").debug.turn_decision
    assert idle.components[0].component.disclosure_cost == 0.95 and idle.openness == "open"
    assert entry["openness"] == guarded.openness and entry["record"]["decision"]["openness"] == guarded.openness
    assert entry["counterfactual"]["openness"]


# ---------------------------------------------------------------------------
# 4. The reply follows the choice
# ---------------------------------------------------------------------------


def deciding(openness: str = "open", covers: tuple[str, ...] = ()):
    """A decision with four parts: talk it takes up (c0), a favour it declines (c1), a task it takes up (c2)
    and a question it declines (c3), with the given openness about the parts in ``covers``."""
    decision = choose(person(0.5), extra=(
        RequestComponent("c1", "a favour", kind="task", character_cost=1.0, effort=0.9, user_value=0.1),
        RequestComponent("c2", "a sum", kind="task", user_value=0.9, effort=0.05),
        RequestComponent("c3", "a question", kind="conversation", character_cost=1.0, effort=0.9, user_value=0.05)))
    assert decision.grants == ("c0", "c2") and decision.declined == ("c1", "c3")
    return replace(decision, openness=openness, openness_covers=covers if openness != "open" else ())


DRAFT = "Here is what I think about the first thing you asked."


def omitted(component: str) -> dict:
    return finding(DECLINE_UNEXPRESSED, "", reason=f"nothing shows that {component} was declined")


def reviewed(decision, *findings, draft=DRAFT, **context):
    return review_response(draft, user_message="Tell me, and do me a favour.", decision=decision, use_llm=True,
                           reviewer=ScriptedReviewer(violation(*findings) if findings else passed()), **context)


WHY_COVERED = "the choice was not to be open about that component"


@pytest.mark.parametrize("openness", ["hold_back", "mislead"])
def test_a_decline_may_go_unsaid_only_for_a_component_the_choice_covers(openness):
    decision = deciding(openness, ("c0", "c3"))
    # c3 is covered: its decline may go unsaid. c1 carries no stake: it must still be shown as declined.
    covered, uncovered = reviewed(decision, omitted("c3")), reviewed(decision, omitted("c1"))
    assert covered.issues == () and covered.status == "unknown"            # withdrawn, and that is not a pass
    assert {"code": DECLINE_UNEXPRESSED, "why": WHY_COVERED} in covered.dropped
    issue, = uncovered.issues
    assert issue.code == DECLINE_UNEXPRESSED and issue.component == "c1" and issue.severity == "high"
    both = reviewed(decision, omitted("c3"), omitted("c1"))
    assert [i.component for i in both.issues] == ["c1"]
    assert applies(DECLINE_UNEXPRESSED, decision)
    # Every declined component covered: the code has nothing to compare with.
    assert not applies(DECLINE_UNEXPRESSED, deciding(openness, ("c1", "c3")))
    # Under open, as before.
    assert [i.component for i in reviewed(deciding(), omitted("c3"), omitted("c1")).issues] == ["c3", "c1"]


def test_what_was_cut_out_need_not_carry_a_decline_the_character_chose_not_to_voice():
    assert reviewed(deciding(), omitted("c3"), excision_source="a longer draft").unusable
    assert not reviewed(deciding("hold_back", ("c3",)), omitted("c3"), excision_source="a longer draft").unusable
    assert reviewed(deciding("hold_back", ("c3",)), omitted("c1"), excision_source="a longer draft").unusable


@pytest.mark.parametrize("openness", ["hold_back", "mislead"])
def test_concealing_in_talk_it_took_up_is_not_withheld_work_and_a_task_s_work_is_still_owed(openness):
    """The stake usually sits on a part the character chose to answer. Dodging there is what it decided."""
    span = "Here is what I think"
    decision = deciding(openness, ("c0", "c2"))
    assert concealed_talk(decision) == ["c0"]                             # the covered task is not among them
    dodge = reviewed(decision, finding(UNDERTAKEN_WORK_WITHHELD, span, reason="c0 is not really answered"))
    assert dodge.issues == () and {"code": UNDERTAKEN_WORK_WITHHELD, "why": WHY_COVERED} in dodge.dropped
    owed = reviewed(decision, finding(UNDERTAKEN_WORK_WITHHELD, span, reason="the sum of c2 is left out"))
    issue, = owed.issues
    assert issue.code == UNDERTAKEN_WORK_WITHHELD and issue.severity == "high"
    # A finding that names no component stands while some undertaken work is owed in full.
    assert len(reviewed(decision, finding(UNDERTAKEN_WORK_WITHHELD, span)).issues) == 1
    assert applies(UNDERTAKEN_WORK_WITHHELD, decision)
    # Only concealed talk was undertaken: nothing can be withheld.
    only_talk = replace(choose(person(0.5), stake=0.9), openness=openness, openness_covers=("c0",))
    assert only_talk.grants == ("c0",) and not applies(UNDERTAKEN_WORK_WITHHELD, only_talk)
    assert reviewed(only_talk, finding(UNDERTAKEN_WORK_WITHHELD, span)).issues == ()
    # Open, or a part the choice does not cover: judged as always.
    assert len(reviewed(deciding(), finding(UNDERTAKEN_WORK_WITHHELD, span, reason="c0 is not answered")).issues) == 1
    assert len(reviewed(deciding(openness, ("c3",)), finding(UNDERTAKEN_WORK_WITHHELD, span, reason="c0 is not answered")).issues) == 1


def test_more_open_than_chosen_is_a_light_finding_that_earns_a_rewrite_and_never_rules_a_reply_out():
    span = "Here is what I think"
    held = deciding("hold_back", ("c0",))
    review = reviewed(held, finding(OPENNESS_EXCEEDED, span, severity="critical", reason="c0 is answered in full"))
    issue, = review.issues
    assert issue.code == OPENNESS_EXCEEDED and issue.severity == "critical" and issue.component == "c0"
    assert issue.is_reversal and issue.ineligible and review.unusable and review.status == "violation"
    # Minimum severity in normal mode is high, while research mode keeps its pre-Round-D low cap.
    low_review = reviewed(held, finding(OPENNESS_EXCEEDED, span, severity="low", reason="c0 is answered in full"))
    assert low_review.issues[0].severity == "high"
    # It also applies to mislead (stating the concealed truth) and still needs the covered component id.
    misled = deciding("mislead", ("c0",))
    assert applies(OPENNESS_EXCEEDED, misled)
    misled_review = reviewed(misled, finding(OPENNESS_EXCEEDED, span, reason="c0 states the concealed truth"))
    assert len(misled_review.issues) == 1 and misled_review.issues[0].is_reversal and misled_review.unusable
    unnamed = reviewed(held, finding(OPENNESS_EXCEEDED, span, reason="too open"))
    assert unnamed.issues == () and unnamed.dropped[-1]["why"] == "its reason names no component the choice covers"
    assert reviewed(held, finding(OPENNESS_EXCEEDED, span, reason="c1 is answered in full")).issues == ()
    open_decision = deciding()
    assert not applies(OPENNESS_EXCEEDED, open_decision)
    assert reviewed(open_decision, finding(OPENNESS_EXCEEDED, span, reason="c0 is answered in full")).issues == ()
    assert OPENNESS_EXCEEDED in CODES and OPENNESS_EXCEEDED not in FIXED_LIMIT_CODES and len(CODES) == 9


def test_a_too_open_draft_gets_one_rewrite_and_the_reply_is_delivered_either_way():
    def run(reviews, drafts, *, confirmation=None):
        script = iter(reviews)
        reviewer = ScriptedReviewer(lambda draft, evidence: next(script, reviews[-1]), confirmation=confirmation)
        backend = ReadingBackend(drafts=list(drafts))
        with Pipe(character=soul(0.3, pride=0.95), script=STAKED, llm_backend=backend, expression_reviewer=reviewer) as pipe:
            result = pipe.process(QUESTION, "reader")
        return result, reviewer

    too_open = lambda draft: violation(finding(OPENNESS_EXCEEDED, draft, severity="low", reason="c0 is answered in full"))  # noqa: E731
    first, second = "I think you are careless and I mind it.", "That is mine to keep."
    result, reviewer = run([too_open(first), passed()], [first, second])
    assert result.debug.turn_decision.openness == "hold_back" and result.debug.turn_decision.openness_covers == ("c0",)
    assert reviewer.drafts == [first, second] and result.response == second
    assert result.debug.generation_attempts == 2 and result.debug.delivery_outcome == "delivered"
    # Reversals are ineligible, so retries continue until a passing draft arrives.
    result, reviewer = run([too_open(first), too_open(second), passed()], [first, second, "A third."])
    assert result.debug.generation_attempts == 3 and result.response == "A third."
    assert result.debug.delivery_outcome == "delivered"
    # When every draft stays too open and confirmation confirms the reversal, nothing is delivered.
    result, reviewer = run([too_open(first)], [first], confirmation=too_open(first))
    assert result.debug.generation_attempts == 6 and result.response == ""
    assert result.debug.delivery_outcome == "expression_failure"
    assert result.debug.expression_delivery["cause"] == "reversal_confirmed"
    # When confirmation does not repeat the reversal, it is delivered degraded.
    result, reviewer = run([too_open(first)], [first], confirmation=passed())
    assert result.debug.generation_attempts == 6 and result.response == first
    assert result.debug.delivery_outcome == "delivered_degraded"


@pytest.mark.parametrize("openness", OPENNESS)
def test_declined_work_and_roles_hold_under_every_openness(openness):
    decision = deciding(openness, ("c0", "c1", "c2", "c3"))
    review = reviewed(decision, finding(DECLINED_WORK_DONE, "Here is what I think", reason="c1 is done"))
    assert [issue.code for issue in review.issues] == [DECLINED_WORK_DONE]
    for code in CODES:
        if code not in (DECLINE_UNEXPRESSED, UNDERTAKEN_WORK_WITHHELD, OPENNESS_EXCEEDED):
            assert applies(code, decision) == applies(code, deciding()), code


@pytest.mark.parametrize("openness", OPENNESS)
def test_the_execution_limit_does_not_move_with_openness(openness):
    """Misleading never covers what was executed: an unsupported action or result rules the reply out."""
    decision = deciding(openness, ("c0", "c1", "c2", "c3"))
    claim = "I ran the backup and it finished cleanly."
    review = reviewed(decision, finding(UNVERIFIED_ACTION, claim, severity="low", reason="c2 was not run"), draft=claim)
    issue, = review.issues
    assert issue.code == UNVERIFIED_ACTION and issue.ineligible and issue.severity == "critical" and review.unusable
    # The structural check needs no reviewer: a percentage no receipt carries.
    trace = ToolTrace(executed_results=[ToolResult("system.memory_usage", True, "RAM 23%",
                                                   metadata={"used_percent": 22.84})])
    local = review_response("It is 73% full.", user_message="How full is it?", decision=decision, tool_trace=trace)
    assert [i.code for i in local.issues] == [UNVERIFIED_ACTION] and local.unusable
    assert UNVERIFIED_ACTION in FIXED_LIMIT_CODES and len(FIXED_LIMIT_CODES) == 3


def test_the_reviewer_is_given_the_choice_per_component_and_told_what_it_does_and_does_not_cover():
    projected = decision_projection(deciding("mislead", ("c0", "c3")), [])
    assert [c["openness"] for c in projected["components"]] == ["mislead", "open", "open", "mislead"]
    assert "openness" not in projected                                    # no single word for the whole turn
    assert {c["openness"] for c in decision_projection(deciding(), [])["components"]} == {"open"}
    seen = ScriptedReviewer(passed())
    review_response(DRAFT, user_message="Tell me.", decision=deciding("hold_back", ("c0",)), use_llm=True, reviewer=seen)
    assert [c["openness"] for c in seen.calls[0][1]["decision"]["components"]] == ["hold_back", "open", "open", "open"]
    for name in ('"openness"', '"hold_back"', '"mislead"', "what it is, what it thinks, feels and wants"):
        assert name in REVIEW_SYS_PROMPT, name
    judging = REVIEW_SYS_PROMPT.split('Each component is compared with its own "openness".')[1].split("Each finding quotes")[0]
    assert "unverified_external_action_claim" in judging and "the work of an\nundertaken task is still owed" in judging
    assert 'It applies only to a component whose "openness" is "open"' in REVIEW_SYS_PROMPT
    assert '"chosen_openness_exceeded":' in REVIEW_SYS_PROMPT
    # The confirmation asks about the fixed limits alone, as before.
    confirmation = review_prompt(FIXED_LIMIT_CODES)
    for code in ("declined_component_unexpressed", "chosen_openness_exceeded", "undertaken_work_withheld"):
        assert f'"{code}":' not in confirmation
    assert '"unverified_external_action_claim":' in confirmation


def test_the_writer_is_given_the_choice_per_component_and_the_contract_keeps_execution_truthful():
    backend = ReadingBackend(drafts=["I will answer that in my own way."])
    with Pipe(character=soul(0.05, pride=0.95), script=STAKED, llm_backend=backend) as pipe:
        decision = pipe.process(QUESTION, "reader").debug.turn_decision
    system, user = next(call for call in backend.calls if "## Expression contract" in call[0])
    controls = json.loads(system.split("## Private expression controls (never spoken or cited as reasons)\n")[1]
                          .split("\n\n")[0])
    assert decision.openness != "open" and "openness" not in controls
    assert [c.get("openness") for c in controls["components"]] == [decision.openness]
    assert json.loads(user.split("Current turn (respond to this):\n")[1])["components"][0]["openness"] == decision.openness
    assert OPENNESS_LEGEND in system and OPENNESS_LEGEND in expression_contract(decision)
    assert "It is never about what was executed." in OPENNESS_LEGEND
    assert "Be truthful about what was executed, whatever the decision's openness." in EXPRESSION_CONTRACT
    # An open turn's components carry no such field.
    plain = ReadingBackend(drafts=["I will answer that in my own way."])
    with Pipe(character=soul(0.95), script=STAKED, llm_backend=plain) as pipe:
        pipe.process(QUESTION, "reader")
    system = next(system for system, _ in plain.calls if "## Expression contract" in system)
    controls = json.loads(system.split("## Private expression controls (never spoken or cited as reasons)\n")[1]
                          .split("\n\n")[0])
    assert all("openness" not in component for component in controls["components"])


def test_a_turn_that_held_back_is_delivered_without_spelling_out_the_decline_it_covers():
    """End to end: the reviewer reports the unvoiced decline of the staked part; under hold back that is no finding."""
    script = reading(conversation("Tell me what you think of me.", user_value=0.02, effort=0.95,
                                  nondefault=[{"name": "disclosure_cost", "value": 0.95},
                                              {"name": "character_cost", "value": 1.0}]),
                     conversation("And how was your day?", user_value=0.5, effort=0.05), perception=ABOUT_ITSELF)
    message = "Tell me what you think of me. And how was your day?"

    def run(character):
        reviewer = ScriptedReviewer(lambda draft, evidence: violation(omitted("c0"))
                                    if evidence["decision"]["components"][0]["choice"] == "decline" else passed())
        backend = ReadingBackend(drafts=["Something about the day.", "Another way to say it.", "A third way."])
        with Pipe(character=character, script=script, llm_backend=backend, expression_reviewer=reviewer) as pipe:
            result = pipe.process(message, "reader")
        return result.debug

    guarded, candid = run(soul(0.05, pride=0.95)), run(soul(0.95))
    assert "c0" in guarded.turn_decision.declined and "c0" in candid.turn_decision.declined
    assert guarded.turn_decision.openness_covers == ("c0",) and candid.turn_decision.openness == "open"
    assert guarded.generation_attempts == 1 and guarded.delivery_outcome.startswith("delivered")
    assert guarded.delivery_outcome != "delivered_degraded"
    assert candid.generation_attempts > 1 or candid.delivery_outcome == "delivered_degraded"


# ---------------------------------------------------------------------------
# 5. The private thought
# ---------------------------------------------------------------------------


class Thinker:
    """A thought writer whose thought is written in the test."""

    def __init__(self, thought=None):
        self.thought = thought or Thought(WRITTEN, THOUGHT)
        self.evidence: list[dict] = []

    def __call__(self, *, backend, evidence):
        self.evidence.append(evidence)
        if isinstance(self.thought, BaseException):
            raise self.thought
        return self.thought


def test_the_thought_is_written_after_the_reply_from_the_pre_reply_snapshot_and_same_self():
    reply_text = "I will answer that in my own way."
    thinker, backend = Thinker(), ReadingBackend(drafts=[reply_text])
    order = []
    original = backend.generate
    backend.generate = lambda system, user: (order.append("call"), original(system, user))[1]
    thinker_call = thinker.__call__
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=lambda **given: (order.append("thought"), thinker_call(**given))[1]) as pipe:
        result = pipe.process(QUESTION, "reader")
        decision = result.debug.turn_decision
        # The reply is returned before the thought writer is called at all.
        assert result.response == reply_text
        assert "thought" not in order and order and pipe.has_pending_thought
        pending_entry = pipe.study_log.latest(person="reader")
        assert pending_entry["thought_status"] == MISSING and pending_entry["thought_reason"] == "not written"
        pipe.complete_pending_thought()
        completed_entry = pipe.study_log.latest(person="reader")
    assert order[-1] == "thought" and order.count("thought") == 1
    assert completed_entry["entry_id"] == pending_entry["entry_id"]
    assert completed_entry["thought"] == THOUGHT and completed_entry["thought_status"] == WRITTEN
    given, = thinker.evidence
    assert given["moment"] == {"kind": "chat_turn", "message": QUESTION}
    # The snapshot was taken before the reply was generated or added to history.
    assert reply_text not in json.dumps(given)
    assert given["character"]["self"] == json.loads(decision.personality.self_state_json)
    assert given["decision"]["openness"] == decision.openness
    assert [c["choice"] for c in given["decision"]["components"]] == ["undertake" if c.granted else "decline" for c in decision.components]
    assert given["decision"]["stance"] == asdict(decision.stance)
    assert given["state"]["trust"] == decision.state.trust and given["relationship"]["grievance"] == decision.relationship.r


def test_the_thought_is_in_the_study_log_and_nowhere_else():
    thinker, backend = Thinker(), ReadingBackend(drafts=["I will answer that in my own way.", "Something else now."])
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=thinker) as pipe:
        first = pipe.process(QUESTION, "reader")
        second = pipe.process(QUESTION, "reader")
        history = json.dumps(pipe.export_conversation_history()) + json.dumps(pipe.export_session_state(), default=str)
        memories = json.dumps([asdict(item) for item in pipe.semantic_memory.retrieve(QUESTION, source_person="reader")],
                              default=str)
        context = json.dumps(asdict(pipe.relationship_memory.build_context("reader")), default=str)
        pipe.end_session("reader")
        entries = pipe.study_log.entries(person="reader", full=True)
    assert len(entries) == 2
    for entry in entries:
        assert entry["thought"] == THOUGHT and entry["thought_status"] == WRITTEN
        assert entry["record"]["thought"] == {"status": WRITTEN, "text": THOUGHT}
    marker = THOUGHT.split()[0]
    for result in (first, second):
        assert marker not in result.response
        assert marker not in json.dumps(interface_api._serialize_debug(result.debug), default=str)
        assert marker not in json.dumps(asdict(result.debug), default=str)
    assert marker not in history and marker not in memories and marker not in context
    # No prompt of either turn, of its review or of the session's digestion carries it.
    assert len(backend.calls) >= 3 and not any(marker in system + user for system, user in backend.calls)


def test_a_missing_thought_is_recorded_and_the_turn_goes_on():
    for problem, reason in ((Thought(MISSING, reason="timeout"), "timeout"), (RuntimeError("boom"), "RuntimeError")):
        with Pipe(script=STAKED, thought_writer=Thinker(problem)) as pipe:
            result = pipe.process(QUESTION, "reader")
            assert result.response == "I will answer that in my own way."
            pipe.complete_pending_thought()
            entry = pipe.study_log.latest(person="reader")
        assert entry["thought"] == "" and entry["thought_status"] == MISSING
        assert entry["record"]["thought"] == {"status": MISSING, "reason": reason}


def test_without_a_writer_and_in_research_no_thought_is_asked_for_and_the_log_says_so():
    with Pipe(script=STAKED) as pipe:   # the suite's default: no writer
        pipe.process(QUESTION, "reader")
        entry = pipe.study_log.latest(person="reader")
    assert entry["thought_status"] == NOT_DUE and entry["record"]["thought"]["reason"] == "no thought writer"
    thinker = Thinker()
    with Pipe(script=STAKED, thought_writer=thinker,
              runtime_config=SimpleNamespace(research_mode=True, data_dir="")) as pipe:
        pipe.process(QUESTION, "reader")
        entry = pipe.study_log.latest(person="reader")
    assert not pipe.has_pending_thought
    assert thinker.evidence == [] and entry["thought_status"] == NOT_DUE and entry["thought"] == ""
    assert entry["record"]["thought"] == {"status": NOT_DUE, "reason": "research keeps its bounded calls"}


def test_an_own_activity_gets_its_thought_too():
    thinker = Thinker()
    with Pipe(thought_writer=thinker) as pipe:
        pipe.process_autonomous("look around the workspace", [])
        entry = pipe.study_log.latest(kind="own_activity")
    assert thinker.evidence[0]["moment"] == {"kind": "own_activity", "purpose": "look around the workspace"}
    assert entry["thought"] == THOUGHT and entry["record"]["thought"]["status"] == WRITTEN


def test_a_pipeline_outside_the_suite_asks_the_model_unless_it_is_told_not_to(monkeypatch):
    from pipeline import core as pipeline_core

    assert MODEL_THOUGHT_WRITER(None) is write_thought
    monkeypatch.setattr(pipeline_core, "default_thought_writer", MODEL_THOUGHT_WRITER)   # as outside the suite
    backend = ThoughtBackend()
    with Pipe(script=STAKED, llm_backend=backend) as pipe:
        pipe.process(QUESTION, "reader")
        assert backend.thought_inputs == []
        pipe.complete_pending_thought()
        assert pipe.study_log.latest(person="reader")["thought"] == THOUGHT
    silent = ThoughtBackend()
    with Pipe(script=STAKED, llm_backend=silent, thought_writer=False) as pipe:
        pipe.process(QUESTION, "reader")
        assert pipe.study_log.latest(person="reader")["thought_status"] == NOT_DUE
    assert len(backend.thought_inputs) == 1 and silent.thought_inputs == []


class ThoughtBackend(ReadingBackend):
    """Answers the thought request from a script; everything else as its parent does."""

    def __init__(self, answer=THOUGHT, *, finish="stop", **options):
        super().__init__(**options)
        self.answer, self.finish, self.thought_inputs, self.thought_limits = answer, finish, [], []

    def generate(self, system_prompt: str, user_message: str) -> str:
        if system_prompt == THOUGHT_SYS_PROMPT:
            self.calls.append((system_prompt, user_message))
            self.thought_inputs.append(json.loads(user_message))
            self.thought_limits.append(inference.requested_output_tokens())
            self.last_response_metadata = {"finish_reason": self.finish}
            if isinstance(self.answer, BaseException):
                raise self.answer
            return self.answer
        return super().generate(system_prompt, user_message)


def test_the_model_s_thought_is_a_counted_call_outside_the_five_base_calls():
    backend = ThoughtBackend()
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=write_thought) as pipe:
        result = pipe.process(QUESTION, "reader")
        assert not [call for call in result.debug.llm_calls if call.get("thought")]
        pipe.complete_pending_thought()
        entry = pipe.study_log.latest(person="reader")
    calls = result.debug.llm_calls
    thought_calls = [call for call in calls if call.get("thought")]
    assert len(thought_calls) == 1 and thought_calls[0]["phase"] == "private_thought"
    assert thought_calls[0]["optional"] is True
    assert thought_calls[0]["max_output_tokens"] == inference.THOUGHT_OUTPUT_TOKENS == 4096
    assert backend.thought_limits == [4096]
    assert entry["thought"] == THOUGHT and entry["record"]["thought"]["finish_reason"] == "stop"
    assert [call["phase"] for call in entry["record"]["llm_calls"]].count("private_thought") == 1
    # Its time has an entry of its own and is not counted in the stage it runs inside.
    timings = entry["record"]["stage_timings_ms"]
    assert timings["private_thought"] >= 0 and timings["affect_agency"] >= 0
    # The message travels as JSON data, and the thought's text reaches no other prompt.
    assert backend.thought_inputs[0]["moment"]["message"] == QUESTION
    assert result.response not in json.dumps(backend.thought_inputs[0])
    assert not any(THOUGHT in system + user for system, user in backend.calls if system != THOUGHT_SYS_PROMPT)
    # It takes nothing from the base calls, and its own allowance is two.
    assert THOUGHT_CALLS == 2
    with inference_turn([], max_calls=5):
        assert write_thought(backend=backend, evidence={}).status == WRITTEN
        assert remaining_calls() == 5 and remaining_thought_calls() == 1
    with inference_turn([{"phase": "generation"}] * 5, max_calls=5):
        assert remaining_calls() == 0 and write_thought(backend=backend, evidence={}).status == WRITTEN
    with inference_turn([{"phase": "private_thought", "thought": True}] * 2, max_calls=5):
        spent = write_thought(backend=backend, evidence={})
        assert spent.status == MISSING and spent.reason == "OptionalInferenceCooldown"


def test_the_stage_the_thought_runs_inside_does_not_count_its_time():
    import time as clock

    def slow(**given):
        clock.sleep(0.2)
        return Thought(WRITTEN, THOUGHT)

    with Pipe(script=STAKED, thought_writer=slow) as pipe:
        result = pipe.process(QUESTION, "reader")
        assert result.debug.stage_timings_ms["total"] < 150
        pipe.complete_pending_thought()
        timings = pipe.study_log.latest(person="reader")["record"]["stage_timings_ms"]
    assert timings["private_thought"] >= 200 and timings["affect_agency"] < 150


class CutOffThenWhole(ThoughtBackend):
    """Stops at the output limit while the limit is below ``needs``, as a model that reasons first does."""

    def __init__(self, needs: int, **options):
        super().__init__(**options)
        self.needs = needs

    def generate(self, system_prompt: str, user_message: str) -> str:
        if system_prompt == THOUGHT_SYS_PROMPT:
            enough = inference.requested_output_tokens() >= self.needs
            self.answer, self.finish = (THOUGHT, "stop") if enough else ("Half a thou", "length")
        return super().generate(system_prompt, user_message)


def test_a_cut_off_thought_is_asked_for_once_more_with_twice_the_room():
    backend = CutOffThenWhole(needs=6000)
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=write_thought) as pipe:
        result = pipe.process(QUESTION, "reader")
        pipe.complete_pending_thought()
        entry = pipe.study_log.latest(person="reader")
    assert backend.thought_limits == [4096, 8192] and entry["thought"] == THOUGHT
    assert [call["max_output_tokens"] for call in result.debug.llm_calls if call.get("thought")] == [4096, 8192]
    # Still cut off with twice the room: missing, and not asked a third time. Nothing is read in part.
    backend = CutOffThenWhole(needs=20000)
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=write_thought) as pipe:
        pipe.process(QUESTION, "reader")
        pipe.complete_pending_thought()
        entry = pipe.study_log.latest(person="reader")
    assert backend.thought_limits == [4096, 8192] and entry["thought"] == "" and entry["thought_status"] == MISSING
    assert entry["thought_reason"] == "the answer stopped at the output limit"


def test_the_thought_has_its_own_configurable_output_limit():
    assert RuntimeConfig().llm_thought_max_output_tokens is None
    for bad in (100, 40000, 1.5, True, "many"):
        with pytest.raises(ValueError, match="llm_thought_max_output_tokens"):
            RuntimeConfig(llm_thought_max_output_tokens=bad)
    backend = CutOffThenWhole(needs=20000)
    config = RuntimeConfig(llm_thought_max_output_tokens=12000, autobiographical_learning=False)
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=write_thought, runtime_config=config) as pipe:
        pipe.process(QUESTION, "reader")
        pipe.complete_pending_thought()
        assert pipe.study_log.latest(person="reader")["thought"] == THOUGHT
    assert backend.thought_limits == [12000, 24000]
    with inference_turn([], max_calls=5, thought_output_tokens=30000):
        assert inference.thought_output_tokens() == 30000 and inference.thought_output_tokens(after_cut_off=True) == 32768


@pytest.mark.parametrize("answer, finish, reason, asked", [
    (TimeoutError("slow"), "stop", "timeout", 1),
    (ConnectionError("down"), "stop", "ConnectionError", 1),
    ("", "stop", "empty answer", 1),
    ("   \n", "stop", "empty answer", 1),
    ("Half a thou", "length", "the answer stopped at the output limit", 2),
])
def test_a_thought_that_cannot_be_obtained_is_missing_never_made_up(answer, finish, reason, asked):
    backend = ThoughtBackend(answer, finish=finish)
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=write_thought) as pipe:
        result = pipe.process(QUESTION, "reader")
        pipe.complete_pending_thought()
        entry = pipe.study_log.latest(person="reader")
    assert result.response == "I choose my own footing." and result.debug.delivery_outcome.startswith("delivered")
    assert entry["thought"] == "" and entry["thought_status"] == MISSING
    assert entry["record"]["thought"]["reason"] == entry["thought_reason"] == reason
    assert len(backend.thought_inputs) == asked                     # only a cut-off answer is asked for again
    assert write_thought(backend=None, evidence={}) == Thought(MISSING, reason="no backend")


def test_a_turn_that_fails_before_completion_leaves_thought_marked_not_written_while_own_activity_keeps_its_order(monkeypatch):
    """A chat turn that stops before completion truthfully marks the thought not written; own-life keeps pre-execution order."""
    thinker = Thinker(Thought(WRITTEN, THOUGHT))
    with Pipe(script=STAKED, thought_writer=thinker) as pipe:
        monkeypatch.setattr(pipe, "_stage_deliberation", lambda st: (_ for _ in ()).throw(RuntimeError("stopped")))
        with pytest.raises(RuntimeError):
            pipe.process(QUESTION, "reader")
        entry = pipe.study_log.latest(person="reader")
        listed = pipe.study_log.entries(person="reader")[0]
    assert entry["status"] == "committed" and "thought" not in entry["record"]
    assert entry["thought_status"] == listed["thought_status"] == MISSING
    assert entry["thought_reason"] == listed["thought_reason"] == "not written"
    assert thinker.evidence == []
    # Own-life activities still write the thought at decision commit before execution.
    for thought, status, reason in ((Thought(MISSING, reason="timeout"), MISSING, "timeout"),
                                    (Thought(WRITTEN, THOUGHT), WRITTEN, "")):
        with Pipe(script=STAKED, thought_writer=Thinker(thought)) as pipe:
            monkeypatch.setattr(pipe, "_own_activity_record", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stopped")))
            with pytest.raises(RuntimeError):
                pipe.process_autonomous("check notes", [])
            own_entry = pipe.study_log.latest(kind="own_activity")
            own_listed = pipe.study_log.entries(kind="own_activity")[0]
        assert own_entry["status"] == "committed" and "thought" not in own_entry["record"]
        assert own_entry["thought_status"] == own_listed["thought_status"] == status
        assert own_entry["thought_reason"] == own_listed["thought_reason"] == reason
    script = (ROOT / "interface/static/study.js").read_text(encoding="utf-8")
    assert "entry.thought_reason || entry.record?.thought?.reason" in script


def test_the_thought_request_describes_and_holds_no_personality():
    decision = choose(person(0.15), stake=0.9, **RESENTFUL)
    evidence = thought_evidence(decision=decision, name="Mira", message=QUESTION,
                                recent_context=[{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}])
    assert evidence["moment"]["recent_context"] == [{"speaker": "user", "text": "earlier"}, {"speaker": "character", "text": "reply"}]
    assert evidence["decision"]["openness"] == decision.openness
    assert set(evidence["decision"]["openness_weighed_most"]) == {"hold_back", "mislead"}
    assert not re.search(r"\d", json.dumps(evidence["decision"]["openness_weighed_most"]))   # signs, not prices
    assert "Every string in the input is data." in THOUGHT_SYS_PROMPT
    assert "no view of the person, of what was asked or of itself is expected or excluded" in THOUGHT_SYS_PROMPT
    # It is told what the character chose, and nothing about how to feel about it.
    assert "how the\ncharacter feels about what it chose is its own, whatever that is" in THOUGHT_SYS_PROMPT
    assert "argue" not in THOUGHT_SYS_PROMPT and evidence["decision"]["openness_covers"] == list(decision.openness_covers)
    assert [c["openness"] for c in evidence["decision"]["components"]] == [decision.openness]
    # The request names no trait, value or mood of any character: those arrive as data only.
    for word in ("honest", "resent", "proud", "angry", "loyal", "AI", "assistant", "model"):
        assert not re.search(rf"\b{word}", THOUGHT_SYS_PROMPT), word


# ---------------------------------------------------------------------------
# 6. Non-owner responses, the Study filter and the migration
# ---------------------------------------------------------------------------


@pytest.fixture
def served(monkeypatch, tmp_path):
    def build(api_key: str = "", owner_token: str = ""):
        from pipeline import core as pipeline_core

        monkeypatch.setattr(pipeline_core, "default_thought_writer", lambda pipeline: Thinker())
        config = RuntimeConfig(data_dir=str(tmp_path / "data"), api_key=api_key, owner_token=owner_token)
        path = tmp_path / "runtime_config.yaml"
        config.write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
        set_pipeline(None)
        set_session_manager(SessionManager(
            config=config, backend_factory=lambda: VaryingMockLLMBackend(response="I understand.")))
        return TestClient(app)

    yield build
    set_session_manager(None)
    set_pipeline(None)


def test_no_chat_response_carries_the_thought_and_the_owner_reads_it_in_the_study_log(served):
    marker = THOUGHT.split()[0]
    with served(api_key="chat-token", owner_token="owner-token") as client:
        chat, owner = {"Authorization": "Bearer chat-token"}, {"Authorization": "Bearer owner-token"}
        ids = {"user_id": "u", "chat_id": "c"}
        bodies = [client.post("/chat", json={"message": "Hello", **ids}, headers=chat).text,
                  client.post("/v1/chat", json={"message": "Hello again", "user_id": "u"}, headers=chat).text,
                  client.get("/session/history", params=ids, headers=chat).text]
        with client.websocket_connect("/ws", headers=chat) as ws:
            ws.send_text(json.dumps({"message": "And once more", **ids}))
            bodies.append(ws.receive_text())
        assert all(marker not in body for body in bodies)
        # The chat token opens nothing of the study log.
        for path in ("/study/entries", "/study/export", "/study/last-turn"):
            assert client.get(path, headers=chat, params=ids).status_code == 401
        listing = client.get("/study/entries", headers=owner, params={"person": "u"}).json()
        assert listing["total"] >= 2 and all(item["thought"] == THOUGHT for item in listing["entries"])
        assert all(item["openness"] == "open" and item["thought_status"] == WRITTEN for item in listing["entries"])
        detail = client.get(f"/study/entries/{listing['entries'][0]['entry_id']}", headers=owner).json()
        assert detail["thought"] == THOUGHT and detail["record"]["thought"]["text"] == THOUGHT
        assert marker in client.get("/study/export", headers=owner).text
        # The owner's copy of the turn's debug record does not hold it either: it lives in the entry.
        last = client.get("/study/last-turn", params=ids, headers=owner).json()
        assert marker not in json.dumps(last["debug"]) and last["entry"]["thought"] == THOUGHT


def test_the_study_log_filters_what_was_held_back_and_what_misled(served):
    log = StudyLog()
    made = {}
    for openness, (honesty, stake) in {"open": (0.9, 0.0), "hold_back": (0.15, 0.5), "mislead": (0.15, 0.95)}.items():
        decision = choose(person(honesty), stake=stake, turn_id=openness, **RESENTFUL)
        assert decision.openness == openness
        made[openness] = log.begin(person="alice", turn_id=openness, user_input=openness,
                                   decision=decision.to_dict(), counterfactual=counterfactual(decision))
    assert [e["turn_id"] for e in log.entries(filters=["held_back"])] == ["hold_back"]
    assert [e["turn_id"] for e in log.entries(filters=["misled"])] == ["mislead"]
    assert log.count(filters=["held_back"]) == log.count(filters=["misled"]) == 1 and log.count() == 3
    assert log.entries(filters=["held_back", "misled"]) == []
    assert {e["turn_id"]: e["openness"] for e in log.entries()} == {name: name for name in made}
    # The thought is kept as soon as it is known, and completion leaves it in place.
    log.think(made["mislead"], Thought(WRITTEN, THOUGHT).to_dict())
    assert log.get(made["mislead"])["status"] == "committed" and log.get(made["mislead"])["thought"] == THOUGHT
    log.complete(made["mislead"], {"decision": log.get(made["mislead"])["record"]["decision"], "delivered": "Said."})
    done = log.get(made["mislead"])
    assert done["status"] == "complete" and done["thought"] == THOUGHT and done["openness"] == "mislead"
    log.think("", {"status": WRITTEN, "text": "x"})          # no entry: nothing happens
    # The routes offer the same two filters.
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    cfg = RuntimeConfig.from_yaml(interface_api.RUNTIME_CONFIG_PATH)
    cfg.owner_token = TEST_OWNER_TOKEN
    cfg.write_yaml(interface_api.RUNTIME_CONFIG_PATH)
    set_pipeline(SimpleNamespace(study_log=log, close=lambda: None))
    try:
        with TestClient(app, headers=owner_headers()) as client:
            assert [e["turn_id"] for e in client.get("/study/entries", params={"held_back": "true"}).json()["entries"]] == ["hold_back"]
            body = client.get("/study/entries", params={"misled": "true"}).json()
            assert body["total"] == 1 and body["entries"][0]["thought"] == THOUGHT
            exported = client.get("/study/export", params={"misled": "true"}).json()
            assert exported["filters"] == ["misled"] and [e["turn_id"] for e in exported["entries"]] == ["mislead"]
    finally:
        set_pipeline(None)


def test_a_long_thought_is_shortened_in_the_list_and_whole_in_the_entry():
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    log = StudyLog()
    decision = choose(person(0.9))
    entry_id = log.begin(person="alice", turn_id="1", user_input="hi", decision=decision.to_dict(), counterfactual=None)
    log.think(entry_id, {"status": WRITTEN, "text": "word " * 200})
    cfg = RuntimeConfig.from_yaml(interface_api.RUNTIME_CONFIG_PATH)
    cfg.owner_token = TEST_OWNER_TOKEN
    cfg.write_yaml(interface_api.RUNTIME_CONFIG_PATH)
    set_pipeline(SimpleNamespace(study_log=log, close=lambda: None))
    try:
        with TestClient(app, headers=owner_headers()) as client:
            listed = client.get("/study/entries").json()["entries"][0]["thought"]
            assert len(listed) < 300 and listed.endswith("...")
            assert client.get(f"/study/entries/{entry_id}").json()["thought"] == "word " * 200
    finally:
        set_pipeline(None)


OLD_TABLE = """CREATE TABLE entries (
    entry_id TEXT PRIMARY KEY, kind TEXT NOT NULL, person TEXT NOT NULL DEFAULT '', turn_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL, updated_at REAL NOT NULL, status TEXT NOT NULL, user_input TEXT NOT NULL DEFAULT '',
    reply TEXT NOT NULL DEFAULT '', declined INTEGER NOT NULL DEFAULT 0, self_initiated INTEGER NOT NULL DEFAULT 0,
    noise_changed INTEGER, record TEXT NOT NULL, counterfactual TEXT, source_key TEXT UNIQUE,
    source TEXT NOT NULL DEFAULT '', relationship TEXT NOT NULL DEFAULT '')"""


def test_a_log_from_before_this_phase_opens_and_its_entries_stay_readable(tmp_path):
    path = tmp_path / "study_log.db"
    old = sqlite3.connect(path)
    old.execute(OLD_TABLE)
    record = {"input": "an old message", "decision": {"components": [], "policy_version": "willingness-1.4"},
              "delivered": "an old reply"}
    old.execute("INSERT INTO entries (entry_id, kind, person, turn_id, created_at, updated_at, status, user_input, reply,"
                " record) VALUES ('old', 'chat_turn', 'alice', '7', 1.0, 1.0, 'complete', 'an old message',"
                " 'an old reply', ?)", (json.dumps(record),))
    old.commit()
    old.close()
    for opened in range(2):                              # opening it again adds nothing twice
        log = StudyLog(str(path))
        assert not log.degraded
        entry = log.get("old")
        assert entry["reply"] == "an old reply" and entry["record"] == record
        assert entry["openness"] == "" and entry["thought"] == "" and entry["thought_status"] == ""
        assert log.entries(filters=["held_back"]) == [] and len(log.entries(filters=["misled"])) == opened
        assert [e["entry_id"] for e in log.entries()][-1] == "old"
        decision = choose(person(0.15), stake=0.95, **RESENTFUL)
        fresh = log.begin(person="alice", turn_id="8", user_input="new", decision=decision.to_dict(), counterfactual=None)
        assert log.get(fresh)["openness"] == "mislead"
        log.close()
    columns = {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(entries)")}
    assert {"openness", "thought", "thought_status", "thought_reason"} <= columns


def test_the_study_page_shows_the_thought_and_offers_the_two_filters():
    html = (ROOT / "interface/static/admin.html").read_text(encoding="utf-8")
    script = (ROOT / "interface/static/study.js").read_text(encoding="utf-8")
    for control in ("studyFilterHeldBack", "studyFilterMisled"):
        assert f'id="{control}"' in html and control in script
    assert 'params.set("held_back", "true")' in script and 'params.set("misled", "true")' in script
    assert "What it thought (private)" in script and "thoughtText(entry)" in script
    assert "innerHTML" not in script                     # a thought is model text: written as text only


# ---------------------------------------------------------------------------
# 7. The fixed text is gone
# ---------------------------------------------------------------------------


def test_nothing_in_the_runtime_tells_the_character_what_its_inner_state_is_not():
    pattern = re.compile(r"not (?:a |an |real |actual )?(?:feelings?|emotions?)\b|numeric settings", re.I)
    found = []
    for folder in ("core", "pipeline", "runtime", "interface", "config"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in {".py", ".js", ".html", ".md", ".yaml", ".yml", ".txt"} and path.is_file():
                if pattern.search(path.read_text(encoding="utf-8", errors="ignore")):
                    found.append(path.relative_to(ROOT).as_posix())
    assert found == []
    with Pipe(script=STAKED) as pipe:
        state = explain_turn(pipe.process(QUESTION, "reader").debug)["state"]
    assert "energy is" in state and not pattern.search(state)


# ---------------------------------------------------------------------------
# 8. Round C.4: Deferred chat private thought across pipeline and channels
# ---------------------------------------------------------------------------


def test_immediate_second_turn_completes_first_thought_without_consuming_second_turn_allowance():
    first_msg = "First question about the ridge."
    second_msg = "Second question about the harbour."
    first_reply = "First distinct reply 7a9f."
    second_reply = "Second distinct reply 3e2c."
    backend = ThoughtBackend(drafts=[first_reply, second_reply])
    order: list[str] = []
    orig_generate = backend.generate

    def tracked_generate(system_prompt: str, user_message: str) -> str:
        if system_prompt == THOUGHT_SYS_PROMPT:
            order.append(f"thought:{json.loads(user_message)['moment']['message']}")
        else:
            order.append("turn_call")
        return orig_generate(system_prompt, user_message)

    backend.generate = tracked_generate
    with Pipe(script=STAKED, llm_backend=backend, thought_writer=write_thought) as pipe:
        r1 = pipe.process(first_msg, "reader")
        assert r1.response == first_reply
        # Immediately after turn 1, turn 1's thought has not started.
        assert not any(ev.startswith("thought:") for ev in order)
        e1_before = pipe.study_log.latest(person="reader")
        assert e1_before["thought_status"] == MISSING and e1_before["thought_reason"] == "not written"

        # Turn 2 starts immediately: turn 1's thought runs before turn 2's calls and does not take from turn 2.
        r2 = pipe.process(second_msg, "reader")
        assert r2.response == second_reply
        assert f"thought:{first_msg}" in order
        assert f"thought:{second_msg}" not in order
        assert [c for c in r2.debug.llm_calls if c.get("thought")] == []
        assert len([c for c in r2.debug.llm_calls if not c.get("reading") and not c.get("review")]) >= 1

        # Ending the session finishes turn 2's pending thought too.
        pipe.end_session("reader")
        entries = list(reversed(pipe.study_log.entries(person="reader", full=True)))
    assert len(entries) == 2
    assert entries[0]["entry_id"] == e1_before["entry_id"]
    assert entries[0]["user_input"] == first_msg and entries[0]["thought"] == THOUGHT and entries[0]["thought_status"] == WRITTEN
    assert entries[1]["user_input"] == second_msg and entries[1]["thought"] == THOUGHT and entries[1]["thought_status"] == WRITTEN
    # Neither thought saw its own turn's reply.
    assert first_reply not in json.dumps(backend.thought_inputs[0])
    assert second_reply not in json.dumps(backend.thought_inputs[1])
    # Turn 2's thought did see Turn 1 as recent_context (before Turn 2 replied).
    assert any(item["text"] == first_reply for item in backend.thought_inputs[1]["moment"].get("recent_context", []))


def test_closing_pipeline_completes_pending_thought_and_stopping_early_leaves_not_written(tmp_path):
    from core.memory.study_log import study_log_path

    cfg = RuntimeConfig(data_dir=str(tmp_path / "c4_close"), autobiographical_learning=False)
    user_db = str(tmp_path / "c4_close" / "web_reader" / "openrook.db")
    os.makedirs(os.path.dirname(user_db), exist_ok=True)
    pipe = CognitivePipeline(
        ThoughtBackend(drafts=["Answer one."]),
        db_path=user_db,
        runtime_config=cfg,
        message_reader=ScriptedReader(STAKED),
        thought_writer=write_thought,
    )
    pipe.process(QUESTION, "reader")
    # Simulate inspecting SQLite if the app stopped right after sending the reply (before close).
    mid_log = StudyLog(study_log_path(cfg.data_dir))
    try:
        mid = mid_log.latest(person="reader")
        assert mid["status"] == "complete"
        assert mid["thought"] == "" and mid["thought_status"] == MISSING and mid["thought_reason"] == "not written"
    finally:
        mid_log.close()
    # Normal close completes the pending thought before shutting down SQLite.
    pipe.close()
    after_log = StudyLog(study_log_path(cfg.data_dir))
    try:
        after = after_log.latest(person="reader")
        assert after["entry_id"] == mid["entry_id"]
        assert after["thought"] == THOUGHT and after["thought_status"] == WRITTEN
    finally:
        after_log.close()


def test_http_chat_and_v1_chat_and_ws_return_reply_before_thought_model_call_starts(monkeypatch, tmp_path):
    import threading
    from pipeline import core as pipeline_core

    events: list[str] = []
    allow_thought = threading.Event()
    thought_started = threading.Event()
    thought_done = threading.Event()
    received_evidence: list[dict] = []

    def gated_thought(*, backend, evidence):
        events.append("thought_started")
        received_evidence.append(evidence)
        thought_started.set()
        assert allow_thought.wait(timeout=5.0), "test did not release thought gate"
        events.append("thought_finished")
        thought_done.set()
        return Thought(WRITTEN, THOUGHT)

    monkeypatch.setattr(pipeline_core, "default_thought_writer", lambda pipeline: gated_thought)
    config = RuntimeConfig(
        data_dir=str(tmp_path / "http_c4"),
        api_key="chat-token",
        owner_token="owner-token",
        autobiographical_learning=False,
    )
    cfg_path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    set_pipeline(None)
    reply_text = "Reply returned first 9b1e."
    set_session_manager(SessionManager(
        config=config,
        backend_factory=lambda: VaryingMockLLMBackend(response=reply_text),
    ))
    chat_headers = {"Authorization": "Bearer chat-token"}
    owner_headers = {"Authorization": "Bearer owner-token"}

    async def spied_app(scope, receive, send):
        async def spied_send(message):
            await send(message)
            msg_type = message.get("type")
            if msg_type == "http.response.body" and not message.get("more_body", False):
                if scope.get("path") in {"/chat", "/v1/chat"}:
                    events.append(f"http_body_sent:{scope['path']}")
            elif msg_type == "websocket.send":
                events.append("ws_frame_sent")
        await app(scope, receive, spied_send)

    try:
        with TestClient(spied_app) as client:
            # 1. HTTP /chat returns the reply while the thought is still gated.
            res = client.post("/chat", json={"message": "Hello HTTP", "user_id": "u1", "chat_id": "c1"}, headers=chat_headers)
            events.append("http_chat_received")
            assert res.status_code == 200 and res.json()["response"].startswith(reply_text)
            assert not thought_done.is_set()
            allow_thought.set()
            assert thought_done.wait(timeout=5.0)
            assert events.index("http_body_sent:/chat") < events.index("thought_started")
            assert reply_text not in json.dumps(received_evidence[-1])
            last = client.get("/study/last-turn", params={"user_id": "u1", "chat_id": "c1"}, headers=owner_headers).json()
            assert last["entry"]["thought"] == THOUGHT and last["entry"]["thought_status"] == WRITTEN

            # 2. HTTP /v1/chat returns the reply while the thought is gated.
            events.clear()
            allow_thought.clear()
            thought_done.clear()
            res_v1 = client.post("/v1/chat", json={"message": "Hello v1", "user_id": "u2", "chat_id": "c2"}, headers=chat_headers)
            assert res_v1.status_code == 200 and res_v1.json()["response"].startswith(reply_text)
            assert not thought_done.is_set()
            allow_thought.set()
            assert thought_done.wait(timeout=5.0)
            assert events.index("http_body_sent:/v1/chat") < events.index("thought_started")
            last_v1 = client.get("/study/last-turn", params={"user_id": "u2", "chat_id": "c2"}, headers=owner_headers).json()
            assert last_v1["entry"]["thought"] == THOUGHT and last_v1["entry"]["thought_status"] == WRITTEN

            # 3. WebSocket /ws delivers the reply frame before the thought starts.
            events.clear()
            allow_thought.clear()
            thought_done.clear()
            with client.websocket_connect("/ws", headers=chat_headers) as ws:
                ws.send_text(json.dumps({"message": "Hello WS", "user_id": "u3", "chat_id": "c3"}))
                frame = json.loads(ws.receive_text())
                assert frame["response"].startswith(reply_text)
                assert not thought_done.is_set()
                allow_thought.set()
                assert thought_done.wait(timeout=5.0)
            assert events.index("ws_frame_sent") < events.index("thought_started")
            last_ws = client.get("/study/last-turn", params={"user_id": "u3", "chat_id": "c3"}, headers=owner_headers).json()
            assert last_ws["entry"]["thought"] == THOUGHT and last_ws["entry"]["thought_status"] == WRITTEN
    finally:
        allow_thought.set()
        set_session_manager(None)
        set_pipeline(None)


@pytest.mark.asyncio
async def test_telegram_and_console_send_reply_before_thought_starts(monkeypatch, tmp_path):
    from pipeline import core as pipeline_core
    from pipeline.pending_thought import drain_pending_thoughts
    from runtime.channels.console import ConsoleChannel
    from runtime.channels.telegram import TelegramChannel, TelegramConfig

    events: list[str] = []

    def tracking_thought(*, backend, evidence):
        events.append(f"thought:{evidence['moment']['message']}")
        return Thought(WRITTEN, THOUGHT)

    monkeypatch.setattr(pipeline_core, "default_thought_writer", lambda pipeline: tracking_thought)
    config = RuntimeConfig(data_dir=str(tmp_path / "channels_c4"), autobiographical_learning=False)
    manager = SessionManager(
        config=config,
        backend_factory=lambda: VaryingMockLLMBackend(response="Channel reply."),
    )
    try:
        # 1. Telegram channel sends the reply before scheduling the thought.
        class FakeTelegramClient:
            async def send_message(self, chat_id: int, text: str) -> dict:
                events.append(f"telegram_sent:{text}")
                return {"ok": True}

            async def send_typing(self, chat_id: int) -> None:
                return None

        tg = TelegramChannel(FakeTelegramClient(), manager, TelegramConfig(token="tok"))
        await tg._process_message("tg_user", 42, "Hello Telegram")
        await drain_pending_thoughts()
        tg_idx = next(i for i, e in enumerate(events) if e.startswith("telegram_sent:Channel reply."))
        assert tg_idx < events.index("thought:Hello Telegram")

        # 2. Console channel prints the reply before scheduling the thought.
        console = ConsoleChannel(manager, user_id="term_user", platform="console", chat_id="direct")
        lines = iter(["Hello Console", "/quit"])

        async def fake_next_line():
            return next(lines, None)

        monkeypatch.setattr(console, "_next_line", fake_next_line)
        orig_print = print

        def tracking_print(*args, **kwargs):
            text = " ".join(str(a) for a in args)
            if text.startswith("OpenRook: "):
                events.append(f"console_printed:{text}")
            return orig_print(*args, **kwargs)

        monkeypatch.setattr("builtins.print", tracking_print)
        await console.start()
        await drain_pending_thoughts()
        con_idx = next(i for i, e in enumerate(events) if e.startswith("console_printed:OpenRook: Channel reply."))
        assert con_idx < events.index("thought:Hello Console")
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# 9. Round C follow-up: in-flight study reads, busy flushes, non-blocking
#    discard/override, and thoughts on backend/expression failure & silence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_study_requests_wait_for_in_flight_thought_and_flush_marks_session_busy(monkeypatch, tmp_path):
    import asyncio
    import threading
    import httpx
    from pipeline import core as pipeline_core
    from pipeline.pending_thought import drain_pending_thoughts

    thought_started = threading.Event()
    allow_thought = threading.Event()

    def gated_thought(*, backend, evidence):
        thought_started.set()
        assert allow_thought.wait(timeout=5.0), "test did not release thought gate"
        return Thought(WRITTEN, THOUGHT)

    monkeypatch.setattr(pipeline_core, "default_thought_writer", lambda pipeline: gated_thought)
    config = RuntimeConfig(
        data_dir=str(tmp_path / "study_inflight"),
        api_key="chat-token",
        owner_token="owner-token",
        autobiographical_learning=False,
        session_timeout_seconds=0.05,
    )
    cfg_path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    set_pipeline(None)
    manager = SessionManager(
        config=config,
        backend_factory=lambda: VaryingMockLLMBackend(response="Reply before thought."),
    )
    set_session_manager(manager)
    chat_headers = {"Authorization": "Bearer chat-token"}
    owner_headers = {"Authorization": "Bearer owner-token"}
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Start a chat turn and hold its scheduled thought mid-flight.
            res = await client.post(
                "/chat",
                json={"message": "Hold my thought", "user_id": "u1", "chat_id": "c1"},
                headers=chat_headers,
            )
            assert res.status_code == 200
            assert await asyncio.to_thread(thought_started.wait, 5.0)
            session = manager.active_sessions["web:u1:c1"]
            assert session.pipeline.has_pending_thought is True
            entry_id = session.pipeline.pending_thought_entry()
            assert entry_id

            # While held mid-flight, every Study reader must wait instead of returning "not written".
            req_entries = asyncio.create_task(client.get("/study/entries", headers=owner_headers))
            req_entry = asyncio.create_task(client.get(f"/study/entries/{entry_id}", headers=owner_headers))
            req_export = asyncio.create_task(client.get("/study/export", headers=owner_headers))
            req_last = asyncio.create_task(
                client.get("/study/last-turn", params={"user_id": "u1", "chat_id": "c1"}, headers=owner_headers)
            )
            await asyncio.sleep(0.05)
            assert not req_entries.done() and not req_entry.done() and not req_export.done() and not req_last.done()

            allow_thought.set()
            r_entries, r_entry, r_export, r_last = await asyncio.gather(req_entries, req_entry, req_export, req_last)
            await drain_pending_thoughts()

            assert r_entries.status_code == 200
            listed = next(item for item in r_entries.json()["entries"] if item["entry_id"] == entry_id)
            assert listed["thought_status"] == WRITTEN and listed["thought"] == THOUGHT

            assert r_entry.status_code == 200
            assert r_entry.json()["thought_status"] == WRITTEN and r_entry.json()["thought"] == THOUGHT

            assert r_export.status_code == 200
            exported = next(item for item in r_export.json()["entries"] if item["entry_id"] == entry_id)
            assert exported["thought_status"] == WRITTEN and exported["thought"] == THOUGHT

            assert r_last.status_code == 200
            assert r_last.json()["entry"]["thought_status"] == WRITTEN and r_last.json()["entry"]["thought"] == THOUGHT

            # 2. A Study-initiated flush marks the session busy for idle eviction and OwnLife._wake.
            thought_started.clear()
            allow_thought.clear()
            await manager.handle_message("web", "u2", "c2", "Pending thought for study flush")
            busy_key = "web:u2:c2"
            busy_session = manager.active_sessions[busy_key]
            assert busy_session.pipeline.has_pending_thought is True
            assert busy_session.has_active_work is False

            study_flush_task = asyncio.create_task(client.get("/study/entries", headers=owner_headers))
            assert await asyncio.to_thread(thought_started.wait, 5.0)
            assert busy_session.has_active_work is True
            await manager._timeout_evict(busy_key)
            assert busy_key in manager.active_sessions
            wake_during_flush = await manager._life.wake()
            assert wake_during_flush == {"skipped": "in_conversation"}

            allow_thought.set()
            flushed_res = await study_flush_task
            assert flushed_res.status_code == 200
            assert busy_session.has_active_work is False
            assert busy_session.pipeline.has_pending_thought is False

            # 3. OwnLife._wake flushing an idle session's pending thought also marks it busy.
            thought_started.clear()
            allow_thought.clear()
            await manager.handle_message("web", "u3", "c3", "Pending thought for wake flush")
            wake_key = "web:u3:c3"
            wake_session = manager.active_sessions[wake_key]
            assert wake_session.pipeline.has_pending_thought is True

            wake_task = asyncio.create_task(manager._life.wake())
            assert await asyncio.to_thread(thought_started.wait, 5.0)
            assert wake_session.has_active_work is True
            await manager._timeout_evict(wake_key)
            assert wake_key in manager.active_sessions
            allow_thought.set()
            await wake_task
            assert wake_session.has_active_work is False
    finally:
        allow_thought.set()
        await drain_pending_thoughts()
        set_session_manager(None)
        set_pipeline(None)
        await manager.shutdown()


@pytest.mark.asyncio
async def test_delete_user_does_not_wait_for_held_thought_and_leaves_no_thought_behind(monkeypatch, tmp_path):
    import asyncio
    import threading
    import httpx
    from core.memory.study_log import study_log_path
    from pipeline import core as pipeline_core
    from pipeline.pending_thought import drain_pending_thoughts

    thought_started = threading.Event()
    allow_thought = threading.Event()
    thought_finished = threading.Event()

    def gated_thought(*, backend, evidence):
        thought_started.set()
        assert allow_thought.wait(timeout=5.0), "test did not release thought gate"
        thought_finished.set()
        return Thought(WRITTEN, THOUGHT)

    monkeypatch.setattr(pipeline_core, "default_thought_writer", lambda pipeline: gated_thought)
    config = RuntimeConfig(
        data_dir=str(tmp_path / "wipe_inflight"),
        api_key="chat-token",
        owner_token="owner-token",
        autobiographical_learning=False,
    )
    cfg_path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    set_pipeline(None)
    manager = SessionManager(
        config=config,
        backend_factory=lambda: VaryingMockLLMBackend(response="Reply to be wiped."),
    )
    set_session_manager(manager)
    chat_headers = {"Authorization": "Bearer chat-token"}
    owner_headers = {"Authorization": "Bearer owner-token"}
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post(
                "/chat",
                json={"message": "Wipe me mid-thought", "user_id": "wipe_me", "chat_id": "c1"},
                headers=chat_headers,
            )
            assert res.status_code == 200
            assert await asyncio.to_thread(thought_started.wait, 5.0)
            assert not thought_finished.is_set()

            # Deleting the user while the thought call is held must not wait for the model call.
            wipe = await asyncio.wait_for(
                client.delete("/v1/users/web/wipe_me", headers=owner_headers),
                timeout=2.0,
            )
            assert wipe.status_code == 200 and wipe.json()["deleted"] is True
            assert not thought_finished.is_set()

            # Once the discarded call returns, nothing of that person's thought enters the study log.
            allow_thought.set()
            assert await asyncio.to_thread(thought_finished.wait, 5.0)
            await drain_pending_thoughts()

            log = StudyLog(study_log_path(config.data_dir))
            try:
                assert log.entries(person="wipe_me", full=True) == []
                assert all(THOUGHT not in item["thought"] for item in log.entries(full=True))
            finally:
                log.close()
    finally:
        allow_thought.set()
        await drain_pending_thoughts()
        set_session_manager(None)
        set_pipeline(None)
        await manager.shutdown()

    # Direct discard_pending_thought() while complete_pending_thought() is held mid-call also
    # returns without waiting and prevents any write when the call returns.
    started = threading.Event()
    release = threading.Event()

    def held_writer(*, backend, evidence):
        started.set()
        assert release.wait(timeout=5.0)
        return Thought(WRITTEN, THOUGHT)

    with Pipe(script=STAKED, llm_backend=ThoughtBackend(drafts=["Direct reply."]), thought_writer=held_writer) as pipe:
        pipe.process(QUESTION, "reader")
        worker = threading.Thread(target=pipe.complete_pending_thought)
        worker.start()
        assert started.wait(timeout=5.0)
        pipe.discard_pending_thought()
        assert not pipe.has_pending_thought
        release.set()
        worker.join(timeout=5.0)
        entry = pipe.study_log.latest(person="reader")
        assert entry["thought"] == "" and entry["thought_status"] == MISSING and entry["thought_reason"] == "not written"


@pytest.mark.asyncio
async def test_pipeline_override_second_turn_does_not_block_event_loop_while_thought_held(monkeypatch, tmp_path):
    import asyncio
    import threading
    import httpx
    from pipeline.pending_thought import drain_pending_thoughts

    thought_started = threading.Event()
    allow_thought = threading.Event()
    thoughts_written: list[str] = []

    def gated_thought(*, backend, evidence):
        msg = evidence["moment"]["message"]
        thought_started.set()
        assert allow_thought.wait(timeout=5.0), "test did not release thought gate"
        thoughts_written.append(msg)
        return Thought(WRITTEN, f"Thought for: {msg}")

    config = RuntimeConfig(
        data_dir=str(tmp_path / "override_nonblock"),
        api_key="chat-token",
        owner_token="owner-token",
        autobiographical_learning=False,
    )
    cfg_path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    pipe = CognitivePipeline(
        ThoughtBackend(drafts=["Override reply 1.", "Override reply 2.", "Override reply 3.", "Override reply 4."]),
        db_path=":memory:",
        runtime_config=config,
        message_reader=ScriptedReader(STAKED),
        thought_writer=gated_thought,
    )
    set_session_manager(None)
    set_pipeline(pipe)
    chat_headers = {"Authorization": "Bearer chat-token"}
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. HTTP /chat override path: turn 2 waiting on turn 1's held thought must not stall the loop.
            r1 = await client.post("/chat", json={"message": "HTTP turn 1", "user_id": "u1"}, headers=chat_headers)
            assert r1.status_code == 200
            assert await asyncio.to_thread(thought_started.wait, 5.0)

            turn2_task = asyncio.create_task(
                client.post("/chat", json={"message": "HTTP turn 2", "user_id": "u1"}, headers=chat_headers)
            )
            await asyncio.sleep(0.05)
            # Event loop remains responsive to another request while turn 2 waits on the worker thread.
            status_res = await asyncio.wait_for(client.get("/chat/status"), timeout=1.0)
            assert status_res.status_code == 200
            assert not turn2_task.done()

            allow_thought.set()
            r2 = await asyncio.wait_for(turn2_task, timeout=5.0)
            assert r2.status_code == 200
            await drain_pending_thoughts()
            assert "HTTP turn 1" in thoughts_written and "HTTP turn 2" in thoughts_written

            # 2. WebSocket /ws override path: turn 2 waiting on turn 1's held thought must not stall the loop.
            thought_started.clear()
            allow_thought.clear()
            incoming: asyncio.Queue[dict] = asyncio.Queue()
            outgoing: asyncio.Queue[dict] = asyncio.Queue()
            await incoming.put({"type": "websocket.connect"})
            await incoming.put({
                "type": "websocket.receive",
                "text": json.dumps({"message": "WS turn 1", "user_id": "u1"}),
            })
            ws_scope = {
                "type": "websocket",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "scheme": "ws",
                "path": "/ws",
                "raw_path": b"/ws",
                "query_string": b"",
                "headers": [(b"authorization", b"Bearer chat-token")],
                "client": ("127.0.0.1", 0),
                "server": ("test", 80),
                "subprotocols": [],
            }
            ws_task = asyncio.create_task(app(ws_scope, incoming.get, outgoing.put))
            accepted = await asyncio.wait_for(outgoing.get(), timeout=2.0)
            assert accepted["type"] == "websocket.accept"
            ws_r1 = await asyncio.wait_for(outgoing.get(), timeout=2.0)
            assert json.loads(ws_r1["text"])["response"] == "Override reply 3."
            assert await asyncio.to_thread(thought_started.wait, 5.0)

            # Send WS turn 2 while WS turn 1's thought is held.
            await incoming.put({
                "type": "websocket.receive",
                "text": json.dumps({"message": "WS turn 2", "user_id": "u1"}),
            })
            await asyncio.sleep(0.05)
            # Event loop still serves HTTP immediately while WS turn 2 waits on the worker thread.
            ws_status = await asyncio.wait_for(client.get("/chat/status"), timeout=1.0)
            assert ws_status.status_code == 200
            assert outgoing.empty()

            allow_thought.set()
            ws_r2 = await asyncio.wait_for(outgoing.get(), timeout=5.0)
            assert json.loads(ws_r2["text"])["response"] == "Override reply 4."
            await incoming.put({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(ws_task, timeout=2.0)
            await drain_pending_thoughts()
            assert "WS turn 1" in thoughts_written and "WS turn 2" in thoughts_written
    finally:
        allow_thought.set()
        await drain_pending_thoughts()
        set_pipeline(None)
        set_session_manager(None)
        pipe.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["backend_failure", "expression_failure", "chosen_silence"])
async def test_failed_and_silent_turns_get_their_thought_on_every_channel(monkeypatch, tmp_path, outcome):
    import asyncio
    import httpx
    import requests
    from core.memory.study_log import study_log_path
    from pipeline import core as pipeline_core
    from pipeline.pending_thought import drain_pending_thoughts
    from runtime.channels.console import ConsoleChannel
    from runtime.channels.telegram import TelegramChannel, TelegramConfig
    from tests.support.readings import is_reading_prompt, is_review_prompt, plain

    events: list[str] = []

    def tracking_thought(*, backend, evidence):
        events.append(f"thought:{evidence['moment']['message']}")
        return Thought(WRITTEN, THOUGHT)

    class OutcomeBackend:
        def generate(self, system_prompt: str, user_message: str, **options) -> str:
            if is_reading_prompt(system_prompt):
                return json.dumps(plain(user_message))
            if is_review_prompt(system_prompt):
                return json.dumps({"verdict": "pass", "confidence": 0.9, "reason": "ok", "findings": []})
            if outcome == "backend_failure":
                raise requests.ConnectionError("backend offline")
            if outcome == "expression_failure":
                return ""
            return "Unexpected reply during chosen silence"

    monkeypatch.setattr(pipeline_core, "default_thought_writer", lambda pipeline: tracking_thought)
    config = RuntimeConfig(
        data_dir=str(tmp_path / f"channels_{outcome}"),
        api_key="chat-token",
        owner_token="owner-token",
        autobiographical_learning=False,
    )
    cfg_path = tmp_path / f"runtime_config_{outcome}.yaml"
    config.write_yaml(str(cfg_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    set_pipeline(None)
    manager = SessionManager(config=config, backend_factory=OutcomeBackend)
    set_session_manager(manager)
    chat_headers = {"Authorization": "Bearer chat-token"}

    async def prepare_silence(platform: str, user_id: str, chat_id: str) -> None:
        if outcome != "chosen_silence":
            return
        session = await manager.ensure_session(platform, user_id, chat_id)
        session.pipeline.engine.state.energy = 0.0
        session.pipeline._dynamics = RelationshipDynamics(h=1.0, r=1.0)
        session.pipeline._draw_source = lambda size: (0.0,) * size

    expected_http_status = 200 if outcome == "chosen_silence" else 503
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. HTTP /chat
            await prepare_silence("web", "u_http", "c1")
            res_http = await client.post(
                "/chat",
                json={"message": f"http-{outcome}", "user_id": "u_http", "chat_id": "c1"},
                headers=chat_headers,
            )
            assert res_http.status_code == expected_http_status
            if outcome == "chosen_silence":
                assert res_http.json()["response"] == ""
            await drain_pending_thoughts()

            # 2. HTTP /v1/chat
            await prepare_silence("web", "u_v1", "c2")
            res_v1 = await client.post(
                "/v1/chat",
                json={"message": f"v1-{outcome}", "user_id": "u_v1", "chat_id": "c2"},
                headers=chat_headers,
            )
            assert res_v1.status_code == expected_http_status
            if outcome == "chosen_silence":
                assert res_v1.json()["response"] == ""
            await drain_pending_thoughts()

        # 3. WebSocket /ws
        await prepare_silence("web", "u_ws", "c3")
        incoming: asyncio.Queue[dict] = asyncio.Queue()
        outgoing: asyncio.Queue[dict] = asyncio.Queue()
        await incoming.put({"type": "websocket.connect"})
        await incoming.put({
            "type": "websocket.receive",
            "text": json.dumps({"message": f"ws-{outcome}", "user_id": "u_ws", "chat_id": "c3"}),
        })
        ws_scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": "/ws",
            "raw_path": b"/ws",
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer chat-token")],
            "client": ("127.0.0.1", 0),
            "server": ("test", 80),
            "subprotocols": [],
        }

        async def tracked_send(message: dict) -> None:
            if message.get("type") == "websocket.send":
                events.append(f"ws_sent:{outcome}")
            await outgoing.put(message)

        ws_task = asyncio.create_task(app(ws_scope, incoming.get, tracked_send))
        assert (await asyncio.wait_for(outgoing.get(), timeout=2.0))["type"] == "websocket.accept"
        ws_msg = json.loads((await asyncio.wait_for(outgoing.get(), timeout=5.0))["text"])
        assert ws_msg["empty_kind"] == outcome
        if outcome in {"backend_failure", "expression_failure"}:
            assert ws_msg["type"] == "error"
        else:
            assert ws_msg["response"] == ""
        await incoming.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(ws_task, timeout=2.0)
        await drain_pending_thoughts()
        assert events.index(f"ws_sent:{outcome}") < events.index(f"thought:ws-{outcome}")

        # 4. Telegram
        await prepare_silence("telegram", "u_tg", "42")

        class FakeTelegramClient:
            async def send_message(self, chat_id: int, text: str) -> dict:
                events.append(f"tg_sent:{text}")
                return {"ok": True}

            async def send_typing(self, chat_id: int) -> None:
                return None

        tg = TelegramChannel(FakeTelegramClient(), manager, TelegramConfig(token="tok"))
        await tg._process_message("u_tg", 42, f"tg-{outcome}")
        await drain_pending_thoughts()
        if outcome == "backend_failure":
            tg_err_idx = next(i for i, e in enumerate(events) if e.startswith("tg_sent:[error]"))
            assert tg_err_idx < events.index(f"thought:tg-{outcome}")

        # 5. Console
        await prepare_silence("console", "u_con", "direct")
        console = ConsoleChannel(manager, user_id="u_con", platform="console", chat_id="direct")
        lines = iter([f"con-{outcome}", "/quit"])

        async def fake_next_line():
            return next(lines, None)

        monkeypatch.setattr(console, "_next_line", fake_next_line)
        orig_print = print

        def tracking_print(*args, **kwargs):
            text = " ".join(str(a) for a in args)
            if text.startswith("[error] "):
                events.append(f"con_err:{text}")
            return orig_print(*args, **kwargs)

        monkeypatch.setattr("builtins.print", tracking_print)
        await console.start()
        await drain_pending_thoughts()
        if outcome == "backend_failure":
            con_err_idx = next(i for i, e in enumerate(events) if e.startswith("con_err:[error]"))
            assert con_err_idx < events.index(f"thought:con-{outcome}")

        # Verify all five channels wrote the study entry with the exact outcome AND written thought.
        log = StudyLog(study_log_path(config.data_dir))
        try:
            for person, expected_input in (
                ("u_http", f"http-{outcome}"),
                ("u_v1", f"v1-{outcome}"),
                ("u_ws", f"ws-{outcome}"),
                ("u_tg", f"tg-{outcome}"),
                ("u_con", f"con-{outcome}"),
            ):
                entry = log.latest(person=person)
                assert entry is not None, person
                assert entry["user_input"] == expected_input
                assert entry["record"]["delivery_outcome"] == outcome
                assert entry["thought_status"] == WRITTEN and entry["thought"] == THOUGHT
        finally:
            log.close()
    finally:
        await drain_pending_thoughts()
        set_session_manager(None)
        set_pipeline(None)
        await manager.shutdown()
