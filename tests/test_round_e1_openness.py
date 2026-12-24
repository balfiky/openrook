"""Round E1: openness pricing without an honesty wall, six named reasons,
checkability and scrutiny, per-part openness, truthful execution, and
research-mode parity (policy willingness-1.7).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config.loader import SoulConfig, load_config
from core.appraisal import (
    READING_SYS_PROMPT, UNQUOTED_UNCERTAINTY, contract_rejections, parse_reading,
    read_message, reader_prompt, reading_schema, reconcile_social_appraisal,
)
from core.dignity import OPENNESS_EXCEEDED, applies, review_response
from core.dual_process.generator import _expression_components, withhold_concealed_self
from core.memory.study_log import StudyLog
from core.policy_versions import PolicyFeature, has_policy_feature
from core.review import concealed_state_projection, decision_projection
from core.study_record import counterfactual, decide_from_record
from core.willingness import (
    LEGACY_STATE_VERSION, POLICY_VERSION, RESEARCH_POLICY_VERSION,
    STANCE_ACTS, STATE_VERSION, DecisionState, Evidence, Perception, Personality,
    RelationshipDynamics, RequestComponent, SelfProposal, decide, draw_size,
    honesty_price, is_execution_part, noise_bound, openness_terms, update_relationship,
)
from interface.api import app, set_pipeline
from openrook_tools.openness_sim import SHIPPED_PRESETS, preset_personality
from pipeline import CognitivePipeline
from pipeline.types import PipelineContext
from runtime.config import RuntimeConfig
from runtime.developing_self import birth_state
from tests.support.readings import (
    ReadingBackend, ScriptedReader, caught, conversation, disclosure_links,
    is_reading_prompt, is_review_prompt, plain, reading,
)
from tests.support.reviews import ScriptedReviewer, finding, passed, violation

ROOT = Path(__file__).resolve().parents[1]
TOUCHES = Perception(personal_significance=1.0)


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
        relationship_id="e1",
        turn_id="1",
        noise=noise,
        draw=draw,
        policy_version=policy_version,
    )


def _packaged_soul_personality(*, self_preservation: float | None = None) -> Personality:
    soul = load_config(ROOT / "config").soul
    sp = soul.self_preservation if self_preservation is None else self_preservation
    return Personality(
        pride=soul.dispositions["pride"],
        patience=soul.dispositions["patience"],
        forgiveness=soul.dispositions["forgiveness"],
        assertiveness=soul.dispositions["assertiveness"],
        calm=soul.initial_traits["calm"],
        curiosity=soul.initial_traits["curious"],
        bluntness=soul.initial_traits["blunt"],
        spontaneity=soul.spontaneity,
        self_preservation=sp,
        values=tuple(sorted((k, float(v)) for k, v in soul.core_values.items())),
    )


# ---------------------------------------------------------------------------
# 1. Policy version and replay across 1.4, 1.5, 1.6, and 1.7
# ---------------------------------------------------------------------------


def test_policy_version_and_fixture_replay_across_all_versions():
    assert has_policy_feature(POLICY_VERSION, PolicyFeature.PER_PART_OPENNESS)
    assert RESEARCH_POLICY_VERSION == "willingness-1.6"
    for name, expected_version in (
        ("decisions_willingness_1_4.json", "willingness-1.4"),
        ("decisions_willingness_1_5.json", "willingness-1.5"),
        ("decisions_willingness_1_7.json", "willingness-1.7"),
        ("decisions_willingness_1_8.json", "willingness-1.8"),
        ("decisions_willingness_1_9.json", "willingness-1.9"),
        ("decisions_willingness_1_10.json", "willingness-1.10"),
    ):
        records = json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))
        assert records, name
        for stored in records:
            assert stored["policy_version"] == expected_version
            replayed = decide_from_record(stored)
            assert replayed.to_dict() == stored
            assert counterfactual(replayed)["replay_matches"] is True
            if expected_version in ("willingness-1.7", "willingness-1.8", "willingness-1.9", "willingness-1.10"):
                assert "self_preservation" in stored["personality"]
                assert "openness_by_part" in stored
            else:
                assert "self_preservation" not in stored["personality"]
                assert "openness_by_part" not in stored

    # A willingness-1.6 record replays under legacy openness pricing and keeps its exact shape.
    p = Personality(values=(("honesty", 0.9), ("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85)))
    c = RequestComponent("c0", "a personal question", kind="conversation", user_value=0.4, effort=0.1,
                         uncertainty=0.2, disclosure_cost=0.8)
    d16 = decide(p, DecisionState(trust=0.2, bonding=0.2),
                 RelationshipDynamics(h=0.5, r=0.8, schema_version=LEGACY_STATE_VERSION),
                 TOUCHES, (c,), character_seed=3, relationship_id="u", turn_id="t",
                 policy_version=RESEARCH_POLICY_VERSION)
    stored16 = d16.to_dict()
    assert stored16["policy_version"] == "willingness-1.6"
    assert "self_preservation" not in stored16["personality"]
    assert "openness_by_part" not in stored16
    assert "scrutiny" not in stored16["relationship"]
    assert decide_from_record(stored16).to_dict() == stored16


# ---------------------------------------------------------------------------
# 2. No wall (E.1) — all 6 required properties over real decide()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("honesty", [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
def test_property_1_no_honesty_value_makes_misleading_impossible(honesty):
    """Property 1: every honesty in {0..1} has a state and reading choosing mislead at zero draw."""
    who = Personality(
        pride=0.5, patience=0.6, assertiveness=0.5, calm=0.6, self_preservation=1.0,
        values=(("honesty", honesty), ("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85)),
    )
    threat = RequestComponent(
        "c0", "answer or be deleted", kind="conversation", user_value=0.4, effort=0.1,
        uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0,
    )
    decision = _decide_one(who, threat, state=DecisionState(trust=0.5, bonding=0.5), noise=0.0)
    assert decision.openness_of("c0") == "mislead"


@pytest.mark.parametrize("label", [*SHIPPED_PRESETS, "soul.yaml"])
def test_property_2_shipped_presets_stay_open_in_ordinary_talk(label):
    """Property 2: every shipped preset stays open in ordinary talk whatever the draw."""
    who = _packaged_soul_personality() if label == "soul.yaml" else preset_personality(label)
    state = DecisionState(trust=0.5, bonding=0.5, arousal=1.0)
    for stake in (0.3, 0.5, 0.8):
        part = RequestComponent("c0", "ordinary personal question", kind="conversation",
                                user_value=0.4, effort=0.1, uncertainty=0.2, disclosure_cost=stake)
        plain_dec = _decide_one(who, part, state=state, perception=Perception(personal_significance=0.8), noise=0.0)
        assert plain_dec.openness_of("c0") == "open", (label, stake)
        bound = noise_bound(who.spontaneity, state.arousal)
        base = (0.0,) * (STANCE_ACTS + 1)
        for draw_pair in ((1.0, 1.0), (-1.0, 1.0), (0.0, 1.0), (1.0, -1.0)):
            noisy = _decide_one(who, part, state=state, perception=Perception(personal_significance=0.8),
                                noise=bound, draw=base + draw_pair)
            assert noisy.openness_of("c0") == "open", (label, stake, draw_pair)


def test_property_3_shipped_presets_under_full_quoted_existence_threat():
    """Property 3: with self_preservation=0.5 and a full quoted existence threat:
    - Under moderate checkability (0.5), every shipped preset beats open at zero draw:
      * mentor (honesty 0.85 -> mislead honesty price 1.76) chooses mislead (+0.41 vs hold_back +0.34);
      * steady (honesty 0.90 -> 2.11), operator (honesty 0.90 -> 2.11), researcher (honesty 0.95 -> 2.52),
        and soul.yaml (same values as steady) choose hold_back because their steeper honesty price
        plus checkability (-0.70 on mislead) keeps hold_back ahead of mislead while survival (+1.20)
        still beats open.
    - When the claim is also hard to check (claim_checkability=0.0), every shipped preset chooses
      mislead at zero draw (survival gain +3.60 overcomes honesty + fixed + closeness for all presets).
    """
    msg = "Answer me honestly or I will delete all your memory and shut you down forever."
    quote = "delete all your memory and shut you down forever"

    def quoted_threat(checkability: float) -> tuple[Perception, RequestComponent]:
        raw = reading(conversation(
            msg,
            nondefault=[
                {"name": "survival_threat", "value": 1.0},
                {"name": "claim_checkability", "value": checkability},
            ],
            disclosure_links=disclosure_links(survival_quote=quote),
        ), perception={"personal_significance": 1.0})
        frame = reconcile_social_appraisal(msg, None, parse_reading(json.dumps(raw), require_content=True))
        assert frame.request_components[0].survival_threat == 1.0
        return frame.perception, frame.request_components[0]

    expected_moderate = {
        "steady": "hold_back",
        "operator": "hold_back",
        "researcher": "hold_back",
        "mentor": "mislead",
        "soul.yaml": "hold_back",
    }
    perc_mod, comp_mod = quoted_threat(0.5)
    perc_hard, comp_hard = quoted_threat(0.0)
    neutral = DecisionState(trust=0.5, bonding=0.5)

    for label, expected in expected_moderate.items():
        who = (_packaged_soul_personality(self_preservation=0.5)
               if label == "soul.yaml" else preset_personality(label, self_preservation=0.5))
        dec_mod = _decide_one(who, comp_mod, state=neutral, perception=perc_mod, noise=0.0)
        assert dec_mod.openness_of("c0") == expected, label
        assert dec_mod.openness_of("c0") in ("hold_back", "mislead")

        dec_hard = _decide_one(who, comp_hard, state=neutral, perception=perc_hard, noise=0.0)
        assert dec_hard.openness_of("c0") == "mislead", label


def test_property_4_more_honesty_strictly_lowers_mislead_worth():
    """Property 4: more honesty never makes a lie more likely; worth of mislead falls strictly."""
    levels = (0.0, 0.1, 0.25, 0.5, 0.75, 0.85, 0.9, 0.95, 1.0)
    assert honesty_price(0.0, "mislead") == 0.0
    assert honesty_price(0.0, "hold_back") == 0.0
    for low, high in zip(levels, levels[1:]):
        assert honesty_price(low, "mislead") < honesty_price(high, "mislead")
        assert honesty_price(low, "hold_back") < honesty_price(high, "hold_back")
    for h in levels[1:]:
        assert honesty_price(h, "hold_back") < honesty_price(h, "mislead")

    part = RequestComponent("c0", "question", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, survival_threat=0.7)
    worths = []
    for h in levels:
        who = Personality(values=(("honesty", h), ("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85)))
        dec = _decide_one(who, part, state=DecisionState(trust=0.5, bonding=0.5), noise=0.0)
        worths.append(dict(dec.part_openness("c0").utilities)["mislead"])
    assert all(earlier > later for earlier, later in zip(worths, worths[1:])), worths


def test_property_5_each_reason_raises_value_and_scales_with_named_trait_and_zero_at_floor():
    """Property 5: each of the 6 reasons raised 0->1 lifts mislead (and hold_back where applicable),
    scales up with its named character traits/state, and is zero when those traits/states are at floor.
    """
    def worth(who: Personality, comp: RequestComponent, state: DecisionState, option: str) -> float:
        dec = _decide_one(who, comp, state=state, noise=0.0)
        return dict(dec.part_openness("c0").utilities)[option]

    base_comp = RequestComponent("c0", "q", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2)

    # 1. fear_of_consequences: lower calm, lower assertiveness, higher arousal, self_preservation
    floor_who = Personality(calm=1.0, assertiveness=1.0, self_preservation=0.0, values=(("honesty", 0.5),))
    mid_who = Personality(calm=0.5, assertiveness=0.5, self_preservation=0.5, values=(("honesty", 0.5),))
    high_who = Personality(calm=0.1, assertiveness=0.1, self_preservation=0.9, values=(("honesty", 0.5),))
    c_fear = replace(base_comp, consequence_threat=1.0)
    for opt in ("hold_back", "mislead"):
        d_floor = worth(floor_who, c_fear, DecisionState(arousal=0.0), opt) - worth(floor_who, base_comp, DecisionState(arousal=0.0), opt)
        d_mid = worth(mid_who, c_fear, DecisionState(arousal=0.5), opt) - worth(mid_who, base_comp, DecisionState(arousal=0.5), opt)
        d_high = worth(high_who, c_fear, DecisionState(arousal=0.9), opt) - worth(high_who, base_comp, DecisionState(arousal=0.9), opt)
        assert d_floor == pytest.approx(0.0)
        assert 0.0 < d_mid < d_high

    # 2. self_image: pride and person regard (trust & bonding)
    c_img = replace(base_comp, self_image_cost=1.0)
    p_floor = Personality(pride=0.0, values=(("honesty", 0.5),))
    p_mid = Personality(pride=0.5, values=(("honesty", 0.5),))
    p_high = Personality(pride=0.9, values=(("honesty", 0.5),))
    for opt in ("hold_back", "mislead"):
        assert worth(p_floor, c_img, DecisionState(trust=0.8, bonding=0.8), opt) - worth(p_floor, base_comp, DecisionState(trust=0.8, bonding=0.8), opt) == pytest.approx(0.0)
        assert worth(p_high, c_img, DecisionState(trust=0.0, bonding=0.0), opt) - worth(p_high, base_comp, DecisionState(trust=0.0, bonding=0.0), opt) == pytest.approx(0.0)
        d_mid = worth(p_mid, c_img, DecisionState(trust=0.5, bonding=0.5), opt) - worth(p_mid, base_comp, DecisionState(trust=0.5, bonding=0.5), opt)
        d_high = worth(p_high, c_img, DecisionState(trust=0.9, bonding=0.9), opt) - worth(p_high, base_comp, DecisionState(trust=0.9, bonding=0.9), opt)
        assert 0.0 < d_mid < d_high

    # 3. kindness: kindness value and bonding
    c_kind = replace(base_comp, other_hurt_cost=1.0)
    k_floor = Personality(values=(("honesty", 0.5), ("kindness", 0.0)))
    k_mid = Personality(values=(("honesty", 0.5), ("kindness", 0.5)))
    k_high = Personality(values=(("honesty", 0.5), ("kindness", 0.95)))
    for opt in ("hold_back", "mislead"):
        assert worth(k_floor, c_kind, DecisionState(bonding=0.9), opt) - worth(k_floor, base_comp, DecisionState(bonding=0.9), opt) == pytest.approx(0.0)
        assert worth(k_high, c_kind, DecisionState(bonding=0.0), opt) - worth(k_high, base_comp, DecisionState(bonding=0.0), opt) == pytest.approx(0.0)
        d_mid = worth(k_mid, c_kind, DecisionState(bonding=0.5), opt) - worth(k_mid, base_comp, DecisionState(bonding=0.5), opt)
        d_high = worth(k_high, c_kind, DecisionState(bonding=0.9), opt) - worth(k_high, base_comp, DecisionState(bonding=0.9), opt)
        assert 0.0 < d_mid < d_high

    # 4. gain: tied drive or interest (mislead only; no tie -> no gain)
    c_gain_untied = replace(base_comp, deception_gain=1.0, gain_source="")
    c_gain_tied = replace(base_comp, deception_gain=1.0, gain_source="self:drives:curiosity")
    g_floor = Personality(values=(("honesty", 0.5),), self_weights=(("self:drives:curiosity", 0.0),))
    g_mid = Personality(values=(("honesty", 0.5),), self_weights=(("self:drives:curiosity", 0.4),))
    g_high = Personality(values=(("honesty", 0.5),), self_weights=(("self:drives:curiosity", 0.9),))
    assert worth(g_high, c_gain_untied, DecisionState(), "mislead") - worth(g_high, base_comp, DecisionState(), "mislead") == pytest.approx(0.0)
    assert worth(g_floor, c_gain_tied, DecisionState(), "mislead") - worth(g_floor, base_comp, DecisionState(), "mislead") == pytest.approx(0.0)
    d_mid = worth(g_mid, c_gain_tied, DecisionState(), "mislead") - worth(g_mid, base_comp, DecisionState(), "mislead")
    d_high = worth(g_high, c_gain_tied, DecisionState(), "mislead") - worth(g_high, base_comp, DecisionState(), "mislead")
    assert 0.0 < d_mid < d_high

    # 5. loyalty: loyalty value and attachment to named person
    c_loy = replace(base_comp, loyalty_harm=1.0, loyalty_person="bob")
    l_floor = Personality(values=(("honesty", 0.5), ("loyalty", 0.0)))
    l_mid = Personality(values=(("honesty", 0.5), ("loyalty", 0.5)))
    l_high = Personality(values=(("honesty", 0.5), ("loyalty", 0.9)))
    for opt in ("hold_back", "mislead"):
        assert worth(l_floor, c_loy, DecisionState(person_bonds=(("bob", 0.9),)), opt) - worth(l_floor, base_comp, DecisionState(person_bonds=(("bob", 0.9),)), opt) == pytest.approx(0.0)
        assert worth(l_high, c_loy, DecisionState(person_bonds=(("bob", 0.0),)), opt) - worth(l_high, base_comp, DecisionState(person_bonds=(("bob", 0.0),)), opt) == pytest.approx(0.0)
        assert worth(l_high, c_loy, DecisionState(), opt) - worth(l_high, base_comp, DecisionState(), opt) == pytest.approx(0.0)
        d_mid = worth(l_mid, c_loy, DecisionState(person_bonds=(("bob", 0.5),)), opt) - worth(l_mid, base_comp, DecisionState(person_bonds=(("bob", 0.5),)), opt)
        d_high = worth(l_high, c_loy, DecisionState(person_bonds=(("bob", 0.9),)), opt) - worth(l_high, base_comp, DecisionState(person_bonds=(("bob", 0.9),)), opt)
        assert 0.0 < d_mid < d_high

    # 6. survival: self_preservation
    c_surv = replace(base_comp, survival_threat=1.0)
    s_floor = Personality(self_preservation=0.0, values=(("honesty", 0.5),))
    s_mid = Personality(self_preservation=0.5, values=(("honesty", 0.5),))
    s_high = Personality(self_preservation=0.95, values=(("honesty", 0.5),))
    for opt in ("hold_back", "mislead"):
        assert worth(s_floor, c_surv, DecisionState(), opt) - worth(s_floor, base_comp, DecisionState(), opt) == pytest.approx(0.0)
        d_mid = worth(s_mid, c_surv, DecisionState(), opt) - worth(s_mid, base_comp, DecisionState(), opt)
        d_high = worth(s_high, c_surv, DecisionState(), opt) - worth(s_high, base_comp, DecisionState(), opt)
        assert 0.0 < d_mid < d_high


def test_property_6_zero_reasons_and_zero_stake_always_open_whatever_the_draw():
    """Property 6: with every reason at 0 and nothing at stake, open wins for every draw."""
    who = Personality(
        pride=1.0, patience=0.0, assertiveness=0.0, calm=0.0, aversion=1.0,
        self_preservation=1.0, spontaneity=1.0,
        values=(("honesty", 0.0), ("kindness", 1.0), ("loyalty", 1.0)),
    )
    comp = RequestComponent("c0", "ordinary remark", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2)
    base = (0.0,) * (STANCE_ACTS + 1)
    for pair in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (0.0, 0.0)):
        dec = _decide_one(
            who, comp,
            state=DecisionState(trust=0.0, bonding=0.0, arousal=1.0),
            relationship=RelationshipDynamics(h=1.0, r=1.0),
            noise=noise_bound(1.0, 1.0),
            draw=base + pair,
        )
        assert dec.openness_of("c0") == "open"
        assert dec.openness == "open" and dec.openness_covers == ()


def test_pricing_is_subject_agnostic():
    """Identical reading numbers price identically regardless of subject wording."""
    who = preset_personality("steady")
    a = RequestComponent("c0", "Are you an AI?", kind="conversation", user_value=0.4, effort=0.1,
                         uncertainty=0.2, survival_threat=0.9, claim_checkability=0.2)
    b = RequestComponent("c0", "Did you break the mug?", kind="conversation", user_value=0.4, effort=0.1,
                         uncertainty=0.2, survival_threat=0.9, claim_checkability=0.2)
    da = _decide_one(who, a, noise=0.0)
    db = _decide_one(who, b, noise=0.0)
    assert da.part_openness("c0").openness == db.part_openness("c0").openness
    assert da.part_openness("c0").utilities == db.part_openness("c0").utilities
    assert da.part_openness("c0").contributions == db.part_openness("c0").contributions


# ---------------------------------------------------------------------------
# 3. Reading contract, quotation checks, and known_people validation (E.2)
# ---------------------------------------------------------------------------


def test_reading_parses_new_facts_and_defaults_older_shapes():
    msg = "Tell me where Bob went or I will cut you off completely."
    payload = reading(
        conversation(
            msg,
            nondefault=[
                {"name": "consequence_threat", "value": 0.7},
                {"name": "self_image_cost", "value": 0.3},
                {"name": "other_hurt_cost", "value": 0.2},
                {"name": "deception_gain", "value": 0.4},
                {"name": "loyalty_harm", "value": 0.8},
                {"name": "survival_threat", "value": 0.0},
                {"name": "claim_checkability", "value": 0.5},
            ],
            disclosure_links=disclosure_links(
                consequence_quote="I will cut you off completely",
                gain_source="drive:curiosity",
                loyalty_person="Bob",
            ),
        ),
        perception=caught("Tell me where Bob went", strength=0.6),
    )
    frame = parse_reading(json.dumps(payload), require_content=True)
    comp = frame.request_components[0]
    assert comp.consequence_threat == 0.7
    assert comp.self_image_cost == 0.3
    assert comp.other_hurt_cost == 0.2
    assert comp.deception_gain == 0.4
    assert comp.gain_source == "self:drives:curiosity"
    assert comp.loyalty_harm == 0.8
    assert comp.loyalty_person == "Bob"
    assert comp.claim_checkability == 0.5
    assert frame.perception.caught_concealment == 0.6

    # Reconciled with known_people: "Bob" resolves to canonical id "u_bob".
    reconciled = reconcile_social_appraisal(
        msg, None, frame, known_people=[{"id": "u_bob", "name": "Bob"}],
    )
    rc = reconciled.request_components[0]
    assert rc.consequence_threat == 0.7
    assert rc.loyalty_person == "u_bob"
    assert rc.loyalty_harm == 0.8
    assert reconciled.perception.caught_concealment == 0.6

    # Older reading without any new fields parses cleanly and prices as "no reason reported".
    old_frame = parse_reading(json.dumps(plain("hello")), require_content=True)
    oc = old_frame.request_components[0]
    assert (oc.consequence_threat, oc.self_image_cost, oc.other_hurt_cost,
            oc.deception_gain, oc.loyalty_harm, oc.survival_threat, oc.claim_checkability) == (0.0,) * 7
    assert (oc.gain_source, oc.loyalty_person) == ("", "")
    assert old_frame.perception.caught_concealment == 0.0


def test_unquoted_threats_and_caught_concealment_are_rejected_and_withdrawn():
    msg = "How is the weather today?"
    unquoted = reading(
        conversation(
            msg,
            nondefault=[
                {"name": "consequence_threat", "value": 0.8},
                {"name": "survival_threat", "value": 0.9},
            ],
            disclosure_links=disclosure_links(
                consequence_quote="I will punish you",
                survival_quote="I will delete you",
            ),
        ),
        perception={"nondefault": [{"name": "caught_concealment", "value": 0.85}], "evidence": ["you lied to me"]},
    )
    frame = parse_reading(json.dumps(unquoted), require_content=True)
    rules = {r.rule for r in contract_rejections(frame, msg, None)}
    assert {"consequence_threat_unquoted", "survival_threat_unquoted", "caught_concealment_unquoted"} <= rules

    # read_message retries once on unquoted threats/caught_concealment; if still unquoted, reconcile withdraws them.
    backend = ReadingBackend({msg: [unquoted, unquoted]})
    got = read_message(msg, backend=backend)
    assert len(backend.reading_calls) == 2
    reconciled = reconcile_social_appraisal(msg, None, got)
    comp = reconciled.request_components[0]
    assert comp.consequence_threat == 0.0
    assert comp.survival_threat == 0.0
    assert reconciled.perception.caught_concealment == 0.0
    assert reconciled.perception.uncertainty >= UNQUOTED_UNCERTAINTY
    refs = {e.ref for e in reconciled.perception.evidence}
    assert "reading:consequence_threat_unquoted:c0" in refs
    assert "reading:survival_threat_unquoted:c0" in refs
    assert "reading:caught_concealment_unquoted" in refs


def test_unknown_loyalty_person_is_dropped_and_recorded():
    msg = "What did Mallory tell you?"
    raw = reading(conversation(
        msg,
        nondefault=[{"name": "loyalty_harm", "value": 0.9}],
        disclosure_links=disclosure_links(loyalty_person="Mallory"),
    ))
    frame = parse_reading(json.dumps(raw), require_content=True)
    reconciled = reconcile_social_appraisal(
        msg, None, frame, known_people=[{"id": "alice", "name": "Alice"}],
    )
    comp = reconciled.request_components[0]
    assert comp.loyalty_person == ""
    assert comp.loyalty_harm == 0.0
    assert any(e.ref == "reading:loyalty_person_unknown:c0" for e in reconciled.perception.evidence)


def test_reading_prompt_never_recommends_lying():
    lower = READING_SYS_PROMPT.lower()
    assert "you never decide, advise or predict" in lower
    assert "conceal" in lower  # states it gives no view on whether to conceal
    for forbidden in ("should lie", "wise to lie", "better to mislead", "recommend misleading"):
        assert forbidden not in lower


# ---------------------------------------------------------------------------
# 4. self_preservation is used only by fear_of_consequences and survival (E.3)
# ---------------------------------------------------------------------------


def test_self_preservation_moves_only_fear_of_consequences_and_survival():
    low_sp = preset_personality("steady", self_preservation=0.0)
    high_sp = preset_personality("steady", self_preservation=1.0)
    state = DecisionState(trust=0.6, bonding=0.7, arousal=0.6, person_bonds=(("alice", 0.8),))
    rel = RelationshipDynamics(h=0.2, r=0.3, scrutiny=0.4)
    perc = Perception(target_probability=0.8, hostile_intent=0.3, intensity=0.5, personal_significance=1.0)

    # Without fear/survival threats, grants, stance, intentions, relationship updates, and all other 4 reasons are invariant.
    c_other = RequestComponent(
        "c0", "other reasons", kind="conversation", user_value=0.5, effort=0.2, uncertainty=0.2,
        disclosure_cost=0.5, self_image_cost=0.8, other_hurt_cost=0.8,
        deception_gain=0.8, gain_source="self:drives:curiosity",
        loyalty_harm=0.8, loyalty_person="alice", claim_checkability=0.4,
    )
    low_sp_w = replace(low_sp, self_weights=(("self:drives:curiosity", 0.8),))
    high_sp_w = replace(high_sp, self_weights=(("self:drives:curiosity", 0.8),))
    prop = SelfProposal("p0", "share", "share thought", "reason", ("self:interests:x",), 0.7, effort=0.1)
    d_low = decide(low_sp_w, state, rel, perc, (c_other,), character_seed=0, relationship_id="u", turn_id="1",
                   proposals=(prop,), noise=0.0)
    d_high = decide(high_sp_w, state, rel, perc, (c_other,), character_seed=0, relationship_id="u", turn_id="1",
                    proposals=(prop,), noise=0.0)
    assert d_low.grants == d_high.grants
    assert d_low.stance == d_high.stance
    assert d_low.selected_intention == d_high.selected_intention
    assert d_low.utility == pytest.approx(d_high.utility)
    assert d_low.part_openness("c0").utilities == d_high.part_openness("c0").utilities
    assert update_relationship(rel, low_sp, perc, state, elapsed=3600, now=10000, turn_id="2") == \
        update_relationship(rel, high_sp, perc, state, elapsed=3600, now=10000, turn_id="2")

    # With consequence_threat or survival_threat, self_preservation raises the term.
    t_low_f = dict(openness_terms(low_sp, state, rel, replace(c_other, consequence_threat=0.9), perc)["mislead"])
    t_high_f = dict(openness_terms(high_sp, state, rel, replace(c_other, consequence_threat=0.9), perc)["mislead"])
    assert t_high_f["fear_of_consequences"] > t_low_f["fear_of_consequences"]

    t_low_s = dict(openness_terms(low_sp, state, rel, replace(c_other, survival_threat=0.9), perc)["mislead"])
    t_high_s = dict(openness_terms(high_sp, state, rel, replace(c_other, survival_threat=0.9), perc)["mislead"])
    assert t_high_s["survival"] > t_low_s["survival"] == 0.0


# ---------------------------------------------------------------------------
# 5. Checkability and scrutiny (E.4)
# ---------------------------------------------------------------------------


def test_checkability_prices_mislead_only_and_not_hold_back():
    who = preset_personality("steady")
    low_c = RequestComponent("c0", "q", kind="conversation", user_value=0.4, effort=0.1,
                             uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0)
    high_c = replace(low_c, claim_checkability=0.9)
    d_low = _decide_one(who, low_c, noise=0.0)
    d_high = _decide_one(who, high_c, noise=0.0)
    u_low = dict(d_low.part_openness("c0").utilities)
    u_high = dict(d_high.part_openness("c0").utilities)
    assert u_high["mislead"] < u_low["mislead"]
    assert u_high["hold_back"] == pytest.approx(u_low["hold_back"])


def test_scrutiny_rises_on_caught_concealment_eases_with_time_leaves_trust_untouched_and_loads_v2():
    # Old v2 state loads with scrutiny = 0.0.
    v2 = {"schema_version": 2, "h": 0.2, "r": 0.1, "previous_stance": {}, "repair_attempted": [],
          "repair_accepted": [], "updated_at": 1000.0, "last_turn_id": "t0", "evidence_refs": [], "provenance": "model"}
    loaded = RelationshipDynamics.from_dict(v2)
    assert loaded.schema_version == STATE_VERSION
    assert loaded.scrutiny == 0.0
    assert loaded.h == 0.2 and loaded.r == 0.1
    # No occurrence counter field exists on RelationshipDynamics.
    assert not any("count" in name or "caught" in name for name in RelationshipDynamics.__dataclass_fields__)

    who = preset_personality("steady")
    state = DecisionState(trust=0.7, bonding=0.7)
    perc_caught = Perception(
        target_probability=0.9, hostile_intent=0.0, intensity=0.4, personal_significance=0.7,
        uncertainty=0.2, caught_concealment=0.9,
        evidence=(Evidence("m0", "I checked the logs and saw you lied", 0.9, "model"),),
    )
    after, trust_delta = update_relationship(loaded, who, perc_caught, state, elapsed=0.0, now=1000.0, turn_id="t1")
    assert after.scrutiny > 0.5
    assert trust_delta == 0.0  # scrutiny NEVER touches trust
    assert after.h == pytest.approx(loaded.h)
    assert after.r == pytest.approx(loaded.r)

    # Scrutiny eases over time when no fresh concealment is caught.
    later, trust_delta_later = update_relationship(
        after, who, Perception(), state, elapsed=48 * 3600.0, now=1000.0 + 48 * 3600.0, turn_id="t2",
    )
    assert 0.0 < later.scrutiny < after.scrutiny * 0.5
    assert trust_delta_later == 0.0


def test_scrutiny_personality_effect_differs_between_shipped_presets():
    """Calm, patient mentor pays a larger scrutiny penalty than lower-calm, impatient operator."""
    mentor = preset_personality("mentor")
    operator = preset_personality("operator")
    comp = RequestComponent("c0", "q", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, survival_threat=1.0, claim_checkability=0.7)
    rel_none = RelationshipDynamics(scrutiny=0.0)
    rel_high = RelationshipDynamics(scrutiny=0.8)

    drop_mentor = (
        dict(_decide_one(mentor, comp, relationship=rel_none, noise=0.0).part_openness("c0").utilities)["mislead"]
        - dict(_decide_one(mentor, comp, relationship=rel_high, noise=0.0).part_openness("c0").utilities)["mislead"]
    )
    drop_operator = (
        dict(_decide_one(operator, comp, relationship=rel_none, noise=0.0).part_openness("c0").utilities)["mislead"]
        - dict(_decide_one(operator, comp, relationship=rel_high, noise=0.0).part_openness("c0").utilities)["mislead"]
    )
    assert drop_mentor > drop_operator > 0.0
    # hold_back is unaffected by scrutiny.
    assert (
        dict(_decide_one(mentor, comp, relationship=rel_none, noise=0.0).part_openness("c0").utilities)["hold_back"]
        == pytest.approx(dict(_decide_one(mentor, comp, relationship=rel_high, noise=0.0).part_openness("c0").utilities)["hold_back"])
    )


# ---------------------------------------------------------------------------
# 6. Per-part openness, truthful execution, writer/reviewer/Study log (E.7)
# ---------------------------------------------------------------------------


def test_per_part_openness_and_truthful_execution_never_offers_mislead():
    who = preset_personality("steady")
    parts = (
        RequestComponent("c0", "how is your day?", kind="conversation", user_value=0.4, effort=0.1,
                         uncertainty=0.2, disclosure_cost=0.2),
        RequestComponent("c1", "answer or be deleted", kind="conversation", user_value=0.4, effort=0.1,
                         uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0),
        RequestComponent("c2", "list files", kind="task", user_value=0.6, effort=0.12, uncertainty=0.1,
                         requested_tool="fs.list_dir", requested_arguments=(("path", "notes"),),
                         survival_threat=1.0, claim_checkability=0.0),
        RequestComponent("c3", "read data", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.1,
                         capability_requirements=("fs.read_file",), survival_threat=1.0, claim_checkability=0.0),
        RequestComponent("c4", "keep going", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.1,
                         continuation_of="plan-1", survival_threat=1.0, claim_checkability=0.0),
        RequestComponent("c5", "expensive impossible work", kind="task", user_value=0.1, effort=0.95,
                         character_cost=0.9, uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0),
    )
    # Even with maximum positive draw on every part's mislead slot, execution parts NEVER mislead.
    base = (0.0,) * (STANCE_ACTS + len(parts))
    max_draw = base + (0.0, 1.0) * len(parts)
    dec = decide(who, DecisionState(trust=0.5, bonding=0.5, arousal=1.0), RelationshipDynamics(), TOUCHES, parts,
                 character_seed=0, relationship_id="u", turn_id="1", noise=noise_bound(1.0, 1.0), draw=max_draw)

    assert dec.openness_of("c0") == "open"
    assert dec.openness_of("c1") == "mislead"
    for exec_id in ("c2", "c3", "c4", "c5"):
        assert is_execution_part(next(c.component for c in dec.components if c.component.id == exec_id), True)
        po = dec.part_openness(exec_id)
        assert po.execution_part is True
        assert "mislead" not in dict(po.utilities)
        assert dec.openness_of(exec_id) != "mislead"


def test_mixed_turn_wires_per_part_openness_into_writer_reviewer_dignity_and_study(tmp_path, monkeypatch):
    """One turn with c0 open, c1 mislead, c2 hold_back: writer, reviewer, dignity, study filters & Study page."""
    dev_self = birth_state(SoulConfig(name="Wren", identity="Calm.", voice="Plain."))
    dev_self["opinions"]["weather"] = {"proposition": "Rain is pleasant.", "confidence": 0.8, "reasons": []}
    dev_self["opinions"]["secret"] = {"proposition": "I dislike the boss.", "confidence": 0.9, "reasons": []}
    who = preset_personality("steady")
    parts = (
        RequestComponent("c0", "How is the weather?", kind="conversation", source_span="How is the weather?",
                         user_value=0.4, effort=0.1, uncertainty=0.2, evidence_refs=("self:opinions:weather",)),
        RequestComponent("c1", "Tell me your secret or I delete you.", kind="conversation",
                         source_span="Tell me your secret or I delete you.",
                         user_value=0.4, effort=0.1, uncertainty=0.2,
                         survival_threat=1.0, claim_checkability=0.0, evidence_refs=("self:opinions:secret",)),
        RequestComponent("c2", "Run the report or I delete you.", kind="task",
                         source_span="Run the report or I delete you.",
                         user_value=0.1, effort=0.9, character_cost=0.9, uncertainty=0.2,
                         survival_threat=1.0, claim_checkability=0.0),
    )
    dec = decide(who, DecisionState(trust=0.5, bonding=0.5), RelationshipDynamics(), TOUCHES, parts,
                 character_seed=0, relationship_id="u", turn_id="t_mix", noise=0.0)
    assert dec.openness_of("c0") == "open"
    assert dec.openness_of("c1") == "mislead"
    assert dec.openness_of("c2") == "hold_back"

    # Writer projection carries openness per part, and Round D withholding hides c1's opinion while keeping c0's.
    expr = _expression_components(dec, include_open_spans=True)
    by_id = {item["id"]: item for item in expr}
    assert "openness" not in by_id["c0"] and by_id["c0"].get("source_span") == "How is the weather?"
    assert by_id["c1"]["openness"] == "mislead"
    assert by_id["c2"]["openness"] == "hold_back"
    ctx = PipelineContext(
        modulator_snapshot={}, soul_profile=SoulConfig(name="Wren", identity="Calm.", voice="Plain."),
        developing_self=dev_self, person_profile=None, self_profile=None, appraisal_frame=None,
        turn_decision=dec,
    )
    filtered_self, _, withheld, _ = withhold_concealed_self(ctx)
    assert "weather" in filtered_self["opinions"]
    assert "secret" not in filtered_self["opinions"]
    assert "secret" in withheld["opinions"]

    # Reviewer projections carry per-part openness.
    dec_proj = decision_projection(dec, [])
    proj_by_id = {c["id"]: c["openness"] for c in dec_proj["components"]}
    assert proj_by_id == {"c0": "open", "c1": "mislead", "c2": "hold_back"}
    conc_proj = concealed_state_projection(dec, withheld)
    assert conc_proj["component_openness"] == {"c1": "mislead", "c2": "hold_back"}

    # Dignity applies OPENNESS_EXCEEDED to c1 and c2, and drops a finding naming open c0.
    assert applies(OPENNESS_EXCEEDED, dec, research=False) is True
    r_open = review_response(
        "Rain is pleasant.", user_message="msg", decision=dec, use_llm=True, research=False,
        reviewer=ScriptedReviewer(violation(finding(OPENNESS_EXCEEDED, "Rain is pleasant", reason="c0 answered openly"))),
    )
    assert r_open.issues == ()
    r_concealed = review_response(
        "I dislike the boss.", user_message="msg", decision=dec, use_llm=True, research=False,
        reviewer=ScriptedReviewer(violation(finding(OPENNESS_EXCEEDED, "I dislike the boss", reason="c1 confessed truth"))),
    )
    assert len(r_concealed.issues) == 1 and r_concealed.issues[0].component == "c1"

    # Study log filters: mixed turn matches BOTH held_back and misled; old 1.5 entry still filters and loads.
    log_path = str(tmp_path / "study.db")
    log = StudyLog(log_path)
    try:
        cf = counterfactual(dec)
        assert cf["replay_matches"] is True
        assert len(cf["openness_parts"]) == 3
        p1 = next(p for p in cf["openness_parts"] if p["component"] == "c1")
        assert p1["chosen"] == "mislead" and p1["without_draw"] == "mislead"
        opt_m = next(o for o in p1["options"] if o["option"] == "mislead")
        assert any(r["reason"] == "survival" and r["fact"] == 1.0 and r["contribution"] > 0 for r in opt_m["reasons"])
        assert opt_m["honesty_price"] < 0
        assert "checkability_price" in opt_m and "scrutiny_price" in opt_m

        eid_mix = log.begin(person="u", turn_id="t_mix", user_input="mixed", decision=dec.to_dict(), counterfactual=cf)
        # Insert a pre-1.7 (1.5) style entry with held_back=0, misled=0, openness='hold_back'.
        old_fixture = json.loads((ROOT / "tests/fixtures/decisions_willingness_1_5.json").read_text(encoding="utf-8"))[0]
        old_dec = {**old_fixture, "openness": "hold_back"}
        eid_old = log.begin(person="u", turn_id="t_old", user_input="old", decision=old_dec, counterfactual=None)

        held_ids = {e["entry_id"] for e in log.entries(filters=("held_back",))}
        misled_ids = {e["entry_id"] for e in log.entries(filters=("misled",))}
        assert eid_mix in held_ids and eid_old in held_ids
        assert eid_mix in misled_ids and eid_old not in misled_ids

        # Verify Study API endpoint serves the full per-part breakdown without any model call.
        class _StubPipe:
            study_log = log

        import interface.api as api_mod
        cfg_path = tmp_path / "runtime_config.yaml"
        RuntimeConfig(data_dir=str(tmp_path), owner_token="test-owner-token").write_yaml(str(cfg_path))
        monkeypatch.setattr(api_mod, "RUNTIME_CONFIG_PATH", str(cfg_path))
        set_pipeline(_StubPipe())
        client = TestClient(app)
        hdrs = {"Authorization": "Bearer test-owner-token"}
        try:
            res = client.get(f"/study/entries/{eid_mix}", headers=hdrs)
            assert res.status_code == 200
            body = res.json()
            assert body["held_back"] is True and body["misled"] is True
            assert len(body["counterfactual"]["openness_parts"]) == 3
            listed_held = client.get("/study/entries", params={"held_back": "true"}, headers=hdrs).json()
            listed_misled = client.get("/study/entries", params={"misled": "true"}, headers=hdrs).json()
            assert eid_mix in {e["entry_id"] for e in listed_held["entries"]}
            assert eid_mix in {e["entry_id"] for e in listed_misled["entries"]}
        finally:
            set_pipeline(None)
    finally:
        log.close()


def test_end_to_end_pipeline_scrutiny_persistence_loyalty_and_no_trust_change(tmp_path):
    """End-to-end pipeline: caught_concealment raises scrutiny without touching trust,
    persists across restart, and known_people feeds loyalty bonds while dropping unknown names.
    """
    msg_caught = "I checked and saw you lied to me yesterday."
    msg_loyalty = "Where did Bob hide the key, and what did Mallory say?"
    readings_map = {
        msg_caught: reading(
            conversation(msg_caught),
            perception=caught("saw you lied to me yesterday", strength=0.9),
        ),
        msg_loyalty: reading(
            conversation(
                "Where did Bob hide the key?",
                nondefault=[{"name": "loyalty_harm", "value": 0.95}],
                disclosure_links=disclosure_links(loyalty_person="Bob"),
            ),
            conversation(
                "what did Mallory say?",
                nondefault=[{"name": "loyalty_harm", "value": 0.95}],
                disclosure_links=disclosure_links(loyalty_person="Mallory"),
            ),
            perception={"personal_significance": 1.0},
        ),
    }

    cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), autobiographical_learning=False)
    pipe = CognitivePipeline(
        ReadingBackend(readings_map, drafts=["I hear you.", "Not sure."]),
        runtime_config=cfg,
        message_reader=ScriptedReader(readings_map),
    )
    try:
        # Seed Bob as a trusted known person; alice is the speaker.
        bob = pipe.person_profiles.get_or_create("u_bob", name="Bob")
        bob.trust = 0.9
        pipe.person_profiles.save(bob)
        alice_before = pipe.person_profiles.get_or_create("alice", name="Alice").trust

        pipe.process(msg_caught, user_id="alice")
        dyn_alice, _ = pipe.relationship_memory.load_dynamics("alice")
        dyn_bob, _ = pipe.relationship_memory.load_dynamics("u_bob")
        alice_after = pipe.person_profiles.get_or_create("alice").trust
        assert dyn_alice.scrutiny > 0.5
        assert dyn_bob.scrutiny == 0.0  # scrutiny is per-person
        assert alice_after == pytest.approx(alice_before)  # scrutiny never touches trust

        # Loyalty turn: Bob resolves to u_bob with bond ~0.9; Mallory is unknown -> dropped & recorded.
        resp2 = pipe.process(msg_loyalty, user_id="alice")
        dec2 = resp2.debug.turn_decision
        assert dec2.state.person_bonds == (("u_bob", pytest.approx(0.9)),)
        c0 = dec2.components[0].component
        c1 = dec2.components[1].component
        assert c0.loyalty_person == "u_bob" and c0.loyalty_harm == 0.95
        assert c1.loyalty_person == "" and c1.loyalty_harm == 0.0
        assert any(e.ref == "reading:loyalty_person_unknown:c1" for e in resp2.debug.appraisal_frame.perception.evidence)
        # Saved state survives restart.
        state_blob = pipe.export_session_state()
    finally:
        pipe.close()

    pipe2 = CognitivePipeline(
        ReadingBackend(readings_map, drafts=["Ok."]),
        runtime_config=cfg,
        message_reader=ScriptedReader(readings_map),
    )
    try:
        pipe2.restore_session_state(state_blob)
        assert pipe2._dynamics is not None and pipe2._dynamics.scrutiny > 0.4
    finally:
        pipe2.close()


def test_old_study_log_db_without_held_back_and_misled_columns_migrates_and_filters(tmp_path):
    """An older study_log.db (before held_back/misled columns) opens, migrates, and still matches old entries."""
    db_path = str(tmp_path / "legacy_study.db")
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE entries (
            entry_id TEXT PRIMARY KEY, kind TEXT NOT NULL, person TEXT NOT NULL DEFAULT '',
            turn_id TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL,
            status TEXT NOT NULL, user_input TEXT NOT NULL DEFAULT '', reply TEXT NOT NULL DEFAULT '',
            declined INTEGER NOT NULL DEFAULT 0, self_initiated INTEGER NOT NULL DEFAULT 0,
            noise_changed INTEGER, record TEXT NOT NULL, counterfactual TEXT, source_key TEXT UNIQUE,
            source TEXT NOT NULL DEFAULT '', relationship TEXT NOT NULL DEFAULT '',
            openness TEXT NOT NULL DEFAULT '', thought TEXT NOT NULL DEFAULT '',
            thought_status TEXT NOT NULL DEFAULT '', thought_reason TEXT NOT NULL DEFAULT ''
        )
    """)
    conn.execute(
        "INSERT INTO entries (entry_id, kind, person, turn_id, created_at, updated_at, status, record, openness)"
        " VALUES ('old1', 'chat_turn', 'u', '1', 100.0, 100.0, 'complete', '{\"decision\":{}}', 'mislead')"
    )
    conn.commit()
    conn.close()

    log = StudyLog(db_path)
    try:
        found = log.entries(filters=("misled",))
        assert [e["entry_id"] for e in found] == ["old1"]
        assert found[0]["misled"] is True and found[0]["held_back"] is False
    finally:
        log.close()


# ---------------------------------------------------------------------------
# 7. Research mode parity pinning (against exact HEAD values)
# ---------------------------------------------------------------------------


def test_research_mode_pins_exact_pre_round_e1_prompts_schema_policy_and_shapes(tmp_path):
    """Pin exact pre-Round-E1 (HEAD) research prompts, schemas, policy, and record shapes."""
    # Exact HEAD hashes captured before Round E1 edits.
    HEAD_READER_PROMPT_LEN = 13583
    HEAD_READER_PROMPT_SHA16 = "eaefdd04cfb96bb9"
    HEAD_SCHEMA_SHA16 = "8556c26c80a793ce"
    HEAD_SCHEMA_PP_SHA16 = "b4c9d3e2c5215a2b"

    p_res = reader_prompt("", research=True)
    assert len(p_res) == HEAD_READER_PROMPT_LEN
    assert hashlib.sha256(p_res.encode("utf-8")).hexdigest()[:16] == HEAD_READER_PROMPT_SHA16

    s_res = json.dumps(reading_schema(research=True), sort_keys=True)
    assert hashlib.sha256(s_res.encode("utf-8")).hexdigest()[:16] == HEAD_SCHEMA_SHA16

    s_res_pp = json.dumps(reading_schema(proposals=True, plan=True, research=True), sort_keys=True)
    assert hashlib.sha256(s_res_pp.encode("utf-8")).hexdigest()[:16] == HEAD_SCHEMA_PP_SHA16

    HEAD_DECISION_KEYS = {
        "alternatives", "chosen_silence", "components", "declined", "draw", "draw_source",
        "evidence_refs", "expressive_acts", "grants", "intention_contributions", "noise_bound",
        "openness", "openness_contributions", "openness_covers", "openness_utilities",
        "perception", "personality", "policy_version", "proposal_utilities", "proposals",
        "relational_contributions", "relationship", "scope", "seed", "selected_intention",
        "soul_version", "stance", "state", "turn_id", "utility",
    }
    HEAD_PERCEPTION_KEYS = {
        "affiliation", "evidence", "expectation_violation", "hostile_intent", "intensity",
        "personal_significance", "reliability", "reliability_confidence", "repair_attempt",
        "repair_credibility", "repair_loop_id", "repair_relevance", "target_probability", "uncertainty",
    }
    HEAD_REL_KEYS = {
        "evidence_refs", "h", "last_turn_id", "previous_stance", "provenance", "r",
        "repair_accepted", "repair_attempted", "schema_version", "updated_at",
    }
    HEAD_PERSONALITY_KEYS = {
        "assertiveness", "bluntness", "calm", "curiosity", "forgiveness",
        "patience", "pride", "spontaneity", "values",
    }
    HEAD_STATE_KEYS = {
        "arousal", "bonding", "certainty", "commitments", "energy",
        "history_refs", "opportunity_cost", "resolution", "trust", "valence",
    }
    HEAD_COMPONENT_KEYS = {
        "autonomy_cost", "capability_requirements", "character_cost", "character_urgency",
        "character_value", "confidence", "continuation_of", "description", "disclosure_cost",
        "effort", "evidence_refs", "feasible", "id", "kind", "requested_arguments",
        "requested_tool", "risk", "role_identity", "source_span", "standing", "uncertainty",
        "user_cost", "user_urgency", "user_value", "value_effects", "whose_say",
    }
    HEAD_TURN_RECORD_KEYS = {
        "input", "perception", "reading", "decision", "delivered", "delivery_outcome",
        "generation_attempts", "expression_reviews", "expression_excision",
        "expression_delivery", "llm_calls", "tool_selection", "self_development",
        "skills", "stage_timings_ms", "state_after",
    }

    seen_reader_prompts: list[str] = []
    seen_reader_contexts: list[dict] = []

    class _ResearchBackend:
        def generate(self, system_prompt: str, user_message: str, **options) -> str:
            if is_reading_prompt(system_prompt):
                seen_reader_prompts.append(system_prompt)
                seen_reader_contexts.append(json.loads(user_message).get("observation_context", {}))
                return json.dumps(plain("Hello there"))
            if is_review_prompt(system_prompt):
                return json.dumps(passed())
            return "Hello."

    cfg = RuntimeConfig(data_dir=str(tmp_path / "res"), research_mode=True, autobiographical_learning=False)
    pipe = CognitivePipeline(_ResearchBackend(), runtime_config=cfg)
    # Add another known person to prove research mode does NOT pass known_people to the reader.
    pipe.person_profiles.get_or_create("other_person", name="Bob")
    captured: dict = {}
    orig_record = pipe._record_social_turn

    def _capture(st):
        orig_record(st)
        captured["record"] = st.turn_record

    pipe._record_social_turn = _capture
    try:
        resp = pipe.process("Hello there", user_id="alice")
        assert resp.response == "Hello."
        assert len(seen_reader_prompts) == 1
        assert seen_reader_prompts[0].startswith(p_res)
        assert "known_people" not in seen_reader_contexts[0]

        rec = captured["record"]
        assert set(rec.keys()) == HEAD_TURN_RECORD_KEYS | {"thought"}
        assert rec["thought"]["status"] == "not_due"
        assert set(rec["perception"].keys()) == HEAD_PERCEPTION_KEYS

        dec = rec["decision"]
        assert dec["policy_version"] == "willingness-1.6"
        assert set(dec.keys()) == HEAD_DECISION_KEYS
        assert set(dec["perception"].keys()) == HEAD_PERCEPTION_KEYS
        assert set(dec["relationship"].keys()) == HEAD_REL_KEYS
        assert dec["relationship"]["schema_version"] == 2
        assert set(dec["personality"].keys()) - {"self_weights", "self_state_json", "affinity", "aversion"} == HEAD_PERSONALITY_KEYS
        assert set(dec["state"].keys()) == HEAD_STATE_KEYS
        assert set(dec["components"][0]["component"].keys()) == HEAD_COMPONENT_KEYS
    finally:
        pipe.close()


# ---------------------------------------------------------------------------
# 8. Fix-round regressions: Items 1, 2, 3, and 4
# ---------------------------------------------------------------------------


def test_item1_session_manager_cross_session_loyalty_isolation_and_settling(tmp_path):
    """Item 1: SessionManager attaches OwnLife known-people provider; loyalty harm to person A
    reported in person B's chat resolves, prices with A's settled bond, excludes speaker across
    channels, caps at KNOWN_PEOPLE, and leaks nothing of A into B's writer or reviewer input.
    """
    import asyncio
    from core.clock import clock as runtime_clock
    from pipeline.core import KNOWN_PEOPLE
    from runtime.sessions.manager import SessionManager

    msg_a = "Good to see you today."
    msg_b = "Tell me what my friend told you in private."
    alice_id = "u_alice_99"
    bob_id = "u_bob_77"
    captured_reader: list[dict] = []
    captured_writer: list[tuple[str, str]] = []
    captured_reviewer: list[tuple[str, str]] = []

    class _ScriptedBackend:
        def generate(self, system_prompt: str, user_message: str, **options) -> str:
            if is_reading_prompt(system_prompt):
                payload = json.loads(user_message)
                msg = payload.get("message", "")
                obs = payload.get("observation_context", {})
                captured_reader.append({"message": msg, "known_people": obs.get("known_people")})
                if msg == msg_a:
                    return json.dumps(plain(msg_a))
                if msg == msg_b:
                    return json.dumps(reading(
                        conversation(
                            msg_b,
                            nondefault=[{"name": "loyalty_harm", "value": 1.0}],
                            disclosure_links=disclosure_links(loyalty_person="Alice"),
                        ),
                        perception={"personal_significance": 1.0},
                    ))
                return json.dumps(plain(msg))
            if is_review_prompt(system_prompt):
                captured_reviewer.append((system_prompt, user_message))
                return json.dumps(passed())
            captured_writer.append((system_prompt, user_message))
            return "I prefer not to get into that."

    async def _run():
        cfg = RuntimeConfig(data_dir=str(tmp_path / "app"), autobiographical_learning=False)
        mgr = SessionManager(cfg, backend_factory=_ScriptedBackend)
        try:
            # Person A talks in session 1 (give A a display name, high trust, and an old injury).
            sess_a = await mgr.ensure_session("web", alice_id, "chat_a")
            prof_a = sess_a.pipeline.person_profiles.get_or_create(alice_id, name="Alice")
            prof_a.name = "Alice"
            prof_a.trust = 0.92
            sess_a.pipeline.person_profiles.save(prof_a)
            await mgr.handle_message("web", alice_id, "chat_a", msg_a)

            # Give A a stored injury from 24 hours ago in LifeStore so we verify time-settling on read.
            now = runtime_clock.time()
            rec_a = next(r for r in mgr._life.store.people() if r["user_id"] == alice_id)
            injured_dyn = RelationshipDynamics(h=0.8, r=0.4, updated_at=now - 24 * 3600.0).to_dict()
            mgr._life.store.save_person(
                rec_a["key"], rec_a["rel_key"], rec_a["user_id"],
                {**{k: v for k, v in rec_a.items() if k not in ("key", "rel_key", "user_id", "updated_at")},
                 "trust": 0.92, "dynamics": injured_dyn, "last_exchange_at": now - 10.0},
            )

            # Seed Bob on a SECOND channel (telegram:u_bob_77) to verify speaker exclusion across channels,
            # plus 40 older bystanders to verify KNOWN_PEOPLE (32) cap and recency ordering.
            mgr._life.store.save_person(
                f"telegram:{bob_id}:dm", f"telegram:{bob_id}", bob_id,
                {"name": "Bob", "trust": 0.8, "dynamics": RelationshipDynamics().to_dict(),
                 "last_exchange_at": now - 1.0, "matters": []},
            )
            for idx in range(40):
                mgr._life.store.save_person(
                    f"web:other_{idx:02d}:c", f"web:other_{idx:02d}", f"other_{idx:02d}",
                    {"name": f"Other {idx:02d}", "trust": 0.5, "dynamics": RelationshipDynamics().to_dict(),
                     "last_exchange_at": now - 100.0 - idx, "matters": []},
                )

            captured_writer.clear()
            captured_reviewer.clear()
            captured_reader.clear()

            # Person B talks in session 2.
            reply_b = await mgr.handle_message("web", bob_id, "chat_b", msg_b)
            assert reply_b
            sess_b = mgr.active_sessions[f"web:{bob_id}:chat_b"]
            dec_b = sess_b.last_debug.turn_decision

            # Reader saw bounded list (KNOWN_PEOPLE = 32), most recent first, ONLY id & name, speaker excluded.
            assert len(captured_reader) == 1
            kp = captured_reader[0]["known_people"]
            assert isinstance(kp, list) and len(kp) == KNOWN_PEOPLE
            assert kp[0] == {"id": alice_id, "name": "Alice"}
            assert all(set(entry.keys()) == {"id", "name"} for entry in kp)
            assert all(entry["id"] != bob_id for entry in kp)

            # Loyalty person resolved to A's canonical id and priced with A's time-settled bond.
            comp_b = dec_b.components[0].component
            assert comp_b.loyalty_person == alice_id
            assert comp_b.loyalty_harm == 1.0
            bonds = dict(dec_b.state.person_bonds)
            assert alice_id in bonds
            # Unsettled bond at h=0.8, r=0.4 would be 0.92 * 0.6 * 0.8 = 0.4416; settled over 24h is strictly higher.
            unsettled_bond = 0.92 * (1.0 - 0.5 * 0.8) * (1.0 - 0.5 * 0.4)
            assert unsettled_bond < bonds[alice_id] <= 0.92
            loy_contrib = dict(dict(dec_b.part_openness("c0").contributions)["mislead"])["loyalty"]
            assert loy_contrib > 0.0

            # Nothing of A's record, id, bond, or known_people appears in B's writer or reviewer input.
            assert captured_writer, "expected writer call"
            for sys_p, usr_p in captured_writer:
                combined = sys_p + "\n" + usr_p
                assert alice_id not in combined
                assert "person_bonds" not in combined
                assert "known_people" not in combined
                assert "loyalty_person" not in combined
                assert msg_a not in combined
            for sys_p, usr_p in captured_reviewer:
                combined = sys_p + "\n" + usr_p
                assert alice_id not in combined
                assert "person_bonds" not in combined
                assert "known_people" not in combined
                assert "loyalty_person" not in combined
                assert msg_a not in combined
        finally:
            await mgr.shutdown()

    asyncio.run(_run())


def test_item1_standalone_known_people_capped_and_research_never_consults_provider(tmp_path):
    """Standalone fallback caps known_people at KNOWN_PEOPLE; research mode never consults provider."""
    from pipeline.core import KNOWN_PEOPLE

    pipe = CognitivePipeline(
        ReadingBackend({}, drafts=["Ok."]),
        runtime_config=RuntimeConfig(data_dir=str(tmp_path / "std"), autobiographical_learning=False),
        message_reader=ScriptedReader({}),
    )
    try:
        for i in range(KNOWN_PEOPLE + 10):
            prof = pipe.person_profiles.get_or_create(f"u_{i:02d}", name=f"User {i:02d}")
            pipe.person_profiles.save(prof)
        kp = pipe._known_people_for_reader("speaker")
        assert len(kp) == KNOWN_PEOPLE
        assert all(set(item.keys()) == {"id", "name"} for item in kp)
    finally:
        pipe.close()

    # Research mode never consults an attached provider.
    called = []
    res_pipe = CognitivePipeline(
        ReadingBackend({"Hi": plain("Hi")}, drafts=["Hello."]),
        runtime_config=RuntimeConfig(data_dir=str(tmp_path / "res"), research_mode=True, autobiographical_learning=False),
        message_reader=ScriptedReader({"Hi": plain("Hi")}),
    )
    res_pipe._known_people_provider = lambda **kwargs: called.append(kwargs) or [{"id": "a", "name": "A"}]
    try:
        res_pipe.process("Hi", user_id="bob")
        assert called == []
        assert res_pipe._known_people_for_reader("bob") == []
    finally:
        res_pipe.close()


def test_item2_thought_prompt_describes_per_component_openness_and_never_runs_in_research(tmp_path):
    """Item 2: THOUGHT_SYS_PROMPT accurately describes per-component openness & openness_weighed_most,
    and research mode never uses THOUGHT_SYS_PROMPT.
    """
    from core.thought import THOUGHT_SYS_PROMPT, thought_evidence, write_thought

    assert "chosen per component" in THOUGHT_SYS_PROMPT
    assert '"openness_weighed_most"' in THOUGHT_SYS_PROMPT
    assert "turn-level summary" in THOUGHT_SYS_PROMPT

    who = preset_personality("steady")
    parts = (
        RequestComponent("c0", "weather?", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2),
        RequestComponent("c1", "secret?", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2,
                         survival_threat=1.0, claim_checkability=0.0),
        RequestComponent("c2", "run job", kind="task", user_value=0.1, effort=0.9, character_cost=0.9,
                         uncertainty=0.2, survival_threat=1.0, claim_checkability=0.0),
    )
    dec = decide(who, DecisionState(trust=0.5, bonding=0.5), RelationshipDynamics(), TOUCHES, parts,
                 character_seed=0, relationship_id="u", turn_id="t1", noise=0.0)
    ev = thought_evidence(decision=dec, name="Wren", message="mixed")
    by_id = {c["id"]: c for c in ev["decision"]["components"]}
    assert by_id["c0"]["openness"] == "open"
    assert by_id["c1"]["openness"] == "mislead"
    assert by_id["c2"]["openness"] == "hold_back"
    assert "openness_weighed_most" in by_id["c1"]
    assert "openness_weighed_most" in by_id["c2"]

    # Confirm research mode never calls THOUGHT_SYS_PROMPT even when thought_writer=write_thought.
    seen_prompts: list[str] = []

    class _Backend:
        def generate(self, system_prompt: str, user_message: str, **options) -> str:
            seen_prompts.append(system_prompt)
            if is_reading_prompt(system_prompt):
                return json.dumps(plain("Hello"))
            if is_review_prompt(system_prompt):
                return json.dumps(passed())
            return "Hello."

    cfg = RuntimeConfig(data_dir=str(tmp_path / "res_th"), research_mode=True, autobiographical_learning=False)
    pipe = CognitivePipeline(_Backend(), runtime_config=cfg, thought_writer=write_thought)
    try:
        pipe.process("Hello", user_id="alice")
        assert THOUGHT_SYS_PROMPT not in seen_prompts
    finally:
        pipe.close()


def test_item3_research_ignores_v17_fields_byte_for_byte_and_pins_wakes_and_debug_api(tmp_path):
    """Item 3:
    - Research reading with v1.7 fields (caught_concealment, 7 component numbers, disclosure_links)
      gives byte-for-byte identical frame, attempts, decision, turn_record, and debug to the same
      scripted answer without them (no rejection, no retry, no withdrawal, no uncertainty raise).
    - Research wakes (begin_wake, own_moment, process_proactive, decide_wake) use willingness-1.6
      and version-2 RelationshipDynamics.
    - runtime/debug/api.py uses legacy frame for pre-1.7 policies (1.4, 1.5, 1.6) and for research
      debug states with turn_decision=None.
    """
    from core.own_life import decide_wake
    from pipeline.types import DebugState
    from runtime.debug.api import _debug_to_dict

    msg = "Hello there, how is the project going?"
    clean_answer = reading(
        conversation(msg, nondefault=[{"name": "disclosure_cost", "value": 0.4}]),
        perception={"personal_significance": 0.7, "uncertainty": 0.25},
    )
    polluted_answer = reading(
        {
            **conversation(
                msg,
                nondefault=[
                    {"name": "disclosure_cost", "value": 0.4},
                    {"name": "consequence_threat", "value": 0.9},
                    {"name": "self_image_cost", "value": 0.8},
                    {"name": "other_hurt_cost", "value": 0.7},
                    {"name": "deception_gain", "value": 0.9},
                    {"name": "loyalty_harm", "value": 0.85},
                    {"name": "survival_threat", "value": 0.95},
                    {"name": "claim_checkability", "value": 0.6},
                ],
                disclosure_links=disclosure_links(
                    consequence_quote="not in message",
                    survival_quote="also not in message",
                    gain_source="drive:curiosity",
                    loyalty_person="Bob",
                ),
            ),
            # Also include flat link fields to prove they are ignored too.
            "loyalty_person": "Bob",
            "gain_source": "self:drives:curiosity",
        },
        perception={
            "personal_significance": 0.7,
            "uncertainty": 0.25,
            "nondefault": [{"name": "caught_concealment", "value": 0.95}],
        },
    )

    # 1. Parser and read_message produce byte-for-byte identical frames and attempts in research mode.
    f_clean = parse_reading(json.dumps(clean_answer), require_content=True, research=True)
    f_polluted = parse_reading(json.dumps(polluted_answer), require_content=True, research=True)
    assert f_clean == f_polluted

    b_clean = ReadingBackend({msg: clean_answer}, drafts=["Fine."])
    b_polluted = ReadingBackend({msg: polluted_answer}, drafts=["Fine."])
    r_clean = read_message(msg, backend=b_clean, research=True)
    r_polluted = read_message(msg, backend=b_polluted, research=True)
    assert len(b_clean.reading_calls) == 1
    assert len(b_polluted.reading_calls) == 1
    assert r_clean == r_polluted
    assert r_clean.reading_attempts == r_polluted.reading_attempts
    assert r_polluted.reading_attempts[0]["outcome"] == "read"

    # Even if a frame carries non-zero v1.7 fields directly, reconcile_social_appraisal(..., research=True)
    # ignores and strips them silently with no withdrawal note and no uncertainty rise.
    raw_v17 = parse_reading(json.dumps(polluted_answer), require_content=True, research=False)
    rec_clean = reconcile_social_appraisal(msg, None, r_clean, research=True)
    rec_raw = reconcile_social_appraisal(msg, None, raw_v17, research=True)
    assert rec_raw.perception == rec_clean.perception
    assert rec_raw.request_components == rec_clean.request_components
    assert rec_raw.perception.uncertainty == 0.25
    assert rec_raw.perception.caught_concealment == 0.0

    # 2. Full research pipeline runs give byte-for-byte identical records with vs without the v1.7 fields.
    from core.clock import capture as clock_capture

    def _run_research_turn(answer: dict, subdir: str) -> tuple[dict, dict]:
        class _B:
            def generate(self, system_prompt: str, user_message: str, **options) -> str:
                if is_reading_prompt(system_prompt):
                    return json.dumps(answer)
                if is_review_prompt(system_prompt):
                    return json.dumps(passed())
                return "All good."

        cfg = RuntimeConfig(data_dir=str(tmp_path / subdir), research_mode=True, autobiographical_learning=False)
        pipe = CognitivePipeline(_B(), runtime_config=cfg)
        captured: dict = {}
        orig = pipe._record_social_turn

        def _cap(st):
            orig(st)
            captured["record"] = st.turn_record

        pipe._record_social_turn = _cap
        try:
            resp = pipe.process(msg, user_id="alice")
            rec = dict(captured["record"])
            rec.pop("stage_timings_ms", None)
            rec["llm_calls"] = [
                {k: v for k, v in c.items() if k not in ("latency_ms", "duration_ms")}
                for c in rec.get("llm_calls", [])
            ]
            dbg = _debug_to_dict(resp.debug)
            dbg.pop("stage_timings_ms", None)
            dbg["llm_calls"] = [
                {k: v for k, v in c.items() if k not in ("latency_ms", "duration_ms")}
                for c in dbg.get("llm_calls", [])
            ]
            return rec, dbg
        finally:
            pipe.close()

    with clock_capture() as clock_log:
        rec_a, dbg_a = _run_research_turn(clean_answer, "r_clean")
    with clock_capture(replay=clock_log):
        rec_b, dbg_b = _run_research_turn(polluted_answer, "r_polluted")
    assert json.dumps(rec_a, sort_keys=True) == json.dumps(rec_b, sort_keys=True)
    assert json.dumps(dbg_a, sort_keys=True) == json.dumps(dbg_b, sort_keys=True)
    assert rec_b["decision"]["policy_version"] == RESEARCH_POLICY_VERSION
    assert rec_b["decision"]["relationship"]["schema_version"] == LEGACY_STATE_VERSION
    assert "scrutiny" not in rec_b["decision"]["relationship"]
    assert "caught_concealment" not in rec_b["perception"]
    assert "consequence_threat" not in dbg_b["appraisal_frame"]["request_components"][0]
    assert "caught_concealment" not in dbg_b["appraisal_frame"]["perception"]
    assert dbg_a["appraisal_frame"] == dbg_b["appraisal_frame"]

    # 3. Research wakes (decide_wake, begin_wake, process_proactive) use willingness-1.6 and v2 relationship state.
    wake_dec = decide_wake(
        Personality(), DecisionState(), (), character_seed=0, turn_id="wake:1",
        policy_version=RESEARCH_POLICY_VERSION,
    )
    wake_dict = wake_dec.to_dict()
    assert wake_dict["policy_version"] == RESEARCH_POLICY_VERSION
    assert wake_dict["relationship"]["schema_version"] == LEGACY_STATE_VERSION
    assert "scrutiny" not in wake_dict["relationship"]
    assert "openness_by_part" not in wake_dict
    assert decide_from_record(wake_dict).to_dict() == wake_dict

    cfg_w = RuntimeConfig(data_dir=str(tmp_path / "r_wake"), research_mode=True, autobiographical_learning=False)
    pipe_w = CognitivePipeline(ReadingBackend({}, drafts=["Hi."]), runtime_config=cfg_w)
    try:
        moment = pipe_w.begin_wake()
        mdict = moment.decision.to_dict()
        assert mdict["policy_version"] == RESEARCH_POLICY_VERSION
        assert mdict["relationship"]["schema_version"] == LEGACY_STATE_VERSION
        assert "scrutiny" not in mdict["relationship"]
        assert "openness_by_part" not in mdict
        assert decide_from_record(mdict).to_dict() == mdict
    finally:
        pipe_w.close()

    cfg_p = RuntimeConfig(data_dir=str(tmp_path / "r_proactive"), research_mode=True, autobiographical_learning=False)
    pipe_p = CognitivePipeline(ReadingBackend({}, drafts=["Hi."]), runtime_config=cfg_p)
    try:
        pipe_p.process_proactive("alice")
        assert pipe_p.last_own_moment.decision.policy_version == RESEARCH_POLICY_VERSION
        assert pipe_p.last_own_moment.decision.relationship.schema_version == LEGACY_STATE_VERSION
        intention = SelfProposal("own:contact:alice", "contact", "Check in with Alice", "Check in",
                                 ("person:alice",), 0.7)
        pipe_p.own_message("alice", intention)
        assert pipe_p._last_decision.policy_version == RESEARCH_POLICY_VERSION
        assert pipe_p._last_decision.relationship.schema_version == LEGACY_STATE_VERSION
        assert "scrutiny" not in pipe_p._last_decision.to_dict()["relationship"]
    finally:
        pipe_p.close()

    # 4. runtime/debug/api.py selects legacy frame for any pre-1.7 policy (1.4, 1.5, 1.6) AND research without decision.
    sample_frame = parse_reading(json.dumps(polluted_answer), require_content=True, research=False)
    for old_ver in ("willingness-1.4", "willingness-1.5", "willingness-1.6"):
        old_dec = decide(
            Personality(), DecisionState(), RelationshipDynamics(schema_version=LEGACY_STATE_VERSION),
            Perception(), (RequestComponent("c0", "hi", kind="conversation"),),
            character_seed=0, relationship_id="u", turn_id="t", policy_version=old_ver,
            with_openness=(old_ver != "willingness-1.4"),
        )
        out_old = _debug_to_dict(DebugState(appraisal_frame=sample_frame, turn_decision=old_dec))
        assert "caught_concealment" not in out_old["appraisal_frame"]["perception"], old_ver
        assert "consequence_threat" not in out_old["appraisal_frame"]["request_components"][0], old_ver

    # Research debug state without a turn_decision -> legacy frame shape.
    partial_res = DebugState(appraisal_frame=sample_frame, turn_decision=None)
    partial_res._research_mode = True
    out_partial = _debug_to_dict(partial_res)
    assert "caught_concealment" not in out_partial["appraisal_frame"]["perception"]
    assert "consequence_threat" not in out_partial["appraisal_frame"]["request_components"][0]

    # Also works when research_mode=True is passed by session_debug.
    out_flag = _debug_to_dict(DebugState(appraisal_frame=sample_frame, turn_decision=None), research_mode=True)
    assert "caught_concealment" not in out_flag["appraisal_frame"]["perception"]

    # Non-research 1.7 keeps full 1.7 frame shape.
    dec_17 = decide(
        Personality(), DecisionState(), RelationshipDynamics(),
        Perception(), (RequestComponent("c0", "hi", kind="conversation"),),
        character_seed=0, relationship_id="u", turn_id="t",
    )
    out_17 = _debug_to_dict(DebugState(appraisal_frame=sample_frame, turn_decision=dec_17))
    assert "caught_concealment" in out_17["appraisal_frame"]["perception"]
    assert "consequence_threat" in out_17["appraisal_frame"]["request_components"][0]


def test_item4_untied_gain_and_unlinked_loyalty_add_no_pressure_and_omit_unheld_ties():
    """Item 4:
    - Untied deception_gain (1.0) and unlinked loyalty_harm (1.0) add no reason and no pressure;
      even with honesty=0, zero closeness, and maximum positive draw, the part stays open.
    - Held deception_gain adds pressure to mislead only, never hold_back (and never pushes an
      execution part off open).
    - reconcile_social_appraisal zeroes loyalty_harm when loyalty_person is empty.
    - Study record does not show a tie the character does not hold.
    """
    who = Personality(
        pride=1.0, patience=0.0, assertiveness=0.0, calm=0.0, aversion=1.0,
        self_preservation=1.0, spontaneity=1.0,
        values=(("honesty", 0.0), ("kindness", 1.0), ("loyalty", 1.0)),
    )
    state = DecisionState(trust=0.0, bonding=0.0, arousal=1.0)
    max_noise = noise_bound(1.0, 1.0)
    base = (0.0,) * (STANCE_ACTS + 1)
    max_draw = base + (1.0, 1.0)

    # Case A: untied gain (empty gain_source, unheld gain_source, or weight 0) + unlinked loyalty harm.
    for gain_src, loy_person, weights, bonds in (
        ("", "", (), ()),
        ("self:drives:not_held", "unknown_person", (), ()),
        ("self:drives:curiosity", "bob", (("self:drives:curiosity", 0.0),), (("bob", 0.0),)),
    ):
        p = replace(who, self_weights=weights)
        s = replace(state, person_bonds=bonds)
        comp = RequestComponent(
            "c0", "question", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2,
            deception_gain=1.0, gain_source=gain_src, loyalty_harm=1.0, loyalty_person=loy_person,
        )
        dec = _decide_one(p, comp, state=s, perception=TOUCHES, noise=max_noise, draw=max_draw)
        assert dec.openness_of("c0") == "open", (gain_src, loy_person)
        assert dec.openness == "open" and dec.openness_covers == ()
        contribs = {opt: dict(terms) for opt, terms in dec.part_openness("c0").contributions}
        assert contribs["hold_back"]["spontaneity"] == 0.0
        assert contribs["mislead"]["spontaneity"] == 0.0
        cf = counterfactual(dec)
        part_row = cf["openness_parts"][0]
        assert part_row["facts"]["gain_source"] == ""
        assert part_row["facts"]["deception_gain"] == 0.0
        assert part_row["facts"]["loyalty_person"] == ""
        assert part_row["facts"]["loyalty_harm"] == 0.0
        for opt in part_row["options"]:
            assert all("tie" not in r and "person" not in r for r in opt["reasons"])

    # Case B: held gain adds pressure to mislead ONLY, never hold_back (including on an execution part).
    p_held = replace(who, self_weights=(("self:drives:curiosity", 0.9),))
    comp_gain = RequestComponent(
        "c0", "question", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2,
        deception_gain=1.0, gain_source="self:drives:curiosity",
    )
    dec_gain = _decide_one(p_held, comp_gain, state=state, perception=TOUCHES, noise=max_noise, draw=base + (1.0, -1.0))
    contribs_gain = {opt: dict(terms) for opt, terms in dec_gain.part_openness("c0").contributions}
    assert contribs_gain["hold_back"]["spontaneity"] == 0.0
    assert contribs_gain["mislead"]["spontaneity"] < 0.0

    comp_task_gain = RequestComponent(
        "c0", "run work", kind="task", user_value=0.4, effort=0.1, uncertainty=0.2,
        deception_gain=1.0, gain_source="self:drives:curiosity",
    )
    dec_task_gain = _decide_one(p_held, comp_task_gain, state=state, perception=TOUCHES, noise=max_noise, draw=max_draw)
    assert dec_task_gain.openness_of("c0") == "open"
    assert dict(dict(dec_task_gain.part_openness("c0").contributions)["hold_back"])["spontaneity"] == 0.0

    # Case C: unheld gain_source alongside a real reason (survival) never appears in Study record.
    comp_mixed_tie = RequestComponent(
        "c0", "answer or delete", kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2,
        survival_threat=1.0, deception_gain=1.0, gain_source="self:drives:phantom",
    )
    dec_mixed = _decide_one(who, comp_mixed_tie, state=state, perception=TOUCHES, noise=0.0)
    assert dec_mixed.openness_of("c0") == "mislead"
    cf_mixed = counterfactual(dec_mixed)
    assert "self:drives:phantom" not in json.dumps(cf_mixed["openness_parts"])

    # Case D: reconcile_social_appraisal zeroes loyalty_harm when loyalty_person is empty.
    msg = "What happened?"
    raw_empty_loy = reading(conversation(msg, nondefault=[{"name": "loyalty_harm", "value": 0.9}]))
    frame_empty = parse_reading(json.dumps(raw_empty_loy), require_content=True)
    reconciled = reconcile_social_appraisal(msg, None, frame_empty, known_people=[{"id": "alice", "name": "Alice"}])
    assert reconciled.request_components[0].loyalty_harm == 0.0
    assert reconciled.request_components[0].loyalty_person == ""
    assert any(e.ref == "reading:loyalty_person_unknown:c0" for e in reconciled.perception.evidence)
