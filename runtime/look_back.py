"""Ground a hindsight reading and apply it at the weight a memory carries."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from core.inference import CallCapReached, generate, response_facts
from core.inference_errors import ResearchBudgetExceeded, ResearchStudyLimit
from core.llm_content import CUT_OFF, outermost_json_object
from core.perception import backs_claim
from core.willingness import (
    POOL_STATE_VERSION,
    DecisionState, Perception, Personality, RelationshipDynamics, injury_signal,
    relationship_mood, relationship_pace, unit, update_relationship,
)
from runtime.life_history import MATERIAL_IS_DATA

LOOK_BACK_PROMPT = (
    "Read the stored episodes in light of the change in view. "
    + MATERIAL_IS_DATA
    + "The JSON data contains person, change (including the view before and after), and episodes, "
    "each with an id and text. Return one JSON object with a facts array containing one fact per episode. "
    "Each fact has episode_id (the episode's id), reading (more_hostile, less_hostile, or unchanged, "
    "according to how the person's past act reads in light of the change), and quotation "
    "(a short, substantive quote from that episode that grounds the fact). "
    "Each fact also has target_probability (how likely the act was directed at the character), "
    "hostile_intent (how likely its intent was hostile), intensity (how strong the act was), "
    "personal_significance (how much it mattered to the character), expectation_violation "
    "(how far it departed from what could be expected), and confidence (certainty of the reading). "
    "Each of those numbers is in [0, 1]."
)
LOOK_BACK_TOKENS = 2048
HINDSIGHT_WEIGHT = 0.5
READINGS = ("more_hostile", "less_hostile", "unchanged")
PERCEPTION_FIELDS = ("target_probability", "hostile_intent", "intensity", "personal_significance",
                     "expectation_violation")


def read_look_back(backend: Any, *, person: str, change: dict, episodes: list[dict]) -> dict:
    """One optional call. A whole, well-formed answer may contain withdrawn facts."""
    data = {"person": person, "change": change, "episodes": episodes}
    try:
        raw = generate(backend, "look_back", LOOK_BACK_PROMPT, json.dumps(data, ensure_ascii=False),
                       optional=True, output_tokens=LOOK_BACK_TOKENS)
    except (CallCapReached, ResearchBudgetExceeded, ResearchStudyLimit):
        raise
    except Exception as error:
        return {"status": "unavailable", "reason": type(error).__name__, "facts": []}
    response = response_facts(backend)
    parsed, problem = outermost_json_object(raw if isinstance(raw, str) else "")
    if response.get("truncated") or problem == CUT_OFF:
        return {"status": "undigested", "reason": "cut_off", "response": response, "facts": []}
    facts = _ground_facts(parsed, episodes)
    if facts is None:
        return {"status": "undigested", "reason": "malformed_answer", "response": response, "facts": []}
    return {"status": "reviewed", "response": response, "facts": facts}


def _ground_facts(answer: dict | None, episodes: list[dict]) -> list[dict] | None:
    fields = (*PERCEPTION_FIELDS, "confidence")
    excerpts = {episode["id"]: episode["text"] for episode in episodes}
    facts = {}
    raw = (answer or {}).get("facts")
    if not isinstance(raw, list) or len(raw) != len(excerpts):
        return None
    for item in raw:
        if not isinstance(item, dict):
            return None
        episode = item.get("episode_id")
        reading = item.get("reading")
        quotation = item.get("quotation", "")
        if (not isinstance(episode, str) or episode not in excerpts or episode in facts
                or reading not in READINGS or not isinstance(quotation, str)):
            return None
        numbers = {field: item.get(field) for field in fields}
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in numbers.values()):
            return None
        stood = bool(quotation.strip()) and backs_claim(quotation, excerpts[episode])
        facts[episode] = {"episode_id": episode, "reading": reading,
                          "quotation": quotation, **numbers, "stood": stood}
        if not stood:
            facts[episode]["reason"] = "quotation_not_in_episode"
    return [facts[episode] for episode in excerpts]


def apply_hindsight(facts: list[dict], previous: RelationshipDynamics, p: Personality, state: DecisionState, *,
                    standing: float, now: float, matter: str,
                    target_version: int | None = None) -> tuple[RelationshipDynamics, DecisionState]:
    """Give each grounded, changed reading its share of a live update, oldest first.

    ``previous`` is how things stand now. Hurt or trust that moved comes back in
    ``target_version`` (that of ``previous`` when not given), at the pace the relationship has
    after it. Where nothing moved, ``previous`` comes back as it was.
    """
    version = previous.schema_version if target_version is None else target_version
    # Hurt stored without pools gets them first: its slow pool is not something hindsight added.
    held = dynamics = previous.in_version(version)
    trust_held = state.trust
    for fact in facts:
        if not fact["stood"] or fact["reading"] == "unchanged":
            continue
        perception = Perception(**{name: fact[name] for name in PERCEPTION_FIELDS}, uncertainty=0.0)
        relief = 0.0
        if fact["reading"] == "less_hostile":
            relief = injury_signal(replace(perception, hostile_intent=1 - perception.hostile_intent))
            perception = Perception()
        damping = HINDSIGHT_WEIGHT * (1 - 0.5 * max(dynamics.h, dynamics.r))
        weight = damping * standing * fact["confidence"]
        updated, delta = update_relationship(dynamics, p, perception, state, elapsed=0.0, now=now,
                                             turn_id=f"{matter}:{fact['episode_id']}", hindsight_relief=relief,
                                             target_version=version)
        h = dynamics.h + weight * (updated.h - dynamics.h)
        r = dynamics.r + weight * (updated.r - dynamics.r)
        h_tail = dynamics.h_tail + weight * (updated.h_tail - dynamics.h_tail)
        r_tail = dynamics.r_tail + weight * (updated.r_tail - dynamics.r_tail)
        trust = unit(state.trust + weight * delta)
        fact.update(damping=damping, weight=weight, relief=relief,
                    before={"injury": dynamics.h, "grievance": dynamics.r, "trust": state.trust},
                    after={"injury": h, "grievance": r, "trust": trust})
        dynamics = replace(dynamics, h=h, r=r, h_tail=max(0.0, min(h, h_tail)), r_tail=max(0.0, min(r, r_tail)))
        state = replace(state, trust=trust)
    if dynamics == held and state.trust == trust_held:
        return previous, state
    arousal, valence, bonding = relationship_mood(p, previous, dynamics, state)
    state = replace(state, arousal=arousal, valence=valence, bonding=bonding)
    if version >= POOL_STATE_VERSION:
        dynamics = replace(dynamics, pace=relationship_pace(p, state))
    return dynamics, state
