"""How far one encounter reaches into the character (round G1).

A digest proposes changes, each with a quote. Besides that quote an entry may
say, as facts with quotations, what it is tied to: records the character holds,
and a person with stored episodes of theirs. The runtime holds every tie to its
quote; a tie that does not stand is dropped, recorded, and counts for nothing.
From the ties that stand, and from state alone, it computes the entry's
**resonance**: how strongly the interests it touches are held, how weakly the
beliefs it touches stand, and the live injury and grievance with the people it
touches. With the character's **open-mindedness** (built from settings it
already has) that decides how far one encounter can move a core number
(``runtime/developing_self.py``). What it reads also leaves a mood, through the
emotional engine, more when it resonates.

Nothing here reads the wording of the material except to hold a quotation to it
(``core.perception.backs_claim``). Which people's history the digest is shown is
chosen from state only. Research mode uses none of this.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from core.emotional_engine import EmotionalEngine
from core.perception import backs_claim
from core.willingness import Personality, RelationshipDynamics, unit

if TYPE_CHECKING:
    from runtime.own_life import SharedMood

# ---------------------------------------------------------------------------
# What the digest is shown of its history with people, in one place.
#
# Four people: the digest's input already carries the material (up to 60,000
# characters), the current self and the records; four people covers those it is
# most involved with now without letting history crowd out what it is reading.
# Three episodes each show how things went lately. 600 characters per episode
# give about a paragraph to quote. At most 4 x 3 x 600 = 7,200
# characters of history in one digest.
# ---------------------------------------------------------------------------
HISTORY_PEOPLE = 4
HISTORY_EPISODES = 3
HISTORY_EPISODE_CHARS = 600
# How fast "recently talked to" fades when the people to show are chosen: a week to half.
RECENCY_HALF_LIFE_SECONDS = 7 * 24 * 3600.0
# The fields of a self_updates entry that say what it is tied to. They are not ordinary words.
TIES_TO_RECORDS = "touches_records"
TIES_TO_PEOPLE = "touches_people"
TIE_FIELDS = (TIES_TO_RECORDS, TIES_TO_PEOPLE)

# ---------------------------------------------------------------------------
# The mood that reading leaves, in one place.
#
# At full intensity a text weighs 0.03 with no tie and 0.15 at full resonance.
# A live message at trust 0.5 weighs 0.10 to 0.225 across the shipped presets.
# ---------------------------------------------------------------------------
READING_MOOD_BASE = 0.03
READING_MOOD_SCALE = 0.12


@dataclass
class ReachContext:
    """Reading state supplied by a pipeline. Empty fields use the character's stored state."""

    live: dict[str, RelationshipDynamics] = field(default_factory=dict)
    engine: EmotionalEngine | None = None
    shared_mood: SharedMood | None = None
    source_person: str = ""
    backend: Any = None


def openness(p: Personality) -> float:
    """How open-minded the character is, from settings it already has (no new trait).

    ``0.35 * curiosity + 0.25 * (1 - pride) + 0.20 * curiosity drive + 0.20 * (1 - caution drive)``,
    with the trait ``curious`` and the disposition ``pride`` as authored and the drives as learned.
    Shipped presets: Sharp operator 0.4500 (the most stubborn), Sensitive realist 0.5450, Steady
    companion (and Custom, which starts from it) 0.5500, Warm mentor 0.6000, Research partner 0.7095
    (the most open): a spread of 0.26, so the starting weights stand.
    ``compute_influence_weight`` separately uses the curiosity drive.
    """
    curiosity_drive = unit(max(0.0, p.value("self:drives:curiosity")))
    caution_drive = unit(max(0.0, p.value("self:drives:caution")))
    return unit(0.35 * p.curiosity + 0.25 * (1 - p.pride) + 0.20 * curiosity_drive + 0.20 * (1 - caution_drive))


def combine(terms: list[float]) -> float:
    """One resonance from several ties: each closes its share of what is left, so they never add past 1.

    No tie: 0. One moderately held interest (strength 0.5): 0.5. A weak belief
    (it stands at 0.3, so its term is 0.7) and a live hurt (0.5): 1 - 0.3 * 0.5 = 0.85.
    """
    left = 1.0
    for term in terms:
        left *= 1.0 - unit(term)
    return unit(1.0 - left)


def record_term(domain: str, held: dict | None) -> float:
    """What touching one held record can stir.

    An interest: how strongly it is held. Anything else (an opinion, a value, a
    taste): how weakly it stands, ``1 - standing``. A core number stands like an
    authored record of its own value (``DevelopingSelf.held``). Something not held
    (a slow-lane observation still waiting) stirs nothing.
    """
    if held is None:
        return 0.0
    if domain == "interests":
        return unit(held["strength"])
    return unit(1.0 - held["standing"])


def person_term(dynamics: RelationshipDynamics) -> float:
    """What touching a person can stir: the live injury or grievance with them, whichever is larger."""
    return unit(max(dynamics.h, dynamics.r))


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _entries(raw: dict, field: str) -> list:
    given = raw.get(field)
    return given if isinstance(given, list) else ([given] if field in raw else [])


def proposal_reach(raw: Any, *, shown: dict[str, tuple[str, str]], sources: list[str],
                   history: dict[str, dict], held: Callable[[str, str], dict | None]) -> dict:
    """The ties of one entry, each held to its quotation, and the resonance of those that stand.

    ``shown`` maps the record ids the digest was shown to ``(domain, key)``;
    ``sources`` is what a quotation from the material may come from; ``history``
    maps each person the digest was shown to their episodes (id to the text
    shown) and their relationship state. A tie that does not stand says why and
    adds nothing. The entry itself is judged on its own evidence elsewhere.
    """
    ties: list[dict] = []
    terms: list[dict] = []
    if not isinstance(raw, dict):
        return {"resonance": 0.0, "terms": terms, "ties": ties}
    counted_records: set[str] = set()
    counted_people: set[str] = set()
    for entry in _entries(raw, TIES_TO_RECORDS):
        identifier = entry.get("record") if isinstance(entry, dict) else None
        quote = _text(entry.get("evidence")) if isinstance(entry, dict) else ""
        tie = {"kind": "record", "record": identifier if isinstance(identifier, str) else "",
               "evidence": quote, "stood": False}
        ties.append(tie)
        if not isinstance(identifier, str) or not quote:
            tie["why"] = "malformed"
            continue
        if identifier not in shown:
            tie["why"] = "record_not_shown"
            continue
        if not any(backs_claim(quote, source) for source in sources):
            tie["why"] = "evidence_not_in_material"
            continue
        tie["stood"] = True
        if identifier in counted_records:
            continue
        counted_records.add(identifier)
        domain, key = shown[identifier]
        state = held(domain, key)
        terms.append({"kind": "record", "record": identifier, "domain": domain, "key": key,
                      **(state or {"strength": None, "standing": None}), "term": record_term(domain, state)})
    for entry in _entries(raw, TIES_TO_PEOPLE):
        person = entry.get("person_id") if isinstance(entry, dict) else None
        quote = _text(entry.get("evidence")) if isinstance(entry, dict) else ""
        episodes = entry.get("episode_ids") if isinstance(entry, dict) else None
        identifiers = [item for item in episodes if isinstance(item, str)] if isinstance(episodes, list) else []
        tie = {"kind": "person", "person": person if isinstance(person, str) else "",
               "episodes": list(dict.fromkeys(identifiers)), "evidence": quote, "stood": False}
        ties.append(tie)
        if not isinstance(person, str) or not identifiers or len(identifiers) != len(episodes) or not quote:
            tie["why"] = "malformed"
            continue
        known = history.get(person)
        if known is None:
            tie["why"] = "person_not_shown"
            continue
        if any(item not in known["episodes"] for item in episodes):
            tie["why"] = "episode_not_shown"
            continue
        if not all(backs_claim(quote, known["episodes"][item]) for item in episodes):
            tie["why"] = "evidence_not_in_episode"
            continue
        tie["stood"] = True
        if person in counted_people:
            continue
        counted_people.add(person)
        dynamics = known["dynamics"]
        terms.append({"kind": "person", "person": person, "injury": dynamics.h,
                      "grievance": dynamics.r, "term": person_term(dynamics)})
    return {"resonance": combine([item["term"] for item in terms]), "terms": terms, "ties": ties}


# ---------------------------------------------------------------------------
# The people it knows, as a wake reads them
# ---------------------------------------------------------------------------


def chosen_people(people: list[dict], now: float) -> list[dict]:
    """The order in which people's history is shown, from state only: the live hurt with them and how
    recently they talked, combined so either can bring a person forward
    (``1 - (1 - max(injury, grievance)) * (1 - recency)``). Nothing about the material counts."""
    def salience(item: dict) -> float:
        age = max(0.0, now - item["last_exchange_at"])
        recency = math.pow(0.5, age / RECENCY_HALF_LIFE_SECONDS)
        return 1.0 - (1.0 - person_term(item["dynamics"])) * (1.0 - recency)

    return sorted(people, key=lambda item: (-salience(item), item["person"]))


# ---------------------------------------------------------------------------
# The mood reading leaves
# ---------------------------------------------------------------------------


def reading_tone(value: Any) -> dict | None:
    """Arousal and valence describe the kind of tone, as in a live reading."""
    if not isinstance(value, dict):
        return None
    tone = {}
    for name in ("arousal", "valence", "intensity"):
        number = value.get(name)
        if type(number) not in (int, float) or not 0 <= number <= 1:
            return None
        tone[name] = float(number)
    return tone


def reading_weight(intensity: float, resonance: float) -> float:
    """How strongly what it read pulls its mood, before the engine's contagion factor."""
    return unit(intensity) * (READING_MOOD_BASE + READING_MOOD_SCALE * unit(resonance))


def move_mood(engine: EmotionalEngine, tone: dict, resonance: float) -> dict:
    """Move the character's one mood by what it read, through the emotional engine, and say how.

    The weight says nothing about the character's calm, so its own swing (``gain``) applies here.
    """
    weight = reading_weight(tone["intensity"], resonance)
    with engine.lock:
        before = engine.mood()
        engine.apply_contagion(tone["arousal"], tone["valence"], weight, gain=True)
        after = engine.mood()
    return {"status": "moved", "tone": dict(tone), "resonance": unit(resonance),
            "weight": weight, "base": READING_MOOD_BASE, "scale": READING_MOOD_SCALE,
            "before": before, "after": after}
