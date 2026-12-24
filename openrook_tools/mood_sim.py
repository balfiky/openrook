"""Offline tables of each preset's mood, and of how a hurt fades and what a relationship is worth to that.

No model and nothing written to disk. Every number comes from the functions a
turn and a wake use (``core.mood_profile`` through ``core.emotional_engine``, and
``core.willingness.update_relationship`` through ``core.own_life.settle``), as they
are in willingness-1.14.

The mood (``--mood``):

* **The profile.** Where the mood of each shipped preset rests, how far it swings,
  how long half of the way back takes, and when it is back from the same hurt.
* **Time passing.** The largest difference between letting time pass every minute
  for a week and doing it once.

Forgiveness (``--forgiveness``):

* **The curve.** What is left of a hurt over the character's own time scale,
  beside the logarithm of time the two pools stand in for and the single
  exponential of earlier policies.
* **Grievance left.** The same in hours and days, per shipped preset and by how
  much the person means to it, with the earlier law for comparison.
* **Settling.** The largest difference between bringing the state up to date
  every minute for thirty days and doing it once.

    python3 -m openrook_tools.mood_sim   (both; or one of --mood and --forgiveness)
"""

from __future__ import annotations

import os
import sys

if not __package__:   # run as a file: its folder comes first then, and the types.py in it hides the standard one
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import math
from dataclasses import dataclass, replace

from config.presets import PRESET_ORDER
from core.emotional_engine import EmotionalEngine
from core.mood_profile import mood_profile_from_self
from core.own_life import settle
from core.willingness import (
    FAST_SCALE, FAST_SHARE, POLICY_VERSION, POOL_STATE_VERSION, SCRUTINY_STATE_VERSION, SLOW_SCALE,
    DecisionState, Personality, RelationshipDynamics, closeness, decay_injury_pools, relationship_pace,
    state_version_for,
)
from openrook_tools.talk_sim import preset_self

PRESETS = tuple(name for name in PRESET_ORDER if name != "custom")   # custom is born as steady is
START = 1_800_000_000.0
MINUTE, HOUR, DAY = 60.0, 3600.0, 86400.0
AFTER = (("1 h", HOUR), ("1 d", DAY), ("7 d", 7 * DAY), ("14 d", 14 * DAY), ("30 d", 30 * DAY))
SCALES = (0.05, 0.1, 0.25, 0.5, math.log(2), 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
# The logarithm the pools are fitted to: half is left after ln 2 time scales, as under the single
# exponential, and nothing after ten.
LOG_SPAN = 10.0
LOG_KNEE = 0.0558
EXACT = 1e-12   # how far settling every minute may be from settling once
FELT = -0.30    # a hurt as it reaches valence, before the character's own swing
NEAR = 0.05     # this close to where it rests, the mood is back


@dataclass(frozen=True)
class Relationship:
    """How things stand with one person apart from the hurt: what it is worth, from low to high."""
    worth: str
    trust: float
    bonding: float
    affinity: float = 0.0


LOW = Relationship("low", 0.2, 0.35)
DEFAULT = Relationship("default", 0.5, 0.5)   # someone new to it
HIGH = Relationship("high", 0.85, 0.7, 0.3)


def with_person(preset: str, relationship: Relationship) -> tuple[Personality, DecisionState]:
    """A shipped preset as born, and its state with that person."""
    attitudes = {"person": {"weight": relationship.affinity}} if relationship.affinity else {}
    return (Personality.from_self({**preset_self(preset), "attitudes": attitudes}, "person"),
            DecisionState(trust=relationship.trust, bonding=relationship.bonding))


def stored_hurt(personality: Personality, state: DecisionState, *, injury: float, grievance: float,
                at: float, policy: str = POLICY_VERSION) -> RelationshipDynamics:
    """A hurt of this size as a decision leaves it stored: in both pools, at the pace of the relationship.
    Before willingness-1.14, as the one number it was then."""
    version = state_version_for(policy)
    if version < POOL_STATE_VERSION:
        return RelationshipDynamics(schema_version=version, h=injury, r=grievance, updated_at=at)
    held = RelationshipDynamics.from_dict({"h": injury, "r": grievance, "updated_at": at})
    return replace(held, pace=relationship_pace(personality, state))


def log_curve(scales: float) -> float:
    """The logarithm of time, normalised: what is left of a hurt after this many time scales."""
    return max(0.0, 1.0 - math.log(1.0 + scales / LOG_KNEE) / math.log(1.0 + LOG_SPAN / LOG_KNEE))


def pool_curve(scales: float) -> float:
    """What the two pools leave of it, at the character's own pace."""
    return decay_injury_pools(1.0, 1.0 - FAST_SHARE, scales, 1.0, 1.0)[0]


def fit() -> tuple[float, float, float]:
    """How well the pools follow the logarithm from 0.01 to 15 time scales: the root mean square
    and the largest difference. And after how many time scales half of a hurt is left."""
    apart = [abs(pool_curve(step / 100) - log_curve(step / 100)) for step in range(1, 1501)]
    low, high = 0.0, LOG_SPAN
    while high - low > 1e-9:
        middle = (low + high) / 2
        low, high = (middle, high) if pool_curve(middle) > 0.5 else (low, middle)
    return math.sqrt(sum(value * value for value in apart) / len(apart)), max(apart), low


def curve_table() -> str:
    lines = ["| Time scales | Logarithm of time | Two pools | Before willingness-1.14 |", "|---:|---:|---:|---:|"]
    lines += [f"| {scales:.2f} | {log_curve(scales):.3f} | {pool_curve(scales):.3f} | {math.exp(-scales):.3f} |"
              for scales in SCALES]
    return "\n".join(lines)


def grievance_left(held: RelationshipDynamics, personality: Personality, state: DecisionState) -> list[float]:
    """The share of a grievance that is left after each time of :data:`AFTER`."""
    return [settle(held, personality, state, held.updated_at + seconds).r / held.r for _, seconds in AFTER]


def grievance_rows() -> list[dict]:
    """Per preset: under the law before willingness-1.14, then by what the relationship is worth."""
    rows = []
    for preset in PRESETS:
        personality, state = with_person(preset, DEFAULT)
        earlier = RelationshipDynamics(schema_version=SCRUTINY_STATE_VERSION, h=0.9, r=0.8, updated_at=START)
        rows.append({"character": preset, "worth": "any, before willingness-1.14", "value": None, "pace": None,
                     "left": grievance_left(earlier, personality, state)})
        for relationship in (LOW, DEFAULT, HIGH):
            personality, state = with_person(preset, relationship)
            held = stored_hurt(personality, state, injury=0.9, grievance=0.8, at=START)
            rows.append({"character": preset, "worth": relationship.worth,
                         "value": closeness(personality, state.trust, state.bonding), "pace": held.pace,
                         "left": grievance_left(held, personality, state)})
    return rows


def grievance_table(rows: list[dict]) -> str:
    lines = ["| Character | Worth of the relationship | V | Pace | " + " | ".join(name for name, _ in AFTER) + " |",
             "|---|---|---:|---:|" + "---:|" * len(AFTER)]
    for row in rows:
        numbers = ["" if row[name] is None else f"{row[name]:.2f}" for name in ("value", "pace")]
        lines.append(f"| {row['character']} | {row['worth']} | " + " | ".join(
            [*numbers, *(f"{100 * share:.0f}%" for share in row["left"])]) + " |")
    return "\n".join(lines)


def settling_error(days: int = 30) -> float:
    """The largest difference in any pool or total, looked at every hour, between a state settled
    every minute and one settled once from the start."""
    worst = 0.0
    for preset in PRESETS:
        personality, state = with_person(preset, DEFAULT)
        held = stepped = stored_hurt(personality, state, injury=0.9, grievance=0.8, at=START)
        for minute in range(1, days * 24 * 60 + 1):
            now = START + minute * MINUTE
            stepped = settle(stepped, personality, state, now)
            if minute % 60 == 0:
                once = settle(held, personality, state, now)
                worst = max(worst, *(abs(getattr(stepped, name) - getattr(once, name))
                                     for name in ("h", "r", "h_tail", "r_tail")))
    return worst


def resting_mood(preset: str) -> EmotionalEngine:
    """The mood of a shipped preset as born."""
    engine = EmotionalEngine()
    engine.set_profile(mood_profile_from_self(preset_self(preset)), initialize_valence=True)
    return engine


def mood_rows() -> list[dict]:
    """Per preset: its profile, where the hurt leaves its valence, and after how many hours it is back."""
    rows = []
    for preset in PRESETS:
        engine = resting_mood(preset)
        profile = engine.mood_profile
        engine.apply_deltas({"valence": FELT})
        lowest, minutes = engine.state.valence, 0
        while profile.home - engine.state.valence > NEAR:
            engine.decay(MINUTE)
            minutes += 1
        rows.append({"character": preset, **profile.to_dict(), "lowest": lowest, "back_hours": minutes / 60})
    return rows


def mood_table(rows: list[dict]) -> str:
    return "\n".join([
        f"| Character | Rests at | Swing | Half-life | Valence after a hurt of {FELT:.2f} | Back within {NEAR:.2f} after |",
        "|---|---:|---:|---:|---:|---:|",
        *(f"| {row['character']} | {row['home']:.2f} | ×{row['gain']:.2f} | {row['half_life_hours']:.1f} h | "
          f"{row['lowest']:.2f} | {row['back_hours']:.1f} h |" for row in rows)])


def passing_error(days: int = 7) -> float:
    """The largest difference in valence, looked at every minute, between a mood that time passes for
    every minute and one it passes for once."""
    worst = 0.0
    for preset in PRESETS:
        stepped, once = resting_mood(preset), resting_mood(preset)
        stepped.apply_deltas({"valence": FELT})
        hurt = stepped.snapshot()
        for minute in range(1, days * 24 * 60 + 1):
            stepped.decay(MINUTE)
            once.restore(hurt)
            once.decay(minute * MINUTE)
            worst = max(worst, abs(stepped.state.valence - once.state.valence))
    return worst


def mood() -> str:
    error = passing_error()
    if not error < EXACT:
        raise SystemExit(f"Time passing every minute is {error:.1e} away from passing once (limit {EXACT:.0e}).")
    return "\n".join([
        "### Where a mood rests, how far it swings and how it returns", "",
        mood_table(mood_rows()), "",
        "### Time passing every minute for a week, or once", "",
        f"The largest difference is {error:.1e} (it has to stay below {EXACT:.0e}).",
    ])


def forgiveness() -> str:
    mean, largest, half = fit()
    error = settling_error()
    if not error < EXACT:
        raise SystemExit(f"Settling every minute is {error:.1e} away from settling once (limit {EXACT:.0e}).")
    return "\n".join([
        "### How a hurt fades", "",
        f"{FAST_SHARE:.0%} of it on {FAST_SCALE} and the rest on {SLOW_SCALE} of the character's own time scale. "
        f"Against the logarithm the root mean square error is {mean:.3f} and the largest {largest:.3f}. "
        f"Half is left after {half:.3f} time scales (ln 2 is {math.log(2):.3f}).", "",
        curve_table(), "",
        "### Grievance left", "",
        grievance_table(grievance_rows()), "",
        "### Settled every minute for 30 days, or once", "",
        f"The largest difference is {error:.1e} (it has to stay below {EXACT:.0e}).",
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--mood", action="store_true", help="where each preset's mood rests, how far it swings and how it returns")
    parser.add_argument("--forgiveness", action="store_true", help="how a hurt fades")
    asked = parser.parse_args(argv)
    both = not asked.mood and not asked.forgiveness
    print("\n\n".join(show() for show, wanted in ((mood, asked.mood), (forgiveness, asked.forgiveness)) if wanted or both))


if __name__ == "__main__":
    main()
