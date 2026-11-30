"""Offline tables of the character's own life: what it does with a moment, and when it turns away.

No model and nothing written to disk. Both tables come from the real decision
function (``core.willingness.decide``) over the options the runtime builds
(``core.own_life.wake_options``, ``core.self_intent.conversation_proposals``),
with seeded draws at each character's own spontaneity.

* **Own moments.** Per character and state: the share of wakes that come to
  nothing, rest, reflect, pursue and contact.
* **Turning away.** Per character and what it holds against a person: the share
  of that person's messages it answers, says nothing to (``withhold``) and ends
  the conversation over (``leave``); then the same after time has passed and
  after a repair, to show that it wears off through the modelled state.

    python3 -m openrook_tools.life_sim
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import random
from pathlib import Path

from config.loader import load_config
from core.own_life import ACTIONS, BACKLOG, FOLLOW_UP, GRIEVANCE, Matter, Person, action_of, decide_wake, own_matters, settle, wake_options
from core.self_intent import conversation_proposals
from core.willingness import (
    DecisionState, Perception, Personality, RelationshipDynamics, RequestComponent, decide, draw_size,
    turning_away, update_relationship,
)
from runtime.developing_self import birth_state

# The packaged default at birth, and the same character with a few settings changed.
CHARACTERS = {
    "packaged default": {},
    "assertive and curious": {"assertiveness": 0.95, "curious": 0.95},
    "reserved, little attachment": {"assertiveness": 0.3, "curious": 0.35, "attachment": 0.05, "warm": 0.2},
    "proud, slow to forgive": {"pride": 0.95, "forgiveness": 0.1, "patience": 0.25},
    "meek, avoids confrontation": {"pride": 0.15, "assertiveness": 0.1, "patience": 0.3, "forgiveness": 0.4},
}
DAY = 86400.0
FRIEND = "web:friend:chat"
# (name, energy, hours since the friend last wrote, injury, grievance, waiting experiences, open matter, tools,
#  how many times each of its subjects was already taken up today)
STATES = (
    ("rested, nobody it knows", 1.0, None, 0.0, 0.0, 0, False, True),
    ("the same, each subject taken up once today", 1.0, None, 0.0, 0.0, 0, False, True, 1.0),
    ("the same, each subject taken up twice today", 1.0, None, 0.0, 0.0, 0, False, True, 2.0),
    ("a friend silent for two days, subjects taken up twice", 1.0, 48.0, 0.0, 0.0, 0, False, True, 2.0),
    ("rested, a friend wrote an hour ago", 1.0, 1.0, 0.0, 0.0, 0, False, True),
    ("rested, a friend silent for two days", 1.0, 48.0, 0.0, 0.0, 0, False, True),
    ("the same, with no tools", 1.0, 48.0, 0.0, 0.0, 0, False, False),
    ("three experiences not yet digested", 1.0, 1.0, 0.0, 0.0, 3, False, True),
    ("it left something open with the friend", 1.0, 6.0, 0.0, 0.0, 0, True, True),
    ("the friend mistreated it (injury 0.7, grievance 0.5)", 1.0, 6.0, 0.7, 0.5, 0, False, True),
    ("tired (energy 0.25)", 0.25, 48.0, 0.0, 0.0, 1, False, True),
    ("exhausted (energy 0.08)", 0.08, 48.0, 0.0, 0.0, 1, False, True),
)
# What it holds against the person who writes: (name, injury, grievance).
STRAINS = (("nothing", 0.0, 0.0), ("a slight (0.2, 0.1)", 0.2, 0.1), ("mistreated (0.6, 0.4)", 0.6, 0.4),
           ("badly mistreated (0.9, 0.8)", 0.9, 0.8))


def character(name: str) -> dict:
    """The packaged default as it is born, with the named settings changed."""
    config = load_config(Path(__file__).resolve().parents[1] / "config")
    soul = copy.deepcopy(config.soul)
    for key, value in CHARACTERS[name].items():
        home = next(group for group in (soul.dispositions, soul.drives, soul.initial_traits)
                    if key in group or group is soul.initial_traits)
        home[key] = value
    return birth_state(soul)


def _draws(rng: random.Random, size: int) -> tuple[float, ...]:
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(size))


def own_moments(name: str, wakes: int = 2000, seed: int = 20261201) -> list[dict]:
    """Per state: the share of wakes that come to each of the five things."""
    me = character(name)
    personality = Personality.from_self(me, "")
    rng = random.Random(seed)
    rows = []
    for label, energy, hours, injury, grievance, waiting, open_matter, tools, *more in STATES:
        state = DecisionState(energy=energy)
        matters = list(own_matters(me, {}, energy))
        taken_up = {matter.id: more[0] for matter in matters} if more else {}
        matters += [Matter(f"backlog:{i}", BACKLOG, f"episode {i}", 1.0) for i in range(waiting)]
        people = ()
        if hours is not None:
            people = (Person(FRIEND, "friend", RelationshipDynamics(h=injury, r=grievance), 0.6,
                             absence=hours * 3600),)
            if open_matter:
                matters.append(Matter("follow_up:friend:1:c0", FOLLOW_UP, "what it put off", 0.6, person=FRIEND))
            if injury or grievance:
                matters.append(Matter(f"grievance:{FRIEND}", GRIEVANCE, "what was done to it",
                                      max(injury, grievance), person=FRIEND))
        options = wake_options(me, tuple(matters), people, state, tools=tools, taken_up=taken_up)
        counts = dict.fromkeys(ACTIONS, 0)
        for index in range(wakes):
            decision = decide_wake(personality, state, options, character_seed=0, turn_id=f"wake:{index}",
                                   draw=_draws(rng, draw_size(0, len(options))))
            counts[action_of(decision)] += 1
        plain = action_of(decide_wake(personality, state, options, character_seed=0, turn_id="wake:plain",
                                      draw=(0.0,) * draw_size(0, len(options))))
        rows.append({"state": label, "without_noise": plain, **{k: v / wakes for k, v in counts.items()}})
    return rows


def _message_outcome(me: dict, relationship: RelationshipDynamics, rng: random.Random, turns: int) -> dict:
    """An ordinary friendly message from the person, decided ``turns`` times: answered, unanswered or left."""
    personality = Personality.from_self(me, "person")
    state = DecisionState(energy=0.9)
    component = RequestComponent("c0", "an ordinary remark", "conversation", user_value=0.3, effort=0.1,
                                 uncertainty=0.2)
    proposals = conversation_proposals(me, {}, (component,), state.energy,
                                       turn_away=turning_away(personality, state, relationship))
    # Its own subjects are left out, so the table shows only what feelings do.
    proposals = tuple(p for p in proposals if p.kind in {"withhold", "leave"})
    # The message is not the first of the exchange: the stance the character already holds toward
    # this person is the one this state gives (found without a random element, then kept).
    for _ in range(3):
        settled = decide(personality, state, relationship, Perception(affiliation=0.3), (component,),
                         character_seed=0, relationship_id="person", turn_id="before", proposals=proposals,
                         draw=(0.0,) * draw_size(1, len(proposals)))
        relationship = replace(relationship, previous_stance=settled.stance)
    counts = {"answered": 0, "withhold": 0, "leave": 0, "declined": 0}
    for index in range(turns):
        decision = decide(personality, state, relationship, Perception(affiliation=0.3), (component,),
                          character_seed=0, relationship_id="person", turn_id=str(index), proposals=proposals,
                          draw=_draws(rng, draw_size(1, len(proposals))))
        chosen = decision.selected_intention
        if chosen is not None:
            counts[chosen.kind] += 1
        elif decision.grants:
            counts["answered"] += 1
        else:
            counts["declined"] += 1
    return {key: value / turns for key, value in counts.items()}


def turning(name: str, turns: int = 2000, seed: int = 20261201) -> list[dict]:
    """Per strain: now, after a day, after a week, and after a credible repair."""
    me = character(name)
    personality = Personality.from_self(me, "person")
    rng = random.Random(seed)
    rows = []
    for label, injury, grievance in STRAINS:
        now = RelationshipDynamics(h=injury, r=grievance, updated_at=1.0)
        state = DecisionState(energy=0.9)
        repaired, _ = update_relationship(
            now, personality, Perception(repair_attempt=1.0, repair_credibility=0.9, repair_relevance=0.9,
                                         uncertainty=0.1, affiliation=0.6),
            state, elapsed=0.0, now=2.0, turn_id="repair")
        stages = {"now": now, "a day later": settle(now, personality, state, 1.0 + DAY),
                  "a week later": settle(now, personality, state, 1.0 + 7 * DAY), "after a repair": repaired}
        for stage, relationship in stages.items():
            rows.append({"held": label, "when": stage, "injury": relationship.h, "grievance": relationship.r,
                         **_message_outcome(me, relationship, rng, turns)})
    return rows


def _percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def report(wakes: int, seed: int) -> str:
    lines = []
    for name in CHARACTERS:
        lines += [f"### Own moments: {name}", "",
                  "| State | Without the random element | Nothing | Rest | Reflect | Pursue | Contact |",
                  "|---|---|---|---|---|---|---|"]
        for row in own_moments(name, wakes, seed):
            lines.append(f"| {row['state']} | {row['without_noise']} | " + " | ".join(
                _percent(row[key]) for key in ACTIONS) + " |")
        lines.append("")
    for name in CHARACTERS:
        lines += [f"### Turning away: {name}", "",
                  "| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in turning(name, wakes, seed):
            lines.append(f"| {row['held']} | {row['when']} | {row['injury']:.2f} | {row['grievance']:.2f} | "
                         + " | ".join(_percent(row[key]) for key in ("answered", "withhold", "leave", "declined")) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--wakes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    print(f"{args.wakes} draws per row, seed {args.seed}.\n")
    print(report(args.wakes, args.seed))


if __name__ == "__main__":
    main()
