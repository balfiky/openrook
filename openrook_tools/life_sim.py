"""Offline tables of the character's own life: what it does with a moment, and when it turns away.

No model and nothing written to disk. The tables come from the real decision
function (``core.willingness.decide``) over the options the runtime builds
(``core.own_life.wake_options``, ``core.self_intent.conversation_proposals``),
with seeded draws at each character's own spontaneity.

* **Own moments.** Per character and state: the share of wakes that come to
  nothing, reflect, pursue and contact (and rest, for an earlier policy).
* **Turning away.** Per character and what it holds against a person: the share
  of that person's messages it answers, says nothing to (``withhold``) and ends
  the conversation over (``leave``); then the same after time has passed and
  after a repair, to show that it wears off through the modelled state.
* **Days (``--day``).** Per preset, ten days of wakes on which nothing else
  happens, alone and with a friend who never answers: how often a day it does
  each thing, and how many tool actions that makes.
* **After a chat (``--after-chat``).** Per preset (and each ``--soul`` file) and
  per interval between wakes: when it first writes to a friend it has just
  spoken with, or (``--stranger``) to someone it can reach who has never
  written, and what follows while nobody answers.

``--policy`` names the policy that decides, the current one by default. From
willingness-1.14 on a character's mood is its own and it does not tire: its mood
is at rest in every state, except the last rows of its own moments, where it is
low. For an earlier policy those rows are of a character that is tired.

    python3 -m openrook_tools.life_sim
    python3 -m openrook_tools.life_sim --day
    python3 -m openrook_tools.life_sim --after-chat
"""

from __future__ import annotations

import os
import sys

if not __package__:   # run as a file: its folder comes first then, and the types.py in it hides the standard one
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import copy
from dataclasses import dataclass, replace
import math
import random
from pathlib import Path

from config.loader import load_config
from core.emotional_engine import ENERGY_RECOVERY_RATE
from core.own_life import (
    ACTIONS, BACKLOG, ENERGY_USE, FOLLOW_UP, GRIEVANCE, REST_RECOVERY, Matter, Person, about_something_open, action_of,
    decide_wake, matter_of, own_matters, sated, settle, time_apart, wake_options,
)
from core.policy_versions import PolicyFeature, has_policy_feature, versions_with_feature
from core.self_intent import conversation_proposals
from core.willingness import (
    POLICY_VERSION, DecisionState, Perception, Personality, RelationshipDynamics, RequestComponent, SelfProposal,
    decide, draw_size, state_version_for, turning_away, update_relationship,
)
from openrook_tools.mood_sim import stored_hurt
from openrook_tools import talk_sim
from openrook_tools.talk_sim import LOW_MOOD, MELANCHOLIC, preset_self, presets, state_of
from pipeline.own_life import MESSAGE, OWN_ACTIONS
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
WAKE = 900.0                       # the owner's interval as shipped (life_wake_interval_seconds)
WAKES_A_DAY = int(DAY // WAKE)
START = 1_800_000_000.0
FRIEND = "web:friend:chat"
INTERVALS = (5, 15, 60)            # minutes between wakes, for the hours after a chat


@dataclass(frozen=True)
class Moment:
    """The state one wake finds the character in."""
    name: str
    hours: float | None = None     # since the friend last wrote; None where it knows nobody
    injury: float = 0.0
    grievance: float = 0.0
    waiting: int = 0               # experiences not yet digested
    open_matter: bool = False
    tools: bool = True
    taken_up: float = 0.0          # how many times each of its subjects was already taken up today
    below: float = 0.0             # how far its mood is below where it rests
    energy: float = 1.0            # before willingness-1.14


STATES = (
    Moment("rested, nobody it knows"),
    Moment("the same, each subject taken up once today", taken_up=1.0),
    Moment("the same, each subject taken up twice today", taken_up=2.0),
    Moment("a friend silent for two days, subjects taken up twice", 48.0, taken_up=2.0),
    Moment("rested, a friend wrote an hour ago", 1.0),
    Moment("rested, a friend silent for two days", 48.0),
    Moment("the same, with no tools", 48.0, tools=False),
    Moment("three experiences not yet digested", 1.0, waiting=3),
    Moment("it left something open with the friend", 6.0, open_matter=True),
    Moment("the friend mistreated it (injury 0.7, grievance 0.5)", 6.0, 0.7, 0.5),
)
LOW = (
    Moment("low mood, nobody it knows", below=LOW_MOOD),
    Moment("low mood, each subject taken up once today", taken_up=1.0, below=LOW_MOOD),
    Moment("low mood, a friend silent for two days, one experience waiting", 48.0, waiting=1, below=LOW_MOOD),
)
TIRED = (   # before willingness-1.14
    Moment("tired (energy 0.25)", 48.0, waiting=1, energy=0.25),
    Moment("exhausted (energy 0.08)", 48.0, waiting=1, energy=0.08),
)
# What it holds against the person who writes: (name, injury, grievance).
STRAINS = (("nothing", 0.0, 0.0), ("a slight (0.2, 0.1)", 0.2, 0.1), ("mistreated (0.6, 0.4)", 0.6, 0.4),
           ("badly mistreated (0.9, 0.8)", 0.9, 0.8))


def tires(policy: str) -> bool:
    """Whether a character has a reserve of energy under this policy, as before willingness-1.14."""
    return not has_policy_feature(policy, PolicyFeature.NO_ENERGY)


def choices(policy: str = POLICY_VERSION) -> tuple[str, ...]:
    """What a wake can come to under this policy: resting only where a character tires."""
    return tuple(action for action in ACTIONS if action != "rest" or tires(policy))


def states(policy: str = POLICY_VERSION) -> tuple[Moment, ...]:
    return (*STATES, *(TIRED if tires(policy) else LOW))


def characters(policy: str = POLICY_VERSION) -> tuple[str, ...]:
    """Whom the tables show: the default and its variants, and the preset whose mood rests lowest."""
    return tuple(CHARACTERS) if tires(policy) else (*CHARACTERS, MELANCHOLIC)


def character(name: str) -> dict:
    """The packaged default as it is born, with the named settings changed; any other name is a shipped preset."""
    if name not in CHARACTERS:
        return preset_self(name)
    config = load_config(Path(__file__).resolve().parents[1] / "config")
    soul = copy.deepcopy(config.soul)
    for key, value in CHARACTERS[name].items():
        home = next(group for group in (soul.dispositions, soul.drives, soul.initial_traits)
                    if key in group or group is soul.initial_traits)
        home[key] = value
    return birth_state(soul)


def _draws(rng: random.Random, size: int) -> tuple[float, ...]:
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(size))


def own_moments(name: str, wakes: int = 2000, seed: int = 20261201, policy: str = POLICY_VERSION) -> list[dict]:
    """Per state: the share of wakes that come to each thing."""
    me = character(name)
    personality = Personality.from_self(me, "")
    rng = random.Random(seed)
    rows = []
    for moment in states(policy):
        state = state_of(me, policy, energy=moment.energy, below=moment.below)
        matters = list(own_matters(me, {}, state.energy, policy_version=policy))
        taken_up = {matter.id: moment.taken_up for matter in matters}
        matters += [Matter(f"backlog:{i}", BACKLOG, f"episode {i}", 1.0) for i in range(moment.waiting)]
        people = ()
        if moment.hours is not None:
            held = RelationshipDynamics(schema_version=state_version_for(policy), h=moment.injury, r=moment.grievance)
            people = (Person(FRIEND, "friend", held, 0.6, absence=moment.hours * 3600),)
            if moment.open_matter:
                matters.append(Matter("follow_up:friend:1:c0", FOLLOW_UP, "what it put off", 0.6, person=FRIEND))
            if moment.injury or moment.grievance:
                matters.append(Matter(f"grievance:{FRIEND}", GRIEVANCE, "what was done to it",
                                      max(moment.injury, moment.grievance), person=FRIEND))
        options = wake_options(me, tuple(matters), people, state, tools=moment.tools, taken_up=taken_up,
                               policy_version=policy)
        counts = dict.fromkeys(ACTIONS, 0)
        for index in range(wakes):
            decision = decide_wake(personality, state, options, character_seed=0, turn_id=f"wake:{index}",
                                   draw=_draws(rng, draw_size(0, len(options), policy_version=policy)),
                                   policy_version=policy)
            counts[action_of(decision)] += 1
        plain = action_of(decide_wake(personality, state, options, character_seed=0, turn_id="wake:plain",
                                      draw=(0.0,) * draw_size(0, len(options), policy_version=policy),
                                      policy_version=policy))
        rows.append({"state": moment.name, "without_noise": plain, **{k: v / wakes for k, v in counts.items()}})
    return rows


def days_of_wakes(name: str, *, friend: bool, days: int = 10, seed: int = 20261201,
                  policy: str = POLICY_VERSION) -> dict[str, float]:
    """What a day of the character's own holds when nothing else happens, as the mean of ``days`` days in a row.

    Every wake counts once under what it came to. A pursuit carries out as many tool
    actions as the owner's setting allows as shipped, fewer where the energy of an earlier
    policy ends it. The ``friend`` last wrote as the first day begins and answers nothing.
    Writing takes a second decision with that person, which may be not to write; that one
    is not made here, so there can be fewer messages than ``contact`` says.
    """
    me = character(name)
    personality = Personality.from_self(me, "")
    rng = random.Random(seed)
    counts = dict.fromkeys(ACTIONS, 0)
    taken: dict[str, list[float]] = {}
    energy, resting, unanswered, wrote, tool_actions = 1.0, False, 0, None, 0
    for index in range(days * WAKES_A_DAY):
        now = START + index * WAKE
        if index and tires(policy):
            energy = min(1.0, energy + WAKE / 3600 * ENERGY_RECOVERY_RATE * (REST_RECOVERY if resting else 1.0))
        state = state_of(me, policy, energy=energy)
        people = (Person(FRIEND, "friend", RelationshipDynamics(schema_version=state_version_for(policy)), 0.6,
                         absence=index * WAKE, unanswered=unanswered,
                         own_message_age=None if wrote is None else now - wrote),) if friend else ()
        options = wake_options(me, own_matters(me, {}, state.energy, policy_version=policy), people, state,
                               tools=True, taken_up={matter: sated(times, now) for matter, times in taken.items()},
                               policy_version=policy)
        decision = decide_wake(personality, state, options, character_seed=0, turn_id=f"day:{index}",
                               draw=_draws(rng, draw_size(0, len(options), policy_version=policy)),
                               policy_version=policy)
        action, chosen = action_of(decision), decision.selected_intention
        counts[action] += 1
        resting = action == "rest"
        if action in ("nothing", "rest"):
            continue
        times = OWN_ACTIONS if action == "pursue" else 1
        if tires(policy):
            each = ENERGY_USE * chosen.effort
            times = min(times, int(energy // each))
            energy -= each * times
        if action == "pursue":
            tool_actions += times
        elif action == "contact":
            unanswered, wrote = unanswered + 1, now
        taken.setdefault(matter_of(chosen), []).append(now)
    return {**{key: count / days for key, count in counts.items()}, "tool_actions": tool_actions / days}


def _writes(me: dict, person: Person, intention: SelfProposal, state: DecisionState, rng: random.Random,
            policy: str) -> bool:
    """Whether the second decision, made with this person, sends what a wake chose to write to them.

    It is the decision of ``pipeline/own_life.py::own_message`` for a ``contact``.
    """
    felt = Personality.from_self(me, person.name)
    if has_policy_feature(policy, PolicyFeature.TIME_APART) and not about_something_open(intention):
        state = replace(state, time_apart=time_apart(person))
    message = RequestComponent(
        MESSAGE, intention.content, "conversation", user_value=0.1, character_value=intention.character_value,
        character_cost=intention.character_cost, character_urgency=intention.urgency, effort=intention.effort,
        uncertainty=intention.uncertainty, evidence_refs=intention.evidence_refs)
    decision = decide(felt, state, person.dynamics, Perception(), (message,), character_seed=0,
                      relationship_id=person.name, turn_id="message", scope="self",
                      draw=_draws(rng, draw_size(1, 0, policy_version=policy)), policy_version=policy)
    return decision.permits(MESSAGE) and not decision.chosen_silence


def after_chat(me: dict, rng: random.Random, *, minutes: float = WAKE / 60, hours: float = 24.0, trust: float = 0.6,
               stranger: bool = False, policy: str = POLICY_VERSION) -> dict:
    """The hours after a chat in which the friend stays silent: when it wrote to them, and how often it pursued something.

    It wakes every so many ``minutes``, the first time at any point of that. ``stranger``: nobody has
    written yet, neither they nor it, and what is counted is the time since it could first reach them.
    """
    state = state_of(me, policy, trust=trust)
    personality = Personality.from_self(me, "")
    matters = own_matters(me, {}, state.energy, policy_version=policy)
    held = RelationshipDynamics(schema_version=state_version_for(policy))
    taken: dict[str, list[float]] = {}
    wrote, pursuits = [], 0
    at = rng.uniform(0.0, 60 * minutes)
    while at < 3600 * hours:
        person = Person(FRIEND, "friend", held, trust, absence=0.0 if stranger else at, spoken=not stranger,
                        unanswered=len(wrote), own_message_age=at - wrote[-1] if wrote else None)
        options = wake_options(me, matters, (person,), state, tools=True,
                               taken_up={matter: sated(times, at) for matter, times in taken.items()},
                               policy_version=policy)
        decision = decide_wake(personality, state, options, character_seed=0, turn_id="wake",
                               draw=_draws(rng, draw_size(0, len(options), policy_version=policy)),
                               policy_version=policy)
        action, chosen = action_of(decision), decision.selected_intention
        sent = action == "contact" and _writes(me, person, chosen, state, rng, policy)
        if sent:
            wrote.append(at)
        pursuits += action == "pursue"
        if sent or action not in ("nothing", "contact"):
            taken.setdefault(matter_of(chosen), []).append(at)
        at += 60 * minutes
    return {"wrote": [moment / 3600 for moment in wrote], "pursuits": pursuits * 24 / hours}


def after_chats(name: str, me: dict, minutes: float, *, chats: int = 40, hours: float = 24.0, seed: int = 20261201,
                stranger: bool = False, policy: str = POLICY_VERSION) -> dict:
    """The same for ``chats`` chats: the first message, and the second where there was one."""
    rng = random.Random(f"{seed}|{name}|{minutes}|{stranger}|{policy}")
    runs = [after_chat(me, rng, minutes=minutes, hours=hours, stranger=stranger, policy=policy,
                       trust=0.5 if stranger else 0.6) for _ in range(chats)]
    first = sorted(run["wrote"][0] if run["wrote"] else math.inf for run in runs)
    gaps = [run["wrote"][1] - run["wrote"][0] if len(run["wrote"]) > 1 else math.inf
            for run in runs if run["wrote"]]
    return {"character": name, "minutes": minutes, "within_30m": sum(at <= 0.5 for at in first) / chats,
            "median": first[chats // 2], "second_2h": sum(gap <= 2 for gap in gaps) / max(1, len(gaps)),
            "second_6h": sum(gap <= 6 for gap in gaps) / max(1, len(gaps)),
            "messages": sum(len(run["wrote"]) for run in runs) / chats, "most": max(len(run["wrote"]) for run in runs),
            "pursuits": sum(run["pursuits"] for run in runs) / chats}


def after_chat_row(row: dict) -> str:
    first = "never" if math.isinf(row["median"]) else f"{row['median']:.1f} h"
    return (f"| {row['character']} | {row['minutes']} min | {_percent(row['within_30m'])} | {first} | "
            f"{_percent(row['second_2h'])} | {_percent(row['second_6h'])} | {row['messages']:.1f} | {row['most']} | "
            f"{row['pursuits']:.1f} |")


def after_chat_table(chats: int, seed: int = 20261201, policy: str = POLICY_VERSION, *, souls: tuple[str, ...] = (),
                     stranger: bool = False) -> str:
    """When it writes to someone who then stays silent, per character and interval between wakes."""
    lines = ["| Character | Wakes every | First message within 30 min | First message (median) | Second within 2 h | "
             "Second within 6 h | Messages in 24 h | Most | Pursuits a day |", "|---|---|" + "---:|" * 7]
    lines += [after_chat_row(after_chats(name, me, minutes, chats=chats, seed=seed, stranger=stranger, policy=policy))
              for name, me in talk_sim.characters(souls, policy).items() for minutes in INTERVALS]
    return "\n".join(lines)


def _message_outcome(me: dict, relationship: RelationshipDynamics, rng: random.Random, turns: int,
                     policy: str) -> dict:
    """An ordinary friendly message from the person, decided ``turns`` times: answered, unanswered or left."""
    personality = Personality.from_self(me, "person")
    state = state_of(me, policy, energy=0.9)
    component = RequestComponent("c0", "an ordinary remark", "conversation", user_value=0.3, effort=0.1,
                                 uncertainty=0.2)
    proposals = conversation_proposals(me, {}, (component,), state.energy,
                                       turn_away=turning_away(personality, state, relationship),
                                       valence=state.valence, policy_version=policy)
    # Its own subjects are left out, so the table shows only what feelings do.
    proposals = tuple(p for p in proposals if p.kind in {"withhold", "leave"})
    # The message is not the first of the exchange: the stance the character already holds toward
    # this person is the one this state gives (found without a random element, then kept).
    for _ in range(3):
        settled = decide(personality, state, relationship, Perception(affiliation=0.3), (component,),
                         character_seed=0, relationship_id="person", turn_id="before", proposals=proposals,
                         draw=(0.0,) * draw_size(1, len(proposals), policy_version=policy), policy_version=policy)
        relationship = replace(relationship, previous_stance=settled.stance)
    counts = {"answered": 0, "withhold": 0, "leave": 0, "declined": 0}
    for index in range(turns):
        decision = decide(personality, state, relationship, Perception(affiliation=0.3), (component,),
                          character_seed=0, relationship_id="person", turn_id=str(index), proposals=proposals,
                          draw=_draws(rng, draw_size(1, len(proposals), policy_version=policy)),
                          policy_version=policy)
        chosen = decision.selected_intention
        if chosen is not None:
            counts[chosen.kind] += 1
        elif decision.grants:
            counts["answered"] += 1
        else:
            counts["declined"] += 1
    return {key: value / turns for key, value in counts.items()}


def turning(name: str, turns: int = 2000, seed: int = 20261201, policy: str = POLICY_VERSION) -> list[dict]:
    """Per strain: now, after a day, after a week, and after a credible repair."""
    me = character(name)
    personality = Personality.from_self(me, "person")
    rng = random.Random(seed)
    rows = []
    for label, injury, grievance in STRAINS:
        state = state_of(me, policy, energy=0.9)
        now = stored_hurt(personality, state, injury=injury, grievance=grievance, at=1.0, policy=policy)
        repaired, _ = update_relationship(
            now, personality, Perception(repair_attempt=1.0, repair_credibility=0.9, repair_relevance=0.9,
                                         uncertainty=0.1, affiliation=0.6),
            state, elapsed=0.0, now=2.0, turn_id="repair")
        stages = {"now": now, "a day later": settle(now, personality, state, 1.0 + DAY),
                  "a week later": settle(now, personality, state, 1.0 + 7 * DAY), "after a repair": repaired}
        for stage, relationship in stages.items():
            rows.append({"held": label, "when": stage, "injury": relationship.h, "grievance": relationship.r,
                         **_message_outcome(me, relationship, rng, turns, policy)})
    return rows


def _percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def report(wakes: int, seed: int, policy: str = POLICY_VERSION) -> str:
    lines, shown = [], choices(policy)
    for name in characters(policy):
        lines += [f"### Own moments: {name}", "",
                  "| State | Without the random element | " + " | ".join(key.capitalize() for key in shown) + " |",
                  "|---" * (len(shown) + 2) + "|"]
        for row in own_moments(name, wakes, seed, policy):
            lines.append(f"| {row['state']} | {row['without_noise']} | " + " | ".join(
                _percent(row[key]) for key in shown) + " |")
        lines.append("")
    for name in characters(policy):
        lines += [f"### Turning away: {name}", "",
                  "| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in turning(name, wakes, seed, policy):
            lines.append(f"| {row['held']} | {row['when']} | {row['injury']:.2f} | {row['grievance']:.2f} | "
                         + " | ".join(_percent(row[key]) for key in ("answered", "withhold", "leave", "declined")) + " |")
        lines.append("")
    return "\n".join(lines)


def day_table(days: int, seed: int, policy: str = POLICY_VERSION) -> str:
    """Times a day, per preset, alone and with a friend who never answers."""
    shown = ("pursue", "reflect", "contact", *(("rest",) if tires(policy) else ()), "nothing")
    lines = ["| Character | A friend who never answers | " + " | ".join(key.capitalize() for key in shown)
             + " | Tool actions |", "|---|---|" + "---:|" * (len(shown) + 1)]
    for name in presets(policy):
        for friend in (False, True):
            row = days_of_wakes(name, friend=friend, days=days, seed=seed, policy=policy)
            lines.append(f"| {name} | {'yes' if friend else 'no'} | " + " | ".join(
                f"{row[key]:.1f}" for key in (*shown, "tool_actions")) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--wakes", type=int, default=2000, help="draws per row")
    parser.add_argument("--day", action="store_true", help="days of wakes in a row instead of single moments")
    parser.add_argument("--days", type=int, default=10, help="how many days in a row --day takes the mean of")
    parser.add_argument("--after-chat", action="store_true", help="when it writes after a chat, if nobody answers")
    parser.add_argument("--stranger", action="store_true", help="--after-chat for someone who has never written")
    parser.add_argument("--chats", type=int, default=40, help="chats per row of --after-chat")
    parser.add_argument("--soul", action="append", default=[], help="a personality file to add to --after-chat")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--policy", choices=versions_with_feature(PolicyFeature.KEEPS_DRAW), default=POLICY_VERSION)
    args = parser.parse_args(argv)
    if args.after_chat:
        print(f"{args.policy}: {args.chats} chats per row, seed {args.seed}.\n")
        print(after_chat_table(args.chats, args.seed, args.policy, souls=tuple(args.soul), stranger=args.stranger))
        return
    if args.day:
        print(f"{args.policy}: times a day over {args.days} days of {WAKES_A_DAY} wakes, seed {args.seed}.\n")
        print(day_table(args.days, args.seed, args.policy))
        return
    print(f"{args.wakes} draws per row, seed {args.seed}.\n")
    print(report(args.wakes, args.seed, args.policy))


if __name__ == "__main__":
    main()
