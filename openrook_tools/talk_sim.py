"""Offline table of what a character brings to a turn of talk (Round H4).

No model and nothing written to disk. Each scene is one person's turn as an
ordinary scripted reading. The proposals come from the real builders
(``core.self_intent.conversation_proposals`` and
``core.self_intent.interest_proposal``) and the choice from the real decision
(``core.willingness.decide``), with seeded draws at each character's own
spontaneity. A row gives the share of turns that chose

* a subject of its own that is about no part of the message (off topic),
* a subject of its own that is about a part of it (on topic),
* interest in the person (``take_interest``),
* nothing of its own: no intention, closing, or any other.

``--policy`` names the policy that decides, the current one by default, and the
last column holds the one before it. The mood is at rest: from willingness-1.14
on that is where each character's own mood rests, and it is also the ground on
which the reading lists closing (``state:mood``; before that, the energy left).
The draws are seeded with the policy's name, so a table stays as it is when a
later policy comes. ``willingness-1.13`` prints the one in
docs/development/round-h4-talk.md, beside ``willingness-1.12``, where no interest
in the person exists and no subject is priced by its fit.

``--chat`` plays whole chats of :data:`CHAT_TURNS` turns instead, in which what it has
already taken up counts in the turns that follow, and gives how often it took an
interest in the person in one of them, in the chat after it, and under the policy before.

    python3 -m openrook_tools.talk_sim --soul tests/fixtures/talk_trial_soul.yaml
    python3 -m openrook_tools.talk_sim --chat
"""

from __future__ import annotations

import os
import sys

if not __package__:   # run as a file: its folder comes first then, and the types.py in it hides the standard one
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import random
from statistics import mean

import yaml

from config.loader import SoulConfig
from config.presets import identity_preset
from core.mood_profile import NEUTRAL_VALENCE, mood_profile_from_self
from core.policy_versions import POLICY_VERSIONS, PolicyFeature, has_policy_feature
from core.self_intent import (
    conversation_proposals,
    familiarity,
    ground_conversation_allocation,
    interest_proposal,
    subject_parts,
)
from core.willingness import (
    OWN_SUBJECT,
    POLICY_VERSION,
    TAKE_INTEREST,
    DecisionState,
    Perception,
    Personality,
    RelationshipDynamics,
    RequestComponent,
    decide,
    draw_size,
    needs_intention_openness,
    state_version_for,
    turning_away,
)
from runtime.developing_self import birth_state

PRESETS = ("steady", "operator", "researcher", "mentor")   # and from willingness-1.14 on :data:`MELANCHOLIC`
MELANCHOLIC = "melancholic"
LOW_MOOD = 0.25   # how far below its rest a low mood is, wherever a simulation has one
SEED = 20261207
CHAT_TURNS = 30   # of a whole chat (``--chat``)
CHOICES = ("off topic", "on topic", "interest", "nothing")


@dataclass(frozen=True)
class Scene:
    name: str
    user_value: float
    effort: float
    uncertainty: float
    affiliation: float
    topics: tuple[str, ...] = ()
    about_own_subject: bool = False   # the reading names the character's strongest interest for the part
    closing: bool = False             # the reading lists closing as available (the thread has run its course)


# The numbers of the first three are those a live reader gave such turns (a greeting, a remark about
# the day, a question to the character); the others are of the size openrook_tools/initiative_sim.py
# uses for a question and a closing remark. The names are what the tables print, and seed the draws.
SCENES = (
    Scene("first greeting", 0.6, 0.05, 0.2, 0.6),
    Scene("tells about their day", 0.3, 0.2, 0.2, 0.3, topics=("tired from work",)),
    Scene("asks it a question", 0.6, 0.2, 0.3, 0.6, topics=("doing today",)),
    Scene("asks about its subject", 0.6, 0.2, 0.3, 0.4, about_own_subject=True),
    Scene("talk has run dry", 0.05, 0.02, 0.2, 0.05, closing=True),
)


@dataclass(frozen=True)
class Acquaintance:
    name: str
    earlier_conversations: int
    attitude: float
    trust: float


UNKNOWN = Acquaintance("unknown", 0, 0.0, 0.5)
KNOWN = Acquaintance("known for weeks", 12, 0.35, 0.7)


def preset_self(name: str) -> dict:
    """A shipped preset as born."""
    raw = identity_preset(name)
    return birth_state(SoulConfig(**{k: v for k, v in raw.items() if k in SoulConfig.__dataclass_fields__}))


def presets(policy: str = POLICY_VERSION) -> tuple[str, ...]:
    """The shipped presets a table holds. The melancholic one came with the mood that is a character's own."""
    return (*PRESETS, MELANCHOLIC) if has_policy_feature(policy, PolicyFeature.MOOD_PROFILE) else PRESETS


def mood_at_rest(current_self: dict, policy: str = POLICY_VERSION, *, below: float = 0.0) -> float:
    """The valence at which this character's mood rests, or ``below`` that. Before willingness-1.14 one for all."""
    own = has_policy_feature(policy, PolicyFeature.MOOD_PROFILE)
    return max(0.0, (mood_profile_from_self(current_self).home if own else NEUTRAL_VALENCE) - below)


def state_of(current_self: dict, policy: str = POLICY_VERSION, *, energy: float = 1.0, below: float = 0.0,
             **fields: float) -> DecisionState:
    """The character's state with its mood at rest, or ``below`` that. ``energy`` counts before willingness-1.14."""
    if not has_policy_feature(policy, PolicyFeature.NO_ENERGY):
        fields["energy"] = energy
    return DecisionState(valence=mood_at_rest(current_self, policy, below=below), **fields)


def soul_file_self(path: str | Path) -> tuple[str, dict]:
    """A personality file as born, named by the name in it."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    soul = data.get("soul", data)
    born = birth_state(SoulConfig(**{k: v for k, v in soul.items() if k in SoulConfig.__dataclass_fields__}))
    return str(soul.get("name") or Path(path).stem).lower(), born


def _strongest_interest(current_self: dict) -> str:
    interests = current_self.get("interests", {})
    return max(sorted(interests), key=lambda key: interests[key].get("weight", 0.0))


def closing_estimate(policy: str) -> dict:
    """Closing as a reading lists it when a thread has run its course, on the ground this policy has for it."""
    ground = "state:mood" if has_policy_feature(policy, PolicyFeature.NO_ENERGY) else "resource:energy"
    return {"kind": "close", "source_refs": [ground], "reason": "The exchange has wound down.",
            "effort": 0.0, "uncertainty": 0.2, "character_cost": 0.0, "instead_of": []}


def earlier_policy(policy: str) -> str:
    """The policy a table is compared with: the one before it."""
    named = tuple(POLICY_VERSIONS)
    return named[named.index(policy) - 1]


def _turn(current_self: dict, scene: Scene, known: Acquaintance, policy: str, asked: int = 0,
          delivered: dict[str, int] | None = None):
    """One scene's personality, state, perception, components and proposals, ``asked`` times
    into a conversation in which it has taken an interest in the person, and in which it has
    already raised the subjects in ``delivered``, each that often."""
    attitudes = {"person": {"weight": known.attitude}} if known.attitude else {}
    current_self = {**current_self, "attitudes": attitudes}
    personality = Personality.from_self(current_self, "person")
    refs = (f"self:interests:{_strongest_interest(current_self)}",) if scene.about_own_subject else ()
    topics = (_strongest_interest(current_self),) if scene.about_own_subject else scene.topics
    component = RequestComponent("c0", scene.name, kind="conversation", user_value=scene.user_value,
                                 effort=scene.effort, uncertainty=scene.uncertainty, evidence_refs=refs,
                                 source_span=" ".join(topics) or scene.name)
    perception = Perception(target_probability=0.9, affiliation=scene.affiliation, uncertainty=0.2)
    state = state_of(current_self, policy, trust=known.trust)
    relationship = RelationshipDynamics(schema_version=state_version_for(policy))
    estimates = [closing_estimate(policy)] if scene.closing else []
    talk = has_policy_feature(policy, PolicyFeature.TALK)
    proposals = conversation_proposals(current_self, {}, (component,), state.energy, estimates, delivered=delivered or {},
                                       turn_away=turning_away(personality, state, relationship),
                                       talk=talk, topics=topics, valence=state.valence, policy_version=policy)
    if talk:
        interest = interest_proposal((component,), familiarity(known.earlier_conversations, known.attitude),
                                     state.energy, asked=asked, policy_version=policy)
        if interest is not None:
            proposals = (*proposals, interest)
    state, components = ground_conversation_allocation(personality, state, {}, (component,), proposals,
                                                       policy_version=policy)
    return personality, state, relationship, perception, components, proposals, topics


def _kind(decision, components, topics) -> str:
    chosen = decision.selected_intention
    if chosen is None:
        return "nothing"
    if chosen.kind == TAKE_INTEREST:
        return "interest"
    if chosen.kind in OWN_SUBJECT:
        return "on topic" if subject_parts(chosen.evidence_refs, components, topics) else "off topic"
    return "nothing"


def shares(current_self: dict, scene: Scene, known: Acquaintance, *, policy: str = POLICY_VERSION,
           turns: int = 400, seed: int = SEED, asked: int = 0) -> dict[str, float]:
    """The share of ``turns`` seeded draws that chose each of :data:`CHOICES`."""
    personality, state, relationship, perception, components, proposals, topics = _turn(
        current_self, scene, known, policy, asked)
    rng = random.Random(f"{seed}|{scene.name}|{known.name}|{policy}")
    size = draw_size(len(components), len(proposals), policy_version=policy,
                     has_action=needs_intention_openness(proposals, policy))
    counts = dict.fromkeys(CHOICES, 0)
    for turn in range(turns):
        draw = tuple(rng.uniform(-1.0, 1.0) for _ in range(size))
        decision = decide(personality, state, relationship, perception, components, character_seed=0,
                          relationship_id="person", turn_id=f"t{turn}", proposals=proposals,
                          draw=draw, draw_source="sim", policy_version=policy)
        counts[_kind(decision, components, topics)] += 1
    return {name: counts[name] / turns for name in CHOICES}


def chat(current_self: dict, known: Acquaintance, rng: random.Random, *, policy: str = POLICY_VERSION,
         turns: int = CHAT_TURNS) -> Counter:
    """One chat: how many of its turns came to each of :data:`CHOICES`.

    It opens with the greeting. After that the person tells of their day, asks it something or asks
    about its subject, one as likely as another.
    """
    greeting, *talk = (scene for scene in SCENES if not scene.closing)
    counts, delivered = Counter(), Counter()
    for turn in range(turns):
        scene = rng.choice(talk) if turn else greeting
        personality, state, relationship, perception, components, proposals, topics = _turn(
            current_self, scene, known, policy, counts["interest"], delivered)
        size = draw_size(len(components), len(proposals), policy_version=policy,
                         has_action=needs_intention_openness(proposals, policy))
        decision = decide(personality, state, relationship, perception, components, character_seed=0,
                          relationship_id="person", turn_id=f"t{turn}", proposals=proposals,
                          draw=tuple(rng.uniform(-1.0, 1.0) for _ in range(size)), draw_source="sim",
                          policy_version=policy)
        counts[_kind(decision, components, topics)] += 1
        if decision.selected_intention is not None and decision.selected_intention.kind in OWN_SUBJECT:
            delivered.update(ref for ref in decision.selected_intention.evidence_refs if ref.startswith("self:"))
    return counts


def chat_row(name: str, current_self: dict, known: Acquaintance, *, count: int = 40, seed: int = SEED,
             policy: str = POLICY_VERSION) -> dict:
    """The interest one character took in one person in ``count`` chats, and in as many that come after one."""
    rng = random.Random(f"{seed}|{name}|{known.name}|{policy}")
    again = replace(known, earlier_conversations=known.earlier_conversations + 1)
    first, then = ([chat(current_self, person, rng, policy=policy)["interest"] for _ in range(count)]
                   for person in (known, again))
    return {"character": name, "known": known.name, "mean": mean(first), "most": max(first), "next": mean(then)}


def chats(souls: tuple[str, ...] = (), count: int = 40, seed: int = SEED, policy: str = POLICY_VERSION) -> list[dict]:
    """The same for each character, with someone unknown and with someone it has known for weeks."""
    return [chat_row(name, current_self, known, count=count, seed=seed, policy=policy)
            for name, current_self in characters(souls, policy).items() for known in (UNKNOWN, KNOWN)]


def chat_table(rows: list[dict], earlier_rows: list[dict], policy: str = POLICY_VERSION) -> str:
    """How often it took an interest in the person in a whole chat, beside the policy before this one."""
    lines = [f"| Character | Person | {earlier_policy(policy)} | {policy} | at most | in the next chat |",
             "|---|---|---|---|---|---|"]
    before = {(row["character"], row["known"]): row for row in earlier_rows}
    for row in rows:
        old = before.get((row["character"], row["known"]))
        lines.append(f"| {row['character']} | {row['known']} | " + (f"{old['mean']:.1f}" if old else "")
                     + f" | {row['mean']:.1f} | {row['most']} | {row['next']:.1f} |")
    return "\n".join(lines) + "\n"


def characters(souls: tuple[str, ...] = (), policy: str = POLICY_VERSION) -> dict[str, dict]:
    result = {name: preset_self(name) for name in presets(policy)}
    for path in souls:
        name, born = soul_file_self(path)
        result[name] = born
    return result


def simulate(souls: tuple[str, ...] = (), turns: int = 400, seed: int = SEED,
             policy: str = POLICY_VERSION) -> list[dict]:
    rows = []
    for name, current_self in characters(souls, policy).items():
        for known in (UNKNOWN, KNOWN):
            for scene in SCENES:
                rows.append({"character": name, "known": known.name, "scene": scene.name,
                             **shares(current_self, scene, known, policy=policy, turns=turns, seed=seed)})
    return rows


def earlier(souls: tuple[str, ...] = (), turns: int = 400, seed: int = SEED,
            policy: str = POLICY_VERSION) -> list[dict]:
    """The same scenes with someone unknown under the policy before ``policy``."""
    return [{"character": name, "scene": scene.name,
             **shares(current_self, scene, UNKNOWN, policy=earlier_policy(policy), turns=turns, seed=seed)}
            for name, current_self in characters(souls, policy).items() for scene in SCENES]


def repeated(souls: tuple[str, ...] = (), asked: int = 6, turns: int = 400, seed: int = SEED,
             policy: str = POLICY_VERSION) -> tuple[float, float]:
    """The least and the most often any character takes an interest in someone unknown, in the
    scenes where the person talks to it, once it has done so ``asked`` times in the conversation.
    What is unknown of them fades each time, and from willingness-1.15 on so does following up what
    they just said."""
    values = [shares(current_self, scene, UNKNOWN, policy=policy, turns=turns, seed=seed, asked=asked)["interest"]
              for current_self in characters(souls, policy).values() for scene in SCENES if not scene.closing
              and not scene.about_own_subject]
    return min(values), max(values)


def _percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def table(rows: list[dict], earlier_rows: list[dict], policy: str = POLICY_VERSION) -> str:
    lines = [f"| Character | Person | Scene | Off topic | On topic | Interest | Nothing | {earlier_policy(policy)} off / on |",
             "|---|---|---|---|---|---|---|---|"]
    before = {(row["character"], row["scene"]): row for row in earlier_rows}
    for row in rows:
        old = before.get((row["character"], row["scene"])) if row["known"] == UNKNOWN.name else None
        then = f"{_percent(old['off topic'])} / {_percent(old['on topic'])}" if old else ""
        lines.append(f"| {row['character']} | {row['known']} | {row['scene']} | "
                     + " | ".join(_percent(row[name]) for name in CHOICES) + f" | {then} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--soul", action="append", default=[], help="a personality file to add as a character")
    parser.add_argument("--turns", type=int, default=400)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--policy", choices=tuple(POLICY_VERSIONS)[1:], default=POLICY_VERSION)
    parser.add_argument("--chat", action="store_true", help=f"whole chats of {CHAT_TURNS} turns")
    parser.add_argument("--chats", type=int, default=40, help="chats per row of --chat")
    args = parser.parse_args()
    if args.chat:
        played = dict(souls=tuple(args.soul), count=args.chats, seed=args.seed)
        print(chat_table(chats(**played, policy=args.policy),
                         chats(**played, policy=earlier_policy(args.policy)), args.policy), end="")
        return
    asked = dict(souls=tuple(args.soul), turns=args.turns, seed=args.seed, policy=args.policy)
    print(table(simulate(**asked), earlier(**asked), args.policy), end="")


if __name__ == "__main__":
    main()
