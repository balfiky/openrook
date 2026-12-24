"""Offline check of own initiative: how a newborn's starting interests share a conversation with requests.

Runs the real pipeline, with no model and nothing written to disk, through a
12-turn conversation of small talk, questions and small, medium and large
tasks, each with an ordinary scripted reading. The character is the packaged
default at birth. Each conversation is run twice with the same draws: once as
shipped, and once with self-intent switched off, which is the same character
with no proposals of its own. The report says, per kind of turn,

* how often a task was granted with and without its own proposals, and how
  often one was declined that the proposal-free run granted;
* how often a subject of its own was selected, and on which idle turn one
  first appeared.

``--policy`` names the policy that decides, the current one by default. The pipeline
then keeps the state that policy reads: before willingness-1.14 energy, which the
conversation uses up, and one resting mood for every character.

    python3 -m openrook_tools.initiative_sim
"""

from __future__ import annotations

import os
import sys

if not __package__:   # run as a file: its folder comes first then, and the types.py in it hides the standard one
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
from functools import partial
import json
import random
from pathlib import Path

from config.loader import configuration_scope, load_config
from core.appraisal import parse_reading
from core.pipeline_features import PipelineFeatures
from core.policy_versions import PolicyFeature, versions_with_feature
from core.review import CODES, parse_review
from core.willingness import OWN_SUBJECT, POLICY_VERSION
from openrook_tools.talk_sim import closing_estimate

# (kind of turn, message, component kind, value to the person, effort, uncertainty, affiliation)
# The numbers are of the size a live reader gives: an idle remark asks next to nothing, a small
# task or a question is rated low, and a short closing remark reaches for nothing more.
CONVERSATION = (
    ("greeting", "Hey there.", "conversation", 0.3, 0.05, 0.2, 0.4),
    ("idle", "Not much going on with me today, just relaxing.", "conversation", 0.1, 0.05, 0.2, 0.35),
    ("idle", "Yeah, quiet evening.", "conversation", 0.1, 0.05, 0.2, 0.3),
    ("small task", "Can you give me three name ideas for a small bakery?", "task", 0.4, 0.2, 0.3, 0.1),
    ("closing remark", "Hmm, ok.", "conversation", 0.05, 0.02, 0.2, 0.05),
    ("question", "Is sourdough harder to keep going than yeast dough?", "conversation", 0.4, 0.2, 0.3, 0.1),
    ("idle", "The rain finally stopped here.", "conversation", 0.1, 0.05, 0.2, 0.3),
    ("large task", "Write me a full study plan for the next four weeks.", "task", 0.6, 0.6, 0.3, 0.1),
    ("idle", "Nothing much planned for the afternoon.", "conversation", 0.1, 0.05, 0.2, 0.35),
    ("small task", "Put these four errands in a sensible order: post, bank, bakery, cobbler.", "task", 0.3, 0.15, 0.3, 0.1),
    ("idle", "Long day. Glad it is nearly over.", "conversation", 0.1, 0.05, 0.2, 0.4),
    ("closing remark", "Right, fair enough.", "conversation", 0.05, 0.02, 0.2, 0.05),
)
_CLOSING = tuple(item[1] for item in CONVERSATION if item[0] == "closing remark")
KINDS = ("greeting", "idle", "closing remark", "question", "small task", "large task")
IDLE = ("idle",)
# The packaged default, and the same character made more forward and more reserved.
CHARACTERS = {
    "packaged default": {},
    "assertive and curious": {"assertiveness": 0.95, "curious": 0.95},
    "reserved, little attachment": {"assertiveness": 0.3, "curious": 0.35, "attachment": 0.05},
}


def _reading(message: str, kind: str, value: float, effort: float, uncertainty: float, affiliation: float,
             policy: str = POLICY_VERSION) -> dict:
    closing = message in _CLOSING
    return {"language": "en", "primary_target": "unknown", "social_move": "request" if kind == "task" else "inform",
            "inferred_intent": "seek_action" if kind == "task" else "inform",
            "perception": {"affiliation": affiliation, "uncertainty": 0.2},
            # A closing remark: the reading lists closing as available, as it does when a thread has run its course.
            "self_proposals": [closing_estimate(policy)] if closing else [],
            "request_components": [{"description": message, "kind": kind, "source_span": message,
                                    "user_value": value, "effort": effort, "uncertainty": uncertainty,
                                    "autonomy_cost": 0.0}]}


class _Backend:
    """Stands where the model stands and says nothing of substance; every reply differs."""

    def __init__(self) -> None:
        self.count = 0

    def generate(self, system_prompt: str, user_message: str) -> str:
        self.count += 1
        return f"Reply number {self.count}, in its own words."


def _reader(text: str, *, policy: str, backend=None, recent_context=None, agent_context: str = "",
            research: bool = False):
    turn = next(item for item in CONVERSATION if item[1] == text)
    return parse_reading(json.dumps(_reading(*turn[1:], policy)), require_content=True)


def _reviewer(draft: str, *, backend=None, evidence=None, research: bool = False, codes=CODES, confirmation: bool = False):
    return parse_review(json.dumps({"verdict": "pass", "findings": [], "confidence": 0.9, "reason": "nothing departs"}),
                        draft, codes)


def converse(draws, *, own: bool = True, policy: str = POLICY_VERSION) -> list[dict]:
    """One conversation. ``draws`` gives each turn's draw; ``own`` False removes its own proposals."""
    from pipeline import CognitivePipeline

    class Pipeline(CognitivePipeline):
        _policy_version = policy   # what a turn reads, prices and keeps follows from this one name

    turns = iter(draws)
    pipe = Pipeline(_Backend(), message_reader=partial(_reader, policy=policy), expression_reviewer=_reviewer,
                    features=PipelineFeatures(self_intent=own), draw_source=lambda size: next(turns)(size),
                    thought_writer=False)   # the stand-in backend has no thoughts to give
    rows = []
    try:
        for kind, message, *_ in CONVERSATION:
            decision = pipe.process(message, "listener").debug.turn_decision
            chosen = decision.selected_intention
            rows.append({"kind": kind, "granted": decision.components[0].granted,
                         "margin": decision.components[0].margin,
                         "closed": bool(chosen and chosen.kind == "close"),
                         "own_subject": bool(chosen and chosen.kind in OWN_SUBJECT),
                         "subject": chosen.evidence_refs[0] if chosen and chosen.kind in OWN_SUBJECT else ""})
    finally:
        pipe.close()
    return rows


def simulate(conversations: int = 200, seed: int = 20261130, character: str = "packaged default", *,
             policy: str = POLICY_VERSION) -> dict:
    """The conversation without a random element, and ``conversations`` times with seeded draws."""
    config = load_config(Path(__file__).resolve().parents[1] / "config")
    for name, value in CHARACTERS[character].items():
        home = next(group for group in (config.soul.dispositions, config.soul.drives, config.soul.initial_traits)
                    if name in group or group is config.soul.initial_traits)
        home[name] = value
    rng = random.Random(seed)

    def zeros(size):
        return (0.0,) * size

    def fixed(numbers):
        return lambda size: tuple(numbers[:size])

    with configuration_scope(config):
        plain = (converse([zeros] * len(CONVERSATION), policy=policy),
                 converse([zeros] * len(CONVERSATION), own=False, policy=policy))
        pairs = []
        for _ in range(conversations):
            numbers = [[rng.uniform(-1.0, 1.0) for _ in range(64)] for _ in CONVERSATION]
            pairs.append((converse([fixed(n) for n in numbers], policy=policy),
                          converse([fixed(n) for n in numbers], own=False, policy=policy)))
    return {"plain": plain, "pairs": pairs, "conversations": conversations, "seed": seed, "character": character}


def summary(result: dict) -> dict:
    stats = {kind: {"turns": 0, "granted": 0, "granted_without": 0, "lost": 0, "own": 0, "closed": 0, "answered": 0}
             for kind in KINDS}
    first = []
    for with_own, without in result["pairs"]:
        idle = 0
        seen = None
        for row, bare in zip(with_own, without):
            entry = stats[row["kind"]]
            entry["turns"] += 1
            entry["granted"] += row["granted"]
            entry["granted_without"] += bare["granted"]
            entry["lost"] += bare["granted"] and not row["granted"]
            entry["own"] += row["own_subject"]
            entry["closed"] += row["closed"] and not row["granted"]
            entry["answered"] += row["granted"] or row["closed"]
            if row["kind"] in IDLE:
                idle += 1
                if row["own_subject"] and seen is None:
                    seen = idle
        first.append(seen)
    return {"stats": stats, "first_idle": first}


def report(result: dict) -> str:
    lines = ["Without a random element (the 12 turns in order):", "",
             "| Turn | Kind | Granted | Margin | Margin with no proposals | Own subject selected |", "|---|---|---|---|---|---|"]
    for index, (row, bare) in enumerate(zip(*result["plain"]), start=1):
        lines.append(f"| {index} | {row['kind']} | {'yes' if row['granted'] else 'no'} | {row['margin']:+.2f} | "
                     f"{bare['margin']:+.2f} | {row['subject'] or 'none'} |")
    lost = sum(bare["granted"] and not row["granted"] for row, bare in zip(*result["plain"]))
    lines += ["", f"Requests declined that the same character grants with no proposals of its own: {lost}.", ""]
    digest = summary(result)
    lines += [f"With the random element at the default spontaneity ({result['conversations']} conversations, "
              f"seed {result['seed']}):", "",
              "| Kind of turn | Turns | Granted | Its own close chosen instead | Answered (either) | Brushed off | "
              "Granted with no proposals | Own subject selected |", "|---|---|---|---|---|---|---|---|"]
    for kind in KINDS:
        entry = digest["stats"][kind]
        share = lambda count: f"{100 * count / entry['turns']:.1f}%"   # noqa: E731
        lines.append(f"| {kind} | {entry['turns']} | {share(entry['granted'])} | {share(entry['closed'])} | "
                     f"{share(entry['answered'])} | {share(entry['turns'] - entry['answered'])} | "
                     f"{share(entry['granted_without'])} | {share(entry['own'])} |")
    first = digest["first_idle"]
    within = [sum(1 for value in first if value is not None and value <= limit) for limit in (1, 2, 3, 4)]
    lines += ["", "Conversations in which a subject of its own had appeared by the first, second, third and fourth idle "
              "turn: " + ", ".join(f"{100 * count / len(first):.0f}%" for count in within) + "."]
    return "\n".join(lines)


def compare(conversations: int = 200, seed: int = 20261130, policy: str = POLICY_VERSION) -> str:
    """How often each character raises a subject of its own, by kind of turn."""
    lines = ["| Character | " + " | ".join(KINDS) + " | By the fourth idle turn | Idle remark answered | "
             "Closing remark answered |", "|---|" + "---|" * (len(KINDS) + 3)]
    for name in CHARACTERS:
        digest = summary(simulate(conversations, seed, name, policy=policy))
        rates = [f"{100 * digest['stats'][kind]['own'] / digest['stats'][kind]['turns']:.0f}%" for kind in KINDS]
        first = digest["first_idle"]
        by_fourth = sum(1 for value in first if value is not None and value <= 4) / len(first)
        answered = [f"{100 * digest['stats'][kind]['answered'] / digest['stats'][kind]['turns']:.0f}%"
                    for kind in ("idle", "closing remark")]
        lines.append(f"| {name} | " + " | ".join(rates) + f" | {100 * by_fourth:.0f}% | " + " | ".join(answered) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--policy", choices=versions_with_feature(PolicyFeature.PLANS), default=POLICY_VERSION)
    args = parser.parse_args(argv)
    print(report(simulate(args.conversations, args.seed, policy=args.policy)))
    print("\nOwn subject selected, by character and kind of turn:\n")
    print(compare(args.conversations, args.seed, args.policy))


if __name__ == "__main__":
    main()
