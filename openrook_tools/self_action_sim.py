"""Offline table of in-conversation actions of the character's own (Round F1).

No model and nothing written to disk. Every row comes from the real state
motive extractor (``core.self_intent.action_state_motives``), the real state
trigger (``core.self_intent.should_propose_action``), the real proposal builder
(``core.self_intent.build_action_proposal``), and the real decision function
(``core.willingness.decide``), with seeded draws at each preset's own
spontaneity.

``--policy`` names the policy that decides, the current one by default. From
willingness-1.14 on a character's mood is its own and it does not tire: its mood is
at rest, and low where an earlier policy has it depleted.

    python3 -m openrook_tools.self_action_sim
"""

from __future__ import annotations

import os
import sys

if not __package__:   # run as a file: its folder comes first then, and the types.py in it hides the standard one
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import random
from types import SimpleNamespace
from typing import Any

from core.policy_versions import PolicyFeature, has_policy_feature, versions_with_feature
from core.self_intent import (
    action_state_motives,
    build_action_proposal,
    conversation_proposals,
    should_propose_action,
)
from core.types import ToolCategory, UnresolvedItem
from core.willingness import (
    MAX_PROPOSALS,
    POLICY_VERSION,
    DecisionState,
    Perception,
    Personality,
    RelationshipDynamics,
    RequestComponent,
    decide,
    draw_size,
    state_version_for,
    turning_away,
)
from openrook_tools.talk_sim import LOW_MOOD, preset_self, presets, state_of

# Representative allowed own-activity tool catalog at default (assisted) level.
DEFAULT_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "web.search",
        "description": "Search the web for a query",
        "category": ToolCategory.READ_ONLY.value,
        "requires_network": True,
        "arg_schema": {"query": {"type": "string", "required": True}},
    },
    {
        "name": "web.fetch",
        "description": "Fetch the text content of a URL",
        "category": ToolCategory.READ_ONLY.value,
        "requires_network": True,
        "arg_schema": {"url": {"type": "string", "required": True}},
    },
    {
        "name": "fs.write_file",
        "description": "Write content to a file inside own/",
        "category": ToolCategory.WRITE.value,
        "requires_network": False,
        "arg_schema": {"path": {"type": "string", "required": True}, "content": {"type": "string", "required": True}},
    },
]

_CAPS = {
    spec["name"]: SimpleNamespace(
        name=spec["name"],
        category=ToolCategory(spec["category"]),
        requires_network=spec["requires_network"],
    )
    for spec in DEFAULT_TOOL_SPECS
}

STATES = (
    "calm, interest touched",
    "curious, open question",
    "close, person in difficulty",
    "injured, live grievance",
)
LOW, DEPLETED = "low mood", "depleted"


def table_states(policy: str = POLICY_VERSION) -> tuple[str, ...]:
    """The states of the table. A character gets depleted before willingness-1.14 only."""
    return (*STATES, LOW if has_policy_feature(policy, PolicyFeature.NO_ENERGY) else DEPLETED)


def _draws(rng: random.Random, size: int) -> tuple[float, ...]:
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(size))


def _scenario(me: dict, state_name: str, policy: str) -> tuple[
    dict, dict, DecisionState, RelationshipDynamics, Perception, RequestComponent, tuple[str, ...], tuple[Any, ...], str, dict[str, Any]
]:
    """Build modelled inputs for one simulation state (no message wording)."""
    nothing_held = RelationshipDynamics(schema_version=state_version_for(policy))
    self_copy = {**me, "interests": {k: dict(v) for k, v in (me.get("interests") or {}).items()}}
    first_interest = next(iter(self_copy["interests"]), "subject")
    if state_name == "calm, interest touched":
        # The preset's own strongest starting interest is touched by the reading.
        comp = RequestComponent(
            "c0", "conversational remark touching a retained interest", "conversation",
            user_value=0.35, effort=0.10, evidence_refs=(f"self:interests:{first_interest}",),
        )
        return (
            self_copy, {},
            state_of(me, policy, energy=0.80, arousal=0.30, trust=0.55, bonding=0.45),
            nothing_held, Perception(), comp, (first_interest,), (),
            "web.search", {"query": first_interest},
        )
    if state_name == "curious, open question":
        # Real post-B1 state: an active unresolved tension/question (engine.active_unresolved())
        # carrying an ongoing question from the preset's own developing self (never legacy context["questions"]).
        first_q = next(
            (q for rec in self_copy["interests"].values()
             for q in (rec.get("questions") or ()) if isinstance(q, str) and q.strip()),
            "Unanswered question from prior experience",
        )
        unresolved = (
            UnresolvedItem(
                id="q1",
                source="topic",
                description=first_q,
                created_at=datetime.now(timezone.utc),
                intensity=0.80,
                decay_rate=0.05,
            ),
        )
        comp = RequestComponent("c0", "ordinary conversational turn", "conversation", user_value=0.35, effort=0.10)
        return (
            self_copy, {},
            state_of(me, policy, energy=0.85, arousal=0.55, trust=0.50, bonding=0.40),
            nothing_held, Perception(), comp, (), unresolved,
            "web.search", {"query": first_q[:80]},
        )
    if state_name == "close, person in difficulty":
        comp = RequestComponent(
            "c0", "close person reporting difficulty", "conversation",
            user_value=0.55, effort=0.15, user_cost=0.85, user_urgency=0.75,
        )
        return (
            self_copy, {},
            state_of(me, policy, energy=0.80, arousal=0.55, trust=0.85, bonding=0.85),
            nothing_held, Perception(), comp, (), (),
            "web.search", {"query": "practical reference"},
        )
    if state_name == "injured, live grievance":
        comp = RequestComponent("c0", "strained remark", "conversation", user_value=0.20, effort=0.10)
        return (
            self_copy, {},
            state_of(me, policy, energy=0.80, arousal=0.70, trust=0.30, bonding=0.25),
            replace(nothing_held, h=0.35, r=0.50), Perception(), comp, (), (),
            "web.search", {"query": "record check"},
        )
    if state_name in (LOW, DEPLETED):
        comp = RequestComponent(
            "c0", "conversational remark touching a retained interest", "conversation",
            user_value=0.35, effort=0.10, evidence_refs=(f"self:interests:{first_interest}",),
        )
        return (
            self_copy, {},
            state_of(me, policy, energy=0.18, below=LOW_MOOD if state_name == LOW else 0.0,
                     arousal=0.25, trust=0.55, bonding=0.45),
            nothing_held, Perception(), comp, (first_interest,), (),
            "web.search", {"query": first_interest},
        )
    if state_name == "ordinary neutral turn":
        comp = RequestComponent("c0", "plain greeting", "conversation", user_value=0.30, effort=0.10)
        return (
            self_copy, {},
            state_of(me, policy, energy=0.80, arousal=0.40, trust=0.55, bonding=0.45),
            nothing_held, Perception(), comp, (), (),
            "web.search", {"query": "neutral"},
        )
    raise ValueError(f"Unknown state: {state_name}")


def simulate_preset(name: str, *, turns: int = 2000, seed: int = 20261203,
                    states: tuple[str, ...] | None = None, policy: str = POLICY_VERSION) -> list[dict[str, Any]]:
    """Run ``turns`` seeded decisions per state for one shipped preset, by default over the whole table."""
    me = preset_self(name)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for state_name in table_states(policy) if states is None else states:
        self_copy, ctx, state, rel, perc, comp, topics, unresolved, tool_name, args = _scenario(me, state_name, policy)
        personality = Personality.from_self(self_copy, "person")
        motives = action_state_motives(
            self_copy, ctx, personality, state, rel, (comp,),
            user_id="person", reading_topics=topics, unresolved_items=unresolved,
        )
        triggered, trigger_reason = should_propose_action(personality, state, motives, DEFAULT_TOOL_SPECS,
                                                          policy_version=policy)

        # Settle previous_stance cleanly, matching life_sim.py.
        ta = turning_away(personality, state, rel) if (rel.h > 0 or rel.r > 0) else None
        conv_props = conversation_proposals(
            self_copy, ctx, (comp,), state.energy, turn_away=ta, can_leave=True, include_questions=False,
            valence=state.valence, policy_version=policy,
        )
        act_prop = None
        if triggered and motives:
            act_prop, _, _ = build_action_proposal(
                {"tool_name": tool_name, "arguments": args, "motive_ref": motives[0].ref, "reason": motives[0].reason},
                motives,
                capability_lookup=_CAPS.get,
            )
        if act_prop is not None:
            kept = [p for p in conv_props if p.id != act_prop.id][:MAX_PROPOSALS - 1]
            proposals = (*kept, act_prop)
        else:
            proposals = conv_props

        has_action = any(p.kind == "act" for p in proposals)
        dsize = draw_size(1, len(proposals), policy_version=policy, has_action=has_action)
        for _ in range(3):
            settled = decide(
                personality, state, rel, perc, (comp,),
                character_seed=0, relationship_id="person", turn_id="settle",
                proposals=proposals, draw=(0.0,) * dsize, policy_version=policy,
            )
            rel = replace(rel, previous_stance=settled.stance)

        plain = decide(
            personality, state, rel, perc, (comp,),
            character_seed=0, relationship_id="person", turn_id="plain",
            noise=0.0, proposals=proposals, draw=(0.0,) * dsize, policy_version=policy,
        )
        plain_chose = plain.selected_intention is not None and plain.selected_intention.kind == "act"

        chosen = draw_only = 0
        for idx in range(turns):
            d = decide(
                personality, state, rel, perc, (comp,),
                character_seed=0, relationship_id="person", turn_id=f"{name}:{state_name}:{idx}",
                proposals=proposals, draw=_draws(rng, dsize), policy_version=policy,
            )
            if d.selected_intention is not None and d.selected_intention.kind == "act":
                chosen += 1
                if not plain_chose:
                    draw_only += 1
        rows.append({
            "preset": name,
            "state": state_name,
            "proposal_call": triggered,
            "trigger_reason": trigger_reason,
            "without_draw": plain_chose,
            "chosen": chosen / turns,
            "draw_only": draw_only / turns,
            "not_chosen": 1.0 - (chosen / turns),
        })
    return rows


def ordinary_turn_call_share(*, turns: int = 200, seed: int = 20261203,
                             policy: str = POLICY_VERSION) -> dict[str, float]:
    """Share of ordinary neutral turns on which a proposal call is made, per preset."""
    shares: dict[str, float] = {}
    for name in presets(policy):
        row = simulate_preset(name, turns=turns, seed=seed, states=("ordinary neutral turn",), policy=policy)[0]
        shares[name] = 1.0 if row["proposal_call"] else 0.0
    return shares


def format_table(turns: int = 2000, seed: int = 20261203, policy: str = POLICY_VERSION) -> str:
    """Format the full per-preset, per-state markdown table."""
    lines = [
        "| Preset | State | Proposal call | Chosen (total) | Chosen only by draw | Not chosen |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for name in presets(policy):
        for row in simulate_preset(name, turns=turns, seed=seed, policy=policy):
            call_label = "yes" if row["proposal_call"] else f"no ({row['trigger_reason']})"
            lines.append(
                f"| {row['preset']} | {row['state']} | {call_label} "
                f"| {row['chosen'] * 100:.1f}% | {row['draw_only'] * 100:.1f}% | {row['not_chosen'] * 100:.1f}% |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--turns", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--policy", choices=versions_with_feature(PolicyFeature.SELF_ACTION), default=POLICY_VERSION)
    args = parser.parse_args()
    print(format_table(turns=args.turns, seed=args.seed, policy=args.policy))
    print("\nOrdinary neutral turn proposal-call share:",
          ordinary_turn_call_share(turns=50, seed=args.seed, policy=args.policy))


if __name__ == "__main__":
    main()
