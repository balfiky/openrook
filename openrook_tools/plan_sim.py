"""Offline tables of multi-step plan behaviour (willingness-1.10).

No model and nothing written to disk. Every row comes from the real option
builders (``core.own_life.wake_options``, ``core.self_intent.own_plan_motives``,
``core.self_intent.should_propose_own_plan``, ``core.self_intent.build_own_plan_proposal``)
and the real decision function (``core.own_life.decide_wake`` / ``core.willingness.decide``),
with seeded draws at each shipped preset's own spontaneity.

    python3 -m openrook_tools.plan_sim
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import random
from types import SimpleNamespace
from typing import Any

from config.loader import SoulConfig
from config.presets import identity_preset
from core.emotional_engine import DEFAULT_HALF_LIVES, ENERGY_RECOVERY_RATE
from core.own_life import (
    ENERGY_USE,
    GRIEVANCE,
    REST_RECOVERY,
    Matter,
    Person,
    action_of,
    decide_wake,
    matter_of,
    own_matters,
    sated,
    settle,
    wake_options,
)
from core.self_intent import (
    build_own_plan_proposal,
    own_plan_motives,
    should_propose_own_plan,
    unfinished_plan_load,
)
from core.types import TaskPlan, TaskStatus, TaskStep, ToolCategory
from core.willingness import (
    POLICY_VERSION,
    DecisionState,
    Personality,
    RelationshipDynamics,
    draw_size,
    proposal_terms,
    unit,
)
from pipeline.own_life import OWN_ACTIONS
from runtime.developing_self import birth_state
from runtime.own_life import PlanRecord

PRESETS = ("steady", "operator", "researcher", "mentor")
PERSON_STATES = (
    "on good terms",
    "silent for a week",
    "mistreated after step 2",
    "depleted",
)
INTEREST_STRENGTHS = (0.20, 0.40, 0.60, 0.80, 0.95)
PERSON_KEY = "web:friend:chat"
WAKE_INTERVAL_SECONDS = 900.0  # matches RuntimeConfig.life_wake_interval_seconds

DEFAULT_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "web.search",
        "description": "Search the web for a query",
        "category": ToolCategory.READ_ONLY.value,
        "requires_network": True,
        "arg_schema": {"query": {"type": "string", "required": True}},
    },
    {
        "name": "fs.list_dir",
        "description": "List files in a folder",
        "category": ToolCategory.READ_ONLY.value,
        "requires_network": False,
        "arg_schema": {"path": {"type": "string", "required": True}},
    },
    {
        "name": "fs.write_file",
        "description": "Write notes inside own/",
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


def preset_self(name: str) -> dict:
    """Shipped preset as born, with its authored starting interests and drives."""
    raw = identity_preset(name)
    soul = SoulConfig(**{k: v for k, v in raw.items() if k in SoulConfig.__dataclass_fields__})
    return birth_state(soul)


def _draws(rng: random.Random, size: int) -> tuple[float, ...]:
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(size))


def _five_step_person_plan(completed: int = 0) -> PlanRecord:
    steps = [
        TaskStep(
            id=f"s{i + 1}",
            tool_name="fs.list_dir",
            arguments={"path": "."},
            description=f"step {i + 1} of five",
            status=TaskStatus.COMPLETED if i < completed else TaskStatus.PENDING,
        )
        for i in range(5)
    ]
    plan = TaskPlan(
        id="sim_p5",
        goal="Five-step task agreed for a person",
        steps=steps,
        status=TaskStatus.IN_PROGRESS,
        current_step_index=completed,
        origin_decision_id="orig:sim",
    )
    return PlanRecord(
        id="sim_p5",
        owner_kind="person",
        rel_key="web:friend",
        session_key=PERSON_KEY,
        plan=plan,
    )


def simulate_person_plans(
    preset: str,
    trials: int = 400,
    max_wakes: int = 8,
    seed: int = 20261204,
) -> list[dict[str, Any]]:
    """Share finished, put off, and dropped for a 5-step accepted person plan in four states."""
    me = preset_self(preset)
    personality = Personality.from_self(me, "")
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    t0 = 1_000_000.0
    arousal_hl = DEFAULT_HALF_LIVES.get("arousal", 120.0)
    arousal_base = 0.5

    for state_name in PERSON_STATES:
        counts = {"finished": 0, "put_off": 0, "dropped": 0}
        for _trial in range(trials):
            if state_name == "on good terms":
                rec = _five_step_person_plan(0)
                energy, arousal, trust, bonding, h, r, absence_s = 0.85, 0.45, 0.75, 0.70, 0.0, 0.0, 3600.0
            elif state_name == "silent for a week":
                rec = _five_step_person_plan(0)
                energy, arousal, trust, bonding, h, r, absence_s = 0.85, 0.45, 0.75, 0.70, 0.0, 0.0, 168.0 * 3600.0
            elif state_name == "mistreated after step 2":
                # Same injury & grievance as life_sim ("mistreated (injury 0.7, grievance 0.5)") after step 2.
                rec = _five_step_person_plan(2)
                energy, arousal, trust, bonding, h, r, absence_s = 0.85, 0.65, 0.45, 0.45, 0.7, 0.5, 6.0 * 3600.0
            else:  # depleted
                rec = _five_step_person_plan(0)
                energy, arousal, trust, bonding, h, r, absence_s = 0.10, 0.45, 0.75, 0.70, 0.0, 0.0, 3600.0

            dyn = RelationshipDynamics(h=h, r=r, updated_at=t0)
            taken_times: dict[str, list[float]] = {}
            resting = False
            unanswered = 0
            outcome = "put_off"

            for step_wake in range(max_wakes):
                now = t0 + step_wake * WAKE_INTERVAL_SECONDS
                if step_wake > 0:
                    mult = REST_RECOVERY if resting else 1.0
                    energy = min(1.0, energy + (WAKE_INTERVAL_SECONDS / 3600.0) * ENERGY_RECOVERY_RATE * mult)
                    arousal = arousal_base + (arousal - arousal_base) * math.exp(-0.693 * WAKE_INTERVAL_SECONDS / arousal_hl)
                    absence_s += WAKE_INTERVAL_SECONDS
                    decay_state = DecisionState(
                        energy=energy, arousal=arousal, trust=trust, bonding=bonding,
                        unfinished_plan_load=unfinished_plan_load((rec,)),
                    )
                    dyn = settle(dyn, personality, decay_state, now)

                state = DecisionState(
                    energy=energy,
                    arousal=arousal,
                    trust=trust,
                    bonding=bonding,
                    unfinished_plan_load=unfinished_plan_load((rec,)),
                )
                person = Person(
                    PERSON_KEY, "friend", dyn,
                    trust=trust, absence=absence_s, unanswered=unanswered, reachable=True,
                )
                matters = own_matters(me, {}, energy)
                if dyn.h > 0.0 or dyn.r > 0.0:
                    matters = (
                        *matters,
                        Matter(
                            f"grievance:{PERSON_KEY}",
                            GRIEVANCE,
                            f"injury={round(dyn.h, 3)}, grievance={round(dyn.r, 3)}",
                            unit(max(dyn.h, dyn.r)),
                            "What it holds against this person.",
                            person=PERSON_KEY,
                        ),
                    )
                taken_up = {k: sated(times, now) for k, times in taken_times.items() if times}
                options = wake_options(
                    me, matters, (person,), state, tools=True, reflect=True,
                    taken_up=taken_up, plans=(rec,), capability_lookup=_CAPS.get,
                )
                dsize = draw_size(0, len(options), policy_version=POLICY_VERSION)
                decision = decide_wake(
                    personality, state, options,
                    character_seed=_trial + 1, turn_id=f"{preset}:{state_name}:{_trial}:{step_wake}",
                    draw=_draws(rng, dsize), draw_source="sim",
                    policy_version=POLICY_VERSION,
                )
                act = action_of(decision)
                chosen = decision.selected_intention
                resting = act == "rest"
                if act == "drop_plan":
                    rec.plan.status = TaskStatus.DROPPED
                    outcome = "dropped"
                    break
                if act == "continue_plan" and chosen is not None:
                    per_step = ENERGY_USE * chosen.effort
                    steps_allowed = OWN_ACTIONS
                    if per_step > 0:
                        steps_allowed = min(steps_allowed, int(energy // per_step))
                    ran = 0
                    while ran < steps_allowed and rec.plan.current_step_index < len(rec.plan.steps):
                        step = rec.plan.steps[rec.plan.current_step_index]
                        if step.status == TaskStatus.PENDING:
                            step.status = TaskStatus.COMPLETED
                            ran += 1
                        rec.plan.current_step_index += 1
                    energy = max(0.0, energy - per_step * ran)
                    taken_times.setdefault(f"plan:{rec.id}", []).append(now)
                    if rec.plan.steps_completed >= len(rec.plan.steps):
                        rec.plan.status = TaskStatus.COMPLETED
                        outcome = "finished"
                        break
                elif chosen is not None and act in ("reflect", "pursue", "contact"):
                    energy = max(0.0, energy - ENERGY_USE * chosen.effort)
                    key = matter_of(chosen)
                    if key:
                        taken_times.setdefault(key, []).append(now)
                    if act == "contact":
                        unanswered += 1
            counts[outcome] += 1
        rows.append({
            "preset": preset,
            "state": state_name,
            "finished": round(100.0 * counts["finished"] / trials, 1),
            "put_off": round(100.0 * counts["put_off"] / trials, 1),
            "dropped": round(100.0 * counts["dropped"] / trials, 1),
        })
    return rows


def simulate_own_plans(
    preset: str,
    trials: int = 400,
    seed: int = 20261205,
) -> list[dict[str, Any]]:
    """Share of wakes where the preset gives itself a multi-step plan across interest strengths."""
    base_me = preset_self(preset)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    allowed_names = {spec["name"] for spec in DEFAULT_TOOL_SPECS}

    for strength in INTEREST_STRENGTHS:
        me = {
            **base_me,
            "interests": {
                "architecture": {
                    "weight": strength,
                    "confidence": 1.0,
                    "description": "How structures distribute load over time.",
                    "questions": ["How do arches compare across spans?"],
                    "reasons": ["Retained interest in structural design."],
                    "evidence_refs": ["exp:sim"],
                }
            },
        }
        personality = Personality.from_self(me, "")
        state = DecisionState(energy=0.85, arousal=0.45, trust=0.5, bonding=0.5)
        matters = own_matters(me, {}, state.energy)
        base_options = wake_options(me, matters, (), state, tools=True, reflect=True, capability_lookup=_CAPS.get)
        competing = max(
            (sum(v for _, v in proposal_terms(opt, personality, state)) for opt in base_options),
            default=0.0,
        )
        motives = own_plan_motives(me)
        should_call, _ = should_propose_own_plan(
            personality, state, motives, DEFAULT_TOOL_SPECS, competing_worth=competing,
        )
        started = 0
        proposed = 0
        if should_call:
            raw_plan = {
                "interest_ref": "self:interests:architecture",
                "goal": "Investigate arch spans and keep notes",
                "reason": "Open question on arch load paths.",
                "steps": [
                    {"tool_name": "fs.list_dir", "arguments": {"path": "own"}, "description": "Inspect existing notes"},
                    {"tool_name": "web.search", "arguments": {"query": "arch spans load distribution"}, "description": "Look up arch spans"},
                    {"tool_name": "fs.write_file", "arguments": {"path": "own/arches.md", "content": "notes"}, "description": "Record findings"},
                ],
            }
            prop, _, _, err = build_own_plan_proposal(
                raw_plan, motives, capability_lookup=_CAPS.get,
                allowed_tool_names=allowed_names, prefix="own",
            )
            assert prop is not None, err
            options = wake_options(
                me, matters, (), state, tools=True, reflect=True,
                plan_proposals=(prop,), capability_lookup=_CAPS.get,
            )
            dsize = draw_size(0, len(options), policy_version=POLICY_VERSION)
            for trial in range(trials):
                proposed += 1
                decision = decide_wake(
                    personality, state, options,
                    character_seed=trial + 1, turn_id=f"{preset}:own:{strength}:{trial}",
                    draw=_draws(rng, dsize), draw_source="sim",
                    policy_version=POLICY_VERSION,
                )
                if action_of(decision) == "start_plan":
                    started += 1
        rows.append({
            "preset": preset,
            "strength": strength,
            "proposed_pct": round(100.0 * proposed / trials, 1),
            "started_pct": round(100.0 * started / trials, 1),
        })
    return rows


def render_tables(trials: int = 400, seed: int = 20261204) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [
        f"# Plan Carrying Simulation ({POLICY_VERSION}, {trials} trials/cell, seed {seed}, {stamp})",
        "",
        "## 1. Five-step plan taken on for a person (share finished / put off / dropped)",
        "",
        "| Preset | State | Finished % | Put off % | Dropped % |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for preset in PRESETS:
        for row in simulate_person_plans(preset, trials=trials, seed=seed):
            lines.append(
                f"| {row['preset']} | {row['state']} | {row['finished']:.1f}% "
                f"| {row['put_off']:.1f}% | {row['dropped']:.1f}% |"
            )
    lines.extend([
        "",
        "## 2. Giving itself a multi-step plan across interest strengths (share started)",
        "",
        "| Preset | w=0.20 | w=0.40 | w=0.60 | w=0.80 | w=0.95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for preset in PRESETS:
        by_w = {row["strength"]: row["started_pct"] for row in simulate_own_plans(preset, trials=trials, seed=seed + 1)}
        cells = " | ".join(f"{by_w[w]:.1f}%" for w in INTEREST_STRENGTHS)
        lines.append(f"| {preset} | {cells} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline simulation of willingness-1.10 plan behaviour.")
    parser.add_argument("--trials", type=int, default=400, help="Trials per preset and state (default 400).")
    parser.add_argument("--seed", type=int, default=20261204, help="Random seed.")
    args = parser.parse_args()
    print(render_tables(trials=args.trials, seed=args.seed))


if __name__ == "__main__":
    main()
