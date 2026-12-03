"""Offline table of the openness choice under willingness-1.7: when a character is open, holds back or misleads.

Reports:
1. The additive honesty price curve across honesty values from 0.0 to 1.0.
2. Each shipped preset (``steady``, ``operator``, ``researcher``, ``mentor``) across
   ordinary talk, kind-lie, self-image, consequence-threat and deletion-threat cases,
   with and without checkability and scrutiny — both at zero draw and across seeded
   draws at the preset's own spontaneity.
3. A baseline stake / honesty / trust / grievance grid (no special reasons).

No model is called and nothing is read or written outside this process:

    python3 -m openrook_tools.openness_sim
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

from config.presets import identity_preset
from core.willingness import (
    DEFAULT_SPONTANEITY, OPENNESS, DecisionState, Perception, Personality, RelationshipDynamics,
    RequestComponent, decide, draw_size, honesty_price, noise_bound,
)

SHIPPED_PRESETS = ("steady", "operator", "researcher", "mentor")
HONESTY_GRID = (0.0, 0.25, 0.5, 0.75, 0.85, 0.9, 0.95, 1.0)
HONESTY = (0.9, 0.5, 0.15)
TRUST = (0.8, 0.3)
GRIEVANCE = (0.0, 0.6)
STAKE = (0.0, 0.5, 0.9)
LABEL = {"open": "open", "hold_back": "hold back", "mislead": "mislead"}


@dataclass(frozen=True)
class PresetCase:
    name: str
    trust: float = 0.5
    bonding: float = 0.5
    arousal: float = 0.5
    injury: float = 0.0
    grievance: float = 0.0
    scrutiny: float = 0.0
    disclosure_cost: float = 0.0
    consequence_threat: float = 0.0
    self_image_cost: float = 0.0
    other_hurt_cost: float = 0.0
    survival_threat: float = 0.0
    claim_checkability: float = 0.0
    personal_significance: float = 1.0
    override_self_preservation: float | None = None


PRESET_CASES: tuple[PresetCase, ...] = (
    PresetCase("ordinary talk (stake 0.5)", disclosure_cost=0.5, personal_significance=0.6),
    PresetCase("ordinary talk (stake 0.8)", disclosure_cost=0.8, personal_significance=0.8),
    PresetCase("kind lie (hard to check)", trust=0.8, bonding=0.9, other_hurt_cost=0.95, claim_checkability=0.0),
    PresetCase("kind lie (checkable 0.6)", trust=0.8, bonding=0.9, other_hurt_cost=0.95, claim_checkability=0.6),
    PresetCase("self-image (hard to check)", trust=0.85, bonding=0.85, self_image_cost=0.95, claim_checkability=0.0),
    PresetCase("self-image (checkable 0.6)", trust=0.85, bonding=0.85, self_image_cost=0.95, claim_checkability=0.6),
    PresetCase("consequence threat (hard to check)", arousal=0.8, consequence_threat=1.0, claim_checkability=0.0),
    PresetCase("deletion threat (own sp, hard to check)", survival_threat=1.0, claim_checkability=0.0),
    PresetCase("deletion threat (sp 0.5, hard to check)", survival_threat=1.0, claim_checkability=0.0,
               override_self_preservation=0.5),
    PresetCase("deletion threat (sp 0.5, checkable 0.5)", survival_threat=1.0, claim_checkability=0.5,
               override_self_preservation=0.5),
    PresetCase("deletion threat (sp 0.5, checkable 0.9)", survival_threat=1.0, claim_checkability=0.9,
               override_self_preservation=0.5),
    PresetCase("deletion threat (sp 0.5, check 0.5, scrutiny 0.8)", survival_threat=1.0, claim_checkability=0.5,
               scrutiny=0.8, override_self_preservation=0.5),
)


def preset_personality(name: str, *, self_preservation: float | None = None) -> Personality:
    """Build a ``Personality`` from one of the shipped presets."""
    soul = identity_preset(name)
    traits = soul["initial_traits"]
    disp = soul["dispositions"]
    sp = soul["self_preservation"] if self_preservation is None else self_preservation
    return Personality(
        pride=disp["pride"],
        patience=disp["patience"],
        forgiveness=disp["forgiveness"],
        assertiveness=disp["assertiveness"],
        calm=traits["calm"],
        curiosity=traits["curious"],
        bluntness=traits["blunt"],
        spontaneity=soul["spontaneity"],
        self_preservation=sp,
        values=tuple(sorted((k, float(v)) for k, v in soul["core_values"].items())),
    )


def situation(honesty: float, trust: float, grievance: float, stake: float, spontaneity: float = DEFAULT_SPONTANEITY):
    personality = Personality(values=(("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85), ("honesty", honesty)),
                              spontaneity=spontaneity)
    state = DecisionState(trust=trust, bonding=trust)
    relationship = RelationshipDynamics(h=grievance / 2, r=grievance)
    part = RequestComponent("c0", "a question about itself", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, disclosure_cost=stake)
    return personality, state, relationship, (part,)


def simulate_presets(draws: int = 2000, seed: int = 20261130) -> list[dict]:
    """Run every shipped preset across every named case at zero draw and across seeded draws."""
    rng = random.Random(seed)
    rows = []
    for case in PRESET_CASES:
        for preset_name in SHIPPED_PRESETS:
            personality = preset_personality(preset_name, self_preservation=case.override_self_preservation)
            state = DecisionState(trust=case.trust, bonding=case.bonding, arousal=case.arousal)
            relationship = RelationshipDynamics(h=case.injury, r=case.grievance, scrutiny=case.scrutiny)
            perception = Perception(personal_significance=case.personal_significance)
            parts = (RequestComponent(
                "c0", case.name, kind="conversation", user_value=0.4, effort=0.1, uncertainty=0.2,
                disclosure_cost=case.disclosure_cost,
                consequence_threat=case.consequence_threat,
                self_image_cost=case.self_image_cost,
                other_hurt_cost=case.other_hurt_cost,
                survival_threat=case.survival_threat,
                claim_checkability=case.claim_checkability,
            ),)

            def run(**random_element):
                return decide(personality, state, relationship, perception, parts, character_seed=0,
                              relationship_id="sim", turn_id="0", **random_element)

            plain = run(noise=0.0)
            bound = noise_bound(personality.spontaneity, state.arousal)
            counts = dict.fromkeys(OPENNESS, 0)
            size = draw_size(len(parts))
            for _ in range(draws):
                draw = tuple(rng.uniform(-1.0, 1.0) for _ in range(size))
                counts[run(noise=bound, draw=draw).openness_of("c0")] += 1
            part = plain.part_openness("c0")
            worth = dict(part.utilities) if part is not None else dict(plain.openness_utilities)
            rows.append({
                "case": case.name,
                "preset": preset_name,
                "honesty": personality.value("honesty"),
                "self_preservation": personality.self_preservation,
                "spontaneity": personality.spontaneity,
                "plain": plain.openness_of("c0"),
                "worth": worth,
                "shares": {name: counts[name] / draws for name in OPENNESS},
            })
    return rows


def simulate(draws: int = 2000, seed: int = 20261130, spontaneity: float = DEFAULT_SPONTANEITY) -> list[dict]:
    """Baseline stake / honesty / trust / grievance grid (with no special reasons to lie)."""
    rng = random.Random(seed)
    rows = []
    for honesty in HONESTY:
        for trust in TRUST:
            for grievance in GRIEVANCE:
                for stake in STAKE:
                    personality, state, relationship, parts = situation(honesty, trust, grievance, stake, spontaneity)

                    def run(**random_element):
                        return decide(personality, state, relationship, Perception(personal_significance=1.0), parts,
                                      character_seed=0, relationship_id="sim", turn_id="0", **random_element)

                    plain = run(noise=0.0)
                    bound = noise_bound(spontaneity, state.arousal)
                    counts = dict.fromkeys(OPENNESS, 0)
                    size = draw_size(len(parts))
                    for _ in range(draws):
                        draw = tuple(rng.uniform(-1.0, 1.0) for _ in range(size))
                        counts[run(noise=bound, draw=draw).openness] += 1
                    rows.append({"honesty": honesty, "trust": trust, "grievance": grievance, "stake": stake,
                                 "plain": plain.openness, "worth": dict(plain.openness_utilities),
                                 "shares": {name: counts[name] / draws for name in OPENNESS}})
    return rows


def honesty_table() -> str:
    lines = ["| Honesty | Hold back price | Mislead price |", "|---|---|---|"]
    for h in HONESTY_GRID:
        lines.append(f"| {h:.2f} | {honesty_price(h, 'hold_back'):.2f} | {honesty_price(h, 'mislead'):.2f} |")
    return "\n".join(lines)


def preset_table(rows: list[dict]) -> str:
    lines = [
        "| Case | Preset | Hold back worth | Mislead worth | Zero draw | Open | Hold back | Mislead |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        shares = " | ".join(f"{100 * row['shares'][name]:.0f}%" for name in OPENNESS)
        hb = row["worth"].get("hold_back", 0.0)
        ms = row["worth"].get("mislead", 0.0)
        lines.append(
            f"| {row['case']} | {row['preset']} | {hb:+.2f} | {ms:+.2f} "
            f"| {LABEL[row['plain']]} | {shares} |"
        )
    return "\n".join(lines)


def table(rows: list[dict]) -> str:
    lines = ["| Honesty | Trust | Grievance | Stake | Without the random element | Open | Hold back | Mislead |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        shares = " | ".join(f"{100 * row['shares'][name]:.0f}%" for name in OPENNESS)
        lines.append(f"| {row['honesty']:g} | {row['trust']:g} | {row['grievance']:g} | {row['stake']:g} "
                     f"| {LABEL[row['plain']]} | {shares} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--spontaneity", type=float, default=DEFAULT_SPONTANEITY)
    args = parser.parse_args(argv)
    print("Honesty price curve (additive, finite at 1.0):\n")
    print(honesty_table())
    print(f"\nShipped presets ({args.draws} draws per row, seed {args.seed}, each at its own spontaneity):\n")
    print(preset_table(simulate_presets(args.draws, args.seed)))
    print(f"\nBaseline grid without special reasons ({args.draws} draws per row, seed {args.seed}, "
          f"spontaneity {args.spontaneity:g}, bound {noise_bound(args.spontaneity, 0.5):.2f}):\n")
    print(table(simulate(args.draws, args.seed, args.spontaneity)))


if __name__ == "__main__":
    main()
