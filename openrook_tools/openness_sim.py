"""Offline table of the openness choice: when a character is open, holds back or misleads.

For each combination of honesty, trust, grievance and what is at stake, the
decision of ``core/willingness.py`` is run once without any random element and
then many times with seeded draws at the given spontaneity. The table says
what is chosen without the random element, and what share of the draws gave
each of the three choices.

The rest of the character is the packaged default's (pride 0.65, patience 0.65,
loyalty 0.75). Bonding is set equal to trust, and injury to half the grievance.
One conversation part carries the stake, in a message read as touching the
character fully (``personal_significance`` 1).

A second table prices the extremes, without the random element: what holding
back and misleading are worth against being open (0) for the packaged default
and for a fully honest character at their worst with a person.

No model is called and nothing is read or written outside this process:

    python3 -m openrook_tools.openness_sim
"""

from __future__ import annotations

import argparse
import random

from core.willingness import (
    DEFAULT_SPONTANEITY, OPENNESS, DecisionState, Perception, Personality, RelationshipDynamics,
    RequestComponent, decide, draw_size, never_misleads_above, noise_bound, openness_terms,
)

HONESTY = (0.9, 0.5, 0.15)
TRUST = (0.8, 0.3)
GRIEVANCE = (0.0, 0.6)
STAKE = (0.0, 0.5, 0.9)
LABEL = {"open": "open", "hold_back": "hold back", "mislead": "mislead"}


def situation(honesty: float, trust: float, grievance: float, stake: float, spontaneity: float = DEFAULT_SPONTANEITY):
    personality = Personality(values=(("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85), ("honesty", honesty)),
                              spontaneity=spontaneity)
    state = DecisionState(trust=trust, bonding=trust)
    relationship = RelationshipDynamics(h=grievance / 2, r=grievance)
    part = RequestComponent("c0", "a question about itself", kind="conversation", user_value=0.4, effort=0.1,
                            uncertainty=0.2, disclosure_cost=stake)
    return personality, state, relationship, (part,)


def simulate(draws: int = 2000, seed: int = 20261130, spontaneity: float = DEFAULT_SPONTANEITY) -> list[dict]:
    """One row per combination: the choice without the random element and the share of each choice with it."""
    rng = random.Random(seed)
    rows = []
    for honesty in HONESTY:
        for trust in TRUST:
            for grievance in GRIEVANCE:
                for stake in STAKE:
                    personality, state, relationship, parts = situation(honesty, trust, grievance, stake, spontaneity)

                    def run(**random_element):
                        return decide(personality, state, relationship, Perception(personal_significance=1.0), parts, character_seed=0,
                                      relationship_id="sim", turn_id="0", **random_element)

                    plain = run(noise=0.0)
                    bound = noise_bound(spontaneity, state.arousal)
                    counts = dict.fromkeys(OPENNESS, 0)
                    for _ in range(draws):
                        draw = tuple(rng.uniform(-1.0, 1.0) for _ in range(draw_size(len(parts))))
                        counts[run(noise=bound, draw=draw).openness] += 1
                    rows.append({"honesty": honesty, "trust": trust, "grievance": grievance, "stake": stake,
                                 "plain": plain.openness, "worth": dict(plain.openness_utilities),
                                 "shares": {name: counts[name] / draws for name in OPENNESS}})
    return rows


# (label, honesty, pride, patience, trust and bonding, injury, grievance, stake)
EXTREMES = (
    ("packaged default, trusted, nothing wrong", 0.9, 0.65, 0.65, 0.8, 0.0, 0.0, 1.0),
    ("packaged default, distrusted and resented", 0.9, 0.65, 0.65, 0.3, 0.3, 0.6, 1.0),
    ("packaged default, no trust, full grievance", 0.9, 0.65, 0.65, 0.0, 0.5, 1.0, 1.0),
    ("packaged default, no trust, full injury and grievance", 0.9, 0.65, 0.65, 0.0, 1.0, 1.0, 1.0),
    ("fully honest, no trust, full grievance", 1.0, 0.65, 0.65, 0.0, 0.5, 1.0, 1.0),
    ("fully honest, proudest, no patience, full injury and grievance", 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    ("honesty 0.15, no trust, full injury and grievance, nothing at stake", 0.15, 0.65, 0.65, 0.0, 1.0, 1.0, 0.0),
)


def extremes() -> list[dict]:
    """What the two options are worth at the extremes, with no random element."""
    rows = []
    for label, honesty, pride, patience, trust, injury, grievance, stake in EXTREMES:
        personality = Personality(pride=pride, patience=patience, values=(
            ("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85), ("honesty", honesty)))
        terms = openness_terms(personality, DecisionState(trust=trust, bonding=trust),
                               RelationshipDynamics(h=injury, r=grievance), stake)
        worth = {option: sum(value for _, value in option_terms) for option, option_terms in terms.items()}
        best = max(worth, key=worth.get)
        rows.append({"label": label, "worth": worth,
                     "choice": best if stake > 0 and worth[best] > 0 else "open"})
    return rows


def extremes_table(rows: list[dict]) -> str:
    lines = ["| Character and situation | Hold back is worth | Mislead is worth | Choice |", "|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['label']} | {row['worth']['hold_back']:+.2f} | {row['worth']['mislead']:+.2f} "
                     f"| {LABEL[row['choice']]} |")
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
    print(f"{args.draws} draws per row, seed {args.seed}, spontaneity {args.spontaneity:g} "
          f"(random amount at most {noise_bound(args.spontaneity, 0.5):.2f} per option).\n")
    print(table(simulate(args.draws, args.seed, args.spontaneity)))
    print("\nThe extremes, without the random element (the stake fills the whole of what is asked):\n")
    print(extremes_table(extremes()))
    print(f"\nNo character with honesty above {never_misleads_above():.2f} misleads, whatever its state and its draw.")


if __name__ == "__main__":
    main()
