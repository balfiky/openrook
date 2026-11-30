"""Offline check of the random element: how often it changes a choice at each spontaneity setting.

Samples situations (a personality, a state, a relationship and one to three
request components with plausible readings), decides each without any random
element, and then decides it again many times with draws at each spontaneity
setting. A choice is one component's grant. Choices are grouped by how clear
they were without the random element (the size of the grant margin), and the
table says what share of them the random element turned around.

No model is called and nothing is read or written outside this process. The
sampling uses a seeded generator so that the table can be reproduced:

    python3 -m openrook_tools.spontaneity_sim
"""

from __future__ import annotations

import argparse
import random
from dataclasses import replace

from core.willingness import (
    DEFAULT_SPONTANEITY, OPENNESS_DRAWS, DecisionState, Perception, Personality, RelationshipDynamics,
    RequestComponent, SAYS, STANDINGS, decide, draw_size, noise_bound,
)

SETTINGS = (0.0, 0.1, 0.25, DEFAULT_SPONTANEITY, 0.75, 1.0)
# How clear a choice was without the random element, by the size of its grant margin.
BANDS = (("very close", 0.0, 0.1), ("moderately close", 0.1, 0.3), ("fairly clear", 0.3, 0.5), ("clear", 0.5, float("inf")))


def _situation(rng: random.Random):
    values = tuple((name, rng.random()) for name in ("kindness", "loyalty", "autonomy", "honesty", "justice"))
    personality = Personality(
        pride=rng.random(), patience=rng.random(), forgiveness=rng.random(), assertiveness=rng.random(),
        calm=rng.random(), curiosity=rng.random(), bluntness=rng.random(), values=values)
    state = DecisionState(
        arousal=min(1.0, max(0.0, rng.gauss(0.5, 0.15))), valence=rng.random(), certainty=rng.random(),
        bonding=rng.random(), energy=rng.uniform(0.3, 1.0), trust=rng.random())
    relationship = RelationshipDynamics(h=rng.random() ** 3, r=rng.random() ** 3)
    components = []
    for index in range(rng.randint(1, 3)):
        kind = rng.choice(("task", "task", "conversation", "conversation", "role"))
        role = kind == "role"
        components.append(RequestComponent(
            f"c{index}", "sampled", kind=kind, user_value=rng.random(), effort=rng.random() * (0.2 if role else 0.8),
            uncertainty=rng.random() * 0.6, user_urgency=rng.choice((0.0, 0.0, rng.random())),
            user_cost=rng.choice((0.0, 0.0, rng.random() * 0.5)), risk=rng.choice((0.0, 0.0, rng.random() * 0.5)),
            autonomy_cost=rng.random() if role else 0.0,
            standing=rng.choice(STANDINGS) if role else "same", whose_say=rng.choice(SAYS) if role else "own",
            value_effects=tuple((name, rng.uniform(-1, 1)) for name, _ in rng.sample(values, rng.randint(0, 2)))))
    return personality, state, relationship, tuple(components)


def simulate(situations: int = 4000, draws: int = 50, seed: int = 20261129) -> dict:
    """Flip counts per spontaneity setting and margin band: {setting: {band: [flipped, total]}}."""
    rng = random.Random(seed)
    counts = {setting: {name: [0, 0] for name, _, _ in BANDS} for setting in SETTINGS}
    turns = {setting: [0, 0] for setting in SETTINGS}
    for number in range(situations):
        personality, state, relationship, components = _situation(rng)

        def run(**random_element):
            return decide(personality, state, relationship, Perception(), components,
                          character_seed=0, relationship_id="sim", turn_id=str(number), **random_element)

        plain = run(noise=0.0)
        # Grants only: the two openness numbers are left out, which also keeps the sampled draws
        # what they were before openness was added, so the table is reproduced exactly.
        size = draw_size(len(components)) - OPENNESS_DRAWS
        samples = [tuple(rng.uniform(-1.0, 1.0) for _ in range(size)) for _ in range(draws)]
        for setting in SETTINGS:
            bound = noise_bound(replace(personality, spontaneity=setting).spontaneity, state.arousal)
            for draw in samples:
                decision = run(noise=bound, draw=draw)
                turns[setting][0] += decision.grants != plain.grants
                turns[setting][1] += 1
                for before, after in zip(plain.components, decision.components):
                    if not before.component.feasible:
                        continue
                    band = next(name for name, low, high in BANDS if low <= abs(before.margin) < high)
                    counts[setting][band][0] += before.granted != after.granted
                    counts[setting][band][1] += 1
    return {"choices": counts, "turns": turns, "situations": situations, "draws": draws, "seed": seed}


def table(result: dict) -> str:
    def share(pair) -> str:
        return f"{100 * pair[0] / pair[1]:.1f}%" if pair[1] else "n/a"

    names = [name for name, _, _ in BANDS]
    lines = ["| Spontaneity | " + " | ".join(
        f"{name} ({low:g} to {high:g})" if high != float("inf") else f"{name} (from {low:g})"
        for name, low, high in BANDS) + " | Turns with any grant changed |",
        "|---|" + "---|" * (len(names) + 1)]
    for setting in SETTINGS:
        label = f"{setting:g}" + (" (default)" if setting == DEFAULT_SPONTANEITY else "")
        lines.append(f"| {label} | " + " | ".join(share(result["choices"][setting][name]) for name in names)
                     + f" | {share(result['turns'][setting])} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--situations", type=int, default=4000)
    parser.add_argument("--draws", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args(argv)
    result = simulate(args.situations, args.draws, args.seed)
    print(f"{result['situations']} sampled situations, {result['draws']} draws each, seed {result['seed']}.")
    print("Share of choices (one component's grant) that the random element turned around, by how clear")
    print("the choice was without it (size of the grant margin):\n")
    print(table(result))
    default = result["choices"][DEFAULT_SPONTANEITY]
    print("\nChoices per band at each setting: " + ", ".join(f"{name} {default[name][1]}" for name, _, _ in BANDS))


if __name__ == "__main__":
    main()
