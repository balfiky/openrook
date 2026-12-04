# Round G1 learning

Run `python3 -m openrook_tools.learning_sim` to reproduce the tables. The first table starts each encounter from the preset's birth, uses full confidence and the live influence rule, and asks to lower calm. Each cell shows the absolute step and whether it cleared the gate.

The second table reads thirty successful readings of one strongly held interest (strength 0.8), each with its own evidence, each tied to that interest and each proposing to lower calm. It runs the real functions on a clock the simulation controls, which is the clock the developing self reads. Each preset is run twice, with the readings one wake apart (`life_wake_interval_seconds`, 15 minutes) and one day apart. Every reading also strengthens the interest, so its resonance rises towards 1.0, as it did before the dampers. Columns: calm at the end; the change from birth; the change from birth when the same thirty readings carry no ties (resonance 0, the ordinary two-sitting lane); what resonance added, reading by reading (each step's excess over the same reading without ties, since calm reaches its floor of 0.0 either way and the totals alone would hide it); the largest single step; how many steps were above `SLOW_STEP` (0.03); and how many readings passed the gate. The simulation fixes the readings to isolate the feedback. Actual wake selection continues to price other options and count satiation.

**Does it still run away?** Not through resonance. Before the dampers, each of these readings took a step near the ceiling and calm reached 0.0 within about ten readings. Now the first nerve hit takes one large step (0.076 to 0.096), and the next ones fall to near the ordinary step within two or three readings: a full 0.15 step makes that source fully used to it for that number, and what resonance adds is halved by 0.15 of displacement and gone at 0.30. Readings 15 minutes apart do not each take a large step (two or three steps above 0.03 in thirty); a day apart the source has faded a little between readings, so it adds a little more (five steps above 0.03). What resonance added stays between 0.10 and 0.15 in every row, under the 0.30 bound. Calm still reaches 0.0 after thirty same-sided readings in every row, and it does so in the control column as well: that is the unchanged ordinary lane (one step of about 0.025 for each separate sitting that says the same thing), not resonance, and no existing behaviour of it was changed.

Two dampers, both from state, limit what resonance adds to a core number; with resonance 0 nothing changes. **Getting used to it (habituation):** for each pair of tie source (the touched record's id or the touched person's canonical key) and core number `(domain, key)` the self keeps a level in [0, 1] (table `self_habituation` in the developing self's own database, not in the state the writer is shown, since its sources are people). When a slow step that resonance enlarged (it passed the gate only because of resonance, or its cap was above `SLOW_STEP`) is taken, the level of every source that contributed a term rises by `abs(size) / SLOW_CEILING`, to at most 1.0. The level halves every `HABITUATION_HALF_LIFE_SECONDS` (3 days) from the time it was last changed, whenever it is read, by wall time only. Each term of a slow-lane proposal's resonance is multiplied by `1 - level` before the terms combine. Fast-lane records and the mood are not habituated. Wipe memory removes a person's levels; the table is in the same database as the rest of the self, so restart and archive carry it. **Pull back to its authored self (elasticity):** with `d = |current - birth|` (`DevelopingSelf.birth()`; a drive's `birth_baseline`; 0 for what the birth never named) a step that moves the number further from birth gets `elasticity = max(0, 1 - d / PULL_RANGE)`, `PULL_RANGE = 0.30`, on the resonance term of the gate sum and on the part of the cap above `SLOW_STEP`. A step toward birth is not resisted. Resonance alone therefore never carries a core number more than 0.30 from how it was authored; ordinary development (two sittings, at most `SLOW_STEP`) still can. The step's `reach` record carries, for every term, the level it met (`habituation`, the term as felt, and the level after) and for the step the `displacement`, the `elasticity` and the resonance before habituation (`raw_resonance`), so the owner can see why a step was smaller. The mood uses the digest's own resonance and is not habituated.

The third table shows the change in arousal and valence from a neutral mood. The tone has arousal 1, valence 0, intensity 1. The live speaker has trust 0.5. The reading weight is 0.03 with zero resonance and 0.15 at full resonance. The existing mood engine applies the same contagion factor and decay.

For an interest the resonance term is its strength. For other records it is one minus standing. A core number uses its bounded value and the four-sitting authored prior. A person supplies the greater of their live injury and grievance. Distinct terms combine as one minus the product of their unused shares. No terms give 0. An interest at 0.5 gives 0.5. A belief standing at 0.3 plus a hurt at 0.5 gives 0.85.

The slow gate is `same-side weight + 0.9 * resonance * (0.5 + 0.5 * openness) > 1.0`. The cap is `0.03 + 0.12 * resonance * (0.35 + 0.65 * openness)`, bounded at 0.15 so one text cannot invert an authored temperament. The step rate also scales with the digest's certainty and influence. The open-mindedness formula kept its starting weights since the presets span 0.2595. Research mode keeps the original prompts, steps, tables and stored record shapes.

| Preset | Open-mindedness | 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- | --- |
| Steady companion | 0.5500 | 0.000 (waits) | 0.000 (waits) | 0.000 (waits) | 0.079 (passes) | 0.097 (passes) |
| Sharp operator | 0.4500 | 0.000 (waits) | 0.000 (waits) | 0.000 (waits) | 0.073 (passes) | 0.089 (passes) |
| Research partner | 0.7095 | 0.000 (waits) | 0.000 (waits) | 0.000 (waits) | 0.092 (passes) | 0.114 (passes) |
| Warm mentor | 0.6000 | 0.000 (waits) | 0.000 (waits) | 0.000 (waits) | 0.082 (passes) | 0.101 (passes) |
| Custom | 0.5500 | 0.000 (waits) | 0.000 (waits) | 0.000 (waits) | 0.079 (passes) | 0.097 (passes) |

| Preset | Readings | Final calm | Change from birth | Same readings without ties | Added by resonance | Largest step | Steps over 0.03 | Passed the gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Steady companion | 15 minutes | 0.000 | 0.800 | 0.731 | 0.109 | 0.082 | 3 | 30 of 30 |
| Steady companion | a day | 0.000 | 0.800 | 0.731 | 0.143 | 0.082 | 5 | 30 of 30 |
| Sharp operator | 15 minutes | 0.000 | 0.550 | 0.550 | 0.104 | 0.076 | 3 | 30 of 30 |
| Sharp operator | a day | 0.000 | 0.550 | 0.550 | 0.137 | 0.076 | 5 | 30 of 30 |
| Research partner | 15 minutes | 0.000 | 0.750 | 0.750 | 0.118 | 0.096 | 2 | 30 of 30 |
| Research partner | a day | 0.000 | 0.750 | 0.750 | 0.151 | 0.096 | 5 | 30 of 30 |
| Warm mentor | 15 minutes | 0.000 | 0.800 | 0.737 | 0.111 | 0.086 | 3 | 30 of 30 |
| Warm mentor | a day | 0.000 | 0.800 | 0.737 | 0.145 | 0.086 | 5 | 30 of 30 |
| Custom | 15 minutes | 0.000 | 0.800 | 0.731 | 0.109 | 0.082 | 3 | 30 of 30 |
| Custom | a day | 0.000 | 0.800 | 0.731 | 0.143 | 0.082 | 5 | 30 of 30 |

| Preset | Text at 0 | Text at 1 | Live message |
| --- | --- | --- | --- |
| Steady companion | +0.00450 / -0.00450 | +0.02250 / -0.02250 | +0.01500 / -0.01500 |
| Sharp operator | +0.00450 / -0.00450 | +0.02250 / -0.02250 | +0.03375 / -0.03375 |
| Research partner | +0.00450 / -0.00450 | +0.02250 / -0.02250 | +0.01875 / -0.01875 |
| Warm mentor | +0.00450 / -0.00450 | +0.02250 / -0.02250 | +0.01500 / -0.01500 |
| Custom | +0.00450 / -0.00450 | +0.02250 / -0.02250 | +0.01500 / -0.01500 |
