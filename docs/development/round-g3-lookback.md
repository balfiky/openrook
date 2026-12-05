# Round G3 look-backs

An accepted change to an opinion, interest, question, taste or attitude can put
one look-back per tied person on the wake agenda. It takes the episodes from
that proposal's verified person ties. Questions are part of interest records.
G1 chooses the excerpts from relationship state and recency and bounds them to
three episodes of 600 characters each. Life History keeps the accepted change
and the excerpts together. It merges repeated ties to the same episode within
the change.

`willingness-1.12` gives the option a value of three times the absolute step
size times the larger of closeness and resentment, each bounded as in the wake
options. The step's pull halves in 72 hours. Taking it up halves its pull at
first, and that effect eases on the same 12-hour time scale as reflection. A
step of 0.25 and a bond of 0.60 give a fresh option value of 0.45, or 0.225
immediately after one attempt.
An accepted question refinement with a step size of zero has zero deterministic
benefit. Look-back effort is 0.18 versus reflection's 0.15. A completed look-back
uses 0.045 of available energy versus 0.0375 for a completed reflection.
Earlier policies replay under their own versions. Research stays on
`willingness-1.6` with its original prompts, record shapes and tables.

A selected look-back uses one optional re-appraisal call under the wake's
existing call budget. It receives the person, before and after view, and cited
episodes as JSON data. The reply supplies one fact per episode. The reading's
quotation rule withdraws any fact whose quote fails to stand in that episode.
A malformed or cut-off answer leaves the matter waiting and changes no
relationship figures, mood or energy.

Each grounded change in reading takes a share of a live relationship update.
The share is the view's current G1 standing times the fact's confidence times
`0.5 * (1 - 0.5 * max(injury, grievance))`. The last factor is 0.500 when both
figures are zero, 0.375 when the larger is 0.50, and 0.250 when it reaches 1.0.
At standing 0.50 and full fact confidence those are 25%, 18.75% and 12.5% of
the live update. The figures are read again after each episode, oldest first.
Each act contributes to the accumulated grievance and a high injury or
grievance reduces the weight of the next act.

A more hostile reading uses the live harm terms. A less hostile one uses the
reported likelihood of non-hostile intent in the same signal. That signal
relieves injury and grievance in proportion to forgiveness and contributes to
the live trust recovery term. The shared mood responds to the moved injury and
grievance through the same rule as after a turn. Closeness and resentment
follow the updated state. Hindsight adds zero repair evidence and zero scrutiny.

The person's database commits the re-appraisal and its once-only record
together. A complete answer settles the whole batch, including withdrawn or
unchanged facts. Life History then retires the matter and the owner can read the
change, the excerpts, the facts and their effects in Study and How it has
changed. A later accepted change has its own identity. Restart and archive
preserve the records. Wipe memory removes the person's matters, re-appraisal
records, wake satiation and Study entries.

## Simulation

Run `python3 -m openrook_tools.learning_sim --look-back`. Each run uses a shipped
preset and the real wake and stores. One opinion's confidence rises from 0.36
to 0.584, with ties to three episodes each for two people. The close person
starts with injury 0.15, grievance 0.14 and trust 0.90. The person with a held
grievance starts at 0.55, 0.65 and 0.32. Shared bonding starts at 0.68. The
clock runs for 96 wakes at the default 15-minute interval with draw seed
`20261205`. Both people compete in each run. Tools are off and the console
has no delivery channel so the figures track internal wake choices. The model
returns the same direction for all six facts, with confidence 1.0. Injury, grievance and trust
are measured immediately before and after the look-back. The day-end figures
include ordinary recovery. The damping column shows the factor for each of
the three episodes before multiplying by standing and confidence.

| Preset | Person | Hindsight | Look-backs/wakes | Injury | Grievance | Trust | Damping by episode | Day end (injury / grievance / trust) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Steady companion | Close | more hostile | 1/96 | 0.132 → 0.368 | 0.139 → 0.261 | 0.900 → 0.861 | 0.465 / 0.444 / 0.425 | 0.000 / 0.184 / 0.861 |
| Steady companion | Grievance | more hostile | 1/96 | 0.424 → 0.531 | 0.645 → 0.693 | 0.320 → 0.310 | 0.339 / 0.335 / 0.331 | 0.000 / 0.492 / 0.310 |
| Steady companion | Close | less hostile | 1/96 | 0.132 → 0.112 | 0.139 → 0.130 | 0.900 → 0.901 | 0.465 / 0.466 / 0.467 | 0.000 / 0.092 / 0.901 |
| Steady companion | Grievance | less hostile | 1/96 | 0.424 → 0.378 | 0.645 → 0.612 | 0.320 → 0.322 | 0.339 / 0.341 / 0.344 | 0.000 / 0.434 / 0.322 |
| Sharp operator | Close | more hostile | 1/96 | 0.112 → 0.396 | 0.139 → 0.286 | 0.900 → 0.857 | 0.465 / 0.444 / 0.420 | 0.000 / 0.223 / 0.857 |
| Sharp operator | Grievance | more hostile | 1/96 | 0.499 → 0.612 | 0.648 → 0.709 | 0.320 → 0.308 | 0.338 / 0.333 / 0.328 | 0.000 / 0.549 / 0.308 |
| Sharp operator | Close | less hostile | 1/96 | 0.124 → 0.115 | 0.139 → 0.135 | 0.900 → 0.901 | 0.465 / 0.466 / 0.466 | 0.000 / 0.105 / 0.901 |
| Sharp operator | Grievance | less hostile | 1/96 | 0.499 → 0.474 | 0.648 → 0.634 | 0.320 → 0.321 | 0.338 / 0.339 / 0.340 | 0.000 / 0.491 / 0.321 |
| Research partner | Close | more hostile | 1/96 | 0.127 → 0.332 | 0.139 → 0.235 | 0.900 → 0.868 | 0.465 / 0.449 / 0.432 | 0.000 / 0.150 / 0.868 |
| Research partner | Grievance | more hostile | 1/96 | 0.392 → 0.486 | 0.644 → 0.681 | 0.320 → 0.311 | 0.339 / 0.336 / 0.333 | 0.000 / 0.435 / 0.311 |
| Research partner | Close | less hostile | 1/96 | 0.127 → 0.102 | 0.139 → 0.126 | 0.900 → 0.901 | 0.465 / 0.466 / 0.467 | 0.000 / 0.080 / 0.901 |
| Research partner | Grievance | less hostile | 1/96 | 0.392 → 0.334 | 0.644 → 0.598 | 0.320 → 0.322 | 0.339 / 0.343 / 0.347 | 0.000 / 0.382 / 0.322 |
| Warm mentor | Close | more hostile | 1/96 | 0.085 → 0.279 | 0.138 → 0.208 | 0.900 → 0.871 | 0.466 / 0.460 / 0.445 | 0.000 / 0.094 / 0.871 |
| Warm mentor | Grievance | more hostile | 1/96 | 0.413 → 0.492 | 0.645 → 0.673 | 0.320 → 0.312 | 0.339 / 0.336 / 0.334 | 0.000 / 0.301 / 0.312 |
| Warm mentor | Close | less hostile | 1/96 | 0.085 → 0.059 | 0.138 → 0.116 | 0.900 → 0.901 | 0.466 / 0.467 / 0.469 | 0.000 / 0.052 / 0.901 |
| Warm mentor | Grievance | less hostile | 1/96 | 0.413 → 0.316 | 0.645 → 0.569 | 0.320 → 0.323 | 0.339 / 0.345 / 0.352 | 0.000 / 0.254 / 0.323 |
| Custom | Close | more hostile | 1/96 | 0.132 → 0.368 | 0.139 → 0.261 | 0.900 → 0.861 | 0.465 / 0.444 / 0.425 | 0.000 / 0.184 / 0.861 |
| Custom | Grievance | more hostile | 1/96 | 0.424 → 0.531 | 0.645 → 0.693 | 0.320 → 0.310 | 0.339 / 0.335 / 0.331 | 0.000 / 0.492 / 0.310 |
| Custom | Close | less hostile | 1/96 | 0.132 → 0.112 | 0.139 → 0.130 | 0.900 → 0.901 | 0.465 / 0.466 / 0.467 | 0.000 / 0.092 / 0.901 |
| Custom | Grievance | less hostile | 1/96 | 0.424 → 0.378 | 0.645 → 0.612 | 0.320 → 0.322 | 0.339 / 0.341 / 0.344 | 0.000 / 0.434 / 0.322 |

## Test changes

`test_round_g3_lookback.py` covers the learning cycle, competing wake options,
both directions of movement, quotation withdrawal, cut-off and malformed
answers, once-only recovery, restart and archive, and the owner wipe and Study
routes. It pins the 1.11 and 1.6 wakes and research prompts and record shapes
from `git show HEAD:`. Older policy fixtures still run in their existing tests.
The perception fixture pins the new storage fields and policy labels reached
by the guard.

One current policy assertion changed to 1.12 in each of
`test_calibration.py`, `test_debug_api.py`, `test_emotional_quality.py`,
`test_openness_and_thought.py`, `test_own_life.py`, `test_phase11_report.py`,
`test_round_e1_openness.py`, `test_round_e2_lie_memory.py`,
`test_round_f1_self_actions.py`, `test_round_f2_plans.py`,
`test_round_g2_learning.py` and `test_whole_personality.py`.
