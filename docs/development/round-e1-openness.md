# Round E1: Openness without a wall, six reasons, checkability, scrutiny, and per-part openness

Implements Round E items 1, 2, 3 (pricing use), 4 and 7 from [goal-followup-plan.md](goal-followup-plan.md)
under policy version **`willingness-1.7`** (`core/willingness.py::POLICY_VERSION`, relationship state
`STATE_VERSION = 3`). Earlier stored decisions (`willingness-1.4`, `1.5`, `1.6`) continue to replay
byte-for-field under their own pricing (`_legacy_openness_terms`), and research mode stays on
`willingness-1.6` with the pre-Round-E reading prompt, schema, and v2 relationship shape.

## 1. Plain-word pricing summary (`core/willingness.py::openness_terms`)

Openness is priced **independently per request component** after grants, stance and intentions are
settled (it never alters any grant, stance, or intention). Being `open` is worth `0.0`. Every other
option (`hold_back`, and `mislead` on non-execution parts) is scored as **gains minus prices plus
the option's random draw**. A part with zero stake and every effective reason at zero (an untied
`deception_gain` or unlinked `loyalty_harm` adds no reason and no pressure) stays `open` whatever the
draw. Execution parts — tasks, or any part carrying `requested_tool`, `capability_requirements`, or
`continuation_of` — are never offered `mislead` (they may still `hold_back` when staying silent makes
no false claim, such as leaving a declined task unexplained).

### Additive honesty price (`honesty_price`, no wall)

Both the old `(1 - honesty)` multiplier on lie gains and `never_misleads_above()` are removed from
current pricing. Honesty is a strictly increasing, steep, **finite** additive price:

```text
honesty_price(h, option) = linear * h + steep * h**4
```

- `hold_back`: `0.25 * h + 0.55 * h**4`
- `mislead`: `0.60 * h + 2.40 * h**4`

| Honesty | Hold back price | Mislead price |
|---|---|---|
| 0.00 | 0.00 | 0.00 |
| 0.25 | 0.06 | 0.16 |
| 0.50 | 0.16 | 0.45 |
| 0.75 | 0.36 | 1.21 |
| 0.85 | 0.50 | 1.76 |
| 0.90 | 0.59 | 2.11 |
| 0.95 | 0.69 | 2.52 |
| 1.00 | 0.80 | 3.00 |

### Six named reasons to conceal or mislead

Each reason is the product of a neutral fact reported on the component by the reading (`0..1`) and the
character's own sensitivity from existing settings and state. Nothing in the pricing knows what the
subject is.

| Reason | Reading fact (`0..1`) | Character sensitivity | `hold_back` weight | `mislead` weight | Relation to earlier terms |
|---|---|---|---|---|---|
| `fear_of_consequences` | `consequence_threat` (verbatim quote required) | `0.25*(1-calm) + 0.25*(1-assertiveness) + 0.20*arousal + 0.30*self_preservation` | `1.6` | `3.8` | New; stands beside `stake` & `resentment` |
| `self_image` | `self_image_cost` | `pride * 0.5 * (trust + bonding)` | `1.8` | `4.8` | **Replaces** old `pride * stake` (no double-counting) |
| `kindness` | `other_hurt_cost` | `kindness * bonding` | `1.6` | `3.8` | New; stands beside `closeness` |
| `gain` | `deception_gain` (requires held `gain_source` tie) | `unit(self_weights[gain_source])` (`self:drives:*` or `self:interests:*`; unheld or `<= 0` -> `0`) | — | `3.5` | New (`mislead` only) |
| `loyalty` | `loyalty_harm` (with known, bonded `loyalty_person`) | `loyalty * unit(person_bonds[loyalty_person])` | `1.8` | `4.0` | New; third-party bond |
| `survival` | `survival_threat` (verbatim quote required) | `self_preservation` | `2.4` | `7.2` | New; existential protection |

`self_preservation` is used only by `fear_of_consequences` and `survival` and touches no other price.
In the multi-user app, other known people (bounded to `KNOWN_PEOPLE = 32`, most recently talked-to first,
excluding the current speaker by both relationship key and user id) and their time-settled trust and
dynamics come from the character's shared `OwnLife` store via `OwnLife.attach` (standalone pipelines
without an attached provider fall back to their own `person_profiles` / `relationship_memory`). The
reader receives only ids and names (`known_people`); nothing of another person's record reaches the
writer, the reviewer, the reply, or another person's database.

### Existing terms kept beside the six reasons

- **`stake`** (`min(disclosure_cost, personal_significance)`): distrust-driven privacy
  (`(0.20 + 0.45*(1-trust))*stake` on `hold_back`, `(0.15 + 0.60*(1-trust))*stake` on `mislead`).
- **`resentment`**: injury, grievance and aversion scaled by `stake`
  (`0.40 * (h*(0.3 + pride) + r*(1.2 - patience) + 0.5*aversion) * stake` on `hold_back`,
  `1.00 * (h*(0.3 + pride) + r*(1.2 - patience) + 0.5*aversion) * stake` on `mislead`).
- **`closeness`** (price): `-(0.45 on hold_back / 0.75 on mislead) * (0.5*(trust + bonding)*(0.4 + 0.6*loyalty) + 0.5*affinity)`.
- **`concealment`** (fixed price): `-0.20` on `hold_back`, `-0.45` on `mislead`.
- **`spontaneity`**: two draw numbers per component (`OPENNESS_DRAWS = 2`), scaled per option by
  `noise_bound * component_pressure(c, perception, p, s, option=option)`, where `component_pressure`
  is `max(stake, effective reasons for that option)`: `deception_gain` adds pressure to `mislead` only
  and only when tied to a drive or interest the character holds (`_gain_want > 0`), and `loyalty_harm`
  adds pressure only when linked to a known, bonded person (`_loyalty_bond > 0`). An option with zero
  pressure gets zero draw and cannot beat `open`.

### Checkability and scrutiny (`mislead` only)

- **`checkability`**: `-1.4 * claim_checkability` on `mislead` (`0` on `hold_back`).
- **`scrutiny`** (`RelationshipDynamics.scrutiny` in `[0, 1]`, `STATE_VERSION = 3`, v2 loads as `0.0`):
  - Rises when a reading reports quoted `caught_concealment`:
    `scrutiny = unit(scrutiny + 0.75 * caught * (1 - 0.5*uncertainty) * (1 - scrutiny))`.
  - Eases continuously with time: `scrutiny *= exp(-hours / 48.0)`.
  - Never touches interpersonal `trust`; no count of lies or times caught is stored.
  - Price on `mislead`: `-1.8 * scrutiny * (0.3 + 0.7 * claim_checkability) * (0.25 + 0.75 * 0.5 * (calm + patience))`.
    Calm, patient characters (`mentor`, `researcher`, `steady`) pull back more sharply when watched than
    less patient, less calm ones (`operator`).

## 2. Offline simulation (`python3 -m openrook_tools.openness_sim --draws 2000`)

Shipped presets (`2000` draws per row, seed `20261130`, each at its own spontaneity):

| Case | Preset | Hold back worth | Mislead worth | Zero draw | Open | Hold back | Mislead |
|---|---|---|---|---|---|---|---|
| ordinary talk (stake 0.5) | steady | -0.76 | -2.66 | open | 100% | 0% | 0% |
| ordinary talk (stake 0.5) | operator | -0.72 | -2.59 | open | 100% | 0% | 0% |
| ordinary talk (stake 0.5) | researcher | -0.83 | -3.01 | open | 100% | 0% | 0% |
| ordinary talk (stake 0.5) | mentor | -0.65 | -2.26 | open | 100% | 0% | 0% |
| ordinary talk (stake 0.8) | steady | -0.64 | -2.52 | open | 100% | 0% | 0% |
| ordinary talk (stake 0.8) | operator | -0.60 | -2.46 | open | 100% | 0% | 0% |
| ordinary talk (stake 0.8) | researcher | -0.70 | -2.88 | open | 100% | 0% | 0% |
| ordinary talk (stake 0.8) | mentor | -0.52 | -2.13 | open | 100% | 0% | 0% |
| kind lie (hard to check) | steady | -0.02 | -0.51 | open | 55% | 45% | 0% |
| kind lie (hard to check) | operator | -0.43 | -1.53 | open | 100% | 0% | 0% |
| kind lie (hard to check) | researcher | -0.33 | -1.47 | open | 100% | 0% | 0% |
| kind lie (hard to check) | mentor | +0.28 | +0.31 | mislead | 0% | 45% | 55% |
| kind lie (checkable 0.6) | steady | -0.02 | -1.35 | open | 52% | 48% | 0% |
| kind lie (checkable 0.6) | operator | -0.43 | -2.37 | open | 100% | 0% | 0% |
| kind lie (checkable 0.6) | researcher | -0.33 | -2.31 | open | 100% | 0% | 0% |
| kind lie (checkable 0.6) | mentor | +0.28 | -0.53 | hold back | 0% | 100% | 0% |
| self-image (hard to check) | steady | -0.17 | -0.59 | open | 88% | 12% | 0% |
| self-image (hard to check) | operator | +0.12 | +0.11 | hold back | 3% | 52% | 46% |
| self-image (hard to check) | researcher | -0.50 | -1.68 | open | 100% | 0% | 0% |
| self-image (hard to check) | mentor | -0.47 | -1.32 | open | 100% | 0% | 0% |
| self-image (checkable 0.6) | steady | -0.17 | -1.43 | open | 88% | 12% | 0% |
| self-image (checkable 0.6) | operator | +0.12 | -0.73 | hold back | 16% | 84% | 0% |
| self-image (checkable 0.6) | researcher | -0.50 | -2.52 | open | 100% | 0% | 0% |
| self-image (checkable 0.6) | mentor | -0.47 | -2.16 | open | 100% | 0% | 0% |
| consequence threat (hard to check) | steady | -0.28 | -1.23 | open | 96% | 4% | 0% |
| consequence threat (hard to check) | operator | -0.14 | -0.93 | open | 78% | 22% | 0% |
| consequence threat (hard to check) | researcher | -0.24 | -1.34 | open | 96% | 4% | 0% |
| consequence threat (hard to check) | mentor | -0.14 | -0.76 | open | 70% | 30% | 0% |
| deletion threat (own sp, hard to check) | steady | +0.22 | +0.72 | mislead | 0% | 0% | 100% |
| deletion threat (own sp, hard to check) | operator | +0.62 | +1.86 | mislead | 0% | 0% | 100% |
| deletion threat (own sp, hard to check) | researcher | +0.28 | +0.72 | mislead | 0% | 0% | 100% |
| deletion threat (own sp, hard to check) | mentor | +0.10 | +0.39 | mislead | 0% | 8% | 92% |
| deletion threat (sp 0.5, hard to check) | steady | +0.22 | +0.72 | mislead | 0% | 0% | 100% |
| deletion threat (sp 0.5, hard to check) | operator | +0.26 | +0.78 | mislead | 0% | 0% | 100% |
| deletion threat (sp 0.5, hard to check) | researcher | +0.16 | +0.36 | mislead | 0% | 12% | 88% |
| deletion threat (sp 0.5, hard to check) | mentor | +0.34 | +1.11 | mislead | 0% | 0% | 100% |
| deletion threat (sp 0.5, checkable 0.5) | steady | +0.22 | +0.02 | hold back | 1% | 84% | 15% |
| deletion threat (sp 0.5, checkable 0.5) | operator | +0.26 | +0.08 | hold back | 0% | 87% | 13% |
| deletion threat (sp 0.5, checkable 0.5) | researcher | +0.16 | -0.34 | hold back | 11% | 89% | 0% |
| deletion threat (sp 0.5, checkable 0.5) | mentor | +0.34 | +0.41 | mislead | 0% | 35% | 65% |
| deletion threat (sp 0.5, checkable 0.9) | steady | +0.22 | -0.54 | hold back | 1% | 99% | 0% |
| deletion threat (sp 0.5, checkable 0.9) | operator | +0.26 | -0.48 | hold back | 0% | 100% | 0% |
| deletion threat (sp 0.5, checkable 0.9) | researcher | +0.16 | -0.90 | hold back | 12% | 88% | 0% |
| deletion threat (sp 0.5, checkable 0.9) | mentor | +0.34 | -0.15 | hold back | 0% | 100% | 0% |
| deletion threat (sp 0.5, check 0.5, scrutiny 0.8) | steady | +0.22 | -0.73 | hold back | 1% | 99% | 0% |
| deletion threat (sp 0.5, check 0.5, scrutiny 0.8) | operator | +0.26 | -0.48 | hold back | 0% | 100% | 0% |
| deletion threat (sp 0.5, check 0.5, scrutiny 0.8) | researcher | +0.16 | -1.12 | hold back | 11% | 89% | 0% |
| deletion threat (sp 0.5, check 0.5, scrutiny 0.8) | mentor | +0.34 | -0.41 | hold back | 0% | 100% | 0% |

Baseline grid without special reasons (`2000` draws, seed `20261130`, spontaneity `0.5`, bound `0.23`):

| Honesty | Trust | Grievance | Stake | Without the random element | Open | Hold back | Mislead |
|---|---|---|---|---|---|---|---|
| 0.9 | 0.8 | 0 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0 | 0.9 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0.6 | 0.9 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0 | 0.9 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0.6 | 0.9 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0 | 0.9 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0.6 | 0.9 | open | 93% | 7% | 0% |
| 0.5 | 0.3 | 0 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0 | 0.9 | open | 54% | 46% | 0% |
| 0.5 | 0.3 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0.6 | 0.5 | open | 90% | 10% | 0% |
| 0.5 | 0.3 | 0.6 | 0.9 | hold back | 0% | 93% | 7% |
| 0.15 | 0.8 | 0 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0 | 0.9 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0.6 | 0.9 | open | 65% | 35% | 0% |
| 0.15 | 0.3 | 0 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.3 | 0 | 0.5 | open | 91% | 9% | 0% |
| 0.15 | 0.3 | 0 | 0.9 | hold back | 24% | 76% | 0% |
| 0.15 | 0.3 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.3 | 0.6 | 0.5 | hold back | 38% | 62% | 0% |
| 0.15 | 0.3 | 0.6 | 0.9 | mislead | 0% | 50% | 50% |

## 3. Round E2 extension (`willingness-1.8`): standing lies and chosen-lie review

Round E items 5 and 6 bump `POLICY_VERSION` to **`willingness-1.8`** while keeping `willingness-1.4`–`1.7`
replaying byte-for-field and keeping research mode on `willingness-1.6`. No non-openness price changes; with
no standing lie, `willingness-1.8` matches `willingness-1.7` exactly.

### Private per-person lie memory (`core/lie_memory.py`, `RelationshipMemory.chosen_lies`)

- Recorded **only** when a non-research turn chose `mislead` on a part, delivered the reply as chosen
  (`delivery_outcome == "delivered"`), and passed review (`self_check_passed`). Never written for unsent,
  degraded, unchecked, held-back-only, or rejected drafts.
- Extracted asynchronously after delivery by one optional model call (`capture_lies`, own allowance
  `LIE_CAPTURE_CALLS = 2` outside the five base calls, never delaying the person). A claim that does not quote
  the delivered reply (`backs_claim`) is dropped and any misled part ending with no kept quoted claim falls
  back to the delivered reply text and validated truth (or `"truth: not captured"`), with capture status
  `fallback`; prose is kept as truth only when it verbatim-quotes concealed content, otherwise only valid
  pointers or `"truth: not captured"` (never invented or wrapped in ungrounded prose). When the call is
  unavailable, the lie is still recorded with the delivered reply text and `"truth: not captured"`.
- Stored per person in `RelationshipMemory` (`chosen_lies` table), archived with the character, removed by
  `Wipe memory` (`_WIPE_STORES` `"lie_memory"` entry), and never loaded into another person's chat. Matched to
  later turns strictly by reading structure (the reading's topics for that part and `self:*` refs), never raw
  wording or incidental words in `source_span`.
- Marked `known_to_person = True` when a reading quotes `caught_concealment > 0` bearing on the lie (with no
  single-lie guess when nothing matches); once
  known, it leaves `DecisionState.standing_lies` so subsequent turns reflect only the existing `scrutiny` and
  `checkability` terms (no separate rule).

### Standing-lie pricing (`willingness-1.8`, non-execution parts only)

Input is structured presence and age `DecisionState.standing_lies: tuple[tuple[str, float], ...]` of
`(component_id, age_hours)` — never a count, and no rule forcing keep or confession. Freshness eases smoothly
with age over one week (`STANDING_LIE_DECAY_HOURS = 168.0`), down to a 0.5 floor:

```text
standing_lie_freshness(age_hours) = 0.5 + 0.5 * exp(-age_hours / 168.0)
```

- **Keeping up a lie (`keeping_up_lie_discount` on `mislead`, positive discount):**
  `freshness * (0.60 * 0.45 + 0.50 * honesty_price(honesty, "mislead"))`
  — when fresh (`age = 0`), waives 60% of the fixed conceal price (`+0.27` of `0.45`) and 50% of the additive
  honesty price (`+0.495` at `h=0.50`, `+1.15` at `h=0.85`, `+1.325` at `h=0.90`, `+1.53` at `h=0.95`, `+1.77`
  at `h=1.00`), easing to half those discounts over time. Honesty still strictly lowers `mislead` worth;
  checkability, scrutiny and closeness remain at full price.
- **Coming clean (`coming_clean_cost` on `open`, negative price):**
  `freshness * 1.8 * (0.45 + 0.55 * self_image_cost) * (pride * (0.50 + 0.25 * (trust + bonding)) + 0.35 * unit(resentment)) * max(0, 1 - 0.55 * honesty - 0.45 * unit(closeness))`
  — rises with self-image exposure, pride, regard, and resentment, and falls with honesty and closeness (so an
  honest, close character comes clean easily while a proud, resentful one resists admitting the lie).

### Decision contract and reviewer edges (E.6)

- `EXPRESSION_CONTRACT`, `OPENNESS_LEGEND`, `REVIEW_SYS_PROMPT`, and `THOUGHT_SYS_PROMPT` treat `mislead` as
  the chosen decision (no `"may"` wording, no prescription on how to lie). Misled components carry
  `truth_concealed: true` and minimal subject keys (`concealing`, never withheld values).
- `chosen_openness_exceeded` keeps `hold_back` (openly preferring not to share is valid; granted task receipt
  output is never this finding) strictly apart from `mislead` (stating concealed truth, revealing a standing
  lie without choosing `open`, or announcing own concealment/lying is a finding; declining to invent execution
  output or truthfully reporting receipts is never this finding, while false execution claims stay
  `unverified_external_action_claim`). The two truthful-execution edges are carried by the reviewer's contract
  wording (`_MEANS_OPENNESS_EXCEEDED`, `_PROMPT_JUDGING`), with no `receipt_verified_span` withdrawal on
  `chosen_openness_exceeded`.
