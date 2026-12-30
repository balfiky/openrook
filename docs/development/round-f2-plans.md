# Follow-up Round F2: Carrying a plan (`willingness-1.10`)

Round F2 (item F.3 of [goal-followup-plan.md](goal-followup-plan.md)) adds multi-step plans that
the character can take on for a person or start for its own interests, keep on its own agenda
across turns and wakes, carry out under explicit permission gates, put off when something else
matters more, or stop partway when another side outweighs the weight of its promise.

Since `willingness-1.14` ([Round M](round-m-mood.md)) there is no reserve of energy a plan has to fit into:
its effort is priced by the mood. The text and the tables below describe that policy. Earlier
decisions replay with the energy they had.

Research mode is untouched: it stays on `RESEARCH_POLICY_VERSION` (`willingness-1.6`), never reads
or creates `plan_offer`, never offers plan intentions on chat turns or wakes, and keeps identical
prompts and stored record shapes.

## 1. Plan offers from the reading (`core/appraisal.py`, `core/types.py`)

- When a message asks for ordered task components that cannot all be carried out in this turn, the
  reading reports `plan_offer` (a single-item list `[{"plan_goal", "plan_basis", "basis_quote",
  "step_components"}]`, empty unless it applies) with `plan_basis` one of:
  - `exceeds_turn` (more ordered task steps than a single turn carries out: `> 3`, matching
    `core.task_planning.DEFAULT_MAX_STEPS_PER_TURN`),
  - `depends_on_later_event`, or
  - `requested_over_time`.
- `basis_quote` must quote the message verbatim (`core.perception.backs_claim`); an unquoted
  `plan_offer` is rejected/withdrawn (`reading:plan_offer_unquoted`) and raises uncertainty.
- A plan offer exists only when the reader reported it with a grounded `basis_quote`; a message of
  several tasks with no reported offer is carried out in the turn as ordinary components. An unread
  message (`provenance == "unavailable"`) creates no plan offer. Older reading shapes without
  `plan_offer` continue to parse unchanged.

## 2. Pricing, promise weight, and policy `willingness-1.10` (`core/willingness.py`)

F2 introduced `willingness-1.10`. Earlier policies (`willingness-1.4` through
`willingness-1.9` and research `willingness-1.6`) replay byte-for-field from their stored records
and fixtures, and nothing that is not a plan changes price.

To add a policy version, append a row to `POLICY_VERSIONS`. The last row is the live policy.
Declare the row's features, add a `PolicyFeature` member for each new feature, and use
`has_policy_feature` to gate the new behavior. If the draw layout changes, update the slot
description, draw sizing, and replay validation beside the table. Keep historical rows intact and
research pinned to `willingness-1.6` so stored decisions replay under the policy that wrote them.
[`core/policy_versions.py`](../../core/policy_versions.py)

- **New intention kinds (`PLAN_INTENTIONS`):** `accept_plan`, `continue_plan`, `drop_plan`, and
  `start_plan`. In a chat turn, `continue_plan`, `drop_plan`, and `start_plan` carry their own
  per-part execution openness choice (`open` or `hold_back` only — never `mislead`), sharing the
  intention openness draw slots introduced in `willingness-1.9`.
- **Taking on a plan (`accept_plan`):** Priced jointly with the plan's task components. Selecting
  `accept_plan` grants all `plan_steps` (and prices commitment overhead `plan_length`, `plan_effort`,
  and `unfinished_plans`, offset by `plan_follow_through`; before `willingness-1.14` the
  `plan_turn_carry` immediate steps also had to fit into the energy left). Allocations without `accept_plan` forbid granting
  only trailing deferred steps (`plan_steps[max(1, plan_turn_carry):]`), so across every
  `plan_basis` the leading steps this turn can carry remain grantable as ordinary components without
  taking the plan on, preserving all three outcomes (*take on*, *decline*, *do only what this turn
  carries*).
- **When a plan waits for a request (`core/self_intent.py::asks_for_step`):** A chat turn leaves
  `continue_plan` out where a step it would run now (up to `PLAN_TURN_CARRY` of a person's plan, the
  next one of its own) is the operation a part of the message asks for: the same tool with the same
  arguments, or, for a task that names its tool without a committed operation, with every operand the
  reading verified. That operation is granted or declined on the part that asks for it, so it neither
  runs after it was declined nor runs twice. `drop_plan` stays on offer, and the plan can go on in a
  later turn or at a wake.
- **What the writer is told of a plan taken on:** What ran, with each step named by the component it
  belongs to (`Accepted plan status`). What the parts are and what the plan is for come with the
  decision. A goal made of the steps' descriptions is left out where one of those is withheld, and
  after a reversal so is one that only repeats the message ([delivery gate](delivery-gate.md)).
- **Duty, persistence, and own-plan drive (no new trait):**
  - `plan_duty(p) = unit(0.40 * loyalty + 0.30 * honesty + 0.15 * continuity + 0.15 * competence)`
  - `plan_persistence(p) = unit(0.40 * patience + 0.30 * continuity + 0.30 * competence)`
  - `plan_drive(p) = unit(0.50 * (0.50 * curiosity_drive + 0.50 * curiosity) + 0.50 * plan_persistence(p))`
- **Promise price (`core/willingness.py::promise_price`):** Zero if the plan was never accepted.
  - Person plan: `2.00 * (0.25 + 0.75 * duty) * (0.45 + 0.55 * persistence) * (0.35 + 0.65 * bond) * (0.60 + 0.80 * progress)`
  - Own plan: `0.90 * (0.30 + 0.70 * persistence) * (0.50 + 0.50 * continuity) * (0.50 + 0.75 * progress)`
  - Plain numbers (person plan, half-done = progress `0.50`):
    - Loyal, honest, patient character (`loyalty=0.90, honesty=0.90, patience=0.85, continuity=0.80,
      competence=0.80` -> `duty=0.87, persistence=0.82`) for a close person (`bond=0.85`): **1.468**
      utility units to drop (`0.881` at 0% done, `2.055` at 100%).
    - Impatient, low-loyalty character (`loyalty=0.15, honesty=0.40, patience=0.20, continuity=0.25,
      competence=0.30` -> `duty=0.2625, persistence=0.245`) for a stranger (`bond=0.10`): **0.217**
      utility units to drop (`0.130` at 0% done, `0.304` at 100%).
- **Stopping partway (`drop_plan`):** Effort `0.0` (always feasible, whatever the mood). Pays
  `-promise_price` against relief terms (`resentment_relief = 0.75 * resentment`, `absence_relief`, `stalled_relief`,
  `risk_relief`, `load_relief`, and `waning_interest` for self plans). No rule lists reasons; a
  real reason is simply a state where the other side outweighs the promise.
- **Unfinished-plan load (`DecisionState.unfinished_plan_load`):**
  `unit(1 - exp(-0.55 * total_remaining_effort))` across open accepted plans. Holding several
  unfinished plans makes starting or taking on another less attractive through continuous state
  rather than a behavioral cap.

## 3. Agenda storage, wipe, and exact permission gates

- **Persistence (`runtime/own_life.py::LifeStore`, table `plans`):** Stores `PlanRecord` beside
  interests and person matters in `<data_dir>/shared/own_life.db` (survives restarts and is moved
  and restored with character archives). Person plans are stored under the canonical
  `"<platform>:<user>"` `rel_key`; self plans use `rel_key=""`. `"plans"` is registered in
  `interface/v1.py::_WIPE_STORES` (`plans_removed`), and `core/memory/study_log.py::_scrub_wake_row`
  deletes or redacts wake entries referencing a wiped person's plans.
- [Round G2](round-g2-learning.md) uses the same agenda for a granted `learning.intake`. One accepted
  step carries the promise and adds to unfinished-plan load. A linked row holds the unread source.
  Wipe memory deletes the plan and payload together. G2 uses the same promise price for a chosen drop.
- **Structural safety bounds (not behavioral rules):**
  - `MAX_PLAN_STEPS = 5` (`core/task_planning.py`, `core/self_intent.py::PLAN_MAX_STEPS`): bounds
    per-plan step list size and JSON schema `maxItems` so one plan cannot exhaust tool loops or
    prompt context.
  - `MAX_HELD_PLANS = 16` (`runtime/own_life.py`): bounds open plans loaded onto a wake/turn agenda
    for SQLite/prompt/decision combinatorics (matching `MAX_PROPOSALS = 16`).
- **Exact gate matrix per execution case:**

| Case | Where | Authorization & grant scope | Tool permission gate(s) |
| --- | --- | --- | --- |
| Person plan accepted (`accept_plan`), immediate steps (`plan_turn_carry`) | Chat turn | `execution_scope(decision, comp.id, purpose="user")`; `decision.permits(comp.id)` holds tool & verified operands | `make_tool_decision` (operator `autonomy_level` & per-step category) |
| Person plan continued via reading (`plan="continue"`) | Later chat turn | `plan.origin_decision_id` required; `execution_scope(decision, cont.id, purpose="user")`; `capability_requirements` = remaining plan step tools | `make_tool_decision` (operator `autonomy_level` & per-step category) |
| Person plan continued by self-intent (`continue_plan`) | Later chat turn | `plan.origin_decision_id` required; `execution_scope(decision, selected.id, purpose="self")`; `execution_denial` restricts tools to `selected.plan_tools` | `make_tool_decision` (operator `autonomy_level` & per-step category) |
| Person plan continued at wake (`continue_plan`) | Between chats (wake) | `plan.origin_decision_id` required; `execution_scope(decision, selected.id, purpose="self")`; `execution_denial` restricts tools to `selected.plan_tools` | **Both** `own_tool_permission` (single own-activity table) **and** `make_tool_decision` |
| Self plan started (`start_plan`) or continued (`continue_plan`) | Chat turn or wake | `execution_scope(decision, selected.id, purpose="self")`; `execution_denial` restricts tools to `selected.plan_tools` | `own_tool_permission` **only** (single own-activity table; never asks chat confirmation) |
| Accepted learning plan studied (`continue_plan`) | Wake | Same as a person plan at a wake | Both person-plan gates for `web.fetch` when there is an address |

A step refused by any gate does not run (`execution_started: false`, `refused: true`,
`refusal_code` recorded on `step.result`), sets step and plan status to `blocked`, and halts the
plan there. A failed step stops the plan (`failed`); retrying (`prepare_retry`), dropping, or
telling the person is a subsequent decision.
An unreadable G2 source closes the learning plan with the reason and zero promise price. Successful
study records the learning cycle and closes the plan. Contact is a separate wake choice.

## 4. Plans of its own (`core/self_intent.py`, `core/own_life.py`)

- Builds directly on Round F1: shares `ACTION_PROPOSAL_CALLS` (`action_proposal=True`),
  `outermost_json_object` and `response_facts` truncation checks, `own_tool_permission`,
  `tool_action_costs`, `ACTION_SATED`, and `_develop_from_own_results` / `_develop_from_pursuit`.
- At wakes, `propose_own_plan` runs only when `should_propose_own_plan` shows a multi-step plan is
  reachable under the character's personality (`plan_drive`, `patience`), interest strength, mood,
  and `unfinished_plan_load` against competing wake options. In chat, `propose_conversation_action`
  accepts an optional `"plan"` beside `"action"` in the same single call.
- Both `PLAN_PROPOSAL_SYS_PROMPT` and `ACTION_PROPOSAL_SYS_PROMPT` list and describe structured JSON
  fields only (`interests` with open questions, `own_folder` + `own_folder_entries`, `allowed_tools`,
  `existing_plans`); neither recommends starting a plan or gives examples.

## 5. Study log and Study page (`interface/routes_study.py`, `admin.html`, `study.js`)

- Every plan records chronological lifecycle events (`offered`/`proposed`, `accepted`/`declined`
  with prices and draw, `step_run`/`step_failed`/`step_refused` with receipts, `deferred`,
  `dropped` with `promise_price` and `outweighed_by`, `completed`) linked to both `turn_id` and
  `entry_id`.
- Owner-only `GET /study/plans` lists all plans (for whom, goal, state, steps done/total, step
  receipts, linked events). The Study page adds a Plans panel whose turn/wake buttons open the
  corresponding study entry, and displays `plan_events` inside entry detail.

## 6. Offline simulation (`openrook_tools/plan_sim.py`)

Run with `python3 -m openrook_tools.plan_sim` (400 trials for each cell, seed 20261204), using the real
`wake_options`, `decide_wake`, `own_plan_motives`, `should_propose_own_plan`, and
`build_own_plan_proposal` (no model), with live wake state (`reflect=True`, `person_matters`
grievance entries, `taken_up` satiation, `life_actions_per_wake = 3`, and `settle()` decay of injury
and resentment between 15-minute wakes). A low mood is 0.25 below where the character's mood rests.
`--policy willingness-1.13` prints the tables with energy, and `--policy willingness-1.14` those in
[Round M](round-m-mood.md#plans):

### Five-step plan taken on for a person (share finished / put off / dropped)

| Preset | State | Finished % | Put off % | Dropped % |
| --- | --- | ---: | ---: | ---: |
| steady | on good terms | 100.0% | 0.0% | 0.0% |
| steady | silent for a week | 100.0% | 0.0% | 0.0% |
| steady | mistreated after step 2 | 92.8% | 0.0% | 7.2% |
| steady | low mood | 100.0% | 0.0% | 0.0% |
| operator | on good terms | 100.0% | 0.0% | 0.0% |
| operator | silent for a week | 100.0% | 0.0% | 0.0% |
| operator | mistreated after step 2 | 0.0% | 0.0% | 100.0% |
| operator | low mood | 100.0% | 0.0% | 0.0% |
| researcher | on good terms | 100.0% | 0.0% | 0.0% |
| researcher | silent for a week | 100.0% | 0.0% | 0.0% |
| researcher | mistreated after step 2 | 100.0% | 0.0% | 0.0% |
| researcher | low mood | 100.0% | 0.0% | 0.0% |
| mentor | on good terms | 100.0% | 0.0% | 0.0% |
| mentor | silent for a week | 100.0% | 0.0% | 0.0% |
| mentor | mistreated after step 2 | 100.0% | 0.0% | 0.0% |
| mentor | low mood | 100.0% | 0.0% | 0.0% |
| melancholic | on good terms | 100.0% | 0.0% | 0.0% |
| melancholic | silent for a week | 100.0% | 0.0% | 0.0% |
| melancholic | mistreated after step 2 | 7.5% | 0.0% | 92.5% |
| melancholic | low mood | 100.0% | 0.0% | 0.0% |

### Giving itself a multi-step plan across interest strengths (share started)

| Preset | w=0.20 | w=0.40 | w=0.60 | w=0.80 | w=0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| steady | 0.0% | 0.0% | 2.8% | 38.2% | 70.5% |
| steady, low mood | 0.0% | 0.0% | 3.8% | 39.2% | 76.8% |
| operator | 0.0% | 0.0% | 0.0% | 0.0% | 11.0% |
| operator, low mood | 0.0% | 0.0% | 0.0% | 0.2% | 12.8% |
| researcher | 0.0% | 7.8% | 91.5% | 100.0% | 100.0% |
| researcher, low mood | 0.0% | 7.8% | 92.8% | 100.0% | 100.0% |
| mentor | 0.0% | 0.0% | 26.5% | 77.0% | 94.5% |
| mentor, low mood | 0.0% | 0.0% | 28.5% | 77.8% | 95.2% |
| melancholic | 0.0% | 0.0% | 0.0% | 11.5% | 44.0% |
| melancholic, low mood | 0.0% | 0.0% | 0.0% | 13.8% | 48.8% |

**What the tables show:** Every preset finishes its plans on good terms and in a low mood, and nothing is put
off (3 actions per wake, satiation on competing `contact`), nor dropped after a week of silence. After
mistreatment at step 2 (`injury=0.7, grievance=0.5` decaying via `settle()` across wakes) the proud, impatient
`operator` drops all of them and `melancholic` most, balanced `steady` finishes 92.8%, and the forgiving
`mentor` and the patient `researcher` drop none. For plans of its own, starting grows smoothly with interest
strength and authored curiosity and persistence: `researcher` leads from moderate interests, `mentor` and
`steady` engage on stronger ones, `melancholic` on the strongest, and low-curiosity, impatient `operator`
starts one in 11.0% of the cases at `w=0.95`. How a low mood changes this is in
[Round M](round-m-mood.md#plans).
