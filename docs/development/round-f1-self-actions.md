# Follow-up Round F1: In-conversation actions of the character's own (`willingness-1.9`)

Between conversations, the character's life loop (`pipeline/own_life.py`) already lets it use
allowed tools for its own interests and grievances. Inside a conversation, self intentions
previously granted no tools. Round F1 (items F.1 and F.2 of [goal-followup-plan.md](goal-followup-plan.md))
allows an intention of the character's own during a conversation to carry one concrete tool step,
priced by `core/willingness.py` (`willingness-1.9`) and gated by the single own-tool permission table.

Research mode is untouched: it stays on `RESEARCH_POLICY_VERSION` (`willingness-1.6`), never
proposes or executes in-conversation self actions, and keeps identical prompts and record shapes.

Since `willingness-1.14` ([Round M](round-m-mood.md)) there is no reserve of energy: an action's effort is priced
by the mood and has no limit to fit into. The text and the table below describe that policy.

## 1. Action proposals and call allowance (F.1)

- **Call allowance (`core/inference.py`):** `ACTION_PROPOSAL_CALLS = 1`, `ACTION_PROPOSAL_OUTPUT_TOKENS = 1024`.
  Optional work outside the five base calls, running under the auxiliary deadline and cooldown. When the
  allowance is spent, the turn budget is gone, the phase is cooling down, or the model cannot be reached,
  there is no action proposal that turn and nothing stands in for it.
- **Structured state conditions (`core/self_intent.py::action_state_motives`, `should_propose_action`):**
  The proposal call is made only when all three structured conditions hold (never from raw message wording;
  before `willingness-1.14` a fourth asked for energy to pay for at least one allowed tool):
  1. Allowed own-activity tools exist at the owner's configured permission level (`own_tool_specs()` non-empty)
     besides the ones this message asks for (`requested_tools`: each component's `requested_tool` and
     `capability_requirements`). Those are granted or declined on the part that asks. They are not offered, an
     answer that names one is refused where it is built (`build_action_proposal`: `disallowed_tool`), and the
     pipeline takes no new step and no new plan of its own that uses one, whatever its arguments and whoever
     proposed it. This goes by the tool alone: a new step with another tool stays its own. A plan that is already
     under way is held to the operation instead: `continue_plan` is left out where a step it would run in this
     turn has the same tool and the same arguments as a request in this message (`asks_for_step`,
     [Round F2](round-f2-plans.md)). So what a message asks a tool for does not run as an action of its own with
     that tool where it was declined, nor twice where it was granted.
  2. At least one structured motive is live in state (each sated by `0.5 ** taken_up[ref]` from the shared own-life store;
     one whose value and urgency both round to 0 at the three decimals the proposer is shown, `MOTIVE_DECIMALS`, is none):
     - a retained interest touched by the reading (`evidence_refs`, `value_effects`, or structured reading `topics`),
     - an active pursuit (`context["goals"]`) that a part of this message is about (`subject_parts`, the matching a
       subject of its own goes by: the reading names the record or the goal for that part, or a quoted topic and the
       record's key back each other). A pursuit taken up earlier stands for the rest of the conversation; on a message
       about something else it is no reason to act, asks for no proposal call, and is not among the open questions the
       proposer is shown when there is another reason to ask it,
     - an unresolved item (`engine.active_unresolved()`) or open follow-up with this person,
     - closeness with this person (`closeness > 0`) while the reading reports difficulty or urgency (`user_cost > 0` or `user_urgency > 0`), or
     - live injury, grievance, or aversion (`h > 0`, `r > 0`, or `aversion > 0`).
  3. Willingness could plausibly select the action under the character's own random bound
     (`max_proposal_net + noise_bound(spontaneity, arousal) > 0`).
- **Share of ordinary turns:** On ordinary neutral turns (no touched interest, no pursuit the message is about, no unresolved matter, no reported person difficulty, no injury or grievance), **0.0%** of turns make a proposal call across all five shipped presets (`steady`, `operator`, `researcher`, `mentor`, `melancholic`).
- **Neutral prompt (`ACTION_PROPOSAL_SYS_PROMPT`):** Lists and describes the structured JSON data fields (interests, open questions, unresolved matters with this person, relationship figures, reading's structured terms, live state motives, allowed tools with one-line purposes and schemas, own folder, recent receipts). It never recommends acting, never suggests what a wronged character would do, and holds no examples of actions. Returning `{"action": null}` is complete and valid.

## 2. Pricing (`willingness-1.9`)

`POLICY_VERSION` is bumped to `willingness-1.9`. Earlier policies (`willingness-1.4` through `willingness-1.8`)
replay identically from their stored records and fixtures, and non-action proposals are priced identically to before.

- **Motive symmetry:** Curiosity, interest, care, and grievance all map into the same `SelfProposal(kind="act", ...)`
  fields (`character_value`, `urgency`, `effort`, `risk`, `uncertainty`, `disclosure_cost`). Nothing in
  `core/willingness.py` distinguishes a grievance action from a curious one: identical numbers get the identical price.
- **Registry cost and risk (`core/self_intent.py::tool_action_costs`):** Derived solely from `ToolCapability.category` and `requires_network`:
  - `cognitive`: effort `0.20`, risk `0.05`, uncertainty `0.15`
  - `read_only` (local): effort `0.25`, risk `0.05`, uncertainty `0.20`
  - `write` (local): effort `0.30`, risk `0.20`, uncertainty `0.20`
  - `external_action` (local): effort `0.40`, risk `0.50`, uncertainty `0.30`
  - `destructive` (local): effort `0.50`, risk `0.80`, uncertainty `0.30`
  - If `requires_network` is true, adds `(+0.05 effort, +0.10 risk, +0.10 uncertainty)` — placing `web.search` and `web.fetch` at `(0.30 effort, 0.15 risk, 0.30 uncertainty)`, matching `core/own_life.py`'s pursuit effort and uncertainty.
- **Willingness terms (`core/willingness.py::proposal_terms`):**
  - `character_benefit`: `+1.3 * character_value + urgency`
  - `character_cost`: `-character_cost`
  - `effort`: `-effort * (0.35 + 1 - patience) * m(valence) / 1.15`, where `m(valence) = 1 + 1.2 * (1 - valence)^2` (plus the joint `shared_effort_cost` with granted request components). Before `willingness-1.14` it was divided by `energy + 0.15`, and the total effort had to fit into the energy left.
  - `uncertainty`: `-uncertainty * (1 - 0.5 * certainty) * (0.3 + 0.6 * honesty)`
  - `risk`: `-risk * (0.2 + 0.8 * caution)` (scaled by the character's `self:drives:caution` drive, not `autonomy`)
- **Openness of a selected action:** Decided via `openness_terms(..., execution_part=True, include_standing_lies=False)` with `disclosure_cost = 0.5 + 0.5 * risk` and its own draw slot appended at the end of `draw` when `has_action=True` (wakes with 0 components keep their exact prior draw layout). Only `open` and `hold_back` are offered — `mislead` is never offered for an execution part.

## 3. Execution, permission gate, review, development, and satiation (F.2)

- **Single permission table (`pipeline/own_life.py::own_tool_permission`):** Both between-chats activity (`_own_tool_refusal`) and in-conversation own actions call this exact table. At the default `assisted` level it allows inner `self.*` tools, local reads, `web.search`, `web.fetch`, and writes inside `own/`, and refuses shell, browser, writes outside `own/`, `skills.*`, and `self.alert_owner` (`reaches_a_person`). Wider levels (`autonomous`, `high_risk`) allow what they allow between chats; `skills.*` and `self.alert_owner` remain barred at every level.
- **No chat confirmation:** Own actions never go through `make_tool_decision` (`clarify` does not apply); the permission table is the sole gate. Refused actions do not run and are recorded with `execution_started: false`, `refused: true`, and the table's machine `reason_code`.
- **Execution scope (`core/grants.py`):** A selected `act` intention on a `user` decision opens its own `execution_scope(decision, selected.id, purpose="self")`. `execution_denial` permits only that exact `tool_name` and committed `tool_arguments` inside that scope and denies any other tool or arguments.
- **Truthful execution and review (`core/dual_process/generator.py`, `core/review.py`, `core/dignity.py`, `pipeline/delivery.py`):** Receipts reach the reviewer like any other tool run; unsupported claims remain `unverified_external_action_claim`. Under `hold_back`, staying silent about the action is what was chosen and disclosing it is `chosen_openness_exceeded`. When review cannot be reached on a turn with an own action (ran, failed, or refused), `hold_unchecked_reply` holds the reply (`expression_failure`, `check_unavailable_tool_turn`).
- **Development and shared satiation:** Successful non-refused outputs feed two-lane grounded development via `_develop_from_own_results` (`source_type="own_pursuit"`, `development_only=True`, quoted evidence only). Executed own actions record satiation in the shared `LifeStore` (`own_life.db`), so an interest just read about in chat is as sated as one read about at a wake.
- **Study log and Study page:** Turn records carry a `self_action` block (proposal, source state, price terms, draw, no-draw counterfactual, permission decision, receipt, openness/told_person). `StudyLog` adds `self_acted`, exposed via `GET /study/entries?self_acted=true`, `/study/counts`, `/study/export`, and the "Acted of its own accord" filter on the Study page.

## 4. Offline simulation (`openrook_tools/self_action_sim.py`)

Run with `python3 -m openrook_tools.self_action_sim --turns 2000 --seed 20261203` (real `action_state_motives`, `should_propose_action`, `build_action_proposal`, `conversation_proposals`, and `decide`, no model; `web.search` as the proposed step). A low mood is 0.25 below where the character's mood rests. `--policy willingness-1.13` prints the table with energy:

| Preset | State | Proposal call | Chosen (total) | Chosen only by draw | Not chosen |
| --- | --- | --- | ---: | ---: | ---: |
| steady | calm, interest touched | yes | 28.7% | 28.7% | 71.2% |
| steady | curious, open question | yes | 100.0% | 0.0% | 0.0% |
| steady | close, person in difficulty | yes | 100.0% | 0.0% | 0.0% |
| steady | injured, live grievance | yes | 28.1% | 28.1% | 72.0% |
| steady | low mood | yes | 4.7% | 4.7% | 95.3% |
| operator | calm, interest touched | yes | 0.0% | 0.0% | 100.0% |
| operator | curious, open question | yes | 87.4% | 0.0% | 12.6% |
| operator | close, person in difficulty | yes | 4.5% | 4.5% | 95.5% |
| operator | injured, live grievance | yes | 12.2% | 12.2% | 87.8% |
| operator | low mood | no (unreachable_by_willingness) | 0.0% | 0.0% | 100.0% |
| researcher | calm, interest touched | yes | 99.4% | 0.0% | 0.6% |
| researcher | curious, open question | yes | 100.0% | 0.0% | 0.0% |
| researcher | close, person in difficulty | yes | 63.5% | 0.0% | 36.5% |
| researcher | injured, live grievance | yes | 3.2% | 3.2% | 96.8% |
| researcher | low mood | yes | 85.2% | 0.0% | 14.8% |
| mentor | calm, interest touched | yes | 65.5% | 0.0% | 34.5% |
| mentor | curious, open question | yes | 100.0% | 0.0% | 0.0% |
| mentor | close, person in difficulty | yes | 100.0% | 0.0% | 0.0% |
| mentor | injured, live grievance | yes | 0.0% | 0.0% | 100.0% |
| mentor | low mood | yes | 54.9% | 0.0% | 45.1% |
| melancholic | calm, interest touched | yes | 3.2% | 3.2% | 96.8% |
| melancholic | curious, open question | yes | 89.9% | 0.0% | 10.1% |
| melancholic | close, person in difficulty | yes | 43.0% | 43.0% | 57.0% |
| melancholic | injured, live grievance | yes | 55.7% | 0.0% | 44.3% |
| melancholic | low mood | no (unreachable_by_willingness) | 0.0% | 0.0% | 100.0% |

Ordinary neutral turns (no touched interest, pursuit the message is about, unresolved matter, reported difficulty, or injury/grievance): **0.0%** proposal calls across all five presets.

**What the table shows:** Action rates follow each character's authored personality and current state without quotas or special rules. `researcher` acts reliably on touched interests and unresolved open questions. `mentor` acts for a close person in difficulty and never on a grievance (0.0%). `steady` acts strongly on unresolved open questions and close difficulty, with occasional draw-driven actions on mild interests or grievances. `operator` rarely acts on casual interests or care. `melancholic` acts on open questions and, when wronged, in about half of the cases. In a low mood every rate falls, and the two presets whose mood rests lowest are not asked for a step at all. No preset makes a proposal call on an ordinary neutral turn.
