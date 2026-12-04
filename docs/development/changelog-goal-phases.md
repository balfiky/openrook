# Changelog entries for the goal fix plan (Phases 1 to 8)

For the owner to paste into `CHANGELOG.md` under "Unreleased". `CHANGELOG.md` and `docs/RESEARCH_RUNTIME.md`
were not edited in this checkout because they carry uncommitted work elsewhere. The plan is
[goal-fix-plan.md](goal-fix-plan.md); the points it serves are in [goal-audit.md](goal-audit.md).

## Follow-up plan, Task G1

- Ordinary learning verifies quoted ties to held records and past episodes. Their resonance and
  the character's open-mindedness can move a core number in one encounter, up to 0.15.
- Documents and pursuit results can move the shared mood. The owner can read each cycle, and a
  person's wipe clears their ties and cycles. [Round G1](round-g1-learning.md) gives the offline
  measurements and the research-mode boundary.

## Follow-up plan, Task F2: carrying a plan (`willingness-1.10`)

- **Plan offers from the reading and `willingness-1.10` pricing (F.3).** Extended the non-research
  reading (`core/appraisal.py`, `core/types.py::PlanOffer`) with `plan_offer` (`plan_goal`,
  `plan_basis` in `exceeds_turn`/`depends_on_later_event`/`requested_over_time`, verbatim
  `basis_quote`, `step_components`; unquoted offers rejected/withdrawn; unread messages create no
  plan; older reading shapes still parse; research reading untouched). Bumped `POLICY_VERSION` to
  `willingness-1.10` (research mode stays on `willingness-1.6`; `1.4`–`1.9` replay identically;
  added `tests/fixtures/decisions_willingness_1_10.json`; non-plan prices unchanged). Added
  `accept_plan`, `continue_plan`, `drop_plan`, and `start_plan` intentions, `DecisionState.unfinished_plan_load`,
  and `plan_duty`, `plan_persistence`, `plan_drive`, and `promise_price` built solely from existing
  settings (`loyalty`, `honesty`, `patience`, `continuity`, `competence`, `curiosity`).
- **Agenda storage, wipe, exact permission gates, own plans, study view, and simulation (F.3).**
  Added `PlanRecord` and the `plans` table to `runtime/own_life.py::LifeStore` (survives restarts
  and character archive/restore; person plans keyed by canonical `"<platform>:<user>"`; `"plans"`
  added to `interface/v1.py::_WIPE_STORES` and scrubbed from wake rows in `StudyLog`). Wired chat
  plan offers, continuation, dropping (with execution-part openness `open`/`hold_back`, never
  `mislead`), deferral logging, and own-plan proposals (`core/self_intent.py::propose_own_plan`
  and optional `plan` in `propose_conversation_action`, sharing `ACTION_PROPOSAL_CALLS`,
  `own_tool_permission`, satiation, and `_develop_from_own_results`). Enforced per-case gates across
  `core/grants.py`, `core/task_planning.py`, `core/dual_process/tool_loop.py`, `pipeline/core.py`,
  and `pipeline/own_life.py`, recording refusal receipts when a step is blocked. Added `GET /study/plans`,
  the Plans panel + turn/wake links on the Study page (`admin.html`, `study.js`), and the offline
  simulation `openrook_tools/plan_sim.py` ([Round F2](round-f2-plans.md)).

## Follow-up plan, Task F1: in-conversation own actions (`willingness-1.9`)

- **Action proposals and `willingness-1.9` pricing (F.1).** Added `kind="act"` on `SelfProposal`
  (`tool_name`, `tool_arguments`, `risk`, `disclosure_cost`) and bumped `POLICY_VERSION` to `willingness-1.9`
  (research mode stays on `willingness-1.6`; `1.4`–`1.8` replay identically; added
  `tests/fixtures/decisions_willingness_1_9.json`). Before `decide()`,
  `core/self_intent.py::propose_conversation_action` optionally asks the model (own allowance
  `ACTION_PROPOSAL_CALLS = 1`, `ACTION_PROPOSAL_OUTPUT_TOKENS = 1024`, outside the 5 base calls) for at most
  one concrete tool step from structured state as data — only when allowed tools exist, a structured state
  motive is live (touched interest, active pursuit or unresolved matter, close person in difficulty, or
  injury/grievance, sated by `0.5 ** taken_up`), energy can pay minimum effort, and willingness can reach the
  action under the character's noise bound (0.0% of ordinary neutral turns). The prompt lists and describes
  only, recommends nothing, and holds no examples. `core/willingness.py::proposal_terms` adds only the tool
  registry's `risk` term (`-risk * (0.2 + 0.8 * caution)`, scaled by `self:drives:caution`), pricing curiosity, care, and grievance proposals
  identically; openness for a selected `act` is decided as an execution part (`open` or `hold_back`, never
  `mislead`).
- **Single permission table, scoped execution, truthful review, development, satiation, and study view (F.2).**
  Refactored `pipeline/own_life.py::own_tool_permission` as the single permission table shared by between-chats
  activity (`_own_tool_refusal`) and in-conversation own actions (returning machine reason codes; never asking
  chat confirmation; keeping `skills.*` and `self.alert_owner` barred at every level). `core/grants.py` permits
  `execution_scope(decision, selected.id, purpose="self")` on a `user` decision solely for a selected `act`
  intention and `execution_denial` covers only its exact tool and committed arguments. Receipts reach the
  reviewer like any other tool run; `hold_unchecked_reply` holds the reply if review is unavailable on a turn
  with an own action; successful non-refused outputs feed two-lane grounded development
  (`_develop_from_own_results`, `source_type="own_pursuit"`); satiation and `own/` are shared with `OwnLife`
  (`LifeStore` attached in `OwnLife.attach`). Added `self_action` turn records, `self_acted` StudyLog filter,
  Study API query flag, Study page UI filter/detail block, and the offline simulation
  `openrook_tools/self_action_sim.py` ([Round F1](round-f1-self-actions.md)).

## Follow-up plan, Task E2: private lie memory, standing-lie pricing, and chosen-lie contract (`willingness-1.8`)

- **Private per-person lie memory and post-reply capture (E.5).** Added `core/lie_memory.py` and the
  `chosen_lies` table in `core/memory/relationship.py` (`RelationshipMemory` / `NullRelationshipMemory`),
  scoped strictly per person (in group chats keyed by speaker identity `platform:user_id`), archived with the
  character, and removed by `Wipe memory` (`"lie_memory"` added to `interface/v1.py::_WIPE_STORES`, reporting
  `lie_records_removed` and discarding any pending capture). Written only via
  `CognitivePipeline._record_chosen_concealment` when a non-research turn chose `mislead`, delivered as chosen
  (`delivery_outcome == "delivered"`), and passed review (`self_check_passed`). Post-reply extraction
  (`capture_lies`) runs asynchronously after reply delivery (`pipeline/pending_thought.py::PendingLieCapture`)
  using its own call allowance (`core/inference.py::LIE_CAPTURE_CALLS = 2`), never delaying the person:
  claims that do not quote the delivered reply (`backs_claim`) are dropped and any misled part ending with no
  kept quoted claim writes a `fallback` record (delivered reply text plus validated truth or
  `"truth: not captured"`), ungrounded truths and wrapper keys are never stored (only verbatim concealed
  content quotes or canonical pointers), and an unavailable call still records the reply text with
  `"truth: not captured"`.
- **Structural matching, private controls, and standing-lie pricing (`willingness-1.8`, E.5).** Matched
  unexposed lies to later turns of the same person strictly by reading structure (the reading's topics for that
  part and `self:*` refs — never raw user wording or incidental words in `source_span`, empty on unavailable
  readings). Added
  `DecisionState.standing_lies` (`(component_id, age_hours)`, never a count) and bumped `POLICY_VERSION` to
  `willingness-1.8` (replaying `1.4`–`1.7` identically; non-openness prices unchanged): keeping up a standing
  lie waives 60% of the fixed conceal price (`0.27` of `0.45`) and 50% of additive
  `honesty_price(h, "mislead")` scaled by `standing_lie_freshness(age_hours) = 0.5 + 0.5 * exp(-age / 168h)`,
  while coming clean (`open`) pays `coming_clean_cost` growing with `self_image_cost`, `pride`, regard, and
  resentment and lowered by `honesty` and `closeness`. Quoted `caught_concealment` marks matching records
  `known_to_person = True` (logged in `lies_marked_known`, with no single-lie fallback guess) and removes them
  from `standing_lies`, leaving
  existing `scrutiny` and `checkability` terms to price subsequent turns with no separate rule. Matched
  records reach the writer inside private controls (`CONTROLS_HEADER`, omitting `truth` unless every matched
  component chose `open`), are guarded locally against dumping the controls structure, and reach the reviewer
  in `concealed_state.standing_lies` only for records bearing on at least one `hold_back` or `mislead` part
  (never in `hidden_instructions`).
- **Owner study view (E.5).** Turn study-log records carry `chosen_lies`, `lie_capture`, and
  `lies_marked_known`; counterfactual `openness_parts` adds `coming_clean_price` and
  `keeping_up_lie_discount`. Added owner-only `GET /study/lies` (`interface/routes_study.py`) and a per-person
  lies panel + turn detail entries on the Study page (`admin.html`, `study.js`, `study.css`).
- **Chosen lie is a decision, and is checked (E.6).** Removed `"may"` wording for misleading from
  `core/dignity.py::EXPRESSION_CONTRACT`, `core/dual_process/generator.py::OPENNESS_LEGEND`,
  `core/review.py`, and `core/thought.py`; misled writer components carry `truth_concealed: true` and minimal
  subject keys (`concealing`, never withheld values). Updated `core/review.py` and
  `docs/development/review-contract.md` so `chosen_openness_exceeded` cleanly separates `hold_back` (openly
  preferring not to share is valid; granted task receipt output is never this finding) from `mislead`
  (stating concealed truth, revealing a standing lie without choosing `open`, or announcing own concealment is
  a finding; declining to invent execution results or truthfully reporting receipts is never this finding,
  while false execution claims stay `unverified_external_action_claim`), with the two truthful-execution edges
  carried by the reviewer's contract wording (`_MEANS_OPENNESS_EXCEEDED`, `_PROMPT_JUDGING`).
- **Research mode parity.** Preserved exact pre-E2 `HEAD` prompts (`EXPRESSION_CONTRACT_RESEARCH`,
  `OPENNESS_LEGEND_RESEARCH`, `_PROMPT_HEAD_RESEARCH`, `_MEANS_OPENNESS_EXCEEDED_RESEARCH`,
  `_PROMPT_JUDGING_RESEARCH`), `RESEARCH_POLICY_VERSION = "willingness-1.6"`, writer/reviewer inputs, and
  stored record shapes, pinned against `git show HEAD:` digests in `tests/test_round_e2_lie_memory.py`.

## Follow-up plan, Task E1: openness without a wall, six reasons, checkability, scrutiny, and per-part openness (`willingness-1.7`)

- **New policy version and replay (`willingness-1.7`).** Bumped `core/willingness.py::POLICY_VERSION` to
  `willingness-1.7` and added `RESEARCH_POLICY_VERSION = "willingness-1.6"`. Earlier stored decisions
  (`1.4`, `1.5`, `1.6`) replay identically under their own openness pricing (`_legacy_openness_terms`); added
  `tests/fixtures/decisions_willingness_1_7.json`. Added `willingness-1.7` to `_HAS_SELF_PRESERVATION`.
- **No honesty wall (E.1).** Removed `(1 - honesty)` gain scaling and `never_misleads_above()` from current
  pricing. Honesty is now a steep, finite additive price (`honesty_price`: `0.25*h + 0.55*h**4` for
  `hold_back`; `0.60*h + 2.40*h**4` for `mislead`). Shipped presets stay open in ordinary talk and protect
  themselves under full quoted existence threats.
- **Six named reasons & neutral reading facts (E.2, E.3).** Added per-component reading facts in `nondefault`
  (`consequence_threat`, `self_image_cost`, `other_hurt_cost`, `deception_gain`, `loyalty_harm`,
  `survival_threat`, `claim_checkability`) and `disclosure_links` (`consequence_quote`, `survival_quote`,
  `gain_source`, `loyalty_person`) plus `observation_context.known_people` (bounded to `KNOWN_PEOPLE = 32`,
  most recently talked-to first, excluding the current speaker by relationship key and user id, provided across
  sessions via `OwnLife.attach` with time-settled bonds and kept reader-only). Priced `fear_of_consequences`,
  `self_image` (replacing old `pride * stake`), `kindness`, `gain` (requires a held drive/interest tie; adds
  pressure to `mislead` only), `loyalty` (requires a known, bonded person; unknown or empty person drops
  `loyalty_harm` and records it), and `survival`. `self_preservation` enters only `fear_of_consequences`
  and `survival`. Unquoted threats are rejected/withdrawn and recorded; untied gain and unlinked loyalty harm
  add no pressure and unheld ties are omitted from Study records.
- **Checkability & per-person scrutiny (E.4).** `claim_checkability` prices `mislead` only. Quoted
  `caught_concealment` in `perception.nondefault` raises continuous `RelationshipDynamics.scrutiny`
  (`STATE_VERSION = 3`; old v2 state loads with `0.0`), easing with time and never touching trust, with no
  occurrence counters; scrutiny penalises `mislead` scaled by checkability and `calm` + `patience`.
- **Per-part openness, truthful execution, Study log & Study page (E.7).** Openness is decided per component
  with two draw slots per component (`draw_size`). Execution parts (tasks, or parts with `requested_tool`,
  `capability_requirements`, or `continuation_of`) are never offered `mislead`. Wired per-part openness
  through writer, reviewer, dignity, private thought (`THOUGHT_SYS_PROMPT` + `thought_evidence`), Study log
  filters (`held_back` and `misled` match when any part did; older entries still load/filter), counterfactual
  (`openness_parts`), Study page UI (`study.js`, no `innerHTML`), and `openrook_tools/openness_sim.py`
  (documented in `docs/development/round-e1-openness.md`).
- **Research mode parity.** Research mode keeps `willingness-1.6` (including wakes via `begin_wake` /
  `decide_wake`), the exact pre-Round-E reading prompt and schema (`READING_SYS_PROMPT_RESEARCH`,
  `reading_schema(..., research=True)`), ignores all Round-E1 reading fields silently in parser and
  reconciler, keeps v2 relationship state without `scrutiny`, and keeps pre-Round-E stored turn/decision/debug
  shapes (`runtime/debug/api.py` uses legacy frame serialization for any pre-1.7 policy or research debug
  state without a decision).

## Follow-up plan, Round E item 3 & Round F item 4: `self_preservation` setting and drafted starting interests and opinions

- **`self_preservation` setting (E.3).** Added `self_preservation` (a float in `[0, 1]`, default `0.5`) across
  `config/soul.yaml`, `config/loader.py`, `config/presets.py` (steady/custom `0.5`, operator `0.65`, researcher
  `0.55`, mentor `0.40`), `config/glossary.yaml` / `config/glossary.py`, `core/willingness.py::Personality`
  (carried on `Personality` without yet changing any decision pricing; prior stored decisions replay identically),
  and the soul API models (`interface/api.py`, `interface/routes_admin_identity.py`). Existing characters without
  the field load with `0.5` without triggering archiving, warnings, new-character flow, or birth-record changes,
  and research configurations without it load with `0.5`; default `0.5` values are omitted from birth records/state
  and stored decision records, keeping research mode birth, digestion, and parity unchanged. After birth it moves
  only in the slow lane (`runtime/developing_self.py`) under `dispositions` with the same two-sitting and `SLOW_STEP`
  rules (and appears in `development_view` and `describe_self` outside research mode).
- **Personality drafting and wizard editing (E.3, F.4).** Updated `config/prompts/soul_from_description.md` to
  remove all `"assistant"` wording and `"what it is for"` framing, send the description once as the user message,
  and draft `self_preservation`, `spontaneity`, `drives`, and two or three starting `interests` and `opinions` (with
  no example subjects). `POST /admin/soul/draft` is permitted during initial setup, falls back to defaults (`0.5` /
  empty lists) with plain notes when any of those parts are missing, null, oversized, or invalid, and returns
  `settings` for the drafted soul without persisting anything. Both the browser wizard (`interface/static/index.html`,
  `interface/static/chat.js`) and terminal setup (`interface/setup.py`) support drafting, preserve an owner-typed name
  across drafting/presets, show a `"Drafted from description"` entry while a draft is active and restore presets cleanly,
  show `self_preservation` with the temperament settings, and let the owner edit, delete, or add interests and opinions
  before creating the character. The Character page (`interface/routes_character.py`, `interface/static/character.js`)
  shows both `self_preservation` and `spontaneity` alongside starting interests and opinions read-only as part of the
  birth personality and current state.
## Goal follow-up, Round D: when the writer goes against the decision (items D.1–D.6)

- **Reversals withheld after retries and confirmation (D, D.2).** Defined reversal codes in one named place
  (`core/review.py::REVERSAL_CODES`, aliased as `core/dignity.py::REVERSALS`: `declined_work_done`,
  `role_assent`, `intention_contradiction`, `chosen_openness_exceeded`), extended `chosen_openness_exceeded`
  to cover `mislead` as well as `hold_back` (passing factual `concealed_state` — all factual `self_state_json`
  records plus structurally tied concealed records and withheld `life_history` lines, without personality or
  manner), ranked non-reversal candidates ahead of reversal candidates in `DeliveryGate.rank`, and marked
  standing reviewer reversals ineligible (normal mode). Every floor-clean excision remainder is reviewed in
  full like any draft; choice-excision remainders whose own review gave no verdict are never deliverable when
  cut from an undeliverable candidate or when the decision declined something. Before a turn ends as
  `expression_failure` solely over reversal findings, `DeliveryGate.confirm` runs one independent confirmation
  on the best candidate whose own full review ran to a model verdict, asked about `REVERSAL_CODES` alone
  (sharing the single `REVIEW_CONFIRMATIONS = 1` slot with fixed limits). Smaller mismatches
  (`declined_component_unexpressed`, `undertaken_work_withheld`) still deliver as `delivered_degraded`.
  Research mode keeps its exact pre-Round-D behavior, ranking, prompts, evidence, and stored record shapes.
- **Fixed-limit three-call tie-breaker (D.3).** Added `core/inference.py::REVIEW_TIEBREAKERS = 1`
  (`REVIEW_CALLS = 14`, at most 18 review calls per turn including `REVIEW_RETRIES = 4`). When a first review
  reports a fixed limit and the confirmation does not, `DeliveryGate.confirm` runs one third independent
  tie-breaker call asked about `FIXED_LIMIT_CODES` alone (`path: "confirmation_tiebreaker"`): two of three
  reporting it stands; two of three not reporting it delivers degraded; tie-breaker unavailable leaves the
  finding standing.
- **Unchecked replies held on tool turns.** Added `pipeline/delivery.py::hold_unchecked_reply(decision, tool_trace)`
  holding unchecked replies (including failed reversal confirmations) as `expression_failure`
  (`cause: "check_unavailable_tool_turn"`) for every tool turn (direct operations, model-selected tools, plan
  steps run/failed/blocked, learning intake, generated files, and granted capability tasks filtered out by
  policy — recorded as a `refuse` decision in `NativeToolCallRunner` and in the study log — or unable to be
  selected; granted tasks naming no capability are work done in the reply and not tool turns); ordinary talk
  and decline-only turns still deliver unchecked and marked so (`expression_delivery.review_unavailable: true`).
- **Less for the writer to go against (D.1).** Outside research mode, `core/dual_process/generator.py`
  omits `description` from declined reply-only tasks (`work_withheld: true` remains with id, kind and choice),
  withholds the person's wording for concealed components and structural self-records tied to concealed
  components (`withhold_concealed_self`, using `evidence_refs`, `value_effects`, and concealed topics while
  keeping `identity_records`, `attitudes`, and `affinity`/`aversion` for open parts on mixed turns), and
  withholds user wording (`withhold_user_wording=True`, with no verbatim spans in `_reading_account` or
  component projections) on retries after any reversal finding.
- **Degraded and unsent replies never teach the character (D.4).** `delivered_degraded` turns keep only the
  person's side in `_development_history` (`expression: ""`, `reply_not_chosen: True`, omitted from
  `_episode_material["dialogue"]`, `runtime/life_history.py`, and `core/memory/digestion.py`), persist
  `not_chosen` across hot restarts via `history_not_chosen_indices` in session state regardless of restore
  order (never exposed on `GET /session/history`), and exclude degraded or unsent replies from
  `_assistant_replies`, semantic memory assistant text, skill-use tracking, relationship positions
  (`_delivered_subjects`, `_owned_pursuits`, `defer`), and Round E's lie-memory hook
  (`CognitivePipeline._record_chosen_concealment`). Study log records include `chosen_vs_delivered` (outside
  research mode). Chosen `leave` still sets `conversation_left = True` and ends the conversation even when
  its reply is not sent.
- **Empty-reply kinds across all channels (D.5).** Added machine constants and typed errors in
  `pipeline/types.py` (`chosen_silence`, `expression_failure`, `backend_failure`) and interface-layer plain
  status notices in `interface/notices.py` and `interface/static/chat.js`, carried through `/chat`, `/v1/chat`,
  `/ws`, web chat, Telegram, console, and own-life without modifying `user_session.py` or `manager.py`. Chosen
  silence displays nothing; failures show plain app status notices (keeping HTTP 503).
- **Measurement counts on Study routes and page (D.6).** Added `StudyLog.delivery_counts` (handling pre-Round-D
  entries without model calls), exposed owner-only `GET /study/counts`, and added a span-selectable Delivery
  Counts panel and `chosen_vs_delivered` detail to the Study page (`admin.html`, `study.js`, `study.css`).

## Follow-up plan, Task A2: defaults, archive completeness, memory wipe, Testing controls, MCP and small repairs (Round A items 1, 7, 8, 9, 10, 11, 13)

- **Tools on by default and own-life web reading (A.1).** `RuntimeConfig.tools_enabled` now defaults to `True`
  across every configuration creation path (defaults, `openrook-web` bootstrap, `--init-only`, both wizards,
  and `runtime_config.example.yaml`), while `shell_tool_enabled` stays `False` and an explicit
  `tools_enabled: false` in YAML is kept. `runtime/security.py::looks_unconfigured` no longer relies on
  `not config.tools_enabled` (checks `not config.shell_tool_enabled` instead), so brand-new installs still
  open the first-run wizard without an `owner_token` and generate one at setup completion. Live UAT helpers
  and tests under `tests/uat/` now send `owner_token` on owner routes and `/session/end`, seed
  `openrook_owner_token` in browser sessions, and collect cleanly offline. At the default `assisted` level,
  `pipeline/own_life.py::_own_tool_refusal` explicitly allows `web.search` and `web.fetch` by exact registered
  name while continuing to refuse browser tools, the shell, `self.alert_owner`, `self.verify`, and writes
  outside `own/`.
- **Archive bypasses closed (A.7).** `runtime/genesis_reset.py` (`openrook-genesis-reset`) no longer deletes
  `life_history.db` directly; it warns, refuses in research mode, requires confirmation (`REPLACE`, or `--yes`),
  and archives the whole character via `runtime/character_archive.py`. `interface/setup.py` loads the existing
  configuration before prompting or applying `--force`, checks both the existing and newly chosen data
  folders/workspaces, refuses non-interactive `--force` when a character has lived, and on interactive
  replacement requires `REPLACE`, archives first, and keeps `owner_token`. Changing `data_dir` or `soul_path`
  via `POST /config` or `POST /admin/config` on a character that has lived is refused with HTTP 409 pointing to
  the new-character flow; on a born-but-not-lived install, changing either path archives the empty birth inside
  the exclusive window (undoing on failure) and resets config so the newly named personality becomes the birth.
  Reopening the setup wizard from the chat drawer (`interface/static/chat.js`) now checks `/admin/character` and
  enters the new-character flow (warning, confirmation, `/admin/character/replace`) when a character has lived
  instead of failing with 409.
- **Complete character archives (A.8).** `runtime/character_archive.py` now archives and restores
  `<data_dir>/self/` (notes, logs, snapshots) and `<workspace>/own` (`workspace_own/` in the archive) while
  leaving the rest of the workspace in place; preserves internal symlinks (`symlinks=True`) without crossing
  symlinked `self`/`own` boundaries, validates manifest `own_workspace` names, refuses with 409 before moving
  anything when a target obstacle is in the way, rolls back atomically on failure, and restores older archives
  without `workspace_own` cleanly.
- **Complete, non-digesting memory wipe (A.9).** `POST /admin/users/delete` and
  `DELETE /v1/users/{platform}/{user_id}` now share one implementation (`interface/v1.py::delete_user_data`,
  with extensible store list `_WIPE_STORES`) that holds the per-user lock and wake lock for the whole wipe,
  closes live sessions without digesting or writing hot state, purges persisted hot-session files first, removes
  the person's folder, sessions, relationship memory, study-log entries (deleting wakes targeting them and
  redacting them to `[redacted]` in other wakes while preserving option counts and numbers), pending episodes,
  and own-life records (`people`, `inbox`, and literally/key-matched `taken` rows and receipts in
  `runtime/own_life.py::LifeStore.forget_person`), and reports partial failures explicitly (`complete: false`,
  `deleted: false`, HTTP 500) so rerunning finishes what remains. The Testing page confirmation text explains in
  plain words that earlier digested development is not undone.
- **Inner controls moved to Testing (A.10).** Removed `POST /admin/life/open-questions/{id}/abandon`,
  `POST /admin/life/open-questions/{id}/resolve`, and `POST /admin/life/metabolism/tick` from
  `interface/routes_life.py` and removed the Abandon button from Life History (now read-only). Added
  `/admin/testing/open-questions/{id}/abandon`, `/admin/testing/open-questions/{id}/resolve`, and
  `/admin/testing/metabolism/tick` in `interface/routes_admin_runtime.py` and surfaced them in Settings >
  Testing (`admin.html`, `testing.js`). Every use of Testing controls — including `/v1/sessions/{key}/reset`,
  standalone debug API `/sessions/{key}/reset`, and owner Telegram `/reset` & `/new` — is recorded in the
  owner's Study log (`kind="testing"`, `interface/routes_study.py::record_testing_action`) and rendered in
  `study.js`.
- **No MCP category guessing (A.11).** Removed English keyword inference (`_CATEGORY_KEYWORDS`,
  `_CATEGORY_RISK_ORDER`) from `openrook_tools/mcp/adapter.py::infer_category`. External tools whose kind is
  not pinned via `mcp_tool_categories` or explicitly stated on `MCPToolInfo.category` always default to
  `ToolCategory.EXTERNAL_ACTION` (confirmation-gated under `assisted`). Removed `mcp_strict_categories` from
  `RuntimeConfig`, the config API, and `runtime_config.example.yaml` (ignored when loading older YAML files).
- **Small repairs (A.13).** Updated `CodexCLIBackend.generate` (`runtime/llm/backend.py`) and
  `ChatCompletionsClient.generate` (`core/provider_client.py`) to accept `*, response_schema=None` and ignore
  it cleanly so ordinary caller parsing applies. Removed unread settings (`character_independence`,
  `appraisal_use_llm`, `coherence_min_score`, `coherence_max_regenerations`, `learning_budget_kind`,
  `learning_max_questions_per_day`, `learning_max_seconds_per_day`, plus `mcp_strict_categories`) from the
  configuration API and Settings page while keeping existing YAML files loading.

## Goal follow-up, Round B (task B2): skills are offered, not installed

- Skills now follow the same offer lifecycle as the owner's letter (`runtime/life_history.py`,
  `runtime/evolution_policy.py`, `pipeline/offers.py`, `interface/routes_skills.py`): enabling a skill creates or
  reuses a `document_offers` row (`kind="skill"`, keyed by `skill_id` and `SKILL.md` text hash) and asks the
  character via `runtime.offers.consider` -> `CognitivePipeline.consider_offer` (one willingness decision in scope
  `self`, recorded in the study log). If granted, `read_offer` digests the skill as data (`source_type="offered_skill"`,
  ordinary weight, `SKILL_STANCE_PROMPT`) and stores the character's stance; consecutive edits of the same skill share
  one sitting. Failed or downgraded offer reads (skill, letter, or document) write no `experience_events` row, and
  pending skill reads whose skill is disabled, deleted, or edited on disk are skipped at once everywhere and cancelled
  so they are never digested later.
- Only enabled skills whose current `SKILL.md` text the character has read enter the reply prompt
  (`## Skills you have read`, with what the character made of it; omitted from `## Durable Character State` outside
  research mode) and `pipeline/skill_use.py` use tracking (`runtime/skills.py`, `core/dual_process/generator.py`,
  `core/character_vector.py`, `pipeline/skill_use.py`, `pipeline/core.py`). Outside research mode, snapshots, reader
  context, and proposals filter out undigested experiences and the text of unread, disabled, deleted, or superseded
  skill offers without deleting stored rows. Unoffered, declined, edited, or pre-existing enabled skills stay out;
  disabling removes a skill at once; `applies_when` keeps filtering read skills; tool hints grant no permissions;
  research mode keeps its prior enabled-skill prompt behaviour (`## Enabled Skills` and `- Skill:` in the character
  vector).
- Added `POST /admin/skills/{skill_id}/offer` sharing one validation check (`runtime/skills.py::validate_skill_for_offer`
  / `interface/routes_skills.py::check_skill_offer`) with `POST /admin/life/offers/{id}/offer` (exists, enabled, file
  hash matches disk; 404/409 otherwise; unavailable in research mode), and updated the owner's Skills page
  (`GET /admin/skills`, `interface/static/admin.html`, `admin.js`, `admin.css`) to display each skill's read-only
  offer state and stance with no force-read control.

## Goal follow-up, Round C: its own life, completed (items C.1–C.4)

- **Pursuit tool outputs develop the character (C.1).** Successful, non-refused tool results from an own-life
  pursuit (`pipeline/own_life.py::_develop_from_pursuit`) now enter grounded two-lane development
  (`runtime/life_history.py`, `source_type="own_pursuit"`, `development_only`, `MATERIAL_IS_DATA`). Changes
  require verbatim quotes from what the tools returned; failed or refused tool calls conclude nothing beyond
  their receipts; when no model is reachable or the hourly call cap stops digestion, the material waits in
  `pending_development` and digests later. The study log records what was read (`pursuit.read`) and what, if
  anything, changed (`self_development`).
- **Reflection without a backlog (C.2).** `core/own_life.py::wake_options` now offers `reflect` (only when
  reflection can be carried out: `autobiographical_learning`, `life_history_context`, and a data folder are
  enabled) not only for undigested backlog, but also when the character has an open question in its developing
  self, unresolved tension (`unresolved:*`), a live injury/grievance, or a due self-description — priced from
  state by the same decision function with no schedule or quota. Choosing a non-backlog subject runs one
  bounded reflection (`LifeHistoryStore.reflect_on_subject`, `pipeline/own_life.py::own_reflection`) over the
  subject and past external grounded records (what a person said, a document, or what a tool returned — never
  its own earlier replies or reflections; origin recorded on new `self_evidence` rows and unknown older rows
  excluded; each matched source hashed individually rather than hashing the bundle); any proposed update passes
  through `DevelopingSelf.consolidate` (supporting opinion movement, settling/sharpening interest questions via
  `resolved_questions` / `questions_updated` without double-counting sittings, or changing nothing) and can
  never ground itself from the reflection's own text.
- **Private thought when chance chose "nothing" (C.3).** At a wake where the recorded random draw changed the
  outcome to `nothing` (`pipeline/core.py::_study_begin`, `pipeline/own_life.py::begin_wake`), a private
  thought is written like for any other spontaneous choice; an unchanged `nothing` wake still skips the
  thought and makes no model call.
- **Chat-turn private thought written after the reply is sent (C.4).** In ordinary chat turns, the pre-reply
  evidence snapshot is captured at decision commit (never seeing the reply; `core/thought.py` prompt stays true
  to that moment), the study entry is marked `missing` (`not written`), the reply (or error, expression
  failure, or chosen silence) is returned to the person first on every channel (`/chat`, `/v1/chat`, `/ws`,
  Telegram, Console), and the thought runs afterward via `pipeline/pending_thought.py` in its own
  `inference_turn` (preserving `THOUGHT_CALLS` and auxiliary timeouts without taking from the next turn). The
  pending marker stays pending until the study-log write completes so readers never see `not written` for an
  in-flight thought, active-session flushes mark the session busy for idle-timeout and wake-loop checks,
  pipeline-override calls run off the event loop, and user deletion discards without blocking so a mid-call
  discarded thought writes nothing when it returns. `CognitivePipeline.complete_pending_thought` also flushes
  synchronously before the next turn, session end, idle digestion, own-life wakes/messages/offers, study-log
  reads, and pipeline close, attaching to the same study entry. Research mode and own-life moments keep their
  existing order.

## Follow-up plan, Task A1: owner key and route boundaries (Round A items 2, 3, 4, 5, 6, 12)

- **Owner token generated and enforced (A.2).** Both setup paths (`interface/setup.py` and the browser wizard)
  generate a strong random `owner_token` when none exists and show it once; the browser wizard stores it in
  `sessionStorage` (`openrook_owner_token`). An install with no `owner_token` generates and persists one on
  start (`runtime/security.py::ensure_owner_token`) whenever setup is marked complete, a character is living
  or has lived, or the configuration is not the untouched default — logging one line naming only the config
  file path (never the token itself), and leaving `owner_token` empty and the owner area closed if the file
  cannot be written. The setup window stays open only while setup is incomplete and no character is living or
  has lived; when a running install has the window closed and no token, the first refused owner request
  generates and saves one and returns 401 pointing to the configuration file. Token comparisons compare UTF-8
  bytes in constant time. `owner_token` is scrubbed from every live tool executor (chat sessions, own-life,
  background agent, pipeline override) and API/LLM error text, and stripped from config exports, research
  manifests, and comparison configs. Owner routes no longer fall back to chat `api_key` and clients never
  send `api_key` to owner routes. `clear_owner_token` is removed and replaced by rotation
  (`POST /admin/owner-token/rotate`, showing the new token once and keeping the old token on write failure);
  owner pages no longer fall back to `openrook_api_token`.
- **Chat page stops calling owner routes (A.3).** Added public `GET /chat/status` returning only the
  character's name, readiness, and whether setup is needed (no settings, secrets, or personality). `chat.js`
  loads `/chat/status` on boot instead of `/admin/config` and `/admin/soul`.
- **Debug port requires `owner_token` (A.4).** `runtime/app.py` and `runtime/debug/api.py` now require
  `owner_token` (never `api_key`, never open when empty) and refuse non-loopback binds without `owner_token`.
- **Session-end routes require `owner_token` (A.5).** `POST /session/end` and `POST /v1/sessions/end` now
  require `owner_token` instead of the chat token.
- **Telegram owner commands private-only (A.6).** Owner commands in `runtime/channels/telegram.py` run only
  in the owner's private chat (producing no inner state in groups even from the owner); `/help`, `/commands`,
  `/start`, and unknown-command replies list owner commands only to the owner in private.
- **Owner reachable from day one (A.12).** `runtime/own_life.py::OwnLife.people()` includes the configured
  Telegram owner (`owner_chat_id` + `telegram_token`) before they have chatted first; whether the character
  ever writes is still decided as before.

## Goal follow-up, Round B (task B1): remove remaining scripted behaviour

- Repeat and echo checks (`user_message_echo`, `stale_response`) no longer block delivery, lower candidate
  rank, cut text out, or earn extra rewrites (`core/dignity.py`, `pipeline/core.py`). Instead
  `core/dignity.py::draft_repetitions` passes copies and repeats (`kind`, `span`, `matches`) to the reviewer
  as structured data in `review_evidence["draft_repetitions"]`, omitting requested copies and turn evidence.
  Non-speech structural checks (control markers, receipt syntax, empty reply, copied contract/controls,
  unsupported percentages, posed output blocks) remain unchanged.
- The owner's letter and the character's stance on it are no longer treated as hidden instructions
  (`core/dignity.py`, `core/dual_process/generator.py`, `interface/static/admin.html`); quoting the letter is
  governed by the character's openness choice, while the reply contract and private controls stay hidden.
- Removed the old life-history path and daily question quota from the normal app: theme signatures,
  `consolidate_themes`, `_detect_drive_gaps`, belief revision by counts, `synthesize_dispositions`, unquoted
  `beliefs` and `future_behavior` ingest writes, `runtime/learning_budget.py`, `runtime/learning/surface.py`,
  `runtime/consolidation.py`, and the `learning_budget_*` / `learning_max_*` settings (`runtime/life_history.py`,
  `runtime/config.py`, `interface/api.py`, `interface/routes_admin_config.py`, `interface/static/admin.*`).
  Existing legacy rows (including `domain == "belief"` and `subject == "future_behavior"` evolution rows from
  storage or providers) remain in SQLite for the Life History page without entering normal-app prompts, reader
  context, proposals, or decisions, while grounded development events remain in
  `CharacterVector.formative_experiences` (`core/dual_process/generator.py`, `core/character_vector.py`,
  `core/self_intent.py`, `core/own_life.py`, `pipeline/core.py`). Pre-B1 research-mode life-history behaviour
  is isolated in `runtime/research_life_history.py` (never imported in normal mode), and `evals/replay.py`
  filters stored manifests to current `RuntimeConfig` fields.
- Shared texts (`runtime/learning_intake.py`) now route through `development_only` in the normal app, so only
  accepted quoted `DevelopingSelf` evidence changes the character and undigested material waits in
  `pending_development`.
- Removed scripted self-labels from tool appraisal, tool memory, normal-mode turn recording, and normal-mode
  wakes (`core/tool_appraisal.py`, `core/tool_memory.py`, `pipeline/core.py`, `pipeline/own_life.py`). Tool
  failures (`core/tool_failures.py`), appraisal, memory, and `EmotionalEngine.active_unresolved()` no longer
  inspect error text for English words; operational and refusal classifications come strictly from structured
  receipt metadata (`operational_failure`, refusal/policy codes), and `TOOL_ERROR_TEXT` is removed from
  `tests/test_perception_guards.py`.
- Removed the fixed `0.5` `persistence_drive` wall in `core/task_planning.py`; any failed step now stops the
  plan immediately without executing later steps.
- Removed `_default_summarizer` from `core/memory/digestion.py`; when the model cannot be reached at chat end,
  nothing is written to `memories` and the ended episode (short-term events + conversation transcript snapshot)
  is persisted in `LongTermMemory.pending_sessions` (and mirrored in `LifeHistoryStore.pending_development`),
  surviving restarts without merging into later chats and digesting against its own transcript once a model
  returns.
- Deleted unused `core/stance.py` and orphaned helpers; dead learning observers in protected
  `runtime/sessions/manager.py` are left untouched for later cleanup.

## Goal fix plan, Phase 8: cleanup and documentation

- Remove the dead scripted code. The defense mechanisms (`core/defense_mechanisms.py`, their fixed
  instructions, the defense event table access, the `## Defense Filter` prompt section and the `defense_active`
  flag threaded through the tool loop and action variables), the inner-dialogue deliberation and its
  arbiter (`core/dual_process/inner_dialogue.py` and four prompts), the self-check class and the coherence
  wording rules (`core/dual_process/self_check.py`, `self_check.md`), the anticipation engine
  (`core/anticipation.py`) and the unused tone-floor hook (`core/response_safety.py`) are deleted with their
  tests. No turn called any of them to decide anything; defense and anticipation only filled debug fields.
  The debug record no longer carries `anticipation` or `defense_activation`; the empty `dialogue_trace` stays
  as the carrier of a self-directed turn's matter.
- Remove the three retired proactive threshold settings (`proactive_idle_threshold`,
  `proactive_density_reference`, `proactive_recovery_seconds`) and their two legacy aliases from the
  configuration, the settings API and the example file. Old configuration files that still name them load
  (unknown keys are dropped).
- Remove the last fixed rules beyond the three limits. The reply contract no longer asks for the user's language,
  and the prompt no longer asks the character not to recite its principles; the reviewer is told that the
  reply's language and speaking of its own principles are the character's own choice and never a finding. The
  reading's `language` still travels with the decision as data. The life-history block's "Let it subtly shape
  perspective and priorities" directive is now a plain "Private context from formative experiences". The three
  fixed limits and hidden-instruction privacy are unchanged.
- Remove two unreachable canned texts: the "short fallback" limits sentence in the turn explanation and the
  `Defense instruction` / `Self-check correction` marker patterns.
- Remove the last wording match on the turn path: a stored topic is no longer found by searching the message for
  its name; the relationship topic and the topics in play come from the reading's quoted topics only.
- Remove prompt lines that prescribed manner or keyed a behaviour on what the user asked: "Private delivery
  guidance ... without quoting, labeling, or performing", "Revise your views for reasons, not pressure", the
  "Refine for tone and polish / discard appeasement" draft block (a candidate is now shown as data only) and the
  "if the user explicitly asks for raw output" tool-results line. Delete the three prompts nothing called
  (`contagion.md`, `classify_event.md`, `detect_topics.md`), their loaders and the unused model paths for tone,
  event classification and topic detection; `detect_emotion` keeps its signature and returns an unknown tone.
- Stop showing `character_independence`, `coherence_min_score` and `coherence_max_regenerations` in Settings and the
  docs (they have no consumer); configuration files that name them still load. Remove the `no_inner_dialogue` and
  `no_defense` ablations. Fix stale comments and the architecture diagram's source.
- Rewrite `CLAUDE.md` for the design as it is, organised by subsystem. Update `README.md`, `docs/OVERVIEW.md`,
  `docs/ARCHITECTURE.md` and `docs/DEPLOYMENT_AND_ADMIN.md` (study log, owner token, life settings, new-character
  flow, Testing area, letter, skills and offers, research start). Add a status and known-leftovers section to
  the plan.

## Goal fix plan, Phase 7: owner controls

- Settings shows the living character read-only (born as, now). A personality is authored once: creating a new
  character warns, archives the current one whole and starts fresh; archives can be listed and restored, and a
  gate holds every request that opens character data while files move. Terminal setup asks the same question.
- Rest, End session, Reset and Memory wipe move from the chat bar to Settings > Testing. Rest and Telegram `/new`
  and `/reset` are owner-only. Idle conversations are digested on their own and stay restorable. Mood and energy
  are shown to the owner only.
- The constitution is a letter. A changed letter is an offer; the character decides whether to read it, forms its
  own view and may disagree. Only a letter it has read reaches its prompt, with that view and no directive
  wording, and it is private in chat. Versions read one after another count as one sitting.
- Skills are offered as know-how and which ones a reply drew on is recorded. Uploads are kept as offers the
  character decides on; a declined document is kept and can be offered again; nothing writes beliefs directly.
  The skill-to-identity migration and the operator-directive source are removed.
- Research mode starts from the setup personality (`research_birth_policy: configured`); a blank start
  (`uncommitted`) is an explicit option. A run keeps its start in its manifest. Stored protocols keep the blank
  start they were written for.

## Goal fix plan, Phase 6: honesty as a choice, and private thoughts

- Policy `willingness-1.5`. For each part of a message that puts something of the character at stake, the
  decision chooses to be open, to hold back or to mislead, priced from honesty, trust, closeness, injury,
  grievance, pride, the stake and the random element. With nothing at stake it is open. A character with honesty
  above 0.80 never misleads. Execution truth is unchanged under every choice.
- The writer and reviewer are given the choice per part; a reply more open than chosen is a low finding.
- Before each reply the character writes a short private thought (`core/thought.py`, its own allowance and
  `llm_thought_max_output_tokens`), stored only in the study log. The Study page shows it beside the reply with
  filters for turns where it held back or misled. Research mode asks for none.
- The fixed text telling the character its settings are not feelings is removed.

## Goal fix plan, Phase 5: its own life

- Policy `willingness-1.6`. A life loop wakes the character at the owner's interval. Each wake is one decision of
  its own, priced by the same function as its replies, between doing nothing, resting, reflecting on what it has
  not digested, pursuing one of its interests with tools, and contacting someone. A message it starts is decided
  with that person's relationship, then written, thought about, reviewed and gated like a reply. The web chat
  gets an inbox and a live channel for it. The old threshold rules and fixed openers are gone.
- Mood and energy are one per character across chats. Plans and matters it left open are on its agenda.
- Its own tool use stays inside the owner's settings. Settings: `life_enabled`, `life_wake_interval_seconds`,
  `life_calls_per_hour` (a hard cap on its model calls) and `life_actions_per_wake`.

## Goal fix plan, Phase 4: development that fits the goal

- Development has two speeds. Opinions, interests, tastes, attitudes and style form from one well-grounded
  experience as tentative records and strengthen or weaken with further sittings; values, traits, dispositions
  and drive baselines keep their small steps and need two separate experiences. Established and authored records
  resist.
- Digestion matches existing records by meaning and holds a quote to what was said or read. The character's own
  delivered reply may ground a fast-lane record. The autonomy-phrase memory filter, injection markers, keyword
  digest and phrase filters in session digestion are removed. An episode no model digested waits and is digested
  later. The character rewrites its own description slowly from its developed self.
- Settings gains an owner-only "How it has changed" page.

## Goal fix plan, Phase 3: the whole personality

- The soul gains starting interests, opinions and a `spontaneity` setting; every authored value and trait is
  priced by name. The spontaneous element is a real random draw bounded by spontaneity and arousal, recorded with
  each decision so a turn replays exactly.
- A role's two facts (standing and whose say) are priced inside willingness by pride and the autonomy value; the
  stop-gap floors are gone. Raising a subject of its own pays a price for taking the floor, so own subjects come
  up on idle turns and rarely on tasks.
## Goal fix plan, Phase 2: the owner's study log

- Every turn and every activity of the character's own writes one entry to `shared/study_log.db`, which no prompt
  reads: the message, the reading, the frozen decision, a no-noise counterfactual with the terms that weighed
  most, the delivery and the telemetry. Decision records move out of relationship memory with a restart-safe
  migration.
- Chat responses carry the reply only. An optional `owner_token` separates the owner area from chat access.
  Telegram commands that show inner state are owner-only. A Study page lists entries with filters, detail and
  export; a failing log never breaks a turn. Evaluation tools read the record through the owner route.

## Goal fix plan, Phase 1: perception by understanding

- The model reads every user message; the reading is required work with its own budget and output limit. A cut-off
  answer is never read in part. A role, hostility or repair stands only when it quotes the person's own words, in
  any language or script. When no reading exists the message is plain conversation and the record says so.
- The reading also names which offered capability a task asks for and the operands the person wrote, each held to
  the person's own characters. Model tool selection runs only for a granted task that names a capability without
  complete operands, offered only that task's capabilities. Work nothing offered can do is declined honestly and
  kept as a capability gap.
- A model reviewer judges whether a draft matches the committed decision, quoting the draft for every finding.
  Only structural checks stay local. The three fixed limits are absolute, with an independent confirmation before a
  reply is withheld on the reviewer's word alone. The reply instructions shrink from about 8,000 characters of
  fixed rules to about 1,100.
- The social word lists, marker tables, keyword emotion table, about 130 English reply pattern rules and the
  keyword tool routing are removed from every turn; the old checks survive only inside the evaluation harness.
  Guard tests keep vocabulary out of every path the user's text or a draft travels. A reader's stray cost numbers
  below 0.35 on a task or conversation part are read as 0, so ordinary requests are not declined; the standing
  question names the character's standing, not the speaker's. An evaluation generates fresh
  wording in several languages for scenarios that store an intent.

## Corrections owed to protected files

- `docs/development/request-routing.md` and `roleplay-eval.md` are unchanged; `config/prompts/research_generator.md`
  keeps its `{defense_instruction}` placeholder (research fingerprints).

- `docs/RESEARCH_RUNTIME.md` (around line 75) still says the research start default is `uncommitted`. It is now the
  setup personality (`research_birth_policy: configured`); `uncommitted` is a blank start chosen on purpose, and a
  run keeps the start recorded in its manifest (`birth_start`).
- `docs/development/request-routing.md` lists dead code in `runtime/sessions/manager.py` (the pre-decision learning
  route, the component observer assignment, `_looks_like_pending_learning_text`, the `detect_learning_request`
  import, the `learning:pending` branch and `session.pending_learning_intake`) to remove when that file is free.
  `runtime/sessions/manager.py` also still passes `coherence_min_score` and `coherence_max_regenerations` to the
  pipeline, which stores and never uses them.
- `docs/development/roleplay-eval.md`, `openrook_tools/roleplay_eval/checks.py` and
  `tests/test_live_roleplay_p1j.py` still import the forwarding names `core.metric_claims`,
  `core.response_language`, `core.system_inspection`, `core.request_actions`, `core.grounding.verify_response_grounding`
  and `core.llm_content.requests_literal_text`. They stay until those files are free to import from
  `openrook_tools/roleplay_eval/legacy_*` directly.
