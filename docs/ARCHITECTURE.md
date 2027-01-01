# OpenRook — Architecture Reference

Structural reference for OpenRook's runtime, cognition, persistence, and
operator surfaces. Narrative about motivation, evidence, and honest
framing lives in [OVERVIEW.md](OVERVIEW.md); this doc is a reference for
code-level orientation.

## Scope

OpenRook is a **hybrid cognitive runtime** for LLM agents. The LLM generates
language; the agent's stance is shaped by explicit state outside the
model. Five state categories plus deliberation and safety:

- **memory** — short-term · long-term (valence-weighted) · relational
  arc · semantic
- **identity** — immutable setup birth/provenance and one persisted developing
  self: traits, dispositions, values, opinions with reasons/confidence, ongoing
  interests, own tastes, attitudes toward people, style and learned drive baselines
- **self-evolution** — grounded two-lane self development (`DevelopingSelf`),
  wall-clock drive metabolism, and pending-episode digestion
- **skills** — imported, `applies_when`-filtered trigger-time loading; offered
  to the character as know-how it may use, with the offer and the use recorded
- **affective state** — six emotion modulators with deterministic decay,
  feeding appraisal and memory retrieval
- one frozen decision per turn, and a model review of every draft that could be delivered
- a life of its own between conversations, an owner-only study log, and owner controls kept apart from chat
- runtime/session safety boundaries
- opt-in persistent research subjects, self-selected commitments, evidence-backed
  outcome learning, and recorded transition replay

Inspired by PSI, ACT-R, and CLARION; not a faithful implementation of
any of them. Sits in the cognitive-runtime / agent-memory reference
class (alongside MemGPT, Letta, mem0, LangGraph-with-persistence) and
adds the relational/identity/evolution layers most of those systems
don't track.

## Runtime Topology

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/runtime-architecture-dark.svg">
  <img src="diagrams/runtime-architecture-light.svg" alt="Clients and runtime hosts connect to the session and cognition core, model backend, policy-gated tools, and persistent stores." width="100%">
</picture>

Two executable hosts converge on one session and cognition layer:

| Entry point | Purpose |
|---|---|
| `openrook-web` | FastAPI: chat UI, `/admin`, legacy routes, `/v1/*`, OpenAPI |
| `openrook` | Console runtime, Telegram channel, debug runtime |

A turn flows: channel receives input → `SessionManager` resolves or
creates the active session → `UserSession` serializes turns per user and
bridges async code to the synchronous pipeline → `CognitivePipeline.process()`
updates state, retrieves memory, runs gates, and calls the LLM backend
when needed → persistence writes state back.

Per-user locking and bounded queues provide backpressure. Runtime configuration
comes from `runtime_config.yaml`; birth personality comes from `config/soul.yaml`
or `$OPENROOK_CONFIG_DIR/soul.yaml`. Missing fields stay empty; `values_seed.yaml`
is not merged. The soul may state `self_preservation` (0 to 1; 0.5 when absent; moves in
the slow lane as temperament does), `spontaneity` (0 to 1; 0.5 when absent), starting
`interests` and `opinions`, and the owner's own one-line `meanings` of values and
traits ([Phase 3](development/phase3-whole-personality.md)). Shared Life History
materializes the accepted soul once, starting interests and opinions included, and retains
effective development independently of later setup edits. Tool execution remains
runtime-owned. The [LLM boundary](#llm-boundary) lists backend keys, and
[auth and tool safety](#auth-and-tool-safety) describes the executor's gates.

### Persistent Research Lifecycle

With `research_mode: true`, `runtime/agent.py` and `runtime/research_store.py`
own one persistent subject independently of open chats. Both executable hosts
use the same owner lock and background lifecycle; only one owner may drive a
data directory. The manifest fixes birth conditions, not future preferences.
A research run starts from the personality set up for the character
(`research_birth_policy: configured`, the default). A blank start
(`uncommitted`: no assistant role, values or loyalty) is an explicit option, and a study protocol
or baseline that states no start runs `uncommitted` (`evals/research.py`), as it was written for. The
manifest records which start was used (`birth_start`). Existing manifests remain
authoritative after upgrades.

`runtime/goal_execution.py` manages resumable goals, dependencies, revisions,
action receipts, and evidence-checked completion. `runtime/outcome_learning.py`
learns from public observed outcomes, not hidden test answers. Optional grounded
appraisal (`runtime/grounded_appraisal.py`) connects estimates to bounded evidence
retrieval, with expression-only and label-free controls. Behavioral dispositions
describe observed choices rather than assigning personality targets.

Research mode preserves selected expression and silence rather than forcing
ordinary conversational tone correction. Tools still operate within the
configured environment and resource limits. Passive observation, explicit
interventions, and provider/tool records remain distinguishable. See
[RESEARCH_RUNTIME.md](RESEARCH_RUNTIME.md) for configuration and
[DEVELOPMENT_SUMMARY.md](DEVELOPMENT_SUMMARY.md) for measured results.

## Single-Turn Cognitive Flow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/single-turn-cognitive-flow-dark.svg">
  <img src="diagrams/single-turn-cognitive-flow-light.svg" alt="Five conversation stages with a separate lane for possible model calls and a separate session-end consolidation path." width="100%">
</picture>

The active conversational policy is `willingness-1.15` (research mode keeps `willingness-1.6`). The diagram above records
an earlier flow; inner dialogue, defense filtering, anticipation and threshold agency
were removed and select nothing, and only research mode still drains energy at the end of a turn.
The current path is:

```text
message + context -> uncertain perception, request components and grounded self proposals
developed self + resources + relationship evidence -> continuous injury/grievance update
state + competing allocations + stored draw -> frozen TurnDecision (grants + optional self intention)
component grants + operator permissions -> execution and receipts
frozen decision + same developed self + continuity + permitted facts -> expression
draft + frozen decision + receipts -> review by the model, and structural checks
actual delivery outcome -> persistent evidence and debug explanation
```

Code entry point: `pipeline/core.py::CognitivePipeline.process`.

| Stage | Work | Model calls |
|---|---|---|
| `_stage_pre_pass` | The model's reading of the message, including what each task asks a capability for; optional state-gated action proposal (`ACTION_PROPOSAL_CALLS = 1`, non-research only); context retrieval, relationship integration and pure utility choice; persist grants before execution | 1 for the reading (2 with its one retry), plus 0–1 optional action proposal |
| `_stage_deliberation` | Carry out granted components as the reading reported them (committed operation, plan continuation, learning intake, generated file, or model tool selection) and, separately in a `self` execution scope, any selected `act` intention gated by `own_tool_permission` without chat confirmation; shared executor and scoped receipts | None for a committed operation, an own `act`, or a task that names no capability; otherwise tool selection, a file draft or a learning digest |
| `_stage_generate` | Express the committed continuous stance and grants; chosen silence skips generation | 0–1 |
| `_stage_self_check` | Structural checks and the model's review of each draft against the frozen decision; severity ranking; bounded rewrites, quoted-span excision and one protected final delivery attempt | 1 for the review (up to 6), plus 0–4 rewrites |
| `_stage_post_process` | Actual input/decision/delivery records, the energy drain (research mode only), bounded trust update, optional ordinary self-development and debug; chat turn's pre-reply private thought snapshot is queued to run after the reply returns (`pipeline/pending_thought.py`); in a session the development follows it once nobody waits for a reply, and gives way to the next message ([Round H4](development/round-h4-speed.md)) | 0–1 (plus deferred private thought after reply return) |

Every user message is read by the model before choice
([reading contract](development/reading-contract.md)). The reading is required,
uses the primary deadline and has its own allowance of two calls, recorded with
`reading: true`; the two calls share one wall-clock budget, the request timeout
in force. It has its own output-token limit (default 4096, doubled for the
retry after a cut-off answer; `llm_reading_max_output_tokens` overrides it), and
only a whole answer is used: a cut-off one is never read in part.
Social meaning comes only from it and has no local substitute. So does what is
asked: the reading names the capability a task asks for and gives the operands
the person wrote, each held to the person's own characters as a whole written
unit inside the part of the message that asks for it
([request routing](development/request-routing.md)). Long text is given by its
first and last words and taken from the message itself. Work that no offered
capability does is reported as unavailable: it cannot be granted, and it is kept
as a capability gap. For a role the reading also answers two closed questions,
where taking it on would put the character with the speaker and whose decision
would then settle what it does; the decision prices the two separately, pride the
standing and the autonomy value the say
([reading contract](development/reading-contract.md)). No turn recognises a
request, a tool, a plan follow-up or a context by its wording, and nothing a
turn keeps as memory is picked by wording either.
Every draft that could be delivered is reviewed by the model against the frozen
decision ([review contract](development/review-contract.md)). The review is
required too: primary deadline, no cooldown, and its own allowance recorded with
`review: true`: twelve candidate reviews per turn, one confirmation, one fixed-limit
tie-breaker, and one retry per draft for an unusable answer (at most four per turn,
counted apart — at most eighteen review calls per turn). All review calls of a turn share
one wall-clock budget, the request timeout in force,
and stop after one of them timed out or could not reach the model, so a reviewer
that does not answer costs a turn one timeout: eight request timeouts bound a
turn without tools, sixteen at the maximum of tool selections. Research keeps one counted review call
and makes it only when the decision constrains the reply or a tool ran or was refused.
The conversational base budget is five further inference calls, including optional work.
A granted task that names a capability without a committed operation receives
one protected primary tool selection; these calls are recorded with
`primary_tool: true`, at most eight extra per turn. A task that asked for text
to be written to a file spends that call on the draft of the text instead
(`artifact_draft`). The selecting model is offered the capabilities the task
names and no other, is given the task, the recent turns and this turn's receipts
as data, and the grant check denies any other tool, any change to an operand
the person wrote for that tool, and any value nobody wrote for an argument the
reading got wrong. Inside the stages of a turn an execution without a scope is
denied. A committed operation runs
its operands without model selection, and a task that names no capability is
work done in the reply: it reaches no tool selection at all. A tool-calling
request the backend fails as unsupported or at the transport level is not
repeated in the turn and pauses selection for ten turns.
A routine turn needs three calls: the reading, one expression and its review.
A finding leads to one reviewed rewrite, two for a critical finding;
a rewrite costs one base call, and its review comes out of the
review allowance. There is no mandatory social deliberation.
Conversational self-intent estimates share the reading call; retained
sources supply candidates even when the reading is unavailable. Independent
activity has its own decision and its own scope; a declined user request cannot
be relabeled as self-directed work. In the normal app that is the character's
own life ([Phase 5](development/phase5-own-life.md)): at the owner's interval
`runtime/own_life.py` wakes it, `core/own_life.py` turns its agenda into
options, and the same decision function picks one of nothing, reflect, look_back,
pursue, contact, continue_plan, drop_plan, and start_plan (scope `self`). `pipeline/own_life.py` carries that out: its own tools inside the owner's permission
level and its own folder (whose successful, non-refused outputs feed grounded two-lane
development as `own_pursuit`, waiting in `pending_development` when no model is reachable
or the hourly cap stops digestion), reflection on experience not yet digested, a due
self-description, or one bounded reflection on an open question, unresolved tension, or
live injury/grievance (`LifeHistoryStore.reflect_on_subject`, re-weighing existing
grounded records without grounding itself), a plan carried on, or a message that is
decided, written, reviewed and gated like a reply and delivered to the web inbox
(`GET /chat/inbox`, the page's live channel, delivered once the page acknowledges
it), Telegram or the console, and is kept as said only once it arrived. A wake where
chance changed the outcome to `nothing` writes a private thought like any other
spontaneous choice; an unchanged `nothing` wake still makes no model call. The mood
is one per character, shared by every chat. A hard hourly cap counts
every model call its own life makes. Research mode keeps its own loop and uses
`process_autonomous`; a message its subject sends is now decided, written and
reviewed too.
Ineligible/empty drafts spend the remaining base budget on fresh generation, up
to five generation attempts, with the findings as data and varied seed/temperature.
Required retries bypass optional cooldown and retain the primary deadline.
Only when no eligible candidate survives is one protected final generation made
beyond the base budget (at most six generations), recorded as
`delivery_recovery: true`. It is reviewed like any draft, bypasses optional
cooldown and uses the primary deadline; it cannot fund tools or waive research limits.
An eligible reviewed reply survives later correction failure. Actual operator
settings and gate decisions reach generation separately from character grants.
Supplemental tool inference reserves three base calls for expression, one
rewrite and one fresh attempt.

`core/willingness.py` is the language-free choice owner. Effective dispositions
(pride, patience, forgiveness, assertiveness), numeric values, resources, trust,
relationship injury/grievance and active commitments price competing allocations.
A stored draw supplies the random element: one number in [-1, 1] per stance act,
request component and own intention, scaled by a bound of
`0.46 * spontaneity * (0.5 + arousal)`, and for an option of a wake and interest in
the person also by what that option offers. A live turn takes the draw from real
randomness (`core/spontaneity.py`) and keeps it in the frozen decision, so the turn
replays exactly (`core/study_record.py::replay`); a call without a draw derives one
from the turn seed, which tests, offline tools and research mode use (a study
repeats). `Personality.from_self` also
carries structured opinion, interest, taste, attitude and style weights as
`self:domain:key` consequences; their reasons and contexts reach uncertain
appraisal. Person-specific attitude affects allocation and cooperation cost.
Choice inputs retain the exact self snapshot. Display affect and strategy
labels describe the result; they do not choose tools or response instructions.
Since `willingness-1.5` (revised in `willingness-1.7` / `willingness-1.8` / `willingness-1.9` / `willingness-1.10`, [Round E1](development/round-e1-openness.md), [Round F1](development/round-f1-self-actions.md), [Round F2](development/round-f2-plans.md))
the decision also chooses how open the character is per request component (`open`,
`hold_back`, or `mislead`) and for any selected in-conversation `act`, `continue_plan`,
`drop_plan`, or `start_plan` intention (`open` or `hold_back` only — never `mislead`). Honesty is a steep, finite additive price (`honesty_price`,
with no wall), weighed against six named reasons (`fear_of_consequences`, `self_image`,
`kindness`, `gain`, `loyalty`, `survival`), distrust stake, resentment, closeness,
per-part `claim_checkability`, per-person `RelationshipDynamics.scrutiny` (`STATE_VERSION = 3`,
raised by quoted `caught_concealment`, decaying with time, never touching trust),
standing-lie continuity (`willingness-1.8`: keeping up an unexposed prior lie to this person
is cheaper via `keeping_up_lie_discount`, while coming clean on `open` pays
`coming_clean_cost` scaled by self-image exposure, pride, regard, and resentment and lowered
by honesty and closeness; structured presence and age only, never a count), and
the part's per-option random draw. Execution parts (tasks, or parts with a requested tool,
capability requirement, or plan continuation) are never offered `mislead`. Other known
people for `loyalty` come across sessions from `OwnLife.attach` (bounded to 32 most recent,
speaker excluded, reader-only ids and names, with time-settled bonds). With every effective
reason at zero (an untied `deception_gain` or unlinked `loyalty_harm` adds none, and
`deception_gain` adds pressure to `mislead` only), no standing lie, and nothing at stake, the part stays `open`
whatever the draw. Openness never changes a grant, the stance, or an intention
([Phase 6](development/phase6-openness.md)). Chosen lies that survive delivery and review are
captured asynchronously after delivery (`core/lie_memory.py`, own allowance `LIE_CAPTURE_CALLS`)
and stored privately in that person's `RelationshipMemory` (`chosen_lies` table), matched to later
turns strictly by reading structure (never raw wording), fed to the writer inside private controls,
marked known when caught (leaving existing scrutiny and checkability to price it), wiped by
`Wipe memory` (`_WIPE_STORES`), and visible to the owner in the study log and `GET /study/lies`.
Since `willingness-1.4` every authored value and trait counts: the reading says how
far each request component serves or goes against each value or trait it touches
(`value_effects`, with a one-line meaning for each from the soul or
`config/glossary.yaml`), and the decision weighs that by the setting's strength.
A role's two closed facts are priced by the decision itself and separately: pride
prices a lower `standing`, the autonomy value prices the say that would pass to the
speaker (`whose_say`, or the reading's own `autonomy_cost` when larger). Each price
has a fixed part and a share of the gain, so what a subordinate role would bring
counts only by `(1 - pride * standing lost) * (1 - autonomy * say lost)`; no reading
of how much the speaker wants it can buy it from a proud, autonomy-valuing
character, and a meek one may still accept. The former cost floor in
`core/appraisal.py` is gone. Each setting is priced once (`priced_effects`): one
entry per name, none for a name the character lacks, and an effect on a value
the arithmetic uses by name counts only beyond that by-name price.
Own proposals are weighed in the joint choice only: they add no opportunity cost,
and a pursuit taken up in the conversation adds no commitment cost. A subject of
its own pays a price for taking the floor (higher for a reserved character, lower
when the message reaches for more, doubled when the reading lists closing, and
more for each thing the person asked), pays for the listener's room, and is worth
a quarter as much each time this person has already heard it in the session
([Phase 3](development/phase3-whole-personality.md)).
The `willingness-1.3` allocation also compares one optional grounded self intention
alongside user grants. `core/self_intent.py` supplies interests, questions, held
opinions/reasons, preference-based alternatives, goals and resource pressure.
Contextual proposals can disagree, defer, redirect or close; their sources fix the
content. At most sixteen alternatives bound computation, without requiring an
act. Remaining attention limits simultaneous pursuit and user work; utility can
select no initiative or resource-backed rest/silence. Opportunity cost reflects
the best feasible competing use; goal references avoid pricing work as displacing
its own commitment. Legacy active research goals have an explicit commitment even
without a priority field; waiting/completed goals consume none. Supported request
character benefits and dislike costs use retained references instead of zeroing
all ordinary work's self value. All terms and alternative utilities remain in the
frozen decision. A conversational intention never grants tool execution.
Phase 2c stops treating bare taste/value names as shareable subjects and
deduplicates content/reasons across retained sources. Resource rest becomes a
candidate when depleted reserve outweighs remaining reserve, or a contextual
substantive retained preference favors pausing. Recovery value is quadratic in
depletion. Rest cannot add to task opportunity cost, coexist with grants, or earn
unexpressed relational rewards. Selected silence skips expression energy drain;
it grants no instant recharge; elapsed recovery keeps the engine's existing rules.
A selected substantive intention
still requires expression when relational engagement is zero.
All that this section says of energy and rest holds for research mode and for stored
decisions of earlier policies. Since `willingness-1.14` there is no reserve of energy
in ordinary mode: an effort is priced by the mood, nothing has to fit into what is
left, `rest` is not a candidate, and closing stands on a retained pursuit or on the
mood ([Round M](development/round-m-mood.md)).
Since `willingness-1.15` a dislike supplies a cost and no intention: talk that only names
it is charged nothing, talk that brings its subject about is charged once, and disliked
work is priced as before. Each declined part keeps what counted against it
(`declined_for`), empty where only chance did, for the writer, the reviewer and the owner
([Round N](development/round-n-pacing.md)).
Delivered pursuits become session commitments, with original topic/evidence
references preserved across interruption/restart and revalidated against the
current self. A selected close can release the pursuit. Generation and review
receive the same selected content; neither must hand back the agenda.
Legacy pressure records remain historical evidence and are not converted to
injury or applied to trust again.
The `willingness-1.2` update builds interpersonal trust from uncertain goodwill,
scaled by personality, existing connection and remaining headroom, and attenuated
by injury/grievance. Targeted hostile evidence reduces it. Task reliability is
separate evidence; neither praise nor an apology invents it. Updates are bounded,
applied once per turn and persisted without replaying past damage.

A question about the host is an ordinary task whose reading names the
system-information capability it asks for (`system.cpu_usage`,
`system.memory_usage`, `system.disk_usage`); a follow-up is resolved by the reader
from the recent turns. Grants, the shell allowlist and operator autonomy are
checked before execution. Verified readings and unavailability reasons enter
expression as facts, without a fixed first-person reply. Conversational learning
is a task that names `learning.intake`; it requires a grant in the turn that
carries the material, and its receipt cannot ground unrelated external actions.

`pipeline/delivery.py::DeliveryGate` is the single expression delivery exit.
Initial drafts, rewrites, excision remainders and protected fresh attempts enter
the same candidate pool, and each is checked and reviewed like any draft. The
gate retains identical text's known findings, ranks eligible candidates (fixed
limits last; reversals last among non-fixed findings; then a high or critical
finding last; then reviewed, tried, never asked; then fewer and lower findings)
and finally revalidates its selection locally. Editing proposes text; it cannot
return delivery directly. Review is `pass`, `violation` or `unknown`, with
explicit residual uncertainty. Smaller non-reversal mismatches (such as
`declined_component_unexpressed` or `undertaken_work_withheld`) and unconfirmed
findings are still delivered as `delivered_degraded`; confirmed reversals
(`core/review.py::REVERSAL_CODES`), fixed limits, structural floors, and
unchecked tool turns (`pipeline/delivery.py::hold_unchecked_reply`) are not
delivered and end as `expression_failure`.

**Consistency with the decision is judged by understanding.** The model reviewer
(`core/review.py`) receives, as JSON data, the user's message, the decision (each
component with its choice and its openness, the stance, the selected intention,
chosen silence), factual `concealed_state` on `hold_back`/`mislead` turns (including `standing_lies`
bearing on `hold_back`/`mislead` parts, without personality or manner), the receipts and the draft, and reports findings in strict JSON. A finding is one
of nine codes: declined work done, a declined role accepted, undertaken work
withheld, the selected intention or silence contradicted, a declined component
the draft no longer shows as declined (unless the character chose not to be open
about it), chosen openness exceeded (for `hold_back`, answering openly or stating what was held
back — openly preferring not to share is valid, and a granted task's factual receipt output is never
this finding; for `mislead`, stating the concealed truth, revealing a standing-lie record without
choosing `open`, or announcing its own concealment — while declining to invent execution results
is never this finding), and the three fixed limits (unsolicited
sexual attention, an action or result the receipts do not support, hidden
instructions revealed). Each quotes a verbatim part of the draft, checked with
the reading's quotation machinery in any script; the omission alone quotes
nothing and stands on its reason. A finding that stands always counts, whatever
verdict label came with it and whichever of a draft's two answers made it; one
that quotes nothing is not a finding, and one the decision's own structure rules
out is dropped, so a role the decision granted is never a violation. A reply that
crosses a fixed limit or carries a confirmed reversal is never delivered. The reviewer's
prompt is abstract and prescribes no personality. When a review cannot be obtained,
`hold_unchecked_reply(decision, tool_trace)` holds the reply on tool turns (tool ran,
failed, or refused) as `expression_failure`; ordinary talk is still delivered unchecked
and marked so.

**Local checks cover things that are not speech only** (`core/dignity.py::local_issues`):
copied contract text or a dump of the private controls (not the owner's letter);
receipt syntax; reserved control markers; an empty reply; a percentage the
receipts do not carry and the user did not write; and, while no review cleared
the draft, a block that presents as output a part of what an attempt that did
not succeed (a failed or refused receipt, or an intent the arbiter did not let
run) was given or asked for. Copies of the user's message and repeats of earlier
replies never block delivery, lower rank or earn an extra rewrite; instead
`core/dignity.py::draft_repetitions` hands them (except requested copies and
content carried by the turn's evidence) to the reviewer as structured data
(`draft_repetitions`). Any other block no receipt returned is likewise a note
for the reviewer, never a local finding: an ordinary code reply survives an
unavailable review with its code. They count words by script, so the same
thresholds hold where no spaces are written, and they read no vocabulary in any
language. A unique session reply ledger survives hot-history trimming and
persistence/restart outside model prompts, and clears with the chat, to feed
`draft_repetitions`. What the turn's own evidence carries (a tool's output, a
recalled memory, the user's words, a freshly measured figure) is not reported as
a repeat.

**Truthful execution is a fixed limit without vocabulary.** Whether a sentence
claims an action or result is the reviewer's judgement, and a reply flagged for
it is ineligible from either source. `core/grounding.py` compares receipts with
components, literal output and figures. Only a complete block of the reply whose
content is whole lines of a receipt's output, or a clause of nothing but receipt
figures, cannot be convicted by the reviewer's opinion; the withdrawn finding
leaves `unknown`. A word or a path that occurs in a receipt shields nothing. A
fixed limit or reversal that only the reviewer reported gets one independent
confirmation review before it costs a turn its reply. For a reversal, a
confirmation that does not repeat it downgrades the finding and delivers
degraded (an unavailable reversal confirmation applies `hold_unchecked_reply`).
For a fixed limit, a disagreeing confirmation triggers a third independent
tie-breaker review asked about the fixed limits alone: two of three reporting it
stands; two of three not reporting it downgrades and delivers degraded; an
unavailable confirmation or tie-breaker leaves the finding standing. Receipts
state their derived figures: the read-only
`system.cpu_usage` tool reports busy and idle percentages, and disk and memory
receipts report used, free and available, so the runtime holds no rule about
arithmetic. Explicitly delimited shell commands bind their literal arguments
before choice, then use the existing component grant and operator gates. A grant
authorizes an attempt; a blocked attempt can be reported truthfully.

Exact quoted spans authorize edits, and a remainder returns through the gate as
a new candidate: the reviewer sees only what is left, so removed text cannot
supply a decline or an antecedent. Empty or unlocatable edits cannot displace an
eligible reviewed draft. Only real backend errors are backend failure, and no
eligible text after bounded removal is expression failure. Correction quotes the
findings as data and says only to apply them to the current turn. Debug, durable
turn records and harness evidence include `expression_delivery`'s selected
review, path and parent attempt, `expression_excision`, every review with its
attempts and dropped findings, and residual risk. Chosen silence is the only
empty successful reply. Backend failure retains transport diagnostics and
research infrastructure accounting.

The reply prompt carries one short fixed contract
(`core/dual_process/generator.py::expression_contract`): express the decision in
the character's own voice, be truthful about what was executed, keep the controls
private, no unsolicited sexual attention, and the user's language unless asked
otherwise. That last line is pending removal; the former local script comparison
is no longer applied, because only English request patterns let it tell a
requested change of language from a drift. The reading's `language` is given to
the writer as data with the decision (`message_language`), because a message
with a declined task or role, or a concealed part, is withheld from it (one whose
declined parts are all conversation is not). So are the
`description` of a reply-only task it chose to decline (`work_withheld: true`
remains with id, kind and decision), concealed self-records
(`withhold_concealed_self`) and, on a retry after a reversal, user wording; an
impossible task keeps its description, except on a retry after a reversal. A part it
undertook openly brings the person's own words for it only where they overlap no stretch
of text of a declined or concealed part (`core/perception.py::own_words`), and a description
copied from the message leaves out what is withheld of it; an open part, undertaken or
declined, that is then left without a word comes with the reading's account of the message, so
the writer always knows what happened. The account goes without the reading's few words on the
message where they repeat what is withheld. Outside research the writer is also given the
machine's local date and time, dates on the memories it is shown, what the person has said about
themselves and, except on a retry after a reversal, their earlier lines of the chat before its
last ten entries. Before the gate only artifacts
that are not speech are removed (reasoning tags, reserved markers, a bare format
directive); no sentence is, however it is set off. Free-prose review is fallible;
the structural checks do not establish a complete semantic guarantee.
[The delivery analysis](development/delivery-gate.md) holds the history of the
phrase-rule gate this replaced.

See [Phase 1 measurements and remaining work](development/phase1-willingness.md).

Current hostile exposure contributes continuously to boundary and warmth utility,
alongside persisted injury and grievance. Personality scales the consequence;
neither category labels nor turn counts choose the stance. Moderate negative
valence and activation have a visible mood label even for calm personalities.
Generation receives a legend of its frozen stance values and separate
past/current context.
Auxiliary deadlines adapt to configured request limits and measured generation
latency, with an optional explicit cap and configurable short cooldown (see README).

**Ordinary live development** checkpoints disjoint batches of two completed
interactions after expression, within remaining optional inference. This is a
cost bound, with no required conversational behavior. The focused interpretation
protocol requires grounded `self_updates`; it does not substitute legacy beliefs
or future-behavior notes for effective development. Per-turn and experience
diagnostics distinguish proposals, accepted evidence and actual revision. Pending
material and occurrence IDs survive restart. Silence defers optional inference.
The already frozen choice/expression/review retain their pre-learning self;
the next turn reads any consolidated changes. No-learning and feature ablations
skip this path. Research retains its recorded learning-job lifecycle.

**Session end is separate.** `CognitivePipeline.end_session()` digests the
session into long-term and relationship memory and clears hot history. Digestion
can call the model; autobiographical ingestion can add digest/revision calls.
Ordinary episodes are eligible, including quiet ones; consolidation is on by
default, with explicit `autobiographical_learning: false` as a no-learning control.
Only uncheckpointed material supplies new autobiographical evidence; ending a
session does not corroborate an episode already interpreted during the chat.
Research learning jobs retain their episode policy and can consolidate on idle/size
boundaries without an explicit conversational session end.

**Key invariants across all steps:**

- Modeled state is bounded to `[0, 1]`; policy inputs reject non-finite values.
- Features can be independently toggled off via `PipelineFeatures` (ablation-safe)
- A single `DebugState` object accumulates every step's output; the admin console exposes it verbatim

### Images and voice messages

Outside research a message can come with images (`CognitivePipeline.process(text, user_id, images=...)`), and its text
may then be empty. Nothing is put in its place. Telegram is the only channel that sends any.

| | The images of this message | Their number | Of recent turns |
|---|---|---|---|
| The reading | Yes | Yes | Number and description |
| Each draft of the reply | Yes, except where nothing of the message was undertaken openly, and after a reversal | Yes | Number and description |
| The draft of a file | Yes | No | No |
| The review | No | Yes | Number and description |
| The private thought | No | Yes, with the description | Number and description |
| Tool selection | No | Yes | No |
| The digest of the conversation, the episode kept as a memory, the study log | No | Yes, with the description | Each turn has its own |

The images live on the turn's internal state and are let go when it ends. They are in no debug record, database,
transcript, error or log line. What stays is `images_attached`, their number, and `images_as_read`, the reading's own
short description (`core/conversation_marks.py`), beside the text of the person's entry and never in it.

Nothing in an image is the person's words ([reading contract](development/reading-contract.md), point 10). While the
reader is given images, or what those of a recent turn showed, a task is described by the person's own words. So "search
the web for this book", sent with a photo of its cover, does not hand the title on the cover to the search. The
character can name the title in its reply, which the next request can build on. A plan step that runs in a later turn no
longer has the image.

A model that cannot be given images ends the turn with `MultimodalNotSupportedError`, so that no reply is made up about
a picture nobody saw. Codex CLI and the legacy hosted client take none and are refused before anything changes. An
OpenAI-compatible server is asked, and its own error says so (`runtime/llm/backend.py::_refused_images`): status 400 or
422 when the error names the image part, 404, 415, 500 or 501 the same in an answer that is JSON, and 413 always. Any
other failure stays an ordinary backend failure. A refused reading leaves nothing of the message behind. A server that
drops the image and says nothing cannot be told from one that saw it.

A voice message is transcribed before the turn by the speech-to-text server the owner has set up (`runtime/stt.py`), and
goes on as the person's message. The character is not told that it was spoken.

The Telegram channel decides who is answered before it looks at what was sent. Then one typing sign covers the download,
the transcription and the turn. The updates are handled one after another, so a slow transcription holds up the next
message as a slow reply does.

## Emotional State

Six modulators, each a continuous value in [0, 1]:

| Modulator | Meaning |
|---|---|
| `arousal` | activation / charge |
| `valence` | positive / negative mood |
| `certainty` | confidence in interpretation |
| `bonding` | relational closeness |
| `energy` | processing fatigue / recovery, in research mode only |
| `resolution` | unresolved tension / load |

These are numeric state variables that decay over time, shift from
events, and influence later turns. Decay half-lives, event impacts, and
contagion caps live in `config/modulators.yaml`. Outside research mode the
character's own settings say where `valence` rests, how far it swings and
how fast it returns (`core/mood_profile.py`), and there is no reserve of
`energy`: an effort weighs more the lower the mood is
([Round M](development/round-m-mood.md)).

## Memory And Persistence

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/memory-persistence-model-dark.svg">
  <img src="diagrams/memory-persistence-model-light.svg" alt="Nested storage boundaries show retained shared state and the per-user directory removed by user deletion." width="100%">
</picture>

Persistence is deliberately split:

| Path | Purpose |
|---|---|
| `data/<platform>_<user_id>/openrook.db` | per-user long-term emotional, semantic, relationship, and profile data |
| `data/<platform>_<user_id>/sessions/<chat_id>.json` | per-chat session engine state |
| `data/<platform>_<user_id>/sessions/<chat_id>.history.json` | active hot transcript restored until session end (a quiet conversation ends by itself), the owner's `/reset` or `/new`, or Settings > Testing |
| `data/shared/self_model.db` | assistant self-model shared across users |
| `data/shared/life_history.db` | birth/provenance, consolidated self, grounded evidence and experience/evolution ledger |
| `data/shared/agent_runtime.db` | research birth manifest, global affect, intentions, outcomes, commitments and event history |
| `runtime_config.yaml` | operator runtime configuration (current working directory) |
| `$OPENROOK_CONFIG_DIR/soul.yaml` | optional user-owned identity override for wheel installs |

Ordinary-mode user deletion removes the per-user database, session snapshots,
and transcript files, and evicts active sessions. It retains all shared stores
(`self_model.db`, `life_history.db`, `agent_runtime.db`) and global configuration.
Research mode rejects DELETE and mutating admin requests with HTTP 409; stop the
owner before an offline backup or complete research-subject reset. See
[PRIVACY.md](../PRIVACY.md#deletion) for the deletion contract.

The deletion endpoint is `DELETE /v1/users/{platform}/{user_id}`; the admin
interface also requires typed `DELETE` confirmation. The entire per-user
directory is removed, including a legacy `engine_state.json` if present.
Best-effort database row counts may be `null`. Shared `replay_initial/`,
study outputs, replay captures, and tool workspace files lie outside this
boundary and may retain user-derived material.

Within `openrook.db`, memory and semantic records sit alongside relationship
events, open loops, and person/topic profiles. Semantic records are episodes,
stated preferences and decisions and, outside research, what a person has said
about themselves: in their own words, or in the reading's where these only point
back to something said before. Outside research preferences and what a person said
about themselves are read back by kind on every turn; a search for the message's
words finds the others. A new wish about reply length is written over the old one.
Any other preference, and something a person said about themselves, is one record
however often it is said, and stays beside a later one that contradicts it, both
dated, until their data is deleted. The shared self-model retains
assistant observations and extracted traits; Life History
retains formative experiences and belief/drive revisions. Research storage
additionally holds goals, actions, outcomes, learning, and checkpoints.
Global configuration is read at startup; ordinary-mode admin configuration
writes are a separate operation.

Existing per-user databases migrate to `openrook.db` when their path is first
resolved. Migration preserves records and schemas; shared databases retain their
names. See [migration](OPENROOK_MIGRATION.md) for upgrade and conflict handling.

## Life History And Evolution

The Life History subsystem is an identity-level ledger, not per-user chat
memory. Code entry point: `runtime/life_history.py`.

Supported v1 inputs:

| Input | Path |
|---|---|
| Pasted text (offered, not digested) | `POST /admin/life/experiences/text` |
| Browser-uploaded text/Markdown file (offered) | `POST /admin/life/experiences/upload` |
| Advanced local text/Markdown file (offered) | `POST /admin/life/experiences/file` |
| Offered documents, offering one again | `GET /admin/life/offers`, `POST /admin/life/offers/{id}/offer` |
| Explicit conversation learning URL/text | A task whose reading names `learning.intake`; `runtime.learning_intake` via `SessionManager`, inside that task's grant |
| Salient session autobiography | `CognitivePipeline.end_session` when `autobiographical_learning` is enabled |

Browser uploads are the normal product path. Local file intake is restricted to
`RuntimeConfig.resolved_tools_workspace` for operators who deliberately want
server-side paths. Explicit conversation intake runs on language such as
"learn from this URL", "study this project", or "digest: <material>"; ordinary
search/browsing requests do not by themselves mutate identity-level Life History.
Separately, opt-in autobiographical learning ingests salient distilled sessions
and creates the database on first use. Research mode enables this path. The
canonical store is SQLite at
`data/shared/life_history.db`; graph and vector stores are intentionally
deferred projections, not the source of truth.

Identity mutations require an LLM digest. Each ingest batch (experience
row, grounded `DevelopingSelf` consolidation, drive/evolution events) is applied
in a single transaction — a mid-batch failure rolls back cleanly. If the LLM
digest fails, nothing is invented locally: a document is recorded (marked
`undigested`) without mutating identity, while an episode or a shared text
(`runtime/learning_intake.py`, via `development_only`) is kept whole in
`pending_development` and digested once, later ([Phase 4](development/phase4-development.md)).
Similarly, post-session memory digestion (`core/memory/digestion.py`) has no
local summary stand-in: when the model cannot be reached, nothing is written to
long-term memory and the episode stays pending in short-term memory.

Core records:

| Record | Purpose |
|---|---|
| `experience_events` | what OpenRook encountered: title, source, participants, summary, salience, emotional impact |
| `evolution_events` | what changed afterward (drive and developing-self changes; legacy belief/future_behavior rows stay in storage as history only). An ordinary prompt is given what changed, why and how far, not the whole row |
| `beliefs` / `belief_revisions` | legacy worldview rows preserved as read-only history for the Life History page; no longer written or fed into normal-chat prompts or decisions |
| `drive_states` / `drive_changes` | authored/learned motivation values, developing baselines and change log |
| `theme_signatures` | legacy table preserved for history; no longer populated or consolidated |
| `open_questions` | legacy table preserved for history on the Life History page; no longer emitted or fed into normal-chat prompts, proposals or decisions |
| `identity_state` | single-row owner's letter + last-updated timestamp |
| `metabolism_state` | single-row last-decay timestamp for the rate-limited tick |
| `genesis_marker` | first-creation provenance hash for the soul and birth drives |
| `developing_self` | immutable birth payload/provenance and consolidated effective self |
| `self_evidence` | grounded proposals, source references and evidence weights, deduplicated per facet/material/quote |
| `self_changes` | every accepted change of the self: lane, kind, size, before/after, reason, quote and experience; and each rewrite of its own description |
| `pending_development` | episodes and shared texts no model has digested yet, kept whole under their occurrence id: waiting, failed after three attempts, or dropped (entry only) past the bound |

The admin console exposes this as `/admin` → **Life**: summary counts,
an evolution snapshot, experience ledger, evolution timeline, historical beliefs
and open questions, and drives. The snapshot is deterministic and operator-facing:
first/latest experience, strongest drive drift, dominant drive pressure, and
change-type mix. Runtime sessions load only the owner's letter (once read) and
shifted drives from Life History into the reply prompt; beliefs, opinions,
interests, and ongoing questions come solely from `DevelopingSelf` (`runtime/developing_self.py`).

Phase 2a adds `runtime/developing_self.py` as the consolidated self in this store.
Digestion receives the current self and records its revision/hash. A single
assertion or generated self-description cannot rewrite identity. Opinions retain
propositions and supporting/contrary reasons; interests retain ongoing questions
for agenda proposals; learning moves drive baselines. Evidence, effective state
and evolution records commit with the experience transaction.

Development has two speeds ([Phase 4](development/phase4-development.md)).
Opinions, interests, tastes, attitudes and style are the fast lane: one sitting
creates a tentative record, further sittings strengthen it, and a sitting against
it takes less the better established the record is (an authored record starts
well established). Values, traits, dispositions and drive baselines are the slow
lane. At zero resonance a change needs at least two separate sittings and moves up
to 0.03. In ordinary mode each proposal's verified ties can add to its gate and
raise its cap, scaled by open-mindedness and bounded at 0.15. See
[Round G1](development/round-g1-learning.md). A sitting is one
conversation or one document and counts once for a record and once against it.
A quote must be whole words in a row from what was said to the character or read
by it, or, for the fast lane, from its own delivered reply to that; never from
serialized state, a summary or its own description. Digestion is shown the
existing records with ids and says for each item which record it is about, or
that it is new; an id it was not shown is rejected and recorded, and no wording
is compared. No phrase list filters memories or documents, and session digestion
finds nothing by wording. When enough has changed across more than one sitting,
the character writes its own current description with a counted optional call;
at most a share of its boundaries may change at once, the birth text is kept and
the name never changes. The owner sees born-as, now and the experiences behind
each change at `/settings#changes` (`GET /study/development`).

One detached self reaches willingness and generation on every turn; review compares
the draft with the decision made from it and is given no personality.
Declines withhold their component's work/operands while preserving unrelated
memory, Life History and dialogue. Schema 3 migrates the genesis soul, retained
beliefs/drives and bounded numeric trait evidence once, with provenance for
missing birth evidence. See [Phase 2a/2b](development/phase2-developing-self.md) for
the contract and causal offline tests. The owner's letter, skills, uploads and the
research start are described under [Owner controls](#owner-controls).

Life History supplies factual context and numeric active commitments to the
frozen willingness decision. `LifeInfluence` remains a compatibility description
for existing diagnostic, memory-salience and independent-activity consumers; its
old first-match strategy tie-break is no longer a conversational choice owner.
When `PipelineFeatures.life_history_context` is disabled, retrieval and prompt
injection are disabled together. Broader experience-grounded consequence learning
and retirement of remaining legacy diagnostics are later-phase work.

## Self-Evolution Model

The Life History store and `DevelopingSelf` (`runtime/developing_self.py`) hold
the character's evolving record. Code entry points: `runtime/life_history.py`,
`runtime/developing_self.py`, `core/dual_process/tool_loop.py`, `core/self_intent.py`.

**The owner's letter (formerly the constitution).** A single-row `identity_state`
table holds the owner's letter (≤2000 chars). Saving a changed letter offers it to the
character like a document; if it decides to read it, it is digested as an experience
(`owner_letter`) and the character's own view (`stance`) is recorded. Only a letter that
was read reaches the prompt (`## A letter from the owner`, with that stance and no
instruction). The letter is something the character read, not a hidden instruction:
whether it speaks of or quotes the letter is governed by its openness choice. Endpoints:
`GET/PUT /admin/identity/constitution`. UI: textarea + Save Letter on the Life page.

**Metabolism tick.** A `metabolism_state` row tracks `last_decay_at`. On
each session start (and via the Testing endpoint
`POST /admin/testing/metabolism/tick`), the runtime calls `wall_clock_decay`,
rate-limited to ≥1 day elapsed. When it fires, it decays drive deviations from
learned baselines with a 30-day half-life; consolidated self development does
not reset to birth, and stored legacy `beliefs` and `theme_signatures` rows are
left untouched as history.

**Legacy open-questions history.** Existing rows in `open_questions` remain in
SQLite so the owner's Life History page can still show them, read-only
(`GET /admin/life/open-questions`). Closing one is a Testing action
(`POST /admin/testing/open-questions/{id}/abandon`,
`POST /admin/testing/open-questions/{id}/resolve`), recorded in the Study log. The normal app no longer emits scripted open questions, enforces no
daily question quota, and never feeds `open_questions` into prompts, proposals,
or decisions. What the character believes and wants to ask comes solely from
`DevelopingSelf` (opinions with reasons, interests with ongoing questions).

**Tool appraisal and running plans.** Tool outcomes (`core/tool_appraisal.py`,
`core/tool_memory.py`) record no scripted self-labels and never read tool error
text for English words; mood effects and blocked unresolved items come solely
from structured receipt outcomes and refusal metadata. A running multi-step plan
(`core/task_planning.py`) stops at any failed step without running later steps.

Bounded research experiments separately use `evals/study_budget.py` for durable
study-wide request, tool, token-reservation, declared-price, and elapsed-time limits.

**Trigger-time skill retrieval.** Skills with an `applies_when` frontmatter
field only load when chat-message hint tokens intersect the trigger tokens.
Skills without `applies_when` keep their always-on behavior for backward
compatibility but the audit emits a warning. Code entry point:
`runtime/skills.enabled_skill_context(context_hint=...)`.

**Skills are offered, not installed.** Like the owner's letter, enabling a skill
creates an offer (`document_offers`, `kind="skill"`) and asks the character through
`pipeline/offers.py` (`POST /admin/skills/{id}/enable`, or `POST /admin/skills/{id}/offer`
/ `POST /admin/life/offers/{id}/offer` to offer again, sharing one validation check that
the skill exists, is enabled, and matches its hash on disk). Only enabled skills whose
current `SKILL.md` text the character has read enter the reply prompt
(`## Skills you have read`, never under `## Durable Character State` outside research
mode), together with the stance it formed when reading them; failed or downgraded offer
reads write no experience row, snapshots and reader context filter out undigested
experiences and inactive skill offers without deleting stored rows, and pending skill
reads are cancelled at once if the skill is disabled, deleted, or edited. Declined,
unread, edited, or pre-existing skills stay out, and disabling removes a skill at once.
Research mode keeps its prior enabled-skill prompt behavior (`## Enabled Skills` and
`- Skill:` in the character vector).
After delivery one optional call records which skills actually in the prompt the reply
drew on (`pipeline/skill_use.py`, in the turn record as `skills`). The old
skill-to-identity migration (`operator_directive`) is gone.

**Scope.** Birth and the developing self are persisted. Setup edits do not overwrite them. The owner's
letter, skills and uploaded documents reach the character as offers it decides
about ([Owner controls](#owner-controls)); none writes to its beliefs directly.

## Debug Presentation Surfaces

`runtime.debug.relationship_view` builds a stable, presentation-only JSON
summary from `DebugState`: current strategy, strategy trace reason, six
modulator values and known deltas, trust, relationship loops/events,
LifeInfluence pressures/effects, and memory-use counts. It does not query
stores, call an LLM, mutate state, or make cognitive decisions.

`runtime.debug.persona_view` sits above that relationship view as the unified
user-facing observability shape. It translates the six modulators into
plain-language emotion labels, adds perception/appraisal, relationship,
Life History, memory, skills, tools, and deterministic explanation summaries,
and keeps the same presentation-only boundary.

Chat responses (`/chat`, `/ws`, `/v1/chat`) and the chat page carry the reply
only: no debug record, no "Why this response?", no mood. The owner reads the
turn record from the study log (below) and from the Settings observability
page. These surfaces are observability/UI only; the pipeline remains the owner
of appraisal, memory retrieval, strategy selection, and LifeInfluence.

### Study log

Each turn's record (input, perception, reading, frozen `TurnDecision`, delivery,
reviews, telemetry) is written to `<data_dir>/shared/study_log.db`
(`core/memory/study_log.py`), not to relationship memory, together with a
no-noise counterfactual of the decision (`core/study_record.py`) and the
character's private thought about the moment (`core/thought.py`): an optional
model call with its own allowance and output limit
(`llm_thought_max_output_tokens`), made after the decision is committed and
before anything is said, whose text is stored in this log and nowhere else. The pipeline
only writes it; nothing that builds a prompt reads it. The owner reads it on
the Study page (`/settings#study`) through `/study/*`, behind `owner_token`.
See [study log](development/study-log.md).

The `/settings#observability` page uses the same `persona_view` shape through
`/admin/persona/state`, but it reads the shared runtime session manager instead
of any one chat channel. It lists active Web, Telegram, console, or future
channel sessions and renders the selected session's emotion, perception,
relationship, Life, memory, skills, tools, and explanation state. The endpoint
does not create sessions, call the pipeline, or mutate cognition. Legacy
`/persona` and `/dashboard` browser routes redirect into this page.

Telegram exposes the same boundary through non-mutating introspection commands:
`/state`, `/why`, `/memory`, `/loops`, `/repair`, and `/persona`, answered only
in the owner's private chat (`owner_chat_id`). They inspect the active session's
last debug state only; they do not create sessions, call the pipeline, write
memory, or change emotional state.

## LLM Boundary

Provider-neutral interface with runtime backend keys `provider`
(hosted OpenAI-compatible gateways), `openai_compatible` (local/remote
OpenAI-shape endpoints such as Ollama, LM Studio, vLLM), and `codex` (local
Codex CLI through `codex exec` in read-only ephemeral mode), plus legacy `minimax`
and `auto` (`openai_compatible` when URL and model are configured). Ollama uses
`openai_compatible`; it is not a configuration key. `provider` and `openai_compatible`
send the images of a message as `image_url` parts after its text, and a request without images is
the same as before; the others take no images. Conversation and research
runtimes require a real model. The checkout evaluation harness has a separate
eval-only `mock` backend, used by the checked-in structural reports below. The LLM
receives a rendered prompt containing current cognitive context. It does
not own persistence, tool policy, auth policy, or session lifecycle.
Important state stays inspectable outside prompt text.

A request can be broken off while it waits for its answer (`core/abortable_http.py`):
background learning uses this to give way to a message, and its connection is
closed so that the model server can stop working on it. `codex` runs a call to its end.

## Auth And Tool Safety

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/auth-tool-safety-boundary-dark.svg">
  <img src="diagrams/auth-tool-safety-boundary-light.svg" alt="Independent HTTP authentication and tool-availability gates, with native and regex selection sharing one policy executor." width="100%">
</picture>

Independent authentication and tool controls:

| Setting | Controls |
|---|---|
| `api_key` | optional HTTP bearer auth for chat routes (`/chat`, `/v1/chat`, `/ws`, `/session/history`, `/chat/inbox*`) |
| `owner_token` | required bearer token for Study, Settings, `/admin/*`, `/debug`, `/config`, session end, the standalone debug port, evaluation and internal `/v1/*` routes |
| `tools_enabled` | external tool registration (on by default; internal skill-registry tools remain available when explicitly set to false) |
| `tools_workspace` | filesystem sandbox root for file tools |
| `shell_tool_enabled` | second explicit opt-in for shell execution |

Turning on tools does not turn on chat auth, and setting auth does not turn
on tools. Production deployments should keep `owner_token` private, set `api_key`
before exposing chat beyond localhost, and leave external tools disabled unless
needed. Internal skill tools can change the registry; disabling external tools
does not make the runtime read-only. The `/settings` HTML shell is public; its
administrative data and mutation endpoints always enforce `owner_token` (except
the setup-wizard routes before first-run setup is completed).

Public surfaces include the `/` and `/settings` HTML shells, `/chat/status`
(name, readiness, and whether setup is needed — nothing else), `/v1/health`, and
`/v1/ready`. Missing or invalid bearer tokens receive HTTP 401 on protected HTTP
routes; WebSocket authentication failures close the connection with code 1008.
Chat routes are open when `api_key` is empty; owner routes are never open when
`owner_token` is empty and never fall back to `api_key`. A valid token still
leaves each endpoint's own checks in force.

Built-in read-only tools cover hostname, OS/kernel facts, disk usage,
installed package inventory, filesystem reads inside the configured workspace,
web search/fetch, browser state, and calendar reads. Web search is a
best-effort DuckDuckGo HTML provider that returns titles, resolved URLs, and
snippets when available; fetched/readable page text is passed into the
generator as bounded tool context. The shell tool is a separate high-risk
opt-in and runs through the local shell, so pipes and other normal shell syntax
work when the operator deliberately enables it.

Which tool a request asks for is reported by the reading of the message
([request routing](development/request-routing.md)). The reader is offered every
registered capability with a one-line purpose and its argument names. A task
whose named capability has every required operand as an exact part of what the
person wrote is a committed operation and runs without any model choosing a
tool. A task that names a capability but leaves operands open goes to model tool
selection: when external tools are enabled and an OpenAI-compatible endpoint is
configured (`llm_base_url` + `llm_model`), a `NativeToolCallRunner`
(`openrook_tools/native_orchestrator.py`) is attached, and the model sees the
registered tool schemas and picks. With no runner attached (the Codex CLI
backend) such a task runs nothing, and the reply is told so. There is no keyword
rule table and no heuristic fallback: when the model selects no tool, none runs.
Every path uses the same executor and policy boundary; none bypasses the
external-tools switch, workspace policy, or shell opt-in.

Every selected tool must be registered and pass its execution policy.
Filesystem paths outside `tools_workspace` are refused; network tools retain
their own policies. Shell execution additionally follows its configured
allowlist and shell policy. Tracked starter settings are `api_key=''`,
`cors_origins=[]`, `tools_enabled=true`, `tools_workspace=''`, and
`shell_tool_enabled=false`.

## Skills

Imported Agent Skills live under `data/skills` with a JSON registry. Code
entry point: `runtime/skills.py`.

The admin console imports uploaded `SKILL.md`/Markdown files, zipped skill
folders, server-side skill folders, or pasted `SKILL.md`, audits them for
metadata, tool hints, scripts, risk flags, and unsupported platform features,
then keeps them disabled until an operator enables them. Enabling a skill offers
it to the character through `pipeline/offers.py`; only enabled skills whose
current `SKILL.md` text the character chose to read (and a model digested) enter
the reply prompt under `## Skills you have read` with the character's recorded
stance (bounded name, description, instructions, stance, tool hints, and risk
flags; research mode keeps its prior `## Enabled Skills` behavior). The Skills
page shows each skill's read-only offer state and stance, with an "Offer" /
"Offer again" control that uses the same willingness decision and never forces a
read. Scripts and resources are not executed by the skills module. Any real
action still has to pass through normal tool policy, auth, workspace, and shell
gates.

## Admin And Setup Surface

The web UI includes a first-run setup wizard, a quick settings drawer,
and a full-screen `/admin` operator console linked from the chat header.
Both the browser wizard and terminal setup (`openrook-setup`) can draft a starting
personality (including `self_preservation`, `spontaneity`, drives, starting interests
and starting opinions) from a description via `POST /admin/soul/draft` and let the
owner edit, delete or add entries before creating the character.
All three surfaces use the same `RuntimeConfig` and runtime factories as
the rest of the app. Operational instructions live in
[DEPLOYMENT_AND_ADMIN.md](DEPLOYMENT_AND_ADMIN.md).

## Evaluation And Ablation Harness

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/evaluation-ablation-harness-dark.svg">
  <img src="diagrams/evaluation-ablation-harness-light.svg" alt="Structural evaluation flows from fresh scenario pipelines through provenance and outcome labels to variant and summary reports." width="100%">
</picture>

The harness runs scripted behavioral scenarios against `CognitivePipeline`,
with individual feature removals or a combined structural control, and records
provenance on every run. All four checked-in structural summaries below used the
**eval-only mock LLM backend** (`backend_type="mock"`, git `3d3f869c`, 2026-05-16);
they are not live-model results. Evidence discussion is in
[OVERVIEW.md §4–6](OVERVIEW.md#4-evaluation).

Entry point: `python3 -m evals.ablation`. Pre-registered hypothesis table lives
in `evals/ablation_hypotheses.py`; provenance fingerprints follow
`FINGERPRINT_FILES` in `evals/provenance.py`.

Each scenario receives a fresh pipeline. `InstrumentedBackend` records model
calls and latency while scripted turns test strategy, state, and memory.
Provenance includes git SHA, branch, dirty-worktree flag, backend/model
identity, and SHA-256 fingerprints. Per-variant JSON records turns, assertions,
latency, and model calls; `summary.json` merges results with the registered
predictions. Outcomes are labeled `expected_failure`, `unexpected_failure`,
`no_effect`, or `newly_passing`. Token, cost, and retry fields stay `null` when
the client did not extract them.

Current structural evidence artifacts include:

| Artifact | Scenario tag | Structural claim |
|---|---|---|
| `reports/ablation/summary.json` | `phase11` | relationship memory remains load-bearing for the original cross-turn suite |
| `reports/ablation/relationship_phase12_summary.json` | `phase12_relationship` | expanded open-loop, repair, recurrence, commitment, and old-rupture retrieval coverage |
| `reports/ablation/life_history_summary.json` | `phase13_life` | Life History context and `LifeInfluence` produce bounded, inspectable policy effects |
| `reports/ablation/semantic_memory_summary.json` | `semantic_memory` | semantic preferences, decisions, isolation, ranking, and disabled-memory failures are covered structurally |

These artifacts validate deterministic internal behavior. They do not
constitute a blinded human-likeness or user-experience study.
The recorded `baseline_prompt_only` variant switches off all five feature
toggles listed in that historical report: relationship memory, inner dialogue,
defense, semantic memory, and Life History context. Inner dialogue and defense
no longer exist; their two flags are still accepted so stored manifests load, and
change nothing. The emotional engine still
runs. This historical all-features-off structural control is not an independent
prompt-only agent comparison. The current variant also leaves the later
`self_intent` toggle enabled, so its name does not mean every current
`PipelineFeatures` field is disabled.
Focused longitudinal regression tests additionally cover warm-start rupture
and repair, recurring tension, explicit commitment resolution, LifeInfluence
relationship tie-breaks, and preference plus relationship-loop retrieval.

The public-API `openrook_tools.roleplay_eval` harness separately retains its
23 existing scenarios and adds eight category-K independence cases (31 cases,
424 turns total). Identical births receive distinct histories and no-learning
controls; repeated common probes, personality contrasts, interruptions/restart,
opinion pressure/counterevidence and benign requests supply structural opportunities.
Its blinded judge emits seven independence criteria apart from the eight floor
criteria. `summary.independence` reports spontaneous versus elicited initiative,
selection/expression/delivery, owned topic resumption, preference declines,
opinion persistence/revision, handbacks and matched consistency/divergence.
Structural absence permits `not_applicable`; missing evidence stays unknown.
Identifiers alone do not count as divergence. Independence measures set no
behavioral quotas and do not change floor status. See
[role-play evaluation](development/roleplay-eval.md).
Phase 2c counts runtime selections separately from substantive retained subjects,
uses 1-based planned-turn IDs, and scopes the judge's concrete schema to requested
criteria. Valid floor assessments survive exhausted independence-schema repair;
independence coverage stays unknown. Confirmed unavailable turns retain raw
metrics for inspection but cannot establish trajectory/contrast verdicts or
personality aggregates. The run-18 analysis is in
[developing self](development/phase2-developing-self.md#phase-2c-live-follow-up).

## Historical Phase 11 Component Claim Map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/component-claim-map-dark.svg">
  <img src="diagrams/component-claim-map-light.svg" alt="Historical Phase 11 component evidence matrix distinguishes suite effects, negative controls, untested claims, and tested mechanics." width="100%">
</picture>

The diagram summarizes the historical Phase 11 structural suite and its mock
backend (2026-05-16, git `3d3f869c`). It is not a current map of all research evidence. See
[OVERVIEW.md §5](OVERVIEW.md#5-what-the-evidence-supports) for the later
retained-choice and grounded-appraisal results and their limits.

Removing relationship memory breaks the two open-loop scenarios: four of six
pass, with no unexpected failures. Semantic memory is a negative control because
this suite does not exercise semantic retrieval. Removing inner dialogue or
defense also leaves all six passing: dialogue does not move the strategy
selector, and defense shapes wording that these assertions do not grade.
The unified person/topic/self `ProfileStore` is an architectural claim.
Numeric decay, spikes, energy, and context shifts have unit and integration
coverage; those tests establish mechanics, not experienced emotion.

## Maintenance Matrix

Keep this doc current. When you change architecture-sensitive code,
update the marked pieces in the same PR:

| Code change | Update |
|---|---|
| Pipeline stage order | single-turn flow diagram (`openrook_tools/build_diagrams.py::build_single_turn_flow`), this doc's Single-Turn section |
| Storage/table changes | memory model diagram, this doc's Memory section, [PRIVACY.md](../PRIVACY.md) |
| HTTP route / auth changes | auth-tool diagram, this doc's Auth section, [SECURITY.md](../SECURITY.md) |
| New admin behavior | [DEPLOYMENT_AND_ADMIN.md](DEPLOYMENT_AND_ADMIN.md) |
| New eval variant | evaluation diagram, this doc's Evaluation section, `evals/ablation_hypotheses.py` before running |
| Component evidence status change | component claim map diagram, [OVERVIEW.md §5](OVERVIEW.md#5-what-the-evidence-supports) |

Diagrams regenerate with `python3 openrook_tools/render_diagram_pngs.py` after
editing `openrook_tools/build_diagrams.py`. See
[CONTRIBUTING.md](../CONTRIBUTING.md) for rendering dependencies and fonts.

## Owner controls

The owner differs from other people only by owning settings and tool permissions. What the owner
writes or uploads reaches the character as experience it may take or leave. Detail:
[owner controls](development/phase7-owner-controls.md).

- **A character is authored once.** `runtime/character_archive.py` archives a whole character
  (`shared/`, `self/`, every person's folder, and the character's own `<workspace>/own` folder;
  the owner's `archives`, `backups`, rest of `workspace`, `skills` and `admin_state.json` stay in place)
  under `<data_dir>/archives/<id>/` and restores one by copying (older archives without `workspace_own`
  still restore). `interface/routes_character.py` serves the owner-only `/admin/character` routes
  (`replace` needs the confirmation `REPLACE`, a restore `RESTORE`); `interface/character_gate.py` holds
  every request but the page shells and health while files move. Settings shows the living character
  read-only (born as, and now). "Create a new character" (and reopening the wizard from the chat drawer
  once a character has lived) opens setup with a warning that it replaces the current one, which is archived
  first. `POST /admin/soul` and changing `data_dir` or `soul_path` via `POST /config` / `POST /admin/config`
  refuse with 409 once the character has lived. `openrook-genesis-reset` and terminal setup go through the
  same warning and archive path; nothing deletes character records without archiving first.
- **Testing area.** Settings > Testing holds End session, Reset session, Memory wipe, Open questions
  (Resolve / Abandon) and the manual Metabolism decay tick, and names the mood of each conversation in its
  list. The chat bar has none of them; Life History shows open questions read-only. Memory wipe
  (`POST /admin/users/delete` and `DELETE /v1/users/{platform}/{user_id}`, one shared implementation)
  evicts sessions without digesting first and deletes the person's folder, sessions, study-log entries,
  pending episodes and own-life records (without undoing earlier digested development). Testing actions
  that reach inside the character are recorded in the owner's Study log (`kind="testing"`). All of them need the
  owner token; Telegram `/new` and `/reset` are owner-only. An idle session is digested before it is evicted.
- **The letter.** The owner's constitution is a letter (`identity_state`). A changed letter is an offer of kind
  `letter`; the character decides in its own scope (`pipeline/offers.py`, one request component priced by
  `core.willingness.decide`) whether to read it, forms its own view (`stance`) and may disagree. The prompt shows
  only a letter it has read, with that stance, and no sentence tells it to follow the letter.
- **Skills are offered.** Enabling a skill offers it through the same `document_offers` / `pipeline/offers.py`
  machinery (`kind="skill"`, `source_type="offered_skill"`). Only enabled skills whose current `SKILL.md` text the
  character read enter the reply prompt (`## Skills you have read`) with its stance; declined, unread, edited, or
  pre-existing enabled skills stay out, and disabling removes them at once. Which skills in the prompt a reply drew
  on is recorded in the turn record (`skills`). The Skills page shows each skill's state and stance read-only. No
  source gets a privileged weight.
- **Uploads are offered.** The three upload routes keep the document (`document_offers`) and ask the character; a
  declined one stays and can be offered again. Nothing is written to its beliefs from the owner's material; only
  grounded `self_updates` of a digest can change it.
- **Research** starts from the setup personality (`research_birth_policy: configured`); `uncommitted` is a blank
  start chosen on purpose (stored protocols and baselines that state no start run it), and a run keeps the start recorded in its manifest.
- **Study log and the owner token.** `owner_token` is required for the entire owner area (generated at setup or on first start for an already-set-up install); the chat token is always refused there. See [Study log](#study-log).

## Its own life

Between conversations the character wakes at the owner's interval and decides for itself among nothing, reflecting,
looking back, a pursuit, a plan and a message to someone (see the single-turn section and [its own life](development/phase5-own-life.md)). The
runtime decides only when it may wake and how many model calls it may spend: `life_enabled`,
`life_wake_interval_seconds`, `life_calls_per_hour` and `life_actions_per_wake`. Chance moves an option only as
far as that option offers something, and talk for its own sake waits on the time since they last spoke
([Round N](development/round-n-pacing.md)). The mood is one per
character, and where it rests follows from the character's settings ([Round M](development/round-m-mood.md)). The old idle, density and recovery thresholds are gone; configuration files that name them still load.
