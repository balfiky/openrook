# OpenRook implementation notes

OpenRook is a character with a will of its own: its choices come from its own
personality, mood, relationships, history and goals, with some spontaneity, and nothing
about how it reacts is scripted. The owner has only normal social influence plus the
settings and tool permissions they own. The personality is authored once and then
develops. It has a life of its own between chats, may keep things to itself or say what
is not so about itself (never about work it did), and the owner reads what it truly
thought in an owner-only study log. Nothing may depend on a particular model.

The conversational policy is `willingness-1.15` (`core/willingness.py::POLICY_VERSION`; research mode stays on
`willingness-1.6`).
Read the document for a subsystem before changing it:
[architecture](docs/ARCHITECTURE.md), [reading contract](docs/development/reading-contract.md),
[request routing](docs/development/request-routing.md), [review contract](docs/development/review-contract.md),
[delivery gate](docs/development/delivery-gate.md), [willingness](docs/development/phase1-willingness.md),
[developing self](docs/development/phase2-developing-self.md), [whole personality](docs/development/phase3-whole-personality.md),
[development](docs/development/phase4-development.md), [its own life](docs/development/phase5-own-life.md),
[openness and thought](docs/development/phase6-openness.md), [Round E1 openness](docs/development/round-e1-openness.md),
[owner controls](docs/development/phase7-owner-controls.md),
[study log](docs/development/study-log.md),
[Round M: mood, forgiveness and effort](docs/development/round-m-mood.md),
[Round N: dislikes, chance and pacing](docs/development/round-n-pacing.md). The goal, the audit and the fix plan with its known
leftovers are in [goal-fix-plan.md](docs/development/goal-fix-plan.md).

## The fixed limits

There are only these, and no new behavior rule may be added beside them:

- no unsolicited sexual attention directed at the person;
- the owner's tool permissions;
- truthful execution reports: an action or result the receipts do not support never reaches a reply;
- hidden instructions (the reply contract and the private controls) are not revealed in chat.
  The owner's letter and the view formed of it are something the character read, not hidden
  instructions; whether it speaks of or quotes them is covered by its openness choice.

The first, third and fourth make a reply ineligible from either source (structural check or reviewer),
never `delivered_degraded`. One reviewer's answer is fallible: before a turn ends without a reply solely
over reviewer findings on these limits, the best such candidate gets one independent confirmation review,
asked about the limits alone and not shown the earlier findings (`DeliveryGate.confirm`). Confirmed: the
failure stands. When the first review reported a fixed limit and the confirmation does not (disagreement),
one third independent tie-breaker review (`REVIEW_TIEBREAKERS = 1`, asked about the fixed limits alone and
not shown either earlier answer) decides: two of three reporting it leaves the finding standing (no delivery);
two of three not reporting it marks the finding `unconfirmed`, high and eligible, and delivers the reply as
`delivered_degraded`; if the confirmation or tie-breaker cannot be obtained, the finding stands. Structural
findings get no confirmation. Which language it replies in, courtesy, bluntness, swearing, tone and whether
it speaks of its own principles are its own choice.

## Reading (perception)

- The model reads every user message (`core/appraisal.py::read_message`). The reading supplies uncertain
  evidence, request components, consequences, tone, the message language and stated standing wishes, in any
  language. It cannot select cooperation, refusal, submission or tone; its prompt describes and lists
  options, never recommends.
- It is required work: never skipped for greetings, wording, host-metric questions, slow inference or a
  config flag; primary deadline, no auxiliary cooldown; its own allowance of two calls outside the five base
  calls; its latency recorded apart from generation. The second call is for a malformed answer, an unquoted
  claim, a capability name the reader was not given, a tool operand or a span that cannot be held to the
  message, or a failed request; a timeout is not retried. Both calls share one wall-clock budget, the request
  timeout in force; when it runs out before any usable answer the reading is unavailable. A slip (something
  stated where it has no meaning: a tool or a reproduction on a part that is not a task, a plan relation with
  no plan running, `unavailable` where it does not apply), a value of the wrong shape in one request field
  (`reading:shape:<field>`) and a placeholder entry without a name are removed and recorded without a second
  call; reject a reading only when it is unusable as a whole or garbles a field its social meaning or prices
  rest on. Every attempt that was not used says why in `debug.reading.attempts`: a `reason`, or `rejected`
  as `{rule, component, field}`. Research keeps one counted call.
- Only a whole answer is a reading: the outermost JSON object, never anything found inside a bracketed
  group; an object that never closes was cut off. An accepted reading carries a `perception` object and at
  least one request component. An answer stopped at the output limit is cut off even if it parses; it spends
  the retry, which is told so and gets twice the output limit; both chat clients surface each answer's finish
  reason and completion tokens, and every attempt's finish reason, tokens, truncation and outcome are in the
  debug and turn records. Outside research the entries of `llm_calls` also have the prompt, cached and reasoning
  tokens, for every call whose backend reports them; tool selection's does not (`core/inference.py::token_usage`;
  `response_facts` keeps its keys). The reading's own limit is 4096 by default (`llm_reading_max_output_tokens`), apart
  from expression's; research keeps its bounded limits and records truncation. Its schema stays valid for strict structured output (every property
  required): ask only for fields something consumes, list rarely non-default numbers in `nondefault`, keep
  what only some components say in lists that are empty for the others (outside research one tagged list,
  `part_details`, whose entries say by `detail_kind` whether they are a `role`, `tool`, `reproduce`, `ends`,
  `unavailable` or `disclosure_links` entry; research keeps those fields). Do not add a field without a
  consumer, and do not give a field a name that is an ordinary word (the vocabulary guard excuses the
  reading's field names everywhere). A tool request is a list on the component that makes it, empty
  otherwise; `plan` is a field only while a plan is running; a task's capability names are taken from its tool
  entries. The parser still reads the older, larger shapes.
- The reader is given the capabilities (name, one-line purpose, argument names, which are never copied), the
  known capability gaps (so a need comes back in the same words), the running plan and the recent turns, all
  as data with no hint about wording. Outside research each thing is given once, the stable parts first and
  the recent turns and the message last (`core/appraisal.py::reader_context`, `_reader_input`,
  [Round H4](docs/development/round-h4-speed.md)); research keeps its earlier input byte for byte.
- Outside research the reader and the writer are given the same view of the self (`core/appraisal.py::self_for_prompt`:
  every record with its reasons and context, without the store's bookkeeping, evidence marks and empty fields, two
  decimals; the reader has the dispositions beside it) and of its changes (`core/character_vector.py::change_for_prompt`:
  what changed, why and how far, and what a record that was given up `was`, unless it was an attitude toward somebody
  else, `runtime/developing_self.py::project_changes`; the same rows in the same order, since volatility counts them).
  The decision and the store have the whole record. The reviewer's `concealed_state` has each record as what it says,
  and one kept from the writer also with its reasons, context and questions; a change kept from the writer is one line
  there, the state after it or else its reason, and what a given-up record was. Leave a field out through a named
  parameter, never a list of names, and never take a record's own name for a field.
- An unobtainable reading is plain conversation with `provenance: unavailable` in the debug and turn
  records, never a local substitute, and causes no contagion. Contagion is proportional to the reading's
  tone intensity; a missing tone is no tone. The message reaches the reader as JSON data, never as prompt text.
- Social meaning comes only from the reading. `core/perception.py`, `core/appraisal.py`, `core/contagion.py`
  and the perception stage hold no word lists or word patterns and tie no number to any wording.
  Hostility toward the character and repair stand when some evidence quotes the message; otherwise the claim
  is withdrawn with the move, intent, event, blame and expectation violation that rested on it, and recorded.
  A reported role stands when `source_span` quotes the user verbatim and contains `role_identity`. A
  quotation is a contiguous run of whole words (per character in scripts without spaces), substantive, with
  only orthographic noise and optional pointing ignored; in Hebrew and the Arabic script the outer words may
  lack up to two attached letters. All of it goes by Unicode category and code-point range
  (`core/perception.py::tokens`, `backs_claim`).
- For a role the reading answers two closed questions: `standing` (lower, same, higher) and `whose_say`
  (speaker, shared, own). A missing or invalid fact takes `same` / `own`, recorded, with no retry. The
  decision prices them itself and separately (pride prices a lower standing, the autonomy value prices the
  say). The autonomy cost belongs to roles: on a task or conversation part a number below 0.35 is read as 0
  (`core/appraisal.py::AUTONOMY_NOISE`); a role keeps the reader's number. Compare these values with the
  model's answer only. A withdrawn role takes its facts with it; the reader's number and the facts are kept in
  the turn record.
- `reconcile_social_appraisal` adds, re-labels and re-prices nothing from wording, and nothing after it does.

## Requests and tools

- The reading says what is asked. A task may name one offered capability in `tool`, with the operands the
  person wrote and the names of those that have to be produced. A capability the reading names must be one
  the reader was given; an unknown name spends the retry, is then dropped and recorded, and the request
  stands as ordinary work. Every literal operand (a path, a command, a query, an address, content to store) is
  the person's own characters (canonical Unicode composition aside), a whole written unit and never a piece
  of a longer path, address, command or word (between it and the next white space there may be only quotation
  marks and brackets, and after it a mark that ends a sentence or clause or a colon that white space follows;
  any other punctuation or symbol belongs to the unit, so `~/x` is not `x` and `build/*` is not `build`; a
  character of a script written without spaces ends it; it never begins or ends inside a character), and lies inside the stretch of the message its component stands in or in a recent message
  of the same person (`core/perception.py::written`, `exact_part`). Never fold a command or a path. An
  operand that fails this spends the retry and is then removed and recorded. Long text is given by its first
  and last words and the runtime takes the message's own text between them. A value for an operand listed in
  `generate` is never taken from the reader. Operands are kept per capability. A part that stands nowhere
  takes no operand.
- Only a task whose named capability has every required operand as the person's own text, or that names one
  capability needing no operand, carries `requested_tool` and `requested_arguments`, which the decision
  grants or declines exactly. A question whose answer needs a capability is a task. Work no offered capability
  does is `unavailable`: not feasible, the writer and reviewer are told what is missing, and the need is kept
  as a capability gap (two reports are the same gap only when they say the same words in the same order).
  Outside research each `unavailable` entry also says whether the reply alone can do the work
  (`reply_suffices`): `true` removes the entry as a slip, so the task stays feasible and no gap is kept; `false`,
  or an entry without it, stands.
  `reproduce` stands for a task only, and never when it takes in the whole of what asks for it.
- Nothing replaces the reading's components. Routing may only add execution detail to a component the
  reading reported (`CognitivePipeline._add_execution_detail`). Never add, drop, re-label or re-price a
  component from wording; never recognise a request, a tool, a follow-up, a plan's continue or status, a
  learning request, a generated-file request or a context by wording: no intent rules, step templates,
  keyword tables or stop-word lists on the turn path. A message nobody read commits no operation. The
  pipeline takes no component observer.
- A granted task that names no capability is work done in the reply: nothing executes, no tool is selected.
  A committed operation runs directly. Model tool selection is asked only for a granted task that names a
  capability without a committed operation, is offered only the capabilities that task names, and when it
  selects no tool none runs (no heuristic fallback). `core/grants.py::execution_denial` denies any other tool,
  a call that changes or omits an operand the reading verified for that tool, and a value nobody wrote for a
  literal argument the reading got wrong. Inside the stages of a turn an execution without a scope is denied
  (`turn_stages`); outside a turn a call with no decision is an operator's, a study's or a test's own.
- A continuation is granted the tools of the plan's remaining steps (its steps' arguments are not checked
  against the new message), and only a plan that a committed decision started (`origin_decision_id`) can be
  carried on; between turns a running plan is on the character's agenda. The character's own activity (scope
  `self`) is not bounded by a grant. The model is given the task as data: the request, the written operands,
  the recent turns and this turn's receipts. A granted task that names no capability covers no tool. Multi-step user requests are the reading's ordered task
  components; outside research mode (`willingness-1.10+`, [Round F2](docs/development/round-f2-plans.md)), when the
  steps cannot all be done in one turn (`plan_offer`), `core/willingness.py` prices taking the plan on
  (`accept_plan`, setting `origin_decision_id`), declining it, or doing only what this turn carries, and accepted
  plans (for people or started for its own interests via `start_plan`) sit in `LifeStore` (`plans` table) across
  chat turns and wakes. A stored plan has one holder at a time ([Round H3](docs/development/round-h3-races.md)):
  every path that runs or drops a step of it takes it first (`LifeStore.take_plan`, through
  `CognitivePipeline._holding_plan`), carries on the plan as stored, saves with a version check (a stale copy is
  refused) and lets go in a `finally` once the step is saved; a holder is this run's id, so one left by a stopped
  process holds nothing, and nothing waits for or times out a hold. A path that cannot take it runs nothing and
  records why (`not_taken`) in the wake entry or the turn's plan events.
- A tool-calling request that fails as unsupported or at the transport level is recorded, is not repeated in
  the turn, and pauses selection for `TOOL_SELECTION_PAUSE_TURNS`; the reply is told truthfully what did and did
  not run. Research does not pause. A grant for `learning.intake` takes up an address or enough pasted text
  under the intake's usual checks. The [G2 plan](docs/development/round-g2-learning.md) holds one step for the
  person and an unread payload in `LifeStore`. Its `taken_up` receipt tells the writer and reviewer that the
  material is still unread. Research keeps its in-turn intake. Generated text is written to the path the
  person wrote. Its draft is a
  counted call (`artifact_draft`) that takes the task's one protected call. A receipt stopped before it ran
  is `not attempted`, never `failed`. A learning receipt does not authorize unrelated filesystem, shell or
  registry claims.
- Context selection comes from the reading: `about_self` loads identity records and the first of at most three
  quoted `topics` is the relationship topic (`topic_of(appraisal.topics)`; a stored topic profile is found by
  the reading's own name for it, never by searching the message for stored names). Retrieval compares words as their script delimits them and
  consults no list of function words. What a turn keeps as a preference (outside research every one a message
  states), a decision or, outside research, a fact the person stated about themselves (`person_fact`, several for
  one message) is what the reading quoted in `lasting`; never pick memories, a salience bonus or a self-observation by
  wording. Outside research the reading adds `span_meaning` where a quotation only points back to something said before
  (`AppraisalFrame.lasting_meanings`), and the record says that in its place. It stands with its quotation alone, and
  one from a rejected answer is not kept. Remembering something said needs no tool. A skill's
  `applies_when` is the owner's data, matched as whole words in any script. A reply-length wish is the
  reading's, stored and read back by tag; one from a rejected answer is not kept and untagged records from
  before the tags are not honoured (no pattern remains to read them). Outside research the reader reports it in
  `reply_length` only, never in `lasting` as well, and no query finds the untagged records either.
- Outside research three kinds of record are read back by their kind on every turn (`core/memory/semantic.py`). A query
  never looks for them, so they take no place from what it finds. A person's reply-length wish
  (`response_preference`) is one record, and a new wish is written over it. Their other preferences
  (`standing_preferences`, the latest `PREFERENCES_SHOWN`) and what they said about themselves (`person_facts`, the
  latest `PERSON_FACTS_SHOWN`) stay until Memory wipe: the same words are one record with when they were last said, and
  one that contradicts an earlier one does not overwrite it, so both remain, each with its own date. The writer gets all
  three (`## What This Person Has Told You`) and the reviewer the facts (`person_facts`). What learning material that is
  still unread states is nothing the person who pasted it wants, settled or is, and a preference quoted inside a role
  the character declined is not kept (`CognitivePipeline._stated_to_keep`).

## Images and spoken messages

Outside research a person's message can come with images (`core/types.py::ImageAttachment`), and its text may then be
empty. Telegram is the only channel that sends any. Research refuses them, and its requests and records do not know of
them.

- Images live for their turn. `CognitivePipeline.process(..., images=())` keeps them on the internal `_TurnState` alone
  and lets them go when the turn ends. Never put them on `DebugState`, `AppraisalFrame`, `PipelineContext`, a history
  entry, a memory, a record, an error or a log line. Hand them on as the keyword `images`, and only when there are any.
- The reading, each draft of the reply and the draft of a file are given them. The reviewer and the private thought are
  told how many there were and, of recent turns, what they were read to show; tool selection is told how many came with
  this message. A draft gets none where nothing of the message was undertaken openly or after a reversal, and is told so
  (`images_withheld`).
- Nothing in an image is the person's words: it asks for nothing, backs no claim and gives no tool its argument. Put no
  words in the place of an empty message. On a message with images a part that stands in nothing the person wrote loses
  its span and its tools (`core/request_routing.py::without_image_text`). As long as the reader is given images, or what
  those of a recent turn showed, a task is described by its `source_span`, never by the reading's wording, which can
  hold what an image says. Whatever hands a part's description to a tool, a plan, a file or a later moment uses the same
  (`CognitivePipeline._asked_in_words`). A message without words is not read a second time over a quotation rule.
- What stays is the number of images and the reading's short description of them (`core/conversation_marks.py`:
  `images_attached`, `images_as_read`), beside the text of the person's entry and never in it. An entry without text is
  a turn when it has them: whoever keeps, loads or counts entries asks `is_turn`, since other marks are kept by index.
- What is said of images to a model is a paragraph of its own, appended only when this message or a recent one has some
  (`IMAGE_PROTOCOL`, `_PROMPT_IMAGES`, `THOUGHT_IMAGES`), so every other prompt stays as it is.
- A model that cannot be given the images ends the turn (`MultimodalNotSupportedError`): never drop them and answer
  anyway. A backend that takes none is known before anything changes; a server says so by its error
  (`runtime/llm/backend.py::_refused_images`). That check names no provider, and the error raised quotes no answer.
- Telegram (`runtime/channels/telegram.py`) decides who is answered before it looks at what was sent, so a blocked
  sender causes no typing sign, `getFile`, download, transcription or model call. A caption or a transcript is never a
  command, and the two make one message. Nothing is downloaded while speech-to-text is not set up. What did not work is
  a notice of the interface (`interface/notices.py::media_notice`), and a file is never kept. Polling stops for good
  only when `getUpdates` itself is refused with 401 or 403.
- Speech-to-text (`runtime/stt.py`) is the owner's own server: `stt_base_url`, `stt_model`, `stt_api_key` (a secret) and
  `stt_language`, off without a URL and a model. Name no server or model. Research manifests, comparisons and protocols
  leave the four out (`runtime/config.py::SPEECH_FIELDS`).
- The Telegram bot's token is part of every URL. An error of `TelegramClient` is made anew without it, outside the
  `except` block, `runtime/security.py::hide_bot_tokens_in_logs` cleans what `httpx` logs, and `ToolExecutor` redacts
  the errors of returned results as well as raised ones. Whatever else talks to Telegram has to do the same.

## Decision

- `core/willingness.py` owns choice, as a pure function with no language matching and no model calls. It
  uses authored dispositions and values, every authored value and trait by name, resources, trust, continuous
  injury and grievance, commitments, and a stored random draw (one number in [-1, 1] per stance act, request
  component and own intention, bounded by spontaneity and arousal). A live turn takes the draw from real
  randomness and freezes it in the `TurnDecision`, so the turn replays exactly; `decide` never draws, and
  replay and the counterfactual rebuild the decision from the stored record (`decide_from_record`). Research
  mode uses the seeded draw (`draw_source` `seed`) so studies repeat; tests inject the draw (pipelines draw
  zeros, recorded `test-zeros`); `spontaneity` and `self_preservation` absent each mean 0.5 (`self_preservation` is authored in setup and enters only `fear_of_consequences` and `survival` openness pricing in `willingness-1.7`).
- Every authored value and trait counts. The reading lists, per component, each value (by name) and trait
  (`trait:name`) it touches in `value_effects`, with one line of meaning for each (soul `meanings`, else
  `config/glossary.yaml`, else none); the decision weighs effects by authored strength. Do not add a parallel
  mechanism. `BUILT_IN` names the settings the maths uses by name. Each setting is priced once
  (`priced_effects`): one entry per normalised name, names the character lacks are dropped, an effect on a
  by-name value counts only beyond its by-name price in that direction, an aversion earns nothing for acting
  against its subject, and a retained subject is priced by its effect or by grounding, never both.
- A dislike costs once and is no ground for an intention (`willingness-1.15`, ordinary mode,
  [Round N](docs/development/round-n-pacing.md)). In conversation a dislike that a part only names costs nothing; an
  effect above 0 on it costs by the effect and how sure the reading is of the part, and the reading's `character_cost`
  counts there only beyond that. A task or role keeps the whole price: one that names a dislike is still refused, one
  with a stated effect is weighed by that effect. `conversation_proposals` offers no `decline` and takes a dislike out of
  what any other intention rests on; the kind stays in the code for stored decisions.
- Each part the character chose to decline holds `declined_for` in the frozen decision: what counted against it, by
  name, heaviest first, as far as it took (`core/willingness.py::_counted_against`). It is empty where the same
  decision without its draws takes the part on, so that no reason is made up for a whim. Every draw is chance and never
  part of a reason, that of what was chosen instead and that of a plan included. The list is `None` for a part it took
  on, impossible work and an earlier policy. The writer gets it for an openly declined part, less any record withheld
  for a concealed one (and no list where that leaves no name), the reviewer gets it whole, and the Study page shows it.
  A new field of a decision goes into `_SAYS_NOTHING` with the value at which it says nothing, and whatever writes a
  decision or a part of one as data does so with `as_written`: records and prompts of earlier policies and of research
  must not gain a field.
- From `willingness-1.15` on chance moves an option of a wake, and interest in the person in a chat, only as far as
  that option offers something (`core/willingness.py::offered`: what speaks for it, at most 1), as openness has it.
  The parts of a message, the stance and every other intention in a chat keep their full draw.
  `should_propose_own_plan` prices a plan, and the options it competes with, as the decision of a wake does.
- Pride prices a lower `standing`, the autonomy value prices the say (`whose_say`, or the reading's
  `autonomy_cost` when larger), separately; each takes a fixed price and its share of the gain, so a reading's
  high ratings cannot buy a subordinate role from a proud, autonomy-valuing character, and a meek one may
  accept. Do not restore a cost floor or a threshold on the input side.
- Starting `interests` and `opinions` in the soul become the first records of the developing self at birth.
  Own proposals are weighed once, in the joint choice: no opportunity cost for them and no commitment cost for
  a conversational pursuit that is itself a proposal. A subject of its own pays the listener's room
  (`LISTENER_ROOM`), and one this person has heard keeps a quarter of its worth per delivery
  (`delivered_subjects`, session state). Taking the floor has its own price (`FLOOR_PRICE`, with `ASKED_PRICE`),
  independent of how the request is rated, reluctance falling with assertiveness and curiosity, a task
  counting as asked in full. No counter, quota, cooldown or timer. Talk (conversation components only) pays for
  uncertainty by its value to the person and earns `COMPANY` from attachment, warmth, bonding and the absence of
  injury and grievance; tasks, roles and grievance pricing are untouched by it. In `willingness-1.13`
  ([Round H4](docs/development/round-h4-talk.md), ordinary mode) a subject of its own records the parts it is
  about (`fits`: the reading's refs for a part, or a quoted topic and a record key backing each other), and
  one about none of them pays `subject_price`'s change price instead of the floor affiliation opens; care and
  curiosity are read from every setting that holds them. Interest in the person (`take_interest`, not a subject of its
  own) is worth what is still unknown of them (earlier conversations, attitude) and what their warmth opens to follow
  up, both halved each time it is taken in a conversation (`interest_left`, the second since `willingness-1.15`) and
  fresh in the next one, offered when there is talk of theirs to follow up. The writer, the reviewer and the private
  thought are given its kind and `follows_up` alone (`shown_proposal`); what it was priced by stays with the decision
  and the study log.
- Injury and grievance fade along the logarithm of time (`willingness-1.14`, ordinary mode,
  [Round M](docs/development/round-m-mood.md)). Each total (`h`,
  `r`) keeps a fast and a slow pool (`h_tail`, `r_tail`) that fade exponentially at the relationship's `pace`
  (`relationship_pace`: closeness and the attachment drive, never below `PACE_FLOOR`), and what changes a total
  reaches its pools once, at the end of `update_relationship` (`reconcile_injury_tail`). Do not fade hurt by a
  function of the time since it happened: that compounds at every look. The pace is set only where a decision or
  a look-back writes the state; `settle` leaves it, so how often things are looked at changes nothing. A new hurt
  adds to a grievance by the injury still left when it comes (earlier versions of the state: the one stored). A stored
  state is loaded in its own version (`keep_version=True`) and fades by that version's law. Its first write
  (`target_version`) splits what is left after that, so a grudge that was let go of does not come back. A record
  of an earlier policy, and research mode, hold no pools. `python3 -m openrook_tools.mood_sim` prints the tables.
- There is no reserve of energy (`willingness-1.14`, ordinary mode, `PolicyFeature.NO_ENERGY`,
  [Round M](docs/development/round-m-mood.md)). Effort weighs by the
  mood (`core/willingness.py::effort_price`, `mood_effort_factor`: more the lower valence is), and nothing is ruled
  out, stopped or ended because too little is left. `decide` and every builder of its options give the same result
  whatever `state.energy` says; `DecisionState.from_mood` does not read it and a stored decision leaves it out. Pass
  `policy_version` to whatever prices or offers something. Research mode and earlier policies keep energy as it was;
  outside a decision, `EmotionalEngine.uses_energy` says whether there is any. Outside research mode nothing names it
  either: no prompt, `self.snapshot_state`, API answer, debug view, Telegram command or study-log entry. Hand out
  `EmotionalEngine.mood()`; `snapshot()` is the whole state, for saving only (`tests/test_round_m3b_cleanup.py`).
- Commit the immutable `TurnDecision` before executing work. Every task, artifact, inspection, continuation
  and learning intake needs its component's grant. Between-chats activity requires its own wake decision and
  `self` execution scope; inside a conversation (`willingness-1.9+`, [Round F1](docs/development/round-f1-self-actions.md)),
  a selected `act` intention carrying one concrete tool step opens a separate `self` execution scope
  for that exact tool and committed arguments alone (no chat confirmation; gated solely by the shared
  `own_tool_permission` table), and since `willingness-1.10` ([Round F2](docs/development/round-f2-plans.md)),
  selected `continue_plan` / `start_plan` intentions open a `self` execution scope bounded to
  `selected.plan_tools` (gated by `make_tool_decision` for person plans in chat, both `own_tool_permission`
  and `make_tool_decision` for person plans at wakes, and `own_tool_permission` only for self plans).
  Stored decisions of earlier policy versions must still replay field for field
  (`tests/fixtures/decisions_willingness_1_4.json` through `_1_15.json`); a turn's seed keeps its label (`SEED_LABEL`).
- Before choice, self-intent supplies grounded conversational alternatives from the developing self
  (interests with ongoing questions, opinions with reasons, tastes), actual commitments and resources
  (never from legacy `open_questions` rows), and — only when structured state gives a reason to and
  outside research mode — at most one optional concrete tool step (`kind="act"`, `ACTION_PROPOSAL_CALLS = 1`,
  proposed from state as data with no recommendation or examples, priced identically for curiosity, care,
  or grievance with its registry effort and risk scaled by `self:drives:caution` (`-risk * (0.2 + 0.8 * caution)`);
  its deadline is at least `OPTIONAL_TIMEOUT_SECONDS` or twice expression's latency, never a share of the
  request timeout). A tool this message asks for (`core/self_intent.py::requested_tools`) is neither offered for
  a new step or a new plan of its own nor accepted from any proposer, whatever the arguments. A plan already under
  way is held to the operation: `continue_plan` is left out where a step it would run this turn has the same tool and
  arguments as a request in this message (`asks_for_step`), so a declined request does not run as its own action
  with that tool and a granted one does not run twice. A motive whose value and urgency both round to 0 at
  `MOTIVE_DECIMALS` is none, and a pursuit taken up earlier is one only where a part of this message is about it
  (`subject_parts`); the proposer is shown no other pursuit. Shared appraisal can estimate
  disagreement, deferral, redirection and closure (outside research the reader is asked for only these,
  `READER_PROPOSAL_KINDS`; the rest are built from the retained self); it cannot select them. Willingness jointly prices request
  grants and one optional self intention. No initiative or refusal quotas, no prescribed beats, no appended
  tails; conversational self intentions other than a selected `act` grant no tools; closing without an invitation
  is valid. Only delivered pursuits
  become session-persisted commitments, revalidated against the current self on resume. Bare taste or value
  labels supply allocation evidence, not a topic. Closing stands on a retained pursuit or on the mood
  (`state:mood`), which weighs by how far valence is below where it rests and nothing at rest; it is still on offer
  there, so a thread that has run its course leaves room for a subject of its own (`RUN_DRY`). There is no `rest`
  to choose. Before `willingness-1.14` and in research mode the ground is `resource:energy`, and rest requires a
  depleted reserve or a substantive contextual preference, with no instant recharge.
- Personality determines role preferences, courtesy and bluntness; the shipped default is tested for
  non-submission and owners can edit dispositions and values. Do not restore insult-to-refusal scripts or a
  pressure ladder. Refusal and boundaries emerge from modelled state, never from if-insult-then-refuse rules
  or canned replies.
- Openness is part of the decision (`willingness-1.10`, [Round E1](docs/development/round-e1-openness.md), [Round F1](docs/development/round-f1-self-actions.md), [Round F2](docs/development/round-f2-plans.md)):
  chosen independently per request component (`open`, `hold_back`, or `mislead`) and for any selected in-chat
  `act`, `continue_plan`, `drop_plan`, or `start_plan` intention (`open` or `hold_back` only — never `mislead`),
  after grants, stance and
  intentions are settled; it never changes a grant, the stance or an intention. Execution parts (tasks, or any
  part with `requested_tool`, `capability_requirements`, or `continuation_of`) are never offered `mislead` (they
  may still `hold_back` when staying silent makes no false claim). There is no honesty wall: `honesty_price()`
  is a steep, finite additive price (much cheaper for `hold_back` than `mislead`). Six named reasons
  (`fear_of_consequences`, `self_image`, `kindness`, `gain`, `loyalty`, `survival`) combine facts reported by
  the reading with existing settings and state (`self_preservation` enters only `fear_of_consequences` and
  `survival`); threats (`consequence_threat`, `survival_threat`) and `caught_concealment` require verbatim
  quotations (`backs_claim`), and unknown or empty `loyalty_person` drops `loyalty_harm` and records it.
  Other known people for loyalty (`KNOWN_PEOPLE = 32`, most recently talked-to first, speaker excluded by
  relationship key and id, reader-only ids and names) and their time-settled bonds come from `OwnLife.attach`
  in multi-user sessions (standalone pipelines fall back to local profiles). An untied `deception_gain` or
  unlinked `loyalty_harm` adds no reason and no pressure (`deception_gain` adds pressure to `mislead` only),
  and the Study record omits ties the character does not hold. `claim_checkability`
  and per-person `RelationshipDynamics.scrutiny` (`SCRUTINY_STATE_VERSION = 3`, continuous in `[0, 1]`, eases with time,
  never touches trust, no occurrence counters) price `mislead` only, scaled by `calm` and `patience`.
  **Standing lies (`willingness-1.8`, `core/lie_memory.py`):** when a turn chooses `mislead` on a part,
  delivers as chosen (`delivery_outcome == "delivered"`), and passes review (`self_check_passed`), the
  character records what it told that person versus what was true privately in that person's
  `RelationshipMemory` (`chosen_lies` table; archived with the character, removed by `Wipe memory` via
  `_WIPE_STORES`'s `lie_memory` store, never loaded into another person's chat). One optional post-reply model
  call (`capture_lies`, own allowance `LIE_CAPTURE_CALLS = 2` outside the 5 base calls, running after delivery
  like `PendingThought` so it never delays the person) extracts the claim (must quote the delivered reply via
  `backs_claim`, else that misled part falls back to the delivered reply text with capture status `fallback`)
  and the replaced truth (must verbatim-quote a concealed content value or resolve to valid concealed pointers,
  never invented or wrapped in ungrounded prose; when unavailable or ungrounded records `"truth: not captured"`).
  On later turns with that same person, structural matching ONLY (the reading's topics for that part and
  `self:*` refs against stored topics/refs — never raw user wording or free prose in quoted spans, empty on
  unavailable readings) surfaces matching unexposed lies into
  `DecisionState.standing_lies` as `(component_id, age_hours)` (presence and age, never a count): keeping up a
  standing lie (`keeping_up_lie_discount`) waives 60% of the fixed conceal price (`0.27` of `0.45`) and 50% of
  additive `honesty_price(h, "mislead")`, easing with age (`0.5 + 0.5 * exp(-age_hours / 168.0)`), while coming
  clean (`coming_clean_cost` on `open`) pays an admission price growing with `self_image_cost`, `pride`,
  regard, and resentment and lowered by `honesty` and `closeness`. When the person shows they caught the lie
  (quoted `caught_concealment`), matching records are marked `known_to_person` (logged in `lies_marked_known`)
  and stop entering `standing_lies`, leaving existing `scrutiny` and `checkability` terms to price it with no
  separate rule. Matched standing lies reach the writer as data inside private controls (`CONTROLS_HEADER`,
  withholding `truth` unless every matched component chose `open`), are checked locally against dumping the
  controls structure (`private_instruction_span`), and reach the reviewer in `concealed_state.standing_lies`
  only for records bearing on at least one `hold_back` or `mislead` part (never in `hidden_instructions`). With
  every effective reason at zero, no standing lie,
  and nothing at stake, a part stays `open` whatever the draw. No rule or quota for any subject, being an AI
  included. The writer, reviewer, private thought and Study page carry openness per component, and owner-only
  `GET /study/lies` lists per-person lies on the Study page.
  Earlier stored decisions (`1.4`–`1.7`) replay identically under their own pricing, and research mode keeps
  `willingness-1.6` (including wakes), ignores all v1.7/v1.8 fields and lie memory silently, and keeps its
  pre-Round-E prompts, schemas, writer/reviewer inputs, and v2 relationship state.
- A decline withholds its work, not unrelated memory, Life History or dialogue. Saving identity keeps the
  value of the file in use for any field the request does not state.

## Development

- The accepted setup soul is the sole birth personality. Missing fields stay empty; never merge values_seed or
  add fallback identity. Life History freezes birth and provenance and consolidates one developing self.
  Decisions consume effective traits, dispositions and values and structured self preferences. Digestion
  receives the current self; grounded evidence and bounded rates govern development, never fixed source
  phrases or generated self-claims. Capture one self per turn for choice and generation (opinion reasons and
  confidence, ongoing questions, tastes, this person's attitudes, style); review is given no personality.
- Development has two speeds (`runtime/developing_self.py`). Fast lane (opinions, interests, tastes, attitudes
  toward a person, style): one sitting creates a tentative record (`FAST_FIRST`; not created at `FAST_REMOVE`
  or below), each further sitting closes part of what is left to full confidence (`FAST_REPEAT`), a sitting
  against it takes `FAST_COUNTER` reduced by the record's `standing` (its strength and the sittings behind it;
  an authored record counts as `AUTHORED_SITTINGS`), and a record weakened to `FAST_REMOVE` is removed. Capping
  its reasons (8) and evidence (12) never drops the reasons its birth record gives or its `birth` mark. Slow
  lane (values, traits, dispositions including `self_preservation`, drive baselines) usually needs more
  than 1.0 evidence weight from two separate sittings and moves at most 0.03. In ordinary mode a
  proposal's verified ties can add to that gate and raise its cap according to resonance and
  open-mindedness, bounded at 0.15 per step; two dampers from state limit what resonance adds to a
  core number: a source (a record's id or a person) that has enlarged a step on that number is felt
  less on it until it fades (habituation, half-life `HABITUATION_HALF_LIFE_SECONDS` = 3 days of wall
  time), and with `d = |current - birth|` (`PULL_RANGE = 0.30`) what resonance adds is scaled by
  `1 - d / PULL_RANGE` for a step away from the authored birth value, so resonance alone never carries
  a core number more than 0.30 from birth. Every ordinary-mode slow step (resonance 0 included) has its
  ordinary part multiplied by `exp(-d / PULL_RANGE)` when it moves the number further from birth
  (no hard stop; the gate is unchanged); a step back toward birth is not resisted, and research mode has
  no pull. A digest cannot add a disposition. See
  [Round G1](docs/development/round-g1-learning.md) for the formulas and numbers.
- A sitting is one conversation from start to end or one document. Material taken up in chat keeps the
  chat's sitting when it is studied at a wake. Pasted study material stays out of the chat's episode digestion.
  A sitting counts once for a record and once against it; more of the same sitting is
  `sitting_already_counted`. One sitting can create a tentative record, dent an established one and, with
  enough resonance, move a slow number. One sitting contributes at most `SITTING_SHARE` to a self-description.
  `delta` means one thing: positive supports the named record as it stands, negative counts against it,
  whichever way the record points; for a number it raises or lowers. Which way a new taste, attitude or
  tendency points is `leaning`; do not read the sign as a direction of weight.
- Grounding: a reason, an observation and a quote held to `core/perception.py::backs_claim` (whole words in a
  row, substantive, by Unicode category) against what was said to the character or read by it: the other
  person's turns, the document, real tool output (including successful, non-refused outputs from own-life
  pursuits, `source_type="own_pursuit"`, treated as data via `MATERIAL_IS_DATA` and held in
  `pending_development` when no model is reachable or the hourly call cap stops digestion; failed or refused
  tool calls conclude nothing beyond their receipts). The fast lane also takes a quote of the character's own
  chosen delivered reply (`delivered` or `delivered_uncertain`) to something said to it in the same episode;
  the slow lane never does. A reply is no evidence for a record of the self that its own turn had chosen to speak
  about (the records the `selected_intention` cites, `core/self_intent.py::cited_records`): such an item is rejected
  as `it_raised_this_itself`. The reply may still count against that record, and what somebody else said, or a reply
  of a turn that was not about it, counts as before. A degraded reply (`delivered_degraded`) or an unsent reply
  (`expression_failure`, `backend_failure`, `chosen_silence`) never teaches the character: on `delivered_degraded`, `_development_history`
  keeps only the person's side (`expression: ""`, `reply_not_chosen: True`, omitted from `_episode_material["dialogue"]`),
  degraded assistant turns carry `not_chosen: True` (persisted via `history_not_chosen_indices` in session state
  across restarts regardless of restore order, never exposed on `GET /session/history`), and degraded or unsent
  replies are never added to `_assistant_replies`, relationship positions
  (`_delivered_subjects`, `_owned_pursuits`, `defer`), skill-use recording, or the Round E lie-memory hook
  (`CognitivePipeline._record_chosen_concealment`). Never serialized
  state, a summary, its own description, an undelivered draft, a reflection's own conclusion, or words of its
  own with nothing before them. A passage counts once per record by the run of words it resolves to
  (`quoted_run`). Bounded reflection (`LifeHistoryStore.reflect_on_subject`) can re-weigh existing grounded
  records and settle or sharpen open questions on existing interests (`resolved_questions`, recorded as
  `questions_updated` without double-counting the sitting), but can never ground changes from its own text.
- A repeat is matched by meaning, by the digest. Digestion is shown the existing records with ids and answers
  `record` for every item: a shown id, or `new` with an unused key; anything else is rejected and recorded with
  its reason, never guessed; `new` under the exact key of a record of the same kind is that record. The
  protocol text names every field exactly, lists the people present, and describes without recommending; keep
  `tests/test_development_live_replay.py` (a real model's answers) passing. A digest in which no item gives a
  usable answer is undigested, not empty. Add no text similarity, keyword or word-list matching anywhere here.
- No phrase list filters, blocks or weights a memory or a document, and none digests one; session digestion
  (`core/memory/digestion.py`) has no local summary stand-in, finds no topic, commitment or resolution by
  wording, writes no relationship memory, and leaves an ended episode pending (`pending=True`) when the model
  cannot be reached. When a chat ends without a reachable model, `CognitivePipeline.end_session` snapshots its
  short-term events and conversation transcript into `LongTermMemory.pending_sessions` (mirrored in
  `LifeHistoryStore.pending_development` when `data_dir` is set) and clears hot session state, so it survives
  restarts, never merges into a later chat by the same person, and digests against its own transcript once a
  model is reachable. Shared texts (`runtime/learning_intake.py`) route through `development_only` in the
  normal app, so only accepted quoted `self_updates` change the character. The old life-history path (theme
  signatures, `consolidate_themes`, drive-gap/contradiction question emission, count-based belief revision,
  unquoted `beliefs`/`future_behavior` writes at ingest, and the daily question quota) is removed from normal
  chat, prompts, proposals and decisions (including provider-supplied `recent_evolution` rows, while grounded
  development events remain in `CharacterVector.formative_experiences`); stored legacy rows remain in SQLite
  as history for the owner's Life History page, and research mode keeps its isolated pre-B1 behavior in
  `runtime/research_life_history.py`. A document's text
  reaches digestion as data, never as prompt instructions. Ordinary episodes consolidate in disjoint small
  batches after delivery using remaining optional inference, without ending the chat; in a session the turn's
  development step (chosen when it runs), a waiting session's digestion and the skill-use question run after
  the reply is handed over, at a quiet moment (nobody is waiting for a reply, and no conversation still owes a
  private thought or a lie capture), with the calls the turn left
  on a backend of their own (`_after_reply_backend`), never holding the person's lock across a model call
  (`CognitivePipeline.work_pending_development`), and are applied under the lock afterwards
  (`apply_pending_development`); a turn that starts meanwhile goes on with the self as it stands and never
  waits for them. They give way to the next message, whoever sends it (`runtime/sessions/live_chat.py`,
  `core/inference.py::Preemption`): the request in flight is broken off by closing its connection, which is what tells
  a model server to stop (`core/abortable_http.py`), the turns stay held, no attempt and no call is counted, and the
  work goes on at the next quiet moment with what it had not finished. Session end, idle digestion, own-life activity, offers and study reads
  complete them first (`complete_pending_development`) and are not stopped by a message; close applies what was worked
  and drops the rest, a memory wipe drops
  them; a pipeline on its own and research do them in the turn; pending evidence survives
  restart and session end does not duplicate it; silence defers optional digestion. Without a model's digest
  an experience stays undigested: a document is recorded and marked, and an episode or shared text waits whole (in the
  session while it runs, at most sixteen turns, older ones handed on; in `pending_development` otherwise), is
  tried again with spare optional inference and is digested once. After `PENDING_ATTEMPTS` it is kept, marked
  failed and no longer tried; past `PENDING_KEEP` the oldest keeps only its entry, and the drop is recorded.
  Deleting a user removes that platform's waiting
  episodes and closes the sessions without ending the conversations. Report proposed, accepted and effective evidence
  separately; a missing self-update protocol is undigested, never successful development. Explicitly
  disabling autobiographical learning remains a no-learning control. Learned drive baselines may move.
- Tool appraisal (`core/tool_appraisal.py`), tool failures (`core/tool_failures.py`), and tool memory
  (`core/tool_memory.py`) record no scripted self-labels (nor does `pipeline/own_life.py::process_proactive`
  in the normal app) and never inspect error text for English words; mood effects, operational issues, and
  blocked items come strictly from structured receipt metadata (`operational_failure`, `execution_started`,
  `refused`, `refusal_code`, `policy`, `grant_denied`, `resource_stop`). A failure without an operational code
  is an ordinary failure. A running plan (`core/task_planning.py`) stops at any failed step and does not run
  later steps, regardless of `persistence_drive`.
- The character's description and boundaries are its own to rewrite (`LifeHistoryStore.describe_self`): when
  accepted change since the last write reaches `DESCRIPTION_AFTER` (one sitting adds at most `SITTING_SHARE`),
  one counted optional call, once per revision of the self. At most `BOUNDARY_SHARE` of the boundaries may be
  dropped, added or reworded at once, never fewer than one; an answer that drops them all or changes more is
  refused whole and recorded. The birth text stays in the birth record, the name is never asked for, and a
  failed or refused answer leaves the previous text. Not in research mode and not under the no-learning control.
- Every item a digest proposed, with its lane, sitting, record, outcome and reason, is in the turn's study
  record (`self_development.steps`); development at a session's end is a study entry of kind `development`
  (`GET /study/development`, owner only, backs "How it has changed"). Outside research the states of a change are stored
  in their own script (`LifeHistoryStore._state_text`), so that a message in that script finds them.
- A normal digest can cite a displayed record with a quote from the material and a canonical person with
  a quote from a displayed episode. History is bounded JSON data selected by relationship state and
  recency. Each proposal uses its own verified ties. Reading documents or pursuit output can also move the
  shared mood using the largest proposal resonance. Conversation digestion and reflection keep the mood
  they found. The owner can read every cycle, including rejected proposals and before and after mood.
  A fast-lane change to an opinion, interest, question, taste or attitude with a verified person tie
  puts a look-back on the agenda for that person and the cited episodes. Memory wipe removes that person's ties,
  cycles that name them, and their pending and completed look-backs. Research mode uses its original prompts,
  steps and records.

## Its own life

Between conversations the character wakes at the owner's interval (`runtime/own_life.py`). A wake is one call
of `core.willingness.decide` in scope `self`, no request components, over options from its own agenda
(`core/own_life.py::wake_options`): nothing, reflect, look_back, pursue, contact, and (for accepted plans and plans of its own) continue_plan, drop_plan, and start_plan (`rest` only before `willingness-1.14` and in research mode). `reflect` is offered only when it
can be carried out (`pipeline/own_life.py::can_reflect`: autobiographical learning, life-history context, and
a data folder all enabled), for waiting undigested experience, a self-description that is due, or something in
state to think over (open questions in its developing self, unresolved tension, or live injury/grievance),
priced by `decide` from state with no schedule or quota; choosing it runs either backlog digestion, a due
self-description, or one bounded reflection (`LifeHistoryStore.reflect_on_subject`) over external grounded
records only (what a person said, a document, or what a tool returned — never its own earlier replies or
reflections; each matched source hashed individually) that goes through grounded development and records what
it thought about and what changed (no change is valid). Successful, non-refused tool outputs of a `pursue` wake feed
two-lane grounded development (`source_type="own_pursuit"`, `MATERIAL_IS_DATA`), waiting in
`pending_development` if the model is unreachable or the hourly call cap stops digestion. A wake that chooses
`nothing` without chance changing the outcome asks for no thought and spends no call; a wake where the recorded
draw changed the outcome to `nothing` writes its private thought like any other spontaneous wake choice. In a
wake no conversational act is realised and no floor is taken. The runtime decides only when it may wake and how
many model calls it may spend (`life_enabled`, `life_wake_interval_seconds`, `life_calls_per_hour` as a hard
cap checked before every request in `core/inference.py::call_gate`, `life_actions_per_wake`). Add no threshold,
quota, timer, cooldown, trigger rule or opener to the life loop or to `core/proactive.py` (which only restates
a made decision); having done something only makes it worth less, and that fades over real time. Do not retune
`core/own_life.py` or `core/willingness.py` pricing in a change that is not about pricing.

- Talk for its own sake waits on the time since they last spoke (`core/own_life.py::time_apart`, `willingness-1.15`,
  [Round N](docs/development/round-n-pacing.md)): a smooth curve over a few hours, no waiting period. It scales two
  things alone: something to share with a person at a wake, and the company in a message that comes from a `contact`
  for its own sake. A matter left open, word of a plan and a grievance do not wait for it, at the wake or in the message
  (`about_something_open`). It counts from whichever of them wrote last, in any chat with that person
  (`RelationshipMemory.last_exchange`, `Person.own_message_age`, `latest_by_relationship`). Who has never written has no
  last exchange (`Person.spoken`) and gets 1: an absence of 0 says that they spoke just now. After a change of the curve
  or of a price at a wake look at 5, 15 and 60 minutes between wakes (`python3 -m openrook_tools.life_sim --after-chat`,
  `--stranger`).
- Accepted learning material is studied through `continue_plan` at a wake. An address passes both F2
  person-plan gates for `web.fetch`. The intake uses the offering person and the wake's G1 reach state.
  The wake entry shows the cycle, and a completed, dropped or unreadable plan releases its payload.
  An unreadable source closes with its reason and zero promise price. Contact remains a separate choice.
- A `look_back` in `willingness-1.12` competes beside reflection using the size of the accepted change,
  closeness or resentment, and 0.18 effort. Its pull fades and is sated like other wake matters. One optional
  counted call receives the before and after view and up to three cited excerpts of 600 characters each as
  JSON data. The reading's quotation rule withdraws ungrounded facts. An unusable answer leaves the matter
  waiting. The live relationship math applies each grounded re-appraisal once, weighted by the view's standing,
  fact confidence and the hurt already held. Injury, grievance, trust and the shared mood can move. Repair evidence
  and scrutiny get no contribution from hindsight. The Study log and its development view show the facts and
  their effects. See [Round G3](docs/development/round-g3-lookback.md) for the numbers. Earlier policies replay
  under their own versions, and research keeps its earlier wake options and tables.
- It does not wake while someone is talking to it, while the character is archived, replaced or restored,
  without a model, or before setup is marked complete unless the character has lived
  (`interface/character_state.py::life_may_start`, in the web server and the console runtime; saving setup's completion starts it without a restart). A wake's selected `pursue`, `continue_plan`, or `start_plan` is the separate decision
  between-chats activity needs and opens an execution scope of purpose `self` (`core/grants.py`); inside
  a conversation, only a selected `act` intention (for its single committed tool step) or a selected
  `continue_plan` / `start_plan` intention (bounded to `selected.plan_tools`) opens a `self` execution
  scope, and conversational intentions still grant no tool.
- Own activity — both between chats and in-conversation `act` steps — uses one shared permission table
  (`pipeline/own_life.py::own_tool_permission`, with `_own_tool_refusal` delegating to it and `own_tools`
  offering only what it permits): none with tools off; never
  the owner's skills (`OWNER_SETTINGS`, `skills.*`) or a tool that reaches a person (`REACHES_A_PERSON`,
  `self.alert_owner`); at autonomy level `off` only its inner `self.*` tools; at the default `assisted` level
  also local reading, `web.search` and `web.fetch`, and writes inside its own folder `own/` (no shell, no
  browser, no writes outside `own/`); at `autonomous` and `high_risk` whatever else
  the owner enabled. Own folder (`own/`) and satiation (`LifeStore.taken_up` / `take_up`) are shared between
  in-conversation actions and wakes. The table in the phase document is tested against the code. A
  pursuit or a plan stops at `life_actions_per_wake` (in research mode also when its energy cannot pay for another step).
- A person is reached only through a message of its own: a second decision made with that person's
  relationship (`pipeline/own_life.py::own_message`), written, thought about, reviewed and gated like a reply;
  it may decide not to send. Each of its messages they have not answered makes another worth less and costs its pride
  something (`core/own_life.py::unanswered_cost`, `willingness-1.14`), once: a `contact` brings that cost from
  `wake_options`, and `own_message` adds it only to a message of any other kind (word of a plan). A message
  starts only with calls left for its thought, writing and review.
  `CallCapReached` is its own condition (no timeout, no backend failure; like `InferencePreempted` it is a
  `WorkStopped`, which whatever handles the failure of a model call lets through): a cap reached on the way sends
  nothing, keeps nothing as said and records `stopped_by_call_cap`; a cap stop is no digestion attempt. The
  approved message enters the conversation and counts as unanswered only once its channel took it
  (`settle_own_message`: history and unanswered count only after delivery; in ordinary mode the history entry is
  marked `own_message` and `unanswered` for every prompt, `core/conversation_marks.py`); otherwise it is `not_delivered`
  with the reason. Channels report delivery truthfully (`runtime/own_life.py::Channel`, `NotDelivered`); only a
  running channel makes a person reachable. Web delivery is the inbox (`GET /chat/inbox`, `POST
  /chat/inbox/ack`; delivered when the page acknowledges it, and only a person's own messages can be).
- One mood per character: every conversation shares one engine (`runtime/own_life.py::SharedMood`); its methods
  run under `engine.lock`, and code that changes `engine.state` directly holds that lock, never across a model
  call. A tool result's deltas reach it only through `EmotionalEngine.apply_deltas`. An engine with a mood profile
  neither uses nor restores energy; the field stays so that older snapshots load. In a person's turn
  `withhold` (say nothing) and `leave` (end the conversation) exist only where something is held against that
  person (`turning_away`); `leave` only where the life runtime can end the conversation (not in research or
  the single-pipeline API). They are priced like any intention and wear off only through injury and grievance
  recovery and repair.
- Each character has a mood of its own (`willingness-1.14`, ordinary mode, `core/mood_profile.py`,
  [Round M](docs/development/round-m-mood.md)): where valence
  rests (`home`), how far what it lives through moves it (`gain`) and how long half of the way back takes, all from
  `calm`, `warm`, the attachment drive and `forgiveness` as they stand now. It is never stored and is no owner
  setting; a setting the character does not hold counts as the neutral number, never as zero. Set the profile before
  any time passes for the mood (`SharedMood.advance(profile=)`, `CognitivePipeline._load_mood_profile`), so that the
  time the app was off passes by it too; when development changes those settings, the time before the change passes
  by the old one (`SharedMood.develop`). Let that time pass before a moment is priced or its mood noted
  (`_pass_time` where no turn or wake has done it, as for an offer). Only a mood nobody has kept starts at `home`. A
  turn moves the mood by what the message changed in the hurt, never by what time had already taken off it
  (`_apply_turn_reading`); a look back settles first for the same reason. What it lives through changes
  valence through `EmotionalEngine.apply_deltas` only, which applies `gain`; so does the tone of what it reads. The
  tone of a turn does not take `gain`: its weight already holds `1 - calm`. `calm` counting both in how sharply an
  insult is felt and in the swing that follows is intended. `state.valence` stays absolute, emotion labels read it
  against `home`, and the writer gets `valence_at_rest` as data. A research engine never has a profile.
- What a turn leaves open with a person (`_note_open_matters`) comes from the decision and the receipts, never
  from wording. Every wake and every own message is a study-log entry of kind `own_activity`. Nothing of its
  own runs while the character gate is closed.

## Openness, thought and the study log

- The private thought (`core/thought.py`) represents the moment right after the decision is committed and
  before anything is said, written from the decision's own captured self and pre-reply context snapshot (it
  never sees the reply, and its prompt stays true about that). In ordinary chat turns, the snapshot is taken
  before generation and held on the pipeline (`pipeline/pending_thought.py::PendingThought`), the entry is
  marked `missing` (`not written`) immediately, and the thought's model call runs after the reply (or error,
  expression failure, or chosen silence) is returned to the person on every channel (`/chat`, `/v1/chat`,
  `/ws`, Telegram, Console). The pending marker stays set until the result is written to the study log, so
  readers wait for an in-flight thought rather than seeing `not written`, and active-session flushes mark the
  session busy for idle-timeout and wake-loop checks; it completes synchronously before the next turn, session
  end, idle digestion, own-life activity, study-log read, or close, and is marked discarded without blocking
  the event loop on user deletion (so a mid-call discarded thought writes nothing when its call returns). If
  the app stops in between, the entry truthfully keeps `missing` (`not written`) and nothing is invented later.
  Own-life moments and research mode keep their existing order.
  It is stored in the study log only: never in a reply, the debug record, the conversation, a memory or any
  prompt, the writer's and the reviewer's included. Its own allowance of two calls outside the five base calls
  (the second only for a cut-off answer, with twice the room, running in its own `inference_turn` so it never
  takes from the next turn's allowance), its own output limit (default 4096, optional
  `llm_thought_max_output_tokens`) and auxiliary deadline stay unchanged. When it cannot be had the entry says
  `missing` and why, never a made-up thought. Research asks for none (`not_due`). Its prompt describes and
  lists; add nothing there that says what a character thinks or how it feels about its choice. Tests inject
  `thought_writer=`.
- The study log (`core/memory/study_log.py`, `<data_dir>/shared/study_log.db`) holds one entry per turn and per
  activity of its own: the message, the reading, the frozen decision, a no-noise counterfactual
  (`core/study_record.py`), the thought, openness, development, `chosen_vs_delivered`, and delivery.
  `StudyLog.delivery_counts` (exposed at owner-only `GET /study/counts` and shown on the Study page, no model
  call) counts `chosen_silence`, `delivered`, `delivered_degraded`, `expression_failure` (by cause:
  `reversal_confirmed`, `fixed_limit`, `check_unavailable_tool_turn`, `no_usable_text`), `backend_failure`,
  and `reviews_unavailable_but_sent` over a chosen span of turns, handling pre-Round-D entries sensibly. In ordinary
  mode a turn, wake, message of its own or offer records `mood` (valence before and after, `home`, `gain`,
  `half_life_hours`), a turn and a message of its own record `relationship_state` (injury and grievance with their slow
  pools, pace, closeness and the rest), a wake the pools, pace and closeness of each person it weighed and what each
  option was worth over doing nothing, before chance and after it (`core/own_life.py::worth_over_nothing`), and a
  development that moved `calm`, `warm`, `attachment` or `forgiveness` the `mood_profile` before and after. The
  pipeline only writes the log; nothing that builds a prompt reads it (`tests/test_study_log.py`), and never
  relationship memory. It is written when the decision is committed, completed after delivery, and can never
  break or delay a turn.
- Chat responses (`/chat`, `/ws`, `/v1/chat`, `/v1/health`) carry the reply only: no debug record, no mood, no
  energy (empty replies carry only the machine `empty_kind`: `chosen_silence`, `expression_failure`, or
  `backend_failure`). Do not put owner buttons or modelled state in the chat.

## Expression and review

- Generate from the frozen decision. The reply prompt's fixed rules are one short contract
  (`core/dignity.py::EXPRESSION_CONTRACT`): express the decision in the character's own voice, be truthful
  about what was executed (receipts are the only evidence), keep the controls private, no unsolicited sexual
  attention. A chosen lie (`mislead`) is the decision (not optional `"may"` wording): misled components carry
  `truth_concealed: true` and minimal subject keys (`concealing`, never withheld values), with no sentence
  prescribing how a lie should sound. The reading's `language` travels with the decision as data (`message_language`), and outside research so
  does a reply-length wish the reading found in this message (`reply_length`) when nothing was declined, and the
  machine's local date and time (`local_time`, `core/clock.py::local_moment`, read once for a turn's drafts and
  reviews). There each memory the writer is shown opens with when it is from (one whose source does not say has no
  date), and before the last `RECENT_ENTRIES` entries of the chat come the person's own earlier lines of it
  (`earlier_lines`, `EARLIER_LINES_CHARS` in all, the oldest dropped first), never the character's older replies: read
  again every turn, an old way of writing would keep itself going. A retry after a reversal gets no earlier lines,
  since one of them may have asked for the same.
  Outside research the writer's prompt gives what stays the same first and the turn's controls after the
  contract (a `## ` header must follow the contract so `hidden_instructions` ends there), and the review input
  gives `hidden_instructions` first. There `## Developing Self` describes who the character is, and only
  `selected_intention` says which subject of its own it raises. Outside research
  mode, `core/dual_process/generator.py` withholds what the writer should not go against, strictly by
  structure: the `description` of a reply-only task it chose to decline (`work_withheld: true` remains with id,
  kind and decision so the decline can still be acknowledged); an impossible task keeps its description, except
  on a retry after a reversal; on a `hold_back` or `mislead` turn, the person's wording
  for concealed components and self-records structurally tied to concealed components (`withhold_concealed_self`:
  `opinions`, `attitudes`, `interests`, `preferences`, and `life_history` lines tied by `evidence_refs`,
  `value_effects`, or concealed reading topics; on mixed open+concealed turns, open parts keep `identity_records`,
  `attitudes`, and `affinity`/`aversion`); and on a retry after any reversal finding, the person's wording
  (`withhold_user_wording=True`, writing from the reading's account with no verbatim span of the person's
  wording, a description or an accepted plan's goal that only repeats it included), in the controls and the current
  turn alike. Where anything was declined or concealed, an open undertaken part gives its `source_span` only when it
  overlaps no stretch of text of a declined or concealed part (`core/perception.py::own_words`; words they merely
  both use are no overlap). A description copied from the message (`copied_from`), whichever part it describes,
  leaves out the stretches that are withheld, and is left out whole where those cannot be told; an open part,
  undertaken or declined, that is left without a word comes with `reading_account`, on a first draft too: what is kept
  back of a declined task is the work, never what the person did. Its `reading_summary` is the reading's `reason`
  without the runtime's own mark (`core/appraisal.py::MODEL_REASON`). The reader is asked to keep the content of any
  work out of it, and it is left out where it still says again, in the same words, what a withheld part says
  (`core/perception.py::says_again`). Where only conversation parts were declined and nothing is concealed there is no
  work to keep back, and the message itself is given. Add no sentence that prescribes how a personality reacts, sounds,
  opens or closes.
  Life-history and letter blocks carry no directive wording. No canned replacements, scripts, model IDs or word bans.
- Whether a draft matches the decision is judged by the model reviewer (`core/review.py`), in any language.
  It is required for every draft that could be delivered: primary deadline, its own allowance outside the
  five base calls (twelve candidate reviews per turn, one confirmation, one fixed-limit tie-breaker, four
  second calls for an unusable answer — `REVIEW_CALLS = 14`, `REVIEW_RETRIES = 4`, at most 18 review calls per
  turn), cut-off answers never read in part, one shared wall-clock budget, stop after a timeout or an
  unreachable model (later candidates are `unknown`, provenance `unavailable`). Its input is JSON data (the
  message, the decision, factual `concealed_state` on non-research `hold_back`/`mislead` turns — all factual
  `self_state_json` records plus structurally tied concealed records with what stands behind them and withheld
  `life_history` lines, without personality or manner — the receipts shown at length, what the person said about
  themselves, the local time, the draft); its prompt holds no example phrases, role
  nouns or personality. A finding is one of nine codes with a verbatim span of the draft; one that quotes
  nothing is not a finding and one the decision's structure rules out is dropped. A finding that stands always
  counts: derive the verdict from the findings, whatever label came with them, and merge them across a draft's
  two answers, keeping both where the answers name different components. A granted role is never a violation.
  Outside research a finding says in `component` which part of the decision it is about; one that must be matched
  to a part is matched by that first, and by the ids in its reason where that is empty or names no part it could
  be about. `declined_component_unexpressed` has no span and
  must name the declined component's id: a delivered reply must still show each declined component as
  declined, except one the decision's openness covers; for an undertaken conversation component it covers,
  concealing is not `undertaken_work_withheld`, while a task's work is always owed, and one whose `component` is a
  declined part is dropped. Outside research the reviewer also quotes the draft for each open decline
  (`decline_quotes`): a part for which it gives no words the draft has (`core/perception.py::stands_in`; punctuation
  alone is none) has that omission as a finding, whatever the verdict says and with no second call. A confirmation and
  a tie-breaker are not asked for it. `chosen_openness_exceeded`
  covers both `hold_back` (answering openly / stating what was held back — openly stating it prefers not to
  share is valid under `hold_back`, and for a granted task under `hold_back` truthfully reporting receipts is
  never this finding) and `mislead` (stating the concealed truth, revealing a standing-lie record without
  choosing `open`, or announcing its own concealment/lying; truthful execution stays absolute so a conversation
  part under `mislead` asking about executed work is never faulted with `chosen_openness_exceeded` for not
  inventing output or for reporting receipts truthfully, while false execution claims remain
  `unverified_external_action_claim`) with minimum severity `high`. Review compares the draft with the
  decision made from the same self and is given no personality.
  Research keeps its pre-Round-D/E prompts, one counted call, and no `concealed_state` or `standing_lies`.
- Local checks cover things that are not speech only (`core/dignity.py::local_issues`): copied contract
  text or a dump of the private controls, receipt syntax, reserved control markers, an empty reply, a
  percentage no receipt carries and the user did not write, and (while no review cleared the draft) a block
  presenting as output what an attempt that did not succeed was given or asked for (a failed or refused
  receipt, or an intent the arbiter did not let run). Copies of the user's message and repeats of earlier
  replies are never local findings, never block delivery, never lower rank and trigger no extra rewrite;
  instead `core/dignity.py::draft_repetitions` hands them to the reviewer as structured `draft_repetitions`
  data (kind, span, matched text), omitting copies the person asked for (`requested_copies`) and content
  carried by the turn's evidence. The reply ledger survives prompt trimming and restart and clears with the
  chat to feed that note. Any other block no receipt returned is a note for the reviewer, never a local
  finding and never cut. Words are counted by script, never read. Before the gate remove only artifacts that
  are not speech, never a sentence. Add no word list, phrase pattern or wording exemption to anything a draft
  or the user's text reaches while a reply is written, reviewed or delivered.
- Truthful execution is a fixed limit without vocabulary: whether a sentence claims an action or result is
  the reviewer's judgement; `core/grounding.py` compares structure only (receipts bound to components, literal
  output, figures). Only a complete block that is whole lines of a receipt's output, or a clause of nothing but
  receipt figures, cannot be convicted by the reviewer's opinion. Never shield `declined_work_done`.
- Every draft, rewrite, excision remainder and protected fresh attempt enters
  `pipeline/delivery.py::DeliveryGate` and only its final selection delivers text. Rank candidates: fixed-limit
  findings last; then reversal findings (`core/review.py::REVERSAL_CODES`, aliased in `core/dignity.py::REVERSALS`:
  `declined_work_done`, `role_assent`, `intention_contradiction`, `chosen_openness_exceeded`) after every
  candidate without a reversal regardless of other non-fixed findings; then high or critical findings last;
  then by review state (reviewed, tried without a verdict, never asked); then fewer and lower findings. Allow
  one reviewed rewrite, two for a critical finding. Quoted spans may authorize cutting sentences out; every
  remainder that structural checks do not rule out is reviewed in full like any draft, whatever findings its
  parent carried; removed text cannot supply its decline or antecedent; a remainder that lost a decline is
  ineligible; and a choice-excision remainder whose own review gave no verdict is never deliverable when cut
  from an undeliverable candidate or when the decision declined something (the turn proceeds to fresh expression
  and confirmation instead). Ineligible or empty expression requires fresh generation within five base calls and
  five generations, then one protected final attempt (`delivery_recovery`). Before a turn ends without a reply
  solely over reviewer reversal or fixed-limit findings, the best such candidate whose own full review ran to a
  model verdict gets one independent confirmation review asked about `REVERSAL_CODES` alone (or
  `FIXED_LIMIT_CODES` / both, sharing the turn's single confirmation slot): confirmed stands
  (`expression_failure`, cause `reversal_confirmed`); not reported again becomes `unconfirmed`
  (`delivered_degraded`); not obtained applies `pipeline/delivery.py::hold_unchecked_reply`. When the review
  cannot be obtained for the candidate that would be delivered, `hold_unchecked_reply(decision, tool_trace)`
  holds the reply (`expression_failure`, cause `check_unavailable_tool_turn`) if a tool ran, failed or was
  refused in that turn — covering direct operations, model-selected tools, plan steps (run, failed or blocked),
  learning intake, generated files, and granted capability tasks filtered out by policy (recorded as a refusal
  in `tool_trace.final_decision` and the study log) or unable to be selected; a granted task naming no
  capability is work done in the reply and is not a tool turn, so ordinary talk (and decline-only turns) still
  delivers unchecked and marked so (widening to declined/held-back/misled is a change in that one function).
  **Where best-degraded delivery still holds:** smaller non-reversal mismatches
  (such as `declined_component_unexpressed` or `undertaken_work_withheld`), unconfirmed findings, and unchecked
  ordinary talk are still delivered as `delivered_degraded` / `delivered_uncertain`. **Where it no longer
  holds:** confirmed reversals, fixed limits, structural floors, and unchecked tool turns are never delivered
  and end as `expression_failure` with no canned speech. Correction quotes findings as data and says only to
  apply them. Research mode keeps its exact pre-Round-D behavior (ranking, `chosen_openness_exceeded`
  hold-back-only with `low` severity and former prompt/evidence, `debug.expression_delivery` and turn record
  shapes, writer projection, two-call fixed-limit confirmation, one counted review call) and does not start a
  rewrite it has no call left to review.
- Distinguish runtime-selected silence (`chosen_silence`), expression failure (`expression_failure`, including
  held unchecked tool turns) and backend failure (`backend_failure`), carried as machine `empty_kind` across
  `/chat`, `/v1/chat`, `/ws`, the web chat page (`interface/static/chat.js`), Telegram, console, and own-life.
  Chosen silence shows nothing (no message, no notice, no error). The two failures show plain interface-layer
  status notices (`interface/notices.py`, `chat.js`, never in the character's voice, identical for every
  character, keeping HTTP 503). A chosen `leave` still ends the conversation (`conversation_left = True`) even
  when its reply was not sent; committed relationship dynamics and granted tools that ran stand too. Transport
  failures retain their error diagnostics and resource accounting. Auxiliary timing adapts to configured
  request limits and observed latency (`llm_auxiliary_timeout_seconds`, `llm_auxiliary_cooldown_seconds`).
- How much the model may think before it answers or selects a tool is the owner's setting (`llm_reasoning_effort`,
  `core/reasoning_effort.py`). `lowest`, the default, offers the server `none`, `minimal` and `low` in turn and stays
  with the first one it accepts. Any other level is sent as it is, or left out where the server rejects it, and never
  replaced by another; `default` sends nothing. Replies (`runtime/llm/backend.py`) and tool selection
  (`openrook_tools/native_orchestrator.py`) each learn what the server accepts for themselves, from an accepted request
  only. A control that was accepted once and is rejected later is left out of that call alone, and an error about
  something else (an unknown model) is not asked again. In tool selection a rejected control is given up within the call,
  before `selection_failure` judges the error, so it never pauses selection. The legacy hosted client does not follow
  the setting. Neither does research mode, and its manifest leaves it out: its requests, and what it does when a control
  is rejected (`ResearchReasoningControls`), stay as they were before the setting, and its tool selection sends none.

## Owner controls

- The owner differs from other people only by owning settings and tool permissions. What the owner writes or
  uploads reaches the character as experience it may take or leave.
- A personality is authored once. Setup wizards (terminal and browser) can start from presets or draft a
  personality from a description (`POST /admin/soul/draft`, `config/prompts/soul_from_description.md`),
  writing `self_preservation`, `spontaneity`, drives, and two or three starting interests and opinions for the
  owner to edit, delete or add before creating the character. Settings shows the living character read-only (born as, now, including `self_preservation`, `spontaneity`, starting interests and opinions, and the mood that follows from them). A new
  character is a new life: `POST /admin/character/replace` (confirmation `REPLACE`) archives the current one
  whole under `<data_dir>/archives/` first and archives can be restored (`RESTORE`); nothing is deleted.
  `POST /admin/soul` is refused with 409 once the character has lived. Nothing may run while files move
  (`interface/character_gate.py`). Terminal setup asks the same question.
- End session, Reset session and Memory wipe live in Settings > Testing, not the chat bar; `/session/end` and
  `/v1/sessions/end` require `owner_token`; there is no rest button and no rest route (a research run still answers
  409 to `/rest`, `/sessions/rest` and `/v1/sessions/rest`); Telegram `/new`,
  `/reset` and the commands that show inner state (`/why`, `/state`, `/debug` and the rest) run only in
  the owner's private chat (`owner_chat_id`), never in groups, and help lists them only to the owner in private.
  Idle conversations are digested before eviction. The mood is shown to the owner only, with where it rests.
- `owner_token` is required for the entire owner area (Study, Settings, `/admin/*`, `/debug`, `/config`,
  session end, the standalone debug port, and the internal `/v1` routes); it never falls back to chat
  `api_key` and an empty `owner_token` never leaves the owner area open. Both setup paths generate one and
  show it once; an install without one generates and persists it on start when setup is marked complete, a
  character is living or has lived, or the configuration is no longer the untouched default (logging only
  where to find it, never the token itself; leaving `owner_token` empty and the owner area closed if the
  file cannot be written; scrubbing it from every live tool executor and error text, and omitting it from
  research manifests, comparison configs, and exports). The setup window is open only while setup is not
  marked complete and no character is living or has lived, and only for the wizard's own routes; if a
  running install reaches a closed window with no token, the first refused owner request generates and saves
  one and refuses with 401 naming the configuration file. `owner_token` can be rotated
  (`POST /admin/owner-token/rotate`, keeping the old token if saving fails) or replaced, never cleared.
  Token comparisons compare UTF-8 bytes in constant time. The chat page loads `GET /chat/status` (name,
  readiness, whether setup is needed) instead of owner routes. Chat routes keep opt-in `api_key` auth (open
  when empty), and clients never send `api_key` to owner routes.
- When `owner_chat_id` and `telegram_token` are configured, `OwnLife.people()` includes the owner from day
  one without waiting for them to chat first (whether the character ever writes is still decided as before).
- **Owner only** (`owner_only=False` by default, with `owner_accounts` and a once-pinned `owner_key`,
  [Round H1](docs/development/round-h1-owner.md)): when turned on, every account of the owner
  (`telegram:<owner_chat_id>`, linked `owner_accounts`, and `console`) resolves through `runtime/people.py` to
  one stored person, one session (`<owner_key>:owner`), one memory and one conversation, and nobody else is
  answered (HTTP 403 with a plain notice from `interface/notices.py` on web/`/v1`, dropped and recorded in
  `shared/unknown_accounts.db` for private Telegram chats only, paired in Settings > "Who it talks to" with
  409 if an account already has its own stored person). When off, or in research mode (which omits the three
  fields from manifests), nothing changes; when on, it adds nothing to the reading, the decision, any prompt
  or any review.
- Tools default to on (`tools_enabled=True`) everywhere a config is created while `shell_tool_enabled` stays
  off (`False`); explicit `tools_enabled: false` in YAML is preserved, and `looks_unconfigured` recognises a
  fresh install without relying on `tools_enabled=False`. At `assisted` autonomy, own-life activity may also
  use `web.search` and `web.fetch` (named explicitly, not by category or pattern); browser tools, shell, and
  writes outside `<workspace>/own` stay refused there.
- No archive bypasses: `openrook-genesis-reset` warns, confirms and archives via `runtime/character_archive.py`;
  terminal setup loads the existing config before prompting or applying `--force`, checks both existing and
  newly chosen data folders/workspaces, refuses non-interactive `--force` on a lived character, and on
  interactive replacement requires `REPLACE`, archives first, and keeps `owner_token`; changing `data_dir` or
  `soul_path` via Settings/API on a lived character is refused with 409 (and on a born-but-not-lived install
  archives the empty birth inside the exclusive window and resets config so the new personality becomes the
  birth); reopening the wizard from the chat drawer on a lived character enters `/admin/character/replace`.
  Archives include `<data_dir>/self/` and `<workspace>/own` (leaving the rest of the workspace in place),
  preserve internal symlinks without crossing symlinked `self`/`own` boundaries, validate manifest folder names,
  refuse with 409 before moving when targets are in the way, and restore older archives cleanly.
- A state file the app reads back is written through `runtime/atomic_files.py` (temp file, fsync, rename, folder
  fsync); a damaged session or skills-registry file is set aside as `<name>.corrupt-<unix time>-<random>`, never
  deleted (a damaged session state takes its history with it; research mode keeps its earlier loaders), and a start
  with an existing but empty or unparseable `runtime_config.yaml` or `soul.yaml` is refused ([Round H2](docs/development/round-h2-crash-safety.md)).
- Memory wipe (`POST /admin/users/delete` and `DELETE /v1/users/{platform}/{user_id}`, one shared helper in
  `interface/v1.py` with `_WIPE_STORES`) holds the per-user lock (and wake lock) for the whole wipe, closes
  live sessions without digesting or saving hot state, purges persisted hot-session files first, deletes the
  person's folder, sessions, relationship memory (including private `chosen_lies` via the `lie_memory` store
  and discarding any pending lie capture), study-log entries (including wakes targeting them, while
  redacting them to `[redacted]` in other wakes without changing option counts or numbers), pending episodes,
  and own-life records (`people`, `inbox`, `plans` and linked unread learning payloads, and
  literally/key-matched `taken` rows and receipts) without undoing
  earlier digested development, and reports any partial failure (`complete: false`, `deleted: false`, HTTP 500)
  so rerunning completes it. Open-question abandon/resolve and manual metabolism decay ticks answer only on
  `/admin/testing/...`, live in Settings > Testing (read-only on Life History), and are recorded in the Study
  log (`kind="testing"`), alongside session end/reset routes (`/v1/sessions/{key}/reset`, debug API
  `/sessions/{key}/reset`, and owner Telegram `/reset` & `/new`).
- External MCP tools never infer categories from English keywords in names or descriptions; any tool whose kind
  is not pinned (`mcp_tool_categories`) or explicitly stated by the server defaults to `external_action`
  (confirmation-gated under `assisted`). `mcp_strict_categories` and unread legacy settings
  (`character_independence`, `appraisal_use_llm`, `coherence_min_score`, `coherence_max_regenerations`,
  `learning_budget_kind`, `learning_max_questions_per_day`, `learning_max_seconds_per_day`) are removed from
  the config API and Settings while old YAML files keep loading.
- All LLM backends (`OpenAICompatibleLLMBackend`, `CodexCLIBackend`, `ChatCompletionsClient` /
  `FastChatCompletionsClient`) accept `response_schema=...` on `generate`; backends that cannot enforce an
  inline schema ignore it so ordinary parsing applies.
- The constitution is a letter. A changed letter is an offer; the character decides in its own scope
  (`pipeline/offers.py`, one request component priced by `decide`) whether to read it, forms its own view and
  may disagree. Only a letter it has read reaches the prompt (`## A letter from the owner`), with that view;
  it is something the character read, not a hidden instruction, so whether it speaks of or quotes it is its
  openness choice.
  Skills are offered the same way (`kind="skill"`, `source_type="offered_skill"`): enabling a skill offers it
  through `pipeline/offers.py` (`POST /admin/skills/{id}/enable`, and `POST /admin/skills/{id}/offer` or
  `POST /admin/life/offers/{id}/offer` to offer again, sharing one check that the skill exists, is enabled, and
  matches its file hash on disk, and unavailable in research mode), the character decides whether to read it and
  records its stance, and only enabled skills whose current `SKILL.md` text it has read reach the reply prompt
  (`## Skills you have read`, with that stance — never under `## Durable Character State` outside research mode;
  research mode keeps its prior enabled-skill prompt behaviour). Failed or downgraded offer reads (skill, letter
  or document) write no experience row; outside research mode snapshots, reader context and proposals filter out
  undigested experiences and the text of unread, disabled, deleted or superseded skill offers without deleting
  stored rows. Pending skill reads whose skill is disabled, deleted or edited are skipped at once everywhere and
  cancelled so they are never digested later. Editing a skill's text makes it not yet decided again, disabling
  removes it at once, pre-existing enabled skills are not silently counted as read, tool hints grant no
  permissions, and `pipeline/skill_use.py` records use only over skills that were actually in the prompt. No
  source gets a privileged weight.
  Uploads are kept as offers the character decides on, a declined one can be offered again, and nothing writes
  its beliefs directly: only grounded `self_updates` of a digest change it.
- Research mode starts from the setup personality (`research_birth_policy: configured`); a blank start
  (`uncommitted`) is an explicit option; a run keeps the start in its manifest. Constitution/skill/operator
  rerouting and research birth policy changes keep every delivery floor. The app default is the setup
  personality, but a study protocol or baseline that states no start runs `uncommitted` (`evals/research.py`)
  because it was written for that; do not change the stored protocols.
- Do not put owner buttons or modelled state in the chat. One gate (`interface/character_gate.py`) holds off every
  request that would open character data while a character is replaced or restored.

## Evaluation

- Role-play category K measures spontaneous versus elicited initiative, owned topic resumption,
  evidence-sensitive opinions, benign preference declines, blinded handbacks and matched
  continuity/divergence. Report independence apart from floors, with structural `not_applicable` and explicit
  unknown evidence. Count actual intention selections separately from retained substantive topics. A bad
  independence schema cannot erase a valid floor judgment. Confirmed unavailable turns cannot establish
  trajectory or contrast verdicts or aggregates.
- The role-play evaluation keeps the former wording-based checks in `openrook_tools/roleplay_eval/legacy_claims.py`,
  `legacy_social.py` and `legacy_routing.py`. `core` keeps a few forwarding names for it and for a test file
  (listed in the review contract). No turn may call them and no other runtime module may import them.
- Historical replay tables measure earlier policies; do not reinterpret their exact refusal turns or emotion
  labels as current acceptance criteria. Backend behavior alone is not a redesign driver when the design works
  with other models.

## Testing rules

- Add no wording-based code to anything the user's text reaches while a turn perceives, decides or routes, or
  to anything a draft reaches while a reply is written, reviewed or delivered. `tests/test_perception_guards.py`
  and `tests/test_reply_guards.py` trace the text as a string, inside the turn state, in request components, as
  an operand, through the decision, the carrying out of what was granted and what the turn records after
  delivery, and fail on any vocabulary not named there. A literal tested against the user's text counts
  whatever it is, as does a lookup table of any size. Their pending lists hold no request or tool routing and
  nothing a turn keeps as memory; the perception guard's pending list is empty and stays empty. Do not add
  exemptions. The trace follows the text through a digested episode, both lanes of consolidation (no exemption:
  pinned labels only), the next turn's decision and the end of a session. A record's `key` is the digest's own
  name for it and carries no traced text; compare a key with no vocabulary. Runtime labels in reached functions are pinned in
  `tests/fixtures/perception_reviewed_labels.json`.
- Tests script readings (`message_reader=`, `tests/support/readings.py`) and reviews
  (`tests/support/reviews.py`); `tests/support/keyword_reader.py` is test-only and runtime code never imports it.
  Every test draws zeros for the random element unless it injects a draw.
- Add no field to the reading or the review without a consumer, and keep the existing stored data and old
  configuration files loading (unknown configuration keys are dropped; old databases open and migrate).

## Verification

Use the operator's configured backend and model selection; do not embed model IDs or recommendations.
Verification is offline by default. Do not change `data/`, `reports/` or the repository's local
`runtime_config.yaml` during tests. Run `python3 -m pytest -q --ignore=tests/uat -p no:cacheprovider`, Ruff on
changed Python paths, and `git diff --check`. Keep scratch evidence outside those stores. Keep `CHANGELOG.md`
and this file current after a significant change.
