# Round H4 (stream S). The wait before the reply

Status: built, with the review's fixes and a second squeeze. The wait target (median under 10 s,
none over 15 s) is not met: run 4 waited 15.4 s at the median and 17.3 s at most; see
[What is left](#what-is-left).

## Why

In the first live trial the six opening messages waited 23 to 28 s each for a reply. A turn
makes three required calls one after another (the reading, the writer, the review), and on every
second turn it also made the optional development call before handing the reply over. The reading
alone took 10 to 17 s: about 13,000 prompt tokens and 470 to 680 completion tokens.

## Measuring (S1)

`openrook_tools/turn_bench.py` sends a list of messages as one conversation through the same
session manager, backend and post-reply hook the app uses, on a scratch copy of a data folder and
personality file (the sources are never written; the configuration copy is written `0600` and the
report holds no configured secret). The person's hot session is removed from the copy first, so it
starts fresh. After each reply it drains the post-reply work before the next message. For every
turn it reports the wait, the seconds of the work after the reply by purpose, and what a person who
answered at once would wait for (the private thought and lie capture, which the next turn
completes first). For every call it reports its purpose, stage (before or after the reply), prompt,
cached, completion and reasoning tokens as the server reports them, seconds, and how many requests
the transport made with the seconds of each, together with the reading's components, grants, reply
length and selected intention, so runs can be compared.

    python3 -m openrook_tools.turn_bench --config runtime_config.yaml --data data \
        --soul soul.yaml --work /tmp/bench --account web:ID

`turn_bench_messages.json` holds six neutral messages of the same kinds as the owner's six trial messages (a greeting, a remark that this is a first conversation, a wish for short replies, a question about her day, a short answer about one's own day, a follow-up); the runs below used the owner's own six, which are not stored here. The tool imports nothing from tests.

## What changed

Nothing in the decision, its pricing, the policy version (`willingness-1.12`) or research mode.
Research prompts, schemas, reader input, writer prompt and review input are byte-identical (checked
by hashing them on the base commit and after the change).

### Optional work after the reply

The development step (an episode, the self-description or the backlog), a waiting ended session's
digestion and the skill-use question used whatever optional calls the turn had left, inside the
turn, before the reply was handed over. None of them changes the decision or the reply.

- `CognitivePipeline._record_live_development` still records the turn (`_TurnState.development_due`);
  it no longer makes the call.
- `_stage_post_process` leaves a unit of work (`_defer_development`, `PendingDevelopment` in
  `pipeline/pending_thought.py`) holding whether the turn's development is due, whether a waiting
  session is due, whether skills were offered, and the calls the turn left. With no call left no
  unit is made and nothing is described or digested; the skill-use record then says `no_call_left`
  at once. Which development step a unit takes (an episode, the self-description or the backlog) is
  chosen when it runs (`_development_step`), after the character's own results have used what they
  needed, so a step never starts with no call left and no description is claimed for nothing.
- A unit's model calls run in its own `inference_turn` holding only those calls
  (`_work_development` through `_stage_after_reply`, in the order the turn used: development,
  session digestion, skill use), on a backend of its own (`_after_reply_backend`, so its calls never
  share a connection or the response record with a turn's). What it found is applied afterwards
  (`_apply_worked_units`): the session's record of the turns that still wait (taken off by identity,
  so turns recorded meanwhile stay), the turn's debug and turn record, the skill-use record and the
  study entry. The store writes a digest in one transaction with the episode's occurrence id, so a
  repeat after a crash is not counted twice.
- In a session (`SessionManager` sets `development_after_reply`), the channels' hook
  (`schedule_session_thought`) runs it after the private thought and the lie capture, at a quiet
  moment (`_complete_session_development`): it starts only while nobody is waiting for a reply and no
  conversation still owes a private thought or a lie capture (it finishes those first: the next
  message of their conversation waits for them, and learning beside them would slow both), makes its
  calls without the person's lock (`work_pending_development`), and applies the
  result under the lock (`apply_pending_development`), then saves the session. A turn that starts
  while a unit waits or runs is not held up: it goes on with the self as it stands. The next turn
  still completes the last private thought and lie capture first (that rule is unchanged); it never
  completes development. Units run one at a time, in the order of their turns. A second chat of
  the same person has its own pipeline and queue but shares the person's lock and the character's
  self (review finding 4): its turns are not held up either, they read the self as it stands, and
  each pipeline applies its own result under that lock.
- **It gives way to the next message**, whoever sends it and in whichever chat: one model answers all
  of the character's conversations, so learning in one of them slows a reply in any other.
  - A message counts from the moment its session accepts it until its turn is over
    (`runtime/sessions/live_chat.py::LiveChat`, one for all sessions of the character). Accepting it
    tells the learning under way to stop (`core/inference.py::Preemption`).
  - The request in flight is broken off. Closing a `requests` session closes only idle connections, so
    `core/abortable_http.py` keeps the socket a request uses and shuts that: the server sees the
    connection close at once, over HTTP, TLS and a proxy alike, and the waiting call ends with
    `InferencePreempted`. An answer that had already come is used. A backend whose call cannot be broken
    off (the command-line one) finishes it, its answer is used, and no further call is made.
  - Nothing is lost and nothing is counted. The held turns stay held and are digested with those said
    meanwhile, the unit stays first in line and does not repeat a step it had finished, no attempt is
    counted for an episode, an offer, a description or an ended session, and the call is not taken from
    the unit's allowance. It is not a timeout and starts no cooldown. The telemetry shows it with
    `preempted: true`.
  - Only this quiet-moment work gives way. What completes it because it needs the result (the next
    point) runs it to its end, whatever arrives meanwhile.
- What needs the result completes it first, in order (`complete_pending_development`): session end,
  idle digestion, own-life activity and wakes (including reflection on held turns), offers and study
  reads. Close applies what was already worked and drops the rest
  (`settle_pending_development`); a memory wipe drops it. The waiting turns stay in the saved
  session either way.
- A pipeline used on its own finishes it before `process` returns. Research keeps it in the turn.

### The reader's input (S2, S3)

The ordinary reader context gave the developing self three times (`current_self`, inside
`identity`, and again through `conversation_sources`' contents) and put the message before the
background. Now (`core/appraisal.py::reader_context`, `_ordinary_reader_context`, `_reader_input`):

- order: `authored_values`, `dispositions`, `meanings`, `available_capabilities`, `current_self`,
  `identity`, `known_people`, `conversation_sources`, `state`, `running_plan`, `known_gaps`; the
  input object is `observation_context`, `recent_context`, `message`, `previous_answer_rejected`;
- `current_self` without the store's bookkeeping (`birth_hash`, `character_seed`, `growth_policy`,
  `revision`, `schema_version`, `unwritten_*`) and without the dispositions unless they differ from
  the authored ones (leaner since: [the self and its changes](#the-self-and-its-changes-third-squeeze));
- `identity` without `developing_self`, `all_drives`, `relevance_query` and `counts`, and without
  empty entries; the grounded change record (`recent_evolution`) stays, since the reader is meant to
  see grounded development (`tests/test_b1_followup.py`);
- a source that is a record of `current_self` keeps only its strength and leaning;
- numbers in `state` and the sources rounded to two decimals, so drift in the last digits does not
  change the text.

The reader input of the trial's turns went from 28,700 to 15,800 characters. Runs 2 and 3 were
made with `recent_evolution` left out as well (9,900 characters); the full suite then showed that the
reader must keep it, so it was put back. Run 4 has it: the reading's prompt averaged 9,632 tokens
against 7,470 in run 3, inside the part that stays the same until development runs.

### What the reading is asked for (S2)

- `self_proposals`: an ordinary reader is asked only for `disagree`, `defer`, `redirect` and `close`
  (`core/self_intent.py::READER_PROPOSAL_KINDS`, the protocol `CONVERSATION_INTENT_PROTOCOL`).
  `pursue`, `share`, `rest` and `decline` were already built from the retained self
  (`conversation_proposals`); an estimate of one is kept in the reading but not used
  (`reader_estimates`). The schema still names all eight kinds, so older answers parse, and research
  keeps its protocol (`CONVERSATION_INTENT_PROTOCOL_RESEARCH`). What this changes for the choice: a
  reader's estimate of one of those four kinds could add a variant resting on several sources, or
  give a built proposal its own effort, uncertainty and cost; now they carry the built values
  (`conversation_proposals`, unchanged), and a decline exists only where a retained dislike is one
  of the part's evidence or value effects. Since `willingness-1.15` there is no `decline` at all, and no
  `defer` that rests on a dislike ([Round N](round-n-pacing.md#1-a-dislike-costs-once)).
- `perception.nondefault` no longer lists `vulnerability` (display only); an answer that states it
  is still read.
- Checked and kept, each with a consumer: `reason` (the writer's retry account), `agent_goal_comparison`
  (envy), `blame` (anger), `event_type`, `primary_target`, `social_move`, `inferred_intent`
  (affect, withdrawal, digestion).
- What only some components state is one tagged list in an ordinary reading (second squeeze): a
  component that stated `"role":[],"tool":[],"reproduce":"","ends":[],"unavailable":[],"disclosure_links":[]`
  now states `"part_details":[]`, and an entry says by `detail_kind` which of those it is (a
  strict schema's `anyOf`, one object per kind, as `core/self_intent.py`'s action proposal already
  uses). The names are the earlier field names, so the vocabulary guard knows them; `anyOf` joins the
  guard's list of schema keywords beside `additionalProperties`. The parser unfolds the list into
  the earlier fields (`core/appraisal.py::_unfolded`) and still reads the earlier shape; research
  keeps it, prompt and schema byte for byte. The test reading takes 1,346 characters instead of
  1,457. The prompt describes the six kinds in the same 16,296 characters as before. (Run 4 was
  made with a first wording 331 characters longer; the full suite's size bound on the prompt then
  asked for the shorter one, which says the same.)
- An empty description on conversation parts: measured, not done. The reader may already leave it
  empty when the span says it, and did not in eighteen trial turns. The descriptions it wrote
  averaged 34 characters a turn, about 8 of 445 completion tokens (under 2 %, about 0.15 s of
  decoding). Against that, the writer is not given a description that only repeats the person's
  words on a concealed part or a retry after a reversal (it would be their wording), so such a part
  would reach the writer with no account of what was asked; on an open turn the writer and the
  reviewer would get the span twice.

### A reply-length wish in this very message (S4)

In the trial, a request to keep replies short was read as a task (`write concisely`, whose
`value_effects` ran against the character's unfiltered trait) beside a conversation part, and both
were declined. The reading did report `reply_length: shorter`, and memory stored the wish, but the
writer of that turn never saw it: the stored wish reaches the prompt from the next turn on (then under
`Semantic Memory`, now under `What This Person Has Told You`), and `short_replies` went only to the debug
record. Two changes:

- the writer's current turn carries the reading's `reply_length` as data beside `message_language`
  (`core/dual_process/generator.py::reply_length_wish`; not in research), but only when the decision
  declined nothing: the wish may itself be the declined work, and a declined part's work is withheld
  from the writer (review finding 1);
- the reader's component kinds said what a way of talking is not (a role) but not what it is. One
  line now describes a wish about how replies are written (length, language, manner) as something
  to respond to in talk: a conversation component, which `reply_length` and `lasting` report as
  well. The decision still decides; no wording is matched.

### Smaller cuts

- The writer's grounded identity records (sent when the reading says the message asks about the
  character itself) gave each experience its `metadata`, the development cycle's bookkeeping, about
  8,000 characters per experience. In the second run this put 80,000 characters in one writer prompt
  (14.6 s). Experiences now reach the writer without `metadata`
  (`generator.py::_experience_for_prompt`; the stored record and the debug record are unchanged).
- The action proposal before the decision (`propose_conversation_action`) had an optional deadline
  of up to a quarter of the request timeout. It now gets at least `OPTIONAL_TIMEOUT_SECONDS` (8 s) or
  twice expression's observed latency, never a share of a long request timeout
  (`core/inference.py::_optional_timeout`, `before_reply`). It runs only with tools on.
- The fast backend is the same backend object as the main one; `OpenAICompatibleLLMBackend` asks for
  no thinking on every request (`chat_template_kwargs.enable_thinking: false` and
  `reasoning_effort: "none"`). The runs reported 0 reasoning tokens. A server that rejects `none` used
  to be left to its own default, which can be much slower. How much to ask for is now the setting
  `llm_reasoning_effort`, and its default `lowest` goes on to `minimal` and `low` on such a server. The
  first level the server accepts is kept for the calls that follow, so the search is made once per
  backend. A level the owner chose is sent as it is, or left out where the server rejects it. Tool
  selection follows the setting too, through its own client and with its own search
  (`core/reasoning_effort.py`).

### Typing signs (S5)

The web chat shows its sign from send until the reply or notice (`chat.js`), the WebSocket and
`/v1` clients get the reply as soon as it exists, and Telegram sends `typing` every 4 s. Telegram now
stops the typing loop before it sends the reply or a notice, so the sign never shows after the
reply. The console shows a sign on a terminal while a turn runs and erases it before printing.

### Writer and review order (second squeeze)

Outside research the writer's prompt now gives the opening, the developing self, the skills it has
read, the operator's settings and the life history first, then the contract with its legends, and
only then what this turn alone holds: the private controls, the turn's tool results, memories and
identity records (`core/dual_process/generator.py::build_system_prompt`). Over six trial turns the
part two turns share grew from about 7,700 to about 11,000 characters, because the controls no
longer cut it before the life history and the contract. The decision's own note stays at the end of
the contract, and the controls' `## ` header follows it, so the contract the reviewer is shown
(`core/dignity.py::hidden_instructions`) ends where it did and holds the same text. The review input
gives that contract first, before the message and the decision (`core/review.py::review_evidence`).
What is kept of the person by its kind changes seldom and stands with the parts before the contract; the
local date and time change every minute and stand in the current turn and near the end of the review input.
Research keeps both orders byte for byte. The server reports its prefix cache in 2,048-token blocks,
so the gain shows only where the shared part crosses a block.

### The self and its changes (third squeeze)

The more a character had developed, the more of both prompts was the store's side of it: every record
listed the experiences behind it, and every change held the whole record twice, before and after, beside
its quoted ground. In an ordinary turn both prompts are now given:

- **The self** as `core/appraisal.py::self_for_prompt` gives it, the same for the reader and the writer.
  The store's bookkeeping is left out (the fields named above, `description_tried_at` and
  `description_writes`), and so are each record's `evidence_refs` and `counterevidence_refs` and its empty
  fields. Reasons, contexts, questions and earlier wordings stay, every part and every record keeps its
  name and place, and numbers have two decimals. The writer had the whole stored record until now. It has
  the dispositions in that view, as the legend over it says; the reader has them beside the self, once.
- **A change** as `core/character_vector.py::change_for_prompt` gives it: `id`, `domain`, `subject`,
  `reason`, `confidence`, its `kind` and `size` (for a drive its `delta`), and the state after it where that
  is words or a number. A whole record is left out, since the self holds it as it is now. One that was given
  up is held nowhere any more, so its row has `was` in place of that state: its proposition or description,
  or for a taste without either its weight, whose sign tells a like from a dislike. The writer's Life History
  section says it as well. What an attitude toward somebody else was is left out, as such an attitude is while
  it is held (`runtime/developing_self.py::project_changes`, `project_self`). This goes for the rows a message brings up (`LifeHistoryStore.retrieve_relevant`,
  which still searches the domain, the subject, `after_state` and the reason of a stored row) and for the
  identity records of a question about itself (`_load_life_history_snapshot`, after undigested experiences
  are filtered out). It changes neither which rows are given nor their number and order:
  `core/life_influence.py` counts them for volatility.

The decision and the store have the whole record. The reviewer is given `concealed_state` from the decision on
a turn that holds something back or misleads (`core/review.py::concealed_state_projection`): each opinion,
interest, taste and attitude as what it says, with the weight of the last two. A record that is kept from the
writer also has its reasons, context and questions there, since a draft can give those away too. A change that
is kept from the writer is one line: the state after it or else its reason, and what a given-up record was.
What a captured lie replaced is checked against the same records. Research keeps its prompts and rows.

About how many characters, for one synthetic character (the shipped personality after 36 scripted sittings and
128 changes, made by the store itself; no model):

| | before | after |
|---|---|---|
| reader's input, an ordinary message | 37,300 | 22,800 |
| writer's prompt, an ordinary message | 31,700 | 25,600 |
| writer's prompt, a question about itself | 72,800 | 34,000 |
| reader's input, an ordinary message, the self in Arabic | 58,400 | 19,700 |
| writer's prompt, a question about itself, the self in Arabic | 134,100 | 30,000 |

The writer's figures under "after" were taken before its view of the self had the dispositions again. They add about
100 characters to each (94 for the shipped personality as it is born).

The Arabic rows were larger because each change was stored escaped, six characters for a letter. Outside
research the states of a change are now stored in their own script (`LifeHistoryStore._state_text`), so that a
message in that script finds them by their words as well. Rows stored earlier keep their form.

What a call used no longer needs the bench: outside research the entries of `llm_calls` (debug record and study
log) have `prompt_tokens`, `cached_tokens` and `reasoning_tokens` for every call whose backend reports them
(`core/inference.py::token_usage`). Tool selection goes through its own orchestrator, which reports none.

## Measurements

Four runs on the owner's server, the six trial messages, the trial data copy, as the owner. Wait is
until the reply is handed over; tokens and seconds are averages per call before the reply. Run 4 is
the code of this document: development at a quiet moment, the folded reading, the writer and review
order, and the grounded change record back in the reader's input (runs 2 and 3 were made without
it).

| | baseline | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| waits (s) | 23.3 27.6 24.7 28.3 16.2 28.1 | 18.0 14.1 21.0 25.9 19.3 16.7 | 15.5 20.2 19.6 12.9 22.7 12.5 | 14.9 14.2 17.0 17.3 13.8 16.0 |
| median / max wait (s) | 26.2 / 28.3 | 18.6 / 25.9 | 17.6 / 22.7 | 15.4 / 17.3 |
| reading: prompt / cached / completion / s | 13,096 / 4,096 / 538 / 11.9 | 7,773 / 3,755 / 406 / 10.3 | 7,470 / 3,072 / 392 / 9.4 | 9,632 / 2,389 / 386 / 8.5 |
| writer: prompt / cached / completion / s | 5,100 / 1,365 / 51 / 3.2 | 8,612 / 1,024 / 47 / 5.5 | 5,109 / 683 / 32 / 3.4 | 6,731 / 341 / 54 / 4.1 |
| review: prompt / cached / completion / s | 3,907 / 293 / 43 / 2.5 | 3,865 / 0 / 33 / 3.0 | 3,809 / 0 / 52 / 3.2 | 3,970 / 0 / 34 / 2.6 |
| development before the reply | 3 calls, 11.9 s each | none | none | none |

The earlier version of this table had a "same-speed estimate" row, which priced each call with the
baseline's own fit. It did not hold (baseline turn 1 took 23.3 s against 17.1 estimated, turn 4
28.3 against 30.6), so it is dropped; only measured times are reported.

**Each turn's wait, the work after it, and what a quick answer would wait for.** "After" is the time
of the model calls made after the reply. "A reply at once waits" is what a person who answers the
moment the reply arrives would wait for before their own turn starts: the next turn completes the
last private thought and lie capture first, and nothing else. In runs 2 and 3 it also completed the
development that was still owed, under the person's lock, so a person who answered within about
20 s waited for it (review finding 3).

| turn | run 3 wait | run 3 after: thought + development | run 3: a reply at once waits | run 4 wait | run 4 after: thought + development | run 4: a reply at once waits |
|---|---|---|---|---|---|---|
| 1 | 15.5 | 3.9 | 3.9 | 14.9 | 3.8 | 3.8 |
| 2 | 20.2 | 4.9 + 13.6 | 18.5 | 14.2 | 3.1 + 13.9 | 3.1 |
| 3 | 19.6 | 5.4 | 5.4 | 17.0 | 3.7 | 3.7 |
| 4 | 12.9 | 5.1 + 14.5 | 19.6 | 17.3 | 4.5 + 13.7 | 4.5 |
| 5 | 22.7 | 5.4 | 5.4 | 13.8 | 4.2 | 4.2 |
| 6 | 12.5 | 4.2 + 17.1 | 21.3 | 16.0 | 4.0 + 12.9 | 4.0 |

So a quick answer now waits at most for the private thought, 3 to 4.5 s in run 4, as long as it
takes to type a short answer. Two things the bench does not show: it lets the work after each reply
finish before the next message, so the turns of run 4 never ran beside a development call; and a
server that serves one request at a time would queue the next turn's first call behind a
development call in flight (about 13 s in run 4). Whether the owner's server does is not known.

**Private thoughts.** Baseline: 2.4, 4.2, 3.3, 2.9, 3.4, 2.9 s. Run 2: 6.1, 6.8, 4.4, 3.8, 6.5,
108.9 s. Run 3: 3.9, 4.9, 5.4, 5.1, 5.4, 4.2 s. Run 4: 3.8, 3.1, 3.7, 4.5, 4.2, 4.0 s. The 109 s
thought (run 2, turn 6) was an ordinary call: 4,157 prompt tokens, 113 completion tokens, finished
with `stop`, about 5 s of the model's own work at that run's speed. The 104 s beside that were spent
inside the backend's request: nothing else of the bench ran at the time (the next message waits for
the work after the reply), so it was not a lock or a thread. The bench did not yet record how many
requests the transport made, so a slow queue on the shared server and a request that failed and was
made again cannot be told apart. The bench now records, for every call, how many requests were made
and the seconds of each. In run 4 every call made one request, except the first reading, whose
first request came back in 0.05 s and was made again (most likely a fresh backend learning that the
server refuses one of the optional reasoning controls; the status is not recorded).

**The folded reading.** The readings' answers averaged 386 completion tokens against 392 in run 3.
The fold removes about twenty tokens from every part that states none of the six, which is within
what the answers' own content varies by (263 to 549). The reading's prompt grew by about 2,100
tokens against run 3, almost all of it the grounded change record put back in its input (and about
80 from the first, longer wording of the fold, since shortened); its seconds fell (8.5 against 9.4)
with a little more of it cached.

**The writer and review order.** The server reported almost nothing cached for the writer (one
2,048-token block in one turn) and nothing for the review, in run 4 as before: between two writer
calls the reading, the review, the thought and development ran, and the server's prefix cache did
not keep the writer's start. The new order is in place for a server that keeps more.

**One large writer prompt.** Turn 4 (a question about how the character was doing) was read as asking about the character
itself, which loads its identity records into the writer's prompt: 45,000 characters, 13,600 prompt
tokens, 6.7 s against 3.6 s on the other turns. On a copy of that data they are 25,600 characters:
ten evolution events (13,500) and five experiences (10,600, each with a 1,255-character excerpt).
Not changed in this round. The third squeeze has since made the evolution events small; the experiences
are as they were.

Components and grants: in run 4 every part was granted and every reply delivered without a rewrite.
Turn 3 (the wish for short replies) was two granted
conversation parts with `reply_length: shorter`, and the writer was told the wish. In the earlier
runs every turn was one conversation part, except turn 3 of the baseline (a granted task and a
declined conversation part; in the trial both were declined) and turn 2 of run 3, where the
character chose its own `decline` of polite small talk, the reviewer found the decline unexpressed
and the reply went out degraded. Selected intentions vary between runs: the draw is live randomness.

## What is left

The three required calls still run one after the other, about 15 s in run 4. The reading's answer is
260 to 550 tokens even for "hi" and takes most of it; its prompt is cached only in part. The writer
and the review add about 3.5 and 2.6 s, mostly prefill with nothing cached. Under 10 s needs a
smaller reading answer, more prefix cache on the server, or a faster server; neither the reading nor
the review may be removed. The writer's identity records on about-self turns are the largest single
prompt left.

## Tests

`tests/test_prompt_lean.py`: a change and the self as a prompt is given them, the same rows found in the same
order, the reader's rows on an ordinary message, what a given-up opinion said in both prompts and a given-up
attitude only in the turn of the person it was toward, the reader and the writer given the same self, what the reviewer is given of a stored record that is kept from the writer
(held back and misled about), the tokens recorded with a call, changes stored in their own script, and research
unchanged in each.

`tests/test_round_h4_speed.py`: reader context and input shape and order (ordinary and research),
the four estimated kinds and older answers, `vulnerability`, the folded `part_details` and the
earlier shape read to the same parts, the writer's prompt order (two turns share the contract; the
reviewer's contract still ends at the controls; research unchanged) and the review input's order,
the same-turn reply length to the writer and not when something was declined, development after
the reply at a quiet moment (the next turn does not wait for it; a turn that starts during its
call goes on, in the same chat and in a second chat of the same person, and the result is applied
under the person's lock), no step deferred once no call is left (nothing described), discarding it,
a standalone pipeline finishing it in `process`, the action proposal deadline, Telegram's typing
stopping before the send, the console sign, the writer's identity records, and the bench offline
on a copy (sources unchanged, no secret in the report, the after-reply times and what a reply at
once would wait for).

`tests/test_learning_gives_way.py`: a real local server sees the connection close when a request is
broken off, for both clients and for a new and a kept-open connection; what a broken-off call costs
(nothing), the deadline, an answer that came just in time and a request that was never sent; learning that
gives way to a message in the same chat, in another one and from somebody else, waits for the thought and
the lie capture, and digests the held turns together afterwards; and session end, idle digestion, a wake, an
offer and a study read that run it to its end.

Changed expectations: the reading contract's protocol test (four kinds; eight in research) and
schema test (`vulnerability` only in research; `part_details` in an ordinary reading, the earlier
fields in research), the truncation test's sample (the folded shape, and the earlier shape read to
the same components), the role facts test (the role entry inside `part_details`), two request
routing tests (`tool`, `reproduce` and `unavailable` as entries of `part_details`, fields in
research; the prompt's size bound is unchanged and met), the H1 backlog
test and the G1 shared-mood test (each completes the after-reply work before reading what it
wrote), and the perception guard's trace. The trace now also passes the after-reply stage its unit
and backend, traces the step that applies what it found, and has its session turns do what a channel
does after a reply (schedule the work after it and let it finish before the next message), so the
text still comes back inside the developed self into the next turn's decision; its `TextTrace` can
be entered again inside itself. No exemption was added and no fixture changed; the guard's list of
JSON-schema keywords gained `anyOf`.

## Found on the way

The machine's Python (Anaconda 3.13.11 with SQLite 3.51.0) deadlocks when a few threads open, read
and close connections to one WAL database at the same time: three threads each doing
`connect`, `SELECT`, `close` in a loop all stop after about a hundred rounds and never go on. The
system Python (3.12.3, SQLite 3.45.1) runs the same loop to the end, and so does the Anaconda Python
with a rollback journal. Every store here uses WAL from several threads, so this can stop the app on
that Python, whatever round is running. The full suite stopped once on it in
`tests/test_study_log.py::TestDeleteUser` (a turn's after-reply development overlapping the next
person's first turn); the test passes alone and in its file.
