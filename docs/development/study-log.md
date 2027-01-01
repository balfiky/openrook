# Study log

The study log is the owner's record of what truly went on inside the character each turn: what it
read, what it decided and why, what was left to chance, and what it said. It exists so the owner can
study the character later. The character and ordinary chat users never see it, and nothing that
builds a prompt reads it.

## The store

`<data_dir>/shared/study_log.db` (`core/memory/study_log.py`, class `StudyLog`). It sits beside the
other shared stores. Every session writes to the same file (WAL mode, one-second busy timeout). A
pipeline persists its log only when its own database lives under the runtime's data directory (a
session). Direct library use and tests keep the log in memory and never write under `data/`.

The log never breaks, blocks or delays a turn or a session start. A file that cannot be opened or
written is replaced by an in-memory log for that session (the reason is logged), a busy file skips the
write, a record that cannot be serialised is stored as text, and a failing counterfactual is recorded as
unavailable. Deleting a user (`DELETE /v1/users/{platform}/{user_id}`) also deletes that user's entries
(`relationship` column) and reports `study_entries_deleted`.

One table, `entries`, one row per turn:

| Field | Meaning |
|---|---|
| `entry_id` | Opaque id of the entry. |
| `kind` | `chat_turn` (a reply to a person), `own_activity` (an independent decision) or `development` (development that happened when a session ended, outside any turn). New kinds can be added without a schema change. |
| `person`, `turn_id` | Whose turn, and the pipeline's turn id. Own activity: `wake:N` with person `self` for a wake of its own life, `own:N` with the person's name for a message of its own ([Phase 5](phase5-own-life.md)), `self:N` in research mode. |
| `created_at`, `updated_at` | Written when the decision is committed; updated when the turn is delivered. |
| `status` | `committed` (decision made, turn not finished) or `complete`. |
| `user_input`, `reply` | The message and what was delivered (empty until complete). |
| `declined`, `self_initiated`, `noise_changed` | Filter columns, derived when the entry is written. `noise_changed` is null when no counterfactual exists. |
| `openness` | Summary openness for the turn (`open`, `hold_back`, or `mislead`; [Phase 6](phase6-openness.md), [Round E1](round-e1-openness.md)). Under `willingness-1.7`, `held_back` and `misled` boolean flags record whether **any** component chose `hold_back` or `mislead`, so mixed turns match both filters while older entries still match via `openness`. Empty for an entry written before the choice existed. |
| `thought`, `thought_status`, `thought_reason` | The character's private thought about the moment before replying or acting (`core/thought.py`); whether there is one: `written`, `missing` (asked for and not obtained, or `not written` if stopped before deferred completion) or `not_due` (not asked for, as in research mode or an unchanged `nothing` wake); and why not. Empty for an older entry. |
| `record` | The full turn record (JSON), the same content the old relationship events held: input, perception, reading, frozen decision, delivery outcome, attempts, reviews, model-call telemetry, timings, state after, and (outside research mode) the [mood and the relationship](#mood-and-relationship); plus (outside research mode) `images_attached` and `images_as_read` when images came with the message: how many, and what the reading said they show, never the images; plus (outside research mode) `chosen_lies` and `lie_capture` when a delivered, reviewed reply kept a chosen lie, and `lies_marked_known` when the person showed they caught a prior lie. |
| `counterfactual` | See below (JSON, null for migrated entries). |
| `source_key` | Unique key of entries moved from relationship memory; null for live entries. |

An entry is written when the decision is committed, before any work runs, so a turn that fails midway
still leaves what was decided. In ordinary chat turns the pre-reply thought snapshot is captured at
commit time, the entry starts as `missing` (`not written`), the reply is returned to the person first,
and the thought attaches to the same entry right after (or before the next turn, session end, close, or
study read); own-life moments write the thought at commit time as before. The entry is completed after
delivery and updated with the thought once it finishes.

The thought is stored here and nowhere else: not in a reply, a chat response, the debug record, the
conversation, a memory or a prompt. The four newest columns are added to an older file when it is
opened; its entries stay readable.

## Development

A turn's record carries `self_development` ([Phase 4](phase4-development.md)): whether an episode was
digested after the reply, and one line per item the digest proposed (`steps`) with its lane (`fast`
or `slow`), its sitting, the record it said it was about (`record` as answered, `matched` when that
was a shown id), whether it was for or against the record (`side`), what became of it (`accepted`
with `kind` and signed `size`, `waiting_for_a_second_experience`, `no_change`, or `rejected` with
`reason`), which fields the digest gave (`given`), whether the quote was something said to it or its
own reply (`quoted`), `matched_by: key` when a "new" item used a record's exact name, and the
experience it belongs to. A rewrite of its own description or a refused one
(`description`), an older episode digested late or given up on (`backlog`), undigested turns handed
to Life History (`handed_on`) and waiting episodes that were let go (`dropped`) are in the same place.
Development at a session's end has no turn, so it is written as an entry of kind `development`
(`StudyLog.note`) with the same content. Own-life `pursue` and `reflect` entries also record
`self_development` (what was read during a pursuit or what subject a reflection thought over, and
what, if anything, changed). The owner page "How it has changed" reads `GET /study/development`:
born as, now, and the experiences behind each change.

When development moves a setting the mood follows from (`calm`, `warm`, `attachment` or `forgiveness`),
`self_development` also holds `mood_profile`: the profile `before` and `after`, each with `home`, `gain`
and `half_life_hours` ([Round M](round-m-mood.md)). A learning cycle records the same.

## Mood and relationship

Since `willingness-1.14` an entry says what the moment did to the mood, and how things stood with the person
when the character decided. No decision and no prompt reads them back.

| Block | Where | Fields |
|---|---|---|
| `mood` | every turn, wake, message of its own and offer | `valence_before` (once the time since the last moment has passed for it), `valence_after` (when the entry is completed), and the profile it was lived by: `home` (where valence rests), `gain` (how far an event moves it), `half_life_hours` |
| `relationship_state` | turns and messages of its own | `injury` and `grievance` with the slow part of each (`h_tail`, `r_tail`), `pace` (how fast both fade with this person), `trust`, `closeness`, `resentment`, `scrutiny` |
| `people` | a wake | for each person it weighed, among the rest: `h_tail`, `r_tail`, `pace` and `closeness`, and since `willingness-1.15` `time_apart`: how far the time since they last spoke had made room for casual talk ([Round N](round-n-pacing.md#3-talk-for-its-own-sake)) |

These entries hold no energy: neither in the decision's state nor as used up. An entry written earlier, and
research mode, keep the fields they had.

## What a part was declined for

Since `willingness-1.15` the frozen decision in a record says for each part the character chose to decline what
counted against it: `declined_for` on the component, the heaviest first, and an empty list where nothing but chance
did, that is where [the counterfactual](#the-counterfactual) takes the part on
([Round N](round-n-pacing.md#what-a-part-was-declined-for)). The Study page shows it beside the part, in the column
"Declined for". Two more fields are in a decision only when they say something: `state.time_apart` on a message for
its own sake that was written soon after they last spoke, and `interest_left` on an interest in the person that it has
already taken in the conversation. A decision written before has none of the three.

## What a wake could have come to

A wake's entry lists every option it priced (`options`). Outside research mode each of them also says what it
was worth over doing nothing (`core/own_life.py::worth_over_nothing`), beside the figures it always had:

| Field | Meaning |
|---|---|
| `worth_over_nothing_without_draw` | before chance: the option in the same decision made again with no random element |
| `worth_over_nothing` | after chance, with the draw the decision was made with |

Doing nothing is worth what the moment is worth with no option in it. Nobody is being spoken to in a wake, so
chance enters the worth of an option and never that of doing nothing, and the difference between the two fields
is what chance did to that option. An option above 0 beats doing nothing, and the greatest one is what the wake
takes. `null` stands for an option that could not be taken. Working it out calls no model and changes nothing;
an entry written before has neither field.

The Study page shows them as a table, "What it could do, and its worth over doing nothing", with doing nothing
as the row at 0 and the chosen one marked.

## The counterfactual

A decision keeps its random element: the draw (one number in [-1, 1] per stance act, request
component and own intention), where it came from (`system` for real randomness) and the bound that
scaled it (`TurnDecision.draw`, `.draw_source`, `.noise_bound`, all in the stored record). See
[Phase 3](phase3-whole-personality.md#3-real-spontaneity).

`core/study_record.py::counterfactual` re-runs the pure `decide` of `core/willingness.py` on the
decision's own recorded inputs with the noise bound at zero. No model is called and no behaviour
changes. `core/study_record.py::replay` re-runs it with the stored bound and draw and returns the same
decision, field for field. Both go through `decide_from_record`, which rebuilds every input from the
stored decision record alone, so a study entry is enough to reproduce its turn. `draw_source` is
`system` for real randomness, `seed` in research mode, `injected` when a test supplied it. The entry
records:

- `draw`, `draw_source` and `replay_matches`: the stored draw, its source, and whether replaying it
  gave the identical decision (null for a turn stored without a draw);
- the outcome with and without the random element (grants, declines, silence, selected intention,
  utility, stance) and the stance shift;
- `noise_changed_outcome` and `changes`: which grants, silence, intention or openness the random element
  flipped;
- `openness` and `openness_parts`: turn-level summary plus (`willingness-1.7+`) per-component openness
  breakdown — component id/kind/description, whether it is an execution part, chosen vs no-draw choice,
  the part's draw, each reason that weighed (reported fact and contribution), honesty price, checkability
  price, scrutiny price, and (`willingness-1.8+`, when a standing lie bears on the part) `coming_clean_price`
  and `keeping_up_lie_discount` — all computed from the recorded decision with no model call;
- per request: willingness, margin with and without noise, the random amount, and the three terms
  that weighed most (by absolute value, noise excluded);
- `noise_changed_stance` and `stance_shift_max`, apart from the grant/silence/intention flag: the
  random amount moves the stance a little on almost every turn, so this says by how much, not whether;
- the leading terms of the stance (`relational_leading_terms`) and of the character's own choice, taken
  from the noise-free run, so the random amounts are not among what "weighed most".

`self_initiated` is true for an independent activity or a selected intention other than closing the
conversation. `self_acted` (`willingness-1.9+`) is true when the character chose an action of its own
accord (`selected_intention.kind == "act"`), filterable on the Study page ("Acted of its own accord")
and via `GET /study/entries?self_acted=true`, `/study/counts`, and `/study/export`. Turn records then
carry `self_action` with the proposal, source state, price terms, draw, no-draw counterfactual,
permission decision, receipt, and openness / whether it told the person.

## Moved out of relationship memory

Older versions saved each turn's record as two `relationship_events` rows (`decision_committed`,
`turn_decision`), which then appeared in the prompt's recent relationship events. A pipeline now moves
them on start, per relationship database:

1. rows are paired by `related_key` and inserted into the study log under
   `migrated:<database>:<old row id>` (`INSERT OR IGNORE`, committed);
2. in one transaction the compact record of which work was granted or declined (what a later turn may
   read back about files) is kept in `relationship_memory`'s `action_decisions` table, and the old rows
   are deleted.

Repeating it, or restarting between the steps, inserts nothing twice and finishes the removal. A
migrated entry has no counterfactual (its decision cannot be re-run from the stored form). An entry
written before draws were kept has a counterfactual without `draw`; it opens as before, the page
says that no draw was stored, and `replay` refuses it. Live turns
write to the study log only; `recent_events` no longer returns decision records even from an unmigrated
database.

## Who can read it

There are two tokens. `api_key` is the optional chat token (open when empty). `owner_token` is required
for the owner area: it is generated during setup (shown once), on start for any install without one where
setup is complete, a character is living or has lived, or the configuration is not the untouched default,
or on the first refused owner request if a running install has the setup window closed with no token. It
never falls back to `api_key`, and an empty `owner_token` never opens the owner area. The chat token is
always refused in the owner area, and the owner token is not accepted for chat when `api_key` is set.
Only while setup is not marked complete and no character is living or has lived are the routes needed by
the browser setup wizard reachable without a token. The owner token can be rotated
(`POST /admin/owner-token/rotate`) or replaced in Settings, never cleared.

The owner area:

- `/study/development`: how the character has changed (born as, now, each change with its experience).
- `/study/*`: `entries` (filters `declined`, `self_initiated`, `noise_changed`, `held_back`, `misled`, `kind`, `person`, a
  `before_time`/`before_row` cursor), `entries/{id}`, `counts` (delivery and failure counts over a chosen span,
  no model calls), `lies` (per-person list of recorded lies — what it told each person against what was true,
  with `?person=` and `?include_known=` filters, backing the Study page panel), `export` (streamed JSON download) and
  `last-turn`. The Study page is part of Settings (`/settings#study`; `/study` redirects there).
- `/admin/*`, `/debug`, `/config`, `/session/end`, the standalone debug port, and the evaluation, backup, skills, life and research routes.
- `/v1` routes that expose internal state or manage sessions: sessions list, snapshot, reset and end,
  persona, profiles, memory, soul, tools, config and user deletion; and `include_debug` on `/v1/chat`.
- `/admin/session/end` and `/v1/owner/sessions/end` return the full digest.

Chat routes use `api_key` (open when empty): `/chat`, `/ws`, `/v1/chat`, `/session/history`, `/chat/inbox`,
and `/chat/inbox/ack`. They return the reply only. The chat page loads `GET /chat/status` (character name,
readiness, whether setup is needed — no auth, nothing else) instead of owner routes.
The pages' HTML shells are static; their data needs a token. Owner pages keep `owner_token` in
`sessionStorage` (`openrook_owner_token`) and never fall back to the chat token.

Telegram: `/why`, `/state`, `/debug`, `/status`, `/mental`, `/mood`, `/persona`, `/memory`, `/loops`,
`/repair`, `/new`, and `/reset` run only in the owner's private chat (`owner_chat_id`). In groups they
produce no inner state even when sent by the owner, and `/help` / `/start` list owner commands only to
the owner in private.

## How evaluation tools read records

`GET /study/last-turn?user_id=&chat_id=&platform=` returns `{"entry": <study entry or null>, "debug":
<the full turn record the chat response used to carry>}` for one live session. Each entry carries the id of
the pipeline that wrote it (`source`) and its own turn id, and the route pairs the session's pipeline with
the turn id of its last record, so chats and platforms never mix. An unknown session is a 404 and no
session is created. (The pipeline does not know the session manager's key, so the pipeline's instance id
stands in for the session key.) Tools pass the owner token with `--owner-key-env` (default
`OPENROOK_OWNER_TOKEN`; it falls back to the chat token). When the record cannot be fetched the payload
says so in `owner_record_unavailable`. `openrook_tools/roleplay_eval/api.py` and
`openrook_tools/heldout_eval/runner.py` call it after a `/chat` whose reply has no `debug` and merge the
record into the payload, so their analysis code is unchanged. A server that still returns `debug` in
chat is used as it is.

## Never a prompt input

`tests/test_study_log.py` writes a marked entry, runs a turn with a backend that captures every
prompt, and checks the marker never appears. The pipeline writes turn and activity entries.
Life History writes ordinary learning cycles, which the owner can open in Study or Changes.

## Known side effects on behaviour

- The reply prompt's recent relationship events no longer include decision-record lines. That is
  intended: they showed raw record JSON in place of real events.
- Digestion looks at the same number of recent relationship events, but now all of them are real, so
  ruptures and repairs stay in its window longer and recurring tension can be detected more often.
- The end-of-session "memories written" count is lower by two per turn (the two decision events were
  counted as memories).
- What a later turn reads back about earlier file grants and declines comes from the small
  `action_decisions` table of relationship memory (no user text), not from the study log.
