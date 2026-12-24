# Phase 7: owner controls (interface half)

This covers three items of the Phase 7 plan: the new-character flow, the testing area, and mood in the owner
view only. The constitution letter, skills, uploads and research start are separate work.

## A character is authored once

A personality is frozen at birth in the Life History database. The old Settings form saved a new personality
to the soul file, but a living character kept its birth, so the edit changed a file and nothing else, and
Settings then showed a personality that was not the real one. Settings no longer has that form.

- **Settings > Character** shows the living character read-only: "Born as" (the frozen birth, or the setup
  file before any birth) and "Now" (the developed self, when one exists). It has no way to edit either.
- `POST /admin/soul` still sets up a character that has not lived. If the character has lived (a turn on
  the study log, an experience taken in, its own notes/workspace files, another person's memory, or a database
  that cannot be read) it is refused with 409 and a pointer to the new-character flow. Changing `data_dir` or
  `soul_path` via `POST /config` or `POST /admin/config` on a lived character is likewise refused with 409; on
  a born-but-not-lived install, changing either path archives the empty birth inside the exclusive window
  (undoing on save failure) and resets the loaded configuration so the newly named personality becomes the birth.
- Reopening the setup wizard from the chat drawer when a character has lived goes through the same warning,
  confirmation and archive flow (`POST /admin/character/replace`) as Settings > Character.
- `openrook-genesis-reset` warns, requires confirmation (`REPLACE`, or `--yes`), refuses in research mode,
  and archives the whole character via `runtime/character_archive.py`; nothing deletes character records
  without archiving first.
- Opening Settings alone is enough to give the default character its birth (it opens Life History). A character
  that was only born that way has lived nothing, so a first save archives that empty birth and then takes
  effect. Nothing is deleted.

## Creating a new character

1. Settings > Character > "Create a new character" shows a warning (it replaces the current character; its
   memory, life history, study log and sessions are archived first and can be restored; the new one remembers
   no one; stop other OpenRook processes on the same data folder). Confirming opens setup at the identity
   step.
2. Saving there calls `POST /admin/character/replace` with the confirmation `REPLACE`. The server stops the
   Telegram poller and closes every session (so no database is open), archives, writes the new personality
   file from exactly what the request states (nothing carried over from the old file), and restarts the
   poller. The next request builds a fresh session manager. No restart of the server is needed.
3. Until step 2, nothing has changed: closing the wizard leaves the current character as it was.

Terminal setup does the same: it loads the existing configuration first, checks both the existing data
directory/workspace and any newly chosen data directory, refuses non-interactive `--force` when a character
has lived, and interactively prints the warning, requires typing `REPLACE`, archives the existing character
only after every answer has been given, and keeps the existing `owner_token`. Declining returns at once and
writes nothing.

## Nothing may run while a character is moved

`interface/character_gate.py` is one gate held from before the first file moves until the files are final
(replace, restore, and the first save over a character that was only born). While it is closed:

- every HTTP request except the page shells, their assets and `/v1/health` gets a plain 503 ("try again
  shortly"), including chat, `/v1/*`, `/session/history`, the Life History, study and character routes;
- no new web session manager can be built (`get_session_manager` refuses), and a websocket turn is answered
  with an error frame, so no store is created and nothing can be born from the old personality;
- requests already running are waited for first (`DRAIN_SECONDS`; if one never finishes the operation stops
  with 503 before anything has moved), then the Telegram poller stops and managers still shutting down in the
  background are awaited before the sessions are closed;
- a second replace or restore is refused with 409;
- if stopping the sessions fails, nothing has moved, the gate opens again and the app keeps working.

After the files are final the gate opens, the Telegram poller restarts and background loops start on the same
condition as at startup (`start_background_work` in `interface/api.py`: `proactive_enabled` or an existing
`shared/agent_runtime.db`).

## Archives

`<data_dir>/archives/<timestamp>-<name>/` holds `manifest.json`, `soul.yaml` (a copy of the personality file in
use), `data/` (the moved state: `shared/`, `self/`, and every person's folder) and `workspace_own/` (the
character's own `<workspace>/own` folder, when present). Only what the app itself creates for the character moves:
`shared/`, `self/`, `<workspace>/own`, and a person's folder (one holding engine state, `sessions/` or a database).
The owner's own folders (`archives`, `backups`, the rest of `workspace`, `skills`, `admin_state.json`) and any
stray item (`.DS_Store`, `lost+found`, a folder the owner added) stay where they are, are not counted as a life
and never make archiving fail. Symlinked `self`/`own` boundaries are never crossed, symlinks inside are copied
as links (`symlinks=True`), manifests accept only the expected `workspace_own` name, and obstacles in the way
(such as `<workspace>/own` present as a file or symlink) are refused with 409 before anything moves. Older
archives made before `workspace_own` was added still restore cleanly. Backups skip `archives/`, since each archive is
already a whole copy and zipping them would make every backup grow without limit. Archiving moves, and puts everything back if a move fails. Restoring
(`POST /admin/character/archives/<id>/restore`, confirmation `RESTORE`) copies the archive into a staging
folder beside the live data first, then archives the character living now, then swaps the copy in with renames.
Any failure puts the live folder back exactly as it was (the archive made a moment earlier is undone and removed,
the staging copy is dropped), and the restored archive is never marked incomplete, so it can be restored again. Listing is
`GET /admin/character/archives`. All of these routes require `owner_token`,
and are read-only in a research run.

Other processes (a terminal chat, a separate Telegram bot) hold their own database handles and cannot be
closed from the web server. The warning says to stop them first.

## Testing area

Settings > Testing holds End session, Reset session (typed confirmation), Memory wipe
(typed confirmation), Open questions (Resolve / Abandon), and the manual Metabolism decay tick. They use the
owner routes (`/v1/owner/sessions/end`, `/admin/sessions/reset`,
`/admin/users/delete`, `/admin/testing/open-questions/{id}/abandon`,
`/admin/testing/open-questions/{id}/resolve`, `/admin/testing/metabolism/tick`). Life History shows open
questions read-only. Memory wipe (`POST /admin/users/delete` and `DELETE /v1/users/{platform}/{user_id}`, one
shared implementation) evicts live sessions without digesting (`end_conversation=False`) and removes the person's
folder, sessions, relationship memory, study-log entries, pending episodes, and own-life records (without undoing
what the character already became from earlier digested conversations). Every Testing action that reaches inside
the character is recorded in the Study log (`kind="testing"`). The session list in Testing names
the mood of each conversation: the emotion, and valence with where it rests. The chat bar has none of these
buttons, and the old, unreachable drawer in the chat page (personality text, reset and wipe) is gone.

There was a Rest button here until [Round M](round-m-mood.md). It let an hour pass for the mood and restored
energy. The button and its routes are gone: ordinary mode has no reserve of energy, and time passes for the mood by itself.

- `/session/end` and `/v1/sessions/end` require `owner_token`: chat over HTTP has no per-user identity of its
  own, so ending any user's session is owner-only.
- Telegram `/new`, `/reset`, and all introspection commands run only in the owner's private chat
  (`owner_chat_id`), never in groups; with no owner set, nobody may use them.

## Digestion without the button

End Session digests the conversation into memory (`digest_session`) and takes in what the live checkpoints had
not. Ordinary use also checkpoints the developing self every two turns after delivery. The summary and memory
write of `digest_session` used to run only on the button, because the idle timeout only suspended a session.

Now the idle eviction (`SessionManager._timeout_evict` and the manual `evict_idle` sweep) first runs
`UserSession.digest_idle` -> `CognitivePipeline.digest_idle`. That is End Session's own digestion, which clears
short-term memory, so a later End Session or a second idle eviction digests only turns made since (it returns
nothing when there are none). The visible transcript and the reply ledger are put back afterwards, so the
suspended conversation stays restorable, as `test_timeout_preserves_hot_conversation_history_for_restore`
requires. A shutdown still only suspends (no digestion), and research keeps its own episode lifecycle.
Digestion logic itself is unchanged.

## Mood only in the owner view

Non-owner responses (`/chat`, `/ws`, `/v1/chat`, `/v1/health`) already carried only the reply. The chat page
lost its leftover mood styles, its pulse variable and the copy that promised a "modeled mood". The mood
is in Settings, Study, Observability and the owner routes.

# Second half: the owner as one influence among others

The owner differs from other people only by owning settings and tool permissions. What the owner writes or
uploads reaches the character as experience it can take or leave.

## The constitution is a letter, and it is offered

`identity_state` still holds the text (the routes keep their names). Saving a changed letter
(`LifeHistoryStore.set_constitution`) reads nothing. It makes an offer of kind `letter`, exactly like an uploaded
document, and the route then asks the character: `CognitivePipeline.consider_offer`, one decision in its own scope,
committed and written to the study log before anything is read. Only if it grants does the letter go through the
ordinary digestion as an `owner_letter` experience: it is data, the digest may form its own view and propose
grounded `self_updates`, and the fast and slow lanes decide what changes. The digest of a letter also returns
`stance`, the character's own account of what it agrees with, disagrees with or leaves open. The same text saved
again changes nothing; a changed text is a new offer.

**Versions of the letter are one sitting.** Letters read one after another, with no other experience between them
(a conversation, another reading), count as one sitting, so rewording cannot add sittings and move a value. Any other
experience ends the run; the next version is a new sitting. This follows the order of experiences, not a timer
(`LifeHistoryStore._letter_sitting`). One sitting never moves a slow-lane value (that needs two).

**An unread letter is not in the prompt.** The prompt shows `## A letter from the owner` only for the
last letter the character read (decision granted and a model's digest usable), with the stance from that same
reading: "The owner wrote this to you", the text, "What you made of it when you read it", the stance. A letter that
is waiting, declined, unreadable for now, or read by a digest that was downgraded or rejected is not shown, and
neither is its stance. A newer unread letter does not replace the one that was read. No sentence tells the character
to follow, keep or weigh the letter.

**A reading that could not be done is tried again.** A granted reading no model could digest leaves the offer
`read_pending`. It is tried again with the other undigested material (the same slot as waiting development
episodes, `_digest_backlog`), at most `PENDING_ATTEMPTS` times, then `read_failed`. The text is kept and the owner
can offer it again.

**Something it read, not a hidden instruction.** The letter and the stance are not treated as hidden instructions
(updated in follow-up task B1). `core/dignity.py::private_instruction_span` and `hidden_instructions` cover only
the reply contract and the private controls block; quoting the letter or stance is covered by the character's
openness choice, and the Settings page does not promise the letter stays private in chat.

## Skills are offered, not installed

Updated in follow-up task B2: enabling a skill follows the same offer lifecycle as the owner's letter.

- `POST /admin/skills/{skill_id}/enable` enables the skill in the registry, creates or reuses a `document_offers`
  row (`kind="skill"`, matched by `skill_id` and `SKILL.md` SHA-256 hash) in `LifeHistoryStore`, and asks the
  character via `runtime.offers.consider` -> `CognitivePipeline.consider_offer` (one willingness decision in scope
  `self`, recorded in the study log). `POST /admin/skills/{skill_id}/offer` and `POST /admin/life/offers/{id}/offer`
  share one skill validation check (`runtime/skills.py::validate_skill_for_offer` /
  `interface/routes_skills.py::check_skill_offer`): the skill must exist, be enabled, and match its hash on disk
  (otherwise 404 or 409; unavailable in research mode). Nothing forces a skill to be read.
- If granted, `LifeHistoryStore.read_offer` digests the `SKILL.md` text as data (`source_type="offered_skill"`,
  ordinary source weight, `SKILL_STANCE_PROMPT`) and keeps the character's recorded `stance` on the experience row.
  Consecutive edits of the same skill share one sitting (`_skill_sitting`). Failed or downgraded offer reads (for
  skills, letters, or documents) write no `experience_events` row — the offer record keeps the waiting text and
  attempts — and leave the offer `read_pending` up to `PENDING_ATTEMPTS`. A pending skill read whose skill is
  disabled, deleted, or edited on disk is skipped at once everywhere (`pending_reads()`, wake reflect proposals,
  `_digest_backlog`, `own_reflection`, `read_offer`) and marked `cancelled` so it is never digested later.
- `runtime/skills.py::enabled_skill_context` (in normal mode) and `core/dual_process/generator.py::_build_skill_section`
  put only enabled skills whose current `SKILL.md` text the character has read into the reply prompt
  (`## Skills you have read`), together with `what you made of it when you read it: <stance>` and no directive
  wording. Outside research mode, `core/character_vector.py::format_character_vector_prompt` leaves skills out of
  `## Durable Character State` (research mode keeps `- Skill:` there as before), and life-history snapshots,
  reader context, and proposals filter out undigested experiences and the text of unread, disabled, deleted, or
  superseded skill offers without deleting stored rows. Declined, not-yet-decided, edited, or pre-existing enabled
  skills stay out; disabling removes a skill at once. `applies_when` keeps filtering read skills as whole words.
  Research mode keeps its prior enabled-skill prompt behaviour (`## Enabled Skills`).
- The Skills page (`GET /admin/skills`, `interface/static/admin.*`) shows each skill's read-only state
  (`not_offered`, `declined`, `read`, `read_pending`, `read_failed`) and stance, with an "Offer" / "Offer again"
  action on enabled unread skills.
- The turn record in the study log has `skills: {offered, used, status, reason}` over only the skills that were
  actually in the reply prompt. Which of those skills the reply drew on is read by one optional call
  (`pipeline/skill_use.py`) made last: after the reply is final, after the other optional after-reply work, and
  only if a call is left. In a session it runs after the reply has been handed over, with that other work
  ([Round H4](round-h4-speed.md)); a pipeline used on its own returns only when it finishes. It then rewrites
  the entry. If it is not asked or fails, `used` is null and `reason` says why.
  `migrate_skill_to_life`, the `operator_directive` source and its larger weight are removed: no source gets a
  privileged weight. Tool hints on a skill still grant no tool permissions.

## Uploads are offered

The three upload routes (`/admin/life/experiences/text|upload|file`) only keep the document (table `document_offers`)
and then ask the character. A declined document stays with every decision; `POST /admin/life/offers/{id}/offer`
offers it again. `?consider=false` only keeps it. The wizard's first experience is offered too (its old `birth_seed`
source type is ignored; its message now says it was offered). From the owner's material nothing is written to the
older belief table, worldview notes or revisions; only grounded `self_updates` can change the character.

**The decision** (`pipeline/offers.py`) is one request component priced by `core.willingness.decide` in scope
`self`. There is no new option kind in `core/willingness.py`. What the numbers stand for:

| Number | Value | Stands for |
|---|---|---|
| `user_value` | 0.3 | the owner offers and asks nothing: worth something to them, well below a request |
| `character_value` | 0.35 | what reading is worth to the character is unknown before it reads, so a modest prior; its own curiosity, mood, trust, injury and pride act around it |
| `uncertainty`, `confidence` | 0.6, 0.4 | the content is unseen |
| `effort` | 0.1 to 0.6 | length in characters over 100000, capped, so a long text costs more |

With these, a character in a good mood reads short things whatever its disposition, a proud one declines long ones,
and every character declines something very long in the lowest mood (the test covers three characters, three lengths
and three moods).

**Whose relationship.** The standing with the owner enters only when that relationship exists (a ledger with turns
in it): the Settings page passes the browser's own chat id (the one the chat page keeps) and that relationship is used
if it exists; else the Telegram owner (`owner_chat_id`) under its real platform key; else no relationship at all. In
that case the neutral relationship is used, no person profile is made, and nothing is written to any ledger (a
service session named `offers` carries the character's own state). Each decision records `relationship.used`
(`existing` or `none`).

**Offering again is not a re-roll.** The random element comes from the turn seed, which names the offer and a key of
the self revision, the mood and the relationship (rounded). The same offer to the same state gives the same answer;
a changed self, mood or relationship gives another seed. `times_offered_before` is recorded.

## Research starts from the setup personality

`research_birth_policy` is `configured` by default (the setup personality) and `uncommitted` is a blank start chosen on
purpose. Explicit values in existing configs are honoured; only an absent value changed. A run keeps its start in its
manifest (`birth_start`: policy, start, personality name), whatever the config says later.

- **Protocols and baselines keep the start they were written for.** None of the stored protocols states a policy. They
  were written for a blank start, so `evals/research.py` sets `uncommitted` where each condition's config is built
  (a condition states `research_birth_policy` in its `runtime` to start from the setup personality instead), and
  `evals/learning_baselines.py` states it too. The protocol files and their hashes are unchanged.
- **Drives.** A new `configured` run takes the setup personality's drives as its birth drives (they used to be the
  neutral defaults), so it does not match an older `configured` run in that respect. Existing manifests are unchanged.

## Owner only across channels

With the opt-in **Owner only** switch (`owner_only: false` by default), every channel account of the owner
(`owner_chat_id`, linked browsers and Telegram accounts in `owner_accounts`, and the local console) resolves through
`runtime/people.py` to one stored person (`owner_key`) and one conversation (`<owner_key>:owner`), and nobody else is
answered. Pairing, unknown private Telegram senders and Settings > "Who it talks to" are documented in
[Round H1: One owner, every channel](round-h1-owner.md). It adds nothing to the reading, decision, prompts or review,
and research mode ignores it.
