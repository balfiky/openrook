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
  the study log, an experience taken in, another person's memory, or a database that cannot be read) it is
  refused with 409 and a pointer to the new-character flow.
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

Terminal setup does the same: after the data directory is chosen it detects a character that has lived, prints
the same warning and asks. Declining returns at once and writes nothing. Accepting archives only after every
answer has been given.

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
use) and `data/` (the moved state). Only what the app itself creates is the character: `shared/` and a person's folder (one holding engine state,
`sessions/` or a database). The owner's own folders (`archives`, `backups`, `workspace`, `skills`,
`admin_state.json`) and any stray item (`.DS_Store`, `lost+found`, a folder the owner added) stay where they are,
are not counted as a life and never make archiving fail. Backups skip `archives/`, since each archive is
already a whole copy and zipping them would make every backup grow without limit. Archiving moves, and puts everything back if a move fails. Restoring
(`POST /admin/character/archives/<id>/restore`, confirmation `RESTORE`) copies the archive into a staging
folder beside the live data first, then archives the character living now, then swaps the copy in with renames.
Any failure puts the live folder back exactly as it was (the archive made a moment earlier is undone and removed,
the staging copy is dropped), and the restored archive is never marked incomplete, so it can be restored again. Listing is
`GET /admin/character/archives`. All of these routes are owner-only (`owner_token`, else `api_key`, else open),
and are read-only in a research run.

Other processes (a terminal chat, a separate Telegram bot) hold their own database handles and cannot be
closed from the web server. The warning says to stop them first.

## Testing area

Settings > Testing holds Rest (one hour), End session, Reset session (typed confirmation) and Memory wipe
(typed confirmation). They use the existing owner routes (`/v1/owner/sessions/rest`, `/v1/owner/sessions/end`,
`/admin/sessions/reset`, `/admin/users/delete`). The session list there is the one place that shows the
modelled mood and energy. The chat bar has none of these buttons, and the old, unreachable drawer in the chat
page (personality text, reset and wipe) is gone.

- `/rest` and `/v1/sessions/rest` now need the owner token: rest changes modelled mood and energy, so a chat
  user cannot use it. `/session/end` and `/v1/sessions/end` stay on the chat token (an integration may close its
  own conversation) and return only `memories_written`.
- Telegram `/new` and `/reset` run only for the user whose id is `owner_chat_id`; with none set, nobody.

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
lost its leftover mood styles, its pulse variable and the copy that promised a "modeled mood". Mood and energy
are in Settings > Testing and the owner routes.
