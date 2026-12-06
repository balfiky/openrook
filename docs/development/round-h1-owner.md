# Round H1. One owner, every channel

Status: built.

## Why

A person is a channel account today (`platform:user_id`). The owner talking on Telegram and on the
web page is two people to the character, each with its own trust, hurt, memory and conversation.
The owner calls this a big flaw. Personal agents that serve one person treat every channel of
that person as the same person with one memory, and answer nobody else until the owner pairs a
new account.

This round adds that as one switch, **Owner only**. It is off by default, so an existing install
behaves exactly as today. A private build may turn it on.

## The owner's decisions (2026-12-06)

1. All channels of the owner are one person: one relationship, one memory, one conversation, one
   identity in the Study log and in its own life (people, inbox, plans, look-backs).
2. With Owner only on, nobody else is answered. The character never sees their messages.
3. A new account is paired before anything happens. It gets no conversation of its own and never
   builds a memory of its own, so nothing is ever merged or set aside. A browser is paired by
   entering the owner key in it and pressing "Link this browser"; a Telegram account that wrote is
   listed in Settings with "This is me".
4. Keep it simple: one owner. Several listed people with their own relationships are not part of
   this round.

## What the owner is to the character

Nothing new. The owner differs only by owning settings and tool permissions (CLAUDE.md, Owner
controls). Owner only changes which accounts reach the character and which stored person they
reach. It adds nothing to the reading, the decision, a prompt, a review or the Study record of a
turn.

## Design

### Settings (`runtime/config.py`)

- `owner_only: bool = False`.
- `owner_accounts: list[str] = []`: the owner's accounts besides `owner_chat_id`, each
  `telegram:<id>` or `web:<browser id>`. Each appears once.
- `owner_key: str = ""`: the stored person the owner's accounts reach. Pinned once, the first time
  it is needed, to the first of `telegram:<owner_chat_id>` (when set) and `owner_accounts` in
  order. It never changes afterwards, so the owner's folder never moves. Nothing derives a channel
  or a chat from it.
- Old YAML files keep loading; the three fields are absent from research manifests.
- `telegram_allowlist` stays as it is. With Owner only on it has no effect.

### One resolver (`runtime/people.py`, new)

- `person_for(config, platform, account_id) -> (rel_key, user_id)`: with Owner only on and the
  account the owner's (`telegram:<owner_chat_id>`, or in `owner_accounts`), the owner's stored
  person; otherwise `platform:account_id` exactly as today.
- `answered(config, platform, account_id) -> bool`: true when Owner only is off; when it is on,
  only for the owner's accounts and the local console.
- `accounts_for(config, rel_key) -> list[(platform, account_id)]`: where a person can be reached.
  For the owner, the owner's accounts with the one that wrote last first; for anyone else, the one
  account parsed from the key, as today.
- Research mode bypasses all three (today's behaviour exactly).

Every place in the survey that builds a key from an account, or turns a key back into a platform
or a chat, goes through these: `SessionManager.handle_message` and `ensure_session`, the web and
`/v1` session keys, the Telegram channel, the web inbox routes, `relationship_for`,
`OwnLife._reachable`, `OwnLife.deliver`, `OwnLife.people`, `SessionManager._proactive_sweep`,
`OpenRookApp._deliver_proactive`, the debug views, and the wipe.

### One conversation

- The owner has one session, key `<owner_key>:owner`. Messages from any of the owner's accounts
  enter it; two at once queue behind the existing send lock and per-person lock.
- A reply goes back to the account that wrote (it already returns up the caller's stack).
- On Telegram, Owner only answers private chats only.
- `GET /session/history` in any linked browser shows the one conversation.
- Reset and End session act on that one session.

### Messages of its own

- The life store records the account the owner last wrote from.
- The owner is reachable when any of the owner's accounts has a running channel (the web inbox
  counts once a browser is linked).
- A message of its own goes to the last-used account if its channel is running, otherwise to
  another of the owner's accounts whose channel is running. The web inbox is kept under the
  owner's stored person, and `/chat/inbox` and `/chat/inbox/ack` resolve the browser through
  `person_for`.
- The owner is in `OwnLife.people()` from day one, as today when `owner_chat_id` is set, and also
  when a browser is linked.

### Not answered

With Owner only on, an account that is not the owner's:

- Telegram: the message is dropped without an answer; the account (id, display name, first and
  last time) is recorded in a small table of unknown accounts in `shared/`, at most the 20 most
  recent, so Settings can offer "This is me".
- Web `/chat`, `/ws`, `/v1/chat`: HTTP 403 with a plain interface notice (`interface/notices.py`,
  never in the character's voice) saying this browser is not linked and how to link it.
  `GET /chat/status` says whether this browser is linked, so the page can show the notice
  before anything is typed. `/session/history` and `/chat/inbox` return empty.
- Nothing reaches the reading, the decision, a memory or the Study log.

### Pairing

- `POST /admin/owner/accounts` (owner token) adds an account to `owner_accounts`. It is refused
  (409, naming the account) when that account already has its own stored person, unless it is the
  owner's stored person: wipe that account first. With Owner only on this only happens on an
  install that already had history before the switch.
- `DELETE /admin/owner/accounts/{account}` unlinks one. `owner_chat_id` is changed where it is
  today, not here.
- `GET /admin/owner/accounts` lists the owner's accounts, this browser's state, and the unknown
  accounts; `DELETE /admin/owner/unknown` clears that list.
- Settings gets a section "Who it talks to": the Owner only switch, the owner's accounts with
  Unlink, "Link this browser" (the Settings page already knows this browser's chat id), and the
  unknown Telegram accounts with "This is me". Turning the switch on never links a browser by
  itself.

### Wipe

Wiping the owner, from any of the owner's accounts, wipes the owner's stored person and the one
session with everything in `_WIPE_STORES`, as today for one account. The owner's accounts and
`owner_key` stay, so the next message starts a new relationship in the same place.

## What stays the same

- With Owner only off: every key, folder, stored record, Study entry, wake and research run is
  as today. All existing tests pass unedited, every `tests/fixtures/decisions_willingness_1_*.json`
  replays, research parity is identical.
- Research mode ignores Owner only.

## Tests (`tests/test_round_h1_owner.py`)

- Off: `person_for` gives `platform:id`; a Telegram and a web turn land in two people, as today.
- On: a quarrel on Telegram raises injury, and the next turn from the linked browser sees the same
  relationship and the same conversation history.
- On: two messages from Telegram and web at once are both processed, in order, each reply to the
  account that wrote it.
- On: an unlinked browser gets 403 and the pipeline is never called; an unknown Telegram account
  gets no answer and appears in the unknown list; "This is me" makes the next message the owner's.
- On: linking an account that has its own stored person is refused with 409.
- On: a message of its own goes to the last-used account; with that channel stopped, to another;
  the web inbox serves it to every linked browser and the acknowledgement settles it once.
- On: the wipe from either account leaves nothing of the owner's person, its session or its rows.
- Research mode with Owner only on behaves as with it off.

## Changes agreed with the second agent

These win over the text above where they differ.

1. **Console is the owner.** With Owner only on, `console` resolves to the owner's stored person
   and session like any of the owner's accounts.
2. **`owner_key` is saved, never computed late.** It is pinned and written to the configuration
   on the first write that needs it (an account added, `owner_chat_id` set, Owner only turned on;
   also when loading a file that has accounts but no key), and a non-empty `owner_key` is never
   cleared or overwritten.
3. **The 409 applies everywhere an owner account is set.** Setting `owner_chat_id` through
   `/config` or `/admin/config`, or turning Owner only on, is refused the same way when
   `telegram:<owner_chat_id>` already has its own stored person that is not the owner's.
4. **Offers keep working.** The service session (`web`, `offers`) is exempt from the gate;
   `relationship_for` checks the owner's stored person directly, and `consider` passes the
   session's own user id to `consider_offer`.
5. **The web inbox names no chat for the owner.** For `<owner_key>:owner`, `/chat/inbox` returns
   an empty `chat_id` and `arrivals.js` treats an empty one as this conversation.
6. **Reachability, old rows and groups.** With Owner only on: the web inbox counts as reachable
   only where the web server runs (never in the CLI-only app); life-store rows of the owner's
   person written before the switch are read under `<owner_key>:owner`; unknown Telegram senders
   are recorded only from private chats. With Owner only off none of this changes.
7. **Chat status and acknowledgement.** `GET /chat/status` takes the browser's id. Once one
   browser acknowledges a message of its own, the others see it in the conversation history,
   not the inbox.

Places the resolver list above missed, which also go through `runtime/people.py`:
`interface/routes_study.py::study_last_turn`; the Telegram owner commands (`_cmd_status`,
`_cmd_reset`, `_cmd_new`, `_cmd_debug`, `_cmd_persona`, `_active_session`);
`ConsoleChannel.start`; `interface/api.py` `session_history`, `end_session`, `owner_end_session`,
`rest`, `owner_rest`; `interface/v1.py` `get_person_profile`, `get_long_term`,
`get_relationship_memory`, `get_semantic_memory`, `list_sessions`, `delete_user_data`,
`_count_user_rows`, `_clear_study_log_store`; `interface/routes_admin_runtime.py`
`_admin_persona_payload`, `_split_session_key`; `interface/static/testing.js`; and in
`runtime/own_life.py` `_rel_key_from_target`, `_infer_rel_key`, `LifeStore.forget_person`, with
`pipeline/own_life.py::OwnLifeMixin.as_person`.

## Not in this round

Several listed people with their own relationships; merging two histories; owner commands on a
second Telegram account (they stay on `owner_chat_id`).
