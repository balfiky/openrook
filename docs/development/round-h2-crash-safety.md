# Round H2. Crash-safe files

Status: built.

## Why

The machine crashed twice in one day and some files came back empty. OpenRook's own state files
had the same weakness, with two consequences:

1. A session file (engine state, hot conversation history) was written to a temporary file and
   renamed without being forced to disk, and loaded with no error handling. After a crash an empty
   or corrupt file made every message from that person fail until someone deleted it by hand. With
   Owner only on, that person is the owner.
2. `runtime_config.yaml` was truncated and rewritten in place, and an empty file loaded silently as
   all defaults: the API keys, `owner_token` and `owner_only` were gone and setup could reopen.
   `admin_state.json` and terminal setup's `soul.yaml` were written the same way.

## What changed

Nothing else changes: the same file names and formats, the same behaviour for every intact file,
and research mode is identical (its loaders are the ones from before this round, see below).

### One helper for every state file

`runtime/atomic_files.py` (standard library only, so every layer can import it) writes text, bytes,
JSON or YAML to a new temporary file in the target's folder (`.<name>.<random>.tmp`), flushes it,
forces it to disk (`os.fsync`), renames it over the target (`os.replace`) and forces the folder to
disk (skipped where the platform cannot open or sync a directory). After a crash the file is the old
one or the new one, whole. A value is serialised before anything is written. On any failure the
temporary file is removed and the old file is untouched.

- An existing file keeps its permission bits. A new file gets the usual mode (umask). A file that
  holds secrets (`secret=True`: admin state, the configuration put back after a failed terminal
  setup) is always 0600, also when the file there was more open, so an install written before this
  round is tightened on its next save. The configuration is still set to 0600 on every save.
- A file that exists but is read-only is refused with `PermissionError`, as opening it for writing
  was. The folder must accept a new file.
- A symbolic link is written through, as `open(path, "w")` did. The writers that already used a
  temporary file and a rename (`follow_links=False`) still replace the link itself, and look only
  at the link (`lstat`), never at what it points to: a link to a read-only or wide-open file is
  replaced by a new file with the usual mode.
- `inside=<folder>`: a write that a symbolic link (the file or a folder on the way) would take out
  of that folder is refused with `LeavesFolder` (a `PermissionError` naming the path, where the
  link leads and the folder). `admin_state.json` is written with `inside=` the data folder; a link
  that stays inside it is still written through.
- `replace_file(staged, target)` forces an already staged file to disk before renaming it (archive
  restore); if that fails the staged file is removed and the target is left as it was.
- `fsync_tree(folder)` forces every file and folder of a folder copied in one go to disk (archive
  restore, skill folder import), without following links.
- Forcing a folder to disk raises after logging an error when the disk reports an I/O error (or is
  full); running out of file descriptors to open the folder is logged as a warning; any other
  failure means the platform cannot sync a folder and is skipped.

### Writers converted

| File | Writer |
| --- | --- |
| `runtime_config.yaml` | `runtime/config.py::RuntimeConfig.write_yaml` (every settings save, token rotation and generation, people list in `runtime/people.py`, `interface/routes_admin_config.py`, `routes_life.py`, `runtime/security.py`, `interface/api.py`, terminal setup) |
| `runtime_config.yaml` put back after a failed terminal setup | `interface/setup.py::_run_terminal_setup` |
| `admin_state.json` | `interface/routes_admin_config.py::_write_admin_state`, `interface/setup.py::_mark_setup_complete` |
| `soul.yaml` | `interface/setup.py::_write_soul_yaml`, `interface/routes_admin_identity.py::_write_soul_yaml` (also used by `routes_character.py`) |
| session engine state and history | `runtime/sessions/persistence.py::save_engine_state`, `save_conversation_history` |
| skills registry and pasted `SKILL.md` | `runtime/skills.py::_write_registry`, `import_skill` |
| archive manifest, archived soul copy, restored soul | `runtime/character_archive.py::_write_json`, `archive_current` (fsync of the copy), `restore_archive` (`replace_file`) |
| restored character folders and own folder | `restore_archive`: the staged copies are forced to disk (`fsync_tree`) before anything live moves, and the data folder and the own folder's parent after the renames |
| imported skill folder | `runtime/skills.py::import_skill` (`fsync_tree` of the copy, then the skills folder) |
| deleted conversation history | `runtime/sessions/persistence.py::delete_conversation_history` (the folder after the removal, so an ended conversation does not come back after a crash) |

`archive_current` removes the archive folder it made when anything fails before it starts moving
the character (the copy of the personality file, the first manifest), interrupts included. Archive
restore refuses a symbolic link at any of its staging paths (`.restore-<id>.tmp`,
`.restore-own-<id>.tmp`, `soul.yaml.restore.tmp`) with a 409 naming it, instead of copying through it.

Telegram keeps no offset or state file (the offset is held in memory), so there was nothing to
convert there.

### Writers left, and why

- SQLite databases (they have their own journal) and the one-time database migration in
  `runtime/storage.py` (already fsyncs). The copies of whole folders that archive restore and skill
  import make are still bulk copies, now forced to disk before they are used (above).
- `runtime/research_store.py` (`replay_initial/complete.json`): research only, and research mode
  stays identical.
- Exports the owner downloads (`interface/routes_backup.py`), evaluation and tool reports
  (`evals/`, `openrook_tools/`), the skill zip unpacked into a temporary folder before import
  (`interface/routes_skills.py`), and the lock file in `runtime/agent.py`.
- Files the character's own tools write (`openrook_tools/builtin/filesystem.py`, `self_actions.py`).

### Loaders that tolerate a damaged file

On the turn path, an empty, cut-off, unparseable or undecodable file is renamed aside in the same
folder as `<name>.corrupt-<unix time>-<random>`, a warning naming both paths is logged, and loading
carries on. The damaged copy is never deleted, and nothing is written to the Study log. Each copy
gets a name of its own (the time and six random hex digits), so two in the same second never
overwrite each other. The decision and the rename are taken together: under the same lock a writer
of this process takes to replace the file, the file is moved only if it is still the one that was
read (device, inode, size and modification time), so a file another writer has just replaced is
never moved.

- Session engine state (`sessions/<chat>.json`, and the older per-user `engine_state.json`): also a
  JSON value that is not an engine state. The session opens from defaults, as if nothing had been
  saved. Its history file (`sessions/<chat>.history.json`) is set aside with it, because which of
  its replies were not chosen is kept in the state file (`history_not_chosen_indices`): loaded
  alone, a degraded reply would reach the next turns and digestion. The older per-user
  `engine_state.json` is then not loaded in its place (it is left where it is); it is read only
  when the session has no state file (`runtime/sessions/persistence.py::load_session_files`).
- Session history (`sessions/<chat>.history.json`): the conversation starts empty.
- Skills registry (`skills/registry.json`): the registry starts empty; the skill folders stay on disk.

Callers that only read keep their old behaviour: the chosen initial snapshot of a research run still
fails loudly, and the chat history route still shows nothing for a damaged file without moving it
(bytes that are not text now count as damaged there too, outside research mode). The admin state
readers (`interface/api.py::_read_admin_state`, `runtime/security.py::is_setup_completed`) read bytes
that are not text as they read unparseable JSON, as nothing saved, in every mode: the admin state is
not a study file. Memory wipe also deletes a person's set-aside copies and leftover temporary files.

Research mode keeps its loaders exactly as they were before this round: nothing is set aside there,
a damaged session state raises when the session opens, a damaged history reads as empty and stays
where it is (bytes that are not text raise), and a damaged skills registry raises `SkillError`.

### The configuration file on start

When the app or terminal setup starts and `runtime_config.yaml` exists but is empty (or holds only
blank lines and comments), does not parse, is not text, or does not hold settings, the start is
refused with an error naming the file and how to recover. Defaults are never used in its place. This
applies to `openrook`, `openrook-web`, the web app's start (`interface/api.py::_lifespan`, also when
served by Uvicorn directly), `openrook-setup` (every mode) and `openrook-genesis-reset`. A missing
file keeps today's behaviour. `RuntimeConfig.from_yaml` itself still reads an empty file as defaults
(the web app reads the file again on every request); the refusal is
`runtime/config.py::load_config_for_start` and `check_config_file`. Both read the file as UTF-8,
whatever the locale.

A file that holds only comments is refused too, although YAML reads it as an empty, valid document:
a file cut off right after its header comment looks exactly like that, and loading it would lose
every setting. An owner who wants defaults can delete the file or write `{}`.

`openrook-uninstall` uses the same check: for such a file it names the file, removes nothing and
exits with an error, instead of reading it as defaults and removing `./data`.

Importing the web app reads neither the configuration file nor the personality file, so a damaged
one reaches the refusal instead of breaking the import with a traceback (also when `openrook-web
--config <other file>` is started in a folder whose own `runtime_config.yaml` is damaged). The CORS
origins are taken from the configuration the app started with, after the check
(`interface/api.py::_StartupCORS`; still applied on restart only), and the constants modules read
when they are imported come from the settings files without the personality
(`config/loader.py::settings_config`).

### The personality file on start

`soul.yaml` (the file the configuration selects) is the same kind of damage: when it exists but is
empty (or holds only comments), does not parse, is not text, or does not hold a personality (also
`soul:` with nothing after it), `openrook`, `openrook-web` and the web app's start refuse with an
error naming the file and how to recover (`runtime/config.py::check_soul_file`, `SoulFileDamaged`).
It is never read as an empty or stand-in personality: loading the configuration raises
`SoulFileDamaged` for it (`config/loader.py::_load_yaml`). Terminal setup writes a new personality
file and genesis reset only archives it, so they do not check it.

## Recovering

The error names the file. Choose one:

1. Restore the file from your own copy. Backups made in Settings hold a redacted copy of the
   settings (`runtime_config.redacted.json`, secrets blanked) to rebuild it from.
2. Keep the character and enter the settings again: move the damaged file away (for example rename
   it to `runtime_config.yaml.broken`), run `openrook-setup --init-only --data-dir <your data folder>`
   to write a starter file that points at the same data folder, start `openrook-web`, and read the
   new `owner_token` from the file (it is generated on start because a character lives there). Then
   enter the model, keys, Telegram and Owner only in Settings.
3. Set up from scratch: move the file away and run `openrook-setup`. If a character lives in the data
   folder, setup asks before archiving it and starting a new one.

For a damaged `soul.yaml`: restore it from your own copy (an archived character keeps its
personality file as `soul.yaml` in its folder under `archives/` in the data folder), or move it away
and run `openrook-setup` to write a new one; if a character has lived there, setup asks before
archiving it and starting a new one.

A damaged session, history or registry file needs nothing: the app has already set it aside. To look
at what was saved, open `<name>.corrupt-<unix time>-<random>` beside it; delete it when you no longer
need it.

## Tests

`tests/test_round_h2_crash_safety.py`: the helper's fsync order, permission bits, owner-only secret
files, failure midway (write, fsync, rename, serialisation) leaving the old file and no temporary
file; damaged engine state, history, legacy state and registry files set aside with the next message
getting a normal turn; the start refusal on every entry point, and a missing file still starting;
and every converted writer through its real caller.

After the independent review: a damaged `./runtime_config.yaml` reaching the refusal rather than
breaking the import (and `openrook-web --config` elsewhere still serving), CORS from the started
configuration, UTF-8 under a non-UTF-8 locale, uninstall removing nothing; a damaged state taking its
history aside without loading the legacy state; research mode's earlier loaders; owner-only secret
files, links replaced without being followed, admin state and restore staging refusing links out;
a damaged `soul.yaml` refused by every app start and never read as a personality; undecodable
history and admin state; the set-aside racing a writer and two set-asides in one second; restore,
skill import and history deletion forcing their files and folders to disk; leftovers on failure and
folder sync errors.
