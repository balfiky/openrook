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
and research mode is identical.

### One helper for every state file

`runtime/atomic_files.py` (standard library only, so every layer can import it) writes text, bytes,
JSON or YAML to a new temporary file in the target's folder (`.<name>.<random>.tmp`), flushes it,
forces it to disk (`os.fsync`), renames it over the target (`os.replace`) and forces the folder to
disk (skipped where the platform cannot open or sync a directory). After a crash the file is the old
one or the new one, whole. A value is serialised before anything is written. On any failure the
temporary file is removed and the old file is untouched.

- An existing file keeps its permission bits. A new file gets the usual mode (umask), or 0600 when
  it holds secrets (`secret=True`: admin state). The configuration is still set to 0600 on every save.
- A file that exists but is read-only is refused with `PermissionError`, as opening it for writing
  was. The folder must accept a new file.
- A symbolic link is written through, as `open(path, "w")` did. The writers that already used a
  temporary file and a rename (`follow_links=False`) still replace the link itself.
- `replace_file(staged, target)` forces an already staged file to disk before renaming it (archive
  restore).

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

Telegram keeps no offset or state file (the offset is held in memory), so there was nothing to
convert there.

### Writers left, and why

- SQLite databases (they have their own journal), the one-time database migration in
  `runtime/storage.py` (already fsyncs), and the copies of whole folders that archive restore and
  skill import make (bulk copies of databases and the owner's skill folders).
- `runtime/research_store.py` (`replay_initial/complete.json`): research only, and research mode
  stays identical.
- Exports the owner downloads (`interface/routes_backup.py`), evaluation and tool reports
  (`evals/`, `openrook_tools/`), the skill zip unpacked into a temporary folder before import
  (`interface/routes_skills.py`), and the lock file in `runtime/agent.py`.
- Files the character's own tools write (`openrook_tools/builtin/filesystem.py`, `self_actions.py`).

### Loaders that tolerate a damaged file

On the turn path, an empty, cut-off or unparseable file is renamed aside in the same folder as
`<name>.corrupt-<unix time>`, a warning naming both paths is logged, and loading carries on. The
damaged copy is never deleted, and nothing is written to the Study log.

- Session engine state (`sessions/<chat>.json`, and the older per-user `engine_state.json`): also a
  JSON value that is not an engine state. The session opens from defaults, as if nothing had been saved.
- Session history (`sessions/<chat>.history.json`): the conversation starts empty.
- Skills registry (`skills/registry.json`): the registry starts empty; the skill folders stay on disk.

Callers that only read keep their old behaviour: the chosen initial snapshot of a research run still
fails loudly, and the chat history route still shows nothing for a damaged file without moving it.
Memory wipe also deletes a person's set-aside copies and leftover temporary files.

### The configuration file on start

When the app or terminal setup starts and `runtime_config.yaml` exists but is empty (or holds only
blank lines and comments), does not parse, or does not hold settings, the start is refused with an
error naming the file and how to recover. Defaults are never used in its place. This applies to
`openrook`, `openrook-web`, the web app's start (`interface/api.py::_lifespan`, also when served by
Uvicorn directly), `openrook-setup` (every mode) and `openrook-genesis-reset`. A missing file keeps
today's behaviour. `RuntimeConfig.from_yaml` itself still reads an empty file as defaults (the web
app reads the file again on every request); the refusal is `runtime/config.py::load_config_for_start`
and `check_config_file`.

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

A damaged session, history or registry file needs nothing: the app has already set it aside. To look
at what was saved, open `<name>.corrupt-<unix time>` beside it; delete it when you no longer need it.

## Tests

`tests/test_round_h2_crash_safety.py`: the helper's fsync order, permission bits, owner-only secret
files, failure midway (write, fsync, rename, serialisation) leaving the old file and no temporary
file; damaged engine state, history, legacy state and registry files set aside with the next message
getting a normal turn; the start refusal on every entry point, and a missing file still starting;
and every converted writer through its real caller.
