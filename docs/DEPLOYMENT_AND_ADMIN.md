# Deployment And Admin Guide

This guide is for running OpenRook as an open-source product instance, not just as a
local research demo.

Use it together with:

- [SECURITY.md](../SECURITY.md) for threat model and sensitive surfaces
- [PRIVACY.md](../PRIVACY.md) for retention, inspection, and deletion
- [OPENROOK_MIGRATION.md](OPENROOK_MIGRATION.md) before upgrading an existing installation
- [DEVELOPMENT_SUMMARY.md](DEVELOPMENT_SUMMARY.md) for major runtime changes and recorded validation

## Recommended Local Install

```bash
git clone https://github.com/balfiky/openrook.git
cd openrook
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
openrook-web
```

For a normal local setup, run:

```bash
openrook-setup
```

That command creates `runtime_config.yaml`, creates data/workspace folders,
prompts for model backend, identity, Telegram, and tool settings, and exits. It
does not start a browser.

The repository does not ship a live `runtime_config.yaml`; this local file is
gitignored. `openrook-web` creates it on first run with no model selected, and
`openrook-setup --init-only` creates the same starter without prompts. For manual
setup, copy [`runtime_config.example.yaml`](../runtime_config.example.yaml) to
`runtime_config.yaml`. The research reference is
[`runtime_config.research.example.yaml`](../runtime_config.research.example.yaml).
Neither example preselects a model; choose one served by your backend.

The backend menu includes Codex CLI. API keys and Telegram tokens are hidden
while typing. After the URL and key are entered, setup lists models reported by
the backend. Select a number or type a model ID manually. There is no OpenRook
default model; only a server reporting exactly one model gets a visible
preselection. The optional live check sends a short sample to the selected
backend and reports a reason and recovery step on failure; setup can still
finish so you can start the model server or log in later.

Start the browser UI when you want it:

```bash
openrook-web --config runtime_config.yaml
```

If you prefer the browser wizard instead of terminal prompts, run it explicitly:

```bash
openrook-setup --web --config runtime_config.yaml
```

Open:

- Chat UI: `http://localhost:8000`
- Settings workspace: `http://localhost:8000/settings`
- API docs: `http://localhost:8000/docs`

A first-run setup wizard opens automatically on first launch. It walks through
LLM backend selection, runtime channels, seed identity, and optional first
Life History material in six steps (Welcome → Connect LLM → Runtime & Channels
→ Identity → First Experience → Done).
Life History material can be pasted or uploaded from the browser as text or
Markdown, so a normal user does not need to place files into the data directory.
You can skip it and configure the same runtime fields later from `/settings`.
Telegram, tool permissions, polling timeouts, and deduplication options are in
the runtime step's **Advanced** disclosure. Legacy unread configuration keys
(`character_independence`, `appraisal_use_llm`, `coherence_min_score`,
`coherence_max_regenerations`, `learning_budget_kind`,
`learning_max_questions_per_day`, `learning_max_seconds_per_day`,
`mcp_strict_categories`) are removed from the API and Settings while still
being ignored cleanly when loading older YAML files.
The welcome page describes mood as modeled state and explains that hosted,
Codex, and OpenRouter providers receive prompts and relevant stored context.

### Discover and choose a model

The wizard and Settings list the selected backend's models in a dropdown, with
**Refresh** and a manual model field. Set the base URL and API key, if needed,
before refreshing. Settings preserves a configured model; otherwise you choose
from the list, with a visible preselection only when exactly one model is
available. Model discovery does not generate a reply.

Ollama discovery reads `/api/tags`. OpenAI-compatible servers, including vLLM,
LM Studio, hosted gateways, and OpenRouter, use `/models` under the configured
base URL with the configured key. The server-side `/admin/llm/models` endpoint
uses the same admin authentication policy as other `/admin/*` endpoints;
discovery errors omit credentials. Discovery requests have a timeout and
validate backend URLs before connecting.

If discovery fails, check the URL and key, then refresh or enter a model ID
manually. If no models are installed in Ollama, choose one from
[the Ollama library](https://ollama.com/library), run `ollama pull <model>`, and
rerun setup or refresh models in Settings. You can finish setup and choose
the model later in Settings. The runtime requires a model before chatting,
except when the Codex backend uses **Codex default**.

### Connection status and recovery

Settings distinguishes **Not tested**, **Last test passed**, and **Last recorded
error**, with a **Test saved connection** button. This records the last explicit
test or failed request, not continuous monitoring. Results are held in process
memory and are specific to the backend configuration; a restart or configuration
change may return the status to “Not tested.” Opening Settings may list models
but does not generate a reply.

Tools, profile/memory inspection, and idle session actions work before
model selection. Session backends and native tool clients are constructed only
when generation is requested; opening these views does not require a model.
Expected generation failures return HTTP 503 with `detail`, `llm_error`
(backend, model, sanitized URL, reason, action), and `settings_url`. The browser
shows the recovery step with a Settings link and readable server messages even
when an error response is plain text. Console and Telegram use the same
diagnostic wording; proactive failures record connection health without an
unhandled traceback. Connection tests show sanitized
technical detail in a disclosure and run off the web event loop.

- Empty model selection: “No model is selected.” Choose a model in Settings.
  A blank Codex model still uses its own default.
- Ollama unreachable: start the server with `ollama serve`.
- Ollama 404: check the `/v1` URL and choose an available model in Settings.
  A 404 can mean either a missing model or wrong endpoint.
- Codex authentication rejected: run `codex login`, then test again.
- Hosted provider: check the API key, model access, quota, and service status.

### Chat timing and session actions

After eight seconds the chat shows which backend is still working. Codex and
other slow backends can take a minute or more. Ordinary chat makes at least two
serial calls to the same backend: one to read the message and one for the final
reply. Deliberation, tools, and retries can add more. The reading cannot be
turned off: `appraisal_use_llm` is removed from the configuration API and Settings
(old YAML files that still mention it load cleanly without effect). If the reading fails, the message is treated as plain
conversation and the debug record says the reading was unavailable.

The chat bar has no session buttons. An idle conversation is digested into
memory automatically before its session is evicted, and a chat user's reply
carries nothing internal (no debug record, no mood). **End session**,
**Reset session** and **Memory wipe** are in **Settings > Testing** (owner area).
End session consolidates the conversation and clears short-term context; stored
memories and preferences remain. Reload restores the current, unended
conversation from the server.
User recall questions use normal generation with retrieved user memories and
relationship context. Self-history questions use grounded recorded identity
changes, expressed as beliefs and priorities.

**Why this response?** opens a dismissible explanation card attached to the
reply it explains. It is not a conversation message and is not saved in the
transcript. It describes recalled facts and preferences, long-term memories,
relationship context and unfinished matters, and Life History used for that
turn. Interpretations and strategies use plain-language labels; Observability
keeps technical identifiers as small secondary text for debugging.
Restored messages contain text only; explanation cards are available for
replies received on the current page.

The mood is shown to the owner only (**Settings**, **Study**, Observability and Telegram's
`/state`), with where it rests for this character. Time passes for it by itself and there is
no rest button.
End session, Reset session (typed `RESET <session_key>`) and Memory wipe
(typed `DELETE <platform>:<user_id>`) need the owner token.

For terminal chat use `openrook`; `/help` is immediate and does not call a model.
Terminal setup lists this command alongside the browser launch commands.
Its Codex choice reads **Codex CLI — uses your Codex login (codex)**.
Console INFO logging is off by default to keep prompts readable; `--verbose`
restores it. Headless runtime logging stays at INFO. Existing installations
should review the [upgrade note](OPENROOK_MIGRATION.md) before updating.

## Git Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install "git+https://github.com/balfiky/openrook.git"
export OPENROOK_CONFIG_DIR=~/.config/openrook   # see below — do this before the first run
mkdir -p "$OPENROOK_CONFIG_DIR"
openrook-setup
```

Use the source checkout, its built wheel, or the Git URL above. These instructions
do not assume a PyPI release. The repository is `balfiky/openrook`; the
distribution and primary commands use `openrook`.

For local-only use, the default `openrook-web` command binds to `127.0.0.1`. For
LAN/public testing, point it at a public host:

```bash
openrook-web --host 0.0.0.0 --port 8000 --config runtime_config.yaml
```

On first run, `openrook-web` auto-creates `runtime_config.yaml` with safe defaults
(no LLM configured yet, tools off, shell off, no Telegram) if the file does not
already exist, then opens the browser setup wizard at `/`.

Authentication is **opt-in**. With no `api_key` set in
`runtime_config.yaml`, the HTTP surface is open — same convention as
Ollama, LM Studio, and Jupyter defaults. `openrook-web` prints a one-screen
warning to stderr when binding to a non-loopback host without a token,
so the operator knows the surface is reachable from the network.

To require bearer auth (recommended when more than one person can reach
the host), set `api_key: <a-strong-token>` in `runtime_config.yaml` and
restart. Clients then authenticate with `Authorization: Bearer <api_key>`
against `/chat`, `/admin/*`, `/v1/*`, `/ws`, and other protected
endpoints. The browser settings workspace has an **API Token** button
that stores the token in the browser session.

`openrook-web` now also accepts `--config /path/to/runtime_config.yaml` when you need
to run from a systemd working directory that differs from the config location.

## Uninstalling A Local Workspace

For a normal local install, preview removal first:

```bash
openrook-uninstall --dry-run
```

Then remove the OpenRook-created runtime config and data directory:

```bash
openrook-uninstall
```

The command requires typing `uninstall` before it deletes anything. It removes
`runtime_config.yaml` and the configured `data_dir`. It does **not** delete a
custom `tools_workspace` outside `data_dir` unless you pass
`--remove-external-workspace`, and it does **not** delete
`$OPENROOK_CONFIG_DIR/soul.yaml` unless you pass `--remove-identity`.

After the workspace is removed, uninstall the Python package if desired:

```bash
python3 -m pip uninstall openrook
```

## OPENROOK_CONFIG_DIR — keeping your identity across upgrades

Identity saves default to `config/soul.yaml` beside the selected runtime YAML.
For example, `openrook-web --config /srv/openrook/runtime_config.yaml` reads and
writes `/srv/openrook/config/soul.yaml`. Missing override files fall through to
the packaged defaults. Terminal setup and chat use the same resolution.
To share operator-owned configuration and prompts across runtime files, set:

```bash
export OPENROOK_CONFIG_DIR=~/.config/openrook
mkdir -p "$OPENROOK_CONFIG_DIR"
```

With the env var set:
- The settings workspace writes `soul.yaml` to `$OPENROOK_CONFIG_DIR/soul.yaml` instead
  of the directory beside the runtime file.
- On `pip install --upgrade`, your customized identity is untouched.
- The settings workspace shows a note when the save target is the packaged config
  directory, where an upgrade could replace it.

The optional runtime setting `soul_path` overrides only the soul file, including
its save target; other YAML and prompt overrides keep using `OPENROOK_CONFIG_DIR`
or the runtime file's adjacent `config/` directory. The role-play harness uses
this setting for identities under each run's data root and restores it afterward.
Paths in `soul_path` follow the server's working directory when relative, like
`data_dir`; absolute paths are preferable for isolated runs.

The env var governs identity/configuration and prompt overrides, not the runtime
configuration file. `runtime_config.yaml` is normally written
to the current working directory, or to the explicit path passed through
`openrook-setup --config` / `openrook-web --config`.

For systemd or Docker deployments, pass it as an environment variable:

```bash
# systemd
Environment=OPENROOK_CONFIG_DIR=/etc/openrook

# Docker
docker run -e OPENROOK_CONFIG_DIR=/config -v /host/config:/config ...
```

## Settings Workspace

The `/settings` route serves the built-in operator workspace. It uses the same
runtime config primitives as `runtime_config.yaml`; it is not a separate config
system. Legacy browser routes `/admin`, `/persona`, and `/dashboard` redirect
into this one settings page so there is one place to manage and inspect OpenRook.

The chat UI exposes one Settings button. Clicking it opens the full settings
workspace. The left panel switches between Overview, Settings, Skills,
Observability, Life History, Study, How it has changed, and Testing pages. Settings starts with Models, Identity,
and Channels, followed by Tools and Access. Runtime, character independence,
learning budgets, metabolism, and maintenance controls are under **Advanced**.
Each configuration section shows its runtime-reload note once. All controls
remain available, including through section deep links.

Models hides and disables Base URL and API key controls for Codex. Switching
to an OpenAI-compatible backend starts with the local Ollama URL
(`http://localhost:11434/v1`); hosted and automatic backends start with an empty
URL for explicit configuration. Edited connection drafts are retained per
backend while the form is open. Overview truncates long setup/workspace paths;
hover over the text to see the full path.

The Observability section reads active sessions from the shared runtime manager,
so Web, Telegram, console, and future channel sessions appear in one place.
Refreshing observability only inspects state: it does not create sessions, call
the pipeline, or mutate emotional state, memory, Life History, or skills.

The first-run **Setup Wizard** walks through LLM backend, agent identity,
optional first formative material, runtime/channel settings, and completion in
six steps. It is the recommended path for first-time configuration; `/settings`
contains the same ongoing configuration controls after setup.

In ordinary mode, the settings workspace lets you:

- Configure LLM provider, model, base URL, and API keys
- Configure Telegram token, allowlist, polling, and dedupe settings, and speech-to-text for voice messages
- Configure character independence (currently informational only — see
  Known Gaps below), pending-intake behavior, bearer auth,
  CORS, tools, shell-tool opt-in, and workspace paths
- Write the owner's **letter** (the constitution, up to 2000 characters). A changed
  letter is an offer: the character decides whether to read it, forms its own view
  and may disagree. Only a letter it has read reaches its prompt, with that view
- Read the living character in **Settings > Character** (born as, and now) and, with a
  warning, **Create a new character**. The current character is archived first
  (`<data_dir>/archives/`) and can be restored; the new one remembers no one. A
  personality is authored once and is not edited in place; `POST /admin/soul` is
  refused with 409 once the character has lived
- Browse the **Study** page: every turn's reading, decision, private thought, how open
  it chose to be and the random element involved, with filters and an export
- Set how often the character's own life may wake (see Runtime Config)
- Inspect **Open Questions** raised while reviewing past conversations.
  OpenRook may ask about them in a later chat; use **Abandon** to set a
  question aside
- Upload, import, audit, and enable external Agent Skills
- Feed pasted or uploaded formative text/Markdown files into **Life History**
- Observe experience count, evolution events, current beliefs, and drive shifts
- Inspect unified emotional, perception, relationship, Life, memory, skills,
  and tool state across active channels from **Observability**
- Test LLM, Telegram, and storage settings before relying on them
- Inspect diagnostics: Python version, uptime, active sessions, storage paths
- Apply saved config to the live web session manager and Telegram poller
- Restart the web server process with typed confirmation when process-bound
  settings change
- Export a redacted runtime config
- Create a local zip backup under `<data_dir>/backups`
- Reset one active session with typed confirmation
- Delete one user's persisted data with typed confirmation

In research mode, observation remains read-only. Mutating `/admin/*` and config
requests, rest controls, and all DELETE requests return `409`; this includes
backup creation and administrative resets. See [research backup](#research-backup-with-the-owner-stopped)
and [reset and delete](#reset-and-delete) for stopped-owner procedures.

Secret values are never returned by admin API responses. Blank secret fields
mean "keep the current value"; explicit clear checkboxes remove stored YAML
secrets.

## Skills Admin

Enabled skills are offered to the character as know-how it may choose to use; the
prompt says nothing has run. Which offered skills a reply drew on is recorded in the
owner's study log. An uploaded document, like the letter, is kept and offered: the
character decides whether to read it, and a declined one can be offered again.

The **Skills** page imports uploaded `SKILL.md`/Markdown files, zipped skill
folders, server-side skill folders, or pasted `SKILL.md` content. Browser upload
is the normal path; server paths are an advanced escape hatch. Imported skills
are disabled until review. The audit reports metadata, tool hints, risk flags,
bundled scripts, resource counts, and unsupported platform-specific hints.

Enabled skills are injected into generation as bounded private guidance. They
do not execute bundled scripts or bypass tool policy. If a skill needs web,
filesystem, shell, or browser actions, those actions still require the normal
runtime tool settings, workspace restrictions, auth posture, and shell opt-in.

## First Production Hardening Checklist

For localhost-only personal use, `api_key` may stay empty. Before binding
OpenRook beyond your own machine, consider whether bearer auth is needed:

1. If more than one person can reach the host (multi-user tailnet,
   shared LAN, public IP), set `api_key: <a-strong-token>` in
   `runtime_config.yaml` and restart. `openrook-web` prints a warning on
   non-loopback binds without `api_key` so you don't miss this.
   For single-user tailnets or trusted home networks, leaving
   `api_key` empty matches the Ollama/LM Studio convention and is
   acceptable.
2. Keep `cors_origins: []` unless a separate browser origin needs access.
3. Tools are on by default (`tools_enabled: true`) at `assisted` autonomy; set `tools_enabled: false` if you do not want external tools.
4. Keep `shell_tool_enabled: false` unless every authenticated user is trusted.
5. Set `telegram_allowlist` before enabling a Telegram bot.
6. Confirm `data_dir` points to a durable, backed-up location.
7. Run `/admin/test/llm`, `/admin/test/telegram`, and `/admin/test/storage`.
8. Review [PRIVACY.md](../PRIVACY.md) before letting other people interact with
   the instance.

The safe default posture is localhost-only, a configured local LLM backend
(Ollama or Codex CLI), `assisted` tools on, shell off, and no public CORS origins.

## Runtime Config

`runtime_config.yaml` is the source of truth for deployment settings. The
settings workspace reads and writes this gitignored local file. First-run
bootstrap reuses an existing file. Before updating an older clone that still
tracks it, back up the file outside the checkout: Git may remove an unchanged
tracked copy when applying the tracking removal. Restore the backup afterward
if needed to keep your existing configuration.

Saving config through `/settings` writes `runtime_config.yaml`, evicts active
web sessions so new pipelines use the saved settings, and restarts the built-in
Telegram poller. If you edit `runtime_config.yaml` outside the browser, use
Maintenance -> **Apply Saved Config**. Process-bound settings such as
`debug_host`, `debug_port`, and `cors_origins` need Maintenance -> **Restart Web
Server** or a manual service restart.

Important fields:

| Field | Production guidance |
|-------|---------------------|
| `owner_token` | Required bearer token for the owner area: Study, Settings, `/admin/*`, `/debug`, `/config`, `/session/end`, `/v1/sessions/end`, the standalone debug port (`debug_host:debug_port`), the evaluation, backup, skills, life and research routes, the internal `/v1` routes and `include_debug`. Generated automatically at setup (shown once) or on first start for an already-set-up install without one (logged as file path only, never the token value). Can be rotated (`POST /admin/owner-token/rotate`) or replaced with a typed value, never cleared. Never falls back to `api_key`, and the owner token is not accepted for chat when `api_key` is set. Owner pages keep it in `sessionStorage` (`openrook_owner_token`) without falling back to the chat token. |
| `life_enabled` | Whether the character has a life of its own between conversations (default on): it wakes now and then and decides for itself whether to do nothing, reflect, pursue something with its own tools, or write to a person first. It never wakes while someone is talking to it, while it is being archived or replaced, or without a model. |
| `life_wake_interval_seconds` | How often it may wake (default 900). |
| `life_calls_per_hour` | A hard cap on the model calls its own life makes per hour (default 30); chat turns have their own budgets. |
| `life_actions_per_wake` | The most tool actions one wake may take (default 3). Its own tool use stays within the tool permission level the owner set. |
| `llm_thought_max_output_tokens` | Output limit of the character's private thought for the study log (default 4096). |
| `research_birth_policy` | Where a research run starts: `configured` (default, the setup personality) or `uncommitted` (blank, chosen on purpose). A run keeps the start in its manifest. A study protocol or baseline that states no start runs `uncommitted` (`evals/research.py`). |
| `api_key` | Optional bearer token for chat routes (`/chat`, `/v1/chat`, `/ws`, `/session/history`, `/chat/inbox`, `/chat/inbox/ack`). Empty keeps chat open. Never grants access to owner or admin endpoints. The `/`, `/settings` HTML shells, `/chat/status`, `/v1/health`, and `/v1/ready` stay public. |
| `llm_backend` | Use `provider` for hosted gateways, `openai_compatible` for local/remote compatible servers (Ollama, LM Studio, vLLM), or `codex` for the local Codex CLI. There is no mock backend in production — OpenRook always calls a real model. |
| `llm_base_url` / `llm_model` | Set the backend URL and explicitly choose a model through discovery or enter its ID. Hosted and OpenAI-compatible backends require both; legacy MiniMax also requires a configured model. OpenRook never supplies a model default. |
| `llm_reasoning_effort` | How much the model may think before it answers or selects a tool (**Thinking level** in Settings): `lowest` (default), `none`, `minimal`, `low`, `medium`, `high` or `default`. `lowest` uses the least the server accepts, and `default` leaves it to the server. A level the server rejects is left out. On servers that count thinking toward `max_tokens`, `medium` and `high` share the reply's output limit, so a reply can be cut short. Codex CLI, the legacy hosted client and research mode do not follow it. |
| `llm_api_key` | Generic provider/gateway key. Prefer local-only YAML or environment injection. |
| `telegram_token` | Enables the Telegram channel when set. |
| `telegram_allowlist` | Numeric Telegram user IDs allowed to talk to the bot. Empty allows everybody, who can then also cause downloads and transcriptions. |
| `stt_base_url` / `stt_model` | The OpenAI-compatible server that turns voice messages into text, and its model. Both are needed, and there is no default; for a server that ignores the model any value does. The URL is the base (`.../v1`) or the whole address ending in `/audio/transcriptions`. It follows the rules for model servers: this machine is allowed, another private address only with `OPENROOK_ALLOW_PRIVATE_LLM_URLS`. |
| `stt_api_key` | Bearer key for that server. Optional for a local one. |
| `stt_language` | A hint such as `en` or `ar`. Empty lets the server find the language. |
| `cors_origins` | Browser origin allowlist. Empty means same-origin only. |
| `data_dir` | Persistent data root; default is `data`. Once a character has lived, changing `data_dir` or `soul_path` via Settings/API is refused with 409; use Settings → Character → Create a new character so the current character is archived first. |
| `tools_enabled` | Enables external tools; on by default (`true`) at `assisted` autonomy. Setting `tools_enabled: false` explicitly keeps external tools off while internal skill-registry tools remain available. |
| `tools_workspace` | Filesystem sandbox root for tools; blank means `<data_dir>/workspace`. The character's own folder (`<workspace>/own`) is archived and restored with the character; the rest of the workspace stays in place. |
| `shell_tool_enabled` | Separate opt-in for local shell execution; off by default. Supports normal shell syntax such as pipes once enabled. Commands run in `tools_workspace` unless the call supplies an explicit `cwd`. |
| `shell_command_allowlist` | Optional shell containment (YAML-only for now). Empty = unrestricted. Non-empty = only commands whose first word matches an entry run, and chaining/redirection metacharacters are rejected. Example: `["git", "ls", "rg"]`. |
| `mcp_tool_categories` | Per-tool risk-category pins for MCP tools (YAML-only for now). Maps a tool name — exact, or fnmatch pattern like `mcp.github.*`, matched against the namespaced and bare name — to `read_only` / `write` / `destructive` / `external_action`. Invalid values fail at config load. Any MCP tool whose kind is not pinned or explicitly stated by the server defaults to `external_action` (confirmation-gated under assisted autonomy); name/description keyword guessing and `mcp_strict_categories` have been removed (older YAML files containing `mcp_strict_categories` still load). |

The Codex backend does not use `llm_api_key`. It calls the local `codex` CLI
with a read-only ephemeral session. The `/settings` model dropdown is populated
from the installed Codex CLI model catalog. Leave `OPENROOK_CODEX_WORKDIR` unset for
normal chat use; set it only when Codex should have read-only context from a
specific local directory.

## Telegram Commands

Telegram command handling is local to the runtime channel and does not trigger
the typing loop or normal chat generation.

| Command | Behavior |
|---|---|
| `/help` or `/commands` | Show the supported command list. Lists owner commands only to the owner in a private chat. |
| `/start` | Send a short greeting plus the command list (without owner commands in groups or to non-owners). |
| `/status` | Owner private chat only (`owner_chat_id`). Show the active session's emotional modulators, if one exists. |
| `/mental` or `/mood` | Owner private chat only (`owner_chat_id`). Create/inspect the current session and report mental-state diagnostics. |
| `/new` | Owner private chat only (`owner_chat_id`). Start a fresh hot conversation while keeping relationship memory. Clears the active hot transcript. |
| `/reset` | Owner private chat only (`owner_chat_id`). Digest, save, and close the active session. Clears the active hot transcript. |
| `/debug` | Owner private chat only (`owner_chat_id`). Show a compact last-turn debug summary for the active session. |
| `/state` | Owner private chat only (`owner_chat_id`). Show compact current emotion, strategy, modulators, and open-loop count without processing a turn. |
| `/why` | Owner private chat only (`owner_chat_id`). Show the deterministic explanation for the last response. |
| `/memory` | Owner private chat only (`owner_chat_id`). Show current-turn relationship, long-term, and semantic memory counts. |
| `/loops` | Owner private chat only (`owner_chat_id`). List active relationship loops from the last debug state. |
| `/repair` | Owner private chat only (`owner_chat_id`). Show recent rupture, repair, recurring-tension, and commitment context. |
| `/persona [section]` | Owner private chat only (`owner_chat_id`). Unified persona observability view. Optional sections: `emotions`, `perception`, `life`, `memory`, `skills`, `tools`, `all`. |

Telegram keeps the active hot transcript under
`<data_dir>/telegram_<user_id>/sessions/<chat_id>.history.json` and restores it
after idle eviction or runtime restart. The transcript is separate from
relationship and semantic memory; `/new`, `/reset`, and explicit session-end
operations clear it.

## Telegram Photos And Voice Messages

Besides text the bot takes photos, image files (JPEG, PNG, WebP or GIF, up to 10 MB), voice messages and audio
files (up to 25 MB; Telegram's own server hands out no file over 20 MB). Anything else is ignored without a word,
as is all of this in research mode.

- **Photos** need a model that takes images. The model that reads the message and the one that writes the reply are
  given the photo together with its caption. An album arrives as one message per picture and gets one reply for
  each. A photo that is too large is replaced by the largest smaller size Telegram has of it.
- **Voice messages** need speech-to-text (**Settings > Channels**). What was said goes on as an ordinary message,
  after the caption if there is one, up to 16,000 characters. A download may take two minutes and a transcription
  one.
- A caption or a spoken word is never run as a command.

When a photo or voice message gets no reply, the person is told why:

| Notice | Meaning |
|---|---|
| Voice messages need speech-to-text, which is not set up. | `stt_base_url` or `stt_model` is empty. Nothing was downloaded. |
| This file is too large to process. | It is over the limit above. |
| The file could not be downloaded from Telegram. | The cause is in the log, without the bot's token. |
| The voice message could not be transcribed. | The speech-to-text server could not be reached or refused. The log has the status code, and neither the key nor the address. |
| No speech was found in the voice message. | The transcript was empty. |
| This voice message is too long to process. | Its text is over 16,000 characters. |
| The configured language model does not accept this image, so there is no reply to this message. | The model takes no images, or not this one. It is asked as the message is read, before anything of it is kept. |

A server that drops an image without an error cannot be noticed: the model then answers without having seen the
photo. To find out, send a photo and ask what is on it.

## Life History Admin

The **Life** page is the first observability surface for OpenRook's identity-level
experience ledger. It supports:

- Pasted text intake for short formative material
- Browser upload intake for text/Markdown/reStructuredText files
- Advanced local text/Markdown file intake from inside `tools_workspace`
- Explicit conversation learning intake when a user says "learn from" /
  "study this" / "digest" with a URL or sufficiently long pasted material
- An evolution snapshot for first/latest experience, dominant drive,
  strongest drive drift, and change-type mix
- An evolution timeline of belief, drive, self-trait, and worldview changes
- An experience ledger showing what was ingested and why it was salient
- Current belief and drive summaries

After intake, normal runtime sessions retrieve a compact generation context
from this ledger: current beliefs, drive shifts, and recent evolution events.
Raw excerpts stay in the admin/SQLite ledger; they are not injected into every
chat prompt.

Conversation learning is deliberately explicit. A request such as "learn from
this project https://github.com/..." fetches readable source text, records the
URL as `source_ref`, writes evolution events, and appends a short learning
receipt to the reply. A normal web search or casual discussion does not write
to Life History.

Data is stored in `data/shared/life_history.db`. This is shared assistant
identity data, not per-user chat memory. User deletion does not remove it.
For an ordinary-mode shared-identity reset, stop the service, take any needed
backup, and remove `data/shared/self_model.db`, `data/shared/life_history.db`,
and their SQLite sidecars. Per-user memories and session state remain.
This is not a research-subject reset: `data/shared/agent_runtime.db` retains a
resumable manifest and checkpoints. For a complete reset, follow
[the stopped-owner procedure](../PRIVACY.md#full-runtime-and-research-subject-reset).

## Running The Web Server

Development/local:

```bash
openrook-web
```

Fallback:

```bash
python3 -m interface.api
```

By default this starts Uvicorn on `127.0.0.1:8000`. If you run behind a reverse
proxy, terminate TLS at the proxy and keep OpenRook bound to localhost unless you
have a specific reason not to.

Example reverse-proxy shape:

```text
Internet -> HTTPS reverse proxy -> http://127.0.0.1:8000
```

OpenRook does not currently ship a systemd unit or Dockerfile. For production-like
usage today, run it under your existing process supervisor and persist both
`runtime_config.yaml` and `data_dir`.

## Backup And Export

In ordinary mode, from `/settings`:

- **Export Config** downloads a JSON export with secret values redacted.
- **Create Backup** creates a zip archive under `<data_dir>/backups`.

The backup includes:

- `runtime_config.redacted.json`
- data files under `data_dir`

The backup intentionally skips the backup directory itself to avoid recursive
archives.

Backups may still contain user memory data. Treat backup files as sensitive
even though runtime config secrets are redacted.

### Research backup with the owner stopped

Research mode rejects **Create Backup** with `409`. Stop the research owner and
any other process writing to the same storage, then copy the entire configured
`data_dir` to a separate backup location outside that directory. Include all
shared stores, per-user/session records, and any SQLite sidecar files as one
snapshot; copying only `agent_runtime.db` does not capture the whole subject.
Copy associated study outputs and the configuration needed to restore the run
separately. Keep the owner stopped until the snapshot is complete.

## Reset And Delete

In ordinary mode, destructive admin actions require exact typed confirmations:

- Restart web server: confirmation must be `RESTART`
- Reset session: confirmation must be `RESET <session_key>`
- Delete user: confirmation must be `DELETE <platform>:<user_id>`

User deletion removes only the selected user's per-user data directory and live
sessions. Shared self-model, Life History, and research stores remain. See
[PRIVACY.md](../PRIVACY.md#deletion) for the full deletion contract.

Research mode rejects these administrative mutations and all DELETE requests
with `409`. Stop its owner before any manual deletion. For one user's local
records, follow [manual user deletion](../PRIVACY.md#manual-user-deletion-with-the-service-stopped);
for a fresh subject, follow the
[full runtime reset](../PRIVACY.md#full-runtime-and-research-subject-reset).
There is no broad "delete all data" control.

## Updating

**Source install:**

```bash
git pull
python3 -m pip install -e ".[dev]"
python3 -m pytest tests/test_interface.py tests/test_interface_v1.py -q
```

**Git install:**

```bash
python3 -m pip install --upgrade "git+https://github.com/balfiky/openrook.git"
```

Then restart `openrook-web`.

Identity files outside the package survive upgrades, including files beside an
external runtime config, in `OPENROOK_CONFIG_DIR`, or selected by `soul_path`.
Upgrades may replace the bundled `config/soul.yaml`; save outside the package to
retain an authored identity.

If your deployment has real user data, create a backup before upgrading.

## Self-Evolution Surfaces

These surfaces let an operator inspect and shape the identity-level
evolution layer described in
[ARCHITECTURE.md § Self-Evolution Model](ARCHITECTURE.md#self-evolution-model).

| Endpoint | Purpose |
|---|---|
| `GET /admin/identity/constitution` | Read the owner's letter |
| `PUT /admin/identity/constitution` | Replace the letter (≤2000 chars, whitespace-trimmed); a changed letter is offered to the character, which decides whether to read it |
| `POST /admin/life/offers/{id}/offer` | Offer a kept document or letter to the character again |
| `GET /admin/character/archives` | List archived characters |
| `POST /admin/character/replace` | Archive and replace the character (confirmation `REPLACE`) |
| `POST /admin/character/archives/{id}/restore` | Restore an archive (confirmation `RESTORE`) |
| `GET /admin/life/open-questions` | Read-only list of open questions with `?status=open\|pursuing\|resolved\|abandoned\|all` and counts |
| `POST /admin/testing/open-questions/{id}/abandon` | Testing control; transitions open/pursuing → abandoned and records the action in the Study log |
| `POST /admin/testing/open-questions/{id}/resolve` | Testing control; marks a question resolved and records the action in the Study log |
| `POST /admin/testing/metabolism/tick` | Testing control; manually triggers the wall-clock metabolism tick (rate-limited) and records the action in the Study log |

The Settings → **Life History** page shows the letter panel and a read-only
Open Questions list; the controls that abandon or resolve open questions and
trigger a manual metabolism tick live in Settings → **Testing** (and every use
is recorded in the Study log).

## Tests And Release Readiness

The repository includes a Makefile with three test entry points:

```bash
make test                 # non-UAT unit/integration suite, no live model required
make uat                  # 67 UAT tests, ~14 min, requires OPENROOK_UAT_LIVE=1 + a real backend
make uat-comprehensive    # one PASS/FAIL aggregator over the whole UAT suite
```

Use `make uat-comprehensive` before a public release for a single green/red
signal. See [UAT.md](UAT.md) for env vars, backend selection, headed mode,
and per-test artifact paths.

## Known Gaps

- **Removed unread configuration settings.** `character_independence`,
  `appraisal_use_llm`, `coherence_min_score`, `coherence_max_regenerations`,
  `learning_budget_kind`, `learning_max_questions_per_day`,
  `learning_max_seconds_per_day`, and `mcp_strict_categories` have been removed
  from the configuration API and Settings (old YAML files containing them still
  load cleanly). Use `research_mode` for the implemented persistent subject and
  read-only observation routes. Research birth manifests fix initial conditions
  across restart; starting a new condition requires a separate run.
- **No skill-from-URL download.** `skills.create_from_request` accepts a
  `source_url` argument but only stores it as a metadata reference — no
  fetch is performed. Operators acquire skills via paste, file path, or
  zip upload only.
- **Autobiographical learning is selective.** With `autobiographical_learning`
  enabled, salient distilled sessions enter Life History at session end,
  including first-use database creation. Research mode enables it automatically;
  ordinary chat leaves it opt-in. It is not a raw-transcript ingestion switch.

## Operational Notes

- Health probe: `GET /v1/health`
- Readiness probe: `GET /v1/ready`
- Admin diagnostics: `GET /admin/diagnostics`
- Stable integration API: `/v1/*`
- Built-in OpenAPI docs: `/docs`

When `api_key` is set, admin and integration calls need:

```bash
Authorization: Bearer <api_key>
```

The browser UI stores the token locally in the browser after you enter or rotate
it through the settings workspace.
