# Security Policy

## Supported Versions

OpenRook is currently a research prototype. Only the `main` branch is
supported. There are no backported security fixes.

## Reporting a Vulnerability

Please **do not** file public GitHub issues for security or privacy
vulnerabilities. Instead, email the maintainer directly:

- **Contact:** balfiky@yahoo.com
- **Subject prefix:** `[openrook-security]`

Please include:

- A description of the issue and the impact
- Steps to reproduce, ideally with a minimal script or config
- Your suggested fix if you have one

You should receive an acknowledgement within a few business days. We'll work
with you on a disclosure timeline. Public disclosure should wait until a fix
is available or we've agreed on a timeline.

## Known Sensitive Surfaces

These areas process or persist potentially sensitive user content and warrant
extra scrutiny:

- `runtime/sessions/persistence.py` — writes per-session engine state to
  `data/<platform>_<user_id>/sessions/<chat_id>.json` and active hot
  transcripts to `data/<platform>_<user_id>/sessions/<chat_id>.history.json`.
  `data/` is gitignored; never commit it.
- `core/memory/long_term.py`, `core/memory/relationship.py`,
  `core/memory/semantic.py` — SQLite tables in `data/<platform>_<user_id>/openrook.db`
  storing distilled user memory (`memories`), relationship events
  (`relationship_events`), open loops (`open_loops`), and semantic preferences
  (`semantic_memories`). The shared self-model lives in
  `data/shared/self_model.db`. See [PRIVACY.md](PRIVACY.md) for full layout.
- `runtime/life_history.py` — shared identity-level experience and evolution
  storage in `data/shared/life_history.db`. Pasted text and local-file
  excerpts can be persisted as evidence for belief/drive changes.
- `runtime_config.yaml` — local, gitignored, and created on first run or by setup;
  may contain API keys. The secret fields
  (enumerated in `runtime/config.py:_SECRET_FIELDS`) are `telegram_token`,
  `llm_api_key`, `stt_api_key`, `api_key`, and `owner_token`. Keep real values out of
  committed files; use `runtime_config.example.yaml` as the tracked starter
  and inject real values locally or via environment variables.
- `interface/api.py` and `interface/v1.py` — CORS and bearer-auth handling.
  The default `cors_origins: []` is same-origin only; avoid widening it
  without careful thought.
- `llm_backend: codex` — delegates response generation to the local Codex CLI.
  OpenRook invokes it with `codex exec --sandbox read-only --ephemeral`; keep
  `OPENROOK_CODEX_WORKDIR` unset unless the backend should have read-only context
  from a specific local directory.
- `runtime/channels/telegram.py` — allowlist logic controls who can chat.
  Misconfiguration exposes the system to arbitrary Telegram users, whose photos
  and voice messages are then downloaded, transcribed and read as well. It decides
  before anything is fetched. The bot token is part of every Telegram URL, so it is
  taken out of raised errors and of what `httpx` logs
  (`runtime/security.py::hide_bot_tokens_in_logs`).
- `/admin` — operator console for configuration, diagnostics, redacted export,
  backup, guarded session reset, guarded user deletion, skill management,
  and Life History intake/observability. Set `api_key` before exposing the
  server beyond localhost.

## Agentic Tool Runtime

OpenRook ships with a builtin agentic tool layer (`openrook_tools/builtin/`) covering
`fs.*`, `web.*`, `browser.*`, `calendar.*`, `system.*`, `self.*`, and `shell.run_command`.
**External tools are on by default** (`tools_enabled: true`) at the `assisted`
permission level, while `shell.run_command` remains a separate opt-in
(`shell_tool_enabled: false`). A configuration file that states
`tools_enabled: false` keeps external tools disabled while `runtime/tools.py`
still wires OpenRook's internal **skill-registry tools** (`skills.*`). At the
default `assisted` level, the character's own between-chat activity may read
locally, write only inside its own `<workspace>/own` folder, and use
`web.search` and `web.fetch`; browser tools, the shell, and writes outside
`own/` remain refused at that level.

Additionally, the native tool-controller system prompt
(`openrook_tools/native_orchestrator.py`) only emits the "diagnose, install,
retry" directive — which lets the model unilaterally run package-manager
commands on missing-dependency errors — when
`autonomy_level: high_risk`. Under `assisted` (default) and `autonomous`
the prompt explicitly instructs the model to report dependency failures
honestly rather than silently install packages.

When you turn external tools on:

- Filesystem tools are sandboxed to
  `tools_workspace` — paths that resolve outside that directory are
  refused. The default workspace is `<data_dir>/workspace`.
- Life History local-file intake also reads only from `tools_workspace`;
  operators should treat that workspace as readable by the assistant runtime.
- `shell.run_command` is a **separate** opt-in via `shell_tool_enabled: true`
  because subprocess execution has a larger blast radius than bounded
  file I/O. The shell tool's layered model is: two opt-in flags
  (`tools_enabled` + `shell_tool_enabled`) → the autonomy confirmation gate
  (assisted autonomy confirms every destructive action; only `high_risk`
  skips confirmation entirely) → a hard 600s
  timeout cap on every command → an optional `shell_command_allowlist` plus
  a workspace-default working directory. When `cwd` is omitted, commands run
  in `tools_workspace` instead of the server process directory; an explicit
  `cwd` is still honored (and a missing one is a clean tool error, not an
  exception).
- `shell_command_allowlist` (default empty) narrows the blast radius: when
  non-empty, only commands whose first token exactly matches an entry may
  run, and chaining/redirection metacharacters (`;`, `|`, `&`, backticks,
  `$(`, `${`, `<`, `>`, newline) are rejected so a second command — or
  env-var content smuggled via `${...}` expansion — cannot slip past the
  executable check. Allowlist mode deliberately trades
  shell features (pipes, redirects, substitution, expansion) for containment. Be
  plain about the alternative: with an **empty** allowlist and
  `autonomy_level: high_risk`, the shell tool is full remote code
  execution as the server user — by design.
- MCP tool categories are never guessed from English words in the tool name or
  description (`openrook_tools/mcp/adapter.py`). An external tool whose kind
  the server does not explicitly state (and that has no operator pin) is
  always treated as `external_action`, so it requires confirmation under
  `assisted` autonomy regardless of its name. Operators can pin categories per
  tool via `mcp_tool_categories` (exact name or fnmatch pattern →
  `read_only`/`write`/`destructive`/`external_action`; invalid values fail at
  config load). Legacy `mcp_strict_categories` entries in older config files
  are ignored on load.
- Outbound web access (`web.fetch`, `web.extract_text`, browser tools,
  LLM backend base URLs and the speech-to-text URL) is guarded against SSRF by
  `runtime/security.py::validate_http_url`: literal private/loopback/
  link-local/reserved IPs are rejected, non-literal hostnames are DNS-
  resolved (A + AAAA) and every resolved address must pass the same
  policy, unresolvable hosts are rejected, and HTTP redirects are
  followed manually with each hop re-validated (capped at 5 hops).
  Local LLM backends (`localhost`/loopback, e.g. ollama) are allowed via
  `allow_loopback`; trusted deployments can opt into private targets with
  `OPENROOK_ALLOW_PRIVATE_WEB_FETCH` / `OPENROOK_ALLOW_PRIVATE_LLM_URLS`. Known
  residual risk: validation resolves DNS at check time while the request
  resolves again at connect time, leaving a TOCTOU/DNS-rebinding window;
  back the guard with egress controls where that matters.
- The HTTP surface (`/chat`, `/v1/chat`) routes user messages through the
  same regex intent parser, so authenticating the endpoint is not a
  substitute for sandboxing — an authenticated attacker (or the user's
  own mis-addressed command) can still reach the tool layer. Set
  `api_key` and keep `shell_tool_enabled: false` unless you trust every
  caller.

OpenRook separates **owner** authentication (`owner_token`) from **chat**
authentication (`api_key`):

- **Owner routes always require `owner_token`.** Both setup paths (`openrook-setup`
  and the browser setup wizard) generate a strong random `owner_token` and show it
  once. An install with no `owner_token` generates one on start whenever setup is
  marked complete, a character is living or has lived, or the configuration is not
  the untouched default — saving it to the loaded configuration file and logging
  one line stating where to find it (never logging the token itself). If the
  configuration file cannot be written, an error naming the file (not the token)
  is logged, `owner_token` stays empty, and the app starts with the owner area
  closed. Owner routes — `/admin/*`, `/study/*`,
  `/debug`, `/config` (GET and POST), `/session/end`, `/v1/sessions/*`
  (including `end`), `/v1/owner/*`, `/v1/profiles/*`, `/v1/memory/*`,
  `/v1/config`, `/v1/tools`, `/v1/soul`, `/v1/persona/state`, `/v1/users/*`,
  `/v1/research/*`, `include_debug` on `/v1/chat`, and the standalone debug port
  (`debug_host:debug_port`) — refuse requests without a valid `owner_token`, never
  fall back to `api_key`, and are never open when `owner_token` is empty. The only
  exception is a brand-new install where setup is not yet complete and no character
  is living or has lived, where only the routes needed by the setup wizard are
  reachable without a token. When a running install has the setup window closed
  and still has no `owner_token`, the first refused owner request generates and
  saves one and refuses that request with 401 pointing to the configuration file.
  The owner token can be rotated (`POST /admin/owner-token/rotate`, leaving the
  old token active if saving fails) or replaced with a typed value, and cannot be
  cleared; token comparisons are constant-time over UTF-8 bytes, and `owner_token`
  is scrubbed from error text and omitted from exports and research records.
- **Chat routes use opt-in `api_key` auth.** With no `api_key` set in
  `runtime_config.yaml`, chat routes (`/chat`, `/v1/chat`, `/ws`,
  `/session/history`, `/chat/inbox`, `/chat/inbox/ack`) stay open — matching local
  LLM tool conventions. On a non-loopback bind (`--host 0.0.0.0` or any
  non-`127.0.0.1`/`localhost`/`::1` value), `openrook-web` prints a warning to
  stderr when `api_key` is empty. Set `api_key: <a-strong-token>` to require
  `Authorization: Bearer <api_key>` on chat routes whenever more than one person
  can reach the host. The chat token is never accepted on owner routes, and the
  owner token is not accepted on chat routes when `api_key` is set.
- **Public bootstrap endpoints** are static HTML/assets (`GET /`, `GET /settings`),
  `GET /chat/status` (which returns only the character's name, readiness, and
  whether setup is needed — no settings, secrets, or personality), `/v1/health`,
  and `/v1/ready`.
- **Debug port binding:** starting the standalone debug server on a non-loopback
  `debug_host` is refused unless `owner_token` is configured.
- **Telegram owner commands** (`/why`, `/state`, `/debug`, `/status`, `/mental`,
  `/mood`, `/persona`, `/memory`, `/loops`, `/repair`, `/new`, `/reset`) run only
  in the owner's private chat (`owner_chat_id`). In groups they produce no inner
  state, even when sent by the owner, and help text lists them only to the owner
  in private.

On first run the launcher auto-creates `runtime_config.yaml` with safe defaults
(no LLM configured yet, tools off, shell off, no Telegram) if the file does not
already exist, so a clean `pip install` → `openrook-web` flow works without a
separate `openrook-setup` step. The browser setup wizard at `/` walks the operator
through model, identity, and tool settings and finishes by generating the owner
token.

## Responsible Use

OpenRook persists emotional and relational state about its users. Do not deploy it
against people who have not consented to that persistence. See
[PRIVACY.md](PRIVACY.md) for retention and deletion guidance and
[docs/DEPLOYMENT_AND_ADMIN.md](docs/DEPLOYMENT_AND_ADMIN.md) for deployment
hardening.
