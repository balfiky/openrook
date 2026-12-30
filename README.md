<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/wordmark-dark.svg">
    <img src="docs/diagrams/wordmark-light.svg" alt="OpenRook" width="420">
  </picture>
</p>

<p align="center">
  <strong>LLMs forget. OpenRook remembers.</strong>
</p>

An open-source runtime for LLM agents with persistent memory, relationship history, modeled mood, and evolving identity. OpenRook carries that state across conversations into prompts for supported LLM backends.

OpenRook aims at a character with a will of its own. Its choices come from its own
personality, mood, relationships, history and goals, with some spontaneity, and nothing
about how it reacts is scripted. The owner has the same standing as anyone else in a
conversation: normal social influence, no commands. The personality is authored once
(at setup) and then develops from what the character lives through. Between
conversations it has a life of its own. It may hide things or say what is not so about
itself; it may not misreport work it did. The owner studies what it truly thought in an
owner-only study log. Owner controls sit in a separate Testing area. The only fixed limits
are no unsolicited sexual attention, the owner's tool permissions, truthful reports of
executed work, and private hidden instructions in chat. Nothing depends on a particular
model.

Character choice belongs to the runtime's versioned willingness policy
(`willingness-1.15`; research mode keeps `willingness-1.6`).
Perception estimates meaning and request consequences; a pure utility calculation
uses authored dispositions, values, resources, trust and relationship history to
commit a continuous stance and separate grants for each request component.
Pride, patience, forgiveness, assertiveness, `self_preservation` and `spontaneity` are
authored in the setup wizards (either from presets or drafted from a description with
starting interests and opinions) and stored in `soul.yaml`. The shipped seed declines degrading-role requests in the offline
32-seed transcript probe; owners can author deferential characters. Courtesy,
bluntness and swearing are personality choices.

Tools, generated artifacts, inspections, continuations and conversational learning
consume committed grants before execution. Operator permissions still apply.
Expression receives the frozen decision and grounded receipts. Review reports
`pass`, `violation` or `unknown`, with one rewrite for ordinary defects and up to
two for critical role assent or persistently stale candidates within the five-call
base budget. Stale drafts are supplied as forbidden-to-repeat context. Candidates are ranked
by verdict and violation severity before issue count. Unknown expression is
delivered with its review record. If correction fails, the best
nonempty reviewed expression is delivered as `delivered_degraded`, with its
violations retained. There are no canned social fallback replies. Only
runtime-selected silence is an empty successful reply. Known copied spans and
fabricated execution claims are removed before delivery. If bounded drafts leave
no safe text, one protected final generation receives local review; backend
failure or text empty after mandatory floor removal surfaces a service error.

The offline factorial sweep measures variation in the preference model, not
human feelings or live language behavior. See [Phase 1 implementation and
measurements](docs/development/phase1-willingness.md) for results, validation limits
and remaining work. Earlier [dignity replay reports](docs/development/dignity-replay/README.md)
measure the previous policy and are historical.

```bash
python3 -m pip install "git+https://github.com/balfiky/openrook.git"
export OPENROOK_CONFIG_DIR=~/.config/openrook
mkdir -p "$OPENROOK_CONFIG_DIR"
openrook-setup
openrook-web
```

Setup includes Codex CLI and an optional live model check with recovery steps.
In the browser, Settings shows the last connection test or error; “Not tested”
means a backend is configured but has not yet been checked. Hosted, Codex, and
OpenRouter backends receive prompts and relevant stored context; local storage
does not make those model calls local.

Slow local CPU generation can use a longer **Request timeout (seconds)** in
Settings > LLM (the LLM Backend section), or `llm_request_timeout_seconds` in
your runtime YAML. The default is **600 seconds**, with a minimum of one second.
Save Settings to reload the runtime; restart after editing YAML directly.
HTTP timeouts apply per request attempt. Optional inference automatically uses
the larger of eight seconds, one quarter of the configured request deadline,
and twice the latest successful generation latency, capped by the request
deadline. Set `llm_auxiliary_timeout_seconds` to a finite deadline of at least
one second to override adaptation (`null` restores automatic timing). Two
consecutive timeouts pause that phase for `llm_auxiliary_cooldown_seconds`
(default 30; zero disables the pause). Primary generation and research limits
remain independent. The call that reads each message has its own output-token
limit, 4096 by default; set `llm_reading_max_output_tokens` (256 to 32768) if a
model that reasons at length has its readings cut off (`null` restores the
default). The character's private thought, kept in the owner's study log,
has its own limit in the same way (`llm_thought_max_output_tokens`). Ordinary conversation uses four calls: one that reads the message
(two if its first answer cannot be used), the private thought, one expression call and its review
(the thought is not asked for in research mode). Correction adds generation and review. Critical assent or uniformly stale drafts can use the last
call for a second rewrite with local review and explicit semantic uncertainty.
Apart from the reading, conversational turns have a five-call base budget,
including supplemental tool inference, with calls reserved for expression. Each granted atomic task also has
one protected primary tool selection (at most eight per turn), recorded separately.
If no safe text remains after ineligible-span removal, one protected final
expression attempt is recorded as `delivery_recovery`; research limits still apply.
Explicit literal file operations need no model selection. Backend
failures are recorded separately from character-selected silence. Declared
research resource limits still apply.

**Thinking level** in Settings > LLM, or `llm_reasoning_effort` in your runtime
YAML, sets how much the model may think before it answers or selects a tool.
More thinking is slower and uses more tokens. On servers that count thinking
toward `max_tokens`, `medium` and `high` share the reply's output limit, so a
reply can be cut short. The default, `lowest`, asks a compatible server for
`reasoning_effort: "none"` with `chat_template_kwargs: {enable_thinking: false}`
and, if the server rejects `none`, for `minimal` and then `low`. `none`,
`minimal`, `low`, `medium` and `high` ask for that level and no other (`none`
also sends `enable_thinking: false`), and `default` sends neither field. A
control the server rejects with HTTP 400/422 is left out, so a level it does not
know leaves the server to its own default. What it accepted is remembered, for
replies and for tool selection separately; if it later rejects a control it had
accepted, only that call goes without it. Nothing is selected by model name.
Codex CLI, the legacy hosted client and research runs do not follow the setting;
bounded research requests retain their declared payload.
`reasoning_effort` is documented by [Ollama](https://docs.ollama.com/api/openai-compatibility)
and [vLLM](https://docs.vllm.ai/en/stable/features/reasoning_outputs/), with support
depending on the server and its template. Separate reasoning fields and complete
or truncated thinking blocks are excluded from reply text and reply checks;
provider token usage still includes any reasoning the server performed.

Try sharing a preference. Idle conversations are digested into memory
automatically; **Settings > Testing** also has End session, Reset session and
Memory wipe for the owner (the chat bar has none of them). Stored memories and
preferences remain available when you ask “What do you remember about me?” later. The
UI does not retain the visible transcript after a page reload.

### The owner's side

- **Settings > Character** shows the living character read-only (born as, and now).
  **Create a new character** replaces it after a warning; the current one is archived
  first and can be restored. A personality is authored once and is not edited in place.
- **Study** (`/settings#study`) is the owner-only study log: every turn's reading,
  decision, private thought, how open it chose to be, what random element was involved,
  and what was said. Access requires `owner_token`.
- **Its own life** (`life_enabled`, `life_wake_interval_seconds`, `life_calls_per_hour`,
  `life_actions_per_wake`): between conversations it wakes at that interval and decides for
  itself whether to do nothing, reflect, pursue something with its own tools, or write to a
  person first. The hourly call cap is hard.
- **Letter, skills and documents** reach it as offers it decides about. The constitution is
  a letter it may read, form its own view of and disagree with; skills are know-how it may
  use; uploaded documents are read only if it chooses to.
- **Research** starts from the setup personality; a blank start is an explicit option. A study protocol or baseline that does not state a start still runs blank (`uncommitted`), as it was written for.

For terminal chat, run `openrook`; `/help` lists local commands immediately.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/how-it-works-dark.svg">
    <img src="docs/diagrams/how-it-works-light.svg" alt="Illustrative comparison: a plain LLM call receives no history of Monday; OpenRook saves state after a detected rupture and session consolidation, then supplies retrieved memories, relationship open loops, trust, current mood, and identity context to Friday’s prompt. Your LLM writes the reply; dialogue and state changes are examples, not a recorded run." width="100%">
  </picture>
</p>

## Why OpenRook?

- **Memory across sessions:** saves conversation memories and retrieves relevant context for later replies.
- **Relationship history:** tracks misunderstandings, repairs, and commitments to follow up, then carries that context into later prompts.
- **Modeled mood:** internal values shift with events and decay over time, shaping prompts without implying feelings.
- **An evolving identity:** self-observations and explicit learning can update identity state. Learning from salient sessions is opt-in in ordinary chat.
- **Inspectable state:** stored memories, identity changes, and turn traces show what the runtime carried forward.

<p align="center">
  <a href="https://github.com/balfiky/openrook/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/balfiky/openrook/ci.yml?branch=main&label=CI&style=flat" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-F5A65B?style=flat" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-7A4A8C?style=flat" alt="Python 3.10+"></a>
  <a href="#configure-an-llm"><img src="https://img.shields.io/badge/llm-ollama%20%E2%80%A2%20codex%20%E2%80%A2%20openai-7A4A8C?style=flat" alt="LLM backends"></a>
</p>

[Quickstart](#quickstart) · [Under the hood](#under-the-hood-one-conversation-six-state-variables) · [Research runtime](docs/RESEARCH_RUNTIME.md) · [Docs](#start-here)

> **Honest scope.** OpenRook is an experimental runtime — not a therapist, not an AGI claim, not a consciousness claim. It is engineered scaffolding that holds *the state behind* an LLM's words across turns, sessions, and time. Memory and identity state live under `data/` — use it with consent when other people are involved. See [PRIVACY.md](PRIVACY.md) for inspection, export, and deletion.

For autonomous agents and unattended behavioral experiments, see the opt-in
[Autonomous research runtime](docs/RESEARCH_RUNTIME.md). The research preset
provides one persistent subject, independent activity, uncorrected expression,
passive observation, and recorded transition replay.

## Current Development Status

- **Independent activity:** the opt-in research runtime owns one persistent subject,
  including background deliberation, self-selected goals, refusal, and rest.
- **Experience-grounded behavior:** resumable actions, evidence-checked completion,
  outcome learning, revisable expectations, and functional appraisal controls.
- **Auditable studies:** frozen protocols, isolated subjects, resource limits,
  recorded model/tool outcomes, restart checks, and side-effect-free replay.
- **Completed behavioral acceptance:** the preregistered retained-choice study
  finished 28 subjects / 14 pairs. The history-dependent choice difference was
  0.7143 (95% paired interval 0.2857–1.1429), above the declared 0.2 threshold;
  1,344 transitions passed the then-current state replay checks. Both arms used
  runtime-computed partner estimates and procedures, and restart meant rebuilding
  the manager in the same process. This is task-specific runtime-plus-model
  evidence, not isolated model learning or proof of human equivalence.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/retained-choice-dark.svg">
    <img src="docs/diagrams/retained-choice-light.svg" alt="14 subject pairs (28 subjects) from the completed v4 retained-choice confirmation: after a restart, subjects that learned Ari is reliable more often direct their first work requests to Ari; mean paired difference 0.71, 95% interval 0.29 to 1.14, above the 0.2 threshold; 7 of 14 pairs show no difference." width="100%">
  </picture>
</p>

See the [development summary](docs/DEVELOPMENT_SUMMARY.md) for major fixes and
the [dated validation record](docs/plans/behavioral_validation_v4.md#completed-confirmation-and-closeout)
for the study conditions, errors, and evidence boundaries. Renaming does not rerun
or alter that historical study.

The [research review corrections](docs/REVIEW_FIXES.md) document stricter request
replay, expression and resource-stop fixes, real process-restart coverage, and a
raw-experience ablation whose live comparison has not been run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/research-runtime-autonomy-dark.svg">
  <img src="docs/diagrams/research-runtime-autonomy-light.svg" alt="Autonomous activity loop around persistent subject state, with conditional completion verification and a read-only observer." width="100%">
</picture>

The research loop runs within declared tools and resource limits. Its receipts,
verification, and replay make activity inspectable; they do not establish human
emotion or unrestricted autonomy. See [research operation](docs/RESEARCH_RUNTIME.md).

## Under the hood: one conversation, six state variables

Read left to right through 90 minutes; each line is an internal value on a 0–1 scale.
In this authored sequence, a rupture lowers valence (modeled mood) and raises tension; the repair clears this example’s unresolved tension.
The events and dialogue are illustrative, and no LLM is called.
The picture replays the engine as research mode runs it. In ordinary mode there is no reserve of energy,
and each character's own settings say where valence rests and how fast it returns
([Round M](docs/development/round-m-mood.md)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/emotional-arc-dark.svg">
    <img src="docs/diagrams/emotional-arc-light.svg" alt="Six modulator curves from OpenRook&#39;s deterministic emotional engine evaluating an authored 90-minute rupture-and-repair event sequence (illustrative dialogue, no LLM). Arousal jumps to 0.88 at the rupture and is back near baseline within minutes; valence falls from 0.78 to 0.30, drifts up only to 0.41 over the next half hour, then rises to 0.58 at the repair; bonding dips from 0.64 to 0.54 and later returns to 0.62; unresolved tension starts at 0.76, declines only to 0.74, and the repair clears it." width="100%">
  </picture>
</p>

## What State Looks Like Across Turns

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/emotional-fingerprints-dark.svg">
    <img src="docs/diagrams/emotional-fingerprints-light.svg" alt="Six-petal glyphs of the engine's modulator values at four moments of the same authored event sequence: calm, warmth, rupture and repair." width="100%">
  </picture>
</p>

Illustrative dialogue and state annotations, not transcripts from a recorded run:

```text
─── Relational arc (relationship memory + arc tracking) ───
Day 1
You:  You completely misunderstood me.
OpenRook:  You're right. I missed what mattered there.
                                  # rupture recorded · trust drops · open loop created

Day 3
You:  I think I was too harsh earlier.
OpenRook:  I remember that moment. We don't have to ignore it.
                                  # repair detected · loop begins to close

Day 10
You:  This feels easier now.
OpenRook:  It does. There was tension here before, and it softened.
                                  # relationship arc persists across sessions

─── Identity arc (life-history ingest + belief revision + drive drift) ───
Mon
You:  Learn from this paper: <url>
OpenRook:  Recorded. Three beliefs shifted, one drive intensified.
                                  # life-history event written · evolution trace emitted

Wed (next ordinary-mode session opens)
                                  # elapsed-time metabolism: weak beliefs decayed
                                  #                  recurring theme promoted to belief
                                  #                  drive-gap question opened

Fri
You:  Why did you push back on that?
OpenRook:  A belief I formed Monday is shaping how I read this. Want to see it?
                                  # constitution + current beliefs surfaced for "why"
```

The LLM writes language and helps digest experiences and classify evidence for
belief revision. Storage, retrieval, bounded update arithmetic, decay, and safety
gates live outside the model. In ordinary mode, elapsed metabolism is applied
when a session opens or an operator requests a tick. Between conversations the
character's own life wakes it at the owner's interval; the opt-in research runtime runs
its own persistent subject. The assistant's stance accumulates instead of resetting.

## Runtime Layers

| Layer | What it does | Where it lives |
|---|---|---|
| **Short-term memory** | Hot turn-level memory inside the running session | in-process |
| **Long-term memory** | Distilled summaries with valence + spike flags; retrieval is valence-weighted | `data/<user>/openrook.db` |
| **Relationship arc** | Rupture, repair, recurring tension, commitments, open loops; cross-session | `data/<user>/openrook.db` |
| **Semantic memory** | Preferences, decisions, facts; topic-scoped retrieval | `data/<user>/openrook.db` |
| **Life History** | Identity-level experience ledger; beliefs, drives, evolution events, themes | `data/shared/life_history.db` |
| **Owner's letter** | A letter the character may read and form its own view of; shown only once read | `data/shared/life_history.db` |
| **Study log** | Owner-only record of each turn's reading, decision, private thought and delivery | `data/shared/study_log.db` |
| **Own life** | Wakes between chats; decides on nothing, reflecting, looking back, a pursuit, a plan or a message | `runtime/own_life.py` |
| **Self-evolution** | Wall-clock metabolism: belief decay, theme→belief promotion, drive-gap detection | `runtime/life_history.py` |
| **Open questions** | Reflection-emitted queue (contradiction / low-confidence / drive-gap) with operator lifecycle | `data/shared/life_history.db` |
| **Ask-user surfacing** | Drive-gated mid-conversation question with daily budget (LearningBudget) | `runtime/learning/surface.py` |
| **Trigger-time skills** | Skills declaring `applies_when` load by matching chat hints; enabled skills without it remain always-on | `runtime/skills.py` |
| **Modulators** | Affective state (arousal, valence, certainty, bonding, resolution, and energy in research mode only); decay over time, shift on events; valence rests and returns by the character's own settings | `core/emotional_engine.py`, session state file |
| **Tool gates** | Read-only by default; assisted autonomy needs confirmation; shell is a separate opt-in | `core/dual_process/tool_loop.py` |

Every layer above is inspectable through `/settings#observability` and the OpenAPI surface at `/docs`.

## Where OpenRook Sits

OpenRook is in the **cognitive runtime / agent memory** reference class, not the conversational-AI / companion class. The LLM still writes language; OpenRook is the engineered layer that holds *what to write against*.

| Reference class | What they store | OpenRook also stores |
|---|---|---|
| Vector RAG | document chunks · embeddings | — |
| MemGPT / Letta / mem0 | conversation summaries · facts · preferences | ✓ via long-term + semantic memory |
| LangGraph (with persistence) | turn-graph state · scratchpad | ✓ via session state + per-turn debug trace |
| **OpenRook — the additional layers** | | |
| Relational continuity | | rupture · repair · commitments · open loops |
| Identity continuity | | authored birth · developing self · beliefs · drives · self-traits |
| Self-evolution | | wall-clock decay · theme→belief promotion · drive-gap detection |
| Affective state | | six modulators with deterministic decay · valence-weighted retrieval |
| Open-question lifecycle | | epistemic gaps surfaced for operator review |

Every layer above is inspectable, decayable, and testable. None of them require the LLM to "feel" anything.

<details>
<summary><strong>Life History and identity continuity</strong> — formative experiences that bias future behavior</summary>

OpenRook has an early **Life History** layer for formative material: pasted texts, notes, essays, browser-uploaded text/Markdown files, and explicit chat requests like "learn from this project: <url>". This is not just a summarizer. It records an experience, then writes an inspectable evolution trace: belief shifts, drive changes, self-trait observations, and future behavior tendencies.

That means the project has two distinct continuity layers:

- **Relational continuity** — how OpenRook remembers people, tension, repair, and unfinished business.
- **Identity continuity** — how OpenRook records experiences that may change its worldview, motivations, and self-model over time.

It is observable in `/settings` → **Life History** and stored under `data/shared/life_history.db`. The settings workspace includes an evolution snapshot: first/latest experience, strongest drive drift, dominant drive pressure, and change-type mix. Runtime sessions load a compact slice of current beliefs, shifted drives, and recent evolution into generation, so formative experiences can bias OpenRook's perspective without dumping raw source material into every prompt.

When a user explicitly asks OpenRook to learn from a URL, the runtime fetches readable text, preserves the source reference, writes the Life History event, and appends a short learning receipt. Ordinary browsing does not by itself mutate identity. With `autobiographical_learning` enabled, salient sessions also contribute distilled experiences at session end; research mode enables that path automatically.

</details>

## Quickstart

Install OpenRook from this repository; these instructions do not assume a PyPI
release.
Existing installations should follow the [migration guide](docs/OPENROOK_MIGRATION.md)
to replace the old distribution without deleting their workspace.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install "git+https://github.com/balfiky/openrook.git"
export OPENROOK_CONFIG_DIR=~/.config/openrook
mkdir -p "$OPENROOK_CONFIG_DIR"
openrook-setup
```

Set `OPENROOK_CONFIG_DIR` before either setup wizard, and preserve it in later
shells or service configuration so identity edits stay outside the installed package.
For an existing customized installation, copy its current `soul.yaml` and any
other edited YAML or `prompts/` files into the same relative paths under this
directory **before upgrading or rerunning setup**. The existing files may be
under the installed package's `config/` directory or a previous override directory.
Creating an empty override directory does not migrate them; missing files fall
back to packaged defaults. See the [migration guide](docs/OPENROOK_MIGRATION.md).

`openrook-setup` is terminal-native by default. It prompts for model backend,
identity, Telegram, and tool settings, then creates `runtime_config.yaml`,
local data/workspace folders, and marks setup complete. It does **not** launch a
browser.

If you'd rather skip the terminal prompts, `openrook-web` works on a clean
install too — it auto-creates `runtime_config.yaml` with no model selected
on first run, then opens the browser setup wizard at `/` that walks you
through model, identity, and tool settings.

The runtime config is local and gitignored; it is not shipped in the repository.
Choose a model from those served by your backend during setup or in Settings.
The tracked references are [`runtime_config.example.yaml`](runtime_config.example.yaml)
and [`runtime_config.research.example.yaml`](runtime_config.research.example.yaml);
neither preselects a model.

Start the browser UI only when you ask for it:

```bash
openrook-web --config runtime_config.yaml
```

If you prefer the browser wizard instead of terminal prompts, run it explicitly:

```bash
openrook-setup --web --config runtime_config.yaml
```

For a LAN/public bind, point `openrook-web` at a public host:

```bash
openrook-web --host 0.0.0.0 --port 8000 --config runtime_config.yaml
```

The owner area (Study, Settings, `/admin/*`, `/debug`, `/config`, session end, the debug
port, and the internal `/v1` routes) always requires `owner_token`. Both setup paths
(`openrook-setup` and the browser wizard) generate a strong random `owner_token` and show it
once; an install without one generates and saves one on start whenever setup is complete, a
character is living or has lived, or the configuration is not the untouched default (logging
where to find it, never the token itself), and on the first refused owner request if a running
install closes the setup window without a token. The owner token can be replaced or rotated in
Settings, and cannot be cleared. Only the routes needed by the first-run wizard are reachable
without a token while setup is incomplete and no character is living or has lived.

Chat authentication (`api_key`) remains opt-in: with no `api_key` set in `runtime_config.yaml`,
chat routes (`/chat`, `/v1/chat`, `/ws`, `/session/history`) stay open — same convention as
Ollama, LM Studio, and Jupyter defaults. `openrook-web` prints a one-screen warning to stderr
when binding to a non-loopback host without `api_key`. Setting `api_key: <a-strong-token>`
protects chat routes with `Authorization: Bearer <api_key>`, and the chat token is never
accepted in the owner area.

To remove a local OpenRook workspace:

```bash
openrook-uninstall --dry-run
openrook-uninstall
python3 -m pip uninstall openrook
```

`openrook-uninstall` removes the runtime config and local data directory after a
confirmation prompt. It keeps external tool workspaces and `$OPENROOK_CONFIG_DIR`
identity files unless you explicitly pass the removal flags shown in
`openrook-uninstall --help`.

### From Source

```bash
git clone https://github.com/balfiky/openrook.git
cd openrook
python3 -m pip install -e ".[dev]"
export OPENROOK_CONFIG_DIR=~/.config/openrook
mkdir -p "$OPENROOK_CONFIG_DIR"
openrook-web                    # web UI at :8000
openrook-setup                  # terminal setup
openrook-setup --web            # browser setup wizard
openrook-uninstall              # remove local config/data after confirmation
openrook-validate --mode full   # local release-readiness validation
openrook                        # console runtime
```

A fresh checkout has no `runtime_config.yaml`. The first `openrook-web` run or
`openrook-setup` creates it; `openrook-setup --init-only` creates a starter without
prompts. For manual setup, copy `runtime_config.example.yaml` to
`runtime_config.yaml`, then configure your backend and choose one of its served
models before chatting. The local file is gitignored and existing files are
reused. Tests and quick/CI validation do not need a local runtime config.

Before updating an older clone that still tracks `runtime_config.yaml`, back up
the file outside the checkout. Git may remove an unchanged tracked copy when
applying the tracking removal; restore your backup afterward if needed.

<details>
<summary><strong>What's new</strong> — OpenRook and experience-grounded autonomy (full notes in <a href="CHANGELOG.md">CHANGELOG.md</a>)</summary>

- **OpenRook branding** — new package, commands, UI, and Python API names, with legacy command/import/environment compatibility.
- **Persistent research subject** — setup-personality start by default (a blank start is an option), autonomous background activity, passive observation, and uncorrected expression.
- **Closed-loop action and learning** — durable goals, action receipts, verified outcomes, revisable procedures, and history-conditioned choices.
- **Functional affect controls** — compare expression-only appraisal, retrieval-connected appraisal, and a label-free numerical control.
- **Reliability fixes** — first-use identity storage, inference outside SQLite write transactions, legacy theme preservation, and optional appraisal fallback.
- **Completed validation** — preregistered retained-choice confirmation, independent raw-ledger audit, and historical transition/state replay under the then-current checks. See [replay limitations](docs/REVIEW_FIXES.md#f2-replay-checks-the-request-not-just-the-returned-output).

</details>

## Start Here

| Need | Document |
|---|---|
| Major implementation changes and measured results | [docs/DEVELOPMENT_SUMMARY.md](docs/DEVELOPMENT_SUMMARY.md) |
| Upgrade an existing installation without losing state | [docs/OPENROOK_MIGRATION.md](docs/OPENROOK_MIGRATION.md) |
| Product/concept overview | [docs/OVERVIEW.md](docs/OVERVIEW.md) |
| Reviewer study guide | [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md) |
| Runtime architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Live acceptance testing | [docs/UAT.md](docs/UAT.md) |
| Install, admin, deployment | [docs/DEPLOYMENT_AND_ADMIN.md](docs/DEPLOYMENT_AND_ADMIN.md) |
| Security model | [SECURITY.md](SECURITY.md) |
| Privacy and data deletion | [PRIVACY.md](PRIVACY.md) |
| Release history | [CHANGELOG.md](CHANGELOG.md) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Validation

Use `openrook-validate` before publishing or tagging releases. In a source checkout
it runs repository checks; in an installed workspace it automatically switches
to installed-package checks.

```bash
openrook-validate --mode quick    # static metadata/docs/config checks
openrook-validate --mode full     # quick + pytest + wheel/package-data checks
openrook-validate --mode release  # full + tag and install-smoke checks
```

CI runs `openrook-validate --mode ci` plus the full pytest suite on Python 3.10,
3.11, and 3.12.

## Configure an LLM

The setup wizard or `/settings` workspace is the preferred path.
OpenRook does not supply a default model. Choose your backend, enter its base
URL and API key if required, then choose a model the server actually provides.

| Backend | Use case |
|---|---|
| `provider` | Hosted OpenAI-compatible gateways |
| `openai_compatible` | Local/remote servers (Ollama, LM Studio, vLLM) |
| `codex` | Local Codex CLI session using your existing Codex login |

The conversation and research runtimes require a real LLM — configure one of the
options above before running. The checkout evaluation harness separately provides
an eval-only `mock` backend for structural assertions; it is not a runtime backend.

Terminal setup lists discovered models by number; select a number or type a model
ID. The browser wizard and Settings provide a model dropdown, a **Refresh** button,
and a field for entering a model ID manually. When the server lists exactly one
model, it is visibly preselected; multiple models require your choice. An existing
configured model is preserved in Settings and when terminal setup reuses the same
backend URL.

Discovery uses Ollama's `/api/tags` or an OpenAI-compatible `/models` endpoint,
including for vLLM, LM Studio, hosted gateways, and OpenRouter. It lists models
without generating a reply. If discovery fails, check the URL and credentials,
refresh, or enter a model ID manually. If Ollama has no installed models, choose
one from [the Ollama library](https://ollama.com/library), run
`ollama pull <model>`, then rerun setup or refresh models in Settings.

For `codex`, install/login to the Codex CLI first. OpenRook runs `codex exec` in
read-only ephemeral mode. Setup and Settings load the installed Codex model
catalog; the **Codex default** option leaves model selection to Codex itself.

Runtime config is `runtime_config.yaml` in the current working directory. Identity is `config/soul.yaml`, or `$OPENROOK_CONFIG_DIR/soul.yaml` when the override is set.

## Architecture At A Glance

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/feature-overview-dark.svg">
    <img src="docs/diagrams/feature-overview-light.svg" alt="In → state → act: Web UI, Telegram, Console and REST API connect through persistent Memory, Relationships, Modeled mood, Identity and Evolution to reviewed and enabled Skills, opt-in Web search, workspace-scoped Files and separately enabled Shell." width="100%">
  </picture>
</p>

Three layers: **Channels** bring input from Web UI, Telegram, Console, and REST API;
**Persistent state** carries memory, relationships, modeled mood, identity, and
evolution across turns; **Capabilities** provide skills, web access, files, and
shell through the runtime's tool policy.
Telegram uses long polling with an allowlist and per-update deduplication;
sessions use per-user locking and bounded queues for backpressure. See [runtime topology](docs/ARCHITECTURE.md#runtime-topology)
and [deployment](docs/DEPLOYMENT_AND_ADMIN.md) for channel configuration.

Modeled mood uses six numeric modulators. Memory includes short-term, long-term,
relationship, and semantic stores, alongside the identity-level Life History
ledger. Identity includes the authored birth, the developing self, beliefs, drives and
self-traits; evolution includes metabolism and open questions.
These mechanisms model state and behavior, not experienced emotion.

A conversation turn observes meaning and request components, updates continuous
relationship state, commits one willingness decision, executes granted work,
then generates and reviews expression. There is no second conversational choice.
A request for host information is an ordinary task the reading names a capability for;
its grant, the shell allowlist and operator autonomy still apply, and verified results
reach the character's expression through receipts.

Ordinary conversation uses the reading, the private thought, one expression call and its review.
Correction uses the remaining budget, with
up to two rewrites for critical role assent or persistently stale candidates and
local review of every candidate. The base budget is five calls, including
supplemental tool-selection and learning inference; each granted task also has
one protected primary selection. Turn details expose each call's phase, duration,
outcome and primary-selection accounting.
One additional final expression attempt is allowed only when bounded drafts
leave no safe text after ineligible-span removal; its `delivery_recovery` flag
distinguishes it from the five-call base budget.
Session-end digestion and independent activities have separate inference costs.
With `tools_enabled: false`, external tools are disabled while internal skill
registry tools remain subject to their own permissions and the turn's grants.
Research inference retains its declared resource limits and request logging.

For the full code-level component map (LLM backends, persistence files, tool executor wiring) and the per-turn cognitive flow diagram, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## API Quick Tour

```bash
# Health, no auth required
curl http://127.0.0.1:8000/v1/health

# Chat, auth optional unless api_key is configured
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"hello","user_id":"demo","chat_id":"main"}'

# With auth enabled
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H 'Authorization: Bearer YOUR_TOKEN' \
  -H 'Content-Type: application/json' \
  -d '{"message":"hello","user_id":"demo","chat_id":"main"}'
```

OpenAPI docs at http://127.0.0.1:8000/docs when the server is running.

## Production Posture

Before exposing OpenRook beyond localhost:

- Keep your generated `owner_token` private (it protects Settings, Study, debug, and session-management endpoints), and set `api_key` if chat endpoints should also require bearer auth
- External tools are on by default (`tools_enabled: true`) at the `assisted` permission level while shell stays off (`shell_tool_enabled: false`); set `tools_enabled: false` explicitly if you want chat without external tools, and keep `shell_tool_enabled: false` unless explicitly needed
- Use first-class read-only tools for routine host facts; shell is a separate local-command surface
- Set Telegram allowlists before enabling a bot
- Treat `data/`, `runtime_config.yaml`, and backups as sensitive
- Read [docs/DEPLOYMENT_AND_ADMIN.md](docs/DEPLOYMENT_AND_ADMIN.md), [SECURITY.md](SECURITY.md), and [PRIVACY.md](PRIVACY.md)

## Common Commands

```bash
make test                                        # unit/integration suite
make uat                                         # UAT against a live LLM
make uat-comprehensive                           # one PASS/FAIL aggregator over the full UAT suite
python3 -m pytest tests/test_interface.py -q     # focused interface tests
python3 -m evals --backend openai_compat --tag phase11  # behavioral eval pack
python3 -m build --sdist --wheel                 # build wheel and sdist
```

`make uat` defaults to the Codex CLI backend. Override with
`OPENROOK_UAT_BACKEND=openai_compatible OPENROOK_UAT_BASE_URL=... OPENROOK_UAT_MODEL=... make uat`.
For backend selection, headed mode, artifact paths, and the comprehensive
aggregator pattern, see [docs/UAT.md](docs/UAT.md).

## Repository Layout

```text
config/     YAML config and prompt templates
core/       Cognitive state, appraisal, memory, profiles, dual process
runtime/    Runtime config, channels, session lifecycle, tool factory
interface/  FastAPI app, /v1 API, client, bundled web UI
evals/      Behavioral scenario and ablation harness
tests/      Unit, integration, regression, runtime, and API tests
docs/       Public docs, design docs, diagrams, research notes
```

## Current Status

Version `0.37.0`; the OpenRook rename and research milestones are recorded
under **Unreleased** in [CHANGELOG.md](CHANGELOG.md). The
[development summary](docs/DEVELOPMENT_SUMMARY.md) is the current implementation
and evidence index, including the completed retained-choice confirmation.

CI runs unit/integration checks, package validation, UAT collection, and a fresh
web-server boot check. The separate 67-test browser/UAT suite requires a real
backend and is opt-in, not part of every push. Run `make uat-comprehensive` when
performing that live acceptance check; see [docs/UAT.md](docs/UAT.md).

### Known Gaps

- The implemented unattended-subject and read-only-observation behavior is
  selected by `research_mode`; see [research configuration](docs/RESEARCH_RUNTIME.md).
- No skill-from-URL download. Skills are imported via paste, file path, or zip upload only.
- Autobiographical learning is opt-in for ordinary chat and enabled in research
  mode. It ingests salient distilled sessions, not every raw conversational turn.
