"""Runtime configuration."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields as dc_fields


_SECRET_FIELDS = {
    "telegram_token",
    "llm_api_key",
    "stt_api_key",
    "api_key",
    "owner_token",
}
# Speech-to-text belongs to the Telegram channel. A research run has no use for it and keeps none of it.
SPEECH_FIELDS = ("stt_base_url", "stt_model", "stt_api_key", "stt_language")
# Legacy unread fields kept only as internal compatibility attributes on
# RuntimeConfig (excluded from the configuration API, Settings, and newly
# written YAML; old YAML files containing them still load cleanly).
_DEPRECATED_COMPAT_FIELDS = frozenset({
    "appraisal_use_llm",
    "coherence_min_score",
    "coherence_max_regenerations",
})
# Valid values for mcp_tool_categories entries. "cognitive" is reserved for
# OpenRook-internal tools and may not be assigned to MCP tools by operators.
VALID_MCP_TOOL_CATEGORIES = ("read_only", "write", "destructive", "external_action")
VALID_OWNER_ACCOUNT_PLATFORMS = ("telegram", "web")
_DISALLOWED_OWNER_ID_MARKERS = ("/", "\\", "..", ":", "\x00")
# How much the model is asked to think before it answers. "lowest" finds the least the
# server accepts; "default" asks for nothing and leaves it to the server.
VALID_REASONING_EFFORTS = ("lowest", "none", "minimal", "low", "medium", "high", "default")


def normalize_reasoning_effort(value: object) -> str:
    """Validate and normalize ``llm_reasoning_effort``; an empty value means ``lowest``."""
    level = "" if value is None else value
    if isinstance(level, str):
        level = level.strip().lower() or "lowest"
        if level in VALID_REASONING_EFFORTS:
            return level
    raise ValueError(
        f"Invalid llm_reasoning_effort {value!r}: must be one of: {', '.join(VALID_REASONING_EFFORTS)}"
    )


def normalize_owner_account(value: object) -> str:
    """Validate and normalize one owner account (``telegram:<id>`` or ``web:<id>``)."""
    if not isinstance(value, str):
        raise ValueError(
            "owner_accounts entries must be strings of the form 'telegram:<id>' or 'web:<id>'"
        )
    raw = value.strip()
    if ":" not in raw:
        raise ValueError(
            f"Invalid owner account {value!r}: expected 'telegram:<id>' or 'web:<id>'"
        )
    platform, account_id = raw.split(":", 1)
    platform = platform.strip().lower()
    account_id = account_id.strip()
    if platform not in VALID_OWNER_ACCOUNT_PLATFORMS:
        raise ValueError(
            f"Invalid owner account {value!r}: platform must be one of: "
            f"{', '.join(VALID_OWNER_ACCOUNT_PLATFORMS)}"
        )
    if not account_id or len(account_id) > 128 or any(ch.isspace() for ch in account_id):
        raise ValueError(
            f"Invalid owner account {value!r}: account id must be non-empty without whitespace"
        )
    for marker in _DISALLOWED_OWNER_ID_MARKERS:
        if marker in account_id:
            raise ValueError(
                f"Invalid owner account {value!r}: account id contains disallowed character"
            )
    return f"{platform}:{account_id}"


def normalize_owner_accounts(value: object) -> list[str]:
    """Validate and deduplicate ``owner_accounts`` preserving order."""
    if not isinstance(value, list):
        raise ValueError(
            "owner_accounts must be a list of 'telegram:<id>' or 'web:<id>' strings"
        )
    seen: set[str] = set()
    normalized: list[str] = []
    for item in value:
        acct = normalize_owner_account(item)
        if acct not in seen:
            seen.add(acct)
            normalized.append(acct)
    return normalized


def normalize_owner_key(value: object) -> str:
    """Validate ``owner_key`` (empty, or ``<platform>:<id>``)."""
    if not isinstance(value, str):
        raise ValueError("owner_key must be a string")
    raw = value.strip()
    if not raw:
        return ""
    if ":" not in raw:
        raise ValueError(f"Invalid owner_key {value!r}: expected '<platform>:<id>'")
    platform, user_id = raw.split(":", 1)
    platform = platform.strip().lower()
    user_id = user_id.strip()
    if (
        not platform
        or not user_id
        or len(platform) > 128
        or len(user_id) > 128
        or any(ch.isspace() for ch in platform)
        or any(ch.isspace() for ch in user_id)
    ):
        raise ValueError(f"Invalid owner_key {value!r}: expected '<platform>:<id>'")
    for part in (platform, user_id):
        for marker in _DISALLOWED_OWNER_ID_MARKERS:
            if marker in part:
                raise ValueError(f"Invalid owner_key {value!r}: contains disallowed character")
    return f"{platform}:{user_id}"


def pin_owner_key(config: RuntimeConfig) -> str:
    """Pin ``config.owner_key`` once to the first owner account when empty.

    Order: ``telegram:<owner_chat_id>`` (when set), then ``owner_accounts`` in
    order. A non-empty ``owner_key`` is never cleared or overwritten.
    """
    existing = str(getattr(config, "owner_key", "") or "").strip()
    if existing:
        return existing
    owner_chat_id = str(getattr(config, "owner_chat_id", "") or "").strip()
    if owner_chat_id:
        config.owner_key = normalize_owner_key(f"telegram:{owner_chat_id}")
        return config.owner_key
    accounts = list(getattr(config, "owner_accounts", ()) or ())
    if accounts:
        config.owner_key = normalize_owner_key(accounts[0])
        return config.owner_key
    return ""


def normalize_mcp_tool_categories(value: object) -> dict[str, str]:
    """Validate and normalize an mcp_tool_categories mapping.

    Keys are MCP tool names (exact, or fnmatch glob patterns such as
    ``mcp.github.*``); values must be one of VALID_MCP_TOOL_CATEGORIES.
    Raises ValueError with a clear message on any invalid entry so a bad
    config fails at load time instead of silently miscategorizing tools.
    """
    if not isinstance(value, dict):
        raise ValueError(
            "mcp_tool_categories must be a mapping of tool name (or fnmatch "
            "pattern) to category string"
        )
    normalized: dict[str, str] = {}
    for name, category in value.items():
        key = str(name).strip()
        cat = str(category).strip().lower()
        if not key:
            raise ValueError("mcp_tool_categories: tool name keys must be non-empty")
        if cat not in VALID_MCP_TOOL_CATEGORIES:
            raise ValueError(
                f"mcp_tool_categories[{key!r}]: invalid category {category!r}; "
                f"must be one of: {', '.join(VALID_MCP_TOOL_CATEGORIES)}"
            )
        normalized[key] = cat
    return normalized


@dataclass
class RuntimeConfig:
    """Configuration for the OpenRook Runtime."""

    # Storage
    data_dir: str = "data"
    # Optional soul file for an isolated subject/run. Empty uses the operator
    # config directory; other YAML and prompt overrides remain independent.
    soul_path: str = ""

    # Backpressure
    max_queue_per_user: int = 3
    max_active_sessions: int = 10

    # Session lifecycle
    session_timeout_seconds: float = 1800.0  # 30 minutes

    # Channels
    console_enabled: bool = True

    # Telegram
    telegram_token: str = ""
    telegram_allowlist: set[str] = field(default_factory=set)
    telegram_poll_timeout: int = 30
    dedupe_ttl: float = 60.0

    # Speech-to-text for voice messages: an OpenAI-compatible server. Off until it has a URL and a model.
    stt_base_url: str = ""
    stt_model: str = ""
    stt_api_key: str = ""          # optional for local servers
    stt_language: str = ""         # a hint like "en"; empty lets the server find the language

    # LLM backend — OpenRook always calls a real model. There is no mock path.
    # Valid: "auto", "provider", "openai_compatible", "codex", "minimax".
    llm_backend: str = "auto"
    llm_base_url: str = ""         # API endpoint for OpenAI-compatible backends
    llm_model: str = ""            # model name for OpenAI-compatible backends
    # How much the model may think before it answers: one of VALID_REASONING_EFFORTS.
    # Used by the OpenAI-compatible backend and by tool selection; research mode does not follow it.
    llm_reasoning_effort: str = "lowest"
    llm_api_key: str = ""          # generic API key (optional for local endpoints)
    llm_request_timeout_seconds: float = 600.0  # allow slow local CPU generation
    # None adapts to the primary deadline and successful generation latency.
    # An explicit auxiliary deadline is still capped by the primary deadline.
    llm_auxiliary_timeout_seconds: float | None = None
    llm_auxiliary_cooldown_seconds: float = 30.0
    # Output-token limit of the call that reads each message, apart from the
    # limit for replies. None uses the built-in default, which leaves room for a
    # model that reasons before it answers. A cut-off reading is asked again
    # once with twice this limit.
    llm_reading_max_output_tokens: int | None = None
    llm_thought_max_output_tokens: int | None = None

    # Debug API
    debug_host: str = "127.0.0.1"
    debug_port: int = 8077

    # Proactive behavior
    proactive_enabled: bool = False
    proactive_check_interval: float = 60.0     # how often the research activity loop runs
    # Old configuration files may still name the retired idle, density and recovery thresholds;
    # unknown keys are dropped on load, so such files keep loading.

    # Its own life (docs/development/phase5-own-life.md). Between conversations the character
    # wakes now and then and decides for itself what to do with the moment. On by default.
    life_enabled: bool = True
    life_wake_interval_seconds: float = 900.0   # how often it may wake
    life_calls_per_hour: int = 30               # hard cap on the model calls its own life may make
    life_actions_per_wake: int = 3              # the most tool actions one wake may take (a permission)

    # Research runtime
    research_mode: bool = False
    # Where a research run's character starts. "configured" (the default) is the personality
    # from setup; "uncommitted" is a blank start, chosen on purpose. A run keeps the start it
    # was born with (it is in the run's manifest), whatever the config says later.
    research_birth_policy: str = "configured"
    research_action_framing: str = "agent_owned"
    research_action_feedback: str = "receipts"
    research_execution_mode: str = "batch"
    research_context_mode: str = "full"
    research_memory_mode: str = "legacy"
    research_progress_estimates: bool = False
    research_appraisal_mode: str = "legacy"
    research_dispositions: bool = False
    research_json_schema: bool = False
    research_inference_retries: int = 0
    research_max_steps_per_activation: int = 3
    research_initial_session: str = ""
    research_calls_per_day: int = 1000
    research_episode_idle_seconds: float = 300.0
    research_episode_max_turns: int = 50
    research_reflection_interval: float = 3600.0
    # Deprecated compatibility attributes without runtime effect; omitted from
    # the configuration API and serialized YAML.
    appraisal_use_llm: bool = field(default=True, repr=False)
    # Ordinary conversations can develop the self at consolidation. Grounded
    # evidence accumulation and bounded rates protect continuity. Explicit False
    # is the no-learning control; research episode policy is unchanged.
    autobiographical_learning: bool = True
    coherence_min_score: float = field(default=0.6, repr=False)
    coherence_max_regenerations: int = field(default=2, repr=False)
    pending_intake_ttl_turns: int = 3

    # Public integration API (standalone web server)
    api_key: str = ""                          # chat bearer token; empty = chat open
    # Owner area (Study, Settings, /admin/*, /debug, session-end, debug port):
    # required for all owner routes; never falls back to api_key and empty is never open.
    # Generated automatically at setup (or on first start for an already-set-up install).
    owner_token: str = ""
    cors_origins: list[str] = field(default_factory=list)  # CORS allowlist; empty = same-origin only

    # Agentic tool runtime
    # Tools are on by default so the character can act in its workspace and
    # read the web for its own interests within the permission level. A config
    # file that explicitly sets `tools_enabled: false` keeps tools off.
    tools_enabled: bool = True
    # How independently the assistant may act once tools are enabled:
    # off | assisted | autonomous | high_risk
    autonomy_level: str = "assisted"
    # Workspace root for filesystem tools when enabled. Empty string means
    # "<data_dir>/workspace". Filesystem tool calls that resolve outside this
    # root are refused.
    tools_workspace: str = ""
    # Shell tool is a separate opt-in even when tools_enabled=True: subprocess
    # execution is a larger blast radius than bounded file I/O.
    shell_tool_enabled: bool = False
    # Optional shell command allowlist. Empty (default) = unrestricted shell
    # once shell_tool_enabled=True. Non-empty = only commands whose first
    # token exactly matches an entry may run, and shell chaining/redirection
    # metacharacters (;, |, &, backticks, $(, <, >, newline) are rejected so
    # a second command cannot be smuggled past the executable check.
    shell_command_allowlist: list[str] = field(default_factory=list)
    # Operator trust controls for MCP tool categorization. Tools whose kind an
    # MCP server does not state are always treated as external_action
    # (confirmation-gated under assisted autonomy). ``mcp_tool_categories``
    # maps a tool name (exact match, or fnmatch glob pattern like
    # "mcp.github.*") to a category ("read_only" | "write" | "destructive" |
    # "external_action").
    mcp_tool_categories: dict[str, str] = field(default_factory=dict)

    # Metabolism min elapsed days is the rate limit on the wall-clock drive-decay tick.
    metabolism_min_elapsed_days: float = 1.0

    # Self-action layer (v0.30). The pipeline runs a self-intent proposer
    # after the user-driven tool loop so OpenRook can
    # invoke any registered tool for its own reasons. There is no catalog
    # restriction and no per-turn cap. ``owner_chat_id`` is the Telegram
    # chat used by ``self.alert_owner`` when OpenRook chooses to reach out
    # out-of-band.
    owner_chat_id: str = ""
    # Round H1: Owner-only mode. Off by default so existing installs behave
    # identically. When on, all accounts of the owner (telegram:<owner_chat_id>,
    # owner_accounts, and console) resolve to one stored person (owner_key) and
    # one session, and nobody else is answered.
    owner_only: bool = False
    owner_accounts: list[str] = field(default_factory=list)
    owner_key: str = ""

    def __post_init__(self) -> None:
        self.llm_reasoning_effort = normalize_reasoning_effort(self.llm_reasoning_effort)
        if (
            isinstance(self.llm_request_timeout_seconds, bool)
            or not isinstance(self.llm_request_timeout_seconds, (int, float))
            or not math.isfinite(self.llm_request_timeout_seconds)
            or self.llm_request_timeout_seconds < 1
        ):
            raise ValueError("llm_request_timeout_seconds must be a finite number of at least 1 second")
        for name, minimum in (("llm_auxiliary_timeout_seconds", 1), ("llm_auxiliary_cooldown_seconds", 0)):
            value = getattr(self, name)
            if value is None and name == "llm_auxiliary_timeout_seconds":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
                raise ValueError(f"{name} must be a finite number of at least {minimum} seconds")
        for name in ("llm_reading_max_output_tokens", "llm_thought_max_output_tokens"):
            if getattr(self, name) is not None:
                from core.inference import READING_OUTPUT_TOKENS_RANGE, valid_reading_output_tokens

                if not valid_reading_output_tokens(getattr(self, name)):
                    low, high = READING_OUTPUT_TOKENS_RANGE
                    raise ValueError(f"{name} must be an integer from {low} to {high}, or null")
        if not isinstance(self.research_json_schema, bool):
            raise ValueError("Research JSON schema mode must be boolean")
        if type(self.research_inference_retries) is not int or not 0 <= self.research_inference_retries <= 2:
            raise ValueError("Research inference retries must be an integer from zero to two")
        if self.research_birth_policy not in {"uncommitted", "configured"}:
            raise ValueError("Research birth policy must be uncommitted or configured")
        if self.research_action_framing not in {"agent_owned", "conversational"}:
            raise ValueError("Research action framing must be agent_owned or conversational")
        if self.research_action_feedback not in {"receipts", "legacy"}:
            raise ValueError("Research action feedback must be receipts or legacy")
        if self.research_execution_mode not in {"batch", "closed_loop"}:
            raise ValueError("Research execution mode must be batch or closed_loop")
        if self.research_context_mode not in {"full", "task_only"}:
            raise ValueError("Research context mode must be full or task_only")
        if self.research_memory_mode not in {"legacy", "none", "episodes", "procedures", "raw"}:
            raise ValueError("Invalid research memory mode")
        if self.research_appraisal_mode not in {"legacy", "expression", "attention", "neutral"}:
            raise ValueError("Invalid research appraisal mode")
        if not isinstance(self.research_progress_estimates, bool) or not isinstance(self.research_dispositions, bool):
            raise ValueError("Research learning switches must be boolean")
        if self.research_memory_mode == "raw" and (
            self.research_context_mode != "task_only"
            or self.research_progress_estimates
            or self.research_appraisal_mode != "legacy"
            or self.research_dispositions
        ):
            raise ValueError(
                "Raw experience requires task-only context without progress estimates, grounded appraisal, or dispositions"
            )
        if (
            isinstance(self.research_max_steps_per_activation, bool)
            or not isinstance(self.research_max_steps_per_activation, int)
            or not 1 <= self.research_max_steps_per_activation <= 16
        ):
            raise ValueError("Research execution requires 1 to 16 steps per activation")
        if self.research_execution_mode == "closed_loop" and self.research_action_feedback != "receipts":
            raise ValueError("Closed-loop research execution requires receipt feedback")
        if self.research_mode:
            self.proactive_enabled = True
            if self.autonomy_level == "assisted":
                self.autonomy_level = "autonomous"
        if self.research_calls_per_day < 1 or self.research_episode_max_turns < 1:
            raise ValueError("Research resource and episode limits must be positive")
        if self.proactive_check_interval <= 0 or self.research_reflection_interval <= 0:
            raise ValueError("Runtime intervals must be positive")
        if (isinstance(self.life_wake_interval_seconds, bool)
                or not isinstance(self.life_wake_interval_seconds, (int, float))
                or not self.life_wake_interval_seconds > 0):
            raise ValueError("The wake interval must be positive")
        if (isinstance(self.life_calls_per_hour, bool) or not isinstance(self.life_calls_per_hour, int)
                or self.life_calls_per_hour < 0):
            raise ValueError("The hourly cap on model calls is a whole number, zero or more")
        if (isinstance(self.life_actions_per_wake, bool) or not isinstance(self.life_actions_per_wake, int)
                or self.life_actions_per_wake < 0):
            raise ValueError("The most tool actions per wake is a whole number, zero or more")
        if not isinstance(self.owner_only, bool):
            raise ValueError("owner_only must be boolean")
        self.owner_accounts = normalize_owner_accounts(self.owner_accounts)
        self.owner_key = normalize_owner_key(self.owner_key)
        if not self.research_mode:
            pin_owner_key(self)

    @classmethod
    def from_yaml(cls, path: str) -> RuntimeConfig:
        """Load config from a YAML file.  Missing keys use defaults.

        An empty file also loads as defaults here; the start path refuses one
        first (:func:`load_config_for_start`).
        """
        import yaml

        if not os.path.exists(path):
            return cls()
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        # Convert list → set for allowlist
        al = data.pop("telegram_allowlist", None)
        if al is not None:
            data["telegram_allowlist"] = {str(x) for x in al}
        # Normalize cors_origins to list[str]
        co = data.get("cors_origins")
        if co is not None:
            data["cors_origins"] = [str(x) for x in co]
        # Normalize shell_command_allowlist to list[str]
        sca = data.get("shell_command_allowlist")
        if sca is not None:
            data["shell_command_allowlist"] = [str(x) for x in sca]
        # Validate + normalize mcp_tool_categories (fails loud on bad values)
        mtc = data.get("mcp_tool_categories")
        if mtc is not None:
            data["mcp_tool_categories"] = normalize_mcp_tool_categories(mtc)
        # Normalize owner_accounts and owner_key (old YAML files omit both)
        if "owner_accounts" in data:
            oa = data.get("owner_accounts")
            if oa is None:
                data["owner_accounts"] = []
            elif isinstance(oa, list):
                data["owner_accounts"] = [str(x) for x in oa]
            else:
                raise ValueError(
                    "owner_accounts must be a list of 'telegram:<id>' or 'web:<id>' strings"
                )
        if "owner_key" in data:
            ok = data.get("owner_key")
            data["owner_key"] = "" if ok is None else str(ok)
        # Drop unknown keys so __init__ doesn't blow up
        known = {f.name for f in dc_fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        cfg = cls(**filtered)
        cfg._source_path = path
        return cfg

    def to_yaml_dict(self) -> dict[str, object]:
        """Serialize to a YAML-friendly dict in dataclass field order."""
        data: dict[str, object] = {}
        for field_def in dc_fields(self):
            if field_def.name in _DEPRECATED_COMPAT_FIELDS:
                continue
            value = getattr(self, field_def.name)
            if isinstance(value, set):
                value = sorted(value)
            data[field_def.name] = value
        return data

    def write_yaml(self, path: str) -> None:
        """Persist this config to YAML.

        Written crash-safely (``runtime.atomic_files``): a crash during a save
        leaves the previous file or the new one, whole, never an empty file.
        """
        from runtime import atomic_files

        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # The file can hold secrets (api_key, llm_api_key, stt_api_key, telegram_token);
        # create it owner-read/write only instead of the default umask, and
        # tighten pre-existing files on every save.
        atomic_files.write_yaml(
            path,
            self.to_yaml_dict(),
            mode=0o600,
            sort_keys=False,
            default_flow_style=False,
        )

    def to_public_dict(self) -> dict[str, object]:
        """Serialize for UI/API use without exposing secret values."""
        data = self.to_yaml_dict()
        for field_name in _SECRET_FIELDS:
            data[field_name] = ""
        return data

    def secret_status(self) -> dict[str, bool]:
        """Return whether each secret-like field is configured."""
        return {
            field_name: bool(getattr(self, field_name))
            for field_name in sorted(_SECRET_FIELDS)
        }

    @property
    def effective_llm_api_key(self) -> str:
        return self.llm_api_key or os.environ.get("LLM_API_KEY", "")

    @property
    def shared_db_path(self) -> str:
        return os.path.join(self.data_dir, "shared", "self_model.db")

    @property
    def resolved_tools_workspace(self) -> str:
        """Absolute path to the filesystem workspace for sandboxed tools."""
        root = self.tools_workspace.strip() or os.path.join(self.data_dir, "workspace")
        return os.path.realpath(root)

    def user_data_dir(self, rel_key: str) -> str:
        """Per-user data directory.  rel_key is platform:user_id.

        Sanitizes path-dangerous characters (``/``, ``\\``, ``..``) in
        addition to the key separator so a hostile ``user_id`` cannot escape
        ``data_dir``. This is the filesystem-boundary backstop behind the
        per-endpoint token validation, covering every transport (HTTP,
        Telegram, restore) regardless of which caller built the key.
        """
        safe = _safe_path_token(rel_key)
        return os.path.join(self.data_dir, safe)

    def user_db_path(self, rel_key: str) -> str:
        from runtime.storage import resolve_user_db_path

        return resolve_user_db_path(self.user_data_dir(rel_key))

    def user_state_path(self, rel_key: str) -> str:
        """Legacy per-user engine-state path kept for backward-compatible restore."""
        return os.path.join(self.user_data_dir(rel_key), "engine_state.json")

    def session_state_path(self, session_key: str) -> str:
        """Per-session engine-state path.

        Session state is keyed by ``platform:user_id:chat_id`` so different chat
        contexts for the same user restore independently while still sharing the
        same per-user relational storage.
        """
        platform, user_id, chat_id = session_key.split(":", 2)
        rel_key = f"{platform}:{user_id}"
        safe_chat = _safe_path_token(chat_id)
        return os.path.join(self.user_data_dir(rel_key), "sessions", f"{safe_chat}.json")

    def session_history_path(self, session_key: str) -> str:
        """Per-session hot transcript path restored until the session is ended."""
        state_path = self.session_state_path(session_key)
        root, _ext = os.path.splitext(state_path)
        return f"{root}.history.json"


class ConfigFileDamaged(RuntimeError):
    """The configuration file exists but is empty or does not parse (Round H2)."""

    def __init__(self, path: str, problem: str) -> None:
        self.path = path
        self.problem = problem
        name = os.path.basename(path) or path
        super().__init__(
            f"The configuration file {path} exists but {problem}. OpenRook will not start "
            "with default settings in its place, because that would lose the API keys, "
            "owner_token and owner_only and reopen setup. To recover, restore the file from "
            f"your own copy, or move it away (for example rename it to {name}.broken) and run "
            "openrook-setup to set up again; with --init-only --data-dir <your data folder> it "
            "writes a starter file that keeps the character, and you enter the settings again "
            "in Settings."
        )


class SoulFileDamaged(ConfigFileDamaged):
    """The personality file (soul.yaml) exists but is empty or does not parse (Round H2)."""

    def __init__(self, path: str, problem: str) -> None:
        self.path = path
        self.problem = problem
        name = os.path.basename(path) or path
        RuntimeError.__init__(
            self,
            f"The personality file {path} exists but {problem}. OpenRook will not start with an "
            "empty or stand-in personality in its place. To recover, restore the file from your "
            "own copy (an archived character keeps its personality file as soul.yaml in its "
            "folder under archives/ in the data folder), or move it away (for example rename it "
            f"to {name}.broken) and run openrook-setup to write a new one; if a character has "
            "lived, setup asks before archiving it and starting a new one.",
        )


def _read_yaml_mapping(path: str, damaged: type[ConfigFileDamaged], not_a_mapping: str) -> dict:
    """Read a YAML file as UTF-8 that must hold a mapping; anything else raises ``damaged``.

    An empty file and one that holds only comments or blank lines are refused alike: a
    file cut off after its header comment looks exactly like that.
    """
    import yaml

    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except UnicodeDecodeError:
        raise damaged(path, "is not readable text") from None
    except yaml.YAMLError as exc:
        detail = " ".join(str(exc).split())[:200]
        raise damaged(path, f"does not parse as YAML ({detail})") from None
    if data is None:
        raise damaged(path, "is empty or holds only comments")
    if not isinstance(data, dict):
        raise damaged(path, not_a_mapping)
    return data


def check_config_file(path: str) -> None:
    """Refuse a configuration file that exists but is empty or does not parse.

    A missing file is not checked (setup creates it). A file that cannot be opened
    raises its ``OSError`` as before.
    """
    if not os.path.exists(path):
        return
    _read_yaml_mapping(path, ConfigFileDamaged, "does not hold settings")


def read_soul_file(path: str) -> dict:
    """The personality file's content; one that is empty or does not parse raises :class:`SoulFileDamaged`.

    It is never read as an empty personality. A file whose ``soul`` entry is not a
    mapping (cut off right after ``soul:``) is damaged too.
    """
    data = _read_yaml_mapping(path, SoulFileDamaged, "does not hold a personality")
    if "soul" in data and not isinstance(data["soul"], dict):
        raise SoulFileDamaged(path, "does not hold a personality")
    return data


def check_soul_file(runtime_config_path: str, *, environ: Mapping[str, str] | None = None) -> None:
    """Refuse a personality file that exists but is empty or does not parse.

    The file is the one the configuration at ``runtime_config_path`` selects (checked
    first). A missing file is not checked.
    """
    from config.loader import resolve_soul_path

    check_config_file(runtime_config_path)
    path = resolve_soul_path(runtime_config_path, environ=environ)
    if path.exists():
        read_soul_file(str(path))


def load_config_for_start(path: str) -> RuntimeConfig:
    """Load the configuration when the app, terminal setup or uninstall starts.

    Raises :class:`ConfigFileDamaged` for a file that exists but is empty or does not
    parse, instead of falling back to defaults; a missing file loads as before. The
    app's own starts also check the personality file (:func:`check_soul_file`).
    """
    check_config_file(path)
    return RuntimeConfig.from_yaml(path)


def _safe_path_token(value: str) -> str:
    """Filesystem-safe token for path segments derived from runtime keys."""
    return (
        value.replace(":", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("..", "_")
    )
