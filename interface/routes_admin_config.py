"""Admin console config endpoints: status, config, codex models, LLM/telegram/storage tests.

Split out of ``interface/routes_admin.py``, which aggregates this router and
re-exports the handlers. Handlers resolve shared helpers and mutable globals
late through the ``interface.api`` module object (``api_mod``) so test
monkeypatching on ``interface.api`` keeps working.
"""

from __future__ import annotations

import asyncio
import copy
import os
from pathlib import Path
import time
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from interface import api as api_mod
from runtime import atomic_files
from runtime.config import (
    VALID_REASONING_EFFORTS,
    RuntimeConfig,
    normalize_owner_account,
    normalize_reasoning_effort,
)
from runtime.llm.diagnostics import check_llm_connection, llm_health
from runtime.llm.discovery import discover_llm_models
from runtime.people import (
    first_owner_account_conflict,
    is_linked_owner_account,
    pin_owner_key,
    stored_person_conflict,
)
from runtime.security import generate_owner_token, is_loopback_host, looks_unconfigured
from runtime.sessions.manager import SessionManager
from runtime.unknown_accounts import UnknownAccountsStore

router = APIRouter(dependencies=[Depends(api_mod._require_owner)])


class AdminConfigUpdateRequest(api_mod.ConfigUpdateRequest):
    """Admin-console config update.

    Extends the existing web Settings payload with optional setup-state
    handling while preserving the same save semantics.
    """

    setup_completed: bool | None = None
    consent_acknowledged: bool | None = None


class AdminLLMTestRequest(BaseModel):
    """Validate saved or draft LLM settings.

    ``live`` is intentionally opt-in so opening the admin console cannot
    accidentally call a paid or remote provider.
    """

    llm_backend: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_reasoning_effort: str | None = None
    llm_request_timeout_seconds: float | None = Field(default=None, ge=1, allow_inf_nan=False)
    llm_api_key: str = ""
    clear_llm_api_key: bool = False
    live: bool = False

    @field_validator("llm_reasoning_effort")
    @classmethod
    def _known_reasoning_effort(cls, value: str | None) -> str | None:
        return None if value is None else normalize_reasoning_effort(value)


class AdminLLMModelsRequest(BaseModel):
    """List models using saved settings or unsaved backend credentials."""

    llm_backend: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str = ""
    clear_llm_api_key: bool = False
    discovery_api: Literal["auto", "ollama", "openai"] = "auto"


class AdminTelegramTestRequest(BaseModel):
    telegram_token: str = ""
    clear_telegram_token: bool = False
    telegram_allowlist: list[str] | None = None


class AdminStorageTestRequest(BaseModel):
    data_dir: str | None = None
    tools_workspace: str | None = None
    create_missing: bool = True


class AdminOwnerAccountRequest(BaseModel):
    """Pair one owner account (``telegram:<id>`` or ``web:<browser id>``)."""

    account: str = ""
    platform: str = ""
    account_id: str = ""


@router.get("/admin/status")
async def admin_status() -> dict:
    """Operator-facing runtime/config status for the admin console."""
    config = api_mod._load_runtime_config()
    manager = api_mod.get_session_manager()
    return _admin_status_payload(config, manager)


@router.get("/admin/config")
async def admin_get_config() -> dict:
    """Redacted config plus metadata for the admin console."""
    config = api_mod._load_runtime_config()
    return _admin_config_payload(config, saved=True)


@router.get("/admin/codex/models")
async def admin_codex_models() -> dict:
    """Return the installed Codex CLI model catalog for settings UI dropdowns."""
    config = api_mod._load_runtime_config()
    if not api_mod.codex_cli_available():
        return {
            "ok": False,
            "available": False,
            "models": [],
            "selected_model": config.llm_model,
            "error": "Codex CLI is not on PATH.",
        }
    try:
        models = await asyncio.to_thread(api_mod.list_codex_models)
    except Exception as exc:
        return {
            "ok": False,
            "available": True,
            "models": [],
            "selected_model": config.llm_model,
            "error": api_mod._redact_error(str(exc), config),
        }
    return {
        "ok": True,
        "available": True,
        "models": models,
        "selected_model": config.llm_model,
    }


@router.post("/admin/llm/models")
async def admin_llm_models(req: AdminLLMModelsRequest) -> dict:
    """Discover models without saving draft settings or running generation."""
    existing = api_mod._load_runtime_config()
    config = RuntimeConfig(**existing.to_yaml_dict())
    if req.llm_backend is not None:
        config.llm_backend = req.llm_backend
    if req.llm_base_url is not None:
        config.llm_base_url = req.llm_base_url.strip()

    # A newly entered destination must not receive an unrelated saved/env key.
    same_destination = (
        config.llm_backend == existing.llm_backend
        and config.llm_base_url.rstrip("/") == existing.llm_base_url.rstrip("/")
    )
    key = existing.effective_llm_api_key if same_destination else ""
    if req.clear_llm_api_key:
        key = ""
    elif req.llm_api_key.strip():
        key = req.llm_api_key.strip()
    return await asyncio.to_thread(
        discover_llm_models, config, discovery_api=req.discovery_api, api_key=key,
    )


@router.post("/admin/config")
async def admin_update_config(req: AdminConfigUpdateRequest) -> dict:
    """Save config through the admin-console contract."""
    result = await api_mod.update_config(req)
    config = api_mod._load_runtime_config()
    generated_owner_token = ""
    if req.setup_completed and not (config.owner_token or "").strip():
        resolved_path = str(Path(api_mod.RUNTIME_CONFIG_PATH).expanduser().resolve())
        candidate = generate_owner_token()
        staged = copy.copy(config)
        staged.owner_token = candidate
        try:
            staged.write_yaml(resolved_path)
        except OSError as exc:
            safe_err = str(exc).replace(candidate, "[redacted]")
            api_mod._log.error(
                "Could not save generated owner_token to %s: %s",
                resolved_path,
                safe_err,
            )
            raise HTTPException(
                status_code=500,
                detail=f"Could not save generated owner token to {resolved_path}.",
            ) from None
        generated_owner_token = candidate
        config.owner_token = generated_owner_token
        api_mod._owner_token_save_failed.discard(resolved_path)
        api_mod._sync_owner_token_secrets(config)
    if req.setup_completed is not None or req.consent_acknowledged:
        _write_admin_state(
            config,
            setup_completed=bool(req.setup_completed),
            last_config_save_at=time.time(),
            consent_acknowledged=req.consent_acknowledged or False,
        )
    # Saving reloaded the runtime and stopped its background work. With setup now recorded as
    # complete (saved above), its own life starts here, without a restart (Round H4).
    api_mod.start_background_work(config)
    payload = _admin_config_payload(
        config,
        saved=True,
        message=result.get("message"),
        reloaded_web_manager=bool(result.get("reloaded_web_manager")),
        restart_required_fields=(
            result.get("apply_state", {}).get("restart_required_fields", [])
        ),
        runtime_reload=result.get("runtime_reload", {}),
    )
    if generated_owner_token:
        payload["generated_owner_token"] = generated_owner_token
    return payload


@router.post("/admin/owner-token/rotate")
async def admin_rotate_owner_token() -> dict:
    """Generate a new owner token, save it to the config file, and show it once."""
    config = api_mod._load_runtime_config()
    resolved_path = str(Path(api_mod.RUNTIME_CONFIG_PATH).expanduser().resolve())
    new_token = generate_owner_token()
    staged = copy.copy(config)
    staged.owner_token = new_token
    try:
        staged.write_yaml(resolved_path)
    except OSError as exc:
        safe_err = str(exc).replace(new_token, "[redacted]")
        api_mod._log.error(
            "Could not save rotated owner_token to %s: %s",
            resolved_path,
            safe_err,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Could not save new owner token to {resolved_path}; the existing owner token is unchanged.",
        ) from None
    config.owner_token = new_token
    api_mod._owner_token_save_failed.discard(resolved_path)
    api_mod._sync_owner_token_secrets(config)
    return {
        "ok": True,
        "owner_token": new_token,
        "config_path": resolved_path,
        "message": "Generated a new owner token and saved it. Save it now; it is shown once.",
    }


def _owner_accounts_payload(config: RuntimeConfig, browser_user_id: str = "") -> dict:
    """Payload shared by GET/POST/DELETE ``/admin/owner/accounts``."""
    owner_chat_id = str(config.owner_chat_id or "").strip()
    accounts: list[dict[str, object]] = []
    seen: set[str] = set()
    if owner_chat_id:
        tg_acct = f"telegram:{owner_chat_id}"
        seen.add(tg_acct)
        accounts.append({
            "account": tg_acct,
            "platform": "telegram",
            "account_id": owner_chat_id,
            "source": "owner_chat_id",
            "removable": False,
        })
    for acct in config.owner_accounts:
        if acct in seen:
            continue
        seen.add(acct)
        plat, acct_id = acct.split(":", 1)
        accounts.append({
            "account": acct,
            "platform": plat,
            "account_id": acct_id,
            "source": "owner_accounts",
            "removable": True,
        })
    browser_id = browser_user_id.strip()
    browser_acct = f"web:{browser_id}" if browser_id else ""
    linked = bool(browser_id) and is_linked_owner_account(config, "web", browser_id)
    has_conflict = (
        bool(browser_acct)
        and not linked
        and stored_person_conflict(config, browser_acct)
    )
    unknown = UnknownAccountsStore(config.data_dir).list() if config.data_dir else []
    return {
        "owner_only": bool(config.owner_only),
        "owner_key": config.owner_key,
        "owner_chat_id": owner_chat_id,
        "owner_accounts": list(config.owner_accounts),
        "accounts": accounts,
        "browser": {
            "user_id": browser_id,
            "account": browser_acct,
            "linked": linked,
            "has_conflict": has_conflict,
        },
        "unknown": unknown,
    }


@router.get("/admin/owner/accounts")
async def admin_get_owner_accounts(
    user_id: str = "",
    x_openrook_user_id: str | None = Header(default=None, alias="X-OpenRook-User-Id"),
) -> dict:
    """List the owner's accounts, this browser's link state, and unknown private Telegram senders."""
    browser_id = (user_id or x_openrook_user_id or "").strip()
    if browser_id:
        try:
            api_mod._reject_path_traversal_ids(browser_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"user_id: {exc}") from exc
    config = api_mod._load_runtime_config()
    return _owner_accounts_payload(config, browser_id)


@router.post("/admin/owner/accounts")
async def admin_add_owner_account(
    req: AdminOwnerAccountRequest,
    user_id: str = "",
    x_openrook_user_id: str | None = Header(default=None, alias="X-OpenRook-User-Id"),
) -> dict:
    """Add an account (``telegram:<id>`` or ``web:<browser id>``) to ``owner_accounts``."""
    raw = req.account.strip()
    if not raw and req.platform.strip() and req.account_id.strip():
        raw = f"{req.platform.strip()}:{req.account_id.strip()}"
    try:
        normalized = normalize_owner_account(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    existing = api_mod._load_runtime_config()
    browser_id = (user_id or x_openrook_user_id or "").strip()
    if not browser_id and normalized.startswith("web:"):
        browser_id = normalized.split(":", 1)[1]

    owner_chat_id = str(existing.owner_chat_id or "").strip()
    already_owner_chat = bool(owner_chat_id) and normalized == f"telegram:{owner_chat_id}"
    already_in_list = normalized in existing.owner_accounts

    pinned_owner_key = api_mod._effective_pinned_owner_key(existing)
    # Determine what owner_key will be after adding this account (never overwriting a pinned key).
    effective_owner_key = pinned_owner_key
    if not effective_owner_key:
        if owner_chat_id:
            effective_owner_key = f"telegram:{owner_chat_id}"
        elif existing.owner_accounts:
            effective_owner_key = existing.owner_accounts[0]
        else:
            effective_owner_key = normalized

    conflict = first_owner_account_conflict(
        existing,
        accounts=[normalized],
        owner_key=effective_owner_key,
    )
    if conflict:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Account {conflict} already has its own stored person. "
                f"Wipe {conflict} first before linking it to the owner."
            ),
        )

    if already_owner_chat or already_in_list:
        staged_values = existing.to_yaml_dict()
        staged_values["telegram_allowlist"] = set(existing.telegram_allowlist)
        staged_values["owner_key"] = pinned_owner_key
        staged = RuntimeConfig(**staged_values)
        pin_owner_key(staged)
        staged.write_yaml(api_mod.RUNTIME_CONFIG_PATH)
        api_mod._sync_owner_config(staged)
        if staged.data_dir:
            UnknownAccountsStore(staged.data_dir).remove(normalized)
        return {
            "ok": True,
            "added": False,
            "already_linked": True,
            "account": normalized,
            **_owner_accounts_payload(staged, browser_id),
        }

    next_accounts = [*existing.owner_accounts, normalized]
    staged_values = existing.to_yaml_dict()
    staged_values["telegram_allowlist"] = set(existing.telegram_allowlist)
    staged_values["owner_accounts"] = next_accounts
    staged_values["owner_key"] = pinned_owner_key
    staged = RuntimeConfig(**staged_values)
    pin_owner_key(staged)
    staged.write_yaml(api_mod.RUNTIME_CONFIG_PATH)
    api_mod._sync_owner_config(staged)
    if staged.data_dir:
        UnknownAccountsStore(staged.data_dir).remove(normalized)
    return {
        "ok": True,
        "added": True,
        "already_linked": False,
        "account": normalized,
        **_owner_accounts_payload(staged, browser_id),
    }


@router.delete("/admin/owner/accounts/{account:path}")
async def admin_remove_owner_account(
    account: str,
    user_id: str = "",
    x_openrook_user_id: str | None = Header(default=None, alias="X-OpenRook-User-Id"),
) -> dict:
    """Unlink one account from ``owner_accounts``. ``owner_chat_id`` is changed in Channels settings."""
    try:
        normalized = normalize_owner_account(account)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    existing = api_mod._load_runtime_config()
    owner_chat_id = str(existing.owner_chat_id or "").strip()
    if owner_chat_id and normalized == f"telegram:{owner_chat_id}" and normalized not in existing.owner_accounts:
        raise HTTPException(
            status_code=400,
            detail="owner_chat_id is changed in Channels settings, not unlinked here.",
        )
    if normalized not in existing.owner_accounts:
        raise HTTPException(
            status_code=404,
            detail=f"Owner account {normalized} is not linked.",
        )

    next_accounts = [acct for acct in existing.owner_accounts if acct != normalized]
    staged_values = existing.to_yaml_dict()
    staged_values["telegram_allowlist"] = set(existing.telegram_allowlist)
    staged_values["owner_accounts"] = next_accounts
    # A non-empty owner_key is never cleared or overwritten.
    staged_values["owner_key"] = existing.owner_key
    staged = RuntimeConfig(**staged_values)
    staged.write_yaml(api_mod.RUNTIME_CONFIG_PATH)
    api_mod._sync_owner_config(staged)
    browser_id = (user_id or x_openrook_user_id or "").strip()
    return {
        "ok": True,
        "removed": True,
        "account": normalized,
        **_owner_accounts_payload(staged, browser_id),
    }


@router.delete("/admin/owner/unknown")
async def admin_clear_unknown_accounts() -> dict:
    """Clear the table of unknown private Telegram senders."""
    config = api_mod._load_runtime_config()
    cleared = UnknownAccountsStore(config.data_dir).clear() if config.data_dir else 0
    return {"ok": True, "cleared": cleared, "unknown": []}


@router.post("/admin/test/llm")
async def admin_test_llm(req: AdminLLMTestRequest) -> dict:
    """Validate LLM settings, with live provider calls opt-in."""
    config = _admin_config_for_llm_test(api_mod._load_runtime_config(), req)
    warnings = _admin_config_warnings(config)
    llm_warning_codes = {
        "missing_provider_base_url",
        "missing_provider_model",
        "missing_provider_key",
        "missing_openai_compatible_base_url",
        "missing_openai_compatible_model",
        "missing_codex_cli",
    }
    llm_warnings = [
        warning for warning in warnings
        if warning["code"] in llm_warning_codes
    ]
    if any(warning["severity"] == "error" for warning in llm_warnings):
        return {
            "ok": False,
            "checked": "llm",
            "live": False,
            "backend": config.llm_backend,
            "warnings": llm_warnings,
            "error": " ".join(warning["message"] for warning in llm_warnings),
        }

    result = {
        "ok": False,
        "checked": "llm",
        "live": False,
        "backend": config.llm_backend,
        "warnings": llm_warnings,
    }
    if req.live:
        result.update(await asyncio.to_thread(
            check_llm_connection, config, backend_factory=api_mod.create_llm_backend,
        ))
    else:
        result["error"] = "Live LLM test was not run; set live=true to verify connectivity."
    return result


@router.post("/admin/test/telegram")
async def admin_test_telegram(req: AdminTelegramTestRequest) -> dict:
    """Validate Telegram settings without starting long polling."""
    config = _admin_config_for_telegram_test(api_mod._load_runtime_config(), req)
    warnings: list[dict] = []
    if not config.telegram_token:
        warnings.append(_warning("error", "telegram_token", "missing_telegram_token", "Telegram bot token is not configured."))
    elif ":" not in config.telegram_token:
        warnings.append(_warning("warning", "telegram_token", "telegram_token_shape", "Telegram bot tokens usually contain a ':' separator."))

    invalid_allowlist = [
        item for item in config.telegram_allowlist
        if item and not item.lstrip("-").isdigit()
    ]
    if invalid_allowlist:
        warnings.append(_warning("warning", "telegram_allowlist", "telegram_allowlist_non_numeric", "Telegram allowlist should contain numeric user IDs."))

    return {
        "ok": not any(warning["severity"] == "error" for warning in warnings),
        "checked": "telegram",
        "configured": bool(config.telegram_token),
        "allowlist_count": len(config.telegram_allowlist),
        "warnings": warnings,
    }


@router.post("/admin/test/storage")
async def admin_test_storage(req: AdminStorageTestRequest) -> dict:
    """Validate data and tool workspace paths."""
    config = _admin_config_for_storage_test(api_mod._load_runtime_config(), req)
    checks = [
        _check_writable_directory("data_dir", config.data_dir, req.create_missing),
        _check_writable_directory(
            "tools_workspace",
            config.resolved_tools_workspace,
            req.create_missing,
        ),
    ]
    warnings = [
        warning for check in checks
        for warning in check.get("warnings", [])
    ]
    return {
        "ok": all(check["ok"] for check in checks),
        "checked": "storage",
        "checks": checks,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Payload builders and config introspection helpers
# ---------------------------------------------------------------------------


_SECRET_ENV_VARS = {
    "telegram_token": (),
    "llm_api_key": ("LLM_API_KEY",),
    "stt_api_key": (),
    "api_key": (),
    "owner_token": (),
}

_CONFIG_FIELD_SECTIONS = {
    "data_dir": "runtime",
    "soul_path": "runtime",
    "max_queue_per_user": "runtime",
    "max_active_sessions": "runtime",
    "session_timeout_seconds": "runtime",
    "console_enabled": "runtime",
    "debug_host": "runtime",
    "debug_port": "runtime",
    "llm_backend": "model",
    "llm_base_url": "model",
    "llm_model": "model",
    "llm_reasoning_effort": "model",
    "llm_api_key": "model",
    "llm_request_timeout_seconds": "model",
    "llm_auxiliary_timeout_seconds": "model",
    "llm_auxiliary_cooldown_seconds": "model",
    "llm_reading_max_output_tokens": "model",
    "llm_thought_max_output_tokens": "model",
    "api_key": "access",
    "owner_token": "access",
    "cors_origins": "access",
    "telegram_token": "channels",
    "telegram_allowlist": "channels",
    "telegram_poll_timeout": "channels",
    "dedupe_ttl": "channels",
    "stt_base_url": "channels",
    "stt_model": "channels",
    "stt_api_key": "channels",
    "stt_language": "channels",
    "tools_enabled": "tools",
    "autonomy_level": "tools",
    "tools_workspace": "tools",
    "shell_tool_enabled": "tools",
    "shell_command_allowlist": "tools",
    "mcp_tool_categories": "tools",
    "proactive_enabled": "runtime",
    "proactive_check_interval": "runtime",
    "life_enabled": "runtime",
    "life_wake_interval_seconds": "runtime",
    "life_calls_per_hour": "runtime",
    "life_actions_per_wake": "runtime",
    "autobiographical_learning": "runtime",
    "pending_intake_ttl_turns": "runtime",
    "metabolism_min_elapsed_days": "learning",
    "owner_chat_id": "channels",
    "owner_only": "access",
    "owner_accounts": "access",
    "owner_key": "access",
}

_SESSION_RELOAD_FIELDS = {
    "data_dir",
    "max_queue_per_user",
    "max_active_sessions",
    "session_timeout_seconds",
    "llm_backend",
    "llm_base_url",
    "llm_model",
    "llm_reasoning_effort",
    "llm_api_key",
    "llm_request_timeout_seconds",
    "llm_auxiliary_timeout_seconds",
    "llm_auxiliary_cooldown_seconds",
    "llm_reading_max_output_tokens",
    "llm_thought_max_output_tokens",
    "proactive_enabled",
    "proactive_check_interval",
    "life_enabled",
    "life_wake_interval_seconds",
    "life_calls_per_hour",
    "life_actions_per_wake",
    "autobiographical_learning",
    "pending_intake_ttl_turns",
    "tools_enabled",
    "autonomy_level",
    "tools_workspace",
    "shell_tool_enabled",
    "shell_command_allowlist",
    "mcp_tool_categories",
    "metabolism_min_elapsed_days",
}
_LIVE_RELOAD_FIELDS = {
    "api_key",
    "owner_token",
    "telegram_token",
    "telegram_allowlist",
    "telegram_poll_timeout",
    "dedupe_ttl",
    "stt_base_url",
    "stt_model",
    "stt_api_key",
    "stt_language",
    "owner_chat_id",
    "owner_only",
    "owner_accounts",
    "owner_key",
}


def _admin_config_payload(
    config: RuntimeConfig,
    *,
    saved: bool,
    message: str | None = None,
    reloaded_web_manager: bool = False,
    restart_required_fields: list[str] | None = None,
    runtime_reload: dict | None = None,
) -> dict:
    """Serialize config and metadata for the production admin console."""
    return {
        **api_mod._config_payload(
            config,
            saved=saved,
            message=message,
            reloaded_web_manager=reloaded_web_manager,
            restart_required_fields=restart_required_fields,
            runtime_reload=runtime_reload,
        ),
        "field_metadata": _admin_field_metadata(config),
        "warnings": _admin_config_warnings(config),
        "setup": _admin_setup_status(config),
        "llm_health": llm_health(config),
    }


def _read_soul_name() -> str:
    """Return the agent name from soul.yaml without going through the async config."""
    try:
        import yaml as _yaml
        from config.loader import resolve_soul_path
        path = resolve_soul_path(api_mod.RUNTIME_CONFIG_PATH)
        with open(path, encoding="utf-8") as f:
            data = _yaml.safe_load(f) or {}
        return (data.get("soul") or {}).get("name") or "OpenRook"
    except Exception:
        return "OpenRook"


def _admin_status_payload(config: RuntimeConfig, manager: SessionManager) -> dict:
    """Operator-facing status summary used by the admin overview."""
    return {
        "status": "ok",
        "config_path": os.path.abspath(api_mod.RUNTIME_CONFIG_PATH),
        "auth_enabled": bool(config.api_key),
        "soul_name": _read_soul_name(),
        "llm_backend": config.llm_backend,
        "llm_configured": _llm_configured(config),
        "llm_health": llm_health(config),
        "telegram_configured": bool(config.telegram_token),
        "tools": {
            "enabled": config.tools_enabled,
            "workspace": config.resolved_tools_workspace,
            "shell_enabled": config.shell_tool_enabled,
        },
        "sessions": {
            "active": len(manager.active_sessions),
            "max_active": config.max_active_sessions,
        },
        "setup": _admin_setup_status(config),
        "warnings": _admin_config_warnings(config),
    }


def _admin_field_metadata(config: RuntimeConfig) -> list[dict]:
    defaults = RuntimeConfig()
    public_values = config.to_public_dict()
    secret_status = _admin_secret_status(config)
    fields_meta: list[dict] = []
    for field_name, value in public_values.items():
        metadata = {
            "name": field_name,
            "section": _CONFIG_FIELD_SECTIONS.get(field_name, "runtime"),
            "value": value,
            "default": getattr(defaults, field_name),
            "secret": field_name in secret_status,
            "restart_required": field_name in api_mod._RESTART_REQUIRED_FIELDS,
            "session_manager_reload": field_name in _SESSION_RELOAD_FIELDS,
            "live_reload": field_name in _LIVE_RELOAD_FIELDS,
            "allowed_values": _allowed_values_for_field(field_name),
        }
        if field_name in secret_status:
            metadata["secret_status"] = secret_status[field_name]
        fields_meta.append(metadata)
    return fields_meta


def _admin_secret_status(config: RuntimeConfig) -> dict[str, dict]:
    status: dict[str, dict] = {}
    for field_name, env_names in _SECRET_ENV_VARS.items():
        has_yaml_value = bool(getattr(config, field_name))
        configured_env = next((name for name in env_names if os.environ.get(name)), "")
        status[field_name] = {
            "configured": has_yaml_value or bool(configured_env),
            "stored": has_yaml_value,
            "source": "yaml" if has_yaml_value else ("environment" if configured_env else "unset"),
            "env_var": configured_env,
        }
    return status


def _allowed_values_for_field(field_name: str) -> list[str] | None:
    if field_name == "llm_backend":
        return ["auto", "provider", "openai_compatible", "codex"]
    if field_name == "llm_reasoning_effort":
        return list(VALID_REASONING_EFFORTS)
    if field_name == "autonomy_level":
        return ["off", "assisted", "autonomous", "high_risk"]
    return None


def _admin_config_warnings(config: RuntimeConfig) -> list[dict]:
    warnings: list[dict] = []
    backend = config.llm_backend
    secret_status = _admin_secret_status(config)
    has_generic_key = secret_status["llm_api_key"]["configured"]

    if backend == "provider":
        if not config.llm_base_url.strip():
            warnings.append(_warning("error", "llm_base_url", "missing_provider_base_url", "Hosted provider backend requires llm_base_url."))
        if not config.llm_model.strip():
            warnings.append(_warning("error", "llm_model", "missing_provider_model", "Hosted provider backend requires llm_model."))
        if not has_generic_key:
            warnings.append(_warning("warning", "llm_api_key", "missing_provider_key", "Hosted provider backend usually requires an API key."))
    elif backend == "openai_compatible":
        if not config.llm_base_url.strip():
            warnings.append(_warning("error", "llm_base_url", "missing_openai_compatible_base_url", "OpenAI-compatible backend requires llm_base_url."))
        if not config.llm_model.strip():
            warnings.append(_warning("error", "llm_model", "missing_openai_compatible_model", "OpenAI-compatible backend requires llm_model."))
    elif backend == "codex" and not api_mod.codex_cli_available():
        warnings.append(_warning("error", "llm_backend", "missing_codex_cli", "Codex backend requires the codex CLI on PATH. Install it, then run `codex login`."))
    elif backend == "minimax":
        if not config.llm_model.strip():
            warnings.append(_warning("error", "llm_model", "missing_provider_model", "Choose a model in Settings for the legacy MiniMax backend."))
        if not has_generic_key:
            warnings.append(_warning("error", "llm_api_key", "missing_provider_key", "Legacy MiniMax backend requires the generic LLM API key."))

    if config.tools_enabled and not config.api_key:
        warnings.append(_warning("warning", "tools_enabled", "tools_without_auth", "Agentic tools are enabled with no bearer auth. Keep this instance on a trusted network."))
    if config.shell_tool_enabled and not config.tools_enabled:
        warnings.append(_warning("error", "shell_tool_enabled", "shell_without_tools", "shell_tool_enabled has no effect unless tools_enabled is true."))
    if config.shell_tool_enabled and not config.api_key:
        warnings.append(_warning("warning", "shell_tool_enabled", "shell_without_auth", "Shell tool execution is enabled with no bearer auth. Keep this instance on a trusted network."))
    if config.autonomy_level == "high_risk":
        warnings.append(_warning("warning", "autonomy_level", "high_risk_autonomy", "High-risk autonomy allows the assistant to act with fewer confirmations inside enabled tool scopes."))
    if config.cors_origins and not config.api_key:
        warnings.append(_warning("warning", "cors_origins", "cors_without_auth", "CORS origins are configured while api_key is empty."))
    if not is_loopback_host(config.debug_host) and not (config.owner_token or "").strip():
        warnings.append(_warning("error", "owner_token", "public_bind_without_auth", "Debug bind host is not localhost while owner_token is empty."))

    health = llm_health(config)
    if health["status"] == "error":
        diagnosis = health["diagnosis"]
        warnings.append(_warning(
            "error", "llm_backend", "llm_backend_error",
            f"{diagnosis['message']} {diagnosis['action']}",
        ))

    return warnings


def _warning(severity: str, field: str, code: str, message: str) -> dict:
    return {
        "severity": severity,
        "field": field,
        "code": code,
        "message": message,
    }


def _llm_configured(config: RuntimeConfig) -> bool:
    backend = config.llm_backend
    secret_status = _admin_secret_status(config)
    if backend == "provider":
        return bool(
            config.llm_base_url.strip()
            and config.llm_model.strip()
            and secret_status["llm_api_key"]["configured"]
        )
    if backend == "openai_compatible":
        return bool(config.llm_base_url.strip() and config.llm_model.strip())
    if backend == "codex":
        return api_mod.codex_cli_available()
    if backend == "minimax":
        return bool(config.llm_model.strip() and secret_status["llm_api_key"]["configured"])
    if backend == "auto":
        return bool(config.llm_base_url.strip() and config.llm_model.strip())
    return False


def _write_admin_state(
    config: RuntimeConfig,
    *,
    setup_completed: bool,
    last_config_save_at: float | None = None,
    consent_acknowledged: bool | None = None,
) -> None:
    path = api_mod._admin_state_path(config)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing = api_mod._read_admin_state(config)
    now = time.time()
    data = {
        **existing,
        "setup_completed": setup_completed,
        "completed_at": existing.get("completed_at") if setup_completed else None,
        "last_config_save_at": last_config_save_at if last_config_save_at is not None else now,
    }
    if setup_completed and not data["completed_at"]:
        data["completed_at"] = now
    if consent_acknowledged and not existing.get("consent_acknowledged_at"):
        data["consent_acknowledged_at"] = now
    atomic_files.write_json(path, data, secret=True, inside=config.data_dir, indent=2, sort_keys=True)


def _admin_setup_status(config: RuntimeConfig) -> dict:
    state = api_mod._read_admin_state(config)
    completed = bool(state.get("setup_completed"))
    living_or_lived = api_mod._character_living_or_lived(config)
    reasons: list[str] = []
    if not os.path.exists(api_mod.RUNTIME_CONFIG_PATH):
        reasons.append("missing_config")
    if _looks_unconfigured(config):
        reasons.append("default_or_minimal_config")
    if api_mod._soul_looks_default():
        reasons.append("default_soul")
    if not completed:
        reasons.append("setup_not_completed")
    required = (
        not completed
        and not living_or_lived
        and api_mod._resolved_runtime_config_path() not in api_mod._owner_token_save_failed
        and bool(reasons)
    )
    return {
        "required": required,
        "completed": completed,
        "state_path": os.path.abspath(api_mod._admin_state_path(config)),
        "reasons": reasons,
        "completed_at": state.get("completed_at"),
        "last_config_save_at": state.get("last_config_save_at"),
        "consent_acknowledged_at": state.get("consent_acknowledged_at"),
    }


def _looks_unconfigured(config: RuntimeConfig) -> bool:
    return looks_unconfigured(config)


# ---------------------------------------------------------------------------
# Test-request config overlays and storage checks
# ---------------------------------------------------------------------------


def _admin_config_for_llm_test(
    existing: RuntimeConfig,
    req: AdminLLMTestRequest,
) -> RuntimeConfig:
    config = RuntimeConfig(**existing.to_yaml_dict())
    if req.llm_backend is not None:
        config.llm_backend = req.llm_backend
    if req.llm_base_url is not None:
        config.llm_base_url = req.llm_base_url.strip()
    if req.llm_model is not None:
        config.llm_model = req.llm_model.strip()
    if req.llm_reasoning_effort is not None:
        config.llm_reasoning_effort = req.llm_reasoning_effort
    if req.llm_request_timeout_seconds is not None:
        config.llm_request_timeout_seconds = req.llm_request_timeout_seconds
    if req.clear_llm_api_key:
        config.llm_api_key = ""
    elif req.llm_api_key.strip():
        config.llm_api_key = req.llm_api_key.strip()
    return config


def _admin_config_for_telegram_test(
    existing: RuntimeConfig,
    req: AdminTelegramTestRequest,
) -> RuntimeConfig:
    config = RuntimeConfig(**existing.to_yaml_dict())
    if req.clear_telegram_token:
        config.telegram_token = ""
    elif req.telegram_token.strip():
        config.telegram_token = req.telegram_token.strip()
    if req.telegram_allowlist is not None:
        config.telegram_allowlist = {
            item.strip()
            for item in req.telegram_allowlist
            if item.strip()
        }
    return config


def _admin_config_for_storage_test(
    existing: RuntimeConfig,
    req: AdminStorageTestRequest,
) -> RuntimeConfig:
    config = RuntimeConfig(**existing.to_yaml_dict())
    if req.data_dir is not None:
        config.data_dir = req.data_dir.strip() or "data"
    if req.tools_workspace is not None:
        config.tools_workspace = req.tools_workspace.strip()
    return config


def _check_writable_directory(
    name: str,
    path: str,
    create_missing: bool,
) -> dict:
    resolved = os.path.realpath(path)
    warnings: list[dict] = []
    try:
        if create_missing:
            os.makedirs(resolved, exist_ok=True)
        exists = os.path.isdir(resolved)
        if not exists:
            warnings.append(_warning("error", name, f"{name}_missing", f"{name} does not exist."))
            return {
                "name": name,
                "ok": False,
                "path": resolved,
                "exists": False,
                "writable": False,
                "warnings": warnings,
            }
        writable = os.access(resolved, os.W_OK)
        if not writable:
            warnings.append(_warning("error", name, f"{name}_not_writable", f"{name} is not writable."))
        return {
            "name": name,
            "ok": writable,
            "path": resolved,
            "exists": exists,
            "writable": writable,
            "warnings": warnings,
        }
    except OSError as exc:
        warnings.append(_warning("error", name, f"{name}_error", str(exc)))
        return {
            "name": name,
            "ok": False,
            "path": resolved,
            "exists": False,
            "writable": False,
            "warnings": warnings,
        }
