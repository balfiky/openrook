"""Single resolver for mapping channel accounts to stored people (Round H1).

When ``owner_only`` is off (the default), or when ``research_mode`` is on,
every function here behaves identically to the pre-H1 per-account model:
``platform:account_id`` maps to itself, every account is answered, and an
account is reachable only on itself.

When ``owner_only`` is on (outside research mode), every account belonging to
the owner (``telegram:<owner_chat_id>``, every entry in ``owner_accounts``,
and ``console``) resolves to one stored person (``owner_key``) and one session
(``<owner_key>:owner``), and no other account is answered.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from runtime.config import (
    RuntimeConfig,
    normalize_owner_account,
    normalize_owner_key,
    pin_owner_key as _config_pin_owner_key,
)

OWNER_SESSION_CHAT = "owner"
OWNER_LAST_ACCOUNT_KEY = "owner_last_account"
OWNER_ONLY_PLATFORMS = frozenset({"telegram", "web"})
CONSOLE_OWNER_ACCOUNT = "console:user"


class NotAnsweredError(PermissionError):
    """Raised when Owner only is active and an account is not one of the owner's."""

    def __init__(self, account: str = "") -> None:
        self.account = account
        super().__init__(f"Account is not answered in owner-only mode: {account}" if account else "Account is not answered in owner-only mode")


def session_label_parts(config: Any, session_key: str) -> tuple[str, str, str]:
    """Split a session key into ``(platform, user_id, chat_id)`` for owner listings.

    For the owner's single session (``<owner_key>:owner`` with Owner only on),
    returns ``("owner", owner_user_id, "owner")`` rather than deriving a
    channel from ``owner_key``. Otherwise splits ``platform:user_id:chat_id``.
    """
    parts = str(session_key or "").split(":", 2)
    if is_owner_session_key(config, session_key):
        key = owner_rel_key(config)
        owner_uid = key.split(":", 1)[1] if ":" in key else (parts[1] if len(parts) > 1 else "")
        return OWNER_SESSION_CHAT, owner_uid, OWNER_SESSION_CHAT
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return parts[0], parts[1], ""
    return str(session_key or ""), "", ""


def owner_only_active(config: Any) -> bool:
    """True when Owner-only routing is in effect (always False in research mode)."""
    return bool(getattr(config, "owner_only", False)) and not bool(
        getattr(config, "research_mode", False)
    )


def pin_owner_key(config: RuntimeConfig) -> str:
    """Pin ``config.owner_key`` once to the first owner account when empty.

    Bypassed in research mode. A non-empty ``owner_key`` is never cleared or
    overwritten.
    """
    if getattr(config, "research_mode", False):
        return ""
    return _config_pin_owner_key(config)


def pin_console_owner_key(config: RuntimeConfig, account_id: str = "user") -> str:
    """Pin ``config.owner_key`` before a console turn when still empty."""
    if not owner_only_active(config):
        return ""
    existing = owner_rel_key(config)
    if existing:
        return existing
    pinned = pin_owner_key(config)
    if pinned:
        return pinned
    del account_id
    config.owner_key = normalize_owner_key(CONSOLE_OWNER_ACCOUNT)
    source_path = str(getattr(config, "_source_path", "") or "").strip()
    if source_path and os.path.isfile(source_path):
        try:
            disk_cfg = RuntimeConfig.from_yaml(source_path)
            if not disk_cfg.owner_key:
                disk_cfg.owner_key = config.owner_key
                disk_cfg.write_yaml(source_path)
        except OSError:
            pass
    return config.owner_key


def configured_owner_accounts(config: Any) -> list[tuple[str, str]]:
    """Ordered, deduplicated ``(platform, account_id)`` pairs configured for the owner.

    ``telegram:<owner_chat_id>`` (when set) comes first, followed by
    ``owner_accounts`` in order. Excludes ``console`` (not an outbound channel).
    Returns an empty list in research mode.
    """
    if getattr(config, "research_mode", False):
        return []
    result: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    owner_chat_id = str(getattr(config, "owner_chat_id", "") or "").strip()
    if owner_chat_id:
        pair = ("telegram", owner_chat_id)
        seen.add(pair)
        result.append(pair)
    for raw in getattr(config, "owner_accounts", ()) or ():
        text = str(raw or "").strip()
        if ":" not in text:
            continue
        plat, acct_id = text.split(":", 1)
        plat = plat.strip().lower()
        acct_id = acct_id.strip()
        if plat and acct_id:
            pair = (plat, acct_id)
            if pair not in seen:
                seen.add(pair)
                result.append(pair)
    return result


def owner_account_strings(config: Any) -> list[str]:
    """Configured owner accounts formatted as ``platform:account_id`` strings."""
    return [f"{plat}:{acct_id}" for plat, acct_id in configured_owner_accounts(config)]


def is_linked_owner_account(config: Any, platform: str, account_id: str) -> bool:
    """True when ``(platform, account_id)`` is a configured owner account (Telegram or web)."""
    if getattr(config, "research_mode", False):
        return False
    plat = str(platform or "").strip().lower()
    acct_id = str(account_id or "").strip()
    if not plat or not acct_id:
        return False
    return (plat, acct_id) in configured_owner_accounts(config)


def is_owner_account(config: Any, platform: str, account_id: str) -> bool:
    """True when ``(platform, account_id)`` belongs to the owner (including local console)."""
    if getattr(config, "research_mode", False):
        return False
    plat = str(platform or "").strip().lower()
    if plat == "console":
        return True
    return is_linked_owner_account(config, plat, account_id)


def owner_rel_key(config: Any) -> str:
    """Return the pinned ``owner_key`` (never computed late; empty in research mode)."""
    if getattr(config, "research_mode", False):
        return ""
    return str(getattr(config, "owner_key", "") or "").strip()


def is_owner_rel_key(config: Any, rel_key: str) -> bool:
    """True when Owner only is active and ``rel_key`` is the owner's stored person."""
    if not owner_only_active(config):
        return False
    key = owner_rel_key(config)
    return bool(key) and str(rel_key or "").strip() == key


def person_for(config: Any, platform: str, account_id: str) -> tuple[str, str]:
    """Resolve ``(platform, account_id)`` to ``(rel_key, user_id)``.

    With Owner only on (outside research mode) and ``(platform, account_id)``
    one of the owner's accounts (or ``console``), returns the pinned owner
    person ``(owner_key, owner_user_id)``. Otherwise returns
    ``(f"{platform}:{account_id}", account_id)`` unchanged.
    """
    plat = str(platform or "").strip()
    acct = str(account_id or "").strip()
    if owner_only_active(config) and is_owner_account(config, plat, acct):
        key = owner_rel_key(config)
        if key and ":" in key:
            _owner_plat, owner_uid = key.split(":", 1)
            return key, owner_uid
    return f"{plat}:{acct}", acct


def resolve_rel_key(config: Any, rel_key: str) -> str:
    """Resolve an existing ``platform:account_id`` key through ``person_for``."""
    raw = str(rel_key or "").strip()
    if not raw or ":" not in raw or not owner_only_active(config):
        return raw
    plat, acct = raw.split(":", 1)
    resolved, _uid = person_for(config, plat, acct)
    return resolved


def session_key_for(config: Any, platform: str, account_id: str, chat_id: str) -> str:
    """Resolve ``(platform, account_id, chat_id)`` to the session key.

    With Owner only on (outside research mode) and ``(platform, account_id)``
    belonging to the owner (or ``console``), returns ``<owner_key>:owner``.
    Otherwise returns ``f"{platform}:{account_id}:{chat_id}"``.
    """
    plat = str(platform or "").strip()
    acct = str(account_id or "").strip()
    if owner_only_active(config) and is_owner_account(config, plat, acct):
        key = owner_rel_key(config)
        if key:
            return f"{key}:{OWNER_SESSION_CHAT}"
    return f"{plat}:{acct}:{chat_id}"


def is_owner_session_key(config: Any, session_key: str) -> bool:
    """True when Owner only is active and ``session_key`` is ``<owner_key>:owner``."""
    if not owner_only_active(config):
        return False
    key = owner_rel_key(config)
    return bool(key) and str(session_key or "").strip() == f"{key}:{OWNER_SESSION_CHAT}"


def answered(config: Any, platform: str, account_id: str) -> bool:
    """Whether ``(platform, account_id)`` is answered by the character.

    Always True when Owner only is off or in research mode. When Owner only is
    on, True only for the owner's configured accounts and ``console``.
    """
    if not owner_only_active(config):
        return True
    return is_owner_account(config, platform, account_id)


def _parse_account_pair(raw: str | tuple[str, str] | None) -> tuple[str, str] | None:
    if raw is None:
        return None
    if isinstance(raw, tuple):
        if len(raw) == 2 and raw[0] and raw[1]:
            return str(raw[0]).strip().lower(), str(raw[1]).strip()
        return None
    text = str(raw).strip()
    if ":" not in text:
        return None
    plat, acct = text.split(":", 1)
    plat = plat.strip().lower()
    acct = acct.strip()
    if plat and acct:
        return plat, acct
    return None


def read_last_owner_account(config: Any) -> tuple[str, str] | None:
    """Read the last-used owner account from ``shared/own_life.db`` without creating it."""
    if not owner_only_active(config):
        return None
    data_dir = str(getattr(config, "data_dir", "") or "").strip()
    if not data_dir:
        return None
    db_path = os.path.join(data_dir, "shared", "own_life.db")
    if not os.path.isfile(db_path):
        return None
    try:
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            row = conn.execute(
                "SELECT value FROM state WHERE key = ?",
                (OWNER_LAST_ACCOUNT_KEY,),
            ).fetchone()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return None
    if not row:
        return None
    try:
        value = json.loads(row[0])
    except (TypeError, ValueError):
        value = row[0]
    return _parse_account_pair(value)


def accounts_for(
    config: Any,
    rel_key: str,
    *,
    last_account: str | tuple[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Return the ordered ``(platform, account_id)`` pairs where ``rel_key`` can be reached.

    With Owner only off (or in research mode), or for a non-owner key, returns
    the single account parsed from ``rel_key``.
    With Owner only on and ``rel_key`` matching the owner's stored person,
    returns the owner's configured accounts with the last-used account first.
    """
    raw = str(rel_key or "").strip()
    fallback = []
    if ":" in raw:
        plat, acct = raw.split(":", 1)
        if plat and acct:
            fallback = [(plat, acct)]
    if not owner_only_active(config):
        return fallback
    key = owner_rel_key(config)
    if not key or raw != key:
        return fallback
    accounts = configured_owner_accounts(config)
    last = _parse_account_pair(last_account) if last_account is not None else read_last_owner_account(config)
    if last is not None and last in accounts:
        accounts = [last] + [item for item in accounts if item != last]
    return accounts


def has_stored_person(config: Any, account: str) -> bool:
    """True when ``account`` (``platform:account_id``) already has its own stored person on disk.

    Always False in research mode. Never creates directories or databases.
    """
    if getattr(config, "research_mode", False):
        return False
    raw = str(account or "").strip()
    if not raw or ":" not in raw:
        return False
    user_dir = Path(config.user_data_dir(raw))
    if user_dir.is_symlink() or not user_dir.is_dir():
        return False
    try:
        if (user_dir / "engine_state.json").is_file():
            return True
        for child in user_dir.iterdir():
            if child.is_file() and child.suffix == ".db":
                return True
        sessions_dir = user_dir / "sessions"
        if not sessions_dir.is_symlink() and sessions_dir.is_dir():
            if any(sessions_dir.iterdir()):
                return True
    except OSError:
        return False
    return False


def stored_person_conflict(
    config: Any,
    account: str,
    *,
    owner_key: str | None = None,
) -> bool:
    """True when ``account`` has its own stored person distinct from the owner's.

    Returns False in research mode, when no ``owner_key`` is pinned yet (so
    this account will become the owner's), or when ``account == owner_key``.
    """
    if getattr(config, "research_mode", False):
        return False
    raw = str(account or "").strip()
    if not raw:
        return False
    try:
        normalized = normalize_owner_account(raw)
    except ValueError:
        normalized = raw
    effective_key = (
        owner_key.strip() if owner_key is not None else owner_rel_key(config)
    )
    if not effective_key or normalized == effective_key:
        return False
    return has_stored_person(config, normalized)


def is_owner_or_self_pending(config: Any, item: dict[str, Any]) -> bool:
    """Whether a waiting pending-development item belongs to self or the owner."""
    if not owner_only_active(config):
        return True
    meta = item.get("metadata") or {}
    source_person = str(meta.get("source_person") or "").strip()
    if source_person:
        return is_owner_rel_key(config, resolve_rel_key(config, source_person))
    rel_folder = str(meta.get("relationship") or "").strip()
    if not rel_folder:
        return True
    data_dir = str(getattr(config, "data_dir", "") or "").strip()
    if not data_dir:
        return True
    allowed_keys = [
        "life:self",
        CONSOLE_OWNER_ACCOUNT,
        owner_rel_key(config),
        *(f"{plat}:{acct}" for plat, acct in configured_owner_accounts(config)),
    ]
    allowed_folders = {
        os.path.relpath(config.user_data_dir(key), data_dir)
        for key in allowed_keys
        if key
    }
    return rel_folder in allowed_folders


def first_owner_account_conflict(
    config: Any,
    *,
    accounts: list[str] | None = None,
    owner_key: str | None = None,
) -> str | None:
    """Return the first owner account that has a separate stored person, or None."""
    if getattr(config, "research_mode", False):
        return None
    effective_key = (
        owner_key.strip() if owner_key is not None else owner_rel_key(config)
    )
    candidates = list(accounts) if accounts is not None else owner_account_strings(config)
    if CONSOLE_OWNER_ACCOUNT not in candidates:
        candidates.append(CONSOLE_OWNER_ACCOUNT)
    for acct in candidates:
        if stored_person_conflict(config, acct, owner_key=effective_key):
            return acct
    return None
