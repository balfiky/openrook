"""Putting an offered document or letter in front of the character (the owner routes).

The owner's routes only keep what is offered. This asks the character: a session takes the
offer through ``CognitivePipeline.consider_offer``, which makes its own decision and reads it
only when it grants it.

Whose relationship prices the decision is resolved honestly, never made up:

1. the browser's own chat id, when the Settings page passes it and that relationship already
   exists (a ledger with turns in it);
2. else the owner's Telegram id (``owner_chat_id``), under its real platform key, when that
   relationship exists;
3. else no relationship at all. The decision is made with the neutral one, no person profile is
   made, and nothing is written to any relationship ledger. A service session named ``offers``
   carries the character's own state for it.

The decision records which was used (``relationship``).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from runtime.people import OWNER_SESSION_CHAT, owner_only_active, owner_rel_key
from runtime.storage import existing_user_db_path

log = logging.getLogger(__name__)

OWNER_CHAT = "offers"
SERVICE_PLATFORM = "web"
SERVICE_USER = "offers"


def relationship_for(config: Any, browser_user_id: str = "") -> tuple[str, str, bool]:
    """The (platform, user id) that stands for the owner, and whether that relationship exists."""
    if owner_only_active(config):
        key = owner_rel_key(config)
        if key and ":" in key:
            db_path = existing_user_db_path(config.user_data_dir(key))
            if os.path.exists(db_path):
                return OWNER_SESSION_CHAT, key, True
        return SERVICE_PLATFORM, SERVICE_USER, False
    candidates = []
    if browser_user_id.strip():
        candidates.append(("web", browser_user_id.strip()))
    if (config.owner_chat_id or "").strip():
        candidates.append(("telegram", config.owner_chat_id.strip()))
    for platform, who in candidates:
        if os.path.exists(config.user_db_path(f"{platform}:{who}")):
            return platform, who, True
    return SERVICE_PLATFORM, SERVICE_USER, False


async def consider(api_mod: Any, offer_id: int, user_id: str = "") -> dict[str, Any]:
    cfg_getter = getattr(api_mod, "_active_owner_config", api_mod._load_runtime_config)
    config = cfg_getter()
    if config.research_mode:
        return {"offer_id": offer_id, "decided": "unavailable", "reason": "research"}
    platform, who, exists = relationship_for(config, user_id)
    try:
        manager = api_mod.get_session_manager()
        if owner_only_active(config) and exists:
            session = await manager.ensure_owner_session()
        else:
            session = await manager.ensure_session(platform, who, OWNER_CHAT)
        # One turn at a time on this relationship, like any other work of the session.
        async with session._send_lock:
            return await manager._run_blocking(
                session.pipeline.consider_offer,
                session.user_id,
                offer_id,
                relationship=exists,
            )
    except Exception as error:  # the document is kept either way; it can be offered again
        log.exception("Offer %s could not be put to the character", offer_id)
        return {"offer_id": offer_id, "decided": "unavailable", "reason": type(error).__name__}
