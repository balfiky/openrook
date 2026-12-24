"""Owner routes for the living character: see it, replace it, restore an earlier one.

The personality is authored once, at installation. Changing it later makes a
new character, so replacing archives the current one whole first (nothing is
deleted) and an archive can be restored. Every route here is owner-only.
Handlers resolve shared helpers late through ``interface.api`` so test
monkeypatching keeps working.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from core.mood_profile import mood_profile_from_self, mood_profile_from_soul
from interface import api as api_mod
from interface import character_gate, character_state
from interface import routes_admin_identity as identity
from runtime import character_archive as archive

_log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin/character", dependencies=[Depends(api_mod._require_owner)])

REPLACE_CONFIRMATION = "REPLACE"
RESTORE_CONFIRMATION = "RESTORE"

NEW_CHARACTER_WARNING = archive.NEW_CHARACTER_WARNING


class CharacterReplaceRequest(api_mod.AdminSoulUpdateRequest):
    confirmation: str = ""


class CharacterRestoreRequest(BaseModel):
    confirmation: str = ""


def _soul_in_use_file() -> Path | None:
    path = Path(identity._soul_path_in_use(api_mod._soul_yaml_path()))
    return path if path.is_file() else None


def _refuse_in_research() -> None:
    if api_mod._load_runtime_config().research_mode:
        raise HTTPException(status_code=409, detail="A research run's character cannot be replaced.")


def _state_summary(state: dict[str, Any]) -> dict[str, Any]:
    """What the developed self is now, without other people's attitudes."""
    from config.loader import DEFAULT_SELF_PRESERVATION, DEFAULT_SPONTANEITY

    def line(records: dict, *keys: str) -> list[dict]:
        return [{"name": name, **{key: record.get(key) for key in keys if key in record}}
                for name, record in (records or {}).items() if isinstance(record, dict)]

    return {
        "name": state.get("name", ""),
        "identity": state.get("identity", ""),
        "revision": state.get("revision", 0),
        "traits": dict(state.get("traits", {})),
        "dispositions": dict(state.get("dispositions", {})),
        "self_preservation": state.get("self_preservation", DEFAULT_SELF_PRESERVATION),
        "spontaneity": state.get("spontaneity", DEFAULT_SPONTANEITY),
        "values": dict(state.get("values", {})),
        "drives": {name: record.get("value") for name, record in (state.get("drives") or {}).items()
                   if isinstance(record, dict)},
        "opinions": line(state.get("opinions"), "proposition", "confidence"),
        "interests": line(state.get("interests"), "description", "weight"),
        "preferences": line(state.get("preferences"), "weight"),
        "style": {name: record.get("description") for name, record in (state.get("style") or {}).items()
                  if isinstance(record, dict)},
    }


def _character_payload() -> dict[str, Any]:
    from runtime.life_history import LifeHistoryStore, life_history_db_path

    config = api_mod._load_runtime_config()
    workspace = config.resolved_tools_workspace
    living = archive.is_living(config.data_dir, workspace=workspace)
    lived = character_state.has_lived(config.data_dir, workspace=workspace)
    soul = identity._soul_in_use()
    born_as: dict[str, Any] = identity._admin_soul_payload(soul, saved=False)["soul"]
    born_source, now, now_mood = "setup_file", None, None
    if Path(life_history_db_path(config)).is_file():
        # Only an existing database is opened: reading must never be what gives birth.
        try:
            with LifeHistoryStore(config) as store:
                born_as = dict(store.birth_snapshot()["soul"])
                state = store.effective_self()
                now, now_mood = _state_summary(state), mood_profile_from_self(state).to_dict()
                born_source = "life_history"
        except Exception:
            _log.exception("Could not read the living character's developed self")
    return {
        "living": living,
        "lived": lived,
        "name": (now or {}).get("name") or born_as.get("name") or soul.name,
        "born_as": born_as,
        "born_as_source": born_source,
        "now": now,
        # Where its mood rests, how far it swings and how fast it returns. It follows from the settings
        # beside it and is not one itself; a research run has none.
        "born_mood": None if config.research_mode else mood_profile_from_soul(born_as).to_dict(),
        "now_mood": None if config.research_mode else now_mood,
        "archive_count": len(archive.list_archives(config.data_dir)),
        "research_mode": bool(config.research_mode),
        "replace_confirmation": REPLACE_CONFIRMATION,
        "warning": NEW_CHARACTER_WARNING,
    }


@router.get("")
async def get_character() -> dict:
    """The living character, read-only: born as, and now where a developed self exists."""
    return await asyncio.to_thread(_character_payload)


@router.get("/archives")
async def list_character_archives() -> dict:
    config = api_mod._load_runtime_config()
    workspace = config.resolved_tools_workspace
    return {"archives": archive.list_archives(config.data_dir),
            "living": archive.is_living(config.data_dir, workspace=workspace),
            "lived": character_state.has_lived(config.data_dir, workspace=workspace)}


async def _quiesce() -> None:
    """Close what holds the character's files open: the Telegram poller, managers still shutting down, every session."""
    await api_mod._stop_telegram_channel()
    pending = list(api_mod._background_shutdown_tasks)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    manager = api_mod._session_manager
    api_mod._session_manager = None  # a manager that fails to close is dropped, so the app can still build a fresh one
    if manager is not None:
        await manager.shutdown()


async def _resume() -> None:
    """Open the gate on the files now in place and bring the runtime back (each step on its own, none can strand the app)."""
    from config.loader import reset_config

    try:
        reset_config()
    finally:
        character_gate.open_again()
    try:
        config = api_mod._load_runtime_config()
        await api_mod._restart_telegram_channel(config)
        api_mod.start_background_work(config)
    except Exception:
        _log.exception("Could not bring Telegram or the background loops back after the character change")


@asynccontextmanager
async def exclusive_window(*, own_requests: int = 0):
    """Hold the gate from before the first file moves until the files are final.

    Refuses a second replace or restore, waits for requests already running (``own_requests`` is how many of them
    are the caller's own), and always resumes, also when stopping the sessions fails.
    """
    if not character_gate.try_close():
        raise HTTPException(status_code=409, detail="Another replace or restore is already running.")
    try:
        if not await character_gate.drain(allowed=own_requests):
            raise HTTPException(status_code=503, detail="Requests are still running, so nothing was changed. Try again shortly.")
        try:
            await _quiesce()
        except Exception as exc:
            _log.exception("Stopping the running sessions failed")
            raise HTTPException(status_code=500, detail=f"Could not stop the running sessions; nothing was changed. {exc}") from exc
        yield
    finally:
        await _resume()


@router.post("/replace")
async def replace_character(req: CharacterReplaceRequest) -> dict:
    """Archive the living character whole, then author a new one from this request."""
    _refuse_in_research()
    if req.confirmation != REPLACE_CONFIRMATION:
        raise HTTPException(status_code=400, detail=f"Confirmation must exactly match: {REPLACE_CONFIRMATION}")
    config = api_mod._load_runtime_config()
    workspace = config.resolved_tools_workspace
    soul_file = _soul_in_use_file()
    async with exclusive_window():
        try:
            archived = await asyncio.to_thread(
                archive.archive_current, config.data_dir, soul_file=soul_file,
                reason="replaced by a new character", workspace=workspace,
            )
        except archive.ArchiveError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except Exception as exc:
            _log.exception("Archiving the character failed")
            raise HTTPException(status_code=500, detail=f"Could not archive the current character; nothing was changed. {exc}") from exc
        # A new character starts from what is stated here, never from the old file's unstated fields.
        payload = {"soul": {
            "schema_version": req.schema_version, "character_seed": req.character_seed,
            "dispositions": req.dispositions, "name": req.name, "identity": req.identity, "voice": req.voice,
            "relational_stance": req.relational_stance, "likes": req.likes, "dislikes": req.dislikes,
            "boundaries": req.boundaries, "growth_policy": req.growth_policy, "core_values": req.core_values,
            "initial_traits": req.initial_traits, "drives": req.drives,
        }}
        for field in identity._CARRIED_SOUL_FIELDS:
            if field in req.model_fields_set:
                payload["soul"][field] = getattr(req, field)
        path = api_mod._soul_yaml_path()
        try:
            identity._write_soul_yaml(payload, path)
        except Exception as exc:
            _log.exception("Writing the new personality failed")
            if archived is not None:
                await asyncio.to_thread(archive.undo_archive, config.data_dir, archived, workspace=workspace)
            raise HTTPException(status_code=500, detail=f"Could not write the new personality; the current character is exactly as it was. {exc}") from exc
    response = identity._admin_soul_payload(identity._soul_in_use(path), saved=True, path=path)
    response["archived_previous"] = archived
    response["restart_required"] = False
    return response


@router.post("/archives/{archive_id}/restore")
async def restore_character(archive_id: str, req: CharacterRestoreRequest) -> dict:
    """Make an archived character the living one; the one living now is archived first."""
    _refuse_in_research()
    if req.confirmation != RESTORE_CONFIRMATION:
        raise HTTPException(status_code=400, detail=f"Confirmation must exactly match: {RESTORE_CONFIRMATION}")
    config = api_mod._load_runtime_config()
    workspace = config.resolved_tools_workspace
    soul_file = _soul_in_use_file()
    write_path = api_mod._soul_yaml_path()
    async with exclusive_window():
        try:
            result = await asyncio.to_thread(
                archive.restore_archive, config.data_dir, archive_id,
                soul_file_in_use=soul_file, soul_write_path=write_path, workspace=workspace,
            )
        except archive.ArchiveError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except Exception as exc:
            _log.exception("Restoring a character failed")
            raise HTTPException(status_code=500, detail=f"Could not restore; the current character is exactly as it was. {exc}") from exc
    return {"ok": True, "restored": result["restored"], "archived_previous": result["archived_previous"],
            "restart_required": False}
