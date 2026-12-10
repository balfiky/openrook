"""Versioned public integration API (``/v1/*``) for OpenRook.

Unlike the legacy endpoints in ``interface/api.py`` — which exist primarily
to serve the bundled web UI — the ``v1`` surface is designed for external
integrators (dashboards, Slack bots, eval harnesses, Langflow, etc.).

Design goals:
  * **Stable shapes**: every response is a plain JSON-serializable dict with
    documented keys. Optional fields may become present; existing keys will
    not be renamed without a version bump.
  * **Auth is opt-in**: when ``RuntimeConfig.api_key`` is empty, everything
    is open. When it is set, every endpoint except ``/health`` and
    ``/ready`` requires an ``Authorization: Bearer <api_key>`` header.
  * **Single source of truth**: queries flow through the live
    :class:`SessionManager` so integrators see the same state as the web UI
    and Telegram channel.

Mounted under ``/v1`` via :func:`build_v1_router`.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
import logging
import os
import shutil
import sqlite3
import time
from typing import Any, Callable

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from config.loader import get_config
from interface.auth import (
    build_require_bearer,
    build_require_owner,
)
from interface.errors import llm_error_payload, redact_error
from interface.notices import (
    NOT_LINKED_KIND,
    empty_kind_for_error,
    not_linked_notice,
    status_notice_for,
)
from pipeline.types import (
    EMPTY_BACKEND_FAILURE,
    EMPTY_CHOSEN_SILENCE,
    EmptyReplyError,
)
from pipeline.pending_thought import schedule_session_thought
from runtime.atomic_files import is_set_aside_name, is_temporary_name
from runtime.debug.api import _debug_to_dict
from runtime.debug.persona_view import build_persona_view
from runtime.people import (
    NotAnsweredError,
    answered,
    is_owner_session_key,
    owner_only_active,
    person_for,
    session_key_for,
    session_label_parts,
)
from runtime.sessions.manager import SessionManager
from runtime.sessions.user_session import UserSession


# ---------------------------------------------------------------------------
# Path-traversal guards for destructive operations
# ---------------------------------------------------------------------------

_DISALLOWED_PATH_MARKERS = ("/", "\\", "..", "\x00")


def _validate_path_token(name: str, value: str) -> None:
    """Reject values that could escape the per-user data directory."""
    if not value:
        raise HTTPException(status_code=400, detail=f"{name} must not be empty")
    if ":" in value:
        raise HTTPException(status_code=400, detail=f"{name} must not contain ':'")
    for marker in _DISALLOWED_PATH_MARKERS:
        if marker in value:
            raise HTTPException(
                status_code=400,
                detail=f"{name} contains disallowed character",
            )


# ---------------------------------------------------------------------------
# Pydantic request models (responses are plain dicts for simplicity)
# ---------------------------------------------------------------------------


_MAX_CHAT_MESSAGE_CHARS = 16_000
_MAX_ID_CHARS = 128


class V1ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=_MAX_CHAT_MESSAGE_CHARS,
        description="User message to process",
    )
    user_id: str = Field(
        "default",
        min_length=1,
        max_length=_MAX_ID_CHARS,
        description="Stable user identifier",
    )
    chat_id: str = Field(
        "default",
        min_length=1,
        max_length=_MAX_ID_CHARS,
        description="Conversation identifier within this user",
    )
    platform: str = Field(
        "web",
        min_length=1,
        max_length=_MAX_ID_CHARS,
        description="Channel tag used for session keying",
    )
    include_debug: bool = Field(False, description="Owner use: include the full turn record. Requires the owner token")


class V1RestRequest(BaseModel):
    hours: float = Field(1.0, ge=0.0, le=48.0, description="Simulated hours of rest")
    user_id: str = Field("default", min_length=1, max_length=_MAX_ID_CHARS)
    chat_id: str = Field("default", min_length=1, max_length=_MAX_ID_CHARS)
    platform: str = Field("web", min_length=1, max_length=_MAX_ID_CHARS)
    session_key: str = Field("", max_length=256)


class V1EndSessionRequest(BaseModel):
    user_id: str = Field("default", min_length=1, max_length=_MAX_ID_CHARS)
    chat_id: str = Field("default", min_length=1, max_length=_MAX_ID_CHARS)
    platform: str = Field("web", min_length=1, max_length=_MAX_ID_CHARS)
    session_key: str = Field("", max_length=256)


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------


def build_v1_router(
    *,
    session_manager_getter,
    config_getter,
    serve_started_at: float,
    reload_pending_getter=lambda: False,
    setup_required_getter=None,
    on_missing_token_when_closed=None,
    owner_config_getter=None,
) -> APIRouter:
    """Create the ``/v1`` router.

    Parameters are callables so the router stays decoupled from the module
    globals in ``interface/api.py`` (which are reset between tests).
    """

    router = APIRouter(prefix="/v1")

    # ------------------------------------------------------------------
    # Auth dependency — shared with the legacy surface via interface.auth.
    # Reads the current config on every request so that enabling or
    # rotating the key via POST /config takes effect without restarting
    # the app.
    # ------------------------------------------------------------------

    require_auth = build_require_bearer(config_getter)
    require_owner = build_require_owner(
        config_getter,
        setup_required_getter=setup_required_getter,
        on_missing_token_when_closed=on_missing_token_when_closed,
    )

    def get_manager() -> SessionManager:
        return session_manager_getter()

    def get_owner_config():
        return owner_config_getter() if owner_config_getter is not None else config_getter()

    async def _ensure_v1_session(
        mgr: SessionManager,
        platform: str,
        user_id: str,
        chat_id: str,
        session_key: str = "",
    ) -> UserSession:
        if session_key:
            if is_owner_session_key(mgr.config, session_key):
                return await mgr.ensure_owner_session()
            if owner_only_active(mgr.config):
                raise NotAnsweredError(session_key)
            parts = session_key.split(":", 2)
            if len(parts) == 3:
                return await mgr.ensure_session(parts[0], parts[1], parts[2])
            raise HTTPException(status_code=400, detail="Invalid session_key")
        return await mgr.ensure_session(platform, user_id, chat_id)

    def _session_key(platform: str, user_id: str, chat_id: str, *, cfg=None) -> str:
        return session_key_for(cfg if cfg is not None else config_getter(), platform, user_id, chat_id)

    # ------------------------------------------------------------------
    # Public endpoints (no auth even when api_key is set)
    # ------------------------------------------------------------------

    @router.get("/health", summary="Liveness probe")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "openrook",
            "version": "1",
            "uptime_seconds": round(time.time() - serve_started_at, 1),
        }

    @router.get("/ready", summary="Readiness probe")
    async def ready():
        if reload_pending_getter():
            return JSONResponse(status_code=503, content={"status": "reloading"})
        cfg = config_getter()
        mgr = get_manager()
        if not mgr.accepting_messages:
            return JSONResponse(status_code=503, content={"status": "reloading"})
        env_has_key = bool(os.environ.get("LLM_API_KEY"))
        return {
            "status": "ready",
            "llm_backend": cfg.llm_backend,
            "has_llm_key": bool(cfg.llm_api_key or env_has_key),
            "auth_enabled": bool(cfg.api_key),
            "active_sessions": len(mgr.active_sessions),
            "max_active_sessions": cfg.max_active_sessions,
        }

    @router.get(
        "/persona/state",
        summary="Presentation-only persona state for an active session",
        dependencies=[Depends(require_owner)],
    )
    async def persona_state(
        platform: str = Query("web", min_length=1, max_length=_MAX_ID_CHARS),
        user_id: str = Query("default", min_length=1, max_length=_MAX_ID_CHARS),
        chat_id: str = Query("default", min_length=1, max_length=_MAX_ID_CHARS),
    ) -> dict[str, Any]:
        _validate_path_token("platform", platform)
        _validate_path_token("user_id", user_id)
        _validate_path_token("chat_id", chat_id)
        mgr = get_manager()
        session_key = _session_key(platform, user_id, chat_id, cfg=mgr.config)
        session = mgr.active_sessions.get(session_key)
        if session is None:
            return build_persona_view(
                session_key=session_key,
                inactive_reason="No active session. Send a message first.",
            )
        return build_persona_view(session=session, session_key=session_key)

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    @router.post(
        "/chat",
        summary="Process one turn through the cognitive pipeline",
        dependencies=[Depends(require_auth)],
    )
    async def chat(
        req: V1ChatRequest,
        request: Request,
        authorization: str | None = Header(default=None),
        background_tasks: BackgroundTasks = None,
    ) -> dict[str, Any]:
        if req.include_debug:
            # The full turn record is the owner's: the chat token alone does not open it.
            await require_owner(request, authorization)
        _validate_path_token("platform", req.platform)
        _validate_path_token("user_id", req.user_id)
        _validate_path_token("chat_id", req.chat_id)
        cfg = get_owner_config()
        if not answered(cfg, req.platform, req.user_id):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": not_linked_notice(), "empty_kind": NOT_LINKED_KIND},
            )
        mgr = None
        session_key = _session_key(req.platform, req.user_id, req.chat_id, cfg=cfg)
        scheduled_via_bg = False

        def _schedule_bg() -> None:
            nonlocal scheduled_via_bg
            if background_tasks is None or mgr is None:
                return
            background_tasks.add_task(schedule_session_thought, mgr, session_key)
            scheduled_via_bg = True

        try:
            try:
                mgr = get_manager()
                if not answered(mgr.config, req.platform, req.user_id):
                    mgr = None
                    return JSONResponse(
                        status_code=status.HTTP_403_FORBIDDEN,
                        content={"detail": not_linked_notice(), "empty_kind": NOT_LINKED_KIND},
                    )
                session_key = _session_key(req.platform, req.user_id, req.chat_id, cfg=mgr.config)
                response = await mgr.handle_message(
                    req.platform, req.user_id, req.chat_id, req.message,
                )
                session = await mgr.ensure_session(req.platform, req.user_id, req.chat_id)
            except NotAnsweredError:
                mgr = None
                return JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content={"detail": not_linked_notice(), "empty_kind": NOT_LINKED_KIND},
                )
            except Exception as exc:
                config = config_getter()
                backend_error = llm_error_payload(exc, config)
                empty_kind = empty_kind_for_error(exc, has_backend_diagnosis=backend_error is not None)
                if backend_error is not None:
                    _schedule_bg()
                    return JSONResponse(
                        status_code=503,
                        content={**backend_error, "empty_kind": empty_kind or EMPTY_BACKEND_FAILURE},
                    )
                if isinstance(exc, EmptyReplyError):
                    _schedule_bg()
                    return JSONResponse(
                        status_code=503,
                        content={"detail": status_notice_for(exc.empty_kind), "empty_kind": exc.empty_kind},
                    )
                if empty_kind:
                    _schedule_bg()
                    return JSONResponse(
                        status_code=503,
                        content={
                            "detail": status_notice_for(empty_kind, redact_error(str(exc), config)),
                            "empty_kind": empty_kind,
                        },
                    )
                if isinstance(exc, RuntimeError):
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=redact_error(str(exc), config),
                    ) from exc
                raise
            payload: dict[str, Any] = {
                "response": response,
                "session_key": session.session_key,
                "user_id": session.user_id,
            }
            if not response:
                payload["empty_kind"] = EMPTY_CHOSEN_SILENCE
            if req.include_debug and session.last_debug is not None:
                payload["debug"] = _debug_to_dict(session.last_debug)
            _schedule_bg()
            return payload
        finally:
            if not scheduled_via_bg and mgr is not None:
                await schedule_session_thought(mgr, session_key)

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    @router.get(
        "/sessions",
        summary="List active sessions",
        dependencies=[Depends(require_owner)],
    )
    async def list_sessions() -> dict[str, Any]:
        mgr = get_manager()
        now = time.time()
        items = []
        for key, session in mgr.active_sessions.items():
            plat_label, _uid, _chat = session_label_parts(mgr.config, key)
            items.append(
                {
                    "session_key": key,
                    "platform": plat_label,
                    "user_id": session.user_id,
                    "rel_key": session.rel_key,
                    "idle_seconds": round(now - session.last_activity, 1),
                    "queue_size": session.queue_depth,
                    "emotion_label": session.pipeline.engine.to_emotion_label(),
                    "energy": session.pipeline.engine.state.energy,
                }
            )
        return {"count": len(items), "sessions": items}

    @router.get(
        "/sessions/{session_key:path}",
        summary="Per-session snapshot (modulators, memory counts, last turn debug)",
        dependencies=[Depends(require_owner)],
    )
    async def session_snapshot(session_key: str) -> dict[str, Any]:
        mgr = get_manager()
        session = mgr.active_sessions.get(session_key)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return _serialize_session(session_key, session)

    @router.post(
        "/sessions/{session_key:path}/reset",
        summary="Evict a session (digest, persist, close)",
        dependencies=[Depends(require_owner)],
    )
    async def reset_session(session_key: str) -> dict[str, Any]:
        from interface.routes_study import record_testing_action

        mgr = get_manager()
        if session_key not in mgr.active_sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        await mgr.evict_session(session_key)
        entry_id = record_testing_action(
            config_getter(),
            "session_reset",
            {"session_key": session_key},
        )
        return {
            "status": "evicted",
            "session_key": session_key,
            "recorded_entry_id": entry_id,
        }

    # ------------------------------------------------------------------
    # User-data deletion (fulfills the PRIVACY.md deletion promise)
    # ------------------------------------------------------------------

    @router.delete(
        "/users/{platform}/{user_id}",
        summary="Wipe all persisted data for a user on a given platform",
        dependencies=[Depends(require_owner)],
    )
    async def delete_user(platform: str, user_id: str) -> Any:
        """Evict live sessions for this user without digesting them and delete all persisted data for them."""
        result = await delete_user_data(get_owner_config(), get_manager(), platform, user_id)
        if not result.get("complete", True):
            return JSONResponse(status_code=500, content=result)
        return result

    @router.post(
        "/sessions/end",
        summary="End a session's current turn without evicting (digest, persist); owner only",
        dependencies=[Depends(require_owner)],
    )
    async def end_session(req: V1EndSessionRequest) -> dict[str, Any]:
        from interface.routes_study import record_testing_action

        mgr = get_manager()
        session = await _ensure_v1_session(
            mgr, req.platform, req.user_id, req.chat_id, req.session_key,
        )
        result = await session.end_session()
        record_testing_action(
            config_getter(),
            "session_end",
            {
                "session_key": session.session_key,
                "memories_written": result.memories_written,
            },
        )
        return {"memories_written": result.memories_written}

    @router.post(
        "/owner/sessions/end",
        summary="Owner: end a session and return the full digest",
        dependencies=[Depends(require_owner)],
    )
    async def owner_end_session(req: V1EndSessionRequest) -> dict[str, Any]:
        from interface.routes_study import record_testing_action

        mgr = get_manager()
        session = await _ensure_v1_session(
            mgr, req.platform, req.user_id, req.chat_id, req.session_key,
        )
        result = await session.end_session()
        key = session.session_key
        record_testing_action(
            config_getter(),
            "session_end",
            {"session_key": key, "memories_written": result.memories_written},
        )
        return {
            "summary": result.summary,
            "emotional_arc_label": result.emotional_arc_label,
            "trust_delta": result.trust_delta,
            "memories_written": result.memories_written,
            "energy_drain": result.energy_drain,
            "unresolved_flags": result.unresolved_flags,
        }

    async def _rest(req: V1RestRequest) -> tuple[Any, float]:
        mgr = get_manager()
        session = await _ensure_v1_session(
            mgr, req.platform, req.user_id, req.chat_id, req.session_key,
        )
        energy_before = session.pipeline.engine.state.energy
        await session.apply_rest(req.hours)
        return session, energy_before

    @router.post(
        "/sessions/rest",
        summary="Apply simulated rest (recover energy, decay modulators); owner only",
        dependencies=[Depends(require_owner)],
    )
    async def session_rest(req: V1RestRequest) -> dict[str, Any]:
        from interface.routes_study import record_testing_action

        session, energy_before = await _rest(req)
        key = session.session_key
        record_testing_action(
            config_getter(),
            "session_rest",
            {
                "session_key": key,
                "hours": req.hours,
                "energy_before": energy_before,
                "energy_after": session.pipeline.engine.state.energy,
            },
        )
        return {"hours": req.hours, "session_key": key}

    @router.post(
        "/owner/sessions/rest",
        summary="Owner: apply rest and return the modelled energy figures",
        dependencies=[Depends(require_owner)],
    )
    async def owner_session_rest(req: V1RestRequest) -> dict[str, Any]:
        from interface.routes_study import record_testing_action

        session, energy_before = await _rest(req)
        key = session.session_key
        energy_after = session.pipeline.engine.state.energy
        record_testing_action(
            config_getter(),
            "session_rest",
            {
                "session_key": key,
                "hours": req.hours,
                "energy_before": energy_before,
                "energy_after": energy_after,
            },
        )
        return {
            "hours": req.hours,
            "energy_before": energy_before,
            "energy_after": energy_after,
            "session_key": key,
        }

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------

    @router.get(
        "/soul",
        summary="Seeded soul / authored identity for OpenRook",
        dependencies=[Depends(require_owner)],
    )
    async def get_soul() -> dict[str, Any]:
        soul = get_config().soul
        return {
            "name": soul.name,
            "identity": soul.identity,
            "voice": soul.voice,
            "relational_stance": soul.relational_stance,
            "likes": soul.likes,
            "dislikes": soul.dislikes,
            "boundaries": soul.boundaries,
            "growth_policy": soul.growth_policy,
            "core_values": soul.core_values,
            "initial_traits": soul.initial_traits,
        }

    @router.get(
        "/profiles/self",
        summary="Current self-model (strengths, flaws, triggers, maturity)",
        dependencies=[Depends(require_owner)],
    )
    async def get_self_profile(
        user_id: str = Query("default"),
        chat_id: str = Query("default"),
        platform: str = Query("web"),
    ) -> dict[str, Any]:
        mgr = get_manager()
        session = await mgr.ensure_session(platform, user_id, chat_id)
        profile = session.pipeline.self_profile.get_profile()
        return {
            "observed_traits": profile.observed_traits,
            "strengths": profile.strengths,
            "flaws": profile.flaws,
            "triggers": profile.triggers,
            "dissonance": profile.dissonance,
            "maturity_score": profile.maturity_score,
            "trait_scores": session.pipeline.self_profile.get_trait_scores(),
        }

    @router.get(
        "/profiles/person",
        summary="Person profile (trust, reliability, volatility, baseline shift)",
        dependencies=[Depends(require_owner)],
    )
    async def get_person_profile(
        user_id: str = Query(..., description="User to load"),
        chat_id: str = Query("default"),
        platform: str = Query("web"),
    ) -> dict[str, Any]:
        mgr = get_manager()
        session = await mgr.ensure_session(platform, user_id, chat_id)
        profile = session.pipeline.person_profiles.get_or_create(session.user_id)
        return {
            "person_id": profile.person_id,
            "name": profile.name,
            "trust": profile.trust,
            "reliability": profile.reliability,
            "emotional_volatility": profile.emotional_volatility,
            "stress_response": profile.stress_response,
            "interaction_count": profile.interaction_count,
            "primacy_weight": profile.primacy_weight,
            "baseline_shift": {
                "arousal": profile.baseline_shift.arousal,
                "valence": profile.baseline_shift.valence,
                "certainty": profile.baseline_shift.certainty,
                "bonding": profile.baseline_shift.bonding,
            },
        }

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    @router.get(
        "/memory/long_term",
        summary="Recent long-term memories for a user (highest-activation first)",
        dependencies=[Depends(require_owner)],
    )
    async def get_long_term(
        user_id: str = Query(..., description="User whose memories to load"),
        chat_id: str = Query("default"),
        platform: str = Query("web"),
        limit: int = Query(20, ge=1, le=200),
    ) -> dict[str, Any]:
        mgr = get_manager()
        session = await mgr.ensure_session(platform, user_id, chat_id)
        entries = session.pipeline.long_term.by_person(session.user_id)[:limit]
        return {
            "count": session.pipeline.long_term.count(),
            "returned": len(entries),
            "entries": [
                {
                    "id": e.id,
                    "timestamp": e.timestamp,
                    "summary": e.summary,
                    "emotional_valence": e.emotional_valence,
                    "trust_delta": e.trust_delta,
                    "topic": e.topic,
                    "source_person": e.source_person,
                    "confidence": e.confidence,
                    "spike": e.spike,
                }
                for e in entries
            ],
        }

    @router.get(
        "/memory/relationship",
        summary="Relationship events and open loops for a user",
        dependencies=[Depends(require_owner)],
    )
    async def get_relationship_memory(
        user_id: str = Query(..., description="User whose relationship to load"),
        chat_id: str = Query("default"),
        platform: str = Query("web"),
        topic: str = Query("", description="Optional topic filter"),
        event_limit: int = Query(10, ge=1, le=100),
        loop_limit: int = Query(10, ge=1, le=100),
    ) -> dict[str, Any]:
        mgr = get_manager()
        session = await mgr.ensure_session(platform, user_id, chat_id)
        mem = session.pipeline.relationship_memory
        who = session.user_id
        events = mem.recent_events(who, topic=topic, limit=event_limit)
        loops = mem.active_loops(who, topic=topic, limit=loop_limit)
        return {
            "event_count": mem.count_events(who),
            "open_loop_count": mem.count_open_loops(who),
            "events": [event.to_dict() for event in events],
            "open_loops": [loop.to_dict() for loop in loops],
        }

    @router.get(
        "/memory/semantic",
        summary="Semantic memory records for a user",
        dependencies=[Depends(require_owner)],
    )
    async def get_semantic_memory(
        user_id: str = Query(..., description="User whose semantic memory to load"),
        chat_id: str = Query("default"),
        platform: str = Query("web"),
        query: str = Query("", description="Optional search query"),
        topic: str = Query("", description="Optional topic filter"),
        limit: int = Query(20, ge=1, le=200),
    ) -> dict[str, Any]:
        mgr = get_manager()
        session = await mgr.ensure_session(platform, user_id, chat_id)
        who = session.user_id
        if query:
            entries = session.pipeline.semantic_memory.retrieve(
                query,
                source_person=who,
                topic=topic,
                limit=limit,
            )
        else:
            entries = session.pipeline.semantic_memory.recent(
                source_person=who,
                topic=topic,
                limit=limit,
            )
        return {
            "count": session.pipeline.semantic_memory.count(),
            "returned": len(entries),
            "entries": [entry.to_dict() for entry in entries],
        }

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @router.get(
        "/tools",
        summary="List registered tool capabilities",
        dependencies=[Depends(require_owner)],
    )
    async def list_tools(
        user_id: str = Query("default"),
        chat_id: str = Query("default"),
        platform: str = Query("web"),
    ) -> dict[str, Any]:
        del user_id, chat_id, platform
        mgr = get_manager()
        tools = mgr.list_tool_capabilities()
        return {
            "count": len(tools),
            "tools": [
                {
                    "name": cap.name,
                    "description": cap.description,
                    "category": cap.category.value if hasattr(cap.category, "value") else str(cap.category),
                    "arg_schema": cap.arg_schema,
                    "supports_streaming": cap.supports_streaming,
                    "requires_network": cap.requires_network,
                    "mcp_backed": cap.mcp_backed,
                }
                for cap in tools
            ],
        }

    # ------------------------------------------------------------------
    # Config (read-only here; write still lives on legacy POST /config)
    # ------------------------------------------------------------------

    @router.get(
        "/config",
        summary="Current runtime config (secrets redacted)",
        dependencies=[Depends(require_owner)],
    )
    async def get_config_v1() -> dict[str, Any]:
        cfg = config_getter()
        return {
            "config": cfg.to_public_dict(),
            "secret_status": cfg.secret_status(),
        }

    return router


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _count_user_rows(db_path: str, user_id: str) -> dict[str, int | None]:
    """Best-effort pre-delete row counts for a user's per-user DB.

    Returns one entry per table we know holds user-scoped rows. Values
    can be:
      * ``0`` — table exists, no rows for this user
      * ``n > 0`` — that many rows will be wiped
      * ``None`` — counting failed (e.g., table missing, DB locked)

    Never raises. The endpoint must still succeed on the filesystem
    wipe even if every count here comes back as ``None``.
    """
    counts: dict[str, int | None] = {
        "memories": None,
        "relationship_events": None,
        "open_loops": None,
        "observations": None,
        "semantic_memories": None,
        "chosen_lies": None,
    }
    if not os.path.exists(db_path):
        return {k: 0 for k in counts}
    try:
        conn = sqlite3.connect(db_path)
    except sqlite3.Error:
        return counts
    try:
        # (table, user-filter column) — kept in sync with schema declarations in
        # core/memory/long_term.py, core/schema.py, core/memory/semantic.py,
        # core/profiles/base.py.
        queries = (
            ("memories", "source_person"),
            ("relationship_events", "source_person"),
            ("open_loops", "source_person"),
            ("observations", "entity_id"),
            ("semantic_memories", "source_person"),
            ("chosen_lies", "source_person"),
        )
        for table, filter_col in queries:
            try:
                cur = conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE {filter_col} = ?",
                    (user_id,),
                )
                counts[table] = cur.fetchone()[0]
            except sqlite3.Error:
                counts[table] = None
    finally:
        conn.close()
    return counts


@dataclass(frozen=True)
class _WipeTarget:
    """Identifiers passed to every person-store cleaner during a wipe."""

    platform: str
    user_id: str
    rel_key: str
    user_dir: str
    relationship: str


def _clear_study_log_store(cfg, target: _WipeTarget) -> dict[str, int]:
    """Delete this person's study entries and scrub their references from shared wakes."""
    from core.memory.study_log import StudyLog, study_log_path

    path = study_log_path(cfg.data_dir)
    if not os.path.exists(path):
        return {"deleted": 0, "redacted": 0}
    log = StudyLog(path)
    try:
        if log.degraded:
            raise RuntimeError("Study log could not be opened for wipe")
        return log.scrub_person(
            target.relationship,
            rel_key=target.rel_key,
            person_name=target.user_id,
        )
    finally:
        log.close()


def _clear_pending_development_store(cfg, target: _WipeTarget) -> int:
    """Drop this person's waiting undigested episodes from Life History."""
    from runtime.life_history import LifeHistoryStore, life_history_db_path

    if not os.path.exists(life_history_db_path(cfg)):
        return 0
    with LifeHistoryStore(cfg) as store:
        return int(store.drop_pending_development(target.relationship))


def _clear_own_life_store(cfg, target: _WipeTarget) -> dict[str, int]:
    """Remove this person's own-life records (people, inbox, taken)."""
    from runtime.own_life import LifeStore, own_life_path

    return LifeStore(own_life_path(cfg.data_dir), config=cfg).forget_person(target.rel_key)


def _clear_learning_reach_store(cfg, target: _WipeTarget) -> dict[str, int]:
    from runtime.life_history import LifeHistoryStore, life_history_db_path

    if not os.path.exists(life_history_db_path(cfg)) or cfg.research_mode:
        return {"ties_removed": 0, "cycles_removed": 0}
    with LifeHistoryStore(cfg) as store:
        return store.scrub_learning_person(target.rel_key)


def _clear_plans_store(cfg, target: _WipeTarget) -> int:
    """Remove this person's stored plans from the character's agenda."""
    from runtime.own_life import LifeStore, own_life_path

    return LifeStore(own_life_path(cfg.data_dir), config=cfg).forget_plans(target.rel_key)


def _clear_lie_memory_store(_cfg, target: _WipeTarget) -> int:
    """Remove this person's private lie records from their relationship memory.

    Clears ``chosen_lies`` directly from any readable user SQLite database
    (current or legacy) without running schema migrations, so an unreadable or
    corrupt database file never blocks the filesystem wipe in ``user_dir``.
    """
    from runtime.storage import LEGACY_USER_DB_NAME, USER_DB_NAME

    if not os.path.isdir(target.user_dir):
        return 0
    removed = 0
    for filename in (USER_DB_NAME, LEGACY_USER_DB_NAME):
        db_path = os.path.join(target.user_dir, filename)
        if not os.path.isfile(db_path):
            continue
        conn = None
        try:
            conn = sqlite3.connect(db_path)
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chosen_lies'"
            ).fetchone()
            if has_table is None:
                continue
            cur = conn.execute("DELETE FROM chosen_lies")
            conn.commit()
            removed += int(cur.rowcount or 0)
        except sqlite3.DatabaseError as exc:
            if isinstance(exc, sqlite3.OperationalError):
                raise
            # Corrupt/unreadable DB file (e.g. broken legacy DB): leave to user_dir wipe.
            continue
        finally:
            if conn is not None:
                conn.close()
    return removed


def _clear_user_dir_store(_cfg, target: _WipeTarget) -> bool:
    """Remove the person's per-user directory if it exists."""
    if not os.path.isdir(target.user_dir):
        return False
    shutil.rmtree(target.user_dir, ignore_errors=False)
    return True


# All persisted stores cleared during a person wipe.
# Adding another store (such as round B's ``pending_sessions`` or round E's
# ``lie_memory``) is one entry here: ``delete_user_data`` runs every entry
# under the per-user lock, reports failures without swallowing them, and lets
# a repeated wipe finish what failed.
_WIPE_STORES: tuple[tuple[str, Callable[[Any, _WipeTarget], Any]], ...] = (
    ("learning_reach", _clear_learning_reach_store),
    ("study_log", _clear_study_log_store),
    ("pending_development", _clear_pending_development_store),
    ("own_life", _clear_own_life_store),
    ("plans", _clear_plans_store),
    ("lie_memory", _clear_lie_memory_store),
    ("user_dir", _clear_user_dir_store),
)


def _removed_any(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value > 0
    if isinstance(value, dict):
        return any(_removed_any(item) for item in value.values())
    return False


def _pop_matching_sessions(mgr: SessionManager, prefix: str) -> list[tuple[str, Any]]:
    sessions_map = getattr(mgr, "_sessions", None)
    cancel_timer = getattr(mgr, "_cancel_idle_timer", None)
    if isinstance(sessions_map, dict):
        keys = [key for key in list(sessions_map.keys()) if key.startswith(prefix)]
        popped: list[tuple[str, Any]] = []
        for key in keys:
            if callable(cancel_timer):
                cancel_timer(key)
            session = sessions_map.pop(key, None)
            if session is not None:
                popped.append((key, session))
        return popped
    return []


def _discard_pipeline_undigested(session: Any) -> None:
    """Clear in-memory undigested turns and close the pipeline without saving hot state."""
    pipeline = getattr(session, "pipeline", None)
    if pipeline is None:
        return
    # A thought or lie capture still owed for this person's last turn is dropped, never written.
    discard = getattr(pipeline, "discard_pending_thought", None)
    if callable(discard):
        discard()
    discard_lies = getattr(pipeline, "discard_pending_lie_capture", None)
    if callable(discard_lies):
        discard_lies()
    # Post-reply development that has not started never runs; one in flight finishes first.
    discard_development = getattr(pipeline, "discard_pending_development", None)
    if callable(discard_development):
        discard_development()
    short_term = getattr(pipeline, "short_term", None)
    if short_term is not None and callable(getattr(short_term, "clear", None)):
        short_term.clear()
    for attr in ("_development_history", "_conversation_history", "_follow_ups"):
        container = getattr(pipeline, attr, None)
        if container is not None and callable(getattr(container, "clear", None)):
            container.clear()
    if hasattr(pipeline, "_pending_own_message"):
        pipeline._pending_own_message = None
    close = getattr(pipeline, "close", None)
    if callable(close):
        close()


def _purge_hot_session_files(user_dir: str) -> int:
    """Delete persisted hot-session / undigested-turn files immediately so nothing can be digested later.

    Their crash-safe write leftovers (``.<name>.<random>.tmp``) and damaged copies set
    aside on load (``<name>.corrupt-<unix time>``) go with them.
    """
    removed = 0
    sessions_dir = os.path.join(user_dir, "sessions")
    if os.path.isdir(sessions_dir):
        for name in os.listdir(sessions_dir):
            if (
                name.endswith(".json")
                or name.endswith(".json.tmp")
                or is_temporary_name(name)
                or is_set_aside_name(name)
            ):
                path = os.path.join(sessions_dir, name)
                if os.path.isfile(path) or os.path.islink(path):
                    os.unlink(path)
                    if name.endswith(".json"):
                        removed += 1
    if os.path.isdir(user_dir):
        for name in os.listdir(user_dir):
            if name in ("engine_state.json", "engine_state.json.tmp") or (
                "engine_state.json" in name and (is_temporary_name(name) or is_set_aside_name(name))
            ):
                legacy_path = os.path.join(user_dir, name)
                if os.path.isfile(legacy_path) or os.path.islink(legacy_path):
                    os.unlink(legacy_path)
    return removed


async def delete_user_data(
    cfg,
    mgr: SessionManager,
    platform_name: str,
    user_id: str,
) -> dict[str, Any]:
    """Single shared wipe implementation for ``DELETE /v1/users/{platform}/{user_id}``
    and ``POST /admin/users/delete``.

    Holds the per-user lock (and own-life wake lock when present) for the whole
    wipe, closes active sessions without digesting or saving hot state, purges
    persisted hot-session files immediately so undigested turns cannot be
    digested later even if a subsequent store fails, and runs every cleaner in
    :data:`_WIPE_STORES`. Failures are reported explicitly (``complete: False``,
    ``deleted: False``, ``errors: {...}``) rather than swallowed, so re-running
    the wipe finishes what is left.
    """
    _validate_path_token("platform", platform_name)
    _validate_path_token("user_id", user_id)

    rel_key, resolved_user_id = person_for(cfg, platform_name, user_id)
    resolved_platform = rel_key.split(":", 1)[0] if ":" in rel_key else platform_name
    user_dir = cfg.user_data_dir(rel_key)

    # Defense in depth: ensure the resolved path is actually inside data_dir
    # even if token validation is bypassed by a future refactor.
    data_root = os.path.realpath(cfg.data_dir)
    resolved = os.path.realpath(user_dir)
    if not (resolved == data_root or resolved.startswith(data_root + os.sep)):
        raise HTTPException(
            status_code=400,
            detail="Resolved user path is not inside data_dir",
        )

    relationship = os.path.relpath(os.path.abspath(user_dir), os.path.abspath(cfg.data_dir))
    target = _WipeTarget(
        platform=resolved_platform,
        user_id=resolved_user_id,
        rel_key=rel_key,
        user_dir=user_dir,
        relationship=relationship,
    )

    from runtime.storage import existing_user_db_path

    life = getattr(mgr, "_life", None)
    wake_lock = (
        life.wake_lock()
        if (life is not None and callable(getattr(life, "wake_lock", None)))
        else None
    )
    get_user_lock = getattr(mgr, "_get_or_create_user_lock", None)
    user_lock = get_user_lock(rel_key) if callable(get_user_lock) else asyncio.Lock()
    mgr_lock = getattr(mgr, "_lock", None)
    run_blocking = getattr(mgr, "_run_blocking", None)
    prefix = f"{rel_key}:"

    async with AsyncExitStack() as stack:
        if wake_lock is not None:
            await stack.enter_async_context(wake_lock)

        # Acquire user_lock and detach all active sessions for rel_key. If an
        # already-accepted turn is waiting on user_lock, release user_lock only
        # long enough for that stopped session to drain, then re-acquire and
        # hold user_lock for the entire wipe.
        evict_keys: list[str] = []
        sessions_to_close: list[Any] = []
        while True:
            await user_lock.acquire()
            try:
                if mgr_lock is not None:
                    async with mgr_lock:
                        popped = _pop_matching_sessions(mgr, prefix)
                else:
                    popped = _pop_matching_sessions(mgr, prefix)
                pending_drain: list[Any] = []
                for key, session in popped:
                    evict_keys.append(key)
                    session._stopped = True
                    drained = getattr(session, "_drained", None)
                    if drained is not None and not drained.is_set():
                        pending_drain.append(session)
                    else:
                        sessions_to_close.append(session)
                if not pending_drain:
                    break
            except BaseException:
                user_lock.release()
                raise
            user_lock.release()
            for session in pending_drain:
                await session._drained.wait()
                sessions_to_close.append(session)

        try:
            # Never digest and never write hot state on wipe: discard in-memory
            # undigested turns and close SQLite handles immediately.
            for session in sessions_to_close:
                if callable(run_blocking):
                    await run_blocking(_discard_pipeline_undigested, session)
                else:
                    _discard_pipeline_undigested(session)

            # Fallback for mock SessionManagers that lack internal _sessions dict.
            if not isinstance(getattr(mgr, "_sessions", None), dict):
                fallback_keys = [k for k in list(mgr.active_sessions.keys()) if k.startswith(prefix)]
                for key in fallback_keys:
                    evict_keys.append(key)
                    await mgr.evict_session(key, end_conversation=False)

            existed = os.path.isdir(user_dir)
            rows_deleted = _count_user_rows(existing_user_db_path(user_dir), resolved_user_id)

            errors: dict[str, str] = {}
            session_files_removed = 0
            if existed:
                try:
                    # Remove persisted hot-session / undigested-turn files first
                    # so nothing from the conversation can be digested later if
                    # any subsequent store cleanup fails.
                    session_files_removed = _purge_hot_session_files(user_dir)
                except Exception as exc:
                    logging.getLogger(__name__).exception(
                        "Hot session files of %s could not be removed", rel_key,
                    )
                    errors["hot_sessions"] = redact_error(f"{type(exc).__name__}: {exc}", cfg)

            store_results: dict[str, Any] = {}
            for store_name, cleaner in _WIPE_STORES:
                try:
                    if store_name == "user_dir" and mgr_lock is not None:
                        async with mgr_lock:
                            store_results[store_name] = cleaner(cfg, target)
                    else:
                        store_results[store_name] = cleaner(cfg, target)
                except Exception as exc:
                    logging.getLogger(__name__).exception(
                        "Store %s could not be cleared for %s", store_name, rel_key,
                    )
                    errors[store_name] = redact_error(f"{type(exc).__name__}: {exc}", cfg)

            study_result = store_results.get("study_log")
            study_entries_deleted = (
                int(study_result.get("deleted", 0)) if isinstance(study_result, dict) else 0
            )
            study_entries_redacted = (
                int(study_result.get("redacted", 0)) if isinstance(study_result, dict) else 0
            )
            pending_episodes_removed = int(store_results.get("pending_development") or 0)
            own_life_raw = store_results.get("own_life")
            own_life_removed = (
                dict(own_life_raw)
                if isinstance(own_life_raw, dict)
                else {"people": 0, "inbox": 0, "taken": 0}
            )
            plans_removed = int(store_results.get("plans") or 0)
            lie_records_removed = int(store_results.get("lie_memory") or 0)
            user_dir_removed = bool(store_results.get("user_dir"))

            had_rows = any(isinstance(v, int) and v > 0 for v in rows_deleted.values())
            any_store_removed = any(_removed_any(val) for val in store_results.values())

            if (
                not existed
                and not had_rows
                and not evict_keys
                and not session_files_removed
                and not any_store_removed
                and not errors
            ):
                raise HTTPException(
                    status_code=404,
                    detail=f"No data found for {rel_key}",
                )

            complete = not errors
            logging.getLogger("openrook.testing").info(
                "Testing action user_wipe: rel_key=%s complete=%s study=%s/%s pending=%s own_life=%s errors=%s",
                rel_key,
                complete,
                study_entries_deleted,
                study_entries_redacted,
                pending_episodes_removed,
                own_life_removed,
                sorted(errors),
            )
            payload: dict[str, Any] = {
                "deleted": complete,
                "complete": complete,
                "errors": errors,
                "rel_key": rel_key,
                "platform": resolved_platform,
                "user_id": resolved_user_id,
                "rows_deleted": rows_deleted,
                "study_entries_deleted": study_entries_deleted,
                "study_entries_redacted": study_entries_redacted,
                "pending_episodes_removed": pending_episodes_removed,
                "own_life_records_removed": own_life_removed,
                "plans_removed": plans_removed,
                "lie_records_removed": lie_records_removed,
                "session_files_removed": session_files_removed,
                "sessions_evicted": evict_keys,
                "path_removed": user_dir if user_dir_removed else None,
                "shared_self_model_db_preserved": True,
            }
            if not complete:
                payload["detail"] = (
                    f"Memory wipe for {rel_key} is incomplete; failed to clear: "
                    f"{', '.join(sorted(errors))}. Run the wipe again to finish what is left."
                )
            return payload
        finally:
            user_lock.release()


def _serialize_session(session_key: str, session: UserSession) -> dict[str, Any]:
    """Per-session snapshot used by the ``/v1/sessions/{key}`` endpoint.

    Kept here (not reused from the debug API) so the stable v1 shape can
    evolve independently from the internal debug payload.
    """
    pipeline = session.pipeline
    engine = pipeline.engine
    unresolved = engine.active_unresolved()
    return {
        "session_key": session_key,
        "user_id": session.user_id,
        "rel_key": session.rel_key,
        "last_activity": session.last_activity,
        "modulators": engine.snapshot(),
        "emotion_label": engine.to_emotion_label(),
        "energy": engine.state.energy,
        "memory": {
            "short_term": len(pipeline.short_term),
            "long_term": pipeline.long_term.count(),
            "relationship_events": pipeline.relationship_memory.count_events(session.user_id),
            "open_loops": pipeline.relationship_memory.count_open_loops(session.user_id),
        },
        "unresolved_count": len(unresolved),
        "unresolved_items": [item.to_dict() for item in unresolved],
        "last_turn": _debug_to_dict(session.last_debug) if session.last_debug else None,
    }
