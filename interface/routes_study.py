"""Owner-only study log: what went on inside the character, turn by turn.

Every route here requires ``owner_token``; the chat ``api_key`` is never
accepted and an empty ``owner_token`` is never open.
Chat responses never carry this record; ``/study/last-turn`` is how an
evaluation tool gets the record of the turn it just ran.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from core.memory.relationship import RelationshipMemory
from core.memory.study_log import CHAT_TURN, StudyLog, record_testing_entry, study_log_path
from interface import api as api_mod
from pipeline.pending_thought import mark_session_work_finished, mark_session_work_started
from runtime.character_archive import KEPT_IN_PLACE
from runtime.storage import existing_user_db_path

router = APIRouter(prefix="/study", dependencies=[Depends(api_mod._require_owner)])

_FILTER_NAMES = ("declined", "self_initiated", "noise_changed", "held_back", "misled", "self_acted")
_SUMMARY_TEXT_CHARS = 280
_EXPORT_PAGE = 200


def _flush_session_thought(session) -> None:
    """Finish an active session's pending thought and lie capture while marking the session busy."""
    if session is None or getattr(session, "_stopped", False):
        return
    pipeline = getattr(session, "pipeline", None)
    if pipeline is None:
        return
    need_thought = bool(getattr(pipeline, "has_pending_thought", False))
    need_lies = bool(getattr(pipeline, "has_pending_lie_capture", False))
    need_development = bool(getattr(pipeline, "has_pending_development", False))
    if not need_thought and not need_lies and not need_development:
        return
    complete = getattr(pipeline, "complete_pending_thought", None)
    complete_lies = getattr(pipeline, "complete_pending_lie_capture", None)
    complete_development = getattr(pipeline, "complete_pending_development", None)
    mark_session_work_started(session)
    try:
        if need_thought and callable(complete):
            complete()
        if need_lies and callable(complete_lies):
            complete_lies()
        if need_development and callable(complete_development):
            complete_development()
    finally:
        mark_session_work_finished(session)


def _flush_pending_thoughts(session_key: str | None = None) -> None:
    """Finish any deferred chat-turn thoughts and lie captures before reading the study log."""
    override = api_mod._pipeline_override
    if override is not None:
        complete = getattr(override, "complete_pending_thought", None)
        if callable(complete):
            complete()
        complete_lies = getattr(override, "complete_pending_lie_capture", None)
        if callable(complete_lies):
            complete_lies()
        complete_development = getattr(override, "complete_pending_development", None)
        if callable(complete_development):
            complete_development()
        return
    manager = api_mod._session_manager
    if manager is None:
        return
    sessions = getattr(manager, "active_sessions", None)
    if not isinstance(sessions, dict):
        return
    if session_key is not None:
        _flush_session_thought(sessions.get(session_key))
        return
    for session in list(sessions.values()):
        _flush_session_thought(session)


def _open_log() -> tuple[StudyLog, bool]:
    """The log to read, and whether this call opened it (and so must close it)."""
    _flush_pending_thoughts()
    override = api_mod._pipeline_override
    if override is not None:
        return override.study_log, False
    config = api_mod._load_runtime_config()
    path = study_log_path(config.data_dir)
    if not os.path.exists(path):
        return StudyLog(":memory:"), True
    return StudyLog(path), True


def _read(action):
    log, owned = _open_log()
    try:
        return action(log)
    finally:
        if owned:
            log.close()


def record_testing_action(
    config,
    action: str,
    details: dict[str, Any] | None = None,
    *,
    use_override: bool = True,
) -> str:
    """Record an owner Testing action in the study log and runtime logger.

    The study log is never read by prompts, so recording here keeps an inspectable
    owner-side audit trail without influencing the character.
    """
    override = api_mod._pipeline_override if use_override else None
    if override is not None:
        return record_testing_entry("", action, details, study_log=override.study_log)
    return record_testing_entry(config.data_dir, action, details)


def _selected(*chosen: bool) -> tuple[str, ...]:
    return tuple(name for name, on in zip(_FILTER_NAMES, chosen) if on)


def _short(text: str) -> str:
    return text if len(text) <= _SUMMARY_TEXT_CHARS else text[:_SUMMARY_TEXT_CHARS].rstrip() + "..."


@router.get("/entries")
def study_entries(
    declined: bool = False, self_initiated: bool = False, noise_changed: bool = False,
    held_back: bool = False, misled: bool = False, self_acted: bool = False,
    kind: str = "", person: str = "", limit: int = Query(50, ge=1, le=500),
    before_time: float | None = None, before_row: int | None = None,
) -> dict:
    """Newest first; ``before_time`` and ``before_row`` (an entry's ``cursor``) page to older ones."""
    filters = _selected(declined, self_initiated, noise_changed, held_back, misled, self_acted)
    cursor = (before_time, before_row) if before_time is not None and before_row is not None else None

    def action(log: StudyLog) -> dict:
        items = log.entries(filters=filters, kind=kind, person=person, limit=limit, before=cursor)
        for item in items:
            item["user_input"], item["reply"] = _short(item["user_input"]), _short(item["reply"])
            item["thought"] = _short(item["thought"])
        return {"total": log.count(filters=filters, kind=kind, person=person), "entries": items,
                "next_cursor": items[-1]["cursor"] if len(items) == limit else None}

    return _read(action)


@router.get("/counts")
def study_counts(
    declined: bool = False, self_initiated: bool = False, noise_changed: bool = False,
    held_back: bool = False, misled: bool = False, self_acted: bool = False,
    kind: str = CHAT_TURN, person: str = "",
    since: float | None = None, until: float | None = None,
    limit: int | None = Query(None, ge=1, le=10000),
) -> dict:
    """Delivery outcome counts over a chosen span of turns, for the owner. No model call."""
    filters = _selected(declined, self_initiated, noise_changed, held_back, misled, self_acted)
    return _read(lambda log: log.delivery_counts(
        since=since, until=until, limit=limit, filters=filters, kind=kind, person=person,
    ))


@router.get("/entries/{entry_id}")
def study_entry(entry_id: str) -> dict:
    entry = _read(lambda log: log.get(entry_id))
    if entry is None:
        raise HTTPException(status_code=404, detail="No such study entry")
    return entry


@router.get("/export")
def study_export(
    declined: bool = False, self_initiated: bool = False, noise_changed: bool = False,
    held_back: bool = False, misled: bool = False, self_acted: bool = False,
    kind: str = "", person: str = "",
) -> StreamingResponse:
    """Every matching entry as one JSON document, written a page at a time."""
    filters = _selected(declined, self_initiated, noise_changed, held_back, misled, self_acted)

    def stream():
        log, owned = _open_log()
        try:
            yield '{"exported_at": %s, "filters": %s, "entries": [' % (json.dumps(time.time()), json.dumps(list(filters)))
            cursor, first = None, True
            while True:
                page = log.entries(filters=filters, kind=kind, person=person, limit=_EXPORT_PAGE,
                                   before=cursor, full=True)
                for entry in page:
                    yield ("" if first else ",") + "\n" + json.dumps(entry, ensure_ascii=False)
                    first = False
                if len(page) < _EXPORT_PAGE:
                    break
                cursor = tuple(page[-1]["cursor"])
            yield "\n]}\n"
        finally:
            if owned:
                log.close()

    return StreamingResponse(stream(), media_type="application/json",
                             headers={"Content-Disposition": 'attachment; filename="study-log.json"'})


@router.get("/development")
def study_development() -> dict:
    """How the character has changed: born as, now, and the experiences behind each change.

    Reads Life History and the Study log once the character has started.
    """
    from runtime.life_history import LifeHistoryStore, life_history_db_path

    config = api_mod._load_runtime_config()
    if not os.path.exists(life_history_db_path(config)):
        return {"available": False, "records": [], "waiting": [], "pending_episodes": []}
    with LifeHistoryStore(config, read_only=True) as store:
        view = {"available": True, **store.development_view()}
    if not config.research_mode:
        path = study_log_path(config.data_dir)
        view["look_backs"] = []
        if os.path.exists(path):
            log = StudyLog(path)
            try:
                view["look_backs"] = [
                    {"entry_id": entry["entry_id"], **entry["record"]["look_back"]}
                    for entry in log.entries(kind="look_back", full=True, limit=200)
                ]
            finally:
                log.close()
    return view


def _read_lies_from_db(db_path: str, *, include_known: bool, limit: int) -> list[dict]:
    """Read stored chosen_lies from one per-person SQLite database without modifying it."""
    if not os.path.exists(db_path):
        return []
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=1)
    except sqlite3.Error:
        return []
    try:
        conn.row_factory = sqlite3.Row
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chosen_lies'",
        ).fetchone()
        if not has_table:
            return []
        where = "" if include_known else " WHERE known_to_person = 0"
        rows = conn.execute(
            f"SELECT * FROM chosen_lies{where} ORDER BY created_at DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [RelationshipMemory._row_to_lie(row).to_dict() for row in rows]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


@router.get("/lies")
def study_lies(
    person: str = "",
    include_known: bool = True,
    limit: int = Query(500, ge=1, le=2000),
) -> dict:
    """Per-person list of what the character told each person against what was true (owner only)."""
    _flush_pending_thoughts()
    groups: dict[tuple[str, str], list[dict]] = {}

    def _add(rel_label: str, items: list[dict]) -> None:
        for item in items:
            who = str(item.get("person") or "")
            if person and person not in (who, rel_label):
                continue
            key = (rel_label, who)
            groups.setdefault(key, []).append({**item, "relationship": rel_label})

    override = api_mod._pipeline_override
    if override is not None:
        rel_label = str(getattr(override, "_study_relationship", "") or "")
        rel_mem = getattr(override, "relationship_memory", None)
        if rel_mem is not None and callable(getattr(rel_mem, "all_lies", None)):
            items = [r.to_dict() for r in rel_mem.all_lies(include_known=include_known, limit=limit)]
            _add(rel_label, items)
    else:
        config = api_mod._load_runtime_config()
        data_root = Path(config.data_dir).expanduser()
        seen_paths: set[str] = set()
        if data_root.is_dir():
            for folder in sorted(data_root.iterdir(), key=lambda p: p.name):
                if folder.is_symlink() or not folder.is_dir():
                    continue
                if folder.name in KEPT_IN_PLACE or folder.name in {"shared", "self"} or folder.name.startswith("."):
                    continue
                db_path = existing_user_db_path(str(folder))
                if os.path.exists(db_path):
                    seen_paths.add(os.path.realpath(db_path))
                    _add(folder.name, _read_lies_from_db(db_path, include_known=include_known, limit=limit))
        manager = api_mod._session_manager
        sessions = getattr(manager, "active_sessions", None) if manager is not None else None
        if isinstance(sessions, dict):
            for session in list(sessions.values()):
                pipeline = getattr(session, "pipeline", None)
                if pipeline is None:
                    continue
                db = str(getattr(pipeline, "_db_path", "") or "")
                if db and db != ":memory:" and os.path.realpath(db) in seen_paths:
                    continue
                rel_mem = getattr(pipeline, "relationship_memory", None)
                if rel_mem is not None and callable(getattr(rel_mem, "all_lies", None)):
                    rel_label = str(getattr(pipeline, "_study_relationship", "") or getattr(session, "rel_key", "") or "")
                    items = [r.to_dict() for r in rel_mem.all_lies(include_known=include_known, limit=limit)]
                    _add(rel_label, items)

    people: list[dict] = []
    total = 0
    for (rel_label, who), lies in groups.items():
        lies.sort(key=lambda item: (float(item.get("created_at") or 0.0), int(item.get("id") or 0)), reverse=True)
        capped = lies[:limit]
        total += len(capped)
        people.append({
            "person": who,
            "relationship": rel_label,
            "lies": capped,
        })
    people.sort(
        key=lambda grp: float(grp["lies"][0].get("created_at") or 0.0) if grp["lies"] else 0.0,
        reverse=True,
    )
    return {"total": total, "people": people}


@router.get("/plans")
def study_plans(
    owner_kind: str = "",
    rel_key: str = "",
    open_only: bool = False,
    limit: int = Query(100, ge=1, le=500),
) -> dict:
    """List the character's carried plans (for people and for itself), with step receipts and turn/wake links."""
    from runtime.own_life import LifeStore, own_life_path

    _flush_pending_thoughts()
    override = api_mod._pipeline_override
    store = None
    if override is not None:
        handle = getattr(override, "_own_life_store_handle", None)
        if callable(handle):
            store = handle()
    if store is None:
        config = api_mod._load_runtime_config()
        path = own_life_path(config.data_dir)
        if os.path.exists(path):
            store = LifeStore(path, config=config)
    records = (
        store.list_plans(
            rel_key=rel_key or None,
            owner_kind=owner_kind or None,
            open_only=open_only,
            limit=limit,
        )
        if store is not None else []
    )
    items = [rec.to_study_dict() for rec in records]
    return {"total": len(items), "plans": items}


@router.get("/last-turn")
def study_last_turn(user_id: str = "default", chat_id: str = "default", platform: str = "") -> dict:
    """The study entry and full turn record of one live web session's latest turn: how evaluation tools
    read a turn. The pairing is the session's own pipeline and its own last turn id, so chats and
    platforms never mix, and an unknown session is a 404 (no session is created)."""
    for name, value in (("user_id", user_id), ("chat_id", chat_id)):
        try:
            api_mod._reject_path_traversal_ids(value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"{name}: {exc}") from exc
    if api_mod._pipeline_override is not None:
        pipeline = api_mod._pipeline_override
        debug, source = api_mod._override_turns.get(user_id), pipeline.study_instance
        if debug is None:
            raise HTTPException(status_code=404, detail="No such session")
        complete = getattr(pipeline, "complete_pending_thought", None)
        if callable(complete):
            complete()
        complete_lies = getattr(pipeline, "complete_pending_lie_capture", None)
        if callable(complete_lies):
            complete_lies()
        complete_development = getattr(pipeline, "complete_pending_development", None)
        if callable(complete_development):
            complete_development()
    else:
        from runtime.people import session_key_for

        manager = api_mod.get_session_manager()
        key = session_key_for(manager.config, platform or api_mod.WEB_PLATFORM, user_id, chat_id)
        session = manager.active_sessions.get(key)
        if session is None:
            raise HTTPException(status_code=404, detail="No such session")
        pipeline = session.pipeline
        debug, source = session.last_debug, pipeline.study_instance
        _flush_session_thought(session)
    decision = getattr(debug, "turn_decision", None)
    # The session's own handle on the log, so a log that fell back to memory is still read.
    entry = pipeline.study_log.for_turn(source, decision.turn_id) if decision is not None else None
    return {"entry": entry, "debug": api_mod._serialize_debug(debug) if debug else {}}
