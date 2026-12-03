"""Deferred private-thought state and post-reply completion scheduling.

In ordinary chat turns, the reply is returned to the person before the
private thought's model call starts. The evidence snapshot is taken before
generation (so the thought never sees the reply), held on the pipeline as a
:class:`PendingThought`, and completed right after the reply goes out — or
synchronously before the next turn, session end, idle digestion, own-life
activity, or close if it has not run yet.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
from typing import Any

log = logging.getLogger(__name__)

_pending_tasks: set[asyncio.Task] = set()


@dataclass
class PendingThought:
    """Pre-reply snapshot awaiting deferred private-thought generation."""

    entry_id: str
    turn_id: str
    evidence: dict[str, Any]
    turn_record: dict[str, Any] | None = None
    debug: Any = None
    discarded: bool = False


@dataclass
class PendingLieCapture:
    """Post-reply snapshot awaiting deferred lie-capture extraction."""

    entry_id: str
    turn_id: str
    user_id: str
    evidence: dict[str, Any]
    turn_record: dict[str, Any] | None = None
    debug: Any = None
    discarded: bool = False

    @property
    def key(self) -> str:
        return self.entry_id or f"turn:{self.turn_id}"


def session_has_active_work(session: Any) -> bool:
    """Return whether a session currently has active work (uses UserSession.has_active_work)."""
    descriptor = getattr(type(session), "has_active_work", None)
    if isinstance(descriptor, property):
        return bool(session.has_active_work)
    return bool(getattr(session, "_processing", False))


def mark_session_work_started(session: Any) -> None:
    """Mark a session as carrying active work for idle-timeout and wake-loop checks."""
    marker = getattr(type(session), "mark_work_started", None)
    if callable(marker):
        session.mark_work_started()
    else:
        session._processing = True


def mark_session_work_finished(session: Any) -> None:
    """Release a session active-work mark."""
    marker = getattr(type(session), "mark_work_finished", None)
    if callable(marker):
        session.mark_work_finished()
    else:
        session._processing = False


def _track_task(task: asyncio.Task) -> asyncio.Task:
    _pending_tasks.add(task)

    def _done(done_task: asyncio.Task) -> None:
        _pending_tasks.discard(done_task)
        if done_task.cancelled():
            return
        exc = done_task.exception()
        if exc is not None:
            log.error("Deferred private-thought task failed: %s", exc, exc_info=exc)

    task.add_done_callback(_done)
    return task


async def schedule_session_thought(manager: Any, session_key: str) -> None:
    """Schedule deferred post-reply work (private thought and lie capture) for one active session.

    Returns immediately after spawning the task so the HTTP/WS/channel
    caller never waits on optional post-reply model calls.
    """
    if manager is None or not session_key:
        return
    sessions = getattr(manager, "active_sessions", None)
    if not isinstance(sessions, dict):
        return
    session = sessions.get(session_key)
    if session is None or getattr(session, "_stopped", False):
        return
    pipeline = getattr(session, "pipeline", None)
    getter = getattr(pipeline, "pending_thought_entry", None)
    entry_id = getter() if callable(getter) else ""
    if not isinstance(entry_id, str):
        entry_id = ""
    lie_getter = getattr(pipeline, "pending_lie_capture_entry", None)
    lie_key = lie_getter() if callable(lie_getter) else ""
    if not isinstance(lie_key, str):
        lie_key = ""
    if not entry_id and not lie_key:
        return

    async def _complete() -> None:
        await asyncio.sleep(0)
        if getattr(session, "_stopped", False):
            return
        need_thought = bool(entry_id and session.pipeline.pending_thought_entry() == entry_id)
        need_lies = bool(lie_key and session.pipeline.pending_lie_capture_entry() == lie_key)
        if not need_thought and not need_lies:
            return
        mark_session_work_started(session)
        try:
            if not getattr(session, "_stopped", False) and entry_id and session.pipeline.pending_thought_entry() == entry_id:
                await session._run_blocking(
                    session.pipeline.complete_pending_thought,
                    entry_id=entry_id,
                )
            if not getattr(session, "_stopped", False) and lie_key and session.pipeline.pending_lie_capture_entry() == lie_key:
                await session._run_blocking(
                    session.pipeline.complete_pending_lie_capture,
                    entry_id=lie_key,
                )
        finally:
            mark_session_work_finished(session)

    _track_task(asyncio.get_running_loop().create_task(_complete(), name=f"private-thought:{session_key}"))


async def schedule_pipeline_thought(pipeline: Any) -> None:
    """Schedule deferred post-reply work (private thought and lie capture) for a standalone pipeline."""
    if pipeline is None:
        return
    getter = getattr(pipeline, "pending_thought_entry", None)
    entry_id = getter() if callable(getter) else ""
    if not isinstance(entry_id, str):
        entry_id = ""
    lie_getter = getattr(pipeline, "pending_lie_capture_entry", None)
    lie_key = lie_getter() if callable(lie_getter) else ""
    if not isinstance(lie_key, str):
        lie_key = ""
    if not entry_id and not lie_key:
        return

    async def _complete() -> None:
        await asyncio.sleep(0)
        if entry_id and pipeline.pending_thought_entry() == entry_id:
            await asyncio.to_thread(pipeline.complete_pending_thought, entry_id=entry_id)
        if lie_key and pipeline.pending_lie_capture_entry() == lie_key:
            await asyncio.to_thread(pipeline.complete_pending_lie_capture, entry_id=lie_key)

    _track_task(asyncio.get_running_loop().create_task(_complete(), name="private-thought:pipeline"))


async def drain_pending_thoughts(timeout: float = 10.0) -> None:
    """Wait for any scheduled private-thought background tasks during shutdown."""
    tasks = [task for task in list(_pending_tasks) if not task.done()]
    if not tasks:
        return
    try:
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=timeout)
    except asyncio.TimeoutError:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
