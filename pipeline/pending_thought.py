"""Deferred private-thought state and post-reply completion scheduling.

In ordinary chat turns, the reply is returned to the person before the
private thought's model call starts. The evidence snapshot is taken before
generation (so the thought never sees the reply), held on the pipeline as a
:class:`PendingThought`, and completed right after the reply goes out — or
synchronously before the next turn, session end, idle digestion, own-life
activity, or close if it has not run yet.

In a session the turn's optional development work (:class:`PendingDevelopment`)
waits for a quiet moment instead: nobody is waiting for a reply, and no thought
or lie capture is still owed. Its model call is made without the person's lock
and gives way to the next message, whoever sends it: the request is broken off,
the turn goes on with the self as it stands, and the work is taken up again at the
next quiet moment, with the turns held by then. What it found is applied under the
lock. Session end, idle digestion, own-life activity, offers and study reads still
complete it first and are not stopped by a message; close and a memory wipe drop
what has not started.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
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


# The development step a unit of post-reply work takes (``PendingDevelopment.step``), chosen when it
# runs: the waiting episode, its own description, or one experience of the backlog; 0 is none.
DEVELOP_EPISODE, DEVELOP_DESCRIPTION, DEVELOP_BACKLOG = 1, 2, 3

# Where a unit stands: waiting for a quiet moment, its model calls under way, or its calls made
# and its result waiting to be applied under the person's lock.
QUEUED, WORKING, WORKED = "queued", "working", "worked"


@dataclass
class PendingDevelopment:
    """The optional model work of one turn, done after its reply is handed over.

    What the turn left for it: its unused optional calls (``calls_left``), whether it
    recorded a turn for development (``develop``), whether ended sessions waited for
    digestion (``sessions``), and whether skills were in the prompt (``skills``). Which
    development step it takes (``step``) is chosen when it runs, from what is owed then.
    One that gave way to a message (``again``) goes on later with the steps it has not
    finished. Nothing here changes what was decided or said.
    """

    entry_id: str
    turn_id: str
    user_id: str
    develop: bool
    sessions: bool
    skills: bool
    calls_left: int
    turn: Any = None
    step: int = 0
    state: str = QUEUED
    calls: list = field(default_factory=list)
    recorded: int = 0           # how many of ``calls`` the turn's record already holds
    settle: Any = None          # what the work found for the session's own state, applied under the lock
    again: bool = False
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


def _pending_key(pipeline: Any, name: str) -> str:
    getter = getattr(pipeline, name, None)
    key = getter() if callable(getter) else ""
    return key if isinstance(key, str) else ""


async def _finish_owed_thoughts(manager: Any) -> bool:
    """Finish the private thought and the lie capture any open conversation still owes.

    The next message of that conversation waits for them, so learning must not run beside them.
    Returns whether there was one.
    """
    owed = [session for session in list(manager.active_sessions.values())
            if not getattr(session, "_stopped", False)
            and (getattr(session.pipeline, "has_pending_thought", False)
                 or getattr(session.pipeline, "has_pending_lie_capture", False))]
    for session in owed:
        mark_session_work_started(session)
        try:
            await session._run_blocking(session.pipeline.complete_pending_thought)
            await session._run_blocking(session.pipeline.complete_pending_lie_capture)
        finally:
            mark_session_work_finished(session)
    return bool(owed)


async def _complete_session_development(manager: Any, session: Any) -> None:
    """The post-reply development a session owes, at a quiet moment.

    It starts only while nobody is waiting for a reply (``runtime/sessions/live_chat.py``), nothing
    holds the person's lock and no conversation still owes a private thought or a lie capture. Its
    model calls are made without the person's lock and give way to the next message; what it was
    digesting then waits, whole, for the next quiet moment. What it found is applied under the lock,
    and the session saved. Units run one at a time, in the order of their turns.
    """
    pipeline, live, lock = session.pipeline, session.live_chat, session._user_lock or asyncio.Lock()
    while not getattr(session, "_stopped", False) and getattr(pipeline, "has_pending_development", False):
        if not live.quiet:
            await live.until_quiet()
            continue
        if lock.locked():
            async with lock:        # something else of this person is in progress: wait for it to end
                pass
            continue
        if await _finish_owed_thoughts(manager):
            continue                # that took a while: look again
        mark_session_work_started(session)
        try:
            with live.learning() as preemption:
                worked = await session._run_blocking(pipeline.work_pending_development, preemption)
            if getattr(session, "_stopped", False):
                return
            async with lock:
                if getattr(session, "_stopped", False):
                    return
                applied = await session._run_blocking(pipeline.apply_pending_development)
                if applied:
                    await session._run_blocking(session._save_hot_state)
        finally:
            mark_session_work_finished(session)
        if not worked and not applied:
            return      # whatever is owed is in another caller's hands


async def schedule_session_thought(manager: Any, session_key: str) -> None:
    """Schedule deferred post-reply work for one active session.

    That is the private thought, lie capture and the turn's optional development work
    (``CognitivePipeline.complete_pending_development``). Returns immediately after
    spawning the task so the HTTP/WS/channel caller never waits on optional post-reply
    model calls.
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
    development_key = _pending_key(pipeline, "pending_development_entry")
    if not entry_id and not lie_key and not development_key:
        return

    async def _complete() -> None:
        await asyncio.sleep(0)
        if getattr(session, "_stopped", False):
            return
        need_thought = bool(entry_id and session.pipeline.pending_thought_entry() == entry_id)
        need_lies = bool(lie_key and session.pipeline.pending_lie_capture_entry() == lie_key)
        need_development = bool(development_key
                                and getattr(session.pipeline, "has_pending_development", False))
        if not need_thought and not need_lies and not need_development:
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
        if need_development:
            await _complete_session_development(manager, session)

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
    development_key = _pending_key(pipeline, "pending_development_entry")
    if not entry_id and not lie_key and not development_key:
        return

    async def _complete() -> None:
        await asyncio.sleep(0)
        if entry_id and pipeline.pending_thought_entry() == entry_id:
            await asyncio.to_thread(pipeline.complete_pending_thought, entry_id=entry_id)
        if lie_key and pipeline.pending_lie_capture_entry() == lie_key:
            await asyncio.to_thread(pipeline.complete_pending_lie_capture, entry_id=lie_key)
        if development_key and getattr(pipeline, "has_pending_development", False):
            await asyncio.to_thread(pipeline.complete_pending_development)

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
