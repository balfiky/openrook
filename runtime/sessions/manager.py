"""Session manager — routes messages to per-user sessions."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from dataclasses import asdict
import logging
import json
import os
from pathlib import Path
from core.clock import clock as time
from typing import Any, Callable, Sequence

from core.dual_process.generator import LLMBackend
from core.types import ImageAttachment, UnresolvedItem
from core.pipeline_features import PipelineFeatures
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.llm.diagnostics import diagnose_llm_error, record_llm_health
from runtime.people import (
    NotAnsweredError,
    OWNER_ONLY_PLATFORMS,
    OWNER_SESSION_CHAT,
    answered,
    is_owner_rel_key,
    owner_only_active,
    owner_rel_key,
    person_for,
    pin_console_owner_key,
    session_key_for,
)
from runtime.llm.lazy import LazyLLMBackend
from runtime.learning_intake import (
    LearningIntakeError,
    PendingLearningIntake,
    detect_learning_request,
    ingest_learning_from_message,
)
from runtime.sessions.live_chat import LiveChat
from runtime.sessions.persistence import load_conversation_history, load_engine_state, load_session_files
from runtime.sessions.user_session import UserSession

log = logging.getLogger(__name__)


def _append_learning_note(response: str, note: str) -> str:
    """Attach a runtime learning receipt without hiding the normal reply."""
    if not note:
        return response
    response = (response or "").rstrip()
    if not response:
        return note
    return f"{response}\n\n{note}"


def _looks_like_pending_learning_text(text: str) -> bool:
    stripped = (text or "").strip()
    if len(stripped) < 200:
        return False
    lower = stripped.lower()
    if lower.startswith(("learn", "study", "digest", "internalize", "absorb")):
        return False
    words = stripped.split()
    return len(words) >= 30


def _should_attempt_learning_intake(session: UserSession, text: str) -> bool:
    if session.pending_learning_intake is not None:
        return True
    try:
        return detect_learning_request(text) is not None
    except LearningIntakeError:
        return True


def _is_stale_session_error(exc: RuntimeError) -> bool:
    return " is shutting down" in str(exc)


class SessionManager:
    """Manages per-user sessions with backpressure and lifecycle support.

    Sessions are keyed by **session_key** (``platform:user_id:chat_id``)
    so that the same user in a DM and a group chat gets separate active
    sessions. Persistent relational storage (DBs) is keyed by
    **rel_key** (``platform:user_id``) — the accumulated relationship.
    Hot engine state snapshots are keyed by **session_key** so multiple
    chat contexts do not overwrite one another on shutdown.

    A per-user ``asyncio.Lock`` serializes pipeline access across sessions
    for the same user, preventing concurrent SQLite writes to the shared
    per-user database.

    Timer-driven inactivity timeout: each session gets a per-session idle
    timer (via ``loop.call_later``).  When it fires, the session is evicted
    automatically — *unless* in-flight or queued work is still active.
    """

    def __init__(
        self,
        config: RuntimeConfig,
        backend_factory: Callable[[], LLMBackend] | None = None,
        tool_executor_factory: Callable[[], Any] | None = None,
        proactive_callback: Callable[[str, str, str], Any] | None = None,
        features: PipelineFeatures | None = None,
    ) -> None:
        if not config.research_mode and (Path(config.data_dir) / "shared" / "agent_runtime.db").is_file():
            from runtime.research_store import ResearchStore

            if ResearchStore(config, initialize=False).get("run", "manifest") is not None:
                config.research_mode = True
        self.config = config
        self._features = features or PipelineFeatures()
        config._research_features = asdict(self._features)
        self._backend_factory = backend_factory
        self._tool_executor_factory = tool_executor_factory
        self._sessions: dict[str, UserSession] = {}
        self._idle_timers: dict[str, asyncio.TimerHandle] = {}
        self._user_locks: dict[str, asyncio.Lock] = {}
        self._live_chat = LiveChat()   # shared by every session: background learning gives way to anyone's message
        self._learning_lock = asyncio.Lock()
        self._lock = asyncio.Lock()
        self._accepting = True
        self._executor = ThreadPoolExecutor(
            max_workers=max(4, min(self.config.max_active_sessions + 1, 32)),
            thread_name_prefix="openrook-runtime",
        )
        self._executor_shutdown = False
        # Phase 8: proactive callback — async (session_key, user_id, message) -> None
        self._proactive_callback = proactive_callback
        self._agent = None
        self._life = None
        self._proactive_task = None
        if config.research_mode:
            from runtime.agent import AgentRuntime

            self._agent = AgentRuntime(config)
            self._agent._session_factory = self._create_session
            self._features = PipelineFeatures(**config._research_features)
        else:
            from runtime.own_life import OwnLife

            self._life = OwnLife(self)   # one mood and the character's own life (runtime/own_life.py)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def handle_message(
        self,
        platform: str,
        user_id: str,
        chat_id: str,
        text: str,
        *,
        images: Sequence[ImageAttachment] = (),
    ) -> str:
        """Route a message to the correct session and return the response.

        ``images`` came with the message, which may then be empty.

        Identity keys (per spec section 6.0):
          relationship: ``platform:user_id``           — persistent state
          session:      ``platform:user_id:chat_id``   — active session
        """
        if not self._accepting:
            raise RuntimeError("Runtime is shutting down — not accepting messages")

        if owner_only_active(self.config) and str(platform or "").strip().lower() == "console":
            if not owner_rel_key(self.config):
                pin_console_owner_key(self.config, user_id)

        if not answered(self.config, platform, user_id):
            raise NotAnsweredError(f"{platform}:{user_id}")

        rel_key, resolved_user_id = person_for(self.config, platform, user_id)
        session_key = session_key_for(self.config, platform, user_id, chat_id)

        if (
            self._life is not None
            and is_owner_rel_key(self.config, rel_key)
            and platform in (*OWNER_ONLY_PLATFORMS, "console")
        ):
            await self._run_blocking(self._life.record_owner_account, platform, user_id)

        for attempt in range(2):
            session = await self._get_or_create(session_key, rel_key, resolved_user_id)
            # Reset idle timer on acceptance (before processing starts)
            self._reset_idle_timer(session_key)
            try:
                try:
                    response = await self._send_with_task(session, session_key, text,
                                                          **({"images": images} if images else {}))
                except RuntimeError as exc:
                    if attempt == 0 and _is_stale_session_error(exc):
                        await self._discard_session_reference(session_key, session)
                        continue
                    raise
                return response
            finally:
                # Reset again on completion so the timeout counts from last activity
                self._reset_idle_timer(session_key)
        raise RuntimeError(f"Session {session_key} is shutting down")

    async def ensure_session(
        self,
        platform: str,
        user_id: str,
        chat_id: str,
    ) -> UserSession:
        """Return an existing session or create a clean one without sending a turn."""
        plat = str(platform or "").strip().lower()
        uid = str(user_id or "").strip()
        cid = str(chat_id or "").strip()
        if owner_only_active(self.config) and plat == "console" and not owner_rel_key(self.config):
            pin_console_owner_key(self.config, uid)
        is_offers_service = (plat, uid, cid) == ("web", "offers", "offers")
        if not is_offers_service and not answered(self.config, platform, user_id):
            raise NotAnsweredError(f"{platform}:{user_id}")
        rel_key, resolved_user_id = person_for(self.config, platform, user_id)
        session_key = session_key_for(self.config, platform, user_id, chat_id)
        session = await self._get_or_create(session_key, rel_key, resolved_user_id)
        self._reset_idle_timer(session_key)
        return session

    async def ensure_owner_session(self) -> UserSession:
        """Return or open the owner's single session ``<owner_key>:owner`` directly."""
        if not owner_only_active(self.config):
            raise NotAnsweredError("owner_only is not active")
        key = owner_rel_key(self.config)
        if not key or ":" not in key:
            raise NotAnsweredError("owner_key is not set")
        owner_uid = key.split(":", 1)[1]
        session_key = f"{key}:{OWNER_SESSION_CHAT}"
        session = await self._get_or_create(session_key, key, owner_uid)
        self._reset_idle_timer(session_key)
        return session

    def list_tool_capabilities(self) -> list[Any]:
        """Return registered tool capabilities without creating a person or session."""
        for session in self._sessions.values():
            executor = getattr(session.pipeline, "tool_executor", None)
            if executor is not None:
                return list(executor.registry.list_tools())
        if self._tool_executor_factory is None:
            return []
        executor = self._tool_executor_factory()
        if executor is None:
            return []
        try:
            return list(executor.registry.list_tools())
        finally:
            for resource in getattr(executor, "owned_resources", ()) or ():
                close = getattr(resource, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        log.exception("Failed to close temporary tool executor resource")

    async def _run_blocking(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Run synchronous runtime work on the manager-owned executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            partial(fn, *args, **kwargs),
        )

    async def _send_with_task(
        self,
        session: UserSession,
        session_key: str,
        text: str,
        *,
        images: Sequence[ImageAttachment] = (),
    ) -> str:
        # Running the turn in its own task avoids a rare top-level await
        # stall around worker-thread execution in some runtime contexts.
        send_task = asyncio.create_task(
            session.send(text, **({"images": images} if images else {})),
            name=f"session-send-{session_key}",
        )
        try:
            return await send_task
        except asyncio.CancelledError:
            # Outer cancellation interrupts the await but leaves the task
            # running; cancel it and wait for it to unwind before re-raising.
            send_task.cancel()
            with suppress(asyncio.CancelledError):
                await send_task
            raise

    async def _maybe_run_learning_intake(
        self,
        session: UserSession,
        user_id: str,
        text: str,
    ) -> str:
        """Persist explicit "learn from this" requests into Life History."""
        # Kept for old internal callers, but it is no longer a pre-decision
        # conversation route. Even those callers need the exact current grant.
        from core.grants import execution_denial, execution_metadata
        if not execution_metadata() or execution_denial("learning.intake"):
            return ""
        frozen = getattr(getattr(session, "last_debug", None), "turn_decision", None)
        if frozen is None or not any(
            item.granted and item.component.kind == "task" and item.component.description.strip() == text.strip()
            for item in frozen.components
        ):
            return ""
        pending_inline = False
        if session.pending_learning_intake is not None:
            pending = session.pending_learning_intake
            if pending.expired(session.turn_index):
                session.pending_learning_intake = None
            elif _looks_like_pending_learning_text(text):
                pending_inline = True
            else:
                session.pending_learning_intake = None
        try:
            async with self._learning_lock:
                kwargs: dict[str, Any] = {"actor": user_id}
                if pending_inline:
                    kwargs["pending_inline_text"] = True
                result = await self._run_blocking(
                    ingest_learning_from_message,
                    self.config,
                    text,
                    **kwargs,
                )
        except LearningIntakeError as exc:
            if "URL or a longer pasted text" in str(exc):
                session.pending_learning_intake = PendingLearningIntake(
                    created_turn_index=session.turn_index,
                    expires_after_turns=max(1, int(self.config.pending_intake_ttl_turns)),
                )
            return f"Learning intake failed: {exc}"
        except Exception:
            log.exception("Learning intake failed")
            return "Learning intake failed: unexpected runtime error."
        if result is None:
            return ""
        session.pending_learning_intake = None
        return result.confirmation_text()

    def _observe_learning_component(self, session, text):
        from core.willingness import RequestComponent

        pending = session.pending_learning_intake
        if pending is not None and pending.expired(session.turn_index):
            session.pending_learning_intake = pending = None
        inline = pending is not None and _looks_like_pending_learning_text(text)
        try:
            explicit = detect_learning_request(text) is not None
        except LearningIntakeError:
            explicit = True
        if not explicit and not inline:
            return None
        return (RequestComponent("learning", text, user_value=0.6,
                                 effort=min(0.8, 0.12 + len(text) / 1600),
                                 evidence_refs=("learning:pending" if inline else "learning:explicit",)),)

    def _execute_learning_component(self, component, user_id, backend, *, session=None):
        """Execute explicit learning only inside the pipeline's committed grant."""
        if not {"learning:explicit", "learning:pending"}.intersection(component.evidence_refs):
            return None
        from core.grants import execution_denial, execution_metadata
        from core.inference import generate
        from core.inference_errors import ResearchBudgetExceeded, ResearchStudyLimit
        from core.types import ToolResult
        denial = execution_denial("learning.intake") if execution_metadata() else "No committed component execution scope"
        if denial:
            return ToolResult("learning.intake", False, "", error=denial)

        class IntakeBackend:
            def generate(self, system, user):
                return generate(backend, "learning_intake", system, user, optional=True)

        try:
            kwargs = {"pending_inline_text": True} if "learning:pending" in component.evidence_refs else {}
            result = ingest_learning_from_message(self.config, component.description, actor=user_id,
                                                  llm_client_factory=lambda config: IntakeBackend(), **kwargs)
        except (ResearchBudgetExceeded, ResearchStudyLimit):
            raise
        except LearningIntakeError as error:
            if session is not None and "URL or a longer pasted text" in str(error):
                session.pending_learning_intake = PendingLearningIntake(
                    created_turn_index=session.turn_index,
                    expires_after_turns=max(1, int(self.config.pending_intake_ttl_turns)),
                )
            return ToolResult("learning.intake", False, "", error=str(error))
        except Exception as error:
            return ToolResult("learning.intake", False, "", error=type(error).__name__)
        if result is None:
            return None
        if session is not None:
            session.pending_learning_intake = None
        return ToolResult("learning.intake", True, json.dumps(asdict(result), ensure_ascii=False),
                          metadata={"experience_id": result.experience_id})

    @property
    def accepting_messages(self) -> bool:
        return self._accepting

    @property
    def active_sessions(self) -> dict[str, UserSession]:
        """Read-only view of active sessions (for debug / inspection)."""
        return dict(self._sessions)

    # ------------------------------------------------------------------
    # Idle timers (per-session, timer-driven)
    # ------------------------------------------------------------------

    def _start_idle_timer(self, session_key: str) -> None:
        """Schedule an idle-timeout eviction for *session_key*."""
        self._cancel_idle_timer(session_key)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no event loop — unit-test edge case
        handle = loop.call_later(
            self.config.session_timeout_seconds,
            lambda sk=session_key: asyncio.ensure_future(self._timeout_evict(sk)),
        )
        self._idle_timers[session_key] = handle

    def _cancel_idle_timer(self, session_key: str) -> None:
        handle = self._idle_timers.pop(session_key, None)
        if handle is not None:
            handle.cancel()

    def _reset_idle_timer(self, session_key: str) -> None:
        """Cancel and restart the idle timer for *session_key*."""
        if session_key in self._sessions:
            self._start_idle_timer(session_key)

    def _cancel_all_idle_timers(self) -> None:
        for handle in self._idle_timers.values():
            handle.cancel()
        self._idle_timers.clear()

    @staticmethod
    def _session_has_active_work(session: UserSession) -> bool:
        """Return whether a session currently has in-flight work.

        Prefer the explicit active-work counter added on UserSession.
        Fall back to ``_processing`` for tests that use light mocks.
        """
        descriptor = getattr(type(session), "has_active_work", None)
        if isinstance(descriptor, property):
            return bool(session.has_active_work)
        return bool(getattr(session, "_processing", False))

    @staticmethod
    def _mark_session_work_started(session: UserSession) -> None:
        """Mark a unit of session work as active.

        Uses the real UserSession helpers when available, but still works
        with mock sessions used in focused unit tests.
        """
        marker = getattr(type(session), "mark_work_started", None)
        if callable(marker):
            session.mark_work_started()
        else:
            session._processing = True

    @staticmethod
    def _mark_session_work_finished(session: UserSession) -> None:
        """Mark a unit of session work as finished."""
        marker = getattr(type(session), "mark_work_finished", None)
        if callable(marker):
            session.mark_work_finished()
        else:
            session._processing = False

    async def _timeout_evict(self, session_key: str) -> None:
        """Called by the idle timer — evict the session if truly idle.

        Does NOT evict if:
        - session has queued messages
        - session is currently processing a message
        Instead reschedules the timer.
        """
        async with self._lock:
            session = self._sessions.get(session_key)
        if session is None:
            return
        # Guard: don't evict while work is in-flight or queued
        if not session._queue.empty() or self._session_has_active_work(session):
            log.debug(
                "Timeout for %s but work active — rescheduling", session_key,
            )
            self._start_idle_timer(session_key)
            return
        log.info("Inactivity timeout for %s", session_key)
        await self._digest_idle(session)
        await self.evict_session(session_key, end_conversation=False)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    async def _get_or_create(
        self,
        session_key: str,
        rel_key: str,
        user_id: str,
    ) -> UserSession:
        """Return existing session or create a new one.

        Enforces max_active_sessions — raises RuntimeError at capacity.
        """
        async with self._lock:
            existing = self._sessions.get(session_key)
            if existing is not None:
                if not getattr(existing, "_stopped", False):
                    return existing
                self._sessions.pop(session_key, None)
                self._cancel_idle_timer(session_key)

            if len(self._sessions) >= self.config.max_active_sessions:
                raise RuntimeError(
                    f"Active session limit reached ({self.config.max_active_sessions})"
                )

            session = self._create_session(session_key, rel_key, user_id)
            session.start()
            self._sessions[session_key] = session
            self._start_idle_timer(session_key)
            log.info("Session created: %s", session_key)
            return session

    async def _discard_session_reference(
        self,
        session_key: str,
        session: UserSession,
    ) -> None:
        """Forget a stale closing session so the next attempt rebuilds it."""
        async with self._lock:
            if self._sessions.get(session_key) is session:
                self._sessions.pop(session_key, None)
                self._cancel_idle_timer(session_key)

    def _get_or_create_user_lock(self, rel_key: str) -> asyncio.Lock:
        """Return the per-user lock, creating one if needed."""
        if rel_key not in self._user_locks:
            self._user_locks[rel_key] = asyncio.Lock()
        return self._user_locks[rel_key]

    def _create_session(
        self,
        session_key: str,
        rel_key: str,
        user_id: str,
    ) -> UserSession:
        """Build a UserSession with pipeline, restoring session state if available."""
        if self._agent is not None:
            return self._agent.recorded("session_create", {"session_key": session_key, "rel_key": rel_key, "user_id": user_id},
                                       lambda: self._build_session(session_key, rel_key, user_id))
        return self._build_session(session_key, rel_key, user_id)

    def _build_session(self, session_key: str, rel_key: str, user_id: str) -> UserSession:
        data_dir = self.config.user_data_dir(rel_key)
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.config.shared_db_path), exist_ok=True)

        if self._agent is None:
            self._run_wall_clock_decay()

        # Inspection routes create sessions too; only inference needs a model.
        backend = LazyLLMBackend(self._create_backend) if self._backend_factory else None
        tool_executor = (
            self._tool_executor_factory()
            if self._tool_executor_factory is not None
            else None
        )

        pipeline = CognitivePipeline(
            llm_backend=backend,
            llm_backend_fast=backend,
            db_path=self.config.user_db_path(rel_key),
            self_db_path=self.config.shared_db_path,
            tool_executor=tool_executor,
            autonomy_level=self.config.autonomy_level,
            coherence_min_score=self.config.coherence_min_score,
            coherence_max_regenerations=self.config.coherence_max_regenerations,
            life_history_provider=self._life_history_context_provider,
            life_history_snapshot_provider=self._life_history_snapshot_provider,
            skill_provider=self._skill_context_provider,
            runtime_config=self.config,
            features=self._features,
        )
        # Channels hand the reply over first; the turn's optional development work follows at a
        # quiet moment (pipeline/pending_thought.py::schedule_session_thought), with its own backend
        # so its calls never share one with a turn that runs meanwhile.
        pipeline.development_after_reply = not self.config.research_mode
        if pipeline.development_after_reply and self._backend_factory:
            pipeline._after_reply_backend = LazyLLMBackend(self._create_backend)

        # Restore per-session engine state from disk if present. Fall back to the
        # legacy per-user path so older runtime state still restores once. A damaged
        # file (after a crash) is set aside and the session opens from defaults; a
        # damaged state file takes its transcript aside with it (Round H2). Research
        # mode reads these files as before Round H2: a damaged state file raises.
        state_path = self.config.session_state_path(session_key)
        history_path = self.config.session_history_path(session_key)
        legacy_state_path = self.config.user_state_path(rel_key)
        if self.config.research_mode:
            saved = load_engine_state(state_path)
            if saved is None:
                saved = load_engine_state(legacy_state_path)
            history = load_conversation_history(history_path, undecodable_is_damage=False)
        else:
            saved, history = load_session_files(state_path, history_path, legacy_state_path)
        if saved is not None and self._agent is None:
            pipeline.restore_state(
                saved["modulator_snapshot"],
                saved_at=saved.get("saved_at"),
                unresolved_items=[
                    UnresolvedItem.from_dict(item)
                    for item in saved.get("unresolved_items", [])
                ],
            )
            log.info("Restored state for %s (saved_at=%.0f)", session_key,
                     saved.get("saved_at", 0))

        if history:
            pipeline.restore_conversation_history(history)
            log.info("Restored %d hot transcript item(s) for %s", len(history), session_key)

        session = UserSession(
            rel_key=rel_key,
            user_id=user_id,
            pipeline=pipeline,
            state_path=state_path,
            history_path=history_path,
            max_queue=self.config.max_queue_per_user,
            executor=self._executor,
            session_key=session_key,
            user_lock=self._get_or_create_user_lock(rel_key),
            live_chat=self._live_chat,
        )
        if not self.config.research_mode:
            pipeline._component_observer = partial(self._observe_learning_component, session)
            pipeline._component_executor = partial(self._execute_learning_component, session=session)
        if saved is not None:
            session.restore_session_extra_state(saved)
        if self._agent is not None:
            self._agent.attach(pipeline, session_key, rel_key, user_id)
        if self._life is not None:
            self._life.attach(pipeline, session_key, rel_key, user_id)
        return session

    def _create_backend(self) -> LLMBackend:
        backend = self._backend_factory()
        return self._agent.backend(backend) if self._agent is not None else backend

    def _run_wall_clock_decay(self) -> None:
        """Apply elapsed-time decay once per session start; rate-limited to >=1 day."""
        from runtime.life_history import LifeHistoryStore, life_history_db_path

        if not os.path.exists(life_history_db_path(self.config)):
            return
        try:
            with LifeHistoryStore(self.config) as store:
                outcome = store.wall_clock_decay(
                    min_elapsed_days=float(
                        getattr(self.config, "metabolism_min_elapsed_days", 1.0)
                    ),
                )
            if outcome.get("decayed"):
                log.info(
                    "Life-history decay applied: elapsed=%.2f days, result=%s",
                    outcome.get("elapsed_days", 0.0),
                    outcome.get("result", {}),
                )
        except Exception:
            log.exception("Wall-clock decay failed; continuing without decay")

    def _life_history_context_provider(self, query_text: str = "") -> dict[str, Any]:
        """Load shared identity-level life context for prompt generation."""
        from runtime.life_history import LifeHistoryStore
        try:
            with LifeHistoryStore(self.config) as store:
                context = store.prompt_context()
                query = str(query_text or "").strip()
                if not query:
                    return context
                relevant = store.retrieve_relevant(query, limit=5)
                context["beliefs"] = relevant.get("beliefs", context.get("beliefs", []))
                context["recent_evolution"] = relevant.get(
                    "recent_evolution",
                    context.get("recent_evolution", []),
                )
                context["self_traits"] = relevant.get("self_traits", [])
                context["relevance_query"] = query
                return context
        except Exception:
            log.exception("Failed to load life history context")
            return {}

    def _life_history_snapshot_provider(self) -> dict[str, Any]:
        """Load identity facts for frozen-decision generation and review."""
        from runtime.life_history import LifeHistoryStore, life_history_db_path

        if not os.path.exists(life_history_db_path(self.config)):
            return {}
        try:
            with LifeHistoryStore(self.config) as store:
                return {
                    "evolution_events": store.list_evolution(limit=10),
                    "beliefs": store.list_beliefs(limit=10),
                    "drives": store.list_drives(),
                    "experiences": store.list_experiences(limit=5),
                    "counts": store.overview().get("counts", {}),
                }
        except Exception:
            log.exception("Failed to load life history snapshot")
            return {"error": "Saved identity records are unavailable"}

    def _skill_context_provider(
        self,
        *,
        context_hint: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Load enabled imported skill guidance for prompt generation.

        When ``context_hint`` is provided (user_message / tool_name /
        response_strategy), skills with non-empty ``applies_when`` filter
        themselves out unless their trigger tokens overlap the hint.
        """
        from runtime.skills import enabled_skill_context

        try:
            return enabled_skill_context(self.config, context_hint=context_hint)
        except Exception:
            log.exception("Failed to load enabled skill context")
            return {}

    async def _digest_idle(self, session: UserSession | None) -> None:
        """Digest what an idle conversation has not yet had digested; its transcript stays restorable."""
        if session is None:
            return
        try:
            await session.digest_idle()
        except Exception:
            log.exception("Idle digestion failed for %s", session.session_key)

    async def evict_session(self, session_key: str, *, end_conversation: bool = True) -> None:
        """Evict a session: cancel timer, drain, save state, close pipeline."""
        self._cancel_idle_timer(session_key)
        async with self._lock:
            session = self._sessions.pop(session_key, None)
        if session is None:
            return
        log.info("Evicting session: %s", session_key)
        await session.drain_and_close(end_conversation=end_conversation)

    async def evict_idle(self) -> list[str]:
        """Evict sessions that have been idle longer than the timeout.

        Returns the list of evicted session keys.
        Note: with timer-driven eviction this is a fallback / manual sweep.
        """
        now = time.time()
        timeout = self.config.session_timeout_seconds
        to_evict: list[str] = []

        async with self._lock:
            for session_key, session in self._sessions.items():
                if now - session.last_activity > timeout:
                    to_evict.append(session_key)

        for session_key in to_evict:
            await self._digest_idle(self._sessions.get(session_key))
            await self.evict_session(session_key, end_conversation=False)

        return to_evict

    async def shutdown(self) -> None:
        """Gracefully shut down: stop intake → cancel timers → drain all sessions."""
        # 1. Stop accepting new messages
        self._accepting = False
        if self._proactive_task is not None and self._proactive_task is not asyncio.current_task():
            self._proactive_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._proactive_task

        # 2. Cancel all idle timers (we're evicting everything now)
        self._cancel_all_idle_timers()

        # 3. Drain and close every active session
        async with self._lock:
            keys = list(self._sessions.keys())

        log.info("Shutting down %d active session(s)", len(keys))
        for session_key in keys:
            await self.evict_session(session_key, end_conversation=False)
        if self._agent is not None:
            await self._run_blocking(self._agent.close)
        if self._life is not None:
            await self._life.close()
        if not self._executor_shutdown:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor_shutdown = True

    # ------------------------------------------------------------------
    # Proactive behavior loop (Phase 8)
    # ------------------------------------------------------------------

    async def run_proactive_loop(self) -> None:
        """Periodically evaluate proactive triggers for all idle sessions.

        Bounded: runs at config.proactive_check_interval, respects per-session
        limits (density_reference, recovery_seconds, idle_threshold). Does not bypass the
        cognitive pipeline — responses are generated through OpenRook.
        """
        current = asyncio.current_task()
        if self._proactive_task is not None and self._proactive_task is not current and not self._proactive_task.done():
            return
        self._proactive_task = current
        interval = self.config.proactive_check_interval
        if self._agent is not None:
            try:
                await self._proactive_sweep()
            except Exception as exc:
                self._log_background_error(exc)

        while self._accepting:
            await asyncio.sleep(interval)
            if not self._accepting:
                break
            try:
                await self._proactive_sweep()
            except Exception as exc:
                self._log_background_error(exc)

    def _log_background_error(self, exc: Exception) -> None:
        diagnosis = diagnose_llm_error(exc, self.config)
        if diagnosis:
            record_llm_health(self.config, diagnosis)
            log.warning("Background activation unavailable: %s %s", diagnosis["message"], diagnosis["action"])
        else:
            log.exception("Background activation failed; retrying at the next interval")

    def start_background(self) -> None:
        if self._life is not None:
            self._life.start()   # the normal app: its own life, at the owner's wake interval
            return
        if self.config.proactive_enabled and (self._proactive_task is None or self._proactive_task.done()):
            self._proactive_task = asyncio.create_task(self.run_proactive_loop(), name="openrook-agent-background")

    async def _proactive_sweep(self) -> None:
        """Check all active sessions for proactive opportunities."""
        if self._agent is not None:
            deliveries = await self._run_blocking(self._agent.tick)
            for delivery in deliveries:
                if self._proactive_callback is not None and delivery["session_key"]:
                    delivery["status"] = "sending"
                    self._agent.store.put("delivery", delivery["id"], delivery)
                    self._agent.store.observe("delivery_started", delivery)
                    try:
                        user_id = delivery["session_key"].split(":", 2)[1]
                        result = self._proactive_callback(delivery["session_key"], user_id, delivery["message"])
                        if asyncio.iscoroutine(result):
                            await result
                        delivery["status"] = "delivered"
                    except Exception as error:
                        delivery.update(status="unknown", error=str(error))
                    self._agent.store.put("delivery", delivery["id"], delivery)
                    self._agent.store.observe("delivery_completed", delivery)
            return
        if self._life is not None:
            try:
                await self._life.wake()   # what it does, if anything, is its own decision
            except Exception as exc:
                self._log_background_error(exc)
            return
