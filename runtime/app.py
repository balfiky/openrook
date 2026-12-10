"""OpenRookApp — top-level runtime orchestrator."""

from __future__ import annotations

import asyncio
import logging
import signal

from runtime.config import RuntimeConfig
from runtime.channels.console import ConsoleChannel
from runtime.debug.api import create_debug_app
from runtime.llm.backend import create_llm_backend
from runtime.security import public_bind_requires_auth
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor

log = logging.getLogger(__name__)


class OpenRookApp:
    """Lifecycle manager for the OpenRook Runtime.

    Wires together the session manager, LLM backend, channels, and debug API.
    Handles graceful shutdown on SIGINT / SIGTERM.

    Channel startup is config-driven:
      - ``console_enabled=True``  → interactive stdin/stdout loop
      - ``telegram_token`` set    → Telegram long-polling (background task)
      - Both disabled             → debug API only (blocks on shutdown event)
    """

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()
        self.session_manager = SessionManager(
            config=self.config,
            backend_factory=lambda: create_llm_backend(self.config),
            tool_executor_factory=lambda: create_tool_executor(self.config),
            proactive_callback=self._deliver_proactive,
        )
        self._shutdown_event = asyncio.Event()
        self._console: ConsoleChannel | None = None
        self._telegram = None  # TelegramChannel | None
        self._debug_server = None  # uvicorn.Server | None
        life = getattr(self.session_manager, "_life", None)
        if life is not None:
            # The character's own messages reach a person only on a channel that is running.
            # The CLI-only app never serves the web inbox.
            from runtime.own_life import Channel

            life.web_inbox_enabled = False
            life.senders["console"] = Channel(self._send_console, lambda: self._console is not None)
            life.senders["telegram"] = Channel(self._send_telegram, lambda: self._telegram is not None)

    async def run(self) -> None:
        """Start channels and block until shutdown."""
        loop = asyncio.get_running_loop()

        # Install signal handlers (Unix only — ignored on Windows)
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._signal_shutdown)
            except NotImplementedError:
                pass

        # Start debug API server
        debug_task = asyncio.create_task(self._start_debug_server())

        # Start Telegram channel if token is configured
        telegram_task: asyncio.Task | None = None
        if self.config.telegram_token:
            from runtime.channels.telegram import is_telegram_token_pollable

            if not is_telegram_token_pollable(self.config.telegram_token):
                log.warning(
                    "Telegram token is configured but malformed; polling is not started"
                )
            else:
                telegram_task = asyncio.create_task(self._start_telegram())

        # The character's own life (the normal app), or the research activity loop.
        proactive_task: asyncio.Task | None = None
        if getattr(self.session_manager, "_life", None) is not None:
            from interface.character_state import life_may_start

            # A character born while setup is unfinished does not start its own life (Round H4).
            if life_may_start(self.config):
                self.session_manager.start_background()
        elif self.config.proactive_enabled:
            proactive_task = asyncio.create_task(
                self.session_manager.run_proactive_loop()
            )

        try:
            if self.config.console_enabled:
                # Console runs in foreground — blocks until /quit or EOF
                self._console = ConsoleChannel(self.session_manager)
                await self._console.start()
            else:
                # Headless mode — block until shutdown signal
                await self._shutdown_event.wait()
        except asyncio.CancelledError:
            pass
        finally:
            await self._teardown(debug_task, telegram_task, proactive_task)

    async def _teardown(
        self,
        debug_task: asyncio.Task,
        telegram_task: asyncio.Task | None,
        proactive_task: asyncio.Task | None,
    ) -> None:
        """Graceful shutdown of background tasks and session state.

        Uvicorn and the Telegram channel both have a ``should_exit``-style
        flag; setting it lets their run loops return normally. We only fall
        back to ``task.cancel()`` for anything that doesn't exit within a
        bounded window, so we never leak uvicorn's lifespan task or leave
        a pending ``ConsoleChannel.stop()`` coroutine behind.
        """
        # 1. Request graceful stop on all background services
        if self._debug_server is not None:
            self._debug_server.should_exit = True
        if self._telegram is not None:
            try:
                await self._telegram.stop()
            except Exception:
                log.exception("Telegram stop failed")
        if proactive_task is not None and not proactive_task.done():
            proactive_task.cancel()

        # 2. Await tasks with a bounded timeout; hard-cancel anything left
        pending: list[asyncio.Task] = [
            t for t in (debug_task, telegram_task, proactive_task) if t is not None
        ]
        if pending:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=5.0,
                )
            except asyncio.TimeoutError:
                log.warning("Background tasks did not exit gracefully; cancelling")
                for t in pending:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        # 3. Drain sessions and mark shutdown complete
        await self.shutdown()

    async def _start_debug_server(self) -> None:
        """Start the debug API server (runs as a background task)."""
        import uvicorn

        if public_bind_requires_auth(self.config.debug_host, self.config.owner_token):
            raise RuntimeError(
                "Refusing to start debug API on a non-loopback host without owner_token"
            )

        debug_app = create_debug_app(
            self.session_manager,
            owner_token_getter=lambda: self.config.owner_token,
        )
        config = uvicorn.Config(
            debug_app,
            host=self.config.debug_host,
            port=self.config.debug_port,
            log_level="warning",
        )
        self._debug_server = uvicorn.Server(config)
        log.info(
            "Debug API at http://%s:%d/sessions",
            self.config.debug_host, self.config.debug_port,
        )
        # No try/except around serve(): the teardown path sets should_exit
        # and awaits this task, so serve() returns normally. Catching
        # CancelledError here and returning without letting uvicorn finish
        # its own cleanup was what leaked the lifespan task.
        await self._debug_server.serve()

    async def _start_telegram(self) -> None:
        """Start the Telegram channel (runs as a background task)."""
        from runtime.channels.telegram import (
            TelegramChannel, TelegramClient, TelegramConfig,
        )
        tg_config = TelegramConfig(
            token=self.config.telegram_token,
            allowlist=self.config.telegram_allowlist,
            poll_timeout=self.config.telegram_poll_timeout,
            dedupe_ttl=self.config.dedupe_ttl,
        )
        client = TelegramClient(tg_config.token)
        self._telegram = TelegramChannel(client, self.session_manager, tg_config)
        try:
            await self._telegram.start()
        except asyncio.CancelledError:
            await self._telegram.stop()

    async def shutdown(self) -> None:
        """Drain sessions and mark shutdown complete.

        Safe to call repeatedly. ``_teardown`` handles stopping channels
        and the debug server; this method is only responsible for session
        cleanup. Kept public because existing tests exercise it directly.
        """
        if self._console is not None:
            await self._console.stop()
        if self._telegram is not None:
            try:
                await self._telegram.stop()
            except Exception:
                log.exception("Telegram stop failed")
        if self._debug_server is not None:
            self._debug_server.should_exit = True

        log.info("Shutting down runtime")
        await self.session_manager.shutdown()
        log.info("Runtime shutdown complete")
        self._shutdown_event.set()

    async def _send_console(self, chat_id: str, user_id: str, message: str) -> None:
        from runtime.own_life import NotDelivered

        if self._console is None:
            raise NotDelivered("the console is not running")
        print(f"OpenRook: {message}", flush=True)

    async def _send_telegram(self, chat_id: str, user_id: str, message: str) -> None:
        from runtime.own_life import NotDelivered

        if self._telegram is None:
            raise NotDelivered("Telegram is not running")
        await self._telegram._client.send_message(int(chat_id), message)

    async def _deliver_proactive(
        self, session_key: str, user_id: str, message: str,
    ) -> None:
        """Route a message nobody asked for to its channel; return only when it went out.

        Extracts platform and chat_id from session_key (platform:user_id:chat_id).
        A bad key or a channel that is not running raises ``NotDelivered``; a
        channel's own error is raised as it is. The caller records what came of it.
        """
        from runtime.own_life import NotDelivered

        parts = session_key.split(":", 2)
        if len(parts) < 3:
            log.warning("Cannot deliver a message of its own: bad session_key %s", session_key)
            raise NotDelivered("bad session key")
        platform, _raw_uid, chat_id = parts
        if platform == "console":
            await self._send_console(chat_id, user_id, message)
        elif platform == "telegram":
            try:
                await self._send_telegram(chat_id, user_id, message)
            except NotDelivered:
                raise
            except Exception:
                log.exception("Failed to deliver a message of its own to Telegram %s", chat_id)
                raise
        else:
            log.warning("No channel for a message of its own: platform=%s session=%s", platform, session_key)
            raise NotDelivered(f"no channel for {platform}")

    def _signal_shutdown(self) -> None:
        """Signal handler — triggers graceful shutdown.

        Runs on the loop thread (installed via ``loop.add_signal_handler``).
        Just flips the bool the console loop reads each iteration and
        unblocks the headless wait. The teardown path in ``run()`` owns
        the actual channel/task cleanup so we never fire-and-forget a
        ``ConsoleChannel.stop()`` coroutine.
        """
        log.info("Shutdown signal received")
        self._shutdown_event.set()
        if self._console is not None:
            self._console._running = False
