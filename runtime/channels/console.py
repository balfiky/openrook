"""Console channel — stdin/stdout interactive loop."""

from __future__ import annotations

import asyncio
import logging
import select
import sys
from contextlib import contextmanager

from interface.notices import empty_kind_for_error, status_notice_for
from pipeline.pending_thought import schedule_session_thought
from pipeline.types import EMPTY_BACKEND_FAILURE, EMPTY_EXPRESSION_FAILURE
from runtime.people import owner_only_active, owner_rel_key, pin_console_owner_key, session_key_for
from runtime.sessions.manager import SessionManager
from runtime.llm.diagnostics import diagnose_llm_error, record_llm_health

log = logging.getLogger(__name__)

QUIT_COMMANDS = frozenset(("/quit", "/exit", "exit", "quit"))

# How often the read loop wakes to check ``_running``. Low enough that SIGINT
# and ``/quit`` feel instant, high enough that idle CPU use is negligible.
_POLL_INTERVAL = 0.2
# The console's typing sign: shown on a terminal while a turn runs, erased before the reply.
_THINKING_SIGN = "…"


@contextmanager
def _thinking_sign():
    """Show the typing sign on a terminal while a turn runs and erase it before anything is printed."""
    shown = bool(getattr(sys.stdout, "isatty", lambda: False)())
    if shown:
        print(_THINKING_SIGN, end="", flush=True)
    try:
        yield
    finally:
        if shown:
            print("\r" + " " * len(_THINKING_SIGN) + "\r", end="", flush=True)


class ConsoleChannel:
    """Interactive console channel.

    Reads lines from stdin by polling with ``select`` so the loop can honor
    the shutdown flag without waiting for a stuck ``input()`` to return.
    An earlier version used ``asyncio.to_thread(input)``; that left a
    worker thread blocked on stdin, which in turn blocked
    ``loop.shutdown_default_executor`` on interpreter exit and delayed
    shutdown by tens of seconds on SIGINT.
    """

    def __init__(
        self,
        session_manager: SessionManager,
        user_id: str = "user",
        platform: str = "console",
        chat_id: str = "direct",
    ) -> None:
        self._manager = session_manager
        self._user_id = user_id
        self._platform = platform
        self._chat_id = chat_id
        self._running = False

    async def start(self) -> None:
        """Run the interactive input loop until /quit, EOF, or stop()."""
        self._running = True
        log.info("Console channel started (type /quit to exit)")
        print("OpenRook console — type /help for commands, /quit to exit", flush=True)

        while self._running:
            line = await self._next_line()
            if line is None:
                break  # EOF or stop requested

            if line.strip().lower() in QUIT_COMMANDS:
                break

            text = line.strip()
            if not text:
                continue
            if text.lower() in {"/help", "/commands"}:
                print(
                    "Send a message to chat with OpenRook.\n"
                    "/help or /commands — show this help\n"
                    "/quit or /exit — save the conversation and exit",
                    flush=True,
                )
                continue
            if text.startswith("/"):
                print("Unknown command. Type /help to see console commands.", flush=True)
                continue

            if owner_only_active(self._manager.config) and not owner_rel_key(self._manager.config):
                pin_console_owner_key(self._manager.config, self._user_id)
            session_key = session_key_for(
                self._manager.config, self._platform, self._user_id, self._chat_id,
            )
            try:
                with _thinking_sign():
                    response = await self._manager.handle_message(
                        self._platform, self._user_id, self._chat_id, text,
                    )
                if response:
                    print(f"OpenRook: {response}", flush=True)
            except Exception as exc:
                diagnosis = diagnose_llm_error(exc, self._manager.config)
                empty_kind = empty_kind_for_error(exc, has_backend_diagnosis=diagnosis is not None)
                if empty_kind == EMPTY_EXPRESSION_FAILURE:
                    print(
                        f"[status] {status_notice_for(EMPTY_EXPRESSION_FAILURE)}",
                        file=sys.stderr,
                        flush=True,
                    )
                elif diagnosis:
                    record_llm_health(self._manager.config, diagnosis)
                    message = f"{diagnosis['message']} {diagnosis['action']}"
                    print(f"[error] {message}", file=sys.stderr, flush=True)
                elif empty_kind == EMPTY_BACKEND_FAILURE:
                    print(
                        f"[error] {status_notice_for(EMPTY_BACKEND_FAILURE)}",
                        file=sys.stderr,
                        flush=True,
                    )
                elif isinstance(exc, RuntimeError):
                    print(f"[error] {exc}", file=sys.stderr, flush=True)
                else:
                    log.exception("Error processing message")
                    print("[error] Internal error", file=sys.stderr, flush=True)
            finally:
                await schedule_session_thought(self._manager, session_key)

    async def stop(self) -> None:
        self._running = False

    async def _next_line(self) -> str | None:
        """Await one line from stdin without blocking shutdown.

        Prints the prompt, then polls stdin via ``select`` on a worker
        thread with a short timeout so setting ``self._running = False``
        from anywhere on the loop takes effect within ``_POLL_INTERVAL``.
        Returns ``None`` on EOF or when stop has been requested.
        """
        print("You: ", end="", flush=True)
        while self._running:
            ready = await asyncio.to_thread(
                self._poll_stdin, _POLL_INTERVAL,
            )
            if ready:
                line = sys.stdin.readline()
                if not line:
                    return None  # EOF
                return line.rstrip("\n")
        return None

    @staticmethod
    def _poll_stdin(timeout: float) -> bool:
        """Return True iff stdin has data ready, False on timeout or error."""
        try:
            r, _, _ = select.select([sys.stdin], [], [], timeout)
        except (OSError, ValueError):
            # Stdin may be closed or not a real fd (e.g. certain test runners).
            return False
        return bool(r)

    @staticmethod
    def _read_line() -> str | None:
        """Legacy read helper kept for back-compat with any external caller.

        Not used by the main loop anymore — ``_next_line`` handles reads.
        """
        try:
            return input("You: ")
        except EOFError:
            return None
