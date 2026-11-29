"""One gate held while a character is archived, replaced or restored.

While it is closed nothing may open the character's data: every HTTP request except the pages, their assets and
the liveness probe gets a plain 503, a new web session manager cannot be built, and a websocket turn is turned
away. That keeps a chat from giving a new character its birth from the old personality, or from creating stores
in a folder that is being moved. Requests already running when it closes are waited for first. The state is plain
Python (one process, one event loop), so a second replace or restore is refused rather than queued.
"""

from __future__ import annotations

import asyncio
import time

BUSY_MESSAGE = (
    "The character is being replaced or restored. Nothing can be read or written for a moment; try again shortly."
)
# What stays reachable while it is closed: the shells of the pages, their assets and the liveness probe.
OPEN_PATHS = frozenset({"/", "/settings", "/study", "/admin", "/persona", "/dashboard", "/favicon.ico", "/v1/health"})
OPEN_PREFIXES = ("/assets/", "/admin/assets/")
DRAIN_SECONDS = 120.0


class CharacterBusy(RuntimeError):
    """Raised where a store or session manager would be opened while the gate is closed."""

    def __init__(self) -> None:
        super().__init__(BUSY_MESSAGE)


_closed = False
_inflight = 0


def is_closed() -> bool:
    return _closed


def check() -> None:
    if _closed:
        raise CharacterBusy()


def exempt(method: str, path: str) -> bool:
    """The replace and restore requests themselves, and the always-open paths."""
    if path in OPEN_PATHS or path.startswith(OPEN_PREFIXES):
        return True
    return method == "POST" and path.startswith("/admin/character/")


def enter(method: str, path: str) -> bool:
    """Count a request in, or refuse it (False) while the gate is closed."""
    global _inflight
    if exempt(method, path):
        return True
    if _closed:
        return False
    _inflight += 1
    return True


def leave(method: str, path: str) -> None:
    global _inflight
    if not exempt(method, path):
        _inflight = max(0, _inflight - 1)


def try_close() -> bool:
    """Close the gate; False when it is already closed (another replace or restore is running)."""
    global _closed
    if _closed:
        return False
    _closed = True
    return True


def open_again() -> None:
    global _closed
    _closed = False


async def drain(allowed: int = 0, timeout: float | None = None) -> bool:
    """Wait for requests that were already running (``allowed`` of them are the caller's own)."""
    deadline = time.monotonic() + (DRAIN_SECONDS if timeout is None else timeout)
    while _inflight > allowed:
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.02)
    return True
