"""Shared classification for operational tool failures.

Operational failures are runtime/configuration/transport problems, not emotional
or relational tension. Producers (tools, dispatchers, transports) declare them
via structured metadata (``metadata["operational_failure"] = <code>``).
Appraisal and memory read only ``result.success`` and that structured code,
never words in ``result.error`` or ``result.output``. A failure without a
structured operational code is an ordinary failure.
"""

from __future__ import annotations

import socket
import ssl
import urllib.error
from typing import Any

from core.types import ToolResult, UnresolvedItem

OPERATIONAL_FAILURE_KEY = "operational_failure"

OPERATIONAL_FAILURE_CODES = frozenset({
    "not_configured",
    "missing_credential",
    "network_error",
    "transport_error",
    "timeout",
    "unknown_tool",
    "no_handler",
})


class OperationalToolError(RuntimeError):
    """Operational failure raised by a tool, provider, or transport.

    Subclasses ``RuntimeError`` so callers catching ``RuntimeError`` keep
    working, while the executor records ``exc.code`` into structured receipt
    metadata without inspecting error text.
    """

    def __init__(self, code: str, message: str = "") -> None:
        if code not in OPERATIONAL_FAILURE_CODES:
            raise ValueError(f"Unknown operational failure code: {code!r}")
        self.code = code
        super().__init__(message or code)


def _iter_exception_chain(exc: BaseException, *, limit: int = 6):
    """Yield ``exc`` and its explicit/implicit causes without cycling."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(limit):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__


def classify_operational_exception(exc: BaseException) -> str | None:
    """Map a raised exception to an operational failure code by type only.

    Never reads exception message text. Returns ``None`` for ordinary errors.
    """
    try:
        import requests
        req_timeout: tuple[type[BaseException], ...] = (requests.exceptions.Timeout,)
        req_conn: tuple[type[BaseException], ...] = (requests.exceptions.ConnectionError,)
    except Exception:
        req_timeout = ()
        req_conn = ()

    try:
        import httpx
        httpx_timeout: tuple[type[BaseException], ...] = (httpx.TimeoutException,)
        httpx_transport: tuple[type[BaseException], ...] = (httpx.TransportError,)
    except Exception:
        httpx_timeout = ()
        httpx_transport = ()

    for cause in _iter_exception_chain(exc):
        if isinstance(cause, OperationalToolError):
            return cause.code
        if isinstance(cause, (TimeoutError, socket.timeout, *req_timeout, *httpx_timeout)):
            return "timeout"
        if isinstance(cause, (ConnectionError, socket.gaierror, ssl.SSLError, *req_conn)):
            return "network_error"
        if httpx_transport and isinstance(cause, httpx_transport):
            return "transport_error"
        if isinstance(cause, urllib.error.URLError) and not isinstance(cause, urllib.error.HTTPError):
            return "network_error"
    return None


def operational_failure_code(result: ToolResult) -> str | None:
    """Return the structured operational failure code from receipt metadata, if any."""
    if result.success:
        return None
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    code = metadata.get(OPERATIONAL_FAILURE_KEY)
    if isinstance(code, str) and code in OPERATIONAL_FAILURE_CODES:
        return code
    return None


def is_operational_tool_failure(result: ToolResult) -> bool:
    """Return True only when a failed tool result carries an operational code.

    Reads only ``result.success`` and ``result.metadata`` — never ``result.error``
    or ``result.output``. A failure without a code is an ordinary failure.
    """
    return operational_failure_code(result) is not None


def operational_issue_summary(result: ToolResult) -> str:
    """Compact human-readable operational issue for debug/status surfaces."""
    error = " ".join(str(result.error or "unknown error").split())
    if len(error) > 160:
        error = error[:157] + "..."
    return f"{result.tool_name}: {error}"


def is_operational_unresolved_item(item: UnresolvedItem | Any) -> bool:
    """Return True only for unresolved items structurally tagged as operational.

    Reads only ``item.source``, never words in ``item.description`` or ``item.id``.
    """
    return str(getattr(item, "source", "") or "") == "operational_issue"
