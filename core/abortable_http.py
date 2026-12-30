"""HTTP requests that can be broken off while they wait for their answer.

A model server works on a request for as long as its connection is open, and closing a
``requests.Session`` closes only the connections that are idle. An :class:`AbortableRequest` knows
the socket its request uses and shuts it down: the server sees the connection close, and the thread
that waits for the answer wakes at once and closes it.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import socket
import threading
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from core.inference import call_with_deadline

_sending = threading.local()


class RequestAborted(ConnectionAbortedError):
    """The request was broken off before anything of it was sent."""


class AbortableRequest:
    """One HTTP request of a session made by :func:`make_abortable`.

    :meth:`sending` wraps the request on the thread that makes it; :meth:`abort` breaks it off from
    any other thread, at any time. One that is still connecting is not sent once it has connected.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._socket: Any = None
        self._aborted = False

    @contextmanager
    def sending(self):
        _sending.request = self
        try:
            yield
        finally:
            _sending.request = None
            with self._lock:
                self._socket = None     # its connection may serve another request from here on

    def uses(self, connected: Any) -> None:
        """The socket the request goes out on; a connection says so before it sends anything."""
        with self._lock:
            self._socket = connected
            if self._aborted:
                self._shut()
                raise RequestAborted("The request was broken off")

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            self._shut()

    def _shut(self) -> None:
        """Shut the connection itself, below any TLS. Closing it is left to the thread that reads it."""
        connected, self._socket = self._socket, None
        if connected is not None and not isinstance(connected, socket.socket):
            connected = getattr(connected, "socket", None)     # TLS that wraps the socket from outside
        if connected is not None:
            try:
                socket.socket.shutdown(connected, socket.SHUT_RDWR)
            except OSError:
                pass        # it is closed already


class _TellsItsSocket:
    """A urllib3 connection that tells the request it carries which socket it uses."""

    def connect(self) -> None:
        super().connect()
        self._tell()

    def putrequest(self, *args: Any, **kwargs: Any) -> None:
        self._tell()        # a connection kept open since an earlier request
        super().putrequest(*args, **kwargs)

    def _tell(self) -> None:
        request = getattr(_sending, "request", None)
        if request is not None and self.sock is not None:
            request.uses(self.sock)


@cache
def _abortable_pool(pool: type) -> type:
    connection = type(f"Abortable{pool.ConnectionCls.__name__}", (_TellsItsSocket, pool.ConnectionCls), {})
    return type(f"Abortable{pool.__name__}", (pool,), {"ConnectionCls": connection})


class _AbortableAdapter(HTTPAdapter):
    """The ordinary adapter, directly or through a proxy, with connections that tell their socket."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self._abortable(self.poolmanager)

    def proxy_manager_for(self, proxy: str, **kwargs: Any) -> Any:
        known = proxy in self.proxy_manager
        manager = super().proxy_manager_for(proxy, **kwargs)
        if not known:
            self._abortable(manager)
        return manager

    @staticmethod
    def _abortable(manager: Any) -> None:
        manager.pool_classes_by_scheme = {
            scheme: _abortable_pool(pool) for scheme, pool in manager.pool_classes_by_scheme.items()}


def make_abortable(session: requests.Session) -> requests.Session:
    """Let the requests of this session be broken off (:class:`AbortableRequest`)."""
    for prefix in tuple(getattr(session, "adapters", ())):
        session.mount(prefix, _AbortableAdapter())
    return session


def post_with_deadline(session: requests.Session, url: str, seconds: float, *, on_expire: Any = None,
                       **options: Any) -> requests.Response:
    """``session.post`` under a wall-clock limit (``core/inference.py::call_with_deadline``).

    When the work it belongs to gives way to a message, the request in flight is broken off.
    """
    request = AbortableRequest()

    def send() -> requests.Response:
        with request.sending():
            return session.post(url, **options)

    return call_with_deadline(send, seconds, on_expire=on_expire, timeout_error=requests.ReadTimeout,
                              abort=request.abort)
