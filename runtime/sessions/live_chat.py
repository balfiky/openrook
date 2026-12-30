"""Who is waiting for a reply now, and the background learning that gives way to them."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Iterator

from core.inference import Preemption


class LiveChat:
    """The messages being answered now, in all of the character's conversations.

    A message counts from the moment a session accepts it until its turn is over. Background
    learning (``pipeline/pending_thought.py``) starts only while there is none, and gives way when
    one is accepted. Everything here runs on the event loop, so no message can come between the look
    that finds the moment quiet and the start of the work.
    """

    def __init__(self) -> None:
        self._messages = 0
        self._quiet = asyncio.Event()
        self._quiet.set()
        self._learning: set[Preemption] = set()

    @property
    def quiet(self) -> bool:
        return not self._messages

    async def until_quiet(self) -> None:
        await self._quiet.wait()

    @contextmanager
    def message(self) -> Iterator[None]:
        """A message is being answered: the learning under way stops, and none starts until it is over."""
        self._messages += 1
        self._quiet.clear()
        for work in tuple(self._learning):
            work.request()
        try:
            yield
        finally:
            self._messages -= 1
            if not self._messages:
                self._quiet.set()

    @contextmanager
    def learning(self) -> Iterator[Preemption]:
        """Background learning is under way; what this gives tells it to give way to the next message."""
        work = Preemption()
        self._learning.add(work)
        try:
            yield work
        finally:
            self._learning.discard(work)
