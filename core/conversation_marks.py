"""Marks on the entries of a conversation's history (Round H4).

A message the character wrote of its own accord (``pipeline/own_life.py::settle_own_message``)
enters the history as the character's turn, marked as its own and as unanswered until the person
writes again. Every prompt that reads the conversation (the reading, the writer, the review and
the private thought) receives the marks with the entry, so a message of its own is never taken
for a reply to something the person asked. The transcript kept for the runtime and shown on
``/session/history`` stays role and content only; the session state keeps the marks by index.
Research mode writes no marks.
"""

from __future__ import annotations

from typing import Any

OWN_MESSAGE = "own_message"   # the character wrote it of its own accord, not in reply to the person
UNANSWERED = "unanswered"     # the person has not written since it arrived
MARKS = (OWN_MESSAGE, UNANSWERED)


def marks_of(entry: Any) -> dict[str, bool]:
    """The marks an entry carries, as ``{name: True}``; empty for an ordinary turn."""
    if not isinstance(entry, dict):
        return {}
    return {name: True for name in MARKS if entry.get(name) is True}
