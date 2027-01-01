"""Marks on the entries of a conversation's history (Round H4), and the images a person's entry came with.

A message the character wrote of its own accord (``pipeline/own_life.py::settle_own_message``)
enters the history as the character's turn, marked as its own and as unanswered until the person
writes again. Every prompt that reads the conversation (the reading, the writer, the review and
the private thought) receives the marks with the entry, so a message of its own is never taken
for a reply to something the person asked. The session state keeps these marks by index.

An image is given to the model in its own turn and is never kept. What stays with the person's
entry is how many there were and what the reading of that turn said they show, which are nobody's
words and never stand in the entry's text. An entry whose text is empty is a turn when it came with
images. These two are saved with the transcript itself; ``/session/history`` shows role and content
only. Research mode writes no marks.
"""

from __future__ import annotations

from typing import Any

OWN_MESSAGE = "own_message"   # the character wrote it of its own accord, not in reply to the person
UNANSWERED = "unanswered"     # the person has not written since it arrived
MARKS = (OWN_MESSAGE, UNANSWERED)
IMAGES_ATTACHED = "images_attached"   # how many images the person sent with the message
IMAGES_AS_READ = "images_as_read"     # what the reading of that turn said of them
AS_READ_CHARS = 400


def marks_of(entry: Any) -> dict[str, Any]:
    """The marks an entry carries; empty for an ordinary turn."""
    if not isinstance(entry, dict):
        return {}
    return {**{name: True for name in MARKS if entry.get(name) is True}, **image_marks(entry)}


def image_marks(entry: Any) -> dict[str, Any]:
    """Of a person's entry, how many images came with it and what they were read to show; empty without any."""
    if not isinstance(entry, dict) or entry.get("role") != "user":
        return {}
    count, as_read = entry.get(IMAGES_ATTACHED), entry.get(IMAGES_AS_READ)
    if type(count) is not int or count < 1:
        return {}
    as_read = " ".join(as_read.split())[:AS_READ_CHARS] if isinstance(as_read, str) else ""
    return {IMAGES_ATTACHED: count, **({IMAGES_AS_READ: as_read} if as_read else {})}


def shows_images(entries: Any) -> bool:
    """Whether any of these entries came with images, so that who reads them is told what these showed."""
    return any(image_marks(entry) for entry in entries or ())


def is_turn(entry: Any) -> bool:
    """Whether an entry says anything: it has words, or it is a person's message with images.

    Whoever keeps, saves, loads or counts entries asks this, so that the marks kept by index stay on
    the turns they belong to.
    """
    return isinstance(entry, dict) and bool(entry.get("content") or image_marks(entry))


def image_note(entry: Any) -> str:
    """The images of a person's entry as a line for a record that is kept as text; empty without any."""
    marks = image_marks(entry)
    if not marks:
        return ""
    as_read = f"; read as: {marks[IMAGES_AS_READ]}" if IMAGES_AS_READ in marks else ""
    return f"[images attached: {marks[IMAGES_ATTACHED]}{as_read}]"
