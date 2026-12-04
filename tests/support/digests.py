"""Scripted digests for tests: a stand-in for the model that reads an episode.

A real digest says, by meaning, which shown record an item is about. A scripted
one cannot understand anything, so the test names the record by its key and
this helper looks up the id digestion was shown for it, or answers ``new``.
Test-only; runtime code never imports it.
"""
from __future__ import annotations

import json

from runtime.life_history import RECORDS_HEADING


def shown_records(user_message: str) -> list[dict]:
    """The records a digestion input lists."""
    listed = user_message.split(RECORDS_HEADING + "\n", 1)[1].split("\n\nMaterial:\n", 1)[0]
    return json.loads(listed)


def material(user_message: str) -> str:
    raw = user_message.split("Material:\n", 1)[1]
    if raw.startswith('"') and 'stored episodes, as data' in user_message:
        return json.loads(raw)
    return raw


def answered(updates: list[dict], user_message: str) -> list[dict]:
    """Give every update that has no ``record`` the answer for its domain and key."""
    ids = {(item["domain"], item["key"]): item["id"] for item in shown_records(user_message)}
    return [update if "record" in update else
            {**update, "record": ids.get((update.get("domain"), update.get("key")), "new")}
            for update in updates]


class ScriptedDigest:
    """Returns the given self_updates, answered against what it was shown."""

    def __init__(self, updates, *, summary="An ordinary encounter.", confidence=1.0, **fields):
        self.updates, self.summary, self.confidence, self.fields = updates, summary, confidence, fields
        self.inputs = []

    def generate(self, system_prompt, user_message):
        self.inputs.append((system_prompt, user_message))
        return json.dumps({"summary": self.summary, "confidence": self.confidence, "salience": 0.1,
                           **self.fields, "self_updates": answered(self.updates, user_message)})
