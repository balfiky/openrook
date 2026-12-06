"""Engine state persistence — save/load modulator snapshots as JSON."""

from __future__ import annotations

import json
import os
from core.clock import clock as time

from core.types import UnresolvedItem
from runtime import atomic_files

ConversationHistory = list[dict[str, str]]


def save_engine_state(
    state_path: str,
    snapshot: dict[str, float],
    unresolved_items: list[UnresolvedItem] | list[dict] | None = None,
    extra_state: dict | None = None,
) -> None:
    """Save engine modulator snapshot to a JSON file.

    Written crash-safely (``runtime.atomic_files``: temp file, fsync, rename,
    folder fsync), so a crash leaves the previous file or this one, whole.
    """
    state = {
        "modulator_snapshot": snapshot,
        "saved_at": time.time(),
    }
    if unresolved_items is not None:
        serialized: list[dict] = []
        for item in unresolved_items:
            if isinstance(item, UnresolvedItem):
                serialized.append(item.to_dict())
            else:
                serialized.append(dict(item))
        state["unresolved_items"] = serialized
    if extra_state:
        state.update(extra_state)
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    atomic_files.write_json(state_path, state, follow_links=False)


def load_engine_state(state_path: str, *, set_aside_damaged: bool = False) -> dict | None:
    """Load a previously saved engine state.

    Returns None if the file doesn't exist.
    Returns dict with keys: modulator_snapshot, saved_at.

    With ``set_aside_damaged`` (the session path), an empty, cut-off or unparseable
    file, or one that is not an engine state, is renamed aside as
    ``<name>.corrupt-<unix time>`` with a warning and None is returned, so the
    session opens from defaults. Without it a damaged file raises, as before.
    """
    if set_aside_damaged:
        return atomic_files.load_or_set_aside(state_path, _parse_engine_state)
    if not os.path.exists(state_path):
        return None
    with open(state_path) as f:
        data = json.load(f)
    data.setdefault("unresolved_items", [])
    return data


def _parse_engine_state(raw: bytes) -> dict:
    data = atomic_files.parse_json_object(raw)
    if not isinstance(data.get("modulator_snapshot"), dict):
        raise atomic_files.DamagedFile("no modulator snapshot")
    data.setdefault("unresolved_items", [])
    if not isinstance(data["unresolved_items"], list):
        raise atomic_files.DamagedFile("unresolved items are not a list")
    return data


def save_conversation_history(history_path: str, history: ConversationHistory) -> None:
    """Persist the hot conversation transcript atomically."""
    payload = {
        "history": [
            {"role": item["role"], "content": item["content"]}
            for item in _clean_history(history)
        ],
        "saved_at": time.time(),
    }
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    atomic_files.write_json(history_path, payload, follow_links=False)


def load_conversation_history(
    history_path: str, *, set_aside_damaged: bool = False,
) -> ConversationHistory:
    """Load a previously persisted hot transcript.

    Returns an empty list if no transcript exists or if the file is malformed.
    With ``set_aside_damaged`` (the session path), a malformed file is also renamed
    aside as ``<name>.corrupt-<unix time>`` with a warning; a read-only caller
    leaves it where it is.
    """
    if set_aside_damaged:
        try:
            history = atomic_files.load_or_set_aside(history_path, _parse_history)
        except OSError:
            return []
        return history or []
    if not os.path.exists(history_path):
        return []
    try:
        with open(history_path) as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    history = payload.get("history") if isinstance(payload, dict) else None
    if not isinstance(history, list):
        return []
    return _clean_history(history)


def _parse_history(raw: bytes) -> ConversationHistory:
    payload = atomic_files.parse_json_object(raw)
    history = payload.get("history")
    if not isinstance(history, list):
        raise atomic_files.DamagedFile("no history list")
    return _clean_history(history)


def delete_conversation_history(history_path: str) -> None:
    """Delete a hot transcript and its temporary file if present."""
    for path in (history_path, history_path + ".tmp"):
        try:
            os.remove(path)
        except (FileNotFoundError, OSError):
            pass


def _clean_history(raw: list[dict] | list[dict[str, str]]) -> ConversationHistory:
    cleaned: ConversationHistory = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "")
        if role not in {"user", "assistant"} or not content:
            continue
        cleaned.append({"role": role, "content": content})
    return cleaned
