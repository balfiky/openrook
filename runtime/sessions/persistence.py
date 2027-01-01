"""Engine state persistence — save/load modulator snapshots as JSON."""

from __future__ import annotations

import json
import os
from typing import Any

from core.clock import clock as time
from core.conversation_marks import image_marks, is_turn
from core.types import UnresolvedItem
from runtime import atomic_files

# Role and content of each turn; a person's turn that came with images also says how many, and what they showed.
ConversationHistory = list[dict[str, Any]]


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
    ``<name>.corrupt-<unix time>-<random>`` with a warning and None is returned, so
    the session opens from defaults. Without it (research mode, a study's chosen
    initial snapshot) a damaged file raises, as before Round H2.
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
        "history": _clean_history(history),
        "saved_at": time.time(),
    }
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    atomic_files.write_json(history_path, payload, follow_links=False)


def load_conversation_history(
    history_path: str, *, set_aside_damaged: bool = False, undecodable_is_damage: bool = True,
) -> ConversationHistory:
    """Load a previously persisted hot transcript.

    Returns an empty list if no transcript exists or if the file is malformed.
    With ``set_aside_damaged`` (the session path), a malformed file is also renamed
    aside as ``<name>.corrupt-<unix time>-<random>`` with a warning; a read-only
    caller leaves it where it is. Bytes that are not text are malformed too, unless
    ``undecodable_is_damage`` is off (research mode reads as before Round H2, when
    they raised).
    """
    if set_aside_damaged:
        try:
            history = atomic_files.load_or_set_aside(history_path, _parse_history)
        except OSError:
            return []
        return history or []
    if not os.path.exists(history_path):
        return []
    damage: tuple[type[Exception], ...] = (OSError, json.JSONDecodeError)
    if undecodable_is_damage:
        damage += (UnicodeDecodeError,)
    try:
        with open(history_path) as f:
            payload = json.load(f)
    except damage:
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


def load_session_files(
    state_path: str, history_path: str, legacy_state_path: str,
) -> tuple[dict | None, ConversationHistory]:
    """A session's engine state and hot transcript, for the session path outside research.

    A damaged file is set aside (:func:`load_engine_state`, :func:`load_conversation_history`).
    When the state file is damaged its transcript is set aside with it and the session
    opens from defaults with no transcript: which of the transcript's replies were not
    chosen is kept in the state file (``history_not_chosen_indices``), so the transcript
    alone could let a degraded reply into the next turns and into digestion. The older
    per-user state is then not loaded in its place either. The legacy state is read only
    when the session has no state file.
    """
    loaded = atomic_files.load_checked(state_path, _parse_engine_state)
    if loaded.damaged:
        atomic_files.set_aside(history_path, f"its state file {state_path} was damaged")
        return None, []
    saved = loaded.value
    if saved is None:
        saved = load_engine_state(legacy_state_path, set_aside_damaged=True)
    return saved, load_conversation_history(history_path, set_aside_damaged=True)


def delete_conversation_history(history_path: str) -> None:
    """Delete a hot transcript and its temporary file if present.

    The folder is forced to disk afterwards, so an ended conversation does not come
    back after a crash.
    """
    for path in (history_path, history_path + ".tmp"):
        try:
            os.remove(path)
        except (FileNotFoundError, OSError):
            pass
    atomic_files.fsync_directory(os.path.dirname(history_path) or ".")


def _clean_history(raw: list[dict]) -> ConversationHistory:
    cleaned: ConversationHistory = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        entry = {"role": str(item.get("role") or ""), "content": str(item.get("content") or ""), **image_marks(item)}
        if entry["role"] in {"user", "assistant"} and is_turn(entry):
            cleaned.append(entry)
    return cleaned
