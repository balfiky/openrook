"""The owner's study log: what truly went on inside the character, turn by turn.

This store is for the owner to read later. Nothing that builds a prompt may
read it, and the character never sees it. The pipeline only writes; the
owner interface reads. ``tests/test_study_log.py`` guards that boundary.

One entry per turn. ``kind`` leaves room for the character's own activities:
``chat_turn`` is a reply to a person, ``own_activity`` is an independent
decision. An entry is written when the decision is committed (before any work
runs) and completed after delivery, so a turn that failed midway still leaves
what was decided.

Each entry also keeps the character's private thought about that moment
(``core/thought.py``) and how open it chose to be in what it said. The thought
is stored here and nowhere else.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from typing import Any, Iterable

from core.clock import clock as time
from core.clock import identifiers as uuid
from core.review import FIXED_LIMIT_CODES, REVERSAL_CODES, UNAVAILABLE, UNREVIEWED
from core.schema import ensure_schema_version

log = logging.getLogger("openrook.study_log")

CHAT_TURN = "chat_turn"
OWN_ACTIVITY = "own_activity"
DEVELOPMENT = "development"   # development that happened outside a turn (a session's end)
TESTING = "testing"           # owner testing control that reached inside the character
REDACTED_PERSON = "[redacted]"  # fixed neutral marker used in kept wake entries after a person wipe

_testing_log = logging.getLogger("openrook.testing")

# Relationship-memory event kinds that used to hold these records.
LEGACY_COMMITTED = "decision_committed"
LEGACY_COMPLETE = "turn_decision"

_COLUMNS = """
    entry_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    person TEXT NOT NULL DEFAULT '',
    turn_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    status TEXT NOT NULL,
    user_input TEXT NOT NULL DEFAULT '',
    reply TEXT NOT NULL DEFAULT '',
    declined INTEGER NOT NULL DEFAULT 0,
    self_initiated INTEGER NOT NULL DEFAULT 0,
    noise_changed INTEGER,
    record TEXT NOT NULL,
    counterfactual TEXT,
    source_key TEXT UNIQUE,
    source TEXT NOT NULL DEFAULT '',
    relationship TEXT NOT NULL DEFAULT '',
    openness TEXT NOT NULL DEFAULT '',
    held_back INTEGER NOT NULL DEFAULT 0,
    misled INTEGER NOT NULL DEFAULT 0,
    self_acted INTEGER NOT NULL DEFAULT 0,
    thought TEXT NOT NULL DEFAULT '',
    thought_status TEXT NOT NULL DEFAULT '',
    thought_reason TEXT NOT NULL DEFAULT ''
"""
# Columns added after the first version of the table. An older file gets them on opening, and
# its entries keep the empty/zero default: no openness was chosen and no thought was asked for then.
_ADDED_COLUMNS = ("source", "relationship", "openness", "thought", "thought_status", "thought_reason")
_ADDED_INT_COLUMNS = ("held_back", "misled", "self_acted")

_SUMMARY_FIELDS = ("entry_id", "kind", "person", "turn_id", "created_at", "status", "user_input", "reply",
                   "declined", "self_initiated", "noise_changed", "openness", "held_back", "misled", "self_acted",
                   "thought", "thought_status", "thought_reason")
MIGRATION_BATCH = 300
_FILTERS = {"declined": "declined = 1", "self_initiated": "self_initiated = 1", "noise_changed": "noise_changed = 1",
            "held_back": "(held_back = 1 OR openness = 'hold_back')",
            "misled": "(misled = 1 OR openness = 'mislead')",
            "self_acted": "self_acted = 1"}
FILTER_NAMES = tuple(_FILTERS)
EXPRESSION_FAILURE_CAUSES = (
    "reversal_confirmed",
    "fixed_limit",
    "check_unavailable_tool_turn",
    "no_usable_text",
)


def _infer_expression_failure_cause(delivery: dict[str, Any], reviews: list[Any]) -> str:
    """Determine the machine cause of an expression failure, including pre-Round-D entries."""
    explicit = str(delivery.get("cause") or "")
    if explicit in EXPRESSION_FAILURE_CAUSES:
        return explicit
    nonempty = [r for r in reviews if isinstance(r, dict) and str(r.get("draft") or "").strip()]
    if not nonempty:
        return "no_usable_text"
    has_fixed = False
    has_reversal = False
    for review in nonempty:
        for issue in review.get("issues") or ():
            if not isinstance(issue, dict) or issue.get("unconfirmed"):
                continue
            code = str(issue.get("code") or "")
            if code in FIXED_LIMIT_CODES:
                has_fixed = True
            elif code in REVERSAL_CODES and issue.get("source") == "model":
                has_reversal = True
    if has_fixed:
        return "fixed_limit"
    if has_reversal:
        return "reversal_confirmed"
    return "no_usable_text"


def _review_was_unavailable_when_sent(delivery: dict[str, Any]) -> bool:
    """Whether a delivered turn's review or confirmation could not be obtained."""
    if delivery.get("review_unavailable") or delivery.get("confirmation_unavailable"):
        return True
    review = delivery.get("review")
    if isinstance(review, dict) and str(review.get("provenance") or "") in (UNAVAILABLE, UNREVIEWED):
        return True
    return False


def _openness_flags(decision: dict) -> tuple[bool, bool]:
    """Whether any part of this decision held back or misled (handles both per-part and turn-wide records)."""
    parts = decision.get("openness_by_part")
    if isinstance(parts, list) and parts:
        choices = {str(item.get("openness") or "") for item in parts if isinstance(item, dict)}
        return "hold_back" in choices, "mislead" in choices
    openness = str(decision.get("openness") or "")
    return openness == "hold_back", openness == "mislead"


def _self_acted_flag(decision: dict, record: dict | None = None) -> bool:
    """Whether the character chose an action of its own accord (concrete tool step) in this turn."""
    intention = decision.get("selected_intention")
    if isinstance(intention, dict) and (intention.get("kind") == "act" or bool(intention.get("tool_name"))):
        return True
    if isinstance(record, dict):
        action = record.get("self_action")
        if isinstance(action, dict) and bool(action.get("chosen")):
            return True
    return False


def _flags(decision: dict) -> tuple[bool, bool]:
    declined = any(not item.get("granted") for item in decision.get("components", []))
    intention = decision.get("selected_intention") or {}
    # Closing or leaving a conversation, or saying nothing, is not a pursuit of its own.
    # A moment of its own in which it did nothing or only rested started nothing either.
    own = decision.get("scope") == "self" and (bool(decision.get("components")) or bool(
        intention and intention.get("kind") != "rest"))
    self_initiated = own or (decision.get("scope") != "self" and bool(
        intention and intention.get("kind") not in ("close", "leave", "withhold")))
    return declined, self_initiated


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def study_log_path(data_dir: str) -> str:
    """The one study log shared by every session, beside the other shared stores."""
    return os.path.join(data_dir, "shared", "study_log.db")


def record_testing_entry(
    data_dir: str,
    action: str,
    details: dict[str, Any] | None = None,
    *,
    study_log: StudyLog | None = None,
) -> str:
    """Record an owner Testing action in the study log and ``openrook.testing`` logger."""
    payload = {"action": action, **(details or {})}
    _testing_log.info("Testing action %s: %s", action, json.dumps(payload, sort_keys=True, default=str))
    if study_log is not None:
        return study_log.note(kind=TESTING, person="owner", record=payload, source="testing")
    path = study_log_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    owned = StudyLog(path)
    try:
        return owned.note(kind=TESTING, person="owner", record=payload, source="testing")
    finally:
        owned.close()


def _matches_rel_key(value: Any, rel_key: str) -> bool:
    """True when ``value`` is literally ``rel_key`` or a session key under ``rel_key:``."""
    text = str(value or "")
    return bool(rel_key and (text == rel_key or text.startswith(rel_key + ":")))


def redact_person_ties(value: Any, rel_key: str) -> bool:
    """Redact a wiped person from what learning cycles recorded about them, in place.

    Every ``{"kind": "person", "person": ...}`` entry that names ``rel_key`` (a
    tie, a resonance term, a history excerpt) keeps its structure and numbers and
    loses the person's id, the episodes shown or cited and the quotation from
    them. Returns whether anything changed.
    """
    changed = False
    if isinstance(value, dict):
        if value.get("kind") == "person" and value.get("person") == rel_key:
            value["person"] = REDACTED_PERSON
            if isinstance(value.get("episodes"), list):
                value["episodes"] = [REDACTED_PERSON for _ in value["episodes"]]
            if "evidence" in value:
                value["evidence"] = REDACTED_PERSON
            changed = True
        for item in value.values():
            changed = redact_person_ties(item, rel_key) or changed
    elif isinstance(value, list):
        for item in value:
            changed = redact_person_ties(item, rel_key) or changed
    return changed


def learning_cycle_names(cycle: dict, rel_key: str, relationship: str) -> bool:
    """Does a cycle carry this person as a source, an excerpt, or a proposed tie?"""
    return (
        bool(relationship and cycle.get("relationship") == relationship)
        or any(_matches_rel_key(person, rel_key) for person in cycle.get("people", []))
        or redact_person_ties(cycle, rel_key)
    )


def _ref_matches_rel_key(ref: Any, rel_key: str) -> bool:
    text = str(ref or "")
    for prefix in ("person:", "grievance:", "backlog:session:"):
        if text.startswith(prefix) and _matches_rel_key(text[len(prefix):], rel_key):
            return True
    return False


def _redact_matter_id(matter_id: str) -> str:
    for prefix in ("person:", "grievance:", "backlog:session:", "follow_up:", "plan:"):
        if matter_id.startswith(prefix):
            return f"{prefix}{REDACTED_PERSON}"
    return REDACTED_PERSON


def _option_targets_rel_key(option_id: Any, rel_key: str, person_matter_ids: set[str]) -> bool:
    text = str(option_id or "")
    if text.startswith("own:contact:"):
        target, _, _ = text[len("own:contact:"):].partition("|")
        return _matches_rel_key(target, rel_key)
    for prefix in ("own:pursue:", "own:continue_plan:", "own:drop_plan:", "own:look_back:"):
        if text.startswith(prefix):
            matter = text[len(prefix):]
            return (
                _ref_matches_rel_key(matter, rel_key)
                or matter in person_matter_ids
                or f"plan:{matter}" in person_matter_ids
            )
    return False


def _wake_chosen_targets_person(record: dict[str, Any], rel_key: str, person_matter_ids: set[str]) -> bool:
    """True when a wake entry's chosen target or matter was ``rel_key``."""
    message = record.get("message")
    if isinstance(message, dict) and _matches_rel_key(message.get("to"), rel_key):
        return True
    if _matches_rel_key(record.get("reflected_session"), rel_key):
        return True
    decision = record.get("decision")
    chosen = decision.get("selected_intention") if isinstance(decision, dict) else None
    if not isinstance(chosen, dict):
        return False
    cid = str(chosen.get("id") or "")
    kind = str(chosen.get("kind") or "")
    refs = [str(ref) for ref in (chosen.get("evidence_refs") or ())]
    if _option_targets_rel_key(cid, rel_key, person_matter_ids):
        return True
    if kind == "reflect":
        backlog_refs = [ref for ref in refs if ref.startswith("backlog:")]
        return bool(
            backlog_refs
            and all(_ref_matches_rel_key(ref, rel_key) or ref in person_matter_ids for ref in backlog_refs)
        )
    return any(_ref_matches_rel_key(ref, rel_key) or ref in person_matter_ids for ref in refs)


def _redact_backlog_lines(
    text: str,
    backlog_contents: set[str],
    session_keys: set[str],
    rel_key: str,
) -> str:
    if not text:
        return text
    out: list[str] = []
    for line in text.splitlines():
        if (
            line in backlog_contents
            or any(sk and sk in line for sk in session_keys)
            or (rel_key and rel_key in line)
        ):
            out.append(REDACTED_PERSON)
        else:
            out.append(line)
    return "\n".join(out)


def _scrub_self_state_json(
    raw: Any,
    rel_key: str,
    identifiers: set[str],
) -> tuple[Any, bool]:
    if not isinstance(raw, str) or not raw:
        return raw, False
    try:
        state = json.loads(raw)
    except ValueError:
        return raw, False
    if not isinstance(state, dict):
        return raw, False
    attitudes = state.get("attitudes")
    if not isinstance(attitudes, dict):
        return raw, False
    changed = False
    for key in list(attitudes.keys()):
        if key in identifiers or _matches_rel_key(key, rel_key):
            entry = attitudes.pop(key)
            if isinstance(entry, dict) and isinstance(entry.get("reasons"), list):
                entry = {**entry, "reasons": [REDACTED_PERSON for _ in entry["reasons"]]}
            attitudes[REDACTED_PERSON] = entry
            changed = True
    if not changed:
        return raw, False
    return json.dumps(state, sort_keys=True, ensure_ascii=False), True


def _scrub_wake_row(
    row: sqlite3.Row,
    rel_key: str,
    user_id: str,
) -> tuple[bool, bool, dict[str, Any]]:
    """Inspect one ``own_activity`` row for ``rel_key``.

    Returns ``(delete_row, changed, column_updates)``. A wake whose chosen target
    or matter was ``rel_key`` is deleted; any other wake that listed ``rel_key``
    replaces that person's identifiers and name with :data:`REDACTED_PERSON`
    while preserving all structure, option counts, and numbers.
    """
    try:
        record = json.loads(row["record"])
    except (TypeError, ValueError):
        return False, False, {}
    if not isinstance(record, dict):
        return False, False, {}
    counterfactual = None
    if row["counterfactual"]:
        try:
            counterfactual = json.loads(row["counterfactual"])
        except (TypeError, ValueError):
            counterfactual = None

    session_keys: set[str] = set()
    person_names: set[str] = set()
    person_matter_ids: set[str] = set()
    matter_id_map: dict[str, str] = {}
    backlog_contents: set[str] = set()

    people = record.get("people")
    if isinstance(people, list):
        for item in people:
            if isinstance(item, dict) and _matches_rel_key(item.get("key"), rel_key):
                session_keys.add(str(item["key"]))
                if item.get("name"):
                    person_names.add(str(item["name"]))

    agenda = record.get("agenda")
    # Reserve existing agenda IDs, including placeholders left by another wipe.
    used_matter_ids = {
        str(item["id"]) for item in agenda if isinstance(item, dict) and item.get("id")
    } if isinstance(agenda, list) else set()

    def _register_matter_id(mid: str) -> str:
        if mid not in matter_id_map:
            base = placeholder = _redact_matter_id(mid)
            n = 1
            while placeholder in used_matter_ids:
                n += 1
                placeholder = f"{base}:{n}"
            matter_id_map[mid] = placeholder
            used_matter_ids.add(placeholder)
        return matter_id_map[mid]

    if isinstance(agenda, list):
        for item in agenda:
            if not isinstance(item, dict):
                continue
            if _matches_rel_key(item.get("person"), rel_key) or _ref_matches_rel_key(item.get("id"), rel_key):
                if item.get("person"):
                    session_keys.add(str(item["person"]))
                mid = str(item.get("id") or "")
                if mid:
                    person_matter_ids.add(mid)
                    _register_matter_id(mid)
                if item.get("kind") == "backlog" and item.get("content"):
                    backlog_contents.add(str(item["content"]))

    redacted_plan_ids: dict[str, str] = {}

    def _register_plan_id(pid: str) -> str:
        if pid in redacted_plan_ids:
            return redacted_plan_ids[pid]
        n = len(redacted_plan_ids) + 1
        placeholder = REDACTED_PERSON if n == 1 else f"{REDACTED_PERSON}:{n}"
        redacted_plan_ids[pid] = placeholder
        person_matter_ids.add(pid)
        person_matter_ids.add(f"plan:{pid}")
        matter_id_map[pid] = placeholder
        matter_id_map[f"plan:{pid}"] = f"plan:{placeholder}"
        return placeholder

    plan_records = record.get("plans")
    if isinstance(plan_records, list):
        for item in plan_records:
            if not isinstance(item, dict):
                continue
            if _matches_rel_key(item.get("rel_key"), rel_key) or _matches_rel_key(item.get("session_key"), rel_key):
                if item.get("session_key"):
                    session_keys.add(str(item["session_key"]))
                pid = str(item.get("id") or "")
                if pid:
                    _register_plan_id(pid)

    plan_events = record.get("plan_events")
    if isinstance(plan_events, list):
        for ev in plan_events:
            if not isinstance(ev, dict):
                continue
            if _matches_rel_key(ev.get("rel_key"), rel_key):
                if ev.get("rel_key"):
                    session_keys.add(str(ev["rel_key"]))
                ev_pid = str(ev.get("plan_id") or "")
                if ev_pid:
                    _register_plan_id(ev_pid)

    def _collect_from_proposal(prop: Any) -> None:
        if not isinstance(prop, dict):
            return
        pid = str(prop.get("id") or "")
        if pid.startswith("own:contact:"):
            target, _, rest = pid[len("own:contact:"):].partition("|")
            if _matches_rel_key(target, rel_key):
                session_keys.add(target)
                if rest and (
                    _ref_matches_rel_key(rest, rel_key)
                    or (user_id and (rest == f"follow_up:{user_id}" or rest.startswith(f"follow_up:{user_id}:")))
                ):
                    person_matter_ids.add(rest)
                    _register_matter_id(rest)
        for ref in prop.get("evidence_refs") or ():
            text = str(ref or "")
            if _ref_matches_rel_key(text, rel_key):
                person_matter_ids.add(text)
                _register_matter_id(text)
                for prefix in ("person:", "grievance:", "backlog:session:"):
                    if text.startswith(prefix):
                        session_keys.add(text[len(prefix):])
                        break
                plan_id = str(prop.get("plan_id") or "")
                if plan_id:
                    _register_plan_id(plan_id)

    decision = record.get("decision")
    if isinstance(decision, dict):
        for prop in decision.get("proposals") or ():
            _collect_from_proposal(prop)
        _collect_from_proposal(decision.get("selected_intention"))

    if _wake_chosen_targets_person(record, rel_key, person_matter_ids):
        return True, True, {}

    identifiers = set(person_names)
    if user_id:
        identifiers.add(user_id)

    has_direct_ref = bool(session_keys or person_matter_ids)
    if not has_direct_ref:
        # Check if counterfactual or options still mention rel_key directly (e.g. truncated record).
        for opt in record.get("options") or ():
            if isinstance(opt, dict) and _option_targets_rel_key(opt.get("id"), rel_key, person_matter_ids):
                has_direct_ref = True
                break
    personality = decision.get("personality") if isinstance(decision, dict) else None
    new_self_state, self_state_changed = (
        _scrub_self_state_json(personality.get("self_state_json"), rel_key, identifiers)
        if isinstance(personality, dict)
        else (None, False)
    )
    if not has_direct_ref and not self_state_changed:
        return False, False, {}

    def _rewrite_ref(ref: str) -> str:
        if ref in matter_id_map:
            return matter_id_map[ref]
        if _ref_matches_rel_key(ref, rel_key):
            return _register_matter_id(ref)
        if ref in session_keys or _matches_rel_key(ref, rel_key):
            return REDACTED_PERSON
        return ref

    def _rewrite_option_id(option_id: str) -> str:
        if option_id.startswith("own:contact:"):
            target, sep, rest = option_id[len("own:contact:"):].partition("|")
            if _matches_rel_key(target, rel_key) or target in session_keys:
                return f"own:contact:{REDACTED_PERSON}{sep}{_rewrite_ref(rest) if rest else rest}"
        for prefix in ("own:pursue:", "own:continue_plan:", "own:drop_plan:", "own:look_back:"):
            if option_id.startswith(prefix):
                matter = option_id[len(prefix):]
                rewritten = _rewrite_ref(matter)
                if rewritten != matter:
                    return f"{prefix}{rewritten}"
        return option_id

    if isinstance(people, list):
        for item in people:
            if isinstance(item, dict) and _matches_rel_key(item.get("key"), rel_key):
                item["key"] = REDACTED_PERSON
                item["name"] = REDACTED_PERSON

    if isinstance(agenda, list):
        for item in agenda:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "")
            if _matches_rel_key(item.get("person"), rel_key) or mid in person_matter_ids or _ref_matches_rel_key(mid, rel_key):
                if item.get("person"):
                    item["person"] = REDACTED_PERSON
                if mid:
                    item["id"] = _rewrite_ref(mid)
                item["content"] = REDACTED_PERSON
                if isinstance(item.get("refs"), list):
                    item["refs"] = [_rewrite_ref(str(r)) for r in item["refs"]]

    if isinstance(plan_records, list):
        for item in plan_records:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or "")
            if (
                _matches_rel_key(item.get("rel_key"), rel_key)
                or _matches_rel_key(item.get("session_key"), rel_key)
                or pid in person_matter_ids
            ):
                if pid:
                    item["id"] = _rewrite_ref(pid)
                item["rel_key"] = REDACTED_PERSON
                if item.get("session_key"):
                    item["session_key"] = REDACTED_PERSON
                item["goal"] = REDACTED_PERSON

    if isinstance(plan_events, list):
        for ev in plan_events:
            if not isinstance(ev, dict):
                continue
            ev_pid = str(ev.get("plan_id") or "")
            if (
                (ev_pid and (ev_pid in person_matter_ids or f"plan:{ev_pid}" in person_matter_ids))
                or _matches_rel_key(ev.get("rel_key"), rel_key)
            ):
                if ev_pid:
                    ev["plan_id"] = _rewrite_ref(ev_pid)
                for field in ("goal", "basis_quote", "description"):
                    if ev.get(field):
                        ev[field] = REDACTED_PERSON
                if ev.get("chosen_instead"):
                    ev["chosen_instead"] = _rewrite_option_id(str(ev["chosen_instead"]))
                if ev.get("rel_key"):
                    ev["rel_key"] = REDACTED_PERSON

    if isinstance(record.get("options"), list):
        for opt in record["options"]:
            if isinstance(opt, dict) and opt.get("id"):
                opt["id"] = _rewrite_option_id(str(opt["id"]))

    def _rewrite_proposal(prop: Any) -> bool:
        if not isinstance(prop, dict):
            return False
        pid = str(prop.get("id") or "")
        new_pid = _rewrite_option_id(pid)
        old_refs = [str(r) for r in (prop.get("evidence_refs") or ())]
        new_refs = [_rewrite_ref(r) for r in old_refs]
        raw_plan_id = str(prop.get("plan_id") or "")
        new_plan_id = _rewrite_ref(raw_plan_id) if raw_plan_id else ""
        if new_pid != pid or new_plan_id != raw_plan_id:
            prop["id"] = new_pid
            prop["content"] = REDACTED_PERSON
            prop["evidence_refs"] = new_refs
            if raw_plan_id:
                prop["plan_id"] = new_plan_id
            return True
        if new_refs != old_refs:
            prop["evidence_refs"] = new_refs
            prop["content"] = _redact_backlog_lines(
                str(prop.get("content") or ""), backlog_contents, session_keys, rel_key,
            )
            return True
        return False

    new_user_input = str(row["user_input"] or "")
    if isinstance(decision, dict):
        for prop in decision.get("proposals") or ():
            _rewrite_proposal(prop)
        chosen = decision.get("selected_intention")
        if _rewrite_proposal(chosen) and isinstance(chosen, dict):
            record["input"] = str(chosen.get("content") or "")
            new_user_input = record["input"]
        elif isinstance(record.get("input"), str) and record["input"]:
            cleaned_input = _redact_backlog_lines(record["input"], backlog_contents, session_keys, rel_key)
            if cleaned_input != record["input"]:
                record["input"] = cleaned_input
                new_user_input = cleaned_input
        if isinstance(decision.get("proposal_utilities"), list):
            decision["proposal_utilities"] = [
                [_rewrite_option_id(str(pair[0])), pair[1]]
                if isinstance(pair, list) and len(pair) == 2
                else pair
                for pair in decision["proposal_utilities"]
            ]
        if isinstance(decision.get("alternatives"), list):
            decision["alternatives"] = [
                [[_rewrite_option_id(str(item)) for item in pair[0]], pair[1]]
                if isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], list)
                else pair
                for pair in decision["alternatives"]
            ]
        if isinstance(decision.get("evidence_refs"), list):
            decision["evidence_refs"] = [_rewrite_ref(str(r)) for r in decision["evidence_refs"]]
        if self_state_changed and isinstance(personality, dict):
            personality["self_state_json"] = new_self_state

    if isinstance(counterfactual, dict):
        for branch in ("with_noise", "without_noise"):
            section = counterfactual.get(branch)
            if isinstance(section, dict) and section.get("selected_intention"):
                section["selected_intention"] = _rewrite_option_id(str(section["selected_intention"]))
        if isinstance(counterfactual.get("changes"), list):
            for change in counterfactual["changes"]:
                if isinstance(change, dict) and change.get("what") == "intention":
                    for key in ("with_noise", "without_noise"):
                        if change.get(key):
                            change[key] = _rewrite_option_id(str(change[key]))

    def _scrub_text_tokens(text: str) -> str:
        updated = text
        tokens = set(session_keys) | set(redacted_plan_ids.keys())
        if rel_key:
            tokens.add(rel_key)
        if backlog_contents:
            tokens |= identifiers
        for token in sorted(tokens, key=len, reverse=True):
            if token and token in updated:
                updated = updated.replace(token, REDACTED_PERSON)
        return updated

    new_thought = _scrub_text_tokens(str(row["thought"] or ""))
    if isinstance(record.get("thought"), dict) and isinstance(record["thought"].get("text"), str):
        record["thought"]["text"] = _scrub_text_tokens(record["thought"]["text"])

    updates: dict[str, Any] = {
        "user_input": new_user_input,
        "thought": new_thought,
        "record": _dumps(record),
        "counterfactual": _dumps(counterfactual) if counterfactual is not None else row["counterfactual"],
    }
    return False, True, updates


class StudyLog:
    """SQLite store of study entries; safe to open from several sessions at once.

    The log is the owner's diagnostic copy. Nothing it does may break, block or
    noticeably delay a turn: a file that cannot be opened or written is replaced
    by an in-memory log (and the reason logged), a busy file skips the write, and
    anything that cannot be serialised is stored as text.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self.degraded = False
        self._lock = threading.RLock()
        try:
            self._conn = self._open(db_path)
        except Exception:
            log.exception("Study log %s could not be opened; keeping this session's entries in memory", db_path)
            self.degraded = True
            self.db_path = ":memory:"
            self._conn = self._open(":memory:")

    @staticmethod
    def _open(db_path: str) -> sqlite3.Connection:
        conn = sqlite3.connect(db_path, check_same_thread=False, timeout=1)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=1000")
            if db_path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL")
            ensure_schema_version(conn)
            conn.execute(f"CREATE TABLE IF NOT EXISTS entries ({_COLUMNS})")
            have = {row["name"] for row in conn.execute("PRAGMA table_info(entries)")}
            for column in _ADDED_COLUMNS:
                if column not in have:
                    try:
                        conn.execute(f"ALTER TABLE entries ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
                    except sqlite3.OperationalError as error:
                        if "duplicate column" not in str(error):   # another session added it meanwhile
                            raise
            for column in _ADDED_INT_COLUMNS:
                if column not in have:
                    try:
                        conn.execute(f"ALTER TABLE entries ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")
                    except sqlite3.OperationalError as error:
                        if "duplicate column" not in str(error):   # another session added it meanwhile
                            raise
            conn.execute("CREATE INDEX IF NOT EXISTS idx_study_entries_created ON entries (created_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_study_entries_kind ON entries (kind, created_at DESC)")
            conn.commit()
        except Exception:
            conn.close()
            raise
        return conn

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                log.exception("Study log close failed")

    def _degrade(self) -> None:
        with self._lock:
            if self.degraded:
                return
            self.degraded = True
            try:
                self._conn.close()
            except Exception:
                pass
            self.db_path = ":memory:"
            self._conn = self._open(":memory:")

    # ------------------------------------------------------------------
    # Writing (the pipeline's only use of this store)
    # ------------------------------------------------------------------

    def begin(self, *, person: str, turn_id: str, user_input: str, decision: dict,
              counterfactual: dict | None, source: str = "", relationship: str = "") -> str:
        """Write the committed decision before any work runs; returns the entry id ("" if it could not be)."""
        try:
            entry_id = uuid.uuid4().hex
            now = time.time()
            declined, self_initiated = _flags(decision)
            held_back, misled = _openness_flags(decision)
            self_acted = _self_acted_flag(decision)
            kind = OWN_ACTIVITY if decision.get("scope") == "self" else CHAT_TURN
            changed = None if not counterfactual or not counterfactual.get("available") \
                else int(bool(counterfactual.get("noise_changed_outcome")))
            params = (entry_id, kind, person, turn_id, now, now, user_input, int(declined), int(self_initiated),
                      changed, _dumps({"input": user_input, "decision": decision}),
                      _dumps(counterfactual) if counterfactual is not None else None, source, relationship,
                      str(decision.get("openness") or ""), int(held_back), int(misled), int(self_acted))
        except Exception:
            log.exception("Study entry could not be prepared")
            return ""
        done = self._write(
            "INSERT INTO entries (entry_id, kind, person, turn_id, created_at, updated_at, status, user_input,"
            " reply, declined, self_initiated, noise_changed, record, counterfactual, source, relationship,"
            " openness, held_back, misled, self_acted)"
            " VALUES (?, ?, ?, ?, ?, ?, 'committed', ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", params)
        return entry_id if done else ""

    def think(self, entry_id: str, thought: dict) -> None:
        """Keep the private thought of an entry: its text when one was written, and always its status.

        Written as soon as the thought is known, so a turn that fails later
        still leaves what the character thought.
        """
        if not entry_id:
            return
        try:
            params = (time.time(), str(thought.get("text") or ""), str(thought.get("status") or ""),
                      str(thought.get("reason") or ""), entry_id)
        except Exception:
            log.exception("Study thought could not be prepared")
            return
        self._write("UPDATE entries SET updated_at = ?, thought = ?, thought_status = ?, thought_reason = ?"
                    " WHERE entry_id = ?", params)

    def complete(self, entry_id: str, record: dict) -> None:
        """Attach the full record once the turn has been delivered."""
        if not entry_id:
            return
        try:
            decision = record.get("decision") or {}
            declined, self_initiated = _flags(decision)
            held_back, misled = _openness_flags(decision)
            self_acted = _self_acted_flag(decision, record)
            params = (time.time(), str(record.get("delivered") or ""), int(declined), int(self_initiated),
                      int(held_back), int(misled), int(self_acted), _dumps(record), entry_id)
        except Exception:
            log.exception("Study entry could not be completed")
            return
        self._write("UPDATE entries SET status = 'complete', updated_at = ?, reply = ?, declined = ?,"
                    " self_initiated = ?, held_back = ?, misled = ?, self_acted = ?, record = ? WHERE entry_id = ?",
                    params)

    def note(self, *, kind: str, person: str, record: dict, source: str = "", relationship: str = "",
             entry_id: str | None = None) -> str:
        """A complete entry that belongs to no turn; returns its id ("" if it could not be written)."""
        try:
            entry_id = entry_id or uuid.uuid4().hex
            now = time.time()
            params = (entry_id, kind, person, now, now, _dumps(record), source, relationship)
        except Exception:
            log.exception("Study note could not be prepared")
            return ""
        done = self._write(
            "INSERT INTO entries (entry_id, kind, person, created_at, updated_at, status, record, source, relationship)"
            " VALUES (?, ?, ?, ?, ?, 'complete', ?, ?, ?) ON CONFLICT(entry_id) DO NOTHING", params)
        return entry_id if done else ""

    def _write(self, sql: str, params: tuple) -> bool:
        for attempt in (1, 2):
            try:
                with self._lock:
                    self._conn.execute(sql, params)
                    self._conn.commit()
                return True
            except sqlite3.OperationalError as error:
                if "locked" in str(error) or "busy" in str(error):
                    log.warning("Study log is busy; this write is skipped")
                    return False
                if attempt == 1:
                    log.exception("Study log write failed; keeping this session's entries in memory")
                    self._degrade()
            except Exception:
                if attempt == 1:
                    log.exception("Study log write failed; keeping this session's entries in memory")
                    self._degrade()
        return False

    def scrub_person(
        self,
        relationship: str,
        *,
        rel_key: str = "",
        person_name: str = "",
    ) -> dict[str, int]:
        """Remove a wiped person's entries and scrub their references from shared wake/testing entries.

        - All entries stored under ``relationship`` are deleted.
        - Own-life wake entries whose chosen target or matter was ``rel_key`` are deleted.
        - Other own-life wake entries that listed ``rel_key`` in ``people``, ``agenda``,
          ``options``, ``decision``, or ``counterfactual`` keep their structure and numbers
          with that person's identifiers and name replaced by :data:`REDACTED_PERSON`.
        - Testing entries naming a ``session_key`` under ``rel_key`` replace it with
          :data:`REDACTED_PERSON`.
        """
        if not relationship and not rel_key:
            return {"deleted": 0, "redacted": 0}
        user_id = person_name or (rel_key.partition(":")[2] if ":" in rel_key else "")
        with self._lock:
            deleted = 0
            redacted = 0
            if relationship:
                deleted += self._conn.execute(
                    "DELETE FROM entries WHERE relationship = ?", (relationship,),
                ).rowcount
            if rel_key:
                wake_rows = self._conn.execute(
                    "SELECT entry_id, user_input, thought, record, counterfactual"
                    " FROM entries WHERE kind = ?",
                    (OWN_ACTIVITY,),
                ).fetchall()
                to_delete: list[tuple[str]] = []
                to_update: list[tuple[str, str, str, Any, str]] = []
                for row in wake_rows:
                    should_delete, changed, updates = _scrub_wake_row(row, rel_key, user_id)
                    if should_delete:
                        to_delete.append((row["entry_id"],))
                    elif changed:
                        to_update.append((
                            updates["user_input"],
                            updates["thought"],
                            updates["record"],
                            updates["counterfactual"],
                            row["entry_id"],
                        ))
                if to_delete:
                    deleted += self._conn.executemany(
                        "DELETE FROM entries WHERE entry_id = ?", to_delete,
                    ).rowcount
                if to_update:
                    self._conn.executemany(
                        "UPDATE entries SET user_input = ?, thought = ?, record = ?, counterfactual = ?"
                        " WHERE entry_id = ?",
                        to_update,
                    )
                    redacted += len(to_update)

                testing_rows = self._conn.execute(
                    "SELECT entry_id, record FROM entries WHERE kind = ?", (TESTING,),
                ).fetchall()
                testing_updates: list[tuple[str, str]] = []
                for row in testing_rows:
                    try:
                        rec = json.loads(row["record"])
                    except (TypeError, ValueError):
                        continue
                    if isinstance(rec, dict) and _matches_rel_key(rec.get("session_key"), rel_key):
                        rec["session_key"] = REDACTED_PERSON
                        testing_updates.append((_dumps(rec), row["entry_id"]))
                if testing_updates:
                    self._conn.executemany(
                        "UPDATE entries SET record = ? WHERE entry_id = ?",
                        testing_updates,
                    )
                    redacted += len(testing_updates)
                # What learning cycles recorded about the person (ties, resonance terms) in any entry.
                tie_updates: list[tuple[str, str]] = []
                for row in self._conn.execute(
                        """SELECT entry_id, kind, record FROM entries
                           WHERE kind = 'learning_cycle' OR EXISTS (
                               SELECT 1 FROM json_tree(CASE WHEN json_valid(entries.record) THEN entries.record ELSE '{}' END)
                               WHERE key = 'person' AND value = ?)""", (rel_key,)).fetchall():
                    try:
                        rec = json.loads(row["record"])
                    except (TypeError, ValueError):
                        continue
                    cycle = rec.get("learning_cycle") if isinstance(rec, dict) else None
                    if cycle is not None and learning_cycle_names(cycle, rel_key, relationship):
                        if row["kind"] == OWN_ACTIVITY:
                            del rec["learning_cycle"]
                            tie_updates.append((_dumps(rec), row["entry_id"]))
                        else:
                            deleted += self._conn.execute("DELETE FROM entries WHERE entry_id = ?", (row["entry_id"],)).rowcount
                    elif redact_person_ties(rec, rel_key):
                        tie_updates.append((_dumps(rec), row["entry_id"]))
                if tie_updates:
                    self._conn.executemany("UPDATE entries SET record = ? WHERE entry_id = ?", tie_updates)
                    already = {item[-1] for item in (*to_update, *testing_updates)}
                    redacted += sum(1 for _, entry_id in tie_updates if entry_id not in already)
            self._conn.commit()
            return {"deleted": int(deleted), "redacted": int(redacted)}

    def delete_relationship(
        self,
        relationship: str,
        *,
        rel_key: str = "",
        person_name: str = "",
    ) -> int:
        """Remove every entry of one relationship (a user's data wipe); returns how many were deleted."""
        return self.scrub_person(relationship, rel_key=rel_key, person_name=person_name)["deleted"]

    # ------------------------------------------------------------------
    # Reading (owner interface and tests only)
    # ------------------------------------------------------------------

    def entries(self, *, filters: Iterable[str] = (), kind: str = "", person: str = "",
                limit: int = 50, offset: int = 0, before: tuple[float, int] | None = None,
                full: bool = False) -> list[dict]:
        """Newest first. ``filters`` are names from ``declined``, ``self_initiated``, ``noise_changed``,
        ``held_back`` and ``misled``.

        ``before`` is a cursor ``(created_at, rowid)``: only entries older than it. Each summary
        carries its own ``cursor`` for the next page.
        """
        where, params = self._where(filters, kind, person)
        if before is not None:
            where += (" AND " if where else " WHERE ") + "(created_at < ? OR (created_at = ? AND rowid < ?))"
            params = (*params, before[0], before[0], before[1])
        columns = ("*" if full else ", ".join(_SUMMARY_FIELDS)) + ", rowid AS _rowid"
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {columns} FROM entries{where} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (*params, max(1, int(limit)), max(0, int(offset)))).fetchall()
        return [self._row(row, full) for row in rows]

    def count(self, *, filters: Iterable[str] = (), kind: str = "", person: str = "") -> int:
        where, params = self._where(filters, kind, person)
        with self._lock:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM entries{where}", params).fetchone()[0])

    def delivery_counts(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        limit: int | None = None,
        filters: Iterable[str] = (),
        kind: str = CHAT_TURN,
        person: str = "",
    ) -> dict[str, Any]:
        """Count delivery outcomes over a chosen span of turns. Makes no model call.

        Handles entries stored before Round D (without ``expression_delivery.cause``
        or ``review_unavailable``) by inferring sensibly from stored review records.
        """
        where, params = self._where(filters, kind, person)
        extra_clauses: list[str] = []
        extra_params: list[Any] = list(params)
        if since is not None:
            extra_clauses.append("created_at >= ?")
            extra_params.append(float(since))
        if until is not None:
            extra_clauses.append("created_at <= ?")
            extra_params.append(float(until))
        if extra_clauses:
            where += (" AND " if where else " WHERE ") + " AND ".join(extra_clauses)
        sql = f"SELECT created_at, status, reply, record FROM entries{where} ORDER BY created_at DESC, rowid DESC"
        if limit is not None:
            sql += " LIMIT ?"
            extra_params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(extra_params)).fetchall()

        counts = {
            "chosen_silence": 0,
            "delivered": 0,
            "delivered_degraded": 0,
            "expression_failure": 0,
            "backend_failure": 0,
            "reviews_unavailable_but_sent": 0,
            "unfinished": 0,
            "other": 0,
        }
        by_cause = {cause: 0 for cause in EXPRESSION_FAILURE_CAUSES}
        earliest_at = float(rows[-1]["created_at"]) if rows else None
        latest_at = float(rows[0]["created_at"]) if rows else None

        for row in rows:
            try:
                record = json.loads(row["record"])
            except (TypeError, ValueError):
                record = {}
            if not isinstance(record, dict):
                record = {}
            outcome = str(record.get("delivery_outcome") or "")
            delivery = record.get("expression_delivery")
            delivery_dict = delivery if isinstance(delivery, dict) else {}
            reviews = record.get("expression_reviews")
            reviews_list = reviews if isinstance(reviews, list) else []
            decision = record.get("decision")
            decision_dict = decision if isinstance(decision, dict) else {}
            reply_text = str(row["reply"] or record.get("delivered") or "")

            if row["status"] != "complete" and not outcome:
                counts["unfinished"] += 1
                continue

            if outcome == "chosen_silence":
                counts["chosen_silence"] += 1
            elif outcome in ("delivered", "delivered_uncertain"):
                counts["delivered"] += 1
                if _review_was_unavailable_when_sent(delivery_dict):
                    counts["reviews_unavailable_but_sent"] += 1
            elif outcome == "delivered_degraded":
                counts["delivered_degraded"] += 1
                if _review_was_unavailable_when_sent(delivery_dict):
                    counts["reviews_unavailable_but_sent"] += 1
            elif outcome == "expression_failure":
                counts["expression_failure"] += 1
                cause = _infer_expression_failure_cause(delivery_dict, reviews_list)
                by_cause[cause] += 1
            elif outcome == "backend_failure":
                counts["backend_failure"] += 1
            elif not outcome:
                # Pre-delivery_outcome legacy entry.
                if reply_text.strip():
                    counts["delivered"] += 1
                    if _review_was_unavailable_when_sent(delivery_dict):
                        counts["reviews_unavailable_but_sent"] += 1
                elif decision_dict.get("chosen_silence"):
                    counts["chosen_silence"] += 1
                else:
                    counts["other"] += 1
            elif record.get("empty_kind") == "chosen_silence" or outcome == "own_message_not_sent":
                counts["chosen_silence"] += 1
            else:
                counts["other"] += 1

        return {
            "total": len(rows),
            "span": {
                "since": since,
                "until": until,
                "limit": limit,
                "kind": kind,
                "person": person,
                "filters": list(filters),
                "earliest_at": earliest_at,
                "latest_at": latest_at,
            },
            "chosen_silence": counts["chosen_silence"],
            "delivered": counts["delivered"],
            "delivered_degraded": counts["delivered_degraded"],
            "expression_failure": counts["expression_failure"],
            "expression_failure_by_cause": by_cause,
            "backend_failure": counts["backend_failure"],
            "reviews_unavailable_but_sent": counts["reviews_unavailable_but_sent"],
            "unfinished": counts["unfinished"],
            "other": counts["other"],
        }

    def get(self, entry_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT *, rowid AS _rowid FROM entries WHERE entry_id = ?", (entry_id,)).fetchone()
        return self._row(row, True) if row else None

    def latest(self, *, person: str = "", kind: str = "") -> dict | None:
        found = self.entries(person=person, kind=kind, limit=1, full=True)
        return found[0] if found else None

    def for_turn(self, source: str, turn_id: str) -> dict | None:
        """The entry one pipeline wrote for one of its own turns."""
        with self._lock:
            row = self._conn.execute(
                "SELECT *, rowid AS _rowid FROM entries WHERE source = ? AND turn_id = ?"
                " ORDER BY rowid DESC LIMIT 1", (source, turn_id)).fetchone()
        return self._row(row, True) if row else None

    @staticmethod
    def _where(filters: Iterable[str], kind: str, person: str) -> tuple[str, tuple]:
        clauses, params = [], []
        for name in filters:
            if name not in _FILTERS:
                raise ValueError(f"Unknown study filter: {name}")
            clauses.append(_FILTERS[name])
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if person:
            clauses.append("person = ?")
            params.append(person)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", tuple(params)

    @staticmethod
    def _row(row: sqlite3.Row, full: bool) -> dict:
        item: dict[str, Any] = {key: row[key] for key in _SUMMARY_FIELDS}
        item["cursor"] = [row["created_at"], row["_rowid"]]
        for key in ("declined", "self_initiated", "self_acted"):
            item[key] = bool(item[key])
        item["held_back"] = bool(item["held_back"]) or item["openness"] == "hold_back"
        item["misled"] = bool(item["misled"]) or item["openness"] == "mislead"
        item["noise_changed"] = None if item["noise_changed"] is None else bool(item["noise_changed"])
        if full:
            item["updated_at"] = row["updated_at"]
            item["record"] = json.loads(row["record"])
            item["counterfactual"] = json.loads(row["counterfactual"]) if row["counterfactual"] else None
            item["migrated"] = bool(row["source_key"])
            item["relationship"] = row["relationship"]
        return item

    # ------------------------------------------------------------------
    # One-time move of old records out of relationship memory
    # ------------------------------------------------------------------

    def migrate_relationship_records(self, relationship, origin: str, scope: str = "") -> int:
        """Move decision records out of a relationship database; returns how many entries were added.

        Done in batches: each batch is copied and committed here, then retired there.
        A turn record takes the latest earlier unconsumed committed record with the same
        key, so a repeated key never overwrites or mispairs; committed records left
        unpaired are copied on their own. A row is deleted only after its content was
        copied (``INSERT OR IGNORE`` under ``migrated:<origin>:<row id>``), so repeating
        it, or stopping between steps or batches, loses and duplicates nothing.
        """
        added = 0
        while True:
            turns = relationship.legacy_turn_rows(MIGRATION_BATCH)
            if not turns:
                break
            consumed: list[int] = []
            entries = []
            for row in turns:
                partner = relationship.legacy_partner(row, consumed)
                entries.append(self._legacy_entry(origin, scope, row, partner))
                consumed.append(row["id"])
                if partner is not None:
                    consumed.append(partner["id"])
            added += self._copy(entries)
            relationship.retire_decision_events(turns, consumed)
        while True:
            lone = relationship.legacy_committed_rows(MIGRATION_BATCH)
            if not lone:
                break
            added += self._copy([self._legacy_entry(origin, scope, None, row) for row in lone])
            relationship.retire_decision_events(lone, [row["id"] for row in lone])
        return added

    def _copy(self, entries: list[tuple]) -> int:
        with self._lock:
            cursor = self._conn.executemany(
                "INSERT OR IGNORE INTO entries (entry_id, kind, person, turn_id, created_at, updated_at, status,"
                " user_input, reply, declined, self_initiated, noise_changed, record, counterfactual, source_key,"
                " relationship)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?)", entries)
            self._conn.commit()
            return cursor.rowcount

    @staticmethod
    def _legacy_entry(origin: str, scope: str, complete: Any, committed: Any) -> tuple:
        row = complete if complete is not None else committed
        try:
            record = json.loads(row["summary"])
            if not isinstance(record, dict):
                raise ValueError("not a record")
        except (TypeError, ValueError):
            record = {"unreadable": str(row["summary"])}
        decision = record.get("decision") or {}
        if complete is None:
            record = {"input": record.get("input", ""), "decision": decision}
        declined, self_initiated = _flags(decision if isinstance(decision, dict) else {})
        turn_id = str(row["related_key"]).removeprefix("decision:")
        return (uuid.uuid4().hex, OWN_ACTIVITY if isinstance(decision, dict) and decision.get("scope") == "self"
                else CHAT_TURN,
                row["source_person"], turn_id, row["created_at"], row["created_at"],
                "complete" if complete is not None else "committed",
                str(record.get("input") or ""), str(record.get("delivered") or ""),
                int(declined), int(self_initiated), _dumps(record), f"migrated:{origin}:{row['id']}", scope)
