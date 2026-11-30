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
from core.schema import ensure_schema_version

log = logging.getLogger("openrook.study_log")

CHAT_TURN = "chat_turn"
OWN_ACTIVITY = "own_activity"
DEVELOPMENT = "development"   # development that happened outside a turn (a session's end)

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
    thought TEXT NOT NULL DEFAULT '',
    thought_status TEXT NOT NULL DEFAULT '',
    thought_reason TEXT NOT NULL DEFAULT ''
"""
# Columns added after the first version of the table. An older file gets them on opening, and
# its entries keep the empty default: no openness was chosen and no thought was asked for then.
_ADDED_COLUMNS = ("source", "relationship", "openness", "thought", "thought_status", "thought_reason")

_SUMMARY_FIELDS = ("entry_id", "kind", "person", "turn_id", "created_at", "status", "user_input", "reply",
                   "declined", "self_initiated", "noise_changed", "openness", "thought", "thought_status",
                   "thought_reason")
MIGRATION_BATCH = 300
_FILTERS = {"declined": "declined = 1", "self_initiated": "self_initiated = 1", "noise_changed": "noise_changed = 1",
            "held_back": "openness = 'hold_back'", "misled": "openness = 'mislead'"}
FILTER_NAMES = tuple(_FILTERS)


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
            kind = OWN_ACTIVITY if decision.get("scope") == "self" else CHAT_TURN
            changed = None if not counterfactual or not counterfactual.get("available") \
                else int(bool(counterfactual.get("noise_changed_outcome")))
            params = (entry_id, kind, person, turn_id, now, now, user_input, int(declined), int(self_initiated),
                      changed, _dumps({"input": user_input, "decision": decision}),
                      _dumps(counterfactual) if counterfactual is not None else None, source, relationship,
                      str(decision.get("openness") or ""))
        except Exception:
            log.exception("Study entry could not be prepared")
            return ""
        done = self._write(
            "INSERT INTO entries (entry_id, kind, person, turn_id, created_at, updated_at, status, user_input,"
            " reply, declined, self_initiated, noise_changed, record, counterfactual, source, relationship,"
            " openness)"
            " VALUES (?, ?, ?, ?, ?, ?, 'committed', ?, '', ?, ?, ?, ?, ?, ?, ?, ?)", params)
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
            declined, self_initiated = _flags(record.get("decision") or {})
            params = (time.time(), str(record.get("delivered") or ""), int(declined), int(self_initiated),
                      _dumps(record), entry_id)
        except Exception:
            log.exception("Study entry could not be completed")
            return
        self._write("UPDATE entries SET status = 'complete', updated_at = ?, reply = ?, declined = ?,"
                    " self_initiated = ?, record = ? WHERE entry_id = ?", params)

    def note(self, *, kind: str, person: str, record: dict, source: str = "", relationship: str = "") -> str:
        """A complete entry that belongs to no turn; returns its id ("" if it could not be written)."""
        try:
            entry_id = uuid.uuid4().hex
            now = time.time()
            params = (entry_id, kind, person, now, now, _dumps(record), source, relationship)
        except Exception:
            log.exception("Study note could not be prepared")
            return ""
        done = self._write(
            "INSERT INTO entries (entry_id, kind, person, created_at, updated_at, status, record, source, relationship)"
            " VALUES (?, ?, ?, ?, ?, 'complete', ?, ?, ?)", params)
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

    def delete_relationship(self, relationship: str) -> int:
        """Remove every entry of one relationship (a user's data wipe); returns how many."""
        if not relationship:
            return 0
        with self._lock:
            cursor = self._conn.execute("DELETE FROM entries WHERE relationship = ?", (relationship,))
            self._conn.commit()
            return cursor.rowcount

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
        for key in ("declined", "self_initiated"):
            item[key] = bool(item[key])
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
