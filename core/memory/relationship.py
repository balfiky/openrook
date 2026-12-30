"""Relationship-arc memory.

SQLite-backed storage for structured relationship events and unresolved
relational loops that should carry across sessions.
"""

from __future__ import annotations

import sqlite3
import json
import threading
from typing import Sequence
from core.clock import clock as time
from core.clock import identifiers as uuid

from core.lie_memory import LieRecord
from core.schema import ensure_schema_version
from core.types import OpenLoop, RelationshipContext, RelationshipEvent
from core.willingness import RelationshipDynamics

# Per-turn decision records older versions stored as events. They now live in the
# owner's study log (core/memory/study_log.py) and are never part of the relationship.
LEGACY_DECISION_KINDS = ("decision_committed", "turn_decision")


class NullRelationshipMemory:
    """Disabled relationship-memory backend.

    Every write is a no-op; every read returns empty. Used in ablation
    runs where ``PipelineFeatures(relationship_memory=False)`` is set.
    Callers must not distinguish this from the real implementation —
    the contract is that the system behaves as if no relationship
    memory existed at all.
    """

    write_count = 0

    def social_state(self, source_person: str) -> dict:
        return {}

    def load_dynamics(self, source_person: str) -> tuple[RelationshipDynamics, int]:
        return RelationshipDynamics(), 0

    def save_dynamics(self, source_person: str, dynamics: RelationshipDynamics, turn_index: int) -> None:
        pass

    def record_event(self, event: RelationshipEvent) -> int:
        return 0

    def upsert_open_loop(self, loop: OpenLoop) -> int:
        return 0

    def resolve_matching_loop(
        self,
        *_args,
        **_kwargs,
    ) -> OpenLoop | None:
        return None

    def active_loops(self, *_args, **_kwargs) -> list[OpenLoop]:
        return []

    def recent_events(self, *_args, **_kwargs) -> list[RelationshipEvent]:
        return []

    def legacy_turn_rows(self, *_args) -> list:
        return []

    def legacy_partner(self, *_args):
        return None

    def legacy_committed_rows(self, *_args) -> list:
        return []

    def retire_decision_events(self, *_args, **_kwargs) -> None:
        return None

    def record_action_decision(self, *_args, **_kwargs) -> None:
        return None

    def recent_action_decisions(self, *_args, **_kwargs) -> list[dict]:
        return []

    def record_lie(self, *_args, **_kwargs) -> int:
        return 0

    def lies_for(self, *_args, **_kwargs) -> list[LieRecord]:
        return []

    def all_lies(self, *_args, **_kwargs) -> list[LieRecord]:
        return []

    def mark_lies_known(self, *_args, **_kwargs) -> int:
        return 0

    def delete_lies_for(self, *_args, **_kwargs) -> int:
        return 0

    def count_lies(self, *_args, **_kwargs) -> int:
        return 0

    def build_context(self, *_args, **_kwargs) -> RelationshipContext:
        return RelationshipContext()

    def count_events(self, source_person: str = "") -> int:
        return 0

    def last_exchange(self, *_args, **_kwargs) -> float | None:
        return None

    def count_open_loops(self, source_person: str = "") -> int:
        return 0

    def note_conversation(self, *_args, **_kwargs) -> None:
        return None

    def acquaintance(self, *_args, **_kwargs) -> tuple[int, float | None]:
        return 0, None

    def close(self) -> None:
        return None


def action_decision_record(decision: dict) -> dict:
    """The part of a frozen decision a later turn may read back: which work was granted or declined.

    Kept apart from the study log, which no prompt may read.
    """
    return {"turn_id": decision.get("turn_id", ""), "components": [
        {"component": {key: (choice.get("component") or {}).get(key) or default
                       for key, default in (("id", ""), ("requested_tool", ""), ("requested_arguments", ()))},
         "granted": bool(choice.get("granted"))}
        for choice in decision.get("components", [])]}


class RelationshipMemory:
    """Persistent relationship memory for a single user-assistant arc."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        ensure_schema_version(self._conn)
        # What the character itself may read back about which work it granted or
        # declined. The owner's study log is a different store and is never read here.
        self._conn.execute("""CREATE TABLE IF NOT EXISTS action_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, source_person TEXT NOT NULL,
            origin_key TEXT NOT NULL, payload TEXT NOT NULL, created_at REAL NOT NULL,
            UNIQUE (source_person, origin_key))""")
        # Private per-person memory of chosen lies: what the character told this
        # person versus what was true. Stored with this person's relationship
        # memory so it is archived with the character, wiped with the person,
        # and never loaded into another person's chat.
        self._conn.execute("""CREATE TABLE IF NOT EXISTS chosen_lies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_person TEXT NOT NULL,
            turn_id TEXT NOT NULL DEFAULT '',
            entry_id TEXT NOT NULL DEFAULT '',
            component_id TEXT NOT NULL DEFAULT '',
            component_description TEXT NOT NULL DEFAULT '',
            claim TEXT NOT NULL,
            truth TEXT NOT NULL,
            truth_refs TEXT NOT NULL DEFAULT '[]',
            topics TEXT NOT NULL DEFAULT '[]',
            created_at REAL NOT NULL,
            known_to_person INTEGER NOT NULL DEFAULT 0,
            known_at REAL,
            capture_status TEXT NOT NULL DEFAULT 'captured')""")
        self._conn.execute("""CREATE INDEX IF NOT EXISTS idx_chosen_lies_person_created
            ON chosen_lies (source_person, created_at DESC)""")
        self._conn.commit()
        # Count saved events; their associated open loops are not extra memories.
        self.write_count = 0

    def social_state(self, source_person: str) -> dict:
        """Load the last runtime boundary state from the existing event ledger."""
        row = self._conn.execute(
            "SELECT related_key FROM relationship_events WHERE source_person = ? "
            "AND related_key LIKE 'social:%' ORDER BY id DESC LIMIT 1", (source_person,),
        ).fetchone()
        if not row:
            return {}
        try:
            return json.loads(row["related_key"][len("social:"):])
        except (ValueError, TypeError):
            return {}

    def record_event(self, event: RelationshipEvent) -> int:
        """Persist a relationship event and return its row id."""
        cursor = self._conn.execute(
            """INSERT INTO relationship_events
               (event_kind, source_person, topic, summary, valence,
                intensity, confidence, created_at, related_key)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_kind,
                event.source_person,
                event.topic,
                event.summary,
                event.valence,
                event.intensity,
                event.confidence,
                event.created_at,
                event.related_key,
            ),
        )
        self._conn.commit()
        self.write_count += 1
        return int(cursor.lastrowid)

    def record_action_decision(self, source_person: str, turn_id: str, decision: dict) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO action_decisions (source_person, origin_key, payload, created_at)"
            " VALUES (?, ?, ?, ?)",
            (source_person, f"turn:{turn_id}:{uuid.uuid4().hex}",
             json.dumps(action_decision_record(decision), ensure_ascii=False),
             time.time()))
        self._conn.commit()

    def recent_action_decisions(self, source_person: str, limit: int = 8) -> list[dict]:
        rows = self._conn.execute(
            "SELECT payload FROM action_decisions WHERE source_person = ? ORDER BY id DESC LIMIT ?",
            (source_person, limit)).fetchall()
        return [json.loads(row["payload"]) for row in reversed(rows)]

    def record_lie(self, record: LieRecord) -> int:
        """Persist one private lie record for its person and return its row id."""
        created_at = record.created_at if record.created_at else time.time()
        with self._lock:
            cursor = self._conn.execute(
                """INSERT INTO chosen_lies
                   (source_person, turn_id, entry_id, component_id, component_description,
                    claim, truth, truth_refs, topics, created_at, known_to_person,
                    known_at, capture_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    record.person,
                    record.turn_id,
                    record.entry_id,
                    record.component_id,
                    record.component_description,
                    record.claim,
                    record.truth,
                    json.dumps(list(record.truth_refs), ensure_ascii=False),
                    json.dumps(list(record.topics), ensure_ascii=False),
                    float(created_at),
                    int(bool(record.known_to_person)),
                    float(record.known_at) if record.known_at is not None else None,
                    record.capture_status,
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def lies_for(
        self,
        source_person: str,
        *,
        include_known: bool = True,
        limit: int = 100,
    ) -> list[LieRecord]:
        """Return lie records for one person only, newest first."""
        if not source_person:
            return []
        where = "source_person = ?" if include_known else "source_person = ? AND known_to_person = 0"
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chosen_lies WHERE {where} ORDER BY created_at DESC, id DESC LIMIT ?",
                (source_person, int(limit)),
            ).fetchall()
        return [self._row_to_lie(row) for row in rows]

    def all_lies(
        self,
        *,
        source_person: str = "",
        include_known: bool = True,
        limit: int = 500,
    ) -> list[LieRecord]:
        """Return stored lie records (for the owner Study page), newest first."""
        clauses: list[str] = []
        params: list[object] = []
        if source_person:
            clauses.append("source_person = ?")
            params.append(source_person)
        if not include_known:
            clauses.append("known_to_person = 0")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chosen_lies{where} ORDER BY created_at DESC, id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._row_to_lie(row) for row in rows]

    def mark_lies_known(
        self,
        source_person: str,
        lie_ids: Sequence[int],
        *,
        known_at: float | None = None,
    ) -> int:
        """Mark standing lies as known to ``source_person``; returns how many changed."""
        ids = [int(i) for i in lie_ids if i is not None]
        if not source_person or not ids:
            return 0
        when = time.time() if known_at is None else float(known_at)
        marks = ",".join("?" * len(ids))
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE chosen_lies SET known_to_person = 1, known_at = ?"
                f" WHERE source_person = ? AND known_to_person = 0 AND id IN ({marks})",
                (when, source_person, *ids),
            )
            self._conn.commit()
            return int(cursor.rowcount)

    def delete_lies_for(self, source_person: str = "") -> int:
        """Delete lie records for one person, or all rows in this per-person store when empty."""
        with self._lock:
            if source_person:
                cursor = self._conn.execute(
                    "DELETE FROM chosen_lies WHERE source_person = ?",
                    (source_person,),
                )
            else:
                cursor = self._conn.execute("DELETE FROM chosen_lies")
            self._conn.commit()
            return int(cursor.rowcount)

    def count_lies(self, source_person: str = "") -> int:
        with self._lock:
            if source_person:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM chosen_lies WHERE source_person = ?",
                    (source_person,),
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM chosen_lies").fetchone()
            return int(row["c"])

    def legacy_turn_rows(self, limit: int) -> list[sqlite3.Row]:
        """The oldest completed decision records older versions stored here."""
        return self._conn.execute(
            "SELECT * FROM relationship_events WHERE event_kind = 'turn_decision' ORDER BY id LIMIT ?",
            (limit,)).fetchall()

    def legacy_partner(self, row: sqlite3.Row, exclude: list[int]) -> sqlite3.Row | None:
        """The latest earlier committed record of the same turn key that is not already taken."""
        marks = ",".join("?" * len(exclude)) or "-1"
        return self._conn.execute(
            "SELECT * FROM relationship_events WHERE event_kind = 'decision_committed'"
            f" AND related_key = ? AND id < ? AND id NOT IN ({marks}) ORDER BY id DESC LIMIT 1",
            (row["related_key"], row["id"], *exclude)).fetchone()

    def legacy_committed_rows(self, limit: int) -> list[sqlite3.Row]:
        """Committed records left without a completed one."""
        return self._conn.execute(
            "SELECT * FROM relationship_events WHERE event_kind = 'decision_committed' ORDER BY id LIMIT ?",
            (limit,)).fetchall()

    def retire_decision_events(self, rows: list, consumed: list[int]) -> None:
        """Keep what later turns read back, then drop the moved rows, in one transaction."""
        with self._conn:
            for row in rows:
                if row["event_kind"] != "turn_decision":
                    continue
                try:
                    decision = json.loads(row["summary"])["decision"]
                except (ValueError, KeyError, TypeError):
                    continue
                self._conn.execute(
                    "INSERT OR IGNORE INTO action_decisions (source_person, origin_key, payload, created_at)"
                    " VALUES (?, ?, ?, ?)",
                    (row["source_person"], f"event:{row['id']}",
                     json.dumps(action_decision_record(decision), ensure_ascii=False), row["created_at"]))
            self._conn.executemany("DELETE FROM relationship_events WHERE id = ?", [(i,) for i in consumed])

    def load_dynamics(self, source_person: str) -> tuple[RelationshipDynamics, int]:
        row = self._conn.execute(
            "SELECT payload, turn_index FROM relationship_dynamics WHERE source_person = ?",
            (source_person,),
        ).fetchone()
        # In the version it was stored in: the time since is taken off by that version's own law.
        if row:
            return RelationshipDynamics.from_dict(json.loads(row["payload"]), keep_version=True), row["turn_index"]
        return RelationshipDynamics.from_dict(self.social_state(source_person), keep_version=True), 0

    def save_dynamics(self, source_person: str, dynamics: RelationshipDynamics, turn_index: int) -> None:
        with self._conn:
            self._write_dynamics(source_person, dynamics, turn_index)

    def _write_dynamics(self, source_person: str, dynamics: RelationshipDynamics, turn_index: int) -> None:
        self._conn.execute(
            "INSERT INTO relationship_dynamics (source_person, payload, turn_index) VALUES (?, ?, ?) "
            "ON CONFLICT(source_person) DO UPDATE SET payload=excluded.payload, turn_index=excluded.turn_index",
            (source_person, json.dumps(dynamics.to_dict(), sort_keys=True), turn_index),
        )

    def look_back_state(self, source_person: str) -> tuple[RelationshipDynamics, int, float]:
        dynamics, index = self.load_dynamics(source_person)
        row = self._conn.execute("SELECT trust FROM person_profiles WHERE person_id = ?", (source_person,)).fetchone()
        return dynamics, index, row["trust"] if row is not None else 0.5

    def look_back_result(self, source_person: str, matter: str) -> dict | None:
        if self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'look_back_results'").fetchone():
            row = self._conn.execute("SELECT data FROM look_back_results WHERE source_person = ? AND matter = ?",
                                     (source_person, matter)).fetchone()
            if row:
                return json.loads(row["data"])
        return None

    def save_look_back(self, source_person: str, matter: str, result: dict, *,
                       dynamics: RelationshipDynamics | None, turn_index: int, trust: float) -> bool:
        """Commit the once-only marker, injury, grievance and trust in the same person's database."""
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute("""CREATE TABLE IF NOT EXISTS look_back_results (
                source_person TEXT NOT NULL, matter TEXT NOT NULL, data TEXT NOT NULL,
                PRIMARY KEY (source_person, matter))""")
            inserted = self._conn.execute("INSERT OR IGNORE INTO look_back_results VALUES (?, ?, ?)",
                                          (source_person, matter, json.dumps(result, ensure_ascii=False))).rowcount
            if inserted and dynamics is not None:
                self._write_dynamics(source_person, dynamics, turn_index)
                now = dynamics.updated_at
                self._conn.execute("""INSERT INTO person_profiles (person_id, trust, created_at, updated_at)
                    VALUES (?, ?, ?, ?) ON CONFLICT(person_id) DO UPDATE
                    SET trust = excluded.trust, updated_at = excluded.updated_at""", (source_person, trust, now, now))
            return bool(inserted)

    def upsert_open_loop(self, loop: OpenLoop) -> int:
        """Insert or strengthen an equivalent open loop."""
        existing = self._find_open_loop(
            source_person=loop.source_person,
            loop_kind=loop.loop_kind,
            topic=loop.topic,
            related_key=loop.related_key,
        )
        if existing is not None and existing.id is not None:
            now = time.time()
            self._conn.execute(
                """UPDATE open_loops
                   SET description = ?, intensity = ?, updated_at = ?, related_key = ?
                   WHERE id = ?""",
                (
                    loop.description or existing.description,
                    max(existing.intensity, loop.intensity),
                    now,
                    loop.related_key or existing.related_key,
                    existing.id,
                ),
            )
            self._conn.commit()
            return existing.id

        cursor = self._conn.execute(
            """INSERT INTO open_loops
               (loop_kind, source_person, topic, description, intensity, status,
                created_at, updated_at, resolved_at, related_key)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                loop.loop_kind,
                loop.source_person,
                loop.topic,
                loop.description,
                loop.intensity,
                loop.status,
                loop.created_at,
                loop.updated_at,
                loop.resolved_at,
                loop.related_key,
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def resolve_matching_loop(
        self,
        source_person: str,
        *,
        loop_kind: str = "",
        topic: str = "",
        related_key: str = "",
        description_hint: str = "",
    ) -> int | None:
        """Resolve the best matching open loop, if one exists."""
        rows = self._conn.execute(
            """SELECT * FROM open_loops
               WHERE source_person = ? AND status = 'open'
               ORDER BY updated_at DESC, intensity DESC""",
            (source_person,),
        ).fetchall()

        best_id: int | None = None
        best_score = -1
        specific_match_required = bool(topic or related_key or description_hint)
        if not specific_match_required:
            return None
        for row in rows:
            loop = self._row_to_loop(row)
            if loop_kind and loop.loop_kind != loop_kind:
                continue
            score = 0
            if related_key and loop.related_key and loop.related_key == related_key:
                score += 8
            if topic and loop.topic and loop.topic == topic:
                score += 5
            if description_hint and description_hint.lower() in loop.description.lower():
                score += 2
            if score > best_score:
                best_score = score
                best_id = loop.id

        if specific_match_required and best_score < (2 if description_hint else 5):
            return None

        if best_id is None:
            return None

        now = time.time()
        self._conn.execute(
            """UPDATE open_loops
               SET status = 'resolved', updated_at = ?, resolved_at = ?
               WHERE id = ? AND status = 'open'""",
            (now, now, best_id),
        )
        self._conn.commit()
        return int(best_id)

    def active_loops(
        self,
        source_person: str,
        *,
        topic: str = "",
        limit: int = 5,
    ) -> list[OpenLoop]:
        """Return open loops, prioritizing topic matches when provided."""
        rows = self._conn.execute(
            """SELECT * FROM open_loops
               WHERE source_person = ? AND status = 'open'
               ORDER BY updated_at DESC, intensity DESC""",
            (source_person,),
        ).fetchall()
        loops = [self._row_to_loop(row) for row in rows]
        if topic:
            loops.sort(
                key=lambda loop: (
                    0 if loop.topic and topic.lower() in loop.topic.lower() else 1,
                    -loop.intensity,
                    -loop.updated_at,
                ),
            )
        return loops[:limit]

    def recent_events(
        self,
        source_person: str,
        *,
        topic: str = "",
        limit: int = 5,
        event_kind: str = "",
    ) -> list[RelationshipEvent]:
        """Return recent relationship events, prioritizing topic matches."""
        rows = self._conn.execute(
            """SELECT * FROM relationship_events
               WHERE source_person = ? AND (? = '' OR event_kind = ?)
               AND (? != '' OR event_kind NOT IN (?, ?))
               ORDER BY created_at DESC""",
            (source_person, event_kind, event_kind, event_kind, *LEGACY_DECISION_KINDS),
        ).fetchall()
        events = [self._row_to_event(row) for row in rows]
        if topic:
            events.sort(
                key=lambda event: (
                    0 if event.topic and topic.lower() in event.topic.lower() else 1,
                    -event.created_at,
                ),
            )
        return events[:limit]

    def build_context(
        self,
        source_person: str,
        *,
        topic: str = "",
        event_limit: int = 3,
        loop_limit: int = 3,
    ) -> RelationshipContext:
        """Build a compact relationship summary for generation/debug."""
        loops = self.active_loops(source_person, topic=topic, limit=loop_limit)
        events = self.recent_events(source_person, topic=topic, limit=event_limit)
        if not loops and not events:
            return RelationshipContext()

        return RelationshipContext(
            summary=self._compose_summary(loops, events),
            active_loops=loops,
            recent_events=events,
            open_loop_count=self.count_open_loops(source_person),
        )

    def count_events(self, source_person: str = "") -> int:
        """Count relationship events, optionally filtered by person."""
        if source_person:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM relationship_events WHERE source_person = ?",
                (source_person,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM relationship_events"
            ).fetchone()
        return int(row["c"])

    def count_open_loops(self, source_person: str = "") -> int:
        """Count currently open loops, optionally filtered by person."""
        if source_person:
            row = self._conn.execute(
                """SELECT COUNT(*) AS c FROM open_loops
                   WHERE source_person = ? AND status = 'open'""",
                (source_person,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM open_loops WHERE status = 'open'"
            ).fetchone()
        return int(row["c"])

    def note_conversation(self, source_person: str, episode_id: str, at: float) -> None:
        """Record that a conversation with this person is going on (its first turn starts it).

        The conversations the character has had with a person, one row per conversation (an
        episode, from its first turn to its end), never per turn (Round H4). They say how long
        and how often it has known the person; archived and wiped with this memory. The table is
        made by the first conversation recorded, so research, which records none, has none.
        """
        if not source_person or not episode_id:
            return
        with self._lock, self._conn:
            self._conn.execute("""CREATE TABLE IF NOT EXISTS conversations (
                episode_id TEXT PRIMARY KEY, source_person TEXT NOT NULL,
                started_at REAL NOT NULL, last_at REAL NOT NULL, turns INTEGER NOT NULL DEFAULT 1)""")
            self._conn.execute(
                "INSERT INTO conversations (episode_id, source_person, started_at, last_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(episode_id) DO UPDATE SET last_at = excluded.last_at, turns = turns + 1",
                (episode_id, source_person, at, at))

    def last_exchange(self, source_person: str) -> float | None:
        """When this person last wrote to the character, in whichever chat; None for one who never has.

        It is the end of the latest recorded conversation with them. A person known only from before
        any was recorded (:meth:`acquaintance`) has a profile, which every turn of theirs updated.
        """
        with self._lock:
            for query in ("SELECT MAX(last_at) FROM conversations WHERE source_person = ?",
                          "SELECT updated_at FROM person_profiles WHERE person_id = ? AND interaction_count > 0"):
                try:
                    row = self._conn.execute(query, (source_person,)).fetchone()
                except sqlite3.OperationalError:   # none recorded yet
                    continue
                if row is not None and isinstance(row[0], (int, float)):
                    return float(row[0])
        return None

    def acquaintance(self, source_person: str, episode_id: str = "",
                     at: float | None = None) -> tuple[int, float | None]:
        """How many earlier conversations there were with this person, and when it first knew them.

        Earlier means every recorded conversation but ``episode_id`` (the one going on), and the
        conversations had before any was recorded (a person known before Round H4). Those are
        read from the person's profile, which has kept, from the start, when it first met them
        and how many turns they have had: the turns not in a recorded conversation, but never
        more than one for each day it had known them before the first recorded conversation
        (or before ``at``, when none is recorded), counting the day they met. A conversation
        holds at least one turn, and the days bound a long talk on a single day. The first time
        is the earliest recorded conversation, or the person's profile when that is older.
        """
        with self._lock:
            try:
                earlier, recorded_turns, first = self._conn.execute(
                    "SELECT COALESCE(SUM(episode_id != ?), 0), COALESCE(SUM(turns), 0), MIN(started_at)"
                    " FROM conversations WHERE source_person = ?", (episode_id, source_person)).fetchone()
            except sqlite3.OperationalError:   # no conversation recorded yet
                earlier, recorded_turns, first = 0, 0, None
            try:
                profile = self._conn.execute(
                    "SELECT created_at, interaction_count FROM person_profiles WHERE person_id = ?",
                    (source_person,)).fetchone()
            except sqlite3.OperationalError:
                profile = None
        met = profile["created_at"] if profile is not None else None
        before = 0
        if isinstance(met, (int, float)) and profile["interaction_count"]:
            until = first if isinstance(first, (int, float)) else (time.time() if at is None else at)
            days = 1 + int(max(0.0, until - met) // 86400)
            before = min(max(0, int(profile["interaction_count"]) - int(recorded_turns)), days)
        times = [value for value in (first, met) if isinstance(value, (int, float))]
        return int(earlier) + before, (min(times) if times else None)

    def close(self) -> None:
        self._conn.close()

    def _find_open_loop(
        self,
        *,
        source_person: str,
        loop_kind: str,
        topic: str,
        related_key: str,
    ) -> OpenLoop | None:
        rows = self._conn.execute(
            """SELECT * FROM open_loops
               WHERE source_person = ? AND status = 'open'
               ORDER BY updated_at DESC, intensity DESC""",
            (source_person,),
        ).fetchall()
        for row in rows:
            loop = self._row_to_loop(row)
            if loop.loop_kind != loop_kind:
                continue
            if related_key and loop.related_key and loop.related_key == related_key:
                return loop
            if topic and loop.topic and loop.topic == topic:
                return loop
        return None

    @staticmethod
    def _compose_summary(
        loops: list[OpenLoop],
        events: list[RelationshipEvent],
    ) -> str:
        parts: list[str] = []
        if loops:
            loop_bits = [RelationshipMemory._compact(loop.description, 70) for loop in loops[:2]]
            parts.append(f"Open loops: {'; '.join(loop_bits)}.")
        if events:
            event_bits = []
            for event in events[:3]:
                label = event.event_kind.replace("_", " ")
                subject = event.topic or event.summary
                event_bits.append(f"{label}: {RelationshipMemory._compact(subject, 56)}")
            parts.append(f"Recent arc: {'; '.join(event_bits)}.")
        return " ".join(parts)

    @staticmethod
    def _compact(text: str, limit: int) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 1].rstrip() + "..."

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> RelationshipEvent:
        return RelationshipEvent(
            id=row["id"],
            event_kind=row["event_kind"],
            source_person=row["source_person"],
            topic=row["topic"],
            summary=row["summary"],
            valence=row["valence"],
            intensity=row["intensity"],
            confidence=row["confidence"],
            created_at=row["created_at"],
            related_key=row["related_key"],
        )

    @staticmethod
    def _row_to_lie(row: sqlite3.Row) -> LieRecord:
        try:
            refs = tuple(json.loads(row["truth_refs"] or "[]"))
        except (ValueError, TypeError):
            refs = ()
        try:
            topics = tuple(json.loads(row["topics"] or "[]"))
        except (ValueError, TypeError):
            topics = ()
        return LieRecord(
            id=int(row["id"]),
            person=str(row["source_person"] or ""),
            turn_id=str(row["turn_id"] or ""),
            entry_id=str(row["entry_id"] or ""),
            component_id=str(row["component_id"] or ""),
            component_description=str(row["component_description"] or ""),
            claim=str(row["claim"] or ""),
            truth=str(row["truth"] or ""),
            truth_refs=refs,
            topics=topics,
            created_at=float(row["created_at"] or 0.0),
            known_to_person=bool(row["known_to_person"]),
            known_at=float(row["known_at"]) if row["known_at"] is not None else None,
            capture_status=str(row["capture_status"] or "captured"),
        )

    @staticmethod
    def _row_to_loop(row: sqlite3.Row) -> OpenLoop:
        return OpenLoop(
            id=row["id"],
            loop_kind=row["loop_kind"],
            source_person=row["source_person"],
            topic=row["topic"],
            description=row["description"],
            intensity=row["intensity"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            resolved_at=row["resolved_at"],
            related_key=row["related_key"],
        )
