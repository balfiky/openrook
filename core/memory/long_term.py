"""Long-term emotional memory.

SQLite-backed persistent storage of distilled session summaries and
relational updates. Retrieval uses ACT-R activation formula biased
by current emotional state.

Asymmetric update curves: positive +0.02, negative -0.15.
Spike bypass: intensity > threshold writes with outsized weight.
Confidence threshold: only write if signal consistency > 0.6.

No LLM calls. Database + math only.
"""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any
from core.clock import clock as time

from config.loader import get_config
from core.schema import ensure_schema_version
from core.types import LongTermEntry, ModulatorState

# ---------------------------------------------------------------------------
# Config-driven constants (loaded from config/modulators.yaml → memory)
#
# Loaded lazily on first use — importing this module performs no config
# I/O. The historical module-level names (``CONFIDENCE_THRESHOLD`` etc.)
# keep working via module ``__getattr__`` and always reflect the current
# ``get_config()`` singleton (so ``reset_config()`` is honored).
# ---------------------------------------------------------------------------

SPIKE_WEIGHT = 3.0  # multiplier for spike entries (internal, not config-driven)
PENDING_SESSION_ATTEMPTS = 3  # matches runtime.life_history.PENDING_ATTEMPTS


def _constants():
    """Memory config section, read at first use (get_config is a singleton)."""
    return get_config().memory


_CONFIG_ATTRS = {
    "POSITIVE_DELTA": "trust_positive_delta",
    "NEGATIVE_DELTA": "trust_negative_delta",
    "CONFIDENCE_THRESHOLD": "confidence_threshold",
    "ACT_R_DECAY": "act_r_decay",
    "EMOTIONAL_BIAS_WEIGHT": "emotional_bias_weight",
    "SPIKE_RETRIEVAL_BONUS": "spike_retrieval_bonus",
    "TOPIC_CONTEXT_BONUS": "topic_context_bonus",
    "PERSON_CONTEXT_BONUS": "person_context_bonus",
}


def __getattr__(name: str):
    """Lazy module attributes for the config-driven constants (PEP 562)."""
    field = _CONFIG_ATTRS.get(name)
    if field is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_constants(), field)


class LongTermMemory:
    """Persistent emotional memory with ACT-R retrieval."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        ensure_schema_version(self._conn)
        # Successful inserts through this instance, independent of shared DB rows.
        self.write_count = 0

    def _create_tables(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                summary TEXT NOT NULL,
                emotional_valence REAL NOT NULL,
                trust_delta REAL NOT NULL,
                topic TEXT NOT NULL DEFAULT '',
                source_person TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL,
                spike INTEGER NOT NULL DEFAULT 0,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed REAL NOT NULL
            )
        """)
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_source_person_time
            ON memories (source_person, timestamp DESC)
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_topic_time
            ON memories (topic, timestamp DESC)
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_spike_time
            ON memories (spike, timestamp DESC)
            """
        )
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS pending_sessions (
                episode_id TEXT PRIMARY KEY,
                source_person TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                short_term_json TEXT NOT NULL,
                conversation_json TEXT NOT NULL,
                spikes_already_stored INTEGER NOT NULL DEFAULT 1,
                attempts INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'waiting',
                reason TEXT NOT NULL DEFAULT '',
                queue_seq INTEGER NOT NULL DEFAULT 0
            )
        """)
        pending_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(pending_sessions)").fetchall()
        }
        if "queue_seq" not in pending_cols:
            self._conn.execute(
                "ALTER TABLE pending_sessions ADD COLUMN queue_seq INTEGER NOT NULL DEFAULT 0"
            )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def store(self, entry: LongTermEntry) -> int | None:
        """Store a memory if it passes the confidence threshold.

        Returns the row ID if stored, None if rejected.
        """
        if not entry.spike and entry.confidence < _constants().confidence_threshold:
            return None

        now = time.time()
        cursor = self._conn.execute(
            """INSERT INTO memories
               (timestamp, summary, emotional_valence, trust_delta,
                topic, source_person, confidence, spike, access_count, last_accessed)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
            (
                entry.timestamp,
                entry.summary,
                entry.emotional_valence,
                entry.trust_delta,
                entry.topic,
                entry.source_person,
                entry.confidence,
                1 if entry.spike else 0,
                now,
            ),
        )
        self._conn.commit()
        self.write_count += 1
        return cursor.lastrowid

    def store_spike(self, entry: LongTermEntry) -> int:
        """Force-store a spike memory, bypassing confidence threshold.

        Spike entries get amplified weight in retrieval.
        """
        entry.spike = True
        entry.confidence = max(entry.confidence, _constants().confidence_threshold)
        row_id = self.store(entry)
        if row_id is None:
            raise RuntimeError("Spike memory insert returned no row id")
        return row_id

    # ------------------------------------------------------------------
    # Retrieval (ACT-R activation)
    # ------------------------------------------------------------------

    def retrieve(
        self,
        current_state: ModulatorState,
        topic: str = "",
        source_person: str = "",
        limit: int = 10,
    ) -> list[LongTermEntry]:
        """Retrieve memories ranked by ACT-R activation, biased by current emotional state.

        ACT-R base-level activation: B_i = ln(n) - d * ln(T)
        where n = access_count + 1, T = time since creation.

        Emotional bias: memories whose valence aligns with current mood
        get a boost. Negative mood → negative memories surface more.

        Spike memories get a flat activation bonus.
        """
        rows = self._candidate_rows(topic=topic, source_person=source_person, limit=max(limit * 20, 500))
        now = time.time()

        scored: list[tuple[float, LongTermEntry]] = []
        for row in rows:
            entry = self._row_to_entry(row)
            access_count = row["access_count"]
            activation = self._compute_activation(
                entry, access_count, now, current_state,
            )

            # Topic and person context boost
            if topic and entry.topic and topic.lower() in entry.topic.lower():
                activation += _constants().topic_context_bonus
            if source_person and entry.source_person == source_person:
                activation += _constants().person_context_bonus

            entry.activation = activation
            scored.append((activation, entry))

        # Sort by activation descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Batch-update access counts for retrieved memories
        top = scored[:limit]
        ids_to_mark = [entry.id for _, entry in top if entry.id is not None]
        if ids_to_mark:
            self._mark_accessed_batch(ids_to_mark)

        return [entry for _, entry in top]

    def _candidate_rows(
        self,
        *,
        topic: str,
        source_person: str,
        limit: int = 500,
    ) -> list[sqlite3.Row]:
        """Return a bounded candidate set before ACT-R scoring."""
        candidate_by_id: dict[int, sqlite3.Row] = {}

        def add_rows(rows: list[sqlite3.Row]) -> None:
            for row in rows:
                candidate_by_id[int(row["id"])] = row
                if len(candidate_by_id) >= limit:
                    return

        if source_person:
            add_rows(self._conn.execute(
                """
                SELECT * FROM memories
                WHERE source_person = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (source_person, limit),
            ).fetchall())

        add_rows(self._conn.execute(
            """
            SELECT * FROM memories
            WHERE spike = 1
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (max(50, limit // 5),),
        ).fetchall())

        if topic:
            add_rows(self._conn.execute(
                """
                SELECT * FROM memories
                WHERE topic LIKE ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (f"%{topic}%", max(100, limit // 3)),
            ).fetchall())

        add_rows(self._conn.execute(
            """
            SELECT * FROM memories
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall())

        return list(candidate_by_id.values())[:limit]

    def _compute_activation(
        self,
        entry: LongTermEntry,
        access_count: int,
        now: float,
        current_state: ModulatorState,
    ) -> float:
        """ACT-R base-level activation + emotional bias + spike bonus."""
        # Base-level: ln(n+1) - d * ln(T+1)
        age_seconds = max(1.0, now - entry.timestamp)
        base = math.log(access_count + 1) - _constants().act_r_decay * math.log(age_seconds)

        # Emotional bias: when current valence is low, negative memories rise
        # When current valence is high, positive memories rise
        current_valence = current_state.valence
        # Map current valence from [0,1] to [-1,1] for comparison
        current_valence_signed = (current_valence - 0.5) * 2.0
        # Alignment: positive when memory valence matches mood direction
        alignment = current_valence_signed * entry.emotional_valence
        emotional_bias = alignment * _constants().emotional_bias_weight

        # Spike bonus
        spike_bonus = _constants().spike_retrieval_bonus if entry.spike else 0.0

        return base + emotional_bias + spike_bonus

    def _mark_accessed_batch(self, memory_ids: list[int]) -> None:
        """Batch-update access counts and timestamps in a single commit."""
        now = time.time()
        self._conn.executemany(
            "UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
            [(now, mid) for mid in memory_ids],
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Asymmetric trust update
    # ------------------------------------------------------------------

    @staticmethod
    def compute_trust_delta(valence: float) -> float:
        """Asymmetric trust update: slow build, fast break.

        Positive interactions: +0.02
        Negative interactions: -0.15
        Scaled by absolute valence magnitude.
        """
        if valence >= 0:
            return _constants().trust_positive_delta * valence
        else:
            return _constants().trust_negative_delta * abs(valence)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) as c FROM memories").fetchone()
        return row["c"]

    def all(self) -> list[LongTermEntry]:
        rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY timestamp DESC"
        ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def by_person(self, person_id: str) -> list[LongTermEntry]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE source_person = ? ORDER BY timestamp DESC",
            (person_id,),
        ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def by_topic(self, topic: str) -> list[LongTermEntry]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE topic LIKE ? ORDER BY timestamp DESC",
            (f"%{topic}%",),
        ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    # ------------------------------------------------------------------
    # Pending ended-session episodes (waiting for a reachable model)
    # ------------------------------------------------------------------

    def save_pending_session(
        self,
        *,
        episode_id: str,
        source_person: str,
        short_term_entries: list[dict[str, Any]],
        conversation_history: list[dict[str, str]],
        spikes_already_stored: bool = True,
        reason: str = "model_unreachable",
        tried: bool = False,
        max_attempts: int = PENDING_SESSION_ATTEMPTS,
    ) -> str:
        """Persist an ended session whose digest could not be made yet.

        Stored separately from ``memories`` so nothing is fabricated in place
        of a missing digest and future conversations never absorb its events.
        ``tried`` is True only when a model was actually reached and answered
        with unusable output; when no model could be reached, ``attempts`` stays
        unchanged (0 on initial save).
        """
        increment = int(bool(tried))
        self._conn.execute(
            """
            INSERT INTO pending_sessions
            (episode_id, source_person, created_at, short_term_json,
             conversation_json, spikes_already_stored, attempts, status, reason, queue_seq)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'waiting', ?, 0)
            ON CONFLICT(episode_id) DO UPDATE SET
                short_term_json = excluded.short_term_json,
                conversation_json = excluded.conversation_json,
                attempts = attempts + excluded.attempts,
                reason = excluded.reason
            """,
            (
                episode_id,
                source_person,
                time.time(),
                json.dumps(short_term_entries, ensure_ascii=False),
                json.dumps(conversation_history, ensure_ascii=False),
                1 if spikes_already_stored else 0,
                increment,
                reason,
            ),
        )
        row = self._conn.execute(
            "SELECT attempts, status FROM pending_sessions WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        attempts = int(row["attempts"]) if row is not None else increment
        current_status = str(row["status"]) if row is not None else "waiting"
        next_status = "failed" if attempts >= max_attempts else current_status
        if row is not None and next_status != current_status:
            self._conn.execute(
                "UPDATE pending_sessions SET status = ? WHERE episode_id = ?",
                (next_status, episode_id),
            )
        self._conn.commit()
        return next_status

    def has_pending_sessions(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM pending_sessions WHERE status = 'waiting' LIMIT 1"
        ).fetchone()
        return row is not None

    def get_pending_session(self, episode_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM pending_sessions WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        return self._row_to_pending_session(row) if row is not None else None

    def list_pending_sessions(
        self,
        *,
        status: str = "waiting",
        queue_order: bool = False,
    ) -> list[dict[str, Any]]:
        order = (
            "queue_seq ASC, created_at ASC, episode_id ASC"
            if queue_order
            else "created_at ASC, episode_id ASC"
        )
        if status:
            rows = self._conn.execute(
                f"SELECT * FROM pending_sessions WHERE status = ? ORDER BY {order}",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT * FROM pending_sessions ORDER BY {order}"
            ).fetchall()
        return [self._row_to_pending_session(row) for row in rows]

    def mark_pending_session_attempt(
        self,
        episode_id: str,
        *,
        reason: str = "unusable_answer",
        max_attempts: int = PENDING_SESSION_ATTEMPTS,
    ) -> str:
        row = self._conn.execute(
            "SELECT attempts FROM pending_sessions WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        if row is None:
            return "missing"
        attempts = int(row["attempts"]) + 1
        next_status = "failed" if attempts >= max_attempts else "waiting"
        self._conn.execute(
            "UPDATE pending_sessions SET attempts = ?, status = ?, reason = ? WHERE episode_id = ?",
            (attempts, next_status, reason, episode_id),
        )
        self._conn.commit()
        return next_status

    def defer_pending_session(self, episode_id: str) -> None:
        """Move a waiting episode behind younger waiting episodes without counting an attempt."""
        row = self._conn.execute(
            "SELECT status FROM pending_sessions WHERE episode_id = ?",
            (episode_id,),
        ).fetchone()
        if row is None or row["status"] != "waiting":
            return
        waiting_count = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM pending_sessions WHERE status = 'waiting'"
            ).fetchone()[0]
        )
        if waiting_count <= 1:
            return
        next_seq = int(
            self._conn.execute(
                "SELECT COALESCE(MAX(queue_seq), 0) + 1 FROM pending_sessions"
            ).fetchone()[0]
        )
        self._conn.execute(
            "UPDATE pending_sessions SET queue_seq = ? WHERE episode_id = ?",
            (next_seq, episode_id),
        )
        self._conn.commit()

    def delete_pending_session(self, episode_id: str) -> None:
        self._conn.execute(
            "DELETE FROM pending_sessions WHERE episode_id = ?",
            (episode_id,),
        )
        self._conn.commit()

    @staticmethod
    def _row_to_pending_session(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "episode_id": row["episode_id"],
            "source_person": row["source_person"],
            "created_at": row["created_at"],
            "short_term": json.loads(row["short_term_json"]),
            "conversation_history": json.loads(row["conversation_json"]),
            "spikes_already_stored": bool(row["spikes_already_stored"]),
            "attempts": int(row["attempts"]),
            "status": row["status"],
            "reason": row["reason"],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> LongTermEntry:
        return LongTermEntry(
            id=row["id"],
            timestamp=row["timestamp"],
            summary=row["summary"],
            emotional_valence=row["emotional_valence"],
            trust_delta=row["trust_delta"],
            topic=row["topic"],
            source_person=row["source_person"],
            confidence=row["confidence"],
            spike=bool(row["spike"]),
        )

    def close(self) -> None:
        self._conn.close()
