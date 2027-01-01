"""Explicit semantic memory for preferences, decisions, facts, and episodes.

This layer complements emotional and relationship memory. It stores inspectable
records and retrieves them with lightweight lexical scoring. When configured,
it can also merge in external retrieval results from MemPalace.

Three kinds of record are read back by their kind
(:meth:`SQLiteSemanticMemory.response_preference`,
:meth:`SQLiteSemanticMemory.standing_preferences`,
:meth:`SQLiteSemanticMemory.person_facts`). A query does not look for them, so
they take no place from what it finds. A person's wish about reply length is
one record, and a new wish is written over it. Their other preferences, and
what they have said about themselves, stay until Memory wipe: the same words
are one record, with the date they were last said, and one that contradicts an
earlier one does not overwrite it, so both remain, each with its own date.
Research keeps its earlier store: a row for every turn that states a wish,
found by the same query as the rest.
"""

from __future__ import annotations

import importlib
import json
import os
import sqlite3
from core.clock import clock as time

from config.loader import SemanticMemoryConfig
from core.life_influence import LifeInfluence, curiosity_salience_bonus
from core.schema import ensure_schema_version
from core.perception import MIN_TELLING_TEXTS, retrieval_words, telling, tokens
from core.types import LASTING_MEANING_CHARS, PERSON_FACT, PREFERENCE, SemanticMemoryEntry


# A standing wish about reply length, as the reading reported it. The record
# carries the wish as a tag; its text is never matched to recover it.
BRIEF_REPLIES_TAG = "brief_replies"
DETAILED_REPLIES_TAG = "detailed_replies"
PERSON_FACTS_SHOWN = 24   # how many of the latest things a person said about themselves are read back
PERSON_FACT_CHARS = 200   # of each
PREFERENCES_SHOWN = 16    # how many of a person's latest preferences are, beside the wish about reply length

# What a message states that is meant to last, as the reading quotes it
# (``AppraisalFrame.lasting``): the kind of record each becomes, with the label
# its summary opens with, its confidence and the least salience it is given.
_LASTING_RECORDS = {
    PREFERENCE: ("User preference: ", 0.85, 0.65),
    "decision": ("Decision: ", 0.8, 0.7),
}


def _entry_words(entry: SemanticMemoryEntry) -> set[str]:
    return retrieval_words(" ".join([entry.summary, entry.content, entry.topic, " ".join(entry.tags)]))


def _trim(text: str, limit: int = 180) -> str:
    text = " ".join(text.strip().split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _score_entry(
    entry: SemanticMemoryEntry,
    *,
    query: str,
    source_person: str = "",
    topic: str = "",
    query_words: set[str] | None = None,
) -> float:
    """How well a stored memory fits a query: shared words, topic, person, confidence, salience, recency.

    Words are compared as their script delimits them, in any language, and no
    list of function words is consulted. ``query_words`` are the query's words
    that tell the candidate memories apart (``core.perception.telling``); when
    not given, all of the query's words count.
    """
    query_tokens = retrieval_words(query) if query_words is None else query_words
    haystack_tokens = _entry_words(entry)
    overlap = len(query_tokens & haystack_tokens)
    if query_tokens:
        overlap_score = overlap / len(query_tokens)
    else:
        overlap_score = 0.0

    topic_boost = 0.25 if topic and entry.topic and topic.lower() in entry.topic.lower() else 0.0
    person_boost = 0.25 if source_person and entry.source_person == source_person else 0.0
    recency_hours = max(0.0, (time.time() - entry.timestamp) / 3600.0)
    recency_score = 1.0 / (1.0 + recency_hours / 24.0)

    return (
        overlap_score * 2.5
        + topic_boost
        + person_boost
        + entry.confidence * 0.3
        + entry.salience * 0.2
        + recency_score * 0.2
    )


class NullSemanticMemory:
    """Disabled semantic memory backend."""

    write_count = 0

    def response_preference(self, source_person: str) -> SemanticMemoryEntry | None:
        return None

    def standing_preferences(self, source_person: str, *, limit: int = PREFERENCES_SHOWN) -> list[SemanticMemoryEntry]:
        return []

    def person_facts(self, source_person: str, *, limit: int = PERSON_FACTS_SHOWN) -> list[SemanticMemoryEntry]:
        return []

    def store(self, entry: SemanticMemoryEntry) -> int | None:
        return None

    def retrieve(
        self,
        query: str,
        *,
        source_person: str = "",
        topic: str = "",
        limit: int = 5,
        whole_store: bool = False,
    ) -> list[SemanticMemoryEntry]:
        return []

    def count(self) -> int:
        return 0

    def recent(
        self,
        *,
        source_person: str = "",
        topic: str = "",
        limit: int = 20,
    ) -> list[SemanticMemoryEntry]:
        return []

    def close(self) -> None:
        return None


# Conditions on a row. It is the runtime's own tagged record of a wish about reply length.
_REPLY_LENGTH_WISH = f"(kind = '{PREFERENCE}' AND (" + " OR ".join(
    f"instr(tags_json, '{json.dumps(tag)}') > 0" for tag in (BRIEF_REPLIES_TAG, DETAILED_REPLIES_TAG)) + "))"
# It is the same wish as it was kept before it had a tag. Nobody reads back what it asked for.
_UNTAGGED_WISH = f"(kind = '{PREFERENCE}' AND topic = 'response_style')"
# It is any other preference, and it is something a person said about themselves.
_STANDING_PREFERENCE = f"(kind = '{PREFERENCE}' AND NOT {_REPLY_LENGTH_WISH} AND NOT {_UNTAGGED_WISH})"
_PERSON_FACT = f"(kind = '{PERSON_FACT}')"
# It is of a kind no query looks for.
_NOT_QUERIED = f"(kind IN ('{PREFERENCE}', '{PERSON_FACT}'))"


class SQLiteSemanticMemory:
    """Canonical local semantic memory store."""

    def __init__(self, db_path: str = ":memory:", *, research: bool = False) -> None:
        self._research = research
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        ensure_schema_version(self._conn)
        self.write_count = 0

    def _create_tables(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                kind TEXT NOT NULL,
                source_person TEXT NOT NULL DEFAULT '',
                topic TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'conversation',
                confidence REAL NOT NULL DEFAULT 0.0,
                salience REAL NOT NULL DEFAULT 0.0,
                tags_json TEXT NOT NULL DEFAULT '[]',
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed REAL NOT NULL DEFAULT 0.0
            )
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_semantic_memories_person_time
            ON semantic_memories (source_person, timestamp DESC)
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_semantic_memories_kind_time
            ON semantic_memories (kind, timestamp DESC)
            """
        )
        self._conn.commit()

    def store(self, entry: SemanticMemoryEntry) -> int | None:
        """Keep a record. One that stands already (:meth:`_standing`) is brought up to date in its place."""
        standing = [] if self._research else self._standing(entry)
        if standing:
            return self._refresh(standing, entry)
        cursor = self._conn.execute(
            """
            INSERT INTO semantic_memories
            (timestamp, kind, source_person, topic, summary, content, source,
             confidence, salience, tags_json, access_count, last_accessed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                entry.timestamp,
                entry.kind,
                entry.source_person,
                entry.topic,
                entry.summary,
                entry.content,
                entry.source,
                entry.confidence,
                entry.salience,
                json.dumps(entry.tags),
                entry.timestamp,
            ),
        )
        self._conn.commit()
        self.write_count += 1
        return cursor.lastrowid

    def _standing(self, entry: SemanticMemoryEntry) -> list[int]:
        """The rows that hold what ``entry`` would say again, the latest first.

        A person has one wish about reply length, whatever it says now. Any other preference, and
        something they said about themselves, is the same when it is the same words, however they
        were typed. The words of a preference are its summary's: its content is the whole message,
        which can state several.
        """
        wish, preference, fact = self._conn.execute(
            f"SELECT {_REPLY_LENGTH_WISH}, {_STANDING_PREFERENCE}, {_PERSON_FACT} "
            "FROM (SELECT ? AS kind, ? AS topic, ? AS tags_json)",
            (entry.kind, entry.topic, json.dumps(entry.tags))).fetchone()
        if not entry.source_person or not (wish or preference or fact):
            return []
        # Each is looked for among its own sort alone: a wish is written over every row that held one.
        own_sort = _REPLY_LENGTH_WISH if wish else _STANDING_PREFERENCE if preference else _PERSON_FACT
        rows = self._conn.execute(
            f"SELECT id, summary, content FROM semantic_memories WHERE source_person = ? AND {own_sort} "
            "ORDER BY timestamp DESC, id DESC", (entry.source_person,)).fetchall()
        said = tokens(entry.summary if preference else entry.content)
        return [row["id"] for row in rows
                if wish or tokens(row["summary"] if preference else row["content"]) == said]

    def _refresh(self, rows: list[int], entry: SemanticMemoryEntry) -> int:
        """Write ``entry`` over the first of these rows and remove the others, which said the same."""
        with self._conn:
            self._conn.execute(
                """
                UPDATE semantic_memories
                SET timestamp = ?, topic = ?, summary = ?, content = ?, source = ?,
                    confidence = ?, salience = ?, tags_json = ?
                WHERE id = ?
                """,
                (entry.timestamp, entry.topic, entry.summary, entry.content, entry.source,
                 entry.confidence, entry.salience, json.dumps(entry.tags), rows[0]),
            )
            self._conn.executemany("DELETE FROM semantic_memories WHERE id = ?", [(row,) for row in rows[1:]])
        self.write_count += 1
        return rows[0]

    def retrieve(
        self,
        query: str,
        *,
        source_person: str = "",
        topic: str = "",
        limit: int = 5,
        whole_store: bool = False,
    ) -> list[SemanticMemoryEntry]:
        """The records that fit a query best.

        What is read back by its kind is not among them, and neither is a reply-length wish from before
        the tags, unless the ``whole_store`` is asked for (the owner's search). Research always looks
        through all of it.
        """
        found_by_query = "" if self._research or whole_store else f" AND NOT {_NOT_QUERIED}"
        rows = self._conn.execute(
            f"""
            SELECT *
            FROM semantic_memories
            WHERE (? = '' OR source_person = ? OR source_person = ''){found_by_query}
            ORDER BY timestamp DESC
            LIMIT 250
            """,
            (source_person, source_person),
        ).fetchall()

        entries = list(map(self._row_to_entry, rows))
        # A word most of the stored memories contain tells none of them apart.
        spread = [_entry_words(entry) for entry in entries]
        if len(spread) < MIN_TELLING_TEXTS and source_person:
            # Too few memories of this person to show which words are common. The whole store
            # shows it: only how widely each word is used there is taken, never what it says.
            spread = [_entry_words(entry) for entry in map(self._row_to_entry, self._conn.execute(
                f"SELECT * FROM semantic_memories WHERE 1{found_by_query} ORDER BY timestamp DESC LIMIT 250"
            ).fetchall())]
        query_words = telling(retrieval_words(query), spread)
        scored: list[tuple[float, SemanticMemoryEntry]] = []
        for entry in entries:
            score = _score_entry(entry, query=query, source_person=source_person, topic=topic,
                                 query_words=query_words)
            if score <= 0.0:
                continue
            entry.score = score
            scored.append((score, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [entry for _, entry in scored[:limit]]
        self._mark_accessed([entry.id for entry in selected if entry.id is not None])
        return selected

    def _mark_accessed(self, entry_ids: list[int]) -> None:
        if not entry_ids:
            return
        now = time.time()
        self._conn.executemany(
            """
            UPDATE semantic_memories
            SET access_count = access_count + 1, last_accessed = ?
            WHERE id = ?
            """,
            [(now, entry_id) for entry_id in entry_ids],
        )
        self._conn.commit()

    def count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM semantic_memories"
        ).fetchone()
        return row["c"]

    def response_preference(self, source_person: str) -> SemanticMemoryEntry | None:
        """Retrieve the latest explicit style preference independently of topic."""
        row = self._conn.execute(
            f"SELECT * FROM semantic_memories WHERE source_person = ? AND {_REPLY_LENGTH_WISH} "
            "ORDER BY timestamp DESC, id DESC LIMIT 1", (source_person,),
        ).fetchone()
        return self._row_to_entry(row) if row is not None else None

    def standing_preferences(self, source_person: str, *, limit: int = PREFERENCES_SHOWN) -> list[SemanticMemoryEntry]:
        """How this person wants things, their wish about reply length aside: the latest ``limit``, the oldest first.

        Read back by kind, as what they said about themselves is. An earlier version kept a row for
        every time a preference was stated; the same words are given once, as they were last said.
        """
        if not source_person:
            return []
        rows = self._conn.execute(
            f"SELECT * FROM semantic_memories WHERE source_person = ? AND {_STANDING_PREFERENCE} "
            "ORDER BY timestamp DESC, id DESC", (source_person,)).fetchall()
        latest: dict[tuple[str, ...], sqlite3.Row] = {}
        for row in rows:
            if len(latest) >= limit:
                break
            latest.setdefault(tokens(row["summary"]), row)
        return [self._row_to_entry(row) for row in reversed(latest.values())]

    def person_facts(self, source_person: str, *, limit: int = PERSON_FACTS_SHOWN) -> list[SemanticMemoryEntry]:
        """What this person has said about themselves: the latest ``limit`` of it, the oldest first.

        Read back by kind. No query and no topic decides which of it is known.
        """
        if not source_person:
            return []
        rows = self._conn.execute(
            "SELECT * FROM semantic_memories WHERE source_person = ? AND kind = ? "
            "ORDER BY timestamp DESC, id DESC LIMIT ?", (source_person, PERSON_FACT, limit),
        ).fetchall()
        return [self._row_to_entry(row) for row in reversed(rows)]

    def recent(
        self,
        *,
        source_person: str = "",
        topic: str = "",
        limit: int = 20,
    ) -> list[SemanticMemoryEntry]:
        rows = self._conn.execute(
            """
            SELECT *
            FROM semantic_memories
            WHERE (? = '' OR source_person = ?)
              AND (? = '' OR topic = ?)
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (source_person, source_person, topic, topic, limit),
        ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> SemanticMemoryEntry:
        return SemanticMemoryEntry(
            id=row["id"],
            timestamp=row["timestamp"],
            kind=row["kind"],
            source_person=row["source_person"],
            topic=row["topic"],
            summary=row["summary"],
            content=row["content"],
            source=row["source"],
            confidence=row["confidence"],
            salience=row["salience"],
            tags=list(json.loads(row["tags_json"])),
        )


class MemPalaceSemanticMemory(SQLiteSemanticMemory):
    """Canonical local store plus optional MemPalace retrieval augmentation."""

    def __init__(self, db_path: str, config: SemanticMemoryConfig, *, research: bool = False) -> None:
        super().__init__(db_path=db_path, research=research)
        self._palace_path = os.path.expanduser(config.mempalace_path)
        self._search_memories = self._load_searcher()

    @staticmethod
    def _load_searcher():
        try:
            module = importlib.import_module("mempalace.searcher")
            return getattr(module, "search_memories", None)
        except Exception:
            return None

    def retrieve(
        self,
        query: str,
        *,
        source_person: str = "",
        topic: str = "",
        limit: int = 5,
        whole_store: bool = False,
    ) -> list[SemanticMemoryEntry]:
        local = super().retrieve(
            query,
            source_person=source_person,
            topic=topic,
            limit=limit,
            whole_store=whole_store,
        )
        if not callable(self._search_memories):
            return local

        try:
            raw_results = list(self._search_memories(query, palace_path=self._palace_path))
        except Exception:
            return local

        external: list[SemanticMemoryEntry] = []
        for item in raw_results[:limit]:
            content = str(getattr(item, "content", item))
            entry = SemanticMemoryEntry(
                kind="external",
                source_person=source_person,
                topic=topic,
                summary=_trim(content, limit=140),
                content=content,
                source="mempalace",
                confidence=0.8,
                salience=0.7,
                tags=["mempalace"],
            )
            entry.score = _score_entry(
                entry,
                query=query,
                source_person=source_person,
                topic=topic,
            )
            if not self._research:
                entry.timestamp = 0.0   # the palace does not say when it is from, and it is not from now
            external.append(entry)

        merged = {(entry.source, entry.summary): entry for entry in local}
        for entry in external:
            key = (entry.source, entry.summary)
            existing = merged.get(key)
            if existing is None or entry.score > existing.score:
                merged[key] = entry

        results = sorted(merged.values(), key=lambda entry: entry.score, reverse=True)
        return results[:limit]


def create_semantic_memory(
    db_path: str,
    config: SemanticMemoryConfig,
    *,
    research: bool = False,
):
    """Factory for semantic-memory backends."""
    if not config.enabled or config.backend == "none":
        return NullSemanticMemory()
    if config.backend == "mempalace":
        return MemPalaceSemanticMemory(db_path=db_path, config=config, research=research)
    return SQLiteSemanticMemory(db_path=db_path, research=research)


def derive_semantic_entries(
    *,
    config: SemanticMemoryConfig,
    user_id: str,
    user_message: str,
    assistant_response: str,
    topic: str = "",
    event_intensity: float = 0.0,
    life_influence: LifeInfluence | None = None,
    reply_length: str = "",
    lasting: tuple[tuple[str, str], ...] = (),
    lasting_meanings: tuple[tuple[str, str, str], ...] = (),
    every_preference: bool = False,
    learned: bool = False,
    images_note: str = "",
) -> list[SemanticMemoryEntry]:
    """Create canonical semantic-memory records from a completed turn.

    Nothing is recognised by wording here. ``reply_length`` is the standing
    wish about reply length that the reading of this message reported
    ("shorter", "longer" or nothing). ``lasting`` is what the reading says
    the message states for later, as (kind, verbatim span) pairs: a lasting
    preference of the person, something settled, or a fact about themselves.
    ``lasting_meanings`` says what such a span refers to where it only points
    back to something said before, as (kind, span, meaning); the record says
    that in the span's place. ``every_preference`` keeps each preference the
    message states; without it only the first is kept, as research does.
    ``learned`` says whether the turn took in learning material.
    ``images_note`` says that images came with the message and what they were
    read to show (``core.conversation_marks.image_note``); it stands on a line
    of its own, apart from what the person said.
    """
    entries: list[SemanticMemoryEntry] = []
    now = time.time()
    raw_text = f"User: {user_message}\n" + (f"{images_note}\n" if images_note else "") + (
        f"Assistant: {assistant_response}")
    base_salience = max(0.2, min(1.0, 0.35 + event_intensity * 0.5))
    if life_influence is not None:
        base_salience = min(1.0, base_salience + curiosity_salience_bonus(life_influence, learned))

    if config.write_raw_turns:
        entries.append(
            SemanticMemoryEntry(
                timestamp=now,
                kind="episode",
                source_person=user_id,
                topic=topic,
                summary=_trim(user_message if user_message.strip() or not images_note else images_note, limit=100),
                content=raw_text,
                source="conversation",
                confidence=0.6,
                salience=base_salience,
                tags=[tag for tag in [topic, "episode"] if tag],
            )
        )

    brief = {"shorter": True, "longer": False}.get(reply_length)
    if config.write_preferences and brief is not None:
        # The runtime's own tagged record of a wish about reply length. What the person said
        # in their own words is kept beside it, when the reading quoted that too.
        entries.append(SemanticMemoryEntry(
            timestamp=now, kind="preference", source_person=user_id,
            topic="response_style",
            summary="User preference: " + ("short answers." if brief else "detailed answers."),
            content=user_message, source="conversation", confidence=0.95,
            salience=max(base_salience, 0.65),
            tags=["preference", "response_style", BRIEF_REPLIES_TAG if brief else DETAILED_REPLIES_TAG],
        ))
    meanings: dict[tuple[str, str], str] = {}
    for stated, said, meaning in lasting_meanings:
        meanings.setdefault((stated, said), _trim(meaning, limit=LASTING_MEANING_CHARS))
    wanted = {PREFERENCE: config.write_preferences, "decision": config.write_decisions}
    # How many of each one turn keeps, in the order the reading gives them.
    most = {PREFERENCE: len(lasting) if every_preference else 1, "decision": 1}
    quoted: list[tuple[int, SemanticMemoryEntry]] = []
    for kind, (label, confidence, salience) in _LASTING_RECORDS.items():
        found = [(place, stated, said) for place, (stated, said) in enumerate(lasting)
                 if stated == kind and said.strip()]
        for place, stated, said in found[:most[kind]] if wanted[kind] else ():
            quoted.append((place, SemanticMemoryEntry(
                timestamp=now, kind=kind, source_person=user_id, topic=topic,
                summary=label + (meanings.get((stated, said)) or _trim(said, limit=120)), content=user_message,
                source="conversation", confidence=confidence, salience=max(base_salience, salience),
                tags=[tag for tag in [topic, kind] if tag],
            )))
    entries += [entry for _, entry in sorted(quoted, key=lambda item: item[0])]   # in the order they were stated
    if config.write_preferences:
        # As many as the message states, each in the person's own words (or what these refer to)
        # and nothing beside them: the message they stood in is the episode's.
        entries += [SemanticMemoryEntry(
            timestamp=now, kind=PERSON_FACT, source_person=user_id,
            summary=meanings.get((stated, said)) or _trim(said, limit=PERSON_FACT_CHARS),
            content=meanings.get((stated, said)) or said.strip(), source="conversation",
            confidence=0.9, salience=max(base_salience, 0.7), tags=[PERSON_FACT],
        ) for stated, said in lasting if stated == PERSON_FACT and said.strip()]

    return entries
