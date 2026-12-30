"""The character's own life in the normal app: one mood, a wake now and then, and messages that arrive.

``OwnLife`` belongs to a ``SessionManager``. It does four things.

* **One mood.** Every conversation's pipeline is given the same emotional
  engine (:class:`SharedMood`), so the mood is the character's, not a chat's.
  Time passes for it once.
* **The wake.** At the owner's interval it wakes the character, gathers its
  agenda (its own subjects, unfinished plans, matters left open with people,
  experience not yet digested, how it feels about each person) and lets the one
  decision function pick what to do (``pipeline/own_life.py``). It then routes
  what was picked: reflection to the waiting experience, a pursuit to its own
  tools, a message to the person's own conversation, where it is decided,
  written, reviewed and gated like any reply.
* **Delivery.** A message of its own goes to the person's channel: an inbox the
  web chat reads live and on return, Telegram, or the console.
* **The cap.** Every model call a wake makes is counted against the owner's
  hourly cap. When the cap is reached no request is made until the hour rolls.

It holds no rule about when to speak, to whom or how: only when it may wake and
how many calls it may spend. Its store is ``<data_dir>/shared/own_life.db``.
"""

from __future__ import annotations

import asyncio
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial
import json
import logging
import os
import secrets
import sqlite3
import threading
from typing import Any, Callable

from core.clock import clock as time
from core.clock import identifiers as uuid
from core.emotional_engine import EmotionalEngine
from core.inference import CallCapReached, call_gate, inference_turn
from core.memory.relationship import RelationshipMemory
from core.mood_profile import MoodProfile
from core.own_life import (
    BACKLOG, LOOK_BACK, Matter, Person, latest_by_relationship, matter_of, sated, settle, settled_dynamics,
)
from core.types import TaskPlan, TaskStatus, TaskStep, ToolObservation, ToolResult, UnresolvedItem
from core.willingness import DecisionState, Personality, RelationshipDynamics
from pipeline.own_life import CAP_STOPPED, PLAN_NOT_TAKEN
from pipeline.pending_thought import (
    mark_session_work_finished,
    mark_session_work_started,
    session_has_active_work,
)
from runtime.learning_intake import LearningPayload, LearningRequest
from runtime.llm.lazy import LazyLLMBackend
from runtime.people import (
    OWNER_LAST_ACCOUNT_KEY,
    OWNER_SESSION_CHAT,
    _parse_account_pair,
    accounts_for,
    configured_owner_accounts,
    is_owner_or_self_pending,
    is_owner_rel_key,
    owner_only_active,
    owner_rel_key,
    resolve_rel_key,
)

log = logging.getLogger(__name__)

LIFE_SESSION = ("life:self:own", "life:self", "self")   # session key, relationship key, user id
OFFERS_SERVICE = ("web:offers:offers", "web:offers")     # service session key, relationship key
HOUR = 3600.0
OWN_CALLS = 5          # generation calls one wake may spend, like a turn; the hourly cap counts every call
WAITING_SHOWN = 8      # how many waiting experiences are put on the agenda (a bound on its size)
# The fewest calls a message of its own needs to go all the way: its private thought, the writing
# and one review. A message is not started with fewer left under the hourly cap.
MESSAGE_CALLS = 3
# Maximum number of other known people surfaced to the message reader for loyalty pricing.
KNOWN_PEOPLE_LIMIT = 32
# Delivered inbox rows are kept a while and then let go: at most this many per person, and none
# older than this.
INBOX_KEEP = 50
INBOX_KEEP_SECONDS = 30 * 24 * HOUR
# Structural safety bound on how many unfinished plans are held/loaded onto the agenda at once.
# Not a behavioral rule: holding unfinished plans lowers starting another through continuous
# state (``unfinished_plan_load``).
MAX_HELD_PLANS = 16
LEARNING_PLAN_BASIS = "offered_learning"
OPEN_PLAN_STATUSES = (
    TaskStatus.PENDING.value,
    TaskStatus.IN_PROGRESS.value,
    TaskStatus.FAILED.value,
    TaskStatus.BLOCKED.value,
)
# One holder at a time per stored plan (Round H3). A holder is this run's id and a random part. The run
# id is chosen when the process starts, so a holder left behind by a process that stopped or crashed
# names another run and holds nothing; within this run a holder counts only until it is let go. No
# timer or timeout releases a plan.
RUN_ID = secrets.token_hex(8)
_LIVE_HOLDERS: set[str] = set()
_HOLDERS_LOCK = threading.Lock()
# Why a path did not carry a stored plan on, or why a save was not written. Kept in the wake entry,
# the turn's plan events or the log.
PLAN_HELD = "another conversation or wake is carrying this plan on"
PLAN_CLOSED = "the plan was finished or dropped elsewhere"
PLAN_GONE = "the plan is no longer stored"
PLAN_EXISTS = "a plan with this id is already stored"
PLAN_STALE = "the stored plan changed since this copy was read"
PLAN_STORE_UNAVAILABLE = "the plan store could not be reached"


def _tool_result_to_dict(result: ToolResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "tool_name": result.tool_name,
        "success": bool(result.success),
        "output": str(result.output or ""),
        "error": result.error,
        "metadata": dict(result.metadata or {}),
        "latency_ms": float(result.latency_ms or 0.0),
        "side_effect_summary": str(result.side_effect_summary or ""),
    }


def _tool_result_from_dict(data: dict[str, Any] | None) -> ToolResult | None:
    if not isinstance(data, dict):
        return None
    return ToolResult(
        tool_name=str(data.get("tool_name") or ""),
        success=bool(data.get("success", False)),
        output=str(data.get("output") or ""),
        error=data.get("error"),
        metadata=dict(data.get("metadata") or {}),
        latency_ms=float(data.get("latency_ms") or 0.0),
        side_effect_summary=str(data.get("side_effect_summary") or ""),
    )


def plan_to_dict(plan: TaskPlan) -> dict[str, Any]:
    """Serialize a TaskPlan with all step states and execution receipts."""
    return {
        "id": plan.id,
        "goal": plan.goal,
        "status": plan.status.value,
        "current_step_index": int(plan.current_step_index),
        "created_at": float(plan.created_at),
        "completed_at": plan.completed_at,
        "origin_decision_id": str(plan.origin_decision_id or ""),
        "component_id": str(plan.component_id or ""),
        "persistence_drive": float(plan.persistence_drive),
        "steps": [
            {
                "id": step.id,
                "tool_name": step.tool_name,
                "arguments": dict(step.arguments or {}),
                "description": step.description,
                "status": step.status.value,
                "result": _tool_result_to_dict(step.result),
                "observation": (
                    {"summary": step.observation.summary}
                    if step.observation is not None else None
                ),
                "started_at": step.started_at,
                "completed_at": step.completed_at,
            }
            for step in plan.steps
        ],
    }


def plan_from_dict(data: dict[str, Any]) -> TaskPlan:
    """Rebuild a TaskPlan with its step statuses and execution receipts."""
    steps: list[TaskStep] = []
    for raw in data.get("steps") or ():
        if not isinstance(raw, dict):
            continue
        obs_raw = raw.get("observation")
        obs = ToolObservation(summary=str(obs_raw.get("summary") or "")) if isinstance(obs_raw, dict) else None
        status_raw = str(raw.get("status") or TaskStatus.PENDING.value)
        try:
            step_status = TaskStatus(status_raw)
        except ValueError:
            step_status = TaskStatus.PENDING
        steps.append(TaskStep(
            id=str(raw.get("id") or f"s{len(steps) + 1}"),
            tool_name=str(raw.get("tool_name") or ""),
            arguments=dict(raw.get("arguments") or {}),
            description=str(raw.get("description") or ""),
            status=step_status,
            result=_tool_result_from_dict(raw.get("result")),
            observation=obs,
            started_at=raw.get("started_at"),
            completed_at=raw.get("completed_at"),
        ))
    plan_status_raw = str(data.get("status") or TaskStatus.PENDING.value)
    try:
        plan_status = TaskStatus(plan_status_raw)
    except ValueError:
        plan_status = TaskStatus.PENDING
    return TaskPlan(
        id=str(data.get("id") or ""),
        goal=str(data.get("goal") or ""),
        steps=steps,
        status=plan_status,
        current_step_index=int(data.get("current_step_index") or 0),
        created_at=float(data.get("created_at") or time.time()),
        completed_at=data.get("completed_at"),
        origin_decision_id=str(data.get("origin_decision_id") or ""),
        component_id=str(data.get("component_id") or ""),
        persistence_drive=float(data.get("persistence_drive") or 0.5),
    )


@dataclass
class PlanRecord:
    """A persisted multi-step plan kept beside interests and person matters in ``LifeStore``."""

    id: str
    owner_kind: str  # "person" or "self"
    rel_key: str     # canonical "<platform>:<user>" for person plans; "" for self plans
    session_key: str
    plan: TaskPlan
    interest_key: str = ""
    plan_basis: str = ""
    basis_quote: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    # Round H3. ``version`` is the stored version this copy was read at (0: never stored); ``holder`` is
    # set only while this path holds the plan (``LifeStore.take_plan``); ``events_seen`` is how many of
    # ``events`` were stored when it was read, so a holder keeps what others appended meanwhile.
    version: int = field(default=0, compare=False)
    holder: str = field(default="", compare=False, repr=False)
    events_seen: int = field(default=0, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.owner_kind not in ("person", "self"):
            raise ValueError("Plan owner_kind must be 'person' or 'self'")
        if self.owner_kind == "person":
            self.rel_key = _rel_key_from_target(self.rel_key) or _rel_key_from_target(self.session_key) or str(self.rel_key or "")
        else:
            self.rel_key = ""
        now = time.time()
        if not self.created_at:
            self.created_at = float(self.plan.created_at or now)
        if not self.updated_at:
            self.updated_at = self.created_at

    @property
    def status(self) -> str:
        return self.plan.status.value

    @property
    def origin_decision_id(self) -> str:
        return str(self.plan.origin_decision_id or "")

    @property
    def is_learning(self) -> bool:
        return self.plan_basis == LEARNING_PLAN_BASIS

    @property
    def is_open(self) -> bool:
        return bool(self.origin_decision_id) and self.plan.status in (
            TaskStatus.PENDING, TaskStatus.IN_PROGRESS, TaskStatus.FAILED, TaskStatus.BLOCKED,
        )

    @property
    def is_stalled(self) -> bool:
        return self.plan.status in (TaskStatus.FAILED, TaskStatus.BLOCKED)

    @property
    def progress(self) -> float:
        total = max(1, len(self.plan.steps))
        return self.plan.steps_completed / total

    @property
    def remaining_steps(self) -> list[TaskStep]:
        return [
            s for s in self.plan.steps
            if s.status not in (TaskStatus.COMPLETED, TaskStatus.DROPPED)
        ]

    @property
    def step_tools(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.tool_name for s in self.plan.steps if s.tool_name))

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "plan": plan_to_dict(self.plan),
            "plan_basis": self.plan_basis,
            "basis_quote": self.basis_quote,
            "events": list(self.events),
        }

    def to_study_dict(self) -> dict[str, Any]:
        """Owner-facing summary for the Study page and Study log."""
        steps = []
        for step in self.plan.steps:
            res = step.result
            receipt = None
            if res is not None:
                receipt = {
                    "tool_name": res.tool_name,
                    "success": bool(res.success),
                    "error": res.error,
                    "refused": bool((res.metadata or {}).get("refused", False)),
                    "refusal_code": (res.metadata or {}).get("refusal_code", ""),
                    "execution_started": bool((res.metadata or {}).get("execution_started", True)),
                    "side_effect_summary": res.side_effect_summary,
                }
            steps.append({
                "id": step.id,
                "tool_name": step.tool_name,
                "arguments": dict(step.arguments or {}),
                "description": step.description,
                "status": step.status.value,
                "receipt": receipt,
                "started_at": step.started_at,
                "completed_at": step.completed_at,
            })
        return {
            "id": self.id,
            "owner_kind": self.owner_kind,
            "for_whom": self.rel_key if self.owner_kind == "person" else "self",
            "rel_key": self.rel_key,
            "session_key": self.session_key,
            "goal": self.plan.goal,
            "status": self.plan.status.value,
            "origin_decision_id": self.origin_decision_id,
            "interest_key": self.interest_key,
            "plan_basis": self.plan_basis,
            "basis_quote": self.basis_quote,
            "steps_done": self.plan.steps_completed,
            "steps_total": len(self.plan.steps),
            "steps_failed": self.plan.steps_failed,
            "current_step_index": self.plan.current_step_index,
            "steps": steps,
            "events": list(self.events),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> PlanRecord:
        payload = json.loads(row["data"])
        plan = plan_from_dict(payload.get("plan") or {})
        if not plan.id:
            plan.id = str(row["id"])
        if not plan.origin_decision_id and row["origin_decision_id"]:
            plan.origin_decision_id = str(row["origin_decision_id"])
        events = list(payload.get("events") or [])
        return cls(
            id=str(row["id"]),
            owner_kind=str(row["owner_kind"]),
            rel_key=str(row["rel_key"] or ""),
            session_key=str(row["session_key"] or ""),
            plan=plan,
            interest_key=str(row["interest_key"] or ""),
            plan_basis=str(payload.get("plan_basis") or ""),
            basis_quote=str(payload.get("basis_quote") or ""),
            events=events,
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            version=int(row["version"]),
            events_seen=len(events),
        )

    def take_over(self, stored: PlanRecord) -> None:
        """Become the plan as stored now, held by this path, in place (Round H3).

        Every reference to this copy (the wake's agenda, the turn's open plans) then sees what the path
        carries on, as it did when each path worked on the copy it read.
        """
        self.plan = stored.plan
        self.events = stored.events
        self.interest_key = stored.interest_key
        self.plan_basis = stored.plan_basis
        self.basis_quote = stored.basis_quote
        self.updated_at = stored.updated_at
        self.version = stored.version
        self.holder = stored.holder
        self.events_seen = stored.events_seen


class NotDelivered(Exception):
    """A channel did not take a message: it is not running, or there is no channel for it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Channel:
    """A way to reach people on one platform. ``send`` is async (chat_id, user_id, text) and raises
    when the message did not go out; ``running`` says whether it can take a message now."""
    send: Callable[..., Any]
    running: Callable[[], bool] = lambda: True


def own_life_path(data_dir: str) -> str:
    return os.path.join(data_dir, "shared", "own_life.db")


def _rel_key_from_target(target: str, config: Any = None) -> str:
    """Extract ``platform:user_id`` from a session key (``platform:user_id:chat_id``) or rel key."""
    parts = str(target or "").split(":", 2)
    if len(parts) >= 2 and parts[0] and parts[1]:
        raw = f"{parts[0]}:{parts[1]}"
        return resolve_rel_key(config, raw) if config is not None else raw
    return ""


def _infer_rel_key(matter: str, config: Any = None) -> str:
    """Infer ``platform:user_id`` from a matter id when the id carries a platform-qualified key."""
    text = str(matter or "")
    for prefix in ("person:", "grievance:", "backlog:session:"):
        if text.startswith(prefix):
            return _rel_key_from_target(text[len(prefix):], config)
    return ""


class LifeStore:
    """What the character's own life keeps between wakes. Opened per use; safe from any thread."""

    def __init__(self, path: str, *, config: Any = None, run_id: str = "") -> None:
        self.path = path
        self.config = config
        self.run_id = run_id or RUN_ID
        self._lock = threading.Lock()
        self._ready = False

    def _open(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        if not self._ready:
            connection.executescript(
                "PRAGMA journal_mode=WAL;"
                "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS people (key TEXT PRIMARY KEY, rel_key TEXT NOT NULL, user_id TEXT NOT NULL,"
                " data TEXT NOT NULL, updated_at REAL NOT NULL);"
                "CREATE TABLE IF NOT EXISTS inbox (id TEXT PRIMARY KEY, rel_key TEXT NOT NULL, session_key TEXT NOT NULL,"
                " message TEXT NOT NULL, created_at REAL NOT NULL, delivered_at REAL, via TEXT NOT NULL DEFAULT '');"
                "CREATE TABLE IF NOT EXISTS calls (at REAL NOT NULL);"
                "CREATE TABLE IF NOT EXISTS taken (matter TEXT NOT NULL, at REAL NOT NULL,"
                " receipts TEXT NOT NULL DEFAULT '[]', rel_key TEXT NOT NULL DEFAULT '');"
                "CREATE TABLE IF NOT EXISTS plans ("
                " id TEXT PRIMARY KEY, owner_kind TEXT NOT NULL,"
                " rel_key TEXT NOT NULL DEFAULT '', session_key TEXT NOT NULL DEFAULT '',"
                " status TEXT NOT NULL, origin_decision_id TEXT NOT NULL DEFAULT '',"
                " interest_key TEXT NOT NULL DEFAULT '', data TEXT NOT NULL,"
                " created_at REAL NOT NULL, updated_at REAL NOT NULL,"
                " holder TEXT NOT NULL DEFAULT '', version INTEGER NOT NULL DEFAULT 1);"
                "CREATE INDEX IF NOT EXISTS idx_plans_rel_key ON plans(rel_key);"
                "CREATE INDEX IF NOT EXISTS idx_plans_status ON plans(status);")
            cols = {row["name"] for row in connection.execute("PRAGMA table_info(taken)")}
            if "rel_key" not in cols:
                try:
                    connection.execute("ALTER TABLE taken ADD COLUMN rel_key TEXT NOT NULL DEFAULT ''")
                    connection.commit()
                except sqlite3.OperationalError as error:
                    if "duplicate column" not in str(error):
                        raise
            # Round H3: who holds a plan and the version a save is checked against. Rows of an older
            # database start held by nobody, at version 1.
            plan_cols = {row["name"] for row in connection.execute("PRAGMA table_info(plans)")}
            for column, definition in (("holder", "TEXT NOT NULL DEFAULT ''"),
                                       ("version", "INTEGER NOT NULL DEFAULT 1")):
                if column in plan_cols:
                    continue
                try:
                    connection.execute(f"ALTER TABLE plans ADD COLUMN {column} {definition}")
                    connection.commit()
                except sqlite3.OperationalError as error:
                    if "duplicate column" not in str(error):
                        raise
            self._ready = True
        return connection

    def _run(self, sql: str, params: tuple = (), *, fetch: bool = False):
        with self._lock:
            connection = self._open()
            try:
                rows = connection.execute(sql, params).fetchall() if fetch else connection.execute(sql, params)
                connection.commit()
                return rows
            finally:
                connection.close()

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    def get(self, key: str, default: Any = None) -> Any:
        if not self.exists():
            return default
        rows = self._run("SELECT value FROM state WHERE key = ?", (key,), fetch=True)
        return json.loads(rows[0]["value"]) if rows else default

    def put(self, key: str, value: Any) -> None:
        self._run("INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                  (key, json.dumps(value, ensure_ascii=False, default=str)))

    def record_owner_account(self, platform: str, account_id: str) -> None:
        """Record the owner account that most recently wrote (Round H1)."""
        plat = str(platform or "").strip().lower()
        acct = str(account_id or "").strip()
        if plat and acct:
            self.put(OWNER_LAST_ACCOUNT_KEY, f"{plat}:{acct}")

    def last_owner_account(self) -> str | None:
        """Return the last-used owner account string (``platform:id``), or None."""
        value = self.get(OWNER_LAST_ACCOUNT_KEY)
        return str(value) if value else None

    # people ---------------------------------------------------------------
    def save_person(self, key: str, rel_key: str, user_id: str, data: dict) -> None:
        self._run("INSERT INTO people (key, rel_key, user_id, data, updated_at) VALUES (?, ?, ?, ?, ?)"
                  " ON CONFLICT(key) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
                  (key, rel_key, user_id, json.dumps(data, ensure_ascii=False, default=str), time.time()))

    def people(self) -> list[dict]:
        if not self.exists():
            return []
        return [{"key": row["key"], "rel_key": row["rel_key"], "user_id": row["user_id"],
                 "updated_at": row["updated_at"], **json.loads(row["data"])}
                for row in self._run("SELECT * FROM people ORDER BY updated_at", fetch=True)]

    def update_person_relationship(self, rel_key: str, dynamics: RelationshipDynamics, trust: float) -> None:
        """Refresh every cached conversation for this person's relationship."""
        payload = json.dumps(dynamics.to_dict())
        cfg = self.config
        canonical = resolve_rel_key(cfg, rel_key) if cfg is not None else rel_key
        if cfg is not None and is_owner_rel_key(cfg, canonical):
            with self._lock, closing(self._open()) as connection, connection:
                keys = [
                    row["key"]
                    for row in connection.execute("SELECT key, rel_key FROM people").fetchall()
                    if row["rel_key"] == canonical or resolve_rel_key(cfg, row["rel_key"]) == canonical
                ]
                if keys:
                    connection.executemany(
                        "UPDATE people SET data = json_set(data, '$.dynamics', json(?), '$.trust', ?) WHERE key = ?",
                        [(payload, trust, key) for key in keys],
                    )
            return
        self._run("UPDATE people SET data = json_set(data, '$.dynamics', json(?), '$.trust', ?) WHERE rel_key = ?",
                  (payload, trust, rel_key))

    def forget_person(self, rel_key: str, *, config: Any = None) -> dict[str, int]:
        """Remove every own-life record about ``rel_key``: person row, matters, inbox, and taken entries."""
        if not self.exists():
            return {"people": 0, "inbox": 0, "taken": 0}
        cfg = config if config is not None else self.config
        canonical = resolve_rel_key(cfg, rel_key) if cfg is not None else rel_key
        is_owner = cfg is not None and is_owner_rel_key(cfg, canonical)
        _platform, _sep, user_id = canonical.partition(":")
        with self._lock:
            connection = self._open()
            try:
                all_people = connection.execute(
                    "SELECT key, rel_key, data FROM people",
                ).fetchall()
                rows = [
                    row for row in all_people
                    if row["rel_key"] == canonical
                    or (is_owner and resolve_rel_key(cfg, row["rel_key"]) == canonical)
                ]
                matched_rels: set[str] = {canonical}
                matter_ids: set[str] = set()
                for row in rows:
                    if row["rel_key"]:
                        matched_rels.add(str(row["rel_key"]))
                    try:
                        payload = json.loads(row["data"])
                    except (TypeError, ValueError):
                        payload = {}
                    for matter in payload.get("matters") or ():
                        if isinstance(matter, dict) and matter.get("id"):
                            matter_ids.add(str(matter["id"]))
                if is_owner:
                    matched_rels.add("console:user")
                for prow in connection.execute(
                    "SELECT id, rel_key, session_key FROM plans WHERE owner_kind = 'person'",
                ).fetchall():
                    prow_rel = str(prow["rel_key"] or "")
                    prow_sess = str(prow["session_key"] or "")
                    if (
                        prow_rel == canonical
                        or prow_sess.startswith(f"{canonical}:")
                        or (
                            is_owner
                            and (
                                resolve_rel_key(cfg, prow_rel) == canonical
                                or _rel_key_from_target(prow_sess, cfg) == canonical
                            )
                        )
                    ):
                        matter_ids.add(f"plan:{prow['id']}")
                people_keys = [(row["key"],) for row in rows]
                people_deleted = (
                    connection.executemany("DELETE FROM people WHERE key = ?", people_keys).rowcount
                    if people_keys else 0
                )
                if is_owner:
                    inbox_ids = [
                        (row["id"],)
                        for row in connection.execute("SELECT id, rel_key FROM inbox").fetchall()
                        if row["rel_key"] == canonical or resolve_rel_key(cfg, row["rel_key"]) == canonical
                    ]
                    inbox_deleted = (
                        connection.executemany("DELETE FROM inbox WHERE id = ?", inbox_ids).rowcount
                        if inbox_ids else 0
                    )
                else:
                    inbox_deleted = connection.execute(
                        "DELETE FROM inbox WHERE rel_key = ?", (canonical,),
                    ).rowcount
                exact_legacy: set[str] = set()
                prefix_legacy_list: list[str] = []
                for key_item in matched_rels:
                    exact_legacy.update({
                        f"person:{key_item}",
                        f"grievance:{key_item}",
                        f"care:{key_item}",
                        f"backlog:session:{key_item}",
                        f"follow_up:{key_item}",
                    })
                    prefix_legacy_list.extend([
                        f"person:{key_item}:",
                        f"grievance:{key_item}:",
                        f"care:{key_item}:",
                        f"backlog:session:{key_item}:",
                        f"follow_up:{key_item}:",
                    ])
                if user_id:
                    exact_legacy.add(f"follow_up:{user_id}")
                    prefix_legacy_list.append(f"follow_up:{user_id}:")
                prefix_legacy = tuple(prefix_legacy_list)
                to_delete: list[tuple[int]] = []
                for row in connection.execute("SELECT rowid, matter, rel_key FROM taken").fetchall():
                    row_rel = str(row["rel_key"] or "")
                    matter = str(row["matter"] or "")
                    if row_rel:
                        resolved_row_rel = resolve_rel_key(cfg, row_rel) if cfg is not None else row_rel
                        if row_rel == canonical or (is_owner and resolved_row_rel == canonical):
                            to_delete.append((row["rowid"],))
                    elif (
                        matter in matter_ids
                        or matter in exact_legacy
                        or any(matter.startswith(prefix) for prefix in prefix_legacy)
                    ):
                        to_delete.append((row["rowid"],))
                taken_deleted = 0
                if to_delete:
                    taken_deleted = connection.executemany(
                        "DELETE FROM taken WHERE rowid = ?", to_delete,
                    ).rowcount
                if is_owner:
                    connection.execute(
                        "DELETE FROM state WHERE key = ?",
                        (OWNER_LAST_ACCOUNT_KEY,),
                    )
                connection.commit()
                return {
                    "people": int(people_deleted),
                    "inbox": int(inbox_deleted),
                    "taken": int(taken_deleted),
                }
            finally:
                connection.close()

    # inbox ----------------------------------------------------------------
    def post(self, rel_key: str, session_key: str, message: str, *, via: str = "") -> str:
        identifier = uuid.uuid4().hex
        self._run("INSERT INTO inbox (id, rel_key, session_key, message, created_at, via) VALUES (?, ?, ?, ?, ?, ?)",
                  (identifier, rel_key, session_key, message, time.time(), via))
        return identifier

    def waiting(self, rel_key: str) -> list[dict]:
        """Messages for this person that their page has not acknowledged yet, oldest first."""
        if not self.exists():
            return []
        return [dict(row) for row in self._run(
            "SELECT id, session_key, message, created_at FROM inbox WHERE rel_key = ? AND delivered_at IS NULL"
            " ORDER BY created_at", (rel_key,), fetch=True)]

    def delivered(self, rel_key: str, identifiers: list[str]) -> int:
        """The page acknowledged these: they reached this person. Only the person's own messages are marked."""
        marked = 0
        for identifier in identifiers:
            rows = self._run("UPDATE inbox SET delivered_at = ? WHERE id = ? AND rel_key = ? AND delivered_at IS NULL"
                             " RETURNING id", (time.time(), str(identifier), rel_key), fetch=True)
            marked += len(rows)
        if marked:
            self.prune(rel_key)
        return marked

    def prune(self, rel_key: str) -> None:
        """Let delivered messages go: none older than ``INBOX_KEEP_SECONDS``, at most ``INBOX_KEEP`` per person."""
        self._run("DELETE FROM inbox WHERE rel_key = ? AND delivered_at IS NOT NULL AND delivered_at < ?",
                  (rel_key, time.time() - INBOX_KEEP_SECONDS))
        self._run("DELETE FROM inbox WHERE rel_key = ? AND delivered_at IS NOT NULL AND id NOT IN ("
                  " SELECT id FROM inbox WHERE rel_key = ? AND delivered_at IS NOT NULL"
                  " ORDER BY delivered_at DESC LIMIT ?)", (rel_key, rel_key, INBOX_KEEP))

    # the cap --------------------------------------------------------------
    def calls_since(self, since: float) -> int:
        if not self.exists():
            return 0
        return int(self._run("SELECT COUNT(*) AS n FROM calls WHERE at > ?", (since,), fetch=True)[0]["n"])

    def count_call(self) -> None:
        now = time.time()
        self._run("INSERT INTO calls (at) VALUES (?)", (now,))
        self._run("DELETE FROM calls WHERE at < ?", (now - 2 * HOUR,))

    # what was taken up ----------------------------------------------------
    def take_up(self, matter: str, receipts: list[dict] | None = None, *, rel_key: str = "") -> None:
        now = time.time()
        raw_rel = str(rel_key or "").strip()
        if raw_rel:
            owner_rel = resolve_rel_key(self.config, raw_rel) if self.config is not None else raw_rel
        else:
            owner_rel = _infer_rel_key(matter, self.config)
        self._run("INSERT INTO taken (matter, at, receipts, rel_key) VALUES (?, ?, ?, ?)",
                  (matter, now, json.dumps(receipts or [], ensure_ascii=False, default=str), owner_rel))
        self._run("DELETE FROM taken WHERE at < ?", (now - 14 * 24 * HOUR,))

    def taken_up(self, now: float) -> dict[str, float]:
        if not self.exists():
            return {}
        times: dict[str, list[float]] = {}
        for row in self._run("SELECT matter, at FROM taken", fetch=True):
            times.setdefault(row["matter"], []).append(row["at"])
        return {matter: sated(tuple(when), now) for matter, when in times.items()}

    def receipts_of(self, matter: str) -> list[dict]:
        if not self.exists():
            return []
        rows = self._run("SELECT receipts FROM taken WHERE matter = ? ORDER BY at", (matter,), fetch=True)
        return [item for row in rows for item in json.loads(row["receipts"])][-8:]

    # plans ----------------------------------------------------------------
    def save_plan(self, record: PlanRecord, *, learning: LearningPayload | None = None) -> bool:
        """Persist the plan and any unread payload together, releasing it when the plan closes.

        Every save is checked against the stored plan first (Round H3). A record that was never stored
        is inserted, and refused when its id is already taken. A stored plan is written by the path that
        holds it, or, while nobody holds it, from a copy at the stored version; a stale copy is refused,
        never written over, and a plan removed meanwhile is not put back. The holder keeps the events
        others appended while it held the plan. Returns whether the plan was written.
        """
        now = time.time()
        record.updated_at = now
        if not record.created_at:
            record.created_at = now
        rel_key = (
            _rel_key_from_target(record.rel_key)
            or _rel_key_from_target(record.session_key)
            or record.rel_key
            if record.owner_kind == "person" else ""
        )
        record.rel_key = rel_key
        with self._lock, closing(self._open()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT holder, version, data FROM plans WHERE id = ?", (record.id,)).fetchone()
            refusal = self._plan_save_refusal(record, row)
            if refusal:
                log.warning("Plan %s was not saved: %s", record.id, refusal)
                return False
            record.events = self._events_to_keep(record, row)
            data = json.dumps(record.to_storage_dict(), ensure_ascii=False, default=str)
            if row is None:
                version = 1
                connection.execute(
                    "INSERT INTO plans (id, owner_kind, rel_key, session_key, status, origin_decision_id,"
                    " interest_key, data, created_at, updated_at, version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (record.id, record.owner_kind, rel_key, record.session_key, record.status,
                     record.origin_decision_id, record.interest_key, data, record.created_at, record.updated_at,
                     version),
                )
            else:
                version = int(row["version"]) + 1
                connection.execute(
                    "UPDATE plans SET status = ?, origin_decision_id = ?, interest_key = ?, data = ?,"
                    " updated_at = ?, version = ? WHERE id = ?",
                    (record.status, record.origin_decision_id, record.interest_key, data, record.updated_at,
                     version, record.id),
                )
            if learning is not None:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS learning_payloads ("
                    " plan_id TEXT PRIMARY KEY REFERENCES plans(id) ON DELETE CASCADE,"
                    " urls TEXT NOT NULL, inline_text TEXT NOT NULL, actor TEXT NOT NULL, sitting TEXT NOT NULL)"
                )
                connection.execute(
                    "INSERT INTO learning_payloads (plan_id, urls, inline_text, actor, sitting) VALUES (?, ?, ?, ?, ?)",
                    (record.id, json.dumps(learning.request.urls, ensure_ascii=False), learning.request.inline_text,
                     learning.actor, learning.sitting),
                )
            elif record.is_learning and not record.is_open:
                connection.execute("DELETE FROM learning_payloads WHERE plan_id = ?", (record.id,))
        record.version = version
        record.events_seen = len(record.events)
        return True

    def _plan_save_refusal(self, record: PlanRecord, row: sqlite3.Row | None) -> str:
        """Why this save must not be written over the stored plan ``row``; empty when it may be."""
        if row is None:
            return PLAN_GONE if record.version else ""
        current = str(row["holder"] or "")
        if record.holder:
            return "" if current == record.holder else PLAN_HELD
        if not record.version:
            return PLAN_EXISTS
        if self._held_elsewhere(current, record.holder):
            return PLAN_HELD
        return "" if int(row["version"]) == record.version else PLAN_STALE

    @staticmethod
    def _events_to_keep(record: PlanRecord, row: sqlite3.Row | None) -> list[dict[str, Any]]:
        """The record's events and, for the holder, those others appended while it held the plan."""
        if row is None or not record.holder or int(row["version"]) == record.version:
            return record.events
        stored = list(json.loads(row["data"]).get("events") or [])
        seen = record.events_seen
        return [*record.events[:seen], *stored[seen:], *record.events[seen:]]

    def new_holder(self) -> str:
        """A holder for one path carrying a plan on: this run's id and a random part."""
        return f"{self.run_id}:{secrets.token_hex(6)}"

    def _held_elsewhere(self, current: str, holder: str) -> bool:
        """Whether ``current`` holds the plan for another path: taken in this run and not let go yet.

        A holder from another run (a process that stopped or crashed) or one already let go holds
        nothing, so a plan is never blocked past the run that took it.
        """
        if not current or current == holder:
            return False
        run, _, _ = current.partition(":")
        with _HOLDERS_LOCK:
            return run == self.run_id and current in _LIVE_HOLDERS

    def take_plan(self, plan_id: str, holder: str, *, stored: bool = True) -> tuple[PlanRecord | None, str]:
        """Take one open plan for one path while a step of it runs and is saved (Round H3).

        A check-and-update in one transaction: the plan is taken when nobody holds it or its holder is
        void. Returns the plan as stored now, held by ``holder``, and ""; or None and why not. A plan
        that was never stored (``stored`` False) and is not in the store gives None and "": the path
        carries on its own copy, as before.
        """
        if not plan_id or not self.exists():
            return None, (PLAN_GONE if stored else "")
        try:
            with self._lock, closing(self._open()) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchone()
                if row is None:
                    return None, (PLAN_GONE if stored else "")
                if self._held_elsewhere(str(row["holder"] or ""), holder):
                    return None, PLAN_HELD
                record = PlanRecord.from_row(row)
                if not record.is_open:
                    return None, PLAN_CLOSED
                with _HOLDERS_LOCK:
                    _LIVE_HOLDERS.add(holder)
                connection.execute("UPDATE plans SET holder = ? WHERE id = ?", (holder, plan_id))
        except sqlite3.Error:
            with _HOLDERS_LOCK:
                _LIVE_HOLDERS.discard(holder)
            log.exception("Could not take plan %s", plan_id)
            return None, PLAN_STORE_UNAVAILABLE
        record.holder = holder
        return self._normalize_plan_record(record), ""

    def release_plan(self, plan_id: str, holder: str) -> None:
        """Let go of a plan ``holder`` took. The hold ends here even when the store cannot be written."""
        with _HOLDERS_LOCK:
            _LIVE_HOLDERS.discard(holder)
        try:
            with self._lock, closing(self._open()) as connection, connection:
                connection.execute("UPDATE plans SET holder = '' WHERE id = ? AND holder = ?", (plan_id, holder))
        except sqlite3.Error:
            log.exception("Could not clear the holder of plan %s; it holds nothing now", plan_id)

    def get_learning_payload(self, plan_id: str) -> LearningPayload | None:
        if not self.exists() or not plan_id:
            return None
        with self._lock, closing(self._open()) as connection:
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'learning_payloads'").fetchone():
                return None
            row = connection.execute("SELECT * FROM learning_payloads WHERE plan_id = ?", (plan_id,)).fetchone()
        if row is None:
            return None
        request = LearningRequest(tuple(json.loads(row["urls"])), row["inline_text"])
        return LearningPayload(request, row["actor"], row["sitting"])

    def _normalize_plan_record(self, record: PlanRecord) -> PlanRecord:
        if self.config is None or not owner_only_active(self.config) or not record.rel_key:
            return record
        resolved = _rel_key_from_target(record.rel_key, self.config) or _rel_key_from_target(record.session_key, self.config)
        if is_owner_rel_key(self.config, resolved):
            record.rel_key = resolved
            record.session_key = f"{resolved}:{OWNER_SESSION_CHAT}"
        return record

    def get_plan(self, plan_id: str) -> PlanRecord | None:
        if not self.exists() or not plan_id:
            return None
        rows = self._run("SELECT * FROM plans WHERE id = ?", (plan_id,), fetch=True)
        return self._normalize_plan_record(PlanRecord.from_row(rows[0])) if rows else None

    def list_plans(
        self,
        *,
        rel_key: str | None = None,
        owner_kind: str | None = None,
        open_only: bool = False,
        limit: int = 100,
    ) -> list[PlanRecord]:
        if not self.exists():
            return []
        clauses: list[str] = []
        params: list[Any] = []
        owner_filter: str | None = None
        if owner_kind is not None:
            clauses.append("owner_kind = ?")
            params.append(owner_kind)
        if rel_key is not None:
            canonical = _rel_key_from_target(rel_key, self.config) or rel_key
            if self.config is not None and is_owner_rel_key(self.config, canonical):
                owner_filter = canonical
            else:
                clauses.append("rel_key = ?")
                params.append(canonical)
        if open_only:
            placeholders = ",".join("?" for _ in OPEN_PLAN_STATUSES)
            clauses.append(f"status IN ({placeholders}) AND origin_decision_id != ''")
            params.extend(OPEN_PLAN_STATUSES)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        if owner_filter is not None:
            rows = self._run(
                f"SELECT * FROM plans{where} ORDER BY updated_at DESC",
                tuple(params), fetch=True,
            )
            normalized = [self._normalize_plan_record(PlanRecord.from_row(row)) for row in rows]
            return [rec for rec in normalized if rec.rel_key == owner_filter][:max(1, int(limit))]
        params.append(max(1, int(limit)))
        rows = self._run(
            f"SELECT * FROM plans{where} ORDER BY updated_at DESC LIMIT ?",
            tuple(params), fetch=True,
        )
        return [self._normalize_plan_record(PlanRecord.from_row(row)) for row in rows]

    def open_plans(
        self,
        *,
        rel_key: str | None = None,
        owner_kind: str | None = None,
        limit: int = MAX_HELD_PLANS,
    ) -> list[PlanRecord]:
        """Accepted plans that are not yet completed or dropped, bounded by MAX_HELD_PLANS."""
        return self.list_plans(rel_key=rel_key, owner_kind=owner_kind, open_only=True, limit=min(limit, MAX_HELD_PLANS))

    def append_plan_event(self, plan_id: str, event: dict[str, Any]) -> bool:
        """Append a lifecycle event to a stored plan record."""
        if not self.exists() or not plan_id:
            return False
        with self._lock:
            connection = self._open()
            try:
                # One transaction from the read to the write, so no other save falls between them; the
                # version moves on, and a holder's save keeps the event (Round H3).
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchall()
                if not rows:
                    return False
                record = PlanRecord.from_row(rows[0])
                entry = {"at": time.time(), **event}
                record.events.append(entry)
                record.updated_at = time.time()
                connection.execute(
                    "UPDATE plans SET data = ?, updated_at = ?, version = version + 1 WHERE id = ?",
                    (json.dumps(record.to_storage_dict(), ensure_ascii=False, default=str), record.updated_at, plan_id),
                )
                connection.commit()
                return True
            finally:
                connection.close()

    def forget_plans(self, rel_key: str, *, config: Any = None) -> int:
        """Remove every plan owned by ``rel_key`` (leaves self plans and other people's plans intact)."""
        if not self.exists() or not rel_key:
            return 0
        cfg = config if config is not None else self.config
        canonical = _rel_key_from_target(rel_key, cfg) or rel_key
        is_owner = cfg is not None and is_owner_rel_key(cfg, canonical)
        with self._lock:
            connection = self._open()
            try:
                if is_owner:
                    to_delete = [
                        (row["id"],)
                        for row in connection.execute(
                            "SELECT id, rel_key, session_key FROM plans WHERE owner_kind = 'person'",
                        ).fetchall()
                        if (
                            row["rel_key"] == canonical
                            or str(row["session_key"] or "").startswith(f"{canonical}:")
                            or _rel_key_from_target(row["rel_key"], cfg) == canonical
                            or _rel_key_from_target(row["session_key"], cfg) == canonical
                        )
                    ]
                    cur = (
                        connection.executemany("DELETE FROM plans WHERE id = ?", to_delete)
                        if to_delete else None
                    )
                    deleted = int(cur.rowcount or 0) if cur is not None else 0
                else:
                    cur = connection.execute(
                        "DELETE FROM plans WHERE owner_kind = 'person' AND (rel_key = ? OR instr(session_key, ?) = 1)",
                        (canonical, f"{canonical}:"),
                    )
                    deleted = int(cur.rowcount or 0)
                connection.commit()
                return deleted
            finally:
                connection.close()


class SharedMood:
    """The character's one emotional engine and the one clock time passes on for it.

    ``profile`` is the character's mood profile as it stands now (``core/mood_profile.py``). It is
    given with whatever lets time pass and set first, so the time since the last update, a shutdown
    included, is lived by this character's own resting mood and pace. A saved mood is
    restored as it was left; the first :meth:`advance` lets the time it was away pass. One saved
    before willingness-1.14 may say that the character was resting, which is not read any more.
    """

    def __init__(self, store: LifeStore) -> None:
        self._store = store
        self._lock = threading.RLock()
        self.engine: EmotionalEngine | None = None
        self.updated_at: float | None = None
        saved = store.get("mood")
        if saved:
            self.engine = EmotionalEngine()
            self.engine.restore(saved["modulator_snapshot"], unresolved_items=[
                UnresolvedItem.from_dict(item) for item in saved.get("unresolved_items", [])])
            self.updated_at = saved.get("updated_at")

    def adopt(self, engine: EmotionalEngine, profile: MoodProfile | None = None) -> EmotionalEngine:
        """The engine every conversation uses. The first conversation of an older install brings its own along.

        A mood nobody has kept yet starts at rest. An engine that comes with a profile was started
        there by its own conversation, or carries the mood that conversation was left in.
        """
        with self._lock:
            unkept = self.engine is None
            if unkept:
                self.engine = engine
                self.updated_at = time.time()
            if profile is not None and self.engine.mood_profile is None:
                self.engine.set_profile(profile, initialize_valence=unkept)
            return self.engine

    def advance(self, now: float | None = None, *, profile: MoodProfile | None = None) -> float:
        """Let the time since the last update pass, once."""
        with self._lock:
            now = time.time() if now is None else now
            if self.engine is None:
                return 0.0
            elapsed = max(0.0, now - self.updated_at) if self.updated_at is not None else 0.0
            with self.engine.lock:   # every conversation's turns change the same engine
                if profile is not None:
                    self.engine.set_profile(profile)
                if elapsed > 0:
                    self.engine.decay(elapsed)
            self.updated_at = now
            return elapsed

    def save(self) -> None:
        with self._lock:
            if self.engine is None:
                return
            try:
                self._store.put("mood", {**self.engine.export_state(), "updated_at": self.updated_at})
            except Exception:
                log.exception("Shared mood could not be saved")

    def develop(self, before: MoodProfile, after: MoodProfile) -> None:
        """The character has changed: the time until now passes by the profile it had, the rest by the new one."""
        with self._lock:
            self.advance(profile=before)
            self.engine.set_profile(after)
            self.save()

    def feel_reading(self, tone: dict, resonance: float, *, profile: MoodProfile | None = None) -> dict:
        """Let time pass on the shared clock, then feel and save what was read."""
        from runtime.learning_reach import move_mood

        with self._lock:
            self.advance(profile=profile)
            mood = move_mood(self.engine, tone, resonance)
            self.save()
            return mood


class OwnLife:
    """The life loop of one character. See the module text."""

    def __init__(self, manager: Any) -> None:
        self.manager = manager
        self.config = manager.config
        self.store = LifeStore(own_life_path(self.config.data_dir), config=self.config)
        self.mood = SharedMood(self.store)
        # A channel per platform (:class:`Channel`, or a bare async sender that raises when it
        # cannot send). The web needs none: its messages wait in the inbox, which the page reads
        # live and when it returns, and acknowledges. The CLI-only app sets web_inbox_enabled=False.
        self.senders: dict[str, Any] = {}
        self.web_inbox_enabled: bool = True
        self._refused = 0   # requests the hourly cap refused, since the runtime started
        # Set by the web server: True while the character is being archived, replaced or restored.
        self.paused: Callable[[], bool] = lambda: False
        self._session = None
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._arrival: asyncio.Event | None = None
        self._wake_lock: asyncio.Lock | None = None
        self.last_wake: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # One mood, and what each turn leaves
    # ------------------------------------------------------------------

    def attach(self, pipeline: Any, session_key: str, rel_key: str, user_id: str) -> None:
        pipeline.engine = self.mood.adopt(pipeline.engine, pipeline.engine.mood_profile)
        pipeline._shared_mood = self.mood
        pipeline._own_life_store = self.store
        if session_key != LIFE_SESSION[0]:
            pipeline._own_life_rel_key = rel_key
            pipeline._own_life_session_key = session_key
            pipeline._life_observer = partial(self._observe_turn, session_key, rel_key)
            pipeline._known_people_provider = partial(self.other_known_people, rel_key, user_id, pipeline)
        if self._loop is None and _has_loop():
            self._loop = asyncio.get_running_loop()

    def record_owner_account(self, platform: str, account_id: str) -> None:
        """Record which owner account most recently sent a message."""
        self.store.record_owner_account(platform, account_id)

    def other_known_people(
        self,
        speaker_rel_key: str,
        speaker_user_id: str,
        pipeline: Any,
        *,
        current_user_id: str = "",
        limit: int = KNOWN_PEOPLE_LIMIT,
        personality: Personality | None = None,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Other people the character knows from the shared life store, most recently talked-to first.

        Excludes the current speaker by relationship key as well as by user id (the same person
        on two channels is one person). Stored dynamics are eased for elapsed time with ``settle``.
        """
        now = time.time() if now is None else now
        excluded_rel = resolve_rel_key(self.config, str(speaker_rel_key or "").strip())
        excluded_ids = {uid for uid in (str(speaker_user_id or "").strip(), str(current_user_id or "").strip()) if uid}
        latest: dict[str, tuple[tuple[float, float], dict[str, Any]]] = {}
        custom_names: dict[str, tuple[float, str]] = {}
        for record in self.store.people():
            if record.get("key") == LIFE_SESSION[0] or record.get("rel_key") == LIFE_SESSION[1]:
                continue
            rel = resolve_rel_key(self.config, str(record.get("rel_key") or "").strip())
            uid = str(record.get("user_id") or "").strip()
            if not uid or (excluded_rel and rel == excluded_rel) or uid in excluded_ids or rel in excluded_ids:
                continue
            recency = float(record.get("last_exchange_at") or record.get("updated_at") or 0.0)
            updated = float(record.get("updated_at") or 0.0)
            rank = (recency, updated)
            raw_name = str(record.get("name") or "").strip()
            if raw_name and raw_name != uid:
                prev_name = custom_names.get(uid)
                if prev_name is None or recency >= prev_name[0]:
                    custom_names[uid] = (recency, raw_name)
            known = latest.get(uid)
            if known is None or rank >= known[0]:
                latest[uid] = (rank, record)
        ordered = sorted(latest.items(), key=lambda item: (-item[1][0][0], -item[1][0][1], item[0]))
        capped = [(uid, pair[1]) for uid, pair in ordered[: max(0, int(limit))]]
        who = personality
        if who is None:
            try:
                who = Personality.from_soul(pipeline.soul)
            except Exception:
                who = Personality()
        state = DecisionState()
        result: list[dict[str, Any]] = []
        for uid, record in capped:
            try:
                dynamics = settle(RelationshipDynamics.from_dict(record.get("dynamics"), keep_version=True),
                                  who, state, now)
            except (ValueError, TypeError):
                dynamics = RelationshipDynamics()
            try:
                trust = max(0.0, min(1.0, float(record.get("trust", 0.5))))
            except (TypeError, ValueError):
                trust = 0.5
            raw_name = str(record.get("name") or "").strip()
            name = raw_name if (raw_name and raw_name != uid) else (custom_names.get(uid, (0.0, ""))[1] or raw_name or uid)
            result.append({"id": uid, "name": name, "trust": trust, "dynamics": dynamics})
        return result

    def _observe_turn(self, session_key: str, rel_key: str, pipeline: Any, st: Any) -> None:
        """After every delivered turn: who this is, how things stand with them, what was left open."""
        self.remember(session_key, rel_key, pipeline)
        self.mood.save()
        if getattr(st.debug, "conversation_left", False) and self._loop is not None:
            self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._end_left(session_key)))

    def remember(self, session_key: str, rel_key: str, pipeline: Any) -> None:
        try:
            person = pipeline.as_person(session_key)
            profile_name = ""
            profiles = getattr(pipeline, "person_profiles", None)
            if profiles is not None:
                try:
                    profile_name = str(profiles.get_or_create(person.name).name or "").strip()
                except Exception:
                    profile_name = ""
            self.store.save_person(session_key, rel_key, person.name, {
                "name": profile_name or person.name,
                "dynamics": person.dynamics.to_dict(), "trust": person.trust,
                "last_exchange_at": time.time() - person.absence, "unanswered": person.unanswered,
                "spoken": person.spoken,
                "last_own_message_at": (None if person.own_message_age is None
                                        else time.time() - person.own_message_age),
                "matters": [_matter_dict(m) for m in pipeline.person_matters(session_key)],
                "held_turns": len(getattr(pipeline, "_development_history", ()) or ())})
        except Exception:
            log.exception("A person could not be remembered")

    async def _end_left(self, session_key: str) -> None:
        """The character chose to end this conversation: end it once the turn that left is over and saved.

        The turn holds the session's send lock until it has been saved, so
        taking that lock waits for exactly that turn, however long it takes.
        """
        session = self.manager._sessions.get(session_key)
        if session is None:
            return
        try:
            async with session._send_lock:
                await session.end_session()
        except Exception:
            log.exception("A conversation the character left could not be ended")

    # ------------------------------------------------------------------
    # The cap
    # ------------------------------------------------------------------

    def calls_left(self) -> int:
        return max(0, int(self.config.life_calls_per_hour) - self.store.calls_since(time.time() - HOUR))

    def _gate(self, phase: str) -> None:
        if self.calls_left() <= 0:
            self._refused += 1
            raise CallCapReached("The hourly cap on the character's own model calls is reached")
        self.store.count_call()

    def _in_turn(self, calls: list, work: Callable[[], Any]) -> Any:
        """Run blocking work with a turn's accounting and the hourly cap on every call it makes."""
        config = self.config
        with inference_turn(calls, max_calls=OWN_CALLS,
                            request_timeout_seconds=getattr(config, "llm_request_timeout_seconds", None),
                            auxiliary_timeout_seconds=getattr(config, "llm_auxiliary_timeout_seconds", None),
                            auxiliary_cooldown_seconds=getattr(config, "llm_auxiliary_cooldown_seconds", 30.0),
                            thought_output_tokens=getattr(config, "llm_thought_max_output_tokens", None)), \
                call_gate(self._gate):
            return work()

    # ------------------------------------------------------------------
    # The agenda
    # ------------------------------------------------------------------

    def _channel_running(self, platform: str) -> bool:
        channel = self.senders.get(platform)
        if channel is None:
            return False
        try:
            return bool(channel.running()) if isinstance(channel, Channel) else True
        except Exception:
            return False

    def _web_reachable(self) -> bool:
        if "web" in self.senders:
            return self._channel_running("web")
        return bool(self.web_inbox_enabled)

    def _reachable(self, session_key: str) -> bool:
        """Whether a message can reach this conversation now: the web inbox, or a channel that is running."""
        if not owner_only_active(self.config):
            platform = session_key.split(":", 1)[0]
            if platform == "web":
                return True
            return self._channel_running(platform)
        rel_key = _rel_key_from_target(session_key, self.config)
        if not is_owner_rel_key(self.config, rel_key):
            return False
        accounts = accounts_for(
            self.config,
            rel_key,
            last_account=self.store.last_owner_account(),
        )
        for plat, _acct_id in accounts:
            if plat == "web":
                if self._web_reachable():
                    return True
            elif self._channel_running(plat):
                return True
        if self._channel_running("console"):
            return True
        return False

    def people(self, now: float) -> tuple[tuple[Person, ...], tuple[Matter, ...], dict[str, dict]]:
        """Everyone it knows, how things stand with each now, and the matters open with them."""
        owner_active = owner_only_active(self.config)
        records = {record["key"]: record for record in self.store.people()}
        for session_key, session in self.manager.active_sessions.items():
            if session_key in {LIFE_SESSION[0], OFFERS_SERVICE[0]} or session.rel_key == OFFERS_SERVICE[1]:
                continue
            if owner_active and not is_owner_rel_key(self.config, resolve_rel_key(self.config, session.rel_key)):
                continue
            if not session.has_active_work:
                self.remember(session_key, session.rel_key, session.pipeline)
        records.update({record["key"]: record for record in self.store.people()})
        raw_records: list[dict] = []
        for record in records.values():
            if record.get("key") == OFFERS_SERVICE[0] or record.get("rel_key") == OFFERS_SERVICE[1]:
                continue
            item = dict(record)
            if owner_active:
                resolved_rel = resolve_rel_key(self.config, str(item.get("rel_key") or ""))
                if not is_owner_rel_key(self.config, resolved_rel):
                    continue
                owner_uid = resolved_rel.split(":", 1)[1] if ":" in resolved_rel else item.get("user_id", "")
                item["rel_key"] = resolved_rel
                item["user_id"] = owner_uid
                item["key"] = f"{resolved_rel}:{OWNER_SESSION_CHAT}"
            raw_records.append(item)
        # One person can have several chats; the one last used is where they are reached.
        latest = latest_by_relationship(raw_records)
        # When an owner Telegram chat is configured (or a browser is linked under Owner only),
        # the owner can be reached from day one without having chatted first. Whether it ever
        # writes is still decided as before.
        telegram_token = str(getattr(self.config, "telegram_token", "") or "").strip()
        if owner_active:
            owner_key = owner_rel_key(self.config)
            owner_accts = configured_owner_accounts(self.config)
            has_tg = bool(telegram_token) and any(p == "telegram" for p, _ in owner_accts)
            has_web = any(p == "web" for p, _ in owner_accts)
            has_console = self._channel_running("console")
            if owner_key and ":" in owner_key and (has_tg or has_web or has_console) and owner_key not in latest:
                owner_uid = owner_key.split(":", 1)[1]
                latest[owner_key] = {
                    "key": f"{owner_key}:{OWNER_SESSION_CHAT}",
                    "rel_key": owner_key,
                    "user_id": owner_uid,
                    "dynamics": {},
                    "trust": 0.5,
                    "last_exchange_at": now,
                    "spoken": False,
                    "unanswered": 0,
                    "matters": [],
                }
        else:
            owner_chat_id = str(getattr(self.config, "owner_chat_id", "") or "").strip()
            if owner_chat_id and telegram_token:
                owner_rel = f"telegram:{owner_chat_id}"
                if owner_rel not in latest:
                    latest[owner_rel] = {
                        "key": f"telegram:{owner_chat_id}:{owner_chat_id}",
                        "rel_key": owner_rel,
                        "user_id": owner_chat_id,
                        "dynamics": {},
                        "trust": 0.5,
                        "last_exchange_at": now,
                        "spoken": False,
                        "unanswered": 0,
                        "matters": [],
                    }
        state = DecisionState()
        neutral = self._relationship_personality()
        people, matters = [], []
        for record in latest.values():
            dynamics = settled_dynamics(record, neutral, state, now)
            wrote = record.get("last_own_message_at")
            people.append(Person(record["key"], record["user_id"], dynamics, float(record.get("trust", 0.5)),
                                 absence=max(0.0, now - float(record.get("last_exchange_at") or now)),
                                 unanswered=int(record.get("unanswered") or 0),
                                 reachable=self._reachable(record["key"]), rel_key=record["rel_key"],
                                 spoken=bool(record.get("spoken", True)),
                                 own_message_age=None if wrote is None else max(0.0, now - float(wrote))))
            for item in record.get("matters", []):
                try:
                    matters.append(Matter(**{**item, "person": record["key"]}))
                except (TypeError, ValueError):
                    continue
        return tuple(people), tuple(matters), latest

    def _relationship_personality(self) -> Personality:
        """The developed personality used to settle relationship state at a wake."""
        from config.loader import get_config
        from runtime.life_history import current_self

        try:
            state = current_self(self.config)
            return Personality.from_soul(get_config().soul) if state is None else Personality.from_self(state)
        except Exception:
            return Personality()

    def waiting_experience(self, records: dict[str, dict]) -> tuple[Matter, ...]:
        """Experience no model has digested yet: episodes Life History holds, and turns idle conversations hold."""
        matters = []
        try:
            from runtime.life_history import LifeHistoryStore, life_history_db_path
            if os.path.exists(life_history_db_path(self.config)):
                with LifeHistoryStore(self.config) as history:
                    for item in history.pending_development(status="waiting"):
                        if (item.get("metadata") or {}).get("held_by_session"):
                            continue
                        if not is_owner_or_self_pending(self.config, item):
                            continue
                        matters.append(Matter(f"backlog:store:{item['occurrence_id']}", BACKLOG,
                                              str(item.get("title") or item["occurrence_id"]), 1.0))
                    # A document or letter it decided to read that no model has read yet.
                    for item in history.pending_reads():
                        matters.append(Matter(f"backlog:read:{item['id']}", BACKLOG,
                                              str(item.get("title") or f"offer {item['id']}"), 1.0))
        except Exception:
            log.exception("Waiting experience could not be listed")
        owner_active = owner_only_active(self.config)
        for session_key, session in self.manager.active_sessions.items():
            if session_key in {LIFE_SESSION[0], OFFERS_SERVICE[0]} or session.rel_key == OFFERS_SERVICE[1]:
                continue
            if owner_active and not is_owner_rel_key(self.config, resolve_rel_key(self.config, session.rel_key)):
                continue
            held = len(getattr(session.pipeline, "_development_history", ()) or ())
            if held and not session.has_active_work:
                matters.append(Matter(f"backlog:session:{session_key}", BACKLOG,
                                      f"{held} undigested turn(s) with {session.user_id}", 1.0, person=session_key))
        return tuple(matters[:WAITING_SHOWN])

    # ------------------------------------------------------------------
    # A wake
    # ------------------------------------------------------------------

    def _life_pipeline(self) -> Any:
        if self._session is None:
            self._session = self.manager._create_session(*LIFE_SESSION)
        return self._session.pipeline

    def wake_lock(self) -> asyncio.Lock:
        if self._wake_lock is None:
            self._wake_lock = asyncio.Lock()
        return self._wake_lock

    async def wake(self) -> dict[str, Any]:
        """One wake: decide, carry out, record. Returns what happened (also kept as ``last_wake``)."""
        async with self.wake_lock():
            self.last_wake = await self._wake()
            return self.last_wake

    async def _wake(self) -> dict[str, Any]:
        manager = self.manager
        if self.paused() or not manager.accepting_messages:
            return {"skipped": "paused"}
        if self.calls_left() <= 0:
            return {"skipped": "call_cap"}
        if any(session_has_active_work(session) for session in manager.active_sessions.values()):
            return {"skipped": "in_conversation"}   # the moment belongs to whoever is talking to it
        for session in list(manager.active_sessions.values()):
            if getattr(session, "_stopped", False):
                continue
            if not session_has_active_work(session) and (
                getattr(session.pipeline, "has_pending_thought", False)
                or getattr(session.pipeline, "has_pending_lie_capture", False)
                or getattr(session.pipeline, "has_pending_development", False)
            ):
                mark_session_work_started(session)
                try:
                    await manager._run_blocking(session.pipeline.complete_pending_thought)
                    await manager._run_blocking(session.pipeline.complete_pending_lie_capture)
                    if getattr(session.pipeline, "has_pending_development", False):
                        await manager._run_blocking(session.pipeline.complete_pending_development)
                finally:
                    mark_session_work_finished(session)
        if any(session_has_active_work(session) for session in manager.active_sessions.values()):
            return {"skipped": "in_conversation"}
        now = time.time()
        refused = self._refused
        pipeline = self._life_pipeline()
        backend = pipeline._llm_backend
        if isinstance(backend, LazyLLMBackend):
            await manager._run_blocking(backend.initialize)   # no model, no wake: the error says why
        people, matters, records = await manager._run_blocking(self.people, now)
        matters = (*matters, *await manager._run_blocking(self.waiting_experience, records))
        open_plans = await manager._run_blocking(self.store.open_plans)
        if owner_only_active(self.config):
            open_plans = [
                rec for rec in open_plans
                if rec.owner_kind == "self" or is_owner_rel_key(self.config, rec.rel_key)
            ]
        taken_up = self.store.taken_up(now)
        calls: list[dict] = []

        def begin():
            # The profile first: the time since the last update passes as this character's own.
            self.mood.advance(now, profile=pipeline.current_mood_profile())
            return pipeline.begin_wake(matters, people, taken_up=taken_up, plans=open_plans)

        try:
            moment = await manager._run_blocking(self._in_turn, calls, begin)
        except CallCapReached:
            return {"skipped": "call_cap"}
        action, chosen = moment.action, moment.intention
        delivered = ""
        outcome: dict[str, Any] = {"action": action, "intention": chosen.id if chosen else None}
        try:
            if action == "reflect":
                reflection, reflected_session, reflected_rel = await self._reflect(moment, calls)
                moment.record["reflection"] = reflection
                if reflected_session:
                    moment.record["reflected_session"] = reflected_session
                about = matter_of(chosen)
                if not reflected_rel and about == "experience:undigested":
                    backlog_rels = {
                        _rel_key_from_target(m.person, self.config)
                        for m in moment.matters
                        if m.kind == BACKLOG and m.person
                    } - {""}
                    if len(backlog_rels) == 1 and all(m.person for m in moment.matters if m.kind == BACKLOG):
                        reflected_rel = next(iter(backlog_rels))
                if not reflected_rel and about.startswith("grievance:"):
                    # Thinking over what it holds against one person is a record about that person.
                    reflected_rel = _rel_key_from_target(about[len("grievance:"):], self.config)
                self.store.take_up(about, rel_key=reflected_rel)
            elif action == LOOK_BACK:
                person = next(person for person in moment.people if person.key == moment.target)
                async with manager._get_or_create_user_lock(person.rel_key):
                    moment.record["look_back"] = await manager._run_blocking(
                        self._in_turn, calls, partial(self._look_back, pipeline, moment, person))
            elif moment.learning_plan is not None:
                rec = moment.learning_plan
                # A study needs the person's material and relationship, but no
                # delivery channel or conversation. Serialize it with their turns.
                async with manager._get_or_create_user_lock(rec.rel_key):
                    current = self.store.get_plan(rec.id)
                    if current is not None and current.is_open:
                        carry = pipeline.carry_plan if action == "continue_plan" else pipeline.drop_plan_wake
                        result = await manager._run_blocking(
                            self._in_turn, calls, partial(carry, moment, plan_record=current))
                        moment.record["plan"] = result
                        if result.get("status") == "carried_on":
                            self.store.take_up(f"plan:{rec.id}", rel_key=rec.rel_key)
            elif action == "continue_plan" and chosen is not None and chosen.plan_for_person and moment.target:
                delivered = await self._with_person(moment, calls, records, plan=True)
            elif action == "continue_plan":
                result = await manager._run_blocking(
                    self._in_turn, calls, lambda: pipeline.carry_plan(moment))
                moment.record["plan"] = result
                if result.get("status") != PLAN_NOT_TAKEN:   # another path held it: nothing was done (Round H3)
                    self.store.take_up(f"plan:{chosen.plan_id}" if chosen else "plan", rel_key="")
            elif action == "drop_plan":
                result = await manager._run_blocking(
                    self._in_turn, calls, lambda: pipeline.drop_plan_wake(moment))
                moment.record["plan"] = result
                if (chosen is not None and chosen.plan_for_person and moment.target
                        and result.get("status") != PLAN_NOT_TAKEN):
                    delivered = await self._with_person(moment, calls, records, plan=False, plan_context=result.get("summary", ""))
            elif action == "start_plan":
                result = await manager._run_blocking(
                    self._in_turn, calls, lambda: pipeline.start_own_plan_wake(moment))
                moment.record["plan"] = result
                if chosen is not None:
                    self.store.take_up(matter_of(chosen), rel_key="")
            elif action == "pursue" and moment.target:
                delivered = await self._with_person(moment, calls, records, plan=True)
            elif action == "pursue":
                earlier = self.store.receipts_of(matter_of(chosen))
                result = await manager._run_blocking(
                    self._in_turn, calls, lambda: pipeline.own_pursuit(moment, earlier=earlier))
                moment.record["pursuit"] = result
                pursue_rel = ""
                if moment.matter is not None and moment.matter.person:
                    match = next((item for item in records.values() if item["key"] == moment.matter.person), None)
                    pursue_rel = match["rel_key"] if match is not None else _rel_key_from_target(moment.matter.person, self.config)
                self.store.take_up(matter_of(chosen), result.get("steps", []), rel_key=pursue_rel)
            elif action == "contact":
                delivered = await self._with_person(moment, calls, records)
        except CallCapReached:
            moment.record["stopped"] = "call_cap"
        except Exception as error:
            log.exception("A wake could not be carried out")
            moment.record["failed"] = type(error).__name__
        finally:
            if self._refused > refused:
                # A request on the way was refused by the cap, even where the work below went on
                # without it: what the wake did was cut short by the cap, not by a failure.
                moment.record["stopped"] = "call_cap"
            pipeline._record_deferred_plans_wake(moment)
            moment.record["llm_calls"] = list(calls)
            moment.record["calls_left_this_hour"] = self.calls_left()
            await manager._run_blocking(partial(pipeline.end_wake, moment, delivered=delivered))
            self.mood.save()
        outcome.update({"delivered": delivered, "calls": len(calls),
                        **{key: moment.record[key] for key in ("stopped", "failed") if key in moment.record}})
        return outcome

    def _look_back(self, pipeline: Any, moment: Any, person: Person) -> dict:
        """Apply hindsight without opening a conversation or reaching anybody's channel."""
        active = [session.pipeline for session in self.manager.active_sessions.values()
                  if session.rel_key == person.rel_key]
        index = max((target._turn_index for target in active), default=0)
        result = pipeline.own_look_back(moment, person, turn_index=index)
        if result["status"] == "reviewed":
            with closing(RelationshipMemory(self.config.user_db_path(person.rel_key))) as ledger:
                dynamics, _, trust = ledger.look_back_state(person.name)
            self.store.update_person_relationship(person.rel_key, dynamics, trust)
            for target in active:
                target._refresh_relationship_state(person.name)
        return result

    async def _reflect(self, moment: Any, calls: list) -> tuple[dict, str, str]:
        manager = self.manager
        pipeline = self._life_pipeline()
        result = await manager._run_blocking(
            self._in_turn, calls, partial(pipeline.own_reflection, moment)
        )
        wanted = matter_of(moment.intention) if moment.intention is not None else ""
        if wanted not in {"", "experience:undigested"} or result.get("status") != "nothing_waiting":
            return result, "", ""
        for matter in moment.matters:
            session = manager._sessions.get(matter.person) if matter.kind == BACKLOG and matter.person else None
            if session is None or session.has_active_work:
                continue
            async with session._user_lock or asyncio.Lock():
                held_result = await manager._run_blocking(
                    self._in_turn, calls, partial(session.pipeline.reflect_on_held, session.user_id))
                return held_result, session.session_key, session.rel_key
        return result, "", ""

    async def _with_person(self, moment: Any, calls: list, records: dict, *, plan: bool = False,
                           plan_context: str = "") -> str:
        """Carry a plan on in, or write a message into, the person's own conversation; deliver what comes of it."""
        manager, chosen, key = self.manager, moment.intention, moment.target
        record = next((item for item in records.values() if item["key"] == key or item["rel_key"] == key), None)
        if record is None:
            moment.record["message"] = {"to": key, "sent": False, "reason": "unknown person"}
            return ""
        if owner_only_active(self.config) and not is_owner_rel_key(self.config, resolve_rel_key(self.config, record["rel_key"])):
            moment.record["message"] = {"to": key, "sent": False, "reason": "owner_only"}
            return ""
        session_key = record["key"]
        session = await manager._get_or_create(session_key, record["rel_key"], record["user_id"])
        if session.has_active_work:
            moment.record["message"] = {"to": session_key, "sent": False, "reason": "in conversation"}
            return ""
        target = session.pipeline

        stopped = {}
        plan_attempted = {"done": False}

        def work():
            context, trace = plan_context, None
            if plan:
                carried = target.carry_plan(moment)
                moment.record["plan"] = carried
                if carried.get("status") != "carried_on":
                    return None
                plan_attempted["done"] = True
                context, trace = carried.get("summary", ""), moment.st.debug.tool_trace
            if self.calls_left() < MESSAGE_CALLS:
                # Not enough calls are left this hour for the whole path: it is not started.
                stopped["reason"] = "call_cap"
                return None
            response = target.own_message(record["user_id"], chosen, tool_context=context, tool_trace=trace,
                                          deliver_later=True)
            if response is None and getattr(target._last_own_message_debug, "delivery_outcome", "") == CAP_STOPPED:
                stopped["reason"] = "call_cap"
            return response

        session.mark_work_started()
        delivery: dict = {}
        sent = False
        try:
            if getattr(target, "has_pending_thought", False):
                await manager._run_blocking(target.complete_pending_thought)
            if getattr(target, "has_pending_lie_capture", False):
                await manager._run_blocking(target.complete_pending_lie_capture)
            if getattr(target, "has_pending_development", False):
                await manager._run_blocking(target.complete_pending_development)
            async with session._user_lock or asyncio.Lock():
                response = await manager._run_blocking(self._in_turn, calls, work)
            if response is not None:
                delivery = await self.deliver(session_key, record["rel_key"], record["user_id"], response.response)
                async with session._user_lock or asyncio.Lock():
                    sent = await manager._run_blocking(target.settle_own_message, delivery)
                    session.last_debug = response.debug
                    session.last_activity = time.time()
                    await manager._run_blocking(session._save_hot_state)
        finally:
            session.mark_work_finished()
        await manager._run_blocking(self.remember, session_key, record["rel_key"], target)
        msg_info: dict[str, Any] = {"to": session_key, "sent": sent}
        if not sent and not stopped and not delivery:
            last_outcome = getattr(getattr(target, "_last_own_message_debug", None), "delivery_outcome", "")
            empty_kind = (
                "chosen_silence" if last_outcome in {"own_message_not_sent", "chosen_silence"}
                else "expression_failure" if last_outcome == "expression_failure"
                else "backend_failure" if last_outcome == "backend_failure"
                else ""
            )
            if empty_kind:
                msg_info["empty_kind"] = empty_kind
        moment.record["message"] = msg_info
        if stopped:
            moment.record["message"]["reason"] = stopped["reason"]
            moment.record["stopped"] = stopped["reason"]
        if delivery:
            moment.record["message"]["delivery"] = delivery
        if plan and plan_attempted["done"] and chosen is not None and chosen.plan_id:
            self.store.take_up(f"plan:{chosen.plan_id}", rel_key=record["rel_key"])
        if not sent:
            return ""
        if not (plan and plan_attempted["done"] and chosen is not None and chosen.plan_id):
            self.store.take_up(matter_of(chosen), rel_key=record["rel_key"])
        return response.response

    # ------------------------------------------------------------------
    # Delivery
    # ------------------------------------------------------------------

    async def deliver(self, session_key: str, rel_key: str, user_id: str, message: str) -> dict:
        """Hand a message of its own to the person's channel. Returns how it went, for the log."""
        if owner_only_active(self.config):
            resolved_rel = resolve_rel_key(self.config, rel_key)
            if not is_owner_rel_key(self.config, resolved_rel):
                return {
                    "via": session_key.split(":", 1)[0],
                    "status": "not_delivered",
                    "reason": "owner_only",
                }
            owner_session = f"{resolved_rel}:{OWNER_SESSION_CHAT}"
            accounts = accounts_for(
                self.config,
                resolved_rel,
                last_account=self.store.last_owner_account(),
            )
            candidates = list(accounts)
            last_acct = _parse_account_pair(self.store.last_owner_account())
            if last_acct is not None and last_acct[0] == "console" and self._channel_running("console"):
                candidates = [last_acct, *candidates]
            elif self._channel_running("console"):
                owner_uid = resolved_rel.split(":", 1)[1] if ":" in resolved_rel else user_id
                candidates.append(("console", owner_uid))
            last_not_delivered: dict | None = None
            for plat, acct_id in candidates:
                if plat == "web":
                    if not self._web_reachable():
                        continue
                    identifier = self.store.post(resolved_rel, owner_session, message, via="inbox")
                    self.announce()
                    return {"via": "inbox", "id": identifier, "status": "posted"}
                if not self._channel_running(plat):
                    continue
                channel = self.senders.get(plat)
                send = channel.send if isinstance(channel, Channel) else channel
                try:
                    result = send(acct_id, acct_id, message)
                    if asyncio.iscoroutine(result):
                        await result
                    return {"via": plat, "status": "sent"}
                except NotDelivered as error:
                    last_not_delivered = {"via": plat, "status": "not_delivered", "reason": error.reason}
                    continue
                except Exception as error:
                    log.exception("A message of its own could not be delivered")
                    return {"via": plat, "status": "failed", "error": type(error).__name__}
            if last_not_delivered is not None:
                return last_not_delivered
            return {
                "via": candidates[0][0] if candidates else "none",
                "status": "not_delivered",
                "reason": "no running channel",
            }
        platform, _, rest = session_key.partition(":")
        chat_id = rest.partition(":")[2]
        if platform == "web":
            # It is in the person's inbox (and their conversation); the page acknowledges its arrival.
            identifier = self.store.post(rel_key, session_key, message, via="inbox")
            self.announce()
            return {"via": "inbox", "id": identifier, "status": "posted"}
        channel = self.senders.get(platform)
        if channel is None or not self._reachable(session_key):
            return {"via": platform, "status": "not_delivered", "reason": "no running channel"}
        send = channel.send if isinstance(channel, Channel) else channel
        try:
            result = send(chat_id, user_id, message)
            if asyncio.iscoroutine(result):
                await result
            return {"via": platform, "status": "sent"}
        except NotDelivered as error:
            return {"via": platform, "status": "not_delivered", "reason": error.reason}
        except Exception as error:
            log.exception("A message of its own could not be delivered")
            return {"via": platform, "status": "failed", "error": type(error).__name__}

    def announce(self) -> None:
        """Wake whoever is waiting on the live channel."""
        if self._arrival is not None:
            self._arrival.set()
            self._arrival = asyncio.Event()

    async def inbox(self, rel_key: str, *, wait: float = 0.0) -> list[dict]:
        """Messages that wait for this person; with ``wait`` it stays open until one arrives (the live channel).

        Returning a message does not mark it delivered: a page can be closed or
        reloaded before it shows it. It counts as delivered when the page
        acknowledges it (:meth:`acknowledge`); until then it is returned again.
        """
        deadline = time.monotonic() + max(0.0, wait)
        while True:
            messages = await asyncio.to_thread(self.store.waiting, rel_key)
            left = deadline - time.monotonic()
            if messages or left <= 0 or self.paused() or not self.manager.accepting_messages:
                break
            if self._arrival is None:
                self._arrival = asyncio.Event()
            try:
                await asyncio.wait_for(self._arrival.wait(), timeout=min(left, 1.0))
            except asyncio.TimeoutError:
                pass
        return messages

    async def acknowledge(self, rel_key: str, identifiers: list[str]) -> int:
        """The person's page showed these messages: they are delivered. Returns how many were theirs and new."""
        return await asyncio.to_thread(self.store.delivered, rel_key, list(identifiers))

    # ------------------------------------------------------------------
    # The loop
    # ------------------------------------------------------------------

    def start(self) -> None:
        if not self.config.life_enabled or (self._task is not None and not self._task.done()):
            return
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self.run(), name="openrook-own-life")

    async def run(self) -> None:
        """Wake at the owner's interval for as long as the runtime runs. The first wake waits one interval."""
        while self.manager.accepting_messages:
            await asyncio.sleep(float(self.config.life_wake_interval_seconds))
            if not self.manager.accepting_messages:
                break
            try:
                await self.wake()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.manager._log_background_error(error)

    async def close(self) -> None:
        if self._task is not None and self._task is not asyncio.current_task():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None
        if self.store.exists():
            self.mood.save()
        if self._session is not None:
            session, self._session = self._session, None
            try:
                await self.manager._run_blocking(session._save_and_close)
            except Exception:
                log.exception("The life session could not be closed")


def _matter_dict(matter: Matter) -> dict:
    return {"id": matter.id, "kind": matter.kind, "content": matter.content, "strength": matter.strength,
            "reason": matter.reason, "refs": list(matter.refs), "substantive": matter.substantive}


def _has_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False
