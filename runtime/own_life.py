"""The character's own life in the normal app: one mood, a wake now and then, and messages that arrive.

``OwnLife`` belongs to a ``SessionManager``. It does four things.

* **One mood.** Every conversation's pipeline is given the same emotional
  engine (:class:`SharedMood`), so mood and energy are the character's, not a
  chat's. Time passes for it once. Activity uses energy; time restores it, and
  restores it faster while the character rests. Nothing recharges at once.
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
from functools import partial
import json
import logging
import os
import sqlite3
import threading
from typing import Any, Callable

from core.clock import clock as time
from core.clock import identifiers as uuid
from core.emotional_engine import EmotionalEngine
from core.inference import CallCapReached, call_gate, inference_turn
from core.own_life import BACKLOG, REST_RECOVERY, Matter, Person, matter_of, sated, settle
from core.types import UnresolvedItem
from core.willingness import DecisionState, Personality, RelationshipDynamics
from runtime.llm.lazy import LazyLLMBackend

log = logging.getLogger(__name__)

LIFE_SESSION = ("life:self:own", "life:self", "self")   # session key, relationship key, user id
HOUR = 3600.0
OWN_CALLS = 5          # generation calls one wake may spend, like a turn; the hourly cap counts every call
WAITING_SHOWN = 8      # how many waiting experiences are put on the agenda (a bound on its size)


def own_life_path(data_dir: str) -> str:
    return os.path.join(data_dir, "shared", "own_life.db")


class LifeStore:
    """What the character's own life keeps between wakes. Opened per use; safe from any thread."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._ready = False

    def _open(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        if not self._ready:
            connection.executescript(
                "PRAGMA journal_mode=WAL;"
                "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS people (key TEXT PRIMARY KEY, rel_key TEXT NOT NULL, user_id TEXT NOT NULL,"
                " data TEXT NOT NULL, updated_at REAL NOT NULL);"
                "CREATE TABLE IF NOT EXISTS inbox (id TEXT PRIMARY KEY, rel_key TEXT NOT NULL, session_key TEXT NOT NULL,"
                " message TEXT NOT NULL, created_at REAL NOT NULL, delivered_at REAL, via TEXT NOT NULL DEFAULT '');"
                "CREATE TABLE IF NOT EXISTS calls (at REAL NOT NULL);"
                "CREATE TABLE IF NOT EXISTS taken (matter TEXT NOT NULL, at REAL NOT NULL, receipts TEXT NOT NULL DEFAULT '[]');")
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

    def forget_person(self, rel_key: str) -> None:
        if self.exists():
            self._run("DELETE FROM people WHERE rel_key = ?", (rel_key,))
            self._run("DELETE FROM inbox WHERE rel_key = ?", (rel_key,))

    # inbox ----------------------------------------------------------------
    def post(self, rel_key: str, session_key: str, message: str, *, via: str = "") -> str:
        identifier = uuid.uuid4().hex
        self._run("INSERT INTO inbox (id, rel_key, session_key, message, created_at, via) VALUES (?, ?, ?, ?, ?, ?)",
                  (identifier, rel_key, session_key, message, time.time(), via))
        return identifier

    def waiting(self, rel_key: str) -> list[dict]:
        if not self.exists():
            return []
        return [dict(row) for row in self._run(
            "SELECT id, session_key, message, created_at FROM inbox WHERE rel_key = ? AND delivered_at IS NULL"
            " ORDER BY created_at", (rel_key,), fetch=True)]

    def delivered(self, identifiers: list[str]) -> None:
        for identifier in identifiers:
            self._run("UPDATE inbox SET delivered_at = ? WHERE id = ? AND delivered_at IS NULL",
                      (time.time(), identifier))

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
    def take_up(self, matter: str, receipts: list[dict] | None = None) -> None:
        now = time.time()
        self._run("INSERT INTO taken (matter, at, receipts) VALUES (?, ?, ?)",
                  (matter, now, json.dumps(receipts or [], ensure_ascii=False, default=str)))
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


class SharedMood:
    """The character's one emotional engine and the one clock time passes on for it."""

    def __init__(self, store: LifeStore) -> None:
        self._store = store
        self._lock = threading.RLock()
        self.engine: EmotionalEngine | None = None
        self.updated_at: float | None = None
        self.resting = False
        saved = store.get("mood")
        if saved:
            self.engine = EmotionalEngine()
            self.engine.restore(saved["modulator_snapshot"], unresolved_items=[
                UnresolvedItem.from_dict(item) for item in saved.get("unresolved_items", [])])
            self.updated_at = saved.get("updated_at")
            self.resting = bool(saved.get("resting"))

    def adopt(self, engine: EmotionalEngine) -> EmotionalEngine:
        """The engine every conversation uses. The first conversation of an older install brings its own along."""
        with self._lock:
            if self.engine is None:
                self.engine = engine
                self.updated_at = time.time()
            return self.engine

    def advance(self, now: float | None = None, *, talking: bool = True) -> float:
        """Let the time since the last update pass, once. While it rests, energy comes back faster."""
        with self._lock:
            now = time.time() if now is None else now
            if self.engine is None:
                return 0.0
            elapsed = max(0.0, now - self.updated_at) if self.updated_at is not None else 0.0
            if elapsed > 0:
                self.engine.decay(elapsed)
                if self.resting:
                    self.engine._recover_energy(elapsed * (REST_RECOVERY - 1))
            self.updated_at = now
            if talking:
                self.resting = False   # a conversation ends the rest
            return elapsed

    def save(self) -> None:
        with self._lock:
            if self.engine is None:
                return
            try:
                self._store.put("mood", {**self.engine.export_state(), "updated_at": self.updated_at,
                                         "resting": self.resting})
            except Exception:
                log.exception("Shared mood could not be saved")


class OwnLife:
    """The life loop of one character. See the module text."""

    def __init__(self, manager: Any) -> None:
        self.manager = manager
        self.config = manager.config
        self.store = LifeStore(own_life_path(self.config.data_dir))
        self.mood = SharedMood(self.store)
        # A channel's own sender: platform -> async (chat_id, user_id, text). The web needs none:
        # its messages wait in the inbox, which the page reads live and when it returns.
        self.senders: dict[str, Callable[..., Any]] = {}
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
        pipeline.engine = self.mood.adopt(pipeline.engine)
        pipeline._shared_mood = self.mood
        if session_key != LIFE_SESSION[0]:
            pipeline._life_observer = partial(self._observe_turn, session_key, rel_key)
        if self._loop is None and _has_loop():
            self._loop = asyncio.get_running_loop()

    def _observe_turn(self, session_key: str, rel_key: str, pipeline: Any, st: Any) -> None:
        """After every delivered turn: who this is, how things stand with them, what was left open."""
        self.remember(session_key, rel_key, pipeline)
        self.mood.save()
        if getattr(st.debug, "conversation_left", False) and self._loop is not None:
            self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._end_left(session_key)))

    def remember(self, session_key: str, rel_key: str, pipeline: Any) -> None:
        try:
            person = pipeline.as_person(session_key)
            self.store.save_person(session_key, rel_key, person.name, {
                "dynamics": person.dynamics.to_dict(), "trust": person.trust,
                "last_exchange_at": time.time() - person.absence, "unanswered": person.unanswered,
                "matters": [_matter_dict(m) for m in pipeline.person_matters(session_key)],
                "held_turns": len(getattr(pipeline, "_development_history", ()) or ())})
        except Exception:
            log.exception("A person could not be remembered")

    async def _end_left(self, session_key: str) -> None:
        """The character chose to end this conversation: end it once the turn has been saved."""
        session = self.manager._sessions.get(session_key)
        if session is None:
            return
        for _ in range(2000):
            if not session.has_active_work:
                break
            await asyncio.sleep(0.005)
        try:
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

    def _reachable(self, session_key: str) -> bool:
        platform = session_key.split(":", 1)[0]
        return platform == "web" or platform in self.senders or self.manager._proactive_callback is not None

    def people(self, now: float) -> tuple[tuple[Person, ...], tuple[Matter, ...], dict[str, dict]]:
        """Everyone it knows, how things stand with each now, and the matters open with them."""
        records = {record["key"]: record for record in self.store.people()}
        for session_key, session in self.manager.active_sessions.items():
            if session_key != LIFE_SESSION[0] and not session.has_active_work:
                self.remember(session_key, session.rel_key, session.pipeline)
        records.update({record["key"]: record for record in self.store.people()})
        # One person can have several chats; the one last used is where they are reached.
        latest: dict[str, dict] = {}
        for record in records.values():
            known = latest.get(record["rel_key"])
            if known is None or record.get("last_exchange_at", 0) >= known.get("last_exchange_at", 0):
                latest[record["rel_key"]] = record
        state = DecisionState()
        try:
            neutral = Personality.from_soul(self._life_pipeline().soul)   # how fast it lets go is its own
        except Exception:
            neutral = Personality()
        people, matters = [], []
        for record in latest.values():
            try:
                dynamics = settle(RelationshipDynamics.from_dict(record.get("dynamics")), neutral, state, now)
            except (ValueError, TypeError):
                dynamics = RelationshipDynamics()
            people.append(Person(record["key"], record["user_id"], dynamics, float(record.get("trust", 0.5)),
                                 absence=max(0.0, now - float(record.get("last_exchange_at") or now)),
                                 unanswered=int(record.get("unanswered") or 0),
                                 reachable=self._reachable(record["key"])))
            for item in record.get("matters", []):
                try:
                    matters.append(Matter(**{**item, "person": record["key"]}))
                except (TypeError, ValueError):
                    continue
        return tuple(people), tuple(matters), latest

    def waiting_experience(self, records: dict[str, dict]) -> tuple[Matter, ...]:
        """Experience no model has digested yet: episodes Life History holds, and turns idle conversations hold."""
        matters = []
        try:
            from runtime.life_history import LifeHistoryStore, life_history_db_path
            if os.path.exists(life_history_db_path(self.config)):
                with LifeHistoryStore(self.config) as history:
                    for item in history.pending_development(status="waiting"):
                        if not (item.get("metadata") or {}).get("held_by_session"):
                            matters.append(Matter(f"backlog:store:{item['occurrence_id']}", BACKLOG,
                                                  str(item.get("title") or item["occurrence_id"]), 1.0))
        except Exception:
            log.exception("Waiting experience could not be listed")
        for session_key, session in self.manager.active_sessions.items():
            held = len(getattr(session.pipeline, "_development_history", ()) or ())
            if held and session_key != LIFE_SESSION[0] and not session.has_active_work:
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

    async def wake(self) -> dict[str, Any]:
        """One wake: decide, carry out, record. Returns what happened (also kept as ``last_wake``)."""
        if self._wake_lock is None:
            self._wake_lock = asyncio.Lock()
        async with self._wake_lock:
            self.last_wake = await self._wake()
            return self.last_wake

    async def _wake(self) -> dict[str, Any]:
        manager = self.manager
        if self.paused() or not manager.accepting_messages:
            return {"skipped": "paused"}
        if self.calls_left() <= 0:
            return {"skipped": "call_cap"}
        if any(session.has_active_work for session in manager.active_sessions.values()):
            return {"skipped": "in_conversation"}   # the moment belongs to whoever is talking to it
        now = time.time()
        pipeline = self._life_pipeline()
        backend = pipeline._llm_backend
        if isinstance(backend, LazyLLMBackend):
            await manager._run_blocking(backend.initialize)   # no model, no wake: the error says why
        people, matters, records = await manager._run_blocking(self.people, now)
        matters = (*matters, *await manager._run_blocking(self.waiting_experience, records))
        taken_up = self.store.taken_up(now)
        calls: list[dict] = []

        def begin():
            self.mood.advance(now, talking=False)
            return pipeline.begin_wake(matters, people, taken_up=taken_up)

        try:
            moment = await manager._run_blocking(self._in_turn, calls, begin)
        except CallCapReached:
            return {"skipped": "call_cap"}
        action, chosen = moment.action, moment.intention
        delivered = ""
        outcome: dict[str, Any] = {"action": action, "intention": chosen.id if chosen else None}
        try:
            if action == "reflect":
                moment.record["reflection"] = await self._reflect(moment, calls)
                self.store.take_up(matter_of(chosen))
            elif action == "pursue" and moment.target:
                delivered = await self._with_person(moment, calls, records, plan=True)
            elif action == "pursue":
                earlier = self.store.receipts_of(matter_of(chosen))
                result = await manager._run_blocking(
                    self._in_turn, calls, lambda: pipeline.own_pursuit(moment, earlier=earlier))
                moment.record["pursuit"] = result
                self.store.take_up(matter_of(chosen), result.get("steps", []))
            elif action == "contact":
                delivered = await self._with_person(moment, calls, records)
        except CallCapReached:
            moment.record["stopped"] = "call_cap"
        except Exception as error:
            log.exception("A wake could not be carried out")
            moment.record["failed"] = type(error).__name__
        finally:
            self.mood.resting = action == "rest"
            moment.record["llm_calls"] = list(calls)
            moment.record["calls_left_this_hour"] = self.calls_left()
            await manager._run_blocking(partial(pipeline.end_wake, moment, delivered=delivered))
            self.mood.save()
        outcome.update({"delivered": delivered, "calls": len(calls),
                        **{key: moment.record[key] for key in ("stopped", "failed") if key in moment.record}})
        return outcome

    async def _reflect(self, moment: Any, calls: list) -> dict:
        manager = self.manager
        pipeline = self._life_pipeline()
        result = await manager._run_blocking(self._in_turn, calls, pipeline.own_reflection)
        if result.get("status") != "nothing_waiting":
            return result
        for matter in moment.matters:
            session = manager._sessions.get(matter.person) if matter.kind == BACKLOG and matter.person else None
            if session is None or session.has_active_work:
                continue
            async with session._user_lock or asyncio.Lock():
                return await manager._run_blocking(
                    self._in_turn, calls, partial(session.pipeline.reflect_on_held, session.user_id))
        return result

    async def _with_person(self, moment: Any, calls: list, records: dict, *, plan: bool = False) -> str:
        """Carry a plan on in, or write a message into, the person's own conversation; deliver what comes of it."""
        manager, chosen, key = self.manager, moment.intention, moment.target
        record = next((item for item in records.values() if item["key"] == key), None)
        if record is None:
            moment.record["message"] = {"to": key, "sent": False, "reason": "unknown person"}
            return ""
        session = await manager._get_or_create(key, record["rel_key"], record["user_id"])
        if session.has_active_work:
            moment.record["message"] = {"to": key, "sent": False, "reason": "in conversation"}
            return ""
        target = session.pipeline

        def work():
            context, trace = "", None
            if plan:
                carried = target.carry_plan(moment)
                moment.record["plan"] = carried
                if carried.get("status") != "carried_on":
                    return None
                context, trace = carried.get("summary", ""), moment.st.debug.tool_trace
            return target.own_message(record["user_id"], chosen, tool_context=context, tool_trace=trace)

        session.mark_work_started()
        try:
            async with session._user_lock or asyncio.Lock():
                response = await manager._run_blocking(self._in_turn, calls, work)
            if response is not None:
                session.last_debug = response.debug
                session.last_activity = time.time()
                await manager._run_blocking(session._save_hot_state)
        finally:
            session.mark_work_finished()
        await manager._run_blocking(self.remember, key, record["rel_key"], target)
        sent = response is not None
        moment.record["message"] = {"to": key, "sent": sent}
        if not sent:
            return ""
        self.store.take_up(matter_of(chosen))
        moment.record["message"]["delivery"] = await self.deliver(key, record["rel_key"], record["user_id"],
                                                                   response.response)
        return response.response

    # ------------------------------------------------------------------
    # Delivery
    # ------------------------------------------------------------------

    async def deliver(self, session_key: str, rel_key: str, user_id: str, message: str) -> dict:
        """Hand a message of its own to the person's channel. Returns how it went, for the log."""
        platform, _, rest = session_key.partition(":")
        chat_id = rest.partition(":")[2]
        if platform == "web":
            identifier = self.store.post(rel_key, session_key, message, via="inbox")
            self.announce()
            return {"via": "inbox", "id": identifier}
        sender = self.senders.get(platform)
        try:
            if sender is not None:
                result = sender(chat_id, user_id, message)
            elif self.manager._proactive_callback is not None:
                result = self.manager._proactive_callback(session_key, user_id, message)
            else:
                return {"via": platform, "status": "no_channel"}
            if asyncio.iscoroutine(result):
                await result
            return {"via": platform, "status": "sent"}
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

        Returning a message marks it delivered: it has reached the page.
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
        if messages:
            await asyncio.to_thread(self.store.delivered, [item["id"] for item in messages])
        return messages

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
