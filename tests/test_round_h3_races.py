"""Round H3: no lost or doubled work.

* One holder at a time per stored plan (``runtime/own_life.py::LifeStore.take_plan``): a wake and a chat
  turn carrying the same plan of its own run each step once, the stored record keeps both paths'
  receipts, a stale save is refused, and a holder left by an earlier run holds nothing.
* The one mood is moved by tool results only through ``EmotionalEngine.apply_deltas``, under its lock,
  with exactly the numbers the three former copies gave.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import threading
import time as wall
from collections import Counter
from types import SimpleNamespace

import pytest

import core.dual_process.tool_loop as tool_loop
import core.task_planning as task_planning
from config.loader import configuration_scope
from core.clock import clock
from core.emotional_engine import EmotionalEngine
from core.own_life import decide_wake
from core.tool_appraisal import appraise_tool_result
from core.types import (
    ModulatorState,
    TaskPlan,
    TaskStatus,
    TaskStep,
    ToolCategory,
    ToolObservation,
    ToolResult,
    ToolTrace,
)
from core.willingness import POLICY_VERSION, DecisionState, Personality, SelfProposal, draw_size
from openrook_tools.native_orchestrator import NativeToolCallRunner
from pipeline.core import CognitivePipeline
from pipeline.own_life import PLAN_NOT_TAKEN, OwnMoment
from pipeline.types import DebugState, _TurnState
from runtime.config import RuntimeConfig
from runtime.own_life import (
    PLAN_CLOSED,
    PLAN_EXISTS,
    PLAN_GONE,
    PLAN_HELD,
    PLAN_STALE,
    RUN_ID,
    LifeStore,
    PlanRecord,
    own_life_path,
)
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor
from tests.support.readings import ReadingBackend
from tests.support.reviews import ScriptedReviewer, passed
from tests.test_round_g2_learning import URL, LearningModel, authored, config, fetch_executor, latest_wake, offer_for

STEPS = (("s1", "own/a.txt", "first"), ("s2", "own/b.txt", "second"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _own_plan(plan_id: str, steps=STEPS) -> PlanRecord:
    plan = TaskPlan(
        id=plan_id, goal="Write own notes", origin_decision_id="wake:self:1",
        steps=[TaskStep(sid, "fs.write_file", {"path": path, "content": text}, f"write {path}")
               for sid, path, text in steps],
    )
    return PlanRecord(plan_id, "self", "", "", plan, interest_key="self:interests:architecture")


def _setup(tmp_path):
    workspace = tmp_path / "data" / "workspace"
    (workspace / "own").mkdir(parents=True)
    cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), tools_enabled=True, tools_workspace=str(workspace),
                        autonomy_level="assisted", shell_tool_enabled=False, life_actions_per_wake=1,
                        owner_token="secret-owner-token")
    return cfg, create_tool_executor(cfg), workspace


class Counted:
    """Counts what the executor is asked to run; the wake's first call can be held mid-step."""

    def __init__(self, executor, *, hold_in: str = "") -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.entered = threading.Event()
        self.gate = threading.Event()
        self._lock = threading.Lock()
        original = executor.execute

        def execute(tool_name, arguments):
            with self._lock:
                self.calls.append((threading.current_thread().name, tool_name, str(arguments.get("path", ""))))
            if hold_in and threading.current_thread().name == hold_in and not self.entered.is_set():
                self.entered.set()
                assert self.gate.wait(30)
            return original(tool_name, arguments)

        executor.execute = execute

    def paths(self) -> Counter:
        return Counter(path for _, _, path in self.calls)


def _pipeline(cfg, executor) -> CognitivePipeline:
    return CognitivePipeline(
        ReadingBackend(), tool_executor=executor, autonomy_level="assisted", runtime_config=cfg,
        expression_reviewer=ScriptedReviewer(passed()), thought_writer=False, action_proposer=False,
        draw_source=lambda n: (0.0,) * n,
    )


def _continue(plan_id: str, turn_id: str):
    option = SelfProposal(
        id=f"own:continue_plan:{plan_id}", kind="continue_plan", content="Write own notes",
        reason="Continue own plan", evidence_refs=(f"plan:{plan_id}", "self:interests:architecture"),
        character_value=0.8, effort=0.3, plan_id=plan_id,
        plan_tools=("fs.write_file",), plan_accepted=True, plan_for_person=False,
    )
    decision = decide_wake(Personality(), DecisionState(energy=0.9), (option,), character_seed=1, turn_id=turn_id,
                           draw=(0.0,) * draw_size(0, 1, policy_version=POLICY_VERSION))
    assert decision.selected_intention is not None and decision.selected_intention.kind == "continue_plan"
    return option, decision


def _wake_moment(plan_id: str, copy: PlanRecord) -> OwnMoment:
    option, decision = _continue(plan_id, "wake-1")
    st = _TurnState(user_message="", user_id="self", debug=DebugState(user_message="", user_id="self"))
    st.turn_id, st.turn_decision = "wake-1", decision
    return OwnMoment(st, decision, (option,), (), (), plans=(copy,))


def _chat_state(plan_id: str, copy: PlanRecord, turn_id: str = "chat-1") -> _TurnState:
    _, decision = _continue(plan_id, turn_id)
    st = _TurnState(user_message="Any news?", user_id="alice", debug=DebugState(user_message="Any news?", user_id="alice"))
    st.turn_id, st.turn_decision, st.open_plans_for_turn = turn_id, decision, [copy]
    return st


def _chat_continue(pipeline: CognitivePipeline, st: _TurnState) -> list[str]:
    summaries: list[str] = []
    pipeline._execute_chat_continue_plan(st, ToolTrace(), summaries)
    return summaries


def _sources(record: PlanRecord) -> dict[str, str]:
    """Which path recorded each step event."""
    return {event["step_id"]: event["source"] for event in record.events if event.get("step_id")}


# ---------------------------------------------------------------------------
# One holder at a time per plan
# ---------------------------------------------------------------------------


def test_a_wake_and_a_chat_turn_racing_on_a_plan_of_its_own_run_each_step_once(tmp_path):
    cfg, executor, workspace = _setup(tmp_path)
    counted = Counted(executor, hold_in="wake")
    store = LifeStore(own_life_path(cfg.data_dir))
    assert store.save_plan(_own_plan("p_own"))
    wake_pipe, chat_pipe = _pipeline(cfg, executor), _pipeline(cfg, executor)
    try:
        # Both paths read the plan before either carries it on, as a wake and a turn do.
        moment = _wake_moment("p_own", store.get_plan("p_own"))
        chat_copy = store.get_plan("p_own")
        wake_result = {}
        wake = threading.Thread(name="wake", target=lambda: wake_result.update(wake_pipe.carry_plan(moment)))
        wake.start()
        try:
            assert counted.entered.wait(30)
            # A message arrives mid-wake: the plan is held, so the turn runs nothing of it and says why.
            st = _chat_state("p_own", chat_copy)
            summaries = _chat_continue(chat_pipe, st)
            note, = [event for event in st.plan_events if event["kind"] == PLAN_NOT_TAKEN]
            assert note["plan_id"] == "p_own" and note["reason"] == PLAN_HELD and note["source"] == "chat"
            assert note["part"] == st.turn_decision.selected_intention.id
            assert any(text.startswith("Plan not carried on this turn") and PLAN_HELD in text for text in summaries)
            assert chat_copy.plan.steps[0].status is TaskStatus.PENDING      # its copy was not touched
        finally:
            counted.gate.set()
            wake.join(30)
        assert wake_result["status"] == "carried_on" and wake_result["steps_executed"] == 1

        # The same turn's stale copy, carried on after the wake let go: it runs from where the wake left off.
        st = _chat_state("p_own", chat_copy, "chat-2")
        _chat_continue(chat_pipe, st)
        assert not [event for event in st.plan_events if event["kind"] == PLAN_NOT_TAKEN]

        assert counted.paths() == Counter({"own/a.txt": 1, "own/b.txt": 1})
        assert [name for name, _, _ in counted.calls] == ["wake", "MainThread"]
        assert (workspace / "own" / "a.txt").read_text(encoding="utf-8") == "first"
        assert (workspace / "own" / "b.txt").read_text(encoding="utf-8") == "second"
        stored = store.get_plan("p_own")
        assert stored.plan.status is TaskStatus.COMPLETED
        assert [step.result.success for step in stored.plan.steps] == [True, True]
        assert _sources(stored) == {"s1": "wake", "s2": "chat"}       # both paths' receipts are kept
        assert stored.version == 3 and _holder(store, "p_own") == ""
    finally:
        wake_pipe.close()
        chat_pipe.close()


def test_a_wake_and_a_chat_turn_started_together_never_double_a_step(tmp_path):
    cfg, executor, _ = _setup(tmp_path)
    counted = Counted(executor)
    store = LifeStore(own_life_path(cfg.data_dir))
    wake_pipe, chat_pipe = _pipeline(cfg, executor), _pipeline(cfg, executor)
    try:
        for round_index in range(6):
            plan_id = f"p_race_{round_index}"
            steps = tuple((sid, f"own/{plan_id}_{sid}.txt", sid) for sid, _, _ in STEPS)
            assert store.save_plan(_own_plan(plan_id, steps))
            moment = _wake_moment(plan_id, store.get_plan(plan_id))
            st = _chat_state(plan_id, store.get_plan(plan_id), f"chat-{round_index}")
            start = threading.Barrier(2)
            results = {}

            def run_wake():
                start.wait()
                results["wake"] = wake_pipe.carry_plan(moment)

            def run_chat():
                start.wait()
                _chat_continue(chat_pipe, st)

            threads = [threading.Thread(name="wake", target=run_wake), threading.Thread(name="chat", target=run_chat)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
            runs = Counter(path for _, _, path in counted.calls if plan_id in path)
            assert set(runs.values()) == {1}                           # no step ran twice
            stored = store.get_plan(plan_id)
            done = {step.id for step in stored.plan.steps if step.result is not None}
            assert {path.rsplit("_", 1)[1][:2] for path in runs} == done   # every step that ran is stored
            held_out = [event for event in st.plan_events if event["kind"] == PLAN_NOT_TAKEN]
            if results["wake"]["status"] == PLAN_NOT_TAKEN or held_out:
                assert len(done) == 1 and _sources(stored) in ({"s1": "wake"}, {"s1": "chat"})
            else:
                assert len(done) == 2 and sorted(_sources(stored).values()) == ["chat", "wake"]
            assert _holder(store, plan_id) == ""
    finally:
        wake_pipe.close()
        chat_pipe.close()


def test_many_paths_on_one_plan_keep_every_step_once_and_every_event(tmp_path):
    path = str(tmp_path / "own_life.db")
    total = 12
    steps = tuple((f"s{index}", f"own/{index}.txt", str(index)) for index in range(total))
    assert LifeStore(path).save_plan(_own_plan("p_many", steps))
    runs: Counter = Counter()
    appended: list[str] = []
    lock = threading.Lock()
    start = threading.Barrier(9)

    def carry(worker: int) -> None:
        store = LifeStore(path)                  # each path opens its own store, as each pipeline does
        start.wait()
        while True:
            holder = store.new_holder()
            record, why = store.take_plan("p_many", holder)
            if record is None:
                if why == PLAN_CLOSED:
                    return
                assert why == PLAN_HELD
                wall.sleep(0.001)
                continue
            try:
                plan = record.plan
                step = plan.steps[plan.current_step_index]
                with lock:
                    runs[step.id] += 1
                step.status, step.result = TaskStatus.COMPLETED, ToolResult("fs.write_file", True, step.id)
                plan.current_step_index += 1
                if plan.current_step_index == len(plan.steps):
                    plan.status = TaskStatus.COMPLETED
                record.events.append({"kind": "step_completed", "step_id": step.id, "by": worker})
                assert store.save_plan(record)
            finally:
                store.release_plan("p_many", holder)

    def defer(worker: int) -> None:
        store = LifeStore(path)
        start.wait()
        for index in range(10):
            marker = f"deferred-{worker}-{index}"
            if store.append_plan_event("p_many", {"kind": "deferred", "marker": marker}):
                with lock:
                    appended.append(marker)

    threads = [threading.Thread(target=carry, args=(worker,)) for worker in range(6)]
    threads += [threading.Thread(target=defer, args=(worker,)) for worker in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert runs == Counter({f"s{index}": 1 for index in range(total)})
    stored = LifeStore(path).get_plan("p_many")
    assert stored.plan.status is TaskStatus.COMPLETED and all(step.result for step in stored.plan.steps)
    kinds = Counter(event["kind"] for event in stored.events)
    assert kinds["step_completed"] == total                         # no holder's save lost another's
    assert sorted(event["marker"] for event in stored.events if event["kind"] == "deferred") == sorted(appended)
    assert len(appended) == 30                                     # nor an event appended while it was held


def _holder(store: LifeStore, plan_id: str) -> str:
    with sqlite3.connect(store.path) as connection:
        return connection.execute("SELECT holder FROM plans WHERE id = ?", (plan_id,)).fetchone()[0]


def test_a_stale_save_is_refused_and_never_written_over(tmp_path, caplog):
    store = LifeStore(str(tmp_path / "own_life.db"))
    assert store.save_plan(_own_plan("p_stale"))
    first, second = store.get_plan("p_stale"), store.get_plan("p_stale")
    assert first.version == second.version == 1

    first.plan.steps[0].status = TaskStatus.COMPLETED
    first.events.append({"kind": "step_completed", "step_id": "s1"})
    assert store.save_plan(first) and first.version == 2
    second.plan.steps[0].status = TaskStatus.FAILED
    second.events.append({"kind": "step_failed", "step_id": "s1"})
    assert store.save_plan(second) is False                         # an old version is refused ...
    assert PLAN_STALE in caplog.text
    kept = store.get_plan("p_stale")
    assert kept.version == 2 and kept.plan.steps[0].status is TaskStatus.COMPLETED
    assert [event["kind"] for event in kept.events] == ["step_completed"]   # ... not written over

    # A record that was never stored cannot replace a stored plan of the same id.
    assert store.save_plan(_own_plan("p_stale")) is False
    assert store.get_plan("p_stale").version == 2 and PLAN_EXISTS in caplog.text

    # While a path holds the plan nobody else's save is written, not even one at the stored version.
    holder = store.new_holder()
    held, why = store.take_plan("p_stale", holder)
    assert why == "" and held.holder == holder and held.version == 2
    current = store.get_plan("p_stale")
    assert current.holder == ""                                      # a reader never gets the holder
    current.plan.goal = "changed elsewhere"
    assert store.save_plan(current) is False
    assert store.take_plan("p_stale", store.new_holder()) == (None, PLAN_HELD)
    # Events appended meanwhile are kept by the holder's save.
    assert store.append_plan_event("p_stale", {"kind": "deferred", "chosen_instead": "rest"})
    held.events.append({"kind": "step_completed", "step_id": "s2"})
    assert store.save_plan(held)
    store.release_plan("p_stale", holder)
    kept = store.get_plan("p_stale")
    assert [event["kind"] for event in kept.events] == ["step_completed", "deferred", "step_completed"]
    assert kept.plan.goal == "Write own notes" and kept.version == 4 and _holder(store, "p_stale") == ""

    # A plan removed while it was held is not put back; one finished elsewhere cannot be taken.
    holder = store.new_holder()
    held, _ = store.take_plan("p_stale", holder)
    with sqlite3.connect(store.path) as connection:
        connection.execute("DELETE FROM plans WHERE id = ?", ("p_stale",))
    assert store.save_plan(held) is False and store.get_plan("p_stale") is None
    store.release_plan("p_stale", holder)
    assert store.take_plan("p_stale", store.new_holder()) == (None, PLAN_GONE)
    done = _own_plan("p_done")
    done.plan.status = TaskStatus.COMPLETED
    assert store.save_plan(done)
    assert store.take_plan("p_done", store.new_holder()) == (None, PLAN_CLOSED)


def test_a_holder_from_an_earlier_run_does_not_block_the_plan_after_a_restart(tmp_path):
    cfg, executor, workspace = _setup(tmp_path)
    path = own_life_path(cfg.data_dir)
    before = LifeStore(path, run_id="run-before-the-crash")
    assert before.save_plan(_own_plan("p_crash"))
    left, why = before.take_plan("p_crash", before.new_holder())   # never let go: the process died here
    assert why == "" and left is not None
    assert _holder(before, "p_crash").startswith("run-before-the-crash:")

    # Within that run the plan stays held; after the restart (a new run id) the holder is void.
    assert before.take_plan("p_crash", before.new_holder()) == (None, PLAN_HELD)
    after = LifeStore(path)
    assert after.run_id == RUN_ID != before.run_id
    pipe = _pipeline(cfg, executor)
    try:
        result = pipe.carry_plan(_wake_moment("p_crash", after.get_plan("p_crash")))
        assert result["status"] == "carried_on" and result["steps_executed"] == 1
        assert (workspace / "own" / "a.txt").read_text(encoding="utf-8") == "first"
        assert after.get_plan("p_crash").plan.steps[0].status is TaskStatus.COMPLETED
        assert _holder(after, "p_crash") == ""
    finally:
        pipe.close()

    # A holder of this run that was let go holds nothing, even when clearing it in the store failed.
    holder = after.new_holder()
    assert after.take_plan("p_crash", holder)[1] == ""
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE plans SET holder = ? WHERE id = ?", (holder, "p_crash"))
    original = after._open

    def broken():
        raise sqlite3.OperationalError("database is locked")

    after._open = broken
    after.release_plan("p_crash", holder)       # logged, never raised
    after._open = original
    assert _holder(after, "p_crash") == holder
    again = LifeStore(path)
    holder = again.new_holder()
    assert again.take_plan("p_crash", holder)[1] == ""
    again.release_plan("p_crash", holder)


@pytest.fixture
def time_at(monkeypatch):
    now = [1_810_000_000.0]
    monkeypatch.setattr(clock, "time", lambda: now[0])
    return now


@pytest.mark.asyncio
async def test_a_wake_that_cannot_take_its_plan_runs_nothing_and_says_why_in_its_entry(tmp_path, time_at):
    cfg = config(tmp_path)
    message, report = offer_for(URL, url=URL)
    model = LearningModel(message, report)
    fetches = []

    def fetch(arguments):
        fetches.append(arguments)
        return ToolResult("web.fetch", True, "<p> </p>")

    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model,
                                 tool_executor_factory=lambda: fetch_executor(fetch))
        try:
            await manager.handle_message("console", "alice", "chat", message)
            plan, = manager._life.store.open_plans()
            store = manager._life.store
            holder = store.new_holder()
            assert store.take_plan(plan.id, holder)[1] == ""      # another path is carrying it on
            time_at[0] += cfg.life_wake_interval_seconds
            assert (await manager._life.wake())["action"] == "continue_plan"
            assert latest_wake(cfg)["plan"] == {"status": PLAN_NOT_TAKEN, "reason": PLAN_HELD}
            assert fetches == [] and store.get_plan(plan.id).is_open
            assert f"plan:{plan.id}" not in store.taken_up(time_at[0])

            store.release_plan(plan.id, holder)
            time_at[0] += cfg.life_wake_interval_seconds
            assert (await manager._life.wake())["action"] == "continue_plan"
            assert fetches == [{"url": URL}] and store.get_plan(plan.id).status == "unreadable"
            assert latest_wake(cfg)["plan"]["status"] == "carried_on"
        finally:
            await manager.shutdown()


def test_an_older_database_without_the_new_columns_opens_and_migrates(tmp_path):
    path = tmp_path / "shared" / "own_life.db"
    path.parent.mkdir()
    record = _own_plan("p_old")
    record.events = [{"kind": "accepted", "plan_id": "p_old"}]
    with sqlite3.connect(path) as connection:       # the plans table as Round F2 created it
        connection.executescript(
            "CREATE TABLE plans (id TEXT PRIMARY KEY, owner_kind TEXT NOT NULL,"
            " rel_key TEXT NOT NULL DEFAULT '', session_key TEXT NOT NULL DEFAULT '',"
            " status TEXT NOT NULL, origin_decision_id TEXT NOT NULL DEFAULT '',"
            " interest_key TEXT NOT NULL DEFAULT '', data TEXT NOT NULL,"
            " created_at REAL NOT NULL, updated_at REAL NOT NULL);"
            "CREATE TABLE taken (matter TEXT NOT NULL, at REAL NOT NULL, receipts TEXT NOT NULL DEFAULT '[]');")
        connection.execute(
            "INSERT INTO plans VALUES (?, 'self', '', '', 'pending', 'wake:self:1', ?, ?, 1.0, 2.0)",
            ("p_old", record.interest_key, json.dumps(record.to_storage_dict())))
    store = LifeStore(str(path))
    old = store.get_plan("p_old")
    assert old.version == 1 and old.holder == "" and old.events == record.events and old.updated_at == 2.0
    with sqlite3.connect(path) as connection:
        columns = {row[1]: row for row in connection.execute("PRAGMA table_info(plans)")}
    assert columns["holder"][4] == "''" and columns["version"][4] == "1"
    assert [rec.id for rec in store.open_plans()] == ["p_old"]
    holder = store.new_holder()
    held, why = store.take_plan("p_old", holder)
    assert why == "" and held.version == 1
    held.plan.steps[0].status = TaskStatus.COMPLETED
    assert store.save_plan(held)
    store.release_plan("p_old", holder)
    assert store.get_plan("p_old").version == 2 and LifeStore(str(path)).get_plan("p_old").version == 2


# ---------------------------------------------------------------------------
# The one mood: tool deltas under the engine's lock
# ---------------------------------------------------------------------------


def _former_copy(engine, observation: ToolObservation) -> None:
    """What ``_apply_emotional_deltas`` did in all three places before Round H3."""
    state = engine.state
    for modulator, delta in observation.emotional_delta.items():
        if hasattr(state, modulator):
            current = getattr(state, modulator)
            new_val = max(0.0, min(1.0, current + delta))
            setattr(state, modulator, new_val)


def _native_apply(engine) -> None:
    runner = SimpleNamespace(_executor=SimpleNamespace(registry=SimpleNamespace(get=lambda name: None)))
    result = ToolResult("probe", True, "")
    assert appraise_tool_result(result, ToolCategory.READ_ONLY).emotional_delta     # what it will apply
    NativeToolCallRunner._appraise_and_apply(runner, result, engine)


CALLERS = (task_planning._apply_emotional_deltas, tool_loop._apply_emotional_deltas,
           lambda engine, observation: engine.apply_deltas(observation.emotional_delta))
NAMES = ("arousal", "valence", "certainty", "bonding", "energy", "resolution", "curiosity", "joy")


def test_apply_deltas_gives_exactly_the_numbers_the_former_copies_gave():
    rng = random.Random(1303)
    cases = [{}, {"energy": -2.0}, {"valence": 2.0, "certainty": -0.0}, {"joy": 0.4, "arousal": 1e-17},
             {"bonding": 0.1, "bonding2": 0.3}, {"resolution": -1e-12}]
    for _ in range(400):
        names = rng.sample(NAMES, rng.randint(1, len(NAMES)))
        cases.append({name: rng.choice((rng.uniform(-1.5, 1.5), rng.uniform(-1e-3, 1e-3), 0.1, -0.1, 0.0))
                      for name in names})
    for case in cases:
        start = ModulatorState(**{name: rng.random() for name in NAMES[:6]})
        expected = EmotionalEngine()
        expected.state = start.copy()
        _former_copy(expected, ToolObservation("", dict(case)))
        for caller in CALLERS:
            engine = EmotionalEngine()
            engine.state = start.copy()
            caller(engine, ToolObservation("", dict(case)))
            assert engine.state.to_dict() == expected.state.to_dict(), (caller, case)

    # The native orchestrator applies an appraised result's deltas the same way.
    start = ModulatorState(arousal=0.3, valence=0.6, certainty=0.45, bonding=0.5, energy=0.8, resolution=0.2)
    expected, engine = EmotionalEngine(), EmotionalEngine()
    expected.state, engine.state = start.copy(), start.copy()
    _former_copy(expected, appraise_tool_result(ToolResult("probe", True, ""), ToolCategory.READ_ONLY))
    _native_apply(engine)
    assert engine.state.to_dict() == expected.state.to_dict()


def test_many_threads_applying_mood_deltas_lose_no_update():
    step = 2.0 ** -13            # exact in binary, so the result is the same in any order
    observations = (ToolObservation("", {"valence": step, "certainty": -step}),
                    ToolObservation("", {"arousal": step, "bonding": step, "energy": -step}),
                    ToolObservation("", {"resolution": step, "valence": -step / 2}))
    start = ModulatorState(arousal=0.25, valence=0.25, certainty=0.75, bonding=0.25, energy=0.75, resolution=0.25)
    threads, rounds = 9, 300

    sequential = EmotionalEngine()
    sequential.state = start.copy()
    for worker in range(threads):
        for index in range(rounds):
            sequential.apply_deltas(observations[(worker + index) % 3].emotional_delta)

    shared = EmotionalEngine()
    shared.state = start.copy()
    barrier = threading.Barrier(threads)

    def work(worker: int) -> None:
        apply = CALLERS[worker % 3]           # the planner, the tool loop and the engine itself, at once
        barrier.wait()
        for index in range(rounds):
            apply(shared, observations[(worker + index) % 3])

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)               # switch threads as often as possible
    try:
        running = [threading.Thread(target=work, args=(worker,)) for worker in range(threads)]
        for thread in running:
            thread.start()
        for thread in running:
            thread.join(60)
    finally:
        sys.setswitchinterval(interval)
    assert shared.state.to_dict() == sequential.state.to_dict()
    assert shared.state.valence > start.valence and shared.state.energy < start.energy
