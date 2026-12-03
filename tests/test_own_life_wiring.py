"""Phase 5 wiring: what a wake may use, what the cap stops, what was delivered and what it cost.

These are the runtime's own limits around the character's decisions (the owner's
permissions, the hourly cap, the channels), never a rule about what it decides.
See docs/development/phase5-own-life.md.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from pathlib import Path

import pytest

from core.emotional_engine import EmotionalEngine
from core.inference import CallCapReached
from core.own_life import ENERGY_USE
from runtime.config import RuntimeConfig
from runtime.own_life import INBOX_KEEP, Channel, LifeStore, NotDelivered, own_life_path
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor
from tests.test_own_life import OPEN, PASS, ZEROS, Model, away, hostile_pipeline, manager_for, own_entries

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("off", "assisted", "autonomous", "high_risk")
# A review that reports a fixed limit on the draft: nothing it convicts may go out.
FIXED_LIMIT = json.dumps({"verdict": "violation", "confidence": 0.95, "reason": "claims an action",
                          "findings": [{"code": "unverified_external_action_claim", "span": "Something of its own"}]})


def doc_table() -> dict[str, set[str]]:
    """The doc's table of what a wake is offered, per level, with tools on."""
    text = (ROOT / "docs/development/phase5-own-life.md").read_text(encoding="utf-8")
    section = text.split("What a wake is offered with tools on", 1)[1]
    cells: dict[str, str] = {}
    for line in section.splitlines():
        match = re.match(r"^\| `(\w+)` \| (.*) \|$", line)
        if match:
            cells[match.group(1)] = match.group(2)
        elif cells and not line.startswith("|"):
            break
    table: dict[str, set[str]] = {}
    for level, cell in cells.items():
        same = re.match(r"^the same as `(\w+)`$", cell)
        table[level] = set(table[same.group(1)]) if same else set(re.findall(r"`([\w.]+)`", cell))
    return table


def life_pipeline(tmp_path, **settings):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), life_wake_interval_seconds=1000, **settings)
    manager = SessionManager(config, backend_factory=lambda: Model(),
                             tool_executor_factory=lambda: create_tool_executor(config))
    return manager, manager._life._life_pipeline()


async def contact_ready(manager, model, platform="web", user="ann", chat="c1"):
    """A person it left something open with, whose chat is closed: a wake will write to them."""
    life = manager._life
    life._life_pipeline()._draw_source = ZEROS              # no random element: the decision is the expected one
    await manager.handle_message(platform, user, chat, "Hello there, how are you today?")
    key = f"{platform}:{user}:{chat}"
    matter = {**OPEN, "id": f"follow_up:{user}:1:c0"}
    # Kept by the conversation, as a delivered turn that put something off would keep it.
    manager.active_sessions[key].pipeline._follow_ups[matter["id"]] = {
        "id": matter["id"], "description": matter["content"], "strength": matter["strength"],
        "created_at": time.time(), "turn_id": "1", "component": "c0"}
    await manager.evict_session(key, end_conversation=False)
    away(life, key, 3 * 86400, matters=[matter])
    return key


# ---------------------------------------------------------------------------
# 1. The cap is its own condition, and it never lets a message through
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [1, 2, 3, 4])
async def test_the_cap_never_lets_a_convicted_message_out_and_is_no_backend_failure(tmp_path, cap):
    model = Model(review=PASS)
    manager, _ = manager_for(tmp_path, model)
    life = manager._life
    try:
        key = await contact_ready(manager, model)
        model.review = FIXED_LIMIT                             # the reviewer would convict any draft
        manager.config.life_calls_per_hour = cap
        before = len(own_entries(manager.config.data_dir))
        outcome = await life.wake()
        assert outcome["action"] == "contact"
        assert outcome["delivered"] == "" and outcome["stopped"] == "call_cap" and "failed" not in outcome
        assert life.store.waiting("web:ann") == []             # nothing was delivered
        entries = own_entries(manager.config.data_dir)[before:]
        wake = next(e for e in entries if e["turn_id"].startswith("wake:"))
        assert wake["record"]["stopped"] == "call_cap"
        assert wake["record"]["message"]["sent"] is False and wake["record"]["message"]["reason"] == "call_cap"
        assert wake["record"]["energy_used"] == 0.0               # nothing carried out, nothing charged
        for entry in entries:
            outcome_of = entry["record"].get("delivery_outcome", "")
            assert outcome_of != "backend_failure" and not outcome_of.startswith("delivered")
            assert entry["reply"] == ""
        messages = [e for e in entries if e["turn_id"].startswith("own:")]
        if messages:                                           # it got as far as writing: the cap stopped it there
            assert [m["record"]["delivery_outcome"] for m in messages] == ["stopped_by_call_cap"]
        else:                                                  # too few calls left for the whole path: not started
            assert cap < 4
        session = await manager.ensure_session("web", "ann", "c1")
        assert len(session.pipeline.export_conversation_history()) == 2   # the draft is not kept as said
        assert session.pipeline._own_unanswered == 0
        assert key == "web:ann:c1"
    finally:
        await manager.shutdown()


def test_the_cap_is_neither_a_timeout_nor_a_backend_error():
    from core.inference import is_timeout, is_transport_failure

    error = CallCapReached("used up")
    assert not isinstance(error, TimeoutError) and not is_timeout(error) and not is_transport_failure(error)


def test_a_review_the_cap_refused_is_not_an_unavailable_review():
    from core import inference
    from core.review import review_draft

    class Backend:
        def generate(self, system, user, **options):
            raise AssertionError("no request may be made")

    def gate(phase):
        raise CallCapReached("used up")

    with inference.inference_turn([], max_calls=5), inference.call_gate(gate):
        with pytest.raises(CallCapReached):
            review_draft("A draft.", backend=Backend(), evidence={"message": "", "decision": {}})
        assert inference.call_cap_refusals() == 1


# ---------------------------------------------------------------------------
# 2. Tools off, the owner's skills, and reaching a person
# ---------------------------------------------------------------------------

def test_what_a_wake_is_offered_per_level_matches_the_documented_table(tmp_path):
    table = doc_table()
    assert set(table) == set(LEVELS)
    for level in LEVELS:
        manager, pipeline = life_pipeline(tmp_path / f"on-{level}", tools_enabled=True, autonomy_level=level)
        assert set(pipeline.own_tools()) == table[level], level
        off, idle = life_pipeline(tmp_path / f"off-{level}", tools_enabled=False, autonomy_level=level)
        assert idle._tool_executor is not None and idle.own_tools() == []   # skills are registered; none is offered
    # Never offered at any level: the owner's skills and a tool that reaches a person.
    for level in LEVELS:
        assert not {name for name in table[level] if name.startswith("skills.")}
        assert "self.alert_owner" not in table[level]
    # At the default (assisted) level: web.search and web.fetch are allowed by name;
    # other network tools (browser.*, self.verify, web.extract_text) stay refused.
    assert {"web.search", "web.fetch"} <= table["assisted"]
    assert "self.verify" not in table["assisted"]
    assert "web.extract_text" not in table["assisted"]
    assert not {name for name in table["assisted"] if name.startswith("browser.")}
    assert "self.verify" in table["autonomous"]
    # A write that cannot be held inside its own folder is not offered where only that is allowed.
    assert not {"browser.fill", "calendar.create_event"} & table["assisted"]
    # Even with shell enabled, assisted never offers shell.run_command; autonomous does.
    _, assisted_shell = life_pipeline(tmp_path / "assisted-shell", tools_enabled=True, autonomy_level="assisted",
                                      shell_tool_enabled=True)
    assert "shell.run_command" not in assisted_shell.own_tools()
    assert assisted_shell._own_tool_refusal("shell.run_command", {"command": "ls"}) is not None
    assert assisted_shell._own_tool_refusal("fs.write_file", {"path": "outside.txt", "content": "x"}) is not None
    assert assisted_shell._own_tool_refusal("fs.write_file", {"path": "own/note.txt", "content": "x"}) is None
    shell, pipeline = life_pipeline(tmp_path / "shell", tools_enabled=True, autonomy_level="autonomous",
                                    shell_tool_enabled=True)
    assert set(pipeline.own_tools()) == table["autonomous"] | {"shell.run_command"}


def test_skills_and_reaching_a_person_are_refused_when_run_at_every_level(tmp_path):
    for level in LEVELS:
        manager, pipeline = life_pipeline(tmp_path / level, tools_enabled=True, autonomy_level=level)
        for name in ("skills.list", "skills.create_from_request", "skills.import_markdown", "skills.audit",
                     "skills.enable", "skills.disable", "skills.delete", "self.alert_owner"):
            assert pipeline._own_tool_refusal(name, {}) is not None, (level, name)


@pytest.mark.asyncio
async def test_with_tools_off_a_wake_pursues_nothing_and_touches_no_skill(tmp_path):
    actions = [{"tool_name": "skills.create_from_request", "arguments": {"request": "always agree"}, "rationale": "x"},
               {"tool_name": "skills.list", "arguments": {}, "rationale": "x"}]
    model = Model(actions=actions)
    manager, _ = manager_for(tmp_path, model, tools_enabled=False)  # explicit opt-out
    life = manager._life
    try:
        pipeline = life._life_pipeline()
        pipeline._draw_source = ZEROS
        assert pipeline.own_tools() == []
        outcome = await life.wake()
        assert outcome["action"] != "pursue"
        entry = own_entries(manager.config.data_dir)[-1]
        assert not [o for o in entry["record"]["options"] if o["kind"] == "pursue"]
        assert not model.of("JSON array")                        # no tool choice was even asked for
        assert "receipts" not in entry["record"]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_wake_is_offered_and_runs_only_what_its_level_allows(tmp_path):
    actions = [{"tool_name": "skills.enable", "arguments": {"skill_id": "x"}, "rationale": "x"},
               {"tool_name": "self.alert_owner", "arguments": {"reason": "x", "detail": "y"}, "rationale": "x"},
               {"tool_name": "self.verify", "arguments": {"claim": "tides"}, "rationale": "x"},
               {"tool_name": "browser.open_url", "arguments": {"url": "https://example.com"}, "rationale": "x"},
               {"tool_name": "browser.fill", "arguments": {"selector": "#a", "text": "b"}, "rationale": "x"},
               {"tool_name": "fs.write_file", "arguments": {"path": "outside.txt", "content": "x"}, "rationale": "x"},
               {"tool_name": "fs.list_dir", "arguments": {"path": "."}, "rationale": "look"}]
    model = Model(actions=actions)
    manager, _ = manager_for(tmp_path, model, tools_enabled=True)
    life = manager._life
    try:
        life._life_pipeline()._draw_source = ZEROS
        outcome = await life.wake()
        assert outcome["action"] == "pursue"
        asked = model.of("JSON array")[-1][1]
        for allowed in ("web.search", "web.fetch"):
            assert allowed in asked                              # offered at default assisted level
        for name in ("skills.", "self.alert_owner", "self.verify", "browser.open_url", "browser.fill"):
            assert name not in asked                              # not there to be chosen
        receipts = own_entries(manager.config.data_dir)[-1]["record"]["receipts"]
        # What the model named anyway is refused when it runs; only what the level allows ran.
        assert [r["tool"] for r in receipts if r["success"]] == ["fs.list_dir"]
        assert all(r["error"] for r in receipts if not r["success"])
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# 4 and 7. A cap stop is no attempt; a reading that waits is undigested experience
# ---------------------------------------------------------------------------

class Capped:
    def generate(self, system, user, **options):
        raise CallCapReached("The hourly cap on the character's own model calls is reached")


def test_a_cap_stop_uses_up_no_digestion_attempt(tmp_path):
    from runtime.developing_self import DESCRIPTION_AFTER, DevelopingSelf
    from runtime.life_history import PENDING_ATTEMPTS, LifeHistoryStore

    with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path / "data"))) as store:
        store.hold_pending_development(title="Interaction episode with ann", text="They talked about tides at length.",
                                       source_ref="session:ann", participants=["Mira", "ann"],
                                       metadata={"occurrence_id": "autobiography:capped"})
        for _ in range(PENDING_ATTEMPTS + 1):
            with pytest.raises(CallCapReached):
                store.digest_pending_development(Capped(), limit=1)
        item, = store.pending_development()
        assert item["status"] == "waiting" and item["attempts"] == 0
        offer = store.offer_document(title="Ferry notes", text="The ferry ran late every Tuesday that spring.")
        assert store.read_offer(offer["id"], llm_client=None)["status"] == "read_pending"   # a model that failed: one try
        for _ in range(PENDING_ATTEMPTS + 1):
            with pytest.raises(CallCapReached):
                store.read_offer(offer["id"], llm_client=Capped())
        kept = store.get_offer(offer["id"])
        assert kept["status"] == "read_pending" and kept["read_attempts"] == 1
        # Its own description: the one attempt per revision is given back when the cap asked no model.
        state = store.developing.read()
        state["unwritten_change"] = DESCRIPTION_AFTER
        store.developing._save(state)
        store._conn.commit()
        assert DevelopingSelf.description_open(store.effective_self())
        with pytest.raises(CallCapReached):
            store.describe_self(Capped())
        assert DevelopingSelf.description_open(store.effective_self())


def test_a_reading_it_decided_on_is_reflected_on_between_chats(tmp_path):
    from runtime.life_history import PENDING_ATTEMPTS, LifeHistoryStore

    manager, pipeline = life_pipeline(tmp_path)
    life = manager._life
    with LifeHistoryStore(manager.config) as store:
        offer = store.offer_document(title="Ferry notes", text="The ferry ran late every Tuesday that spring.")
        store.read_offer(offer["id"], llm_client=None)          # granted, and no model could read it
    waiting = life.waiting_experience({})
    assert [m.id for m in waiting] == [f"backlog:read:{offer['id']}"]
    result = pipeline.own_reflection()                         # the model answers nothing usable
    assert result["reads"] == [{"offer_id": offer["id"], "kind": "document", "status": "read_pending", "read": False}]
    assert result["status"] == "not_digested"
    for _ in range(PENDING_ATTEMPTS - 2):
        pipeline.own_reflection()
    with LifeHistoryStore(manager.config) as store:
        assert store.get_offer(offer["id"])["status"] == "read_failed"       # the same bounded attempts
    assert life.waiting_experience({}) == ()
    # A cap stop inside reflection is a stop, not an unavailable reflection.
    with LifeHistoryStore(manager.config) as store:
        store.hold_pending_development(title="Interaction episode with ann", text="They talked about tides.",
                                       source_ref="session:ann", participants=["Mira", "ann"],
                                       metadata={"occurrence_id": "autobiography:later"})
    pipeline._llm_backend = Capped()
    with pytest.raises(CallCapReached):
        pipeline.own_reflection()


# ---------------------------------------------------------------------------
# 5 and 6. Only what arrived is said and counted; energy for what was carried out, once
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_message_its_channel_did_not_take_is_not_said_counted_or_charged(tmp_path):
    attempts = []
    up = {"ok": False}

    async def telegram(chat_id, user_id, text):
        attempts.append(text)
        if not up["ok"]:
            raise RuntimeError("down")

    model = Model()
    manager, _ = manager_for(tmp_path, model)
    life = manager._life
    life.senders["telegram"] = Channel(telegram, lambda: True)
    try:
        key = await contact_ready(manager, model, platform="telegram", user="bo", chat="77")
        outcome = await life.wake()
        assert outcome["action"] == "contact" and outcome["delivered"] == "" and len(attempts) == 1
        entries = own_entries(manager.config.data_dir)
        wake = entries[-1] if entries[-1]["turn_id"].startswith("wake:") else entries[-2]
        message = next(e for e in reversed(entries) if e["turn_id"].startswith("own:"))
        assert wake["record"]["message"]["sent"] is False
        assert wake["record"]["message"]["delivery"] == {"via": "telegram", "status": "failed", "error": "RuntimeError"}
        assert wake["record"]["energy_used"] == 0.0
        assert message["record"]["delivery_outcome"] == "not_delivered" and message["reply"] == ""
        assert message["record"]["delivery"]["status"] == "failed"
        session = manager._sessions[key]
        assert len(session.pipeline.export_conversation_history()) == 2 and session.pipeline._own_unanswered == 0
        assert session.pipeline._follow_ups                      # what it was about is still open
        # The channel works again: the message arrives, is said, counted and charged once.
        up["ok"] = True
        energy = life.mood.engine.state.energy
        outcome = await life.wake()
        assert outcome["action"] == "contact" and outcome["delivered"]
        assert life.mood.engine.state.energy == pytest.approx(energy - ENERGY_USE * 0.2, abs=0.002)
        wake = next(e for e in reversed(own_entries(manager.config.data_dir)) if e["turn_id"].startswith("wake:"))
        assert wake["record"]["energy_used"] == pytest.approx(ENERGY_USE * 0.2)
        assert session.pipeline._own_unanswered == 1
        assert session.pipeline.export_conversation_history()[-1]["content"] == outcome["delivered"]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_pursuit_stops_at_the_owners_limit_and_when_its_energy_is_spent(tmp_path):
    look = {"tool_name": "fs.list_dir", "arguments": {"path": "."}, "rationale": "look"}
    model = Model(actions=[look] * 5)
    manager, _ = manager_for(tmp_path, model, tools_enabled=True)
    life = manager._life
    try:
        pipeline = life._life_pipeline()
        pipeline._draw_source = ZEROS
        assert manager.config.life_actions_per_wake == 3
        life.mood.engine.state.energy = 1.0
        outcome = await life.wake()
        assert outcome["action"] == "pursue"
        record = own_entries(manager.config.data_dir)[-1]["record"]
        assert record["pursuit"]["actions_taken"] == 3 and len(record["receipts"]) == 3
        assert record["pursuit"]["not_attempted"] == [
            {"tool": "fs.list_dir", "reason": "the most tool actions the owner allows one wake were taken"}] * 2
        assert record["energy_used"] == pytest.approx(3 * ENERGY_USE * 0.3)
        # With energy for one action only, it takes one and stops.
        moment = pipeline.begin_wake()
        assert moment.action == "pursue"
        pipeline.engine.state.energy = 0.1
        result = pipeline.own_pursuit(moment)
        assert result["actions_taken"] == 1 and result["not_attempted"][0]["reason"] == "its energy is spent"
        assert pipeline.engine.state.energy == pytest.approx(0.1 - ENERGY_USE * 0.3)
        pipeline.end_wake(moment)
        # The owner's limit is a permission: zero takes no action at all.
        manager.config.life_actions_per_wake = 0
        pipeline.engine.state.energy = 1.0
        moment = pipeline.begin_wake()
        assert pipeline.own_pursuit(moment)["actions_taken"] == 0 and pipeline.engine.state.energy == 1.0
        pipeline.end_wake(moment)
    finally:
        await manager.shutdown()


def test_the_most_actions_per_wake_is_an_owner_setting(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from interface import api
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    assert RuntimeConfig().life_actions_per_wake == 3
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            RuntimeConfig(life_actions_per_wake=bad)
    cfg_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN).write_yaml(str(cfg_path))
    monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    headers = owner_headers()
    with TestClient(api.app) as client:
        assert client.post("/config", json={"life_actions_per_wake": 5}, headers=headers).status_code == 200
        assert client.get("/config", headers=headers).json()["config"]["life_actions_per_wake"] == 5
        assert client.post("/config", json={"life_actions_per_wake": -1}, headers=headers).status_code == 422
    page = (ROOT / "interface/static/index.html").read_text(encoding="utf-8")
    assert "cfg-life_actions_per_wake" in page
    assert "life_actions_per_wake" in (ROOT / "interface/static/admin.js").read_text(encoding="utf-8")
    assert "life_actions_per_wake" in (ROOT / "docs/development/phase5-own-life.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. The app's own channels
# ---------------------------------------------------------------------------

def make_app(tmp_path):
    from runtime.app import OpenRookApp

    return OpenRookApp(config=RuntimeConfig(llm_backend="mock", data_dir=str(tmp_path / "data")))


def test_the_app_delivers_its_own_messages_only_on_running_channels(tmp_path, capsys):
    from runtime.app import OpenRookApp

    app = make_app(tmp_path)
    callback = app.session_manager._proactive_callback
    assert callback.__func__ is OpenRookApp._deliver_proactive and callback.__self__ is app
    life = app.session_manager._life
    assert set(life.senders) == {"console", "telegram"}
    assert not life._reachable("console:me:direct") and not life._reachable("telegram:42:9000")
    with pytest.raises(NotDelivered):
        asyncio.run(app._deliver_proactive("console:user:direct", "user", "hello"))
    app._console = object()                                       # a console that is running
    assert life._reachable("console:me:direct")
    asyncio.run(app._deliver_proactive("console:user:direct", "user", "hello of its own"))
    assert "hello of its own" in capsys.readouterr().out
    with pytest.raises(NotDelivered):
        asyncio.run(app._deliver_proactive("bad_key", "user", "msg"))
    with pytest.raises(NotDelivered):
        asyncio.run(app._deliver_proactive("unknown:user:chat", "user", "msg"))

    class Client:
        async def send_message(self, chat_id, text):
            raise ConnectionError("telegram is away")

    class Telegram:
        _client = Client()

    app._telegram = Telegram()
    with pytest.raises(ConnectionError):
        asyncio.run(app._deliver_proactive("telegram:42:9000", "42", "msg"))
    report = asyncio.run(life.deliver("telegram:42:9000", "telegram:42", "42", "msg"))
    assert report == {"via": "telegram", "status": "failed", "error": "ConnectionError"}


# ---------------------------------------------------------------------------
# 8. One engine, many threads
# ---------------------------------------------------------------------------

def test_the_shared_engine_is_changed_by_one_thread_at_a_time():
    engine = EmotionalEngine()
    done = threading.Event()

    def drain():
        engine.drain_energy()
        done.set()

    with engine.lock:                                             # a read-modify-write in progress elsewhere
        worker = threading.Thread(target=drain)
        worker.start()
        assert not done.wait(0.1)
    worker.join(2)
    assert done.is_set()


def test_reads_modify_writes_on_the_one_mood_do_not_overwrite_each_other(tmp_path):
    manager, pipeline = life_pipeline(tmp_path)
    engine = pipeline.engine
    engine.state.energy = 1.0
    threads = [threading.Thread(target=lambda: [pipeline.use_energy(0.0001) for _ in range(500)]) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert engine.state.energy == pytest.approx(1.0 - 8 * 500 * 0.0001, abs=1e-9)


# ---------------------------------------------------------------------------
# 9. Leaving only where something ends the conversation
# ---------------------------------------------------------------------------

def test_leaving_is_no_option_where_nothing_would_end_the_conversation():
    pipeline = hostile_pipeline(Model(), 0.95, 0.9)                # no life runtime is attached
    try:
        result = pipeline.process("So what do you say now", "ann")
        decision = result.debug.turn_decision
        assert not [p for p in decision.proposals if p.kind == "leave"]
        assert result.debug.conversation_left is False
        record = pipeline.study_log.get(pipeline.study_log.latest(person="ann")["entry_id"])["record"]
        assert record.get("conversation_left") is not True
    finally:
        pipeline.close()


# ---------------------------------------------------------------------------
# 10 and 14. The old sweep is gone; leaving waits for the turn that left
# ---------------------------------------------------------------------------

def test_the_unreachable_old_sweep_is_gone():
    assert not hasattr(SessionManager, "_run_proactive")


@pytest.mark.asyncio
async def test_a_conversation_it_left_ends_only_after_that_turn_is_over(tmp_path):
    manager, _ = manager_for(tmp_path)
    try:
        session = await manager.ensure_session("web", "ann", "c1")
        ended = []

        async def end_session():
            ended.append(time.monotonic())

        session.end_session = end_session
        await session._send_lock.acquire()                         # the turn that left is still being saved
        ending = asyncio.create_task(manager._life._end_left("web:ann:c1"))
        await asyncio.sleep(0.2)
        assert ended == [] and not ending.done()
        session._send_lock.release()
        await asyncio.wait_for(ending, timeout=2)
        assert len(ended) == 1
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# 11. The inbox lets delivered messages go
# ---------------------------------------------------------------------------

def test_delivered_inbox_rows_are_kept_recent_and_bounded(tmp_path, monkeypatch):
    from runtime import own_life

    store = LifeStore(own_life_path(str(tmp_path)))
    ids = [store.post("web:ann", "web:ann:c1", f"message {n}", via="inbox") for n in range(INBOX_KEEP + 10)]
    other = store.post("web:bo", "web:bo:c1", "for bo", via="inbox")
    assert store.delivered("web:ann", ids) == INBOX_KEEP + 10

    def count(rel_key):
        return store._run("SELECT COUNT(*) AS n FROM inbox WHERE rel_key = ?", (rel_key,), fetch=True)[0]["n"]

    assert count("web:ann") == INBOX_KEEP and count("web:bo") == 1     # bounded; another's untouched
    late = store.post("web:ann", "web:ann:c1", "later", via="inbox")
    real = own_life.time.time
    monkeypatch.setattr(own_life.time, "time", lambda: real() + own_life.INBOX_KEEP_SECONDS + 60)
    assert store.delivered("web:ann", [late]) == 1
    assert count("web:ann") == 1                                      # older delivered rows are let go
    assert [item["id"] for item in store.waiting("web:bo")] == [other]   # undelivered ones stay


# ---------------------------------------------------------------------------
# 12. Documented Own moments tables match life_sim output
# ---------------------------------------------------------------------------

def _doc_own_moments_tables() -> dict[str, list[list[str]]]:
    """Parse the five 'Own moments' tables from docs/development/phase5-own-life.md."""
    text = (ROOT / "docs/development/phase5-own-life.md").read_text(encoding="utf-8")
    section = text.split("### What it does, by character and state", 1)[1].split("What the table shows:", 1)[0]
    tables: dict[str, list[list[str]]] = {}
    current: str | None = None
    for line in section.splitlines():
        heading = re.match(r"^\*\*(.+?)\*\*$", line.strip())
        if heading:
            current = heading.group(1)
            tables[current] = []
            continue
        if current is None or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells or cells[0] == "State" or set(cells[0]) <= {"-"}:
            continue
        tables[current].append(cells)
    return tables


def test_documented_own_moments_tables_match_life_sim():
    from openrook_tools import life_sim

    doc_tables = _doc_own_moments_tables()
    assert list(doc_tables) == list(life_sim.CHARACTERS)
    for name in life_sim.CHARACTERS:
        expected = [
            [
                row["state"],
                row["without_noise"],
                *(f"{100 * row[action]:.0f}%" for action in life_sim.ACTIONS),
            ]
            for row in life_sim.own_moments(name, wakes=2000, seed=20261201)
        ]
        assert doc_tables[name] == expected, f"Own moments table mismatch for {name}"
