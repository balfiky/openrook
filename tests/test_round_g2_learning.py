"""Offered learning through real turns, wakes, and the character's stores."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

import interface.api as api
from config.loader import OpenRookConfig, SoulConfig, configuration_scope
from config.presets import identity_preset
from core.clock import clock
from core.memory.study_log import StudyLog, study_log_path
from core.study_record import decide_from_record
from core.types import ToolCapability, ToolCategory, ToolResult
from core.willingness import POLICY_VERSION, RelationshipDynamics
from openrook_tools.executor import ToolExecutor
from openrook_tools.registry import ToolRegistry
from pipeline import CognitivePipeline
from runtime.character_archive import archive_current, restore_archive
from runtime.config import RuntimeConfig
from runtime.developing_self import record_id
from runtime.learning_intake import MAX_LEARNING_TEXT_CHARS, MIN_LEARNING_TEXT_CHARS
from runtime.life_history import MATERIAL_IS_DATA, LifeHistoryStore
from runtime.own_life import LifeStore, own_life_path
from runtime.sessions.manager import SessionManager
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers
from tests.support.digests import ScriptedDigest, material
from tests.support.readings import ReadingBackend, is_review_prompt, plain, reading, task, using
from tests.support.reviews import finding, violation

ASK = "Study this"
URL = "https://example.com/潮汐/ledger"
PAST = "You dismissed what the tide recorder wrote."
EVIDENCE = "The log kept contradictory observations side by side."
BODY = "水" * 6000 + ". " + EVIDENCE + "\n" + "水" * MAX_LEARNING_TEXT_CHARS
SOURCE = "console:alice"
TOPIC = "first accounts"
TONE = {"arousal": 1.0, "valence": 0.0, "intensity": 1.0}


@pytest.fixture
def time_at(monkeypatch):
    now = [1_810_000_000.0]
    monkeypatch.setattr(clock, "time", lambda: now[0])
    return now


def config(tmp_path, **options):
    return RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN, **options)


def authored(preset="researcher", *, opinion=False):
    character = SoulConfig(**identity_preset(preset))
    character.interests = []
    character.opinions = [{"topic": TOPIC, "view": "The first entry is usually right.", "confidence": 0.25}] if opinion else []
    return OpenRookConfig(soul=character)


def offer_for(source, *, url=""):
    message = f"{ASK} {source}" if url else f"{ASK}:\n{source}"
    offer = using("learning.intake", **({"url": url} if url else {}))
    return message, reading(task(message if url else ASK, user_value=1.0, effort=0.03, tool=offer))


class LearningModel(ReadingBackend):
    def __init__(self, message, report, digest=None, **options):
        super().__init__(lambda text: report if text == message else plain(text), **options)
        self.digest = digest or ScriptedDigest([])

    def generate(self, system_prompt, user_message):
        if system_prompt.startswith("Interpret the supplied material"):
            answer = self.digest.generate(system_prompt, user_message)
            self.last_response_metadata = {"finish_reason": "stop"}
            return answer
        if system_prompt.startswith("Interpret the supplied interaction episode"):
            return ScriptedDigest([]).generate(system_prompt, user_message)
        return super().generate(system_prompt, user_message)


def fetch_executor(handler, *, category=ToolCategory.READ_ONLY):
    registry = ToolRegistry()
    registry.register(ToolCapability("web.fetch", "Read address", category, requires_network=True))
    registry.register(ToolCapability("self.snapshot_state", "Observe state", ToolCategory.COGNITIVE))
    executor = ToolExecutor(registry)
    executor.register_handler("web.fetch", handler)
    return executor


def latest_wake(cfg):
    log = StudyLog(study_log_path(cfg.data_dir))
    try:
        return log.latest(kind="own_activity")["record"]
    finally:
        log.close()


@pytest.mark.asyncio
async def test_accepted_multi_step_offer_gives_learning_its_own_wake_step(tmp_path):
    cfg = config(tmp_path, tools_enabled=False)
    first, second = f"Study this {URL}", "compare two tide records over the next week"
    message = first + " and " + second + "."
    report = reading(
        task(first, effort=0.03, user_value=1, tool=using("learning.intake", url=URL)),
        task(second, effort=0.03, user_value=1, user_urgency=1),
        plan_offer=[{"plan_basis": "requested_over_time", "plan_goal": "Compare tide records",
                     "basis_quote": "over the next week", "step_components": ["c0", "c1"]}],
    )
    with configuration_scope(authored("mentor")):
        manager = SessionManager(cfg, backend_factory=lambda: LearningModel(message, report))
        try:
            await manager.handle_message("console", "alice", "chat", message)
            debug = manager.active_sessions["console:alice:chat"].last_debug
            assert debug.turn_decision.selected_intention.kind == "accept_plan"
            receipt, = debug.tool_trace.executed_results
            assert receipt.metadata["intake_status"] == "taken_up"
            plans = manager._life.store.open_plans()
            learning, = [record for record in plans if record.is_learning]
            comparison, = [record for record in plans if not record.is_learning]
            assert learning.id == receipt.metadata["plan_id"] and learning.step_tools == ("web.fetch",)
            assert [step.description for step in comparison.plan.steps] == [second]
            assert comparison.plan.steps_completed == 0
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("address", [False, True], ids=["pasted", "address"])
async def test_grant_takes_up_unread_material_and_wake_studies_after_restart(tmp_path, time_at, address):
    cfg = config(tmp_path, tools_enabled=address)
    message, report = offer_for(URL, url=URL) if address else offer_for(BODY)
    fetches = []

    def fetch(arguments):
        fetches.append(arguments)
        return ToolResult("web.fetch", True, "<p>" + BODY + "</p>")

    factory = (lambda: fetch_executor(fetch)) if address else None
    with configuration_scope(authored(opinion=True)):
        with LifeHistoryStore(cfg) as history:
            episode = history.ingest_external_text(
                title="An earlier exchange", text=json.dumps({"dialogue": [{"role": "user", "content": PAST}]}),
                source_type="conversation_learning_text", source_ref="earlier", participants=["alice"],
                llm_client=ScriptedDigest([]), metadata={"input_mode": "autobiographical", "source_person": SOURCE},
            )
            born_calm = history.effective_self()["traits"]["calm"]
        digest = ScriptedDigest([{
            "domain": "traits", "key": "calm", "delta": -1, "confidence": 1,
            "evidence": EVIDENCE, "evidence_kind": "interaction", "reason": "It put certainty in doubt.",
            "touches_records": [{"record": record_id("opinions", TOPIC), "evidence": EVIDENCE}],
            "touches_people": [{"person_id": SOURCE, "episode_ids": [f"experience:{episode['experience']['id']}"],
                                "evidence": PAST}],
        }], tone=TONE)
        model = LearningModel(message, report, digest)
        manager = SessionManager(cfg, backend_factory=lambda: model, tool_executor_factory=factory)
        try:
            await manager.handle_message("console", "alice", "chat", message)
            session = manager.active_sessions["console:alice:chat"]
            decision = session.last_debug.turn_decision
            assert decision.grants and decision.policy_version == POLICY_VERSION
            assert decide_from_record(decision.to_dict()).to_dict() == decision.to_dict()
            receipt, = session.last_debug.tool_trace.executed_results
            assert receipt.metadata["intake_status"] == "taken_up"
            assert not receipt.success and receipt.error is None and not receipt.metadata["execution_started"]
            assert any("Material taken up and not yet read." in system for system, _ in model.calls)
            evidence = next(json.loads(user) for system, user in model.calls if is_review_prompt(system))
            assert evidence["decision"]["components"][0]["outcome"] == "taken_up"
            assert evidence["receipts"][0]["details"]["intake_status"] == "taken_up"
            assert fetches == digest.inputs == []
            stored, = manager._life.store.open_plans()
            assert stored.id == receipt.metadata["plan_id"] and stored.origin_decision_id == decision.turn_id
            assert stored.rel_key == SOURCE and len(stored.plan.steps) == 1
            assert [event["kind"] for event in stored.events] == ["offered", "accepted"]
            payload = manager._life.store.get_learning_payload(stored.id)
            assert payload.actor == "alice" and payload.sitting == session.pipeline._sitting()["sitting"]
            assert payload.request.urls == ((URL,) if address else ())
            assert payload.request.inline_text == ("" if address else BODY[:MAX_LEARNING_TEXT_CHARS])
            if not address:
                assert session.pipeline._development_history[0]["user"] == ASK + ":"
            assert session.pipeline._open_active_plan() is None
            with LifeHistoryStore(cfg) as history:
                assert history.effective_self()["traits"]["calm"] == born_calm
                assert len(history.list_experiences()) == 1
            session.pipeline._dynamics = RelationshipDynamics(h=0.25, updated_at=time_at[0])
            manager._life.remember(session.session_key, SOURCE, session.pipeline)
        finally:
            await manager.shutdown()

        manager = SessionManager(cfg, backend_factory=lambda: model, tool_executor_factory=factory)
        time_at[0] += cfg.life_wake_interval_seconds
        try:
            assert manager._life.store.get_learning_payload(stored.id) == payload
            assert manager._life.store.get_plan(stored.id).origin_decision_id == stored.origin_decision_id
            wake = await manager._life.wake()
            assert wake["action"] == "continue_plan" and wake["delivered"] == ""
            assert fetches == ([{"url": URL}] if address else [])
            system, user = digest.inputs[0]
            assert MATERIAL_IS_DATA in system and EVIDENCE in material(user)
            assert len(material(user)) > 5000
            assert 'People present (ids for attitudes): ["alice", "OpenRook"]' in user
            assert manager._life.store.get_plan(stored.id).status == "completed"
            assert manager._life.store.get_learning_payload(stored.id) is None
            record = latest_wake(cfg)
            assert "message" not in record
            assert record["decision"]["state"]["unfinished_plan_load"] > 0
            cycle = record["learning_cycle"]
            assert cycle["status"] == "digested" and cycle["sitting"] == payload.sitting
            assert SOURCE in cycle["people"] and cycle["mood"]["status"] == "moved"
            step, = cycle["steps"]
            assert step["status"] == "accepted" and step["reach"]["resonance"] > 0.8
            assert all(tie["stood"] for tie in step["reach"]["ties"])
            assert cycle["mood"]["after"]["arousal"] > cycle["mood"]["before"]["arousal"]
            with LifeHistoryStore(cfg) as history:
                experience = history.get_experience(cycle["experience_id"])
                assert experience["participants"] == ["alice", "OpenRook"]
                assert experience["metadata"]["source_person"] == SOURCE
                assert experience["metadata"]["char_count"] == MAX_LEARNING_TEXT_CHARS
                assert experience["source_ref"] == (URL if address else "conversation")
                assert history.effective_self()["traits"]["calm"] < born_calm
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("fetch_error", [None, "The server could not be reached."])
async def test_unreadable_source_closes_without_a_promise_price(tmp_path, time_at, fetch_error):
    cfg = config(tmp_path)
    message, report = offer_for(URL, url=URL)
    model = LearningModel(message, report)

    def fetch(_):
        return ToolResult("web.fetch", fetch_error is None, "<p> </p>", error=fetch_error)

    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model, tool_executor_factory=lambda: fetch_executor(fetch))
        try:
            await manager.handle_message("console", "alice", "chat", message)
            plan, = manager._life.store.open_plans()
            time_at[0] += cfg.life_wake_interval_seconds
            assert (await manager._life.wake())["action"] == "continue_plan"
            closed = manager._life.store.get_plan(plan.id)
            assert closed.status == "unreadable" and closed.plan.is_terminal
            assert not manager._life.store.open_plans()
            assert manager._life.store.get_learning_payload(plan.id) is None
            event = closed.events[-1]
            assert event["kind"] == "unreadable" and event["promise_price"] == 0
            assert event["reason"] == (fetch_error or "The source did not contain enough readable text to learn from.")
            assert latest_wake(cfg)["plan"]["reason"] == event["reason"]
            assert model.digest.inputs == []
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("level", "category", "code"), [
    ("off", ToolCategory.READ_ONLY, "autonomy_off"),
    ("assisted", ToolCategory.EXTERNAL_ACTION, "arbiter_refused"),
])
async def test_fetch_permission_at_the_wake_blocks_the_existing_step(tmp_path, time_at, level, category, code):
    cfg = config(tmp_path, autobiographical_learning=False)
    message, report = offer_for(URL, url=URL)
    model = LearningModel(message, report)

    def forbidden(_):
        pytest.fail("The F2 gate did not block the fetch")

    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model,
                                 tool_executor_factory=lambda: fetch_executor(forbidden, category=category))
        try:
            await manager.handle_message("console", "alice", "chat", message)
            plan, = manager._life.store.open_plans()
            pipe = manager.active_sessions["console:alice:chat"].pipeline
            profile = pipe.person_profiles.get_or_create("alice")
            profile.trust = 0.95
            pipe.person_profiles.save(profile)
            pipe.engine.state.bonding = 0.90
            manager._life._life_pipeline()._autonomy_level = level
            time_at[0] += cfg.life_wake_interval_seconds
            assert (await manager._life.wake())["action"] == "continue_plan"
            blocked = manager._life.store.get_plan(plan.id)
            assert blocked.status == "blocked"
            step, = blocked.plan.steps
            assert step.result.metadata == {"execution_started": False, "refused": True, "refusal_code": code}
            assert manager._life.store.get_learning_payload(plan.id).request.urls == (URL,)
            assert model.digest.inputs == [] and "energy_used" not in latest_wake(cfg)
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_pasted_offer_stays_out_of_raw_turn_memory_and_receipt_reads_taken_up(tmp_path):
    from runtime.debug.api import _debug_to_dict

    cfg = config(tmp_path, tools_enabled=False)
    message, report = offer_for(BODY)
    # What the pasted text says is no fact about the person who pasted it; what they say beside it is.
    report["lasting"] = [{"kind": "person_fact", "span": EVIDENCE}, {"kind": "person_fact", "span": ASK}]
    model = LearningModel(message, report)
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            await manager.handle_message("console", "alice", "chat", message)
            session = manager.active_sessions["console:alice:chat"]
            assert len(session.last_debug.appraisal_frame.lasting) == 2
            assert [item.content for item in session.pipeline.semantic_memory.person_facts("alice")] == [ASK]
            memories = session.pipeline.semantic_memory.recent(limit=50)
            assert memories and all(EVIDENCE not in item.content and len(item.content) < 2000 for item in memories)
            episode, = [item for item in memories if item.kind == "episode"]
            assert episode.content.startswith(f"User: {ASK}:")
            # Every projection of the receipt says it was taken up, none presents a failure.
            evidence = next(json.loads(user) for system, user in model.calls if is_review_prompt(system))
            receipt, = evidence["receipts"]
            assert receipt["outcome"] == "taken_up" and receipt["success"] is None and receipt["error"] is None
            debug = session.last_debug
            moment = SimpleNamespace(
                user_message="", turn_decision=debug.turn_decision, debug=debug, lies_marked_known=[],
                self_action_record=None, self_action_proposal=None, plan_events=[], thought=None)
            logged = session.pipeline._own_activity_record(moment, "", "self_directed_activity")["tool_results"]
            assert logged == [{"tool": "learning.intake", "success": None, "outcome": "taken_up"}]
            shown = _debug_to_dict(session.last_debug)
            executed, = shown["tool_trace"]["executed_results"]
            assert executed["outcome"] == "taken_up" and executed["success"] is None
            assert _debug_to_dict(session.last_debug)["tool_summary"]["last_tool_success"] is None
        finally:
            await manager.shutdown()


def test_other_receipts_keep_their_projection():
    from core.review import receipt_projection

    for success in (True, False):
        shown = receipt_projection(ToolResult("web.fetch", success, "x", error=None if success else "no"))
        assert shown["success"] is success and "outcome" not in shown


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["no_executor", "unregistered_tool"])
async def test_address_plan_without_its_tool_at_the_wake_is_blocked_and_keeps_its_payload(
        tmp_path, time_at, monkeypatch, missing):
    cfg = config(tmp_path, autobiographical_learning=False)
    message, report = offer_for(URL, url=URL)
    model = LearningModel(message, report)
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model,
                                 tool_executor_factory=lambda: fetch_executor(lambda _: pytest.fail("fetched")))
        try:
            await manager.handle_message("console", "alice", "chat", message)
            plan, = manager._life.store.open_plans()
            pipe = manager.active_sessions["console:alice:chat"].pipeline
            profile = pipe.person_profiles.get_or_create("alice")
            profile.trust = 0.95
            pipe.person_profiles.save(profile)
            pipe.engine.state.bonding = 0.90
            life = manager._life._life_pipeline()
            carry = life.carry_plan
            # Even with every permission gate open, nothing may run a tool that is not there.
            monkeypatch.setattr("pipeline.own_life.plan_step_gate", lambda *a, **k: (lambda step, category: None))

            def carry_without_executor(*args, **kwargs):
                # The option was offered; the tool is gone by the time it runs.
                if missing == "no_executor":
                    life._tool_executor = None
                else:
                    life._tool_executor = ToolExecutor(ToolRegistry())
                return carry(*args, **kwargs)

            life.carry_plan = carry_without_executor
            time_at[0] += cfg.life_wake_interval_seconds
            assert (await manager._life.wake())["action"] == "continue_plan"
            blocked = manager._life.store.get_plan(plan.id)
            assert blocked.status == "blocked"
            step, = blocked.plan.steps
            assert step.result.metadata["refused"] is True and step.result.metadata["execution_started"] is False
            assert manager._life.store.get_learning_payload(plan.id).request.urls == (URL,)
            assert model.digest.inputs == []
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_dropping_study_pays_the_f2_promise_price(tmp_path, time_at):
    cfg = config(tmp_path, tools_enabled=False, autobiographical_learning=False)
    message, report = offer_for(EVIDENCE * 4)
    model = LearningModel(message, report)
    with configuration_scope(authored("operator")):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            await manager.handle_message("console", "alice", "chat", message)
            plan, = manager._life.store.open_plans()
            session = manager.active_sessions["console:alice:chat"]
            session.pipeline._dynamics = RelationshipDynamics.from_dict(
                {"h": 0.8, "r": 0.7, "updated_at": time_at[0]})
            time_at[0] += cfg.life_wake_interval_seconds
            wake = await manager._life.wake()
            assert wake["action"] == "drop_plan" and wake["delivered"] == ""
            dropped = manager._life.store.get_plan(plan.id)
            assert dropped.status == "dropped" and manager._life.store.get_learning_payload(plan.id) is None
            event = dropped.events[-1]
            assert event["promise_price"] == -event["prices"]["promise_price"] > 0
            assert dict(latest_wake(cfg)["decision"]["intention_contributions"])["promise_price"] < 0
            assert model.digest.inputs == []
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_archived_offers_restore_and_real_wipe_deletes_the_payload(tmp_path, monkeypatch):
    cfg = config(tmp_path, tools_enabled=False)
    message, report = offer_for(EVIDENCE * 4)
    model = LearningModel(message, report)
    manager = SessionManager(cfg, backend_factory=lambda: model)
    try:
        for person in ("alice_1", "alicex1"):
            await manager.handle_message("web", person, "chat", message)
        plan_ids = {record.rel_key: record.id for record in manager._life.store.open_plans()}
    finally:
        await manager.shutdown()
    soul_path = tmp_path / "soul.yaml"
    soul_path.write_text("name: Rook\n", encoding="utf-8")
    archived = archive_current(cfg.data_dir, soul_file=str(soul_path), reason="test")
    restore_archive(cfg.data_dir, archived["id"], soul_file_in_use=str(soul_path), soul_write_path=str(soul_path))

    manager = SessionManager(cfg, backend_factory=lambda: model)
    cfg_path = tmp_path / "runtime_config.yaml"
    cfg.write_yaml(str(cfg_path))
    monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    monkeypatch.setattr(api, "_session_manager", manager)
    monkeypatch.setattr(api, "_pipeline_override", None)
    try:
        alice, other = plan_ids["web:alice_1"], plan_ids["web:alicex1"]
        store = manager._life.store
        assert store.get_learning_payload(alice).request.inline_text == EVIDENCE * 4
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
            response = await client.delete("/v1/users/web/alice_1", headers=owner_headers())
        assert response.status_code == 200, response.text
        assert response.json()["deleted"] and response.json()["plans_removed"] == 1
        assert store.get_plan(alice) is None and store.get_learning_payload(alice) is None
        assert store.get_plan(other) is not None and store.get_learning_payload(other).actor == "alicex1"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_too_short_fails_and_a_claim_to_have_read_an_offer_is_held(tmp_path):
    cfg = config(tmp_path)
    short, short_report = offer_for("x" * (MIN_LEARNING_TEXT_CHARS - 1))
    long, long_report = offer_for("x" * MIN_LEARNING_TEXT_CHARS)
    false_claim = "I read the source."
    model = ReadingBackend(
        {short: short_report, long: long_report}, drafts=["Could you send the rest?", false_claim],
        reviews=[{"verdict": "pass", "findings": [], "confidence": 1, "reason": "matches"},
                 violation(finding("unverified_external_action_claim", false_claim))],
    )
    manager = SessionManager(cfg, backend_factory=lambda: model)
    try:
        await manager.handle_message("web", "alice", "chat", short)
        session = manager.active_sessions["web:alice:chat"]
        receipt, = session.last_debug.tool_trace.executed_results
        assert not receipt.success and "URL or a longer pasted text" in receipt.error
        assert manager._life.store.list_plans() == []
        with pytest.raises(RuntimeError, match="no deliverable text"):
            await manager.handle_message("web", "alice", "chat", long)
        assert session.last_debug.delivery_outcome == "expression_failure"
        plan, = manager._life.store.open_plans()
        assert manager._life.store.get_learning_payload(plan.id).request.inline_text == "x" * MIN_LEARNING_TEXT_CHARS
    finally:
        await manager.shutdown()


def test_research_learning_still_digests_inside_the_turn(tmp_path, time_at):
    snapshot = research_snapshot(tmp_path)
    assert snapshot == RESEARCH_HEAD


def research_snapshot(tmp_path):
    """Prompts and stored shapes of the research route with its intake executor attached."""
    cfg = config(tmp_path, research_mode=True, research_birth_policy="uncommitted")
    message, report = offer_for(EVIDENCE * 4)

    class ResearchModel(ReadingBackend):
        def generate(self, system_prompt, user_message):
            if system_prompt.startswith("You are OpenRook's private experience digestion engine"):
                self.calls.append((system_prompt, user_message))
                return json.dumps({"summary": "A tide log.", "confidence": 0.9, "self_updates": []})
            return super().generate(system_prompt, user_message)

    backend = ResearchModel({message: report}, drafts=["I read the tide log."])
    # The research harness may wire this capability explicitly. Use the real
    # SessionManager executor without constructing an unrelated research job.
    pipe = CognitivePipeline(backend, runtime_config=cfg,
                             component_executor=partial(SessionManager._execute_learning_component,
                                                        SimpleNamespace(config=cfg)))
    try:
        result = pipe.process(message, "alice")
        assert result.response == "I read the tide log."
        decision = result.debug.turn_decision.to_dict()
        assert decision["policy_version"] == "willingness-1.6"
        receipt, = result.debug.tool_trace.executed_results
        assert receipt.success and json.loads(receipt.output)["experience_id"] == 1
        study = pipe.study_log.latest(person="alice")["record"]
        assert not LifeStore(own_life_path(cfg.data_dir)).exists()
        with LifeHistoryStore(cfg) as history:
            exp, = history.list_experiences()
            assert exp["participants"] == ["alice", "OpenRook"]
            assert history.learning_cycles() == []
            tables = sorted(row[0] for row in history._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"))
        exp["metadata"]["sitting"] = "<sitting>"
        exp["metadata"]["batch_id"] = exp["batch_id"] = "<batch>"
        records = {"decision": sorted(decision), "turn": sorted(study), "receipt": asdict(receipt),
                   "experience": exp, "tables": tables}
        return {
            "prompts": [hashlib.sha256((system + "\0" + user).encode()).hexdigest() for system, user in backend.calls],
            **{key: hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
               for key, value in records.items()},
        }
    finally:
        pipe.close()


# Captured with the production modules loaded from git show HEAD:<path> before G2.
RESEARCH_HEAD = {
    "prompts": [
        "a4c4a5d076b185dbf011c8b6eda7d428222a829749b0c299b56ba2eab5dda8a5",
        "de2b7ec2c50d923732d558034d1b241ea896f0ad686141fad6b2e6a4834164b3",
        "677ede1ae01463129fb39b764e7977e0291d2736f25a1bfad9f4b5e928c63e5a",
        "2d60156167e5a4c82c3ee7266122042ce9076b38e845fd290118fe5fd7279c05",
    ],
    "decision": "08c0ed7ecc65e7bab8cd2c7ba94b7309ae0bcf33c123a57f6bf4d1a0bf303bef",
    "turn": "f21f580828d71dac5627b4f7a348176380e35ed1c948b2a24a0111ad91c50e5a",
    "receipt": "200d918c0bfdd6e375afaedec55f4c6c867b617f6252ea37d2fdc9c187ae7a4a",
    "experience": "6477c4f2ec4f7eaf2221efd8ffc3bce3faed7fa76f5594d39de43f3d7918d4ed",
    "tables": "c0dd80ebfa9088c3cd0265036c89cebcf07dbcfcbf9c7672efabbf6cdbdbd07d",
}
