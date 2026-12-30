"""Looking back through learning, the real wake, relationship stores and the owner routes."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
import pytest

import interface.api as api
from config.loader import OpenRookConfig, SoulConfig, configuration_scope
from config.presets import identity_preset
from core.clock import clock
from core.memory.study_log import REDACTED_PERSON, StudyLog, study_log_path
from core.own_life import BACKLOG, EFFORT, LOOK_BACK, Matter, Person, action_of, decide_wake, faded, wake_options
from core.study_record import counterfactual, decide_from_record
from core.willingness import (
    RESEARCH_POLICY_VERSION, STANCE_ACTS, DecisionState, Personality, RelationshipDynamics, RepairEvidence, proposal_terms,
)
from pipeline import CognitivePipeline
from runtime.character_archive import archive_current, restore_archive
from runtime.config import RuntimeConfig
from runtime.learning_reach import HISTORY_EPISODE_CHARS, HISTORY_EPISODES
from runtime.life_history import MATERIAL_IS_DATA, LifeHistoryStore
from runtime.look_back import LOOK_BACK_PROMPT
from runtime.sessions.manager import SessionManager
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers
from tests.support.digests import ScriptedDigest
from tests.support.readings import ReadingBackend, plain

NOW = 1_810_000_000.0
TOPIC = "first accounts"
VIEW = "An account can leave out an important part of what happened."
EXCERPT = "You dismissed what the tide recorder wrote."
LESSON = "The record preserved changes the first account missed."
PERSON = "console:alice"


@pytest.fixture(autouse=True)
def time_at(monkeypatch):
    now = [NOW]
    monkeypatch.setattr(clock, "time", lambda: now[0])
    return now


@pytest.fixture
def cfg(tmp_path):
    return RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN, tools_enabled=False)


def authored():
    soul = SoulConfig(**identity_preset("researcher"))
    soul.interests = []
    soul.opinions = [{"topic": TOPIC, "view": VIEW, "confidence": 0.25}]
    return OpenRookConfig(soul=soul)


class Model(ReadingBackend):
    def __init__(self, direction="more_hostile", *, answer=None, finish="stop"):
        super().__init__(lambda text: plain(text))
        self.direction, self.answer, self.finish = direction, answer, finish
        self.looks = []

    def generate(self, system_prompt, user_message):
        if system_prompt != LOOK_BACK_PROMPT:
            return super().generate(system_prompt, user_message)
        data = json.loads(user_message)
        self.looks.append(data)
        assert MATERIAL_IS_DATA in system_prompt
        # The prompt names each field the data and its episodes carry, so the model guesses none.
        named = set(re.findall(r"[a-z_]+", system_prompt))
        assert set(data) <= named and all(set(episode) <= named for episode in data["episodes"])
        self.last_response_metadata = {"finish_reason": self.finish}
        facts = [{"episode_id": episode["id"], "reading": self.direction, "quotation": EXCERPT,
                  "target_probability": 1.0, "hostile_intent": 0.9 if self.direction == "more_hostile" else 0.02,
                  "intensity": 0.90, "personal_significance": 0.90, "expectation_violation": 0.90,
                  "confidence": 1.0}
                 for episode in data["episodes"]]
        return self.answer(facts) if self.answer else json.dumps({"facts": facts})


async def remember(manager, user="alice", *, trust=0.92, injury=0.30, grievance=0.42):
    session = await manager.ensure_session("console", user, "chat")
    pipe = session.pipeline
    pipe._ensure_bound_user(user)
    profile = pipe.person_profiles.get_or_create(user)
    profile.trust = trust
    pipe.person_profiles.save(profile)
    dynamics = RelationshipDynamics(
        h=injury, r=grievance, scrutiny=0.37, updated_at=clock.time(),
        repair_attempted=(RepairEvidence("prior", "", 0.4, 0.4, 0.16),),
    )
    pipe.relationship_memory.save_dynamics(user, dynamics, 0)
    pipe._refresh_relationship_state(user)
    manager._life.remember(session.session_key, session.rel_key, pipe)
    return pipe


def store_episodes(cfg, person=PERSON, count=3):
    with LifeHistoryStore(cfg) as history:
        for index in range(count):
            text = f"Exchange {index}. {EXCERPT} " + "潮" * HISTORY_EPISODE_CHARS + "Outside the shown passage."
            history.ingest_external_text(
                title="An earlier exchange", text=json.dumps({"dialogue": [{"role": "user", "content": text}]}),
                source_type="conversation_learning_text", source_ref=f"{person}:{index}",
                participants=[person.partition(":")[2]], llm_client=ScriptedDigest([]),
                metadata={"input_mode": "autobiographical", "source_person": person},
            )
        return list(next(item["episodes"] for item in history._history_people() if item["person"] == person))


def learn(cfg, episodes, *, person=PERSON, quote=EXCERPT, lesson=LESSON, domain="opinions", evidence=None):
    ties = [{"person_id": person, "episode_ids": [episode], "evidence": quote} for episode in episodes]
    if ties:
        ties.append(ties[0])
    digest = ScriptedDigest([{
        "domain": domain, "key": TOPIC, "delta": 1.0, "confidence": 1.0, "proposition": VIEW,
        "description": VIEW, "leaning": 1, "evidence": lesson if evidence is None else evidence, "evidence_kind": "interaction",
        "reason": "The account describes what stayed out of its first entry.", "touches_people": ties,
    }])
    with LifeHistoryStore(cfg) as history:
        result = history.ingest_pasted_text(title="A record", text=lesson, llm_client=digest)["development"]
        return history.learning_cycle(result["cycle_id"])


def pending(cfg):
    with LifeHistoryStore(cfg, read_only=True) as history:
        return history.pending_look_backs()


def wake_pipe(manager):
    pipe = manager._life._life_pipeline()
    pipe._draw_source = lambda size: (0.0,) * size
    with pipe.engine.lock:
        pipe.engine.state.bonding = 0.8
    return pipe


def study(cfg, kind):
    with closing(StudyLog(study_log_path(cfg.data_dir))) as log:
        return log.entries(kind=kind, full=True, limit=200)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stood", "absent", "unquoted", "rejected", "style"])
async def test_only_an_accepted_view_change_with_a_stood_tie_becomes_a_matter(cfg, case):
    model = Model()
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            await remember(manager)
            episodes = store_episodes(cfg, count=4)
            cycle = learn(cfg, [] if case == "absent" else episodes,
                          quote="dismissed the correct archive" if case == "unquoted" else EXCERPT,
                          evidence="a claim that does not occur" if case == "rejected" else None,
                          domain="style" if case == "style" else "opinions")
            assert bool(cycle["changes"]) is (case != "rejected")
            assert bool(pending(cfg)) is (case == "stood")
            if case == "rejected":
                assert any(tie["stood"] for tie in cycle["steps"][0]["reach"]["ties"])
            await manager._life.wake()
            wake = study(cfg, "own_activity")[0]["record"]
            assert any(option["kind"] == LOOK_BACK for option in wake["options"]) is (case == "stood")
            if case == "stood":
                data, = model.looks
                assert [episode["id"] for episode in data["episodes"]] == list(reversed(episodes))
                assert len(data["episodes"]) == HISTORY_EPISODES
                assert all(len(episode["text"]) == HISTORY_EPISODE_CHARS for episode in data["episodes"])
                assert data["change"]["before"]["confidence"] == 0.25
                assert data["change"]["after"]["confidence"] > 0.25
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_look_back_price_uses_step_bond_resentment_fading_satiation_and_mood(cfg, time_at):
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=Model)
        try:
            await remember(manager, trust=0.92, injury=0.0, grievance=0.0)
            cycle = learn(cfg, store_episodes(cfg))
            person, = manager._life.people(NOW)[0]
            pipe = wake_pipe(manager)
            matter, = pipe._look_back_matters((person,))
            assert matter.strength == abs(cycle["changes"][0]["size"])
            mood = DecisionState(bonding=0.8)
            me = pipe._load_life_history_context()["developing_self"]
            everyone = Personality.from_self(me)

            def option(*, matter=matter, person=person, state=mood, taken=None):
                return next(prop for prop in wake_options(me, (matter,), (person,), state, tools=False,
                                                         taken_up=taken) if prop.kind == LOOK_BACK)

            close = option()
            assert close.effort == EFFORT[LOOK_BACK] == 0.18
            assert close.character_value > option(person=Person(person.key, person.name, trust=0.1)).character_value
            held = Person(person.key, person.name, trust=0.1, dynamics=RelationshipDynamics(h=0.8, r=0.8))
            assert option(person=held).character_value > option(person=Person(person.key, person.name, trust=0.1)).character_value
            assert dict(proposal_terms(close, everyone, mood))["effort"] > dict(
                proposal_terms(close, everyone, DecisionState(valence=0.3, bonding=0.8)))["effort"]
            manager._life.store.take_up(matter.id, rel_key=PERSON)
            taken = manager._life.store.taken_up(NOW)
            assert option(taken=taken).character_value == pytest.approx(close.character_value / 2)
            # Before willingness-1.14 it needed the energy for it.
            tired = DecisionState(energy=0.17, bonding=0.8)
            assert option(state=tired) == close
            assert all(prop.kind != LOOK_BACK for prop in wake_options(me, (matter,), (person,), tired, tools=False,
                                                                       policy_version="willingness-1.13"))
            time_at[0] += 24 * 3600
            later, = pipe._look_back_matters((person,))
            assert later.strength == faded(matter.strength, 24 * 3600) < matter.strength
            assert manager._life.store.taken_up(time_at[0])[matter.id] < taken[matter.id]

            backlog = Matter("backlog:strong", BACKLOG, "An undigested experience.", 1)
            moment = pipe.begin_wake((backlog,), (person,), taken_up=taken)
            assert moment.action == "reflect" and any(prop.kind == LOOK_BACK for prop in moment.options)
            pipe.end_wake(moment)
            assert decide_from_record(moment.decision.to_dict()).to_dict() == moment.decision.to_dict()
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["more_hostile", "less_hostile", "unchanged"])
async def test_quoted_hindsight_reaches_relationship_and_mood_without_repair_or_scrutiny(cfg, direction):
    model = Model(direction)
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            pipe = await remember(manager)
            wake_pipe(manager)
            before, _ = pipe.relationship_memory.load_dynamics("alice")
            learn(cfg, store_episodes(cfg))
            wake = await manager._life.wake()
            assert wake["action"] == LOOK_BACK and not wake["delivered"]
            assert len(model.looks) == 1
            result = study(cfg, LOOK_BACK)[0]["record"]["look_back"]
            assert all(fact["stood"] and fact["quotation"] == EXCERPT for fact in result["facts"])
            trace = study(cfg, "own_activity")[0]["record"]
            assert [call["phase"] for call in trace["llm_calls"]].count(LOOK_BACK) == 1
            assert "energy_used" not in trace
            after, _ = pipe.relationship_memory.load_dynamics("alice")
            assert before.repair_attempted == after.repair_attempted
            assert before.scrutiny == after.scrutiny == result["before"]["scrutiny"] == result["after"]["scrutiny"]
            trust = pipe.person_profiles.get_or_create("alice").trust
            assert trust == result["after"]["trust"]
            assert pipe.as_person().dynamics == after
            assert after.h == result["after"]["injury"] and after.r == result["after"]["grievance"]
            directions = {"more_hostile": (1, 1, -1, 1, -1), "less_hostile": (-1, -1, 1, -1, 1), "unchanged": (0,) * 5}
            shifts = [result["after"][key] - result["before"][key] for key in ("injury", "grievance", "trust")]
            shifts.extend(result["mood"]["after"][key] - result["mood"]["before"][key] for key in ("arousal", "valence"))
            assert tuple((shift > 0) - (shift < 0) for shift in shifts) == directions[direction]
            assert pending(cfg) == []
            await manager._life.wake()
            assert len(model.looks) == 1
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_quotation_from_another_episode_is_withdrawn_and_cannot_move_state(cfg):
    def ungrounded(facts):
        facts[0]["quotation"] = "Exchange 1."
        del facts[1]["quotation"]
        facts[2]["reading"] = "unchanged"
        return json.dumps({"facts": facts})

    model = Model(answer=ungrounded)
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            pipe = await remember(manager)
            wake_pipe(manager)
            before = pipe.relationship_memory.look_back_state("alice")
            learn(cfg, store_episodes(cfg))
            assert (await manager._life.wake())["action"] == LOOK_BACK
            result = study(cfg, LOOK_BACK)[0]["record"]["look_back"]
            assert result["facts"][0]["quotation"] == "Exchange 1."
            assert [fact.get("reason") for fact in result["facts"]] == ["quotation_not_in_episode"] * 2 + [None]
            assert result["before"] == result["after"] and pipe.relationship_memory.look_back_state("alice") == before
            assert pending(cfg) == []
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cut_off", "finish_reason", "malformed_answer"])
async def test_incomplete_reading_moves_nothing_and_leaves_the_matter(cfg, failure):
    def invalid(facts):
        if failure == "cut_off":
            return '{"facts": [' + json.dumps(facts[0])
        if failure == "malformed_answer":
            facts[-1]["confidence"] = True
        return json.dumps({"facts": facts})

    model = Model(answer=invalid, finish="length" if failure == "finish_reason" else "stop")
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            pipe = await remember(manager)
            wake_pipe(manager)
            before = pipe.relationship_memory.look_back_state("alice")
            learn(cfg, store_episodes(cfg))
            matter, = pending(cfg)
            assert (await manager._life.wake())["action"] == LOOK_BACK
            result = study(cfg, LOOK_BACK)[0]["record"]["look_back"]
            assert result["reason"] == ("malformed_answer" if failure == "malformed_answer" else "cut_off")
            assert result["before"] == result["after"] and result["mood"]["before"] == result["mood"]["after"]
            assert pipe.relationship_memory.look_back_state("alice") == before
            assert pending(cfg) == [matter]
            assert manager._life.store.taken_up(NOW)[matter["id"]] == 1
            assert len(model.looks) == 1
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_a_retry_after_a_failed_study_write_publishes_without_applying_twice(cfg, monkeypatch):
    model = Model()
    real_note = StudyLog.note
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            pipe = await remember(manager)
            wake_pipe(manager)
            learn(cfg, store_episodes(cfg))

            def skip_look_back(log, **kwargs):
                return "" if kwargs["kind"] == LOOK_BACK else real_note(log, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(StudyLog, "note", skip_look_back)
                assert (await manager._life.wake())["action"] == LOOK_BACK
            after = pipe.relationship_memory.look_back_state("alice")
            assert len(model.looks) == 1 and len(pending(cfg)) == 1
            assert study(cfg, LOOK_BACK) == []
            assert (await manager._life.wake())["action"] == LOOK_BACK
            assert len(model.looks) == 1 and pipe.relationship_memory.look_back_state("alice") == after
            assert pending(cfg) == [] and len(study(cfg, LOOK_BACK)) == 1
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_wipe_keeps_a_wake_with_two_redacted_look_backs_replayable(cfg, tmp_path, monkeypatch):
    other = "console:alicex"
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=Model)
        cfg_path = tmp_path / "runtime_config.yaml"
        cfg.write_yaml(str(cfg_path))
        monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(cfg_path))
        monkeypatch.setattr(api, "_session_manager", manager)
        monkeypatch.setattr(api, "_pipeline_override", None)
        try:
            # The first look-back with Alice bears on the largest change. Alicex is trusted more, so the two come
            # close enough for chance to decide between them.
            await remember(manager, trust=0.5, injury=0.0, grievance=0.0)
            await remember(manager, "alicex", injury=0.0, grievance=0.0)
            episodes = store_episodes(cfg)
            learn(cfg, episodes)
            learn(cfg, store_episodes(cfg, other, count=1), person=other,
                  lesson="Another document reported a missing page.")
            learn(cfg, episodes, lesson="A later correction named the original gaps in the entry.")

            # Without chance the first of Alice's two would be taken. The draws let Alicex win.
            wake_pipe(manager)._draw_source = lambda size: (
                (0.0,) * STANCE_ACTS + (-1.0, 1.0, -1.0) + (0.0,) * (size - STANCE_ACTS - 3)
            )
            assert (await manager._life.wake())["action"] == LOOK_BACK
            before, = study(cfg, "own_activity")
            record = before["record"]
            matters = [m for m in record["agenda"] if m["kind"] == LOOK_BACK]
            first, _ = [m for m in matters if m["person"] == f"{PERSON}:chat"]
            chosen, = [m for m in matters if m["person"] == f"{other}:chat"]
            chosen_id = f"own:look_back:{chosen['id']}"
            assert record["decision"]["selected_intention"]["id"] == chosen_id
            assert before["counterfactual"]["without_noise"]["selected_intention"] == f"own:look_back:{first['id']}"

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                response = await client.delete("/v1/users/console/alice", headers=owner_headers())
                assert response.status_code == 200, response.text
                kept, = study(cfg, "own_activity")
                assert kept["entry_id"] == before["entry_id"]
                scrubbed = kept["record"]
                redacted = [m["id"] for m in scrubbed["agenda"]
                            if m["kind"] == LOOK_BACK and m["person"] == REDACTED_PERSON]
                assert redacted == [REDACTED_PERSON, f"{REDACTED_PERSON}:2"]
                assert chosen in scrubbed["agenda"]
                assert {opt["id"] for opt in scrubbed["options"]} == {
                    f"own:look_back:{redacted[0]}", f"own:look_back:{redacted[1]}", chosen_id,
                }
                decision = scrubbed["decision"]
                assert decision["selected_intention"] == record["decision"]["selected_intention"]
                replayed = decide_from_record(decision)
                assert replayed.to_dict() == decision
                assert counterfactual(replayed) == kept["counterfactual"]

                response = await client.delete("/v1/users/console/alice", headers=owner_headers())
                assert response.status_code == 404, response.text
                assert study(cfg, "own_activity") == [kept]
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_archive_restart_and_real_person_wipe_cover_pending_and_reviewed_episodes(cfg, tmp_path, monkeypatch):
    model = Model()
    with configuration_scope(authored()):
        manager = SessionManager(cfg, backend_factory=lambda: model)
        try:
            alice = await remember(manager)
            episodes = store_episodes(cfg)
            learn(cfg, episodes)
            wake_pipe(manager)
            assert (await manager._life.wake())["action"] == LOOK_BACK
            first = study(cfg, LOOK_BACK)[0]
            after = alice.relationship_memory.look_back_state("alice")
            assert pending(cfg) == []
            await remember(manager, "alicex")
            other_episode = store_episodes(cfg, "console:alicex", count=1)
            learn(cfg, other_episode, person="console:alicex", lesson="Another document reported a missing page.")
            learn(cfg, episodes, lesson="A later correction named the original gaps in the entry.")
            assert {item["person"] for item in pending(cfg)} == {PERSON, "console:alicex"}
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
            session = await manager.ensure_session("console", "alice", "chat")
            ledger = session.pipeline.relationship_memory
            assert ledger.look_back_state("alice") == after
            assert ledger.look_back_result("alice", first["entry_id"]) == first["record"]["look_back"]
            assert len(model.looks) == 1
            assert first["entry_id"] not in {item["id"] for item in pending(cfg)}
            assert study(cfg, LOOK_BACK) == [first]
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                assert (await client.get("/study/development")).status_code == 401
                response = await client.get("/study/development", headers=owner_headers())
                assert response.status_code == 200 and response.json()["look_backs"][0]["entry_id"] == first["entry_id"]
                response = await client.delete("/v1/users/console/alice", headers=owner_headers())
                assert response.status_code == 200, response.text
                assert response.json()["deleted"]
                response = await client.get("/study/development", headers=owner_headers())
                assert response.json()["look_backs"] == []
                assert (await client.get("/study/entries/" + first["entry_id"], headers=owner_headers())).status_code == 404
            assert {item["person"] for item in pending(cfg)} == {"console:alicex"}
            assert study(cfg, LOOK_BACK) == []
            assert not Path(cfg.user_data_dir(PERSON)).is_dir()
            with LifeHistoryStore(cfg) as history:
                assert [row[0] for row in history._conn.execute("SELECT person FROM learning_look_backs")] == ["console:alicex"]
            assert not any(PERSON + ":chat" in json.dumps(entry) for entry in study(cfg, "own_activity"))
        finally:
            await manager.shutdown()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def earlier_wake(version):
    state = DecisionState(energy=0.85, bonding=0.65, arousal=0.64)
    backlog = Matter("backlog:other", BACKLOG, "An undigested experience.", 1.0)
    person = Person("console:earlier:chat", "earlier", RelationshipDynamics(h=0.2, r=0.7), 0.7, reachable=False)
    options = wake_options({}, (backlog,), (person,), state, tools=False, taken_up={backlog.id: 0.3},
                           policy_version=version)
    return decide_wake(Personality(), state, options, character_seed=72, turn_id="wake:8", policy_version=version)


def research_snapshot(root):
    cfg = RuntimeConfig(data_dir=str(root), research_mode=True, research_birth_policy="uncommitted", tools_enabled=False)
    text = "I compared the two surviving copies."
    backend = ReadingBackend({text: plain(text)}, drafts=["I can see both accounts."])
    cfg_path = root / "person.db"
    with configuration_scope(authored()):
        root.mkdir(parents=True, exist_ok=True)
        pipe = CognitivePipeline(backend, db_path=str(cfg_path), runtime_config=cfg)
        try:
            turn = pipe.process(text, "alice")
            moment, _ = pipe.own_moment("alice", people=())
            study_turn = pipe.study_log.latest(kind="chat_turn", person="alice")
            study_wake = pipe.study_log.latest(kind="own_activity")
            reading = ScriptedDigest([])
            with LifeHistoryStore(cfg) as history:
                history.ingest_pasted_text(title="Old records", text=LESSON, llm_client=reading)
                development = history.development_view()
                tables = [row[0] for row in history._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            with closing(sqlite3.connect(cfg_path)) as connection:
                person_tables = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            return {
                "decision": digest(turn.debug.turn_decision.to_dict()),
                "wake": digest(moment.decision.to_dict()),
                "prompts": [digest(call) for call in [*backend.calls, *reading.inputs]],
                "shapes": digest({
                    "chat": sorted(study_turn["record"]), "wake": sorted(study_wake["record"]),
                    "development": sorted(development), "history_tables": sorted(tables),
                    "person_tables": sorted(person_tables),
                }),
            }
        finally:
            pipe.close()


def test_earlier_wakes_replay_to_their_head_records():
    for version, expected in HEAD_WAKES.items():
        decision = earlier_wake(version)
        record = decision.to_dict()
        assert digest(record) == expected and decide_from_record(record).to_dict() == record
        assert action_of(decision) == "reflect"
        person = Person("earlier", "earlier", trust=0.9, reachable=False)
        matter = Matter("look_back:1", LOOK_BACK, "A changed view.", 1.0, person=person.key)
        options = wake_options({}, (matter,), (person,), DecisionState(), tools=False, policy_version=version)
        assert not any(option.kind == LOOK_BACK for option in options)


def test_research_prompts_and_shapes_match_head(tmp_path):
    assert research_snapshot(tmp_path) == HEAD_RESEARCH


# Captured with production modules imported from git show HEAD:<path>.
HEAD_WAKES = {
    "willingness-1.11": "d4108d0ec601074d136a1be0eef9e2e3ba34f839d732c28fb0e0cc63dc80f8c2",
    RESEARCH_POLICY_VERSION: "73dfaf2048872226dd33d9f5de9420a70f02d22c97ec90d9df25578966f8cd2b",
}
HEAD_RESEARCH = {
    "decision": "5357494f64fc15fa93b203ed6794a3350aeedbcb9f6bd035b1fbbdbb27f9f4bc",
    "wake": "a050870aec2eada1b374bda44a4933aec9e7c15dfc12b110b7d5083e91eeb257",
    "prompts": [
        "b00d6e447789ecb596ed63c1de8b923719d3e88247c0249d5faeac7c19dd2f45",
        "74a510a5a826a19c0acd582fbb58d77e05eec6597339f7f11c4011284d6b702a",
        "2de23b348677d6ce1e8876ff898edc87f3e758b8607bb9638c947bb9228b0709",
    ],
    "shapes": "cd2a7836b73049c03d765b09bd9f67531edc0c0e44eae4add9729e39bf7abcff",
}
