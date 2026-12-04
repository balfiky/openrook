"""The owner's study log: store, counterfactual, migration, owner-only access, prompt isolation."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import interface.api as interface_api
from core.memory.relationship import RelationshipMemory
import core.memory.study_log as study_module
from core.memory.study_log import StudyLog, study_log_path
from core.study_record import counterfactual
from core.types import RelationshipEvent
from core.willingness import (
    DecisionState, Perception, Personality, RelationshipDynamics, RequestComponent, decide,
)
from interface.api import app, set_pipeline, set_session_manager
from pipeline import CognitivePipeline
from runtime.channels.telegram import TelegramChannel, TelegramConfig
from runtime.config import RuntimeConfig
from runtime.sessions.manager import SessionManager
from tests._fakes import MockLLMBackend, VaryingMockLLMBackend
from tests.support.auth import TEST_OWNER_TOKEN, mark_setup_complete, owner_headers
from tests.support.readings import ReadingBackend, conversation, reading
from tests.support.reviews import ScriptedReviewer, passed

ROOT = Path(__file__).resolve().parents[1]
MARKER = "STUDYLOG-MARKER-7f3a"


def _decision(noise: float = 0.025, turn_id: str = "1", cost: float = 0.0):
    return decide(Personality(), DecisionState(), RelationshipDynamics(), Perception(),
                  (RequestComponent("t", "d", character_cost=cost),),
                  character_seed=1, relationship_id="a", turn_id=turn_id, noise=noise)


def _begin(log: StudyLog, decision=None, *, text: str = "hello", person: str = "alice") -> str:
    decision = decision or _decision()
    return log.begin(person=person, turn_id=decision.turn_id, user_input=text,
                     decision=decision.to_dict(), counterfactual=counterfactual(decision))


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class TestStore:
    def test_entry_is_written_at_commit_and_completed_after_delivery(self):
        log = StudyLog()
        entry_id = _begin(log, text="first")
        entry = log.get(entry_id)
        assert entry["status"] == "committed" and entry["reply"] == "" and entry["kind"] == "chat_turn"
        log.complete(entry_id, {"input": "first", "decision": entry["record"]["decision"], "delivered": "said it"})
        entry = log.get(entry_id)
        assert entry["status"] == "complete" and entry["reply"] == "said it"
        assert log.count() == 1

    def test_kind_distinguishes_own_activity(self):
        log = StudyLog()
        own = decide(Personality(), DecisionState(), RelationshipDynamics(), Perception(),
                     (RequestComponent("activity", "d"),), character_seed=1, relationship_id="a",
                     turn_id="self:1", scope="self")
        _begin(log, own)
        _begin(log, _decision(turn_id="2"))
        assert [e["kind"] for e in log.entries()] == ["chat_turn", "own_activity"]
        assert log.entries(kind="own_activity")[0]["self_initiated"] is True

    def test_filters_and_paging(self):
        log = StudyLog()
        cost = next(c / 100 for c in range(0, 400) if _decision(0.0, cost=c / 100).declined)
        _begin(log, _decision(0.0, "1"))
        _begin(log, _decision(0.0, "2", cost=cost), text="declined one")
        assert [e["user_input"] for e in log.entries(filters=["declined"])] == ["declined one"]
        assert log.count(filters=["declined"]) == 1 and log.count() == 2
        assert len(log.entries(limit=1)) == 1 and len(log.entries(limit=1, offset=1)) == 1
        with pytest.raises(ValueError):
            log.entries(filters=["unknown"])

    def test_survives_reopen_and_is_shared_between_connections(self, tmp_path):
        path = study_log_path(str(tmp_path))
        (tmp_path / "shared").mkdir()
        first, second = StudyLog(path), StudyLog(path)
        entry_id = _begin(first)
        assert second.get(entry_id)["person"] == "alice"
        first.close()
        assert StudyLog(path).get(entry_id) is not None

    def test_every_pipeline_turn_gets_one_entry_with_counterfactual(self):
        pipe = CognitivePipeline(llm_backend=VaryingMockLLMBackend(response="Fine."))
        for text in ("Hello", "How are you today?", "Tell me something"):
            result = pipe.process(text, user_id="alice")
        entries = pipe.study_log.entries(full=True)
        assert len(entries) == 3
        newest = entries[0]
        assert newest["status"] == "complete" and newest["reply"] == result.response
        assert newest["record"]["decision"] == result.debug.turn_decision.to_dict()
        assert newest["counterfactual"]["available"] is True
        assert [e["user_input"] for e in reversed(entries)] == ["Hello", "How are you today?", "Tell me something"]

    def test_decision_records_are_not_relationship_events(self):
        pipe = CognitivePipeline(llm_backend=VaryingMockLLMBackend(response="Fine."))
        pipe.process("Hello", user_id="alice")
        assert pipe.relationship_memory.recent_events("alice", limit=10) == []
        assert pipe.relationship_memory.count_events("alice") == 0
        assert pipe.relationship_memory.recent_action_decisions("alice")


# ---------------------------------------------------------------------------
# The counterfactual
# ---------------------------------------------------------------------------

class TestCounterfactual:
    def test_matches_a_decision_made_without_noise(self):
        decision = _decision(0.05)
        plain = _decision(0.0)
        cf = counterfactual(decision)
        assert cf["without_noise"]["grants"] == list(plain.grants)
        assert cf["without_noise"]["utility"] == pytest.approx(plain.utility, abs=1e-4)
        assert cf["components"][0]["margin_without_noise"] == pytest.approx(plain.components[0].margin, abs=1e-4)

    def test_no_noise_means_no_difference(self):
        cf = counterfactual(_decision(0.0))
        assert cf["noise_changed_outcome"] is False and cf["changes"] == []
        assert all(value == 0 for value in cf["stance_shift"].values())

    def test_reports_when_the_random_element_changed_the_outcome(self):
        borderline = next(c / 100 for c in range(0, 300) if abs(_decision(0.0, cost=c / 100).components[0].margin) < 0.02)
        decision = next(d for d in (_decision(0.05, str(t), borderline) for t in range(400))
                        if counterfactual(d)["noise_changed_outcome"])
        cf = counterfactual(decision)
        change = cf["changes"][0]
        assert change["what"] == "grant" and change["with_noise"] != change["without_noise"]
        assert cf["with_noise"]["grants"] != cf["without_noise"]["grants"]

    def test_names_what_weighed_most_per_component(self):
        cf = counterfactual(_decision())
        leading = cf["components"][0]["leading_terms"]
        assert 1 <= len(leading) <= 3
        assert all(item["term"] != "spontaneity" for item in leading)
        assert [abs(i["value"]) for i in leading] == sorted((abs(i["value"]) for i in leading), reverse=True)
        assert "noise" in cf["components"][0]

    def test_does_not_alter_the_decision(self):
        decision = _decision()
        before = decision.to_dict()
        counterfactual(decision)
        assert decision.to_dict() == before


# ---------------------------------------------------------------------------
# Migration out of relationship memory
# ---------------------------------------------------------------------------

def _legacy(db: str) -> RelationshipMemory:
    """A relationship database as older versions left it."""
    rel = RelationshipMemory(db)
    for turn, text in (("1", "one"), ("2", "two")):
        decision = _decision(turn_id=turn).to_dict()
        rel.record_event(RelationshipEvent(
            event_kind="decision_committed", source_person="alice", confidence=1.0,
            summary=json.dumps({"input": text, "decision": decision}), related_key=f"decision:{turn}"))
        rel.record_event(RelationshipEvent(
            event_kind="turn_decision", source_person="alice", confidence=1.0, intensity=0.2,
            summary=json.dumps({"input": text, "decision": decision, "delivered": f"re {text}"}),
            related_key=f"decision:{turn}"))
    rel.record_event(RelationshipEvent(
        event_kind="decision_committed", source_person="alice", confidence=1.0,
        summary=json.dumps({"input": "unfinished", "decision": _decision(turn_id="3").to_dict()}),
        related_key="decision:3"))
    rel.record_event(RelationshipEvent(event_kind="rupture", source_person="alice", summary="A real rupture",
                                       confidence=0.8, related_key="topic"))
    return rel


def _pending(rel) -> int:
    return len(rel.legacy_turn_rows(10_000)) + len(rel.legacy_committed_rows(10_000))


def _add(rel, kind, key, text, person="alice"):
    rel.record_event(RelationshipEvent(
        event_kind=kind, source_person=person, confidence=1.0, related_key=key,
        summary=json.dumps({"input": text, "decision": _decision(turn_id=key.split(":")[1]).to_dict(),
                            **({"delivered": f"re {text}"} if kind == "turn_decision" else {})})))


class TestMigration:
    def test_moves_records_and_keeps_real_events(self, tmp_path):
        rel, log = _legacy(str(tmp_path / "rel.db")), StudyLog()
        assert log.migrate_relationship_records(rel, "origin") == 3
        entries = log.entries(full=True)
        assert sorted((e["turn_id"], e["status"], e["reply"]) for e in entries) == [
            ("1", "complete", "re one"), ("2", "complete", "re two"), ("3", "committed", "")]
        assert all(e["migrated"] and e["counterfactual"] is None for e in entries)
        assert [e.summary for e in rel.recent_events("alice", limit=10)] == ["A real rupture"]
        assert rel.count_events("alice") == 1

    def test_repeating_it_changes_nothing(self, tmp_path):
        rel, log = _legacy(str(tmp_path / "rel.db")), StudyLog()
        log.migrate_relationship_records(rel, "origin")
        assert log.migrate_relationship_records(rel, "origin") == 0
        assert log.count() == 3 and rel.count_events("alice") == 1

    def test_restart_between_copy_and_removal_loses_and_duplicates_nothing(self, tmp_path):
        db, log_path = str(tmp_path / "rel.db"), str(tmp_path / "study.db")
        rel, log = _legacy(db), StudyLog(log_path)

        def crash(*_args, **_kwargs):
            raise RuntimeError("stopped after the copy")

        original = rel.retire_decision_events
        rel.retire_decision_events = crash
        with pytest.raises(RuntimeError):
            log.migrate_relationship_records(rel, "origin")
        assert log.count() == 2 and _pending(rel) == 5  # the first batch copied, nothing removed yet
        rel.retire_decision_events = original
        log.close()
        rel.close()

        rel, log = RelationshipMemory(db), StudyLog(log_path)  # a restart
        log.migrate_relationship_records(rel, "origin")
        assert log.count() == 3 and _pending(rel) == 0
        assert rel.count_events("alice") == 1

    def test_a_repeated_turn_key_is_neither_overwritten_nor_mispaired(self, tmp_path):
        rel, log = RelationshipMemory(str(tmp_path / "rel.db")), StudyLog()
        for text in ("first", "second"):  # the same key twice, as after a counter reset
            _add(rel, "decision_committed", "decision:1", text)
            _add(rel, "turn_decision", "decision:1", text)
        log.migrate_relationship_records(rel, "origin")
        found = sorted((e["user_input"], e["reply"], e["status"]) for e in log.entries())
        assert found == [("first", "re first", "complete"), ("second", "re second", "complete")]
        assert _pending(rel) == 0

    def test_unpaired_rows_are_copied_before_they_are_removed(self, tmp_path):
        rel, log = RelationshipMemory(str(tmp_path / "rel.db")), StudyLog()
        _add(rel, "turn_decision", "decision:7", "no committed row")
        _add(rel, "decision_committed", "decision:8", "no completed row")
        log.migrate_relationship_records(rel, "origin")
        assert sorted((e["turn_id"], e["status"]) for e in log.entries()) == [("7", "complete"), ("8", "committed")]
        assert _pending(rel) == 0

    def test_more_than_one_batch_and_an_interruption_between_batches(self, tmp_path, monkeypatch):
        monkeypatch.setattr(study_module, "MIGRATION_BATCH", 3)
        db, log_path = str(tmp_path / "rel.db"), str(tmp_path / "study.db")
        rel, log = RelationshipMemory(db), StudyLog(log_path)
        for turn in range(1, 9):
            _add(rel, "decision_committed", f"decision:{turn}", f"m{turn}")
            _add(rel, "turn_decision", f"decision:{turn}", f"m{turn}")
        _add(rel, "decision_committed", "decision:9", "unfinished")
        calls = []
        original = rel.retire_decision_events

        def stop_after_two_batches(rows, consumed):
            calls.append(len(consumed))
            if len(calls) == 3:
                raise RuntimeError("interrupted between batches")
            return original(rows, consumed)

        rel.retire_decision_events = stop_after_two_batches
        with pytest.raises(RuntimeError):
            log.migrate_relationship_records(rel, "origin")
        assert calls == [6, 6, 4]
        assert len(rel.legacy_turn_rows(100)) == 2  # six turns retired, two still to go
        rel.retire_decision_events = original
        log.migrate_relationship_records(rel, "origin")
        assert _pending(rel) == 0
        assert sorted(e["user_input"] for e in log.entries(limit=100)) == sorted(
            [f"m{t}" for t in range(1, 9)] + ["unfinished"])

    def test_what_later_turns_read_back_survives_the_move(self, tmp_path):
        rel, log = _legacy(str(tmp_path / "rel.db")), StudyLog()
        assert rel.recent_action_decisions("alice") == []
        log.migrate_relationship_records(rel, "origin")
        assert [d["turn_id"] for d in rel.recent_action_decisions("alice")] == ["1", "2"]

    def test_unmigrated_records_never_reach_the_prompt_context(self, tmp_path):
        rel = _legacy(str(tmp_path / "rel.db"))
        context = rel.build_context("alice", event_limit=10)
        assert [e.event_kind for e in context.recent_events] == ["rupture"]
        assert "decision" not in context.summary

    def test_action_records_default_missing_keys_and_do_not_overwrite_each_other(self, tmp_path):
        rel = RelationshipMemory(str(tmp_path / "rel.db"))
        sparse = {"turn_id": "5", "components": [{"granted": False, "component": {"id": "c"}}]}
        rel.record_action_decision("alice", "5", sparse)
        rel.record_action_decision("alice", "5", sparse)  # another pipeline, same turn index
        records = rel.recent_action_decisions("alice")
        assert len(records) == 2
        assert records[0]["components"][0]["component"] == {"id": "c", "requested_tool": "", "requested_arguments": []}

    def test_a_pipeline_migrates_on_start_and_again_after_restart(self, tmp_path):
        data = tmp_path / "data"
        config = RuntimeConfig(data_dir=str(data))
        (data / "web_alice").mkdir(parents=True)
        db = str(data / "web_alice" / "openrook.db")
        _legacy(db).close()
        for _ in range(2):
            pipe = CognitivePipeline(llm_backend=MockLLMBackend(), db_path=db, runtime_config=config)
            assert pipe.study_log.count() == 3
            assert _pending(pipe.relationship_memory) == 0
            assert {e["person"] for e in pipe.study_log.entries(full=True)} == {"alice"}
            pipe.close()
        with sqlite3.connect(study_log_path(str(data))) as conn:
            assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 3
            assert conn.execute("SELECT DISTINCT relationship FROM entries").fetchall() == [("web_alice",)]


# ---------------------------------------------------------------------------
# Owner-only access and reply-only chat
# ---------------------------------------------------------------------------

@pytest.fixture
def served(monkeypatch, tmp_path):
    """The real app on a real SessionManager, optionally with an owner token."""
    def build(api_key: str = "", owner_token: str = TEST_OWNER_TOKEN, *, with_owner_header: bool | None = None):
        config = RuntimeConfig(data_dir=str(tmp_path / "data"), api_key=api_key, owner_token=owner_token)
        path = tmp_path / "runtime_config.yaml"
        config.write_yaml(str(path))
        monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
        set_pipeline(None)
        set_session_manager(SessionManager(
            config=config, backend_factory=lambda: VaryingMockLLMBackend(response="I understand.")))
        use_header = bool(owner_token and not api_key) if with_owner_header is None else with_owner_header
        headers = owner_headers(owner_token) if (use_header and owner_token) else {}
        return TestClient(app, headers=headers)

    yield build
    set_session_manager(None)
    set_pipeline(None)


OWNER_PATHS = ["/study/entries", "/study/export", "/study/last-turn", "/study/entries/x",
               "/admin/status", "/admin/config", "/admin/persona/state", "/debug"]


class TestOwnerAccess:
    def test_owner_area_requires_the_token_when_one_is_configured(self, served):
        with served(owner_token="owner-token", with_owner_header=False) as client:
            for path in OWNER_PATHS:
                assert client.get(path).status_code == 401, path
                assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401, path
            good = {"Authorization": "Bearer owner-token"}
            assert client.get("/study/entries", headers=good).status_code == 200
            assert client.get("/study/export", headers=good).status_code == 200
            assert client.get("/study/entries/missing", headers=good).status_code == 404

    def test_owner_area_refuses_access_when_no_owner_token_is_set(self, served, tmp_path):
        mark_setup_complete(tmp_path / "data")
        with served(owner_token="", with_owner_header=False) as client:
            for path in ("/study/entries", "/study/export", "/admin/status", "/admin/config"):
                assert client.get(path).status_code == 401, path

    def test_chat_response_is_the_reply_only(self, served):
        with served(owner_token="", with_owner_header=False) as client:
            body = client.post("/chat", json={"message": "Hello", "user_id": "u", "chat_id": "c"}).json()
        assert set(body) == {"response"} and body["response"]

    def test_v1_chat_response_has_no_mood_or_debug_by_default(self, served):
        with served(owner_token="", with_owner_header=False) as client:
            body = client.post("/v1/chat", json={"message": "Hello", "user_id": "u"}).json()
        assert set(body) == {"response", "session_key", "user_id"}

    def test_websocket_chat_carries_the_reply_only(self, served):
        with served(owner_token="", with_owner_header=False) as client, client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"message": "Hello", "user_id": "u", "chat_id": "c"}))
            assert set(json.loads(ws.receive_text())) == {"response"}

    def test_owner_reads_the_turn_the_chat_response_left_out(self, served):
        with served(owner_token="owner-token", with_owner_header=False) as client:
            owner = {"Authorization": "Bearer owner-token"}
            ids = {"user_id": "u", "chat_id": "c"}
            reply = client.post("/chat", json={"message": "Hello", **ids}).json()
            assert set(reply) == {"response"}
            record = client.get("/study/last-turn", params=ids, headers=owner).json()
            assert record["debug"]["turn_decision"] and record["debug"]["user_message"] == "Hello"
            assert record["entry"]["reply"] == reply["response"]
            listing = client.get("/study/entries", headers=owner, params={"person": "u"}).json()
            assert listing["total"] == 1
            detail = client.get(f"/study/entries/{listing['entries'][0]['entry_id']}", headers=owner).json()
            assert detail["record"]["decision"] == record["debug"]["turn_decision"]
            export = client.get("/study/export", headers=owner)
            assert "attachment" in export.headers["content-disposition"]
            assert len(export.json()["entries"]) == 1

    def test_the_pages_are_served_and_the_study_page_is_part_of_settings(self, served):
        with served(owner_token="owner-token", with_owner_header=False) as client:
            assert client.get("/study", follow_redirects=False).headers["location"] == "/settings#study"
            html = client.get("/settings").text
            assert 'id="page-study"' in html and "/admin/assets/study.js" in html
            assert client.get("/admin/assets/study.js").status_code == 200
            assert client.get("/admin/assets/study.css").status_code == 200
            assert "whyBtn" not in client.get("/").text


class _TelegramClient:
    def __init__(self):
        self.sent: list[tuple[int, str]] = []

    async def send_message(self, chat_id, text, **_kwargs):
        self.sent.append((chat_id, text))

    async def send_typing(self, chat_id):
        pass


def _telegram(tmp_path, owner: str):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_chat_id=owner)
    manager = SessionManager(config, backend_factory=lambda: VaryingMockLLMBackend(response="Fine."))
    client = _TelegramClient()
    return TelegramChannel(client, manager, TelegramConfig(token="t", allowlist=set())), client


def _update(update_id: int, user: int, text: str) -> dict:
    return {"update_id": update_id, "message": {"from": {"id": user}, "chat": {"id": user}, "text": text}}


INSIDE_COMMANDS = ["/why", "/state", "/debug", "/status", "/mental", "/mood", "/persona", "/memory", "/loops", "/repair"]


class TestTelegramOwnerCommands:
    @pytest.mark.parametrize("command", INSIDE_COMMANDS)
    def test_only_the_owner_may_use_them(self, tmp_path, command):
        channel, client = _telegram(tmp_path, owner="100")
        asyncio.run(channel.handle_update(_update(1, 200, "hello")))
        asyncio.run(channel.handle_update(_update(2, 100, "hello")))
        client.sent.clear()
        asyncio.run(channel.handle_update(_update(3, 200, command)))
        assert client.sent == [(200, "That command is only for the owner.")]
        client.sent.clear()
        asyncio.run(channel.handle_update(_update(4, 100, command)))
        assert client.sent and client.sent[0][1] != "That command is only for the owner."

    @pytest.mark.parametrize("command", INSIDE_COMMANDS)
    def test_with_no_owner_configured_nobody_may(self, tmp_path, command):
        channel, client = _telegram(tmp_path, owner="")
        asyncio.run(channel.handle_update(_update(1, 100, command)))
        assert client.sent == [(100, "That command is only for the owner.")]

    def test_ordinary_commands_stay_open_and_help_lists_owner_commands_only_to_owner_in_private(self, tmp_path):
        channel, client = _telegram(tmp_path, owner="100")
        for command in ("/help", "/start"):
            asyncio.run(channel.handle_update(_update(len(client.sent) + 1, 200, command)))
        assert all(text != "That command is only for the owner." for _, text in client.sent)
        for _, text in client.sent:
            for command in (*INSIDE_COMMANDS, "/new", "/reset"):
                assert command not in text, (command, text)
        client.sent.clear()
        asyncio.run(channel.handle_update(_update(10, 100, "/help")))
        lines = client.sent[0][1].splitlines()
        for command in (*INSIDE_COMMANDS, "/new", "/reset"):
            assert any(command in line and "owner only" in line for line in lines), command


# ---------------------------------------------------------------------------
# Never a prompt input
# ---------------------------------------------------------------------------

class _CapturingBackend(VaryingMockLLMBackend):
    def __init__(self):
        super().__init__(response="A plain reply.")
        self.prompts: list[str] = []

    def generate(self, system_prompt: str, user_message: str) -> str:
        self.prompts.append(system_prompt + "\n" + user_message)
        return super().generate(system_prompt, user_message)


WRITER_SITES = {"pipeline/core.py", "runtime/life_history.py", "interface/routes_study.py", "interface/v1.py"}


class TestNeverAPromptInput:
    def test_a_marked_entry_never_reaches_a_prompt(self, tmp_path):
        """Readings and reviews are real paths here; the marker sits in the study log and in
        legacy relationship rows; the turns include tool-free conversation and end_session."""
        data = tmp_path / "data"
        (data / "web_alice").mkdir(parents=True)
        db = str(data / "web_alice" / "openrook.db")
        legacy = RelationshipMemory(db)
        legacy.record_event(RelationshipEvent(
            event_kind="turn_decision", source_person="alice", related_key="decision:0", confidence=1.0,
            summary=json.dumps({"input": MARKER, "decision": _decision(turn_id="0").to_dict(), "delivered": MARKER})))
        legacy.record_event(RelationshipEvent(
            event_kind="decision_committed", source_person="alice", related_key="decision:00", confidence=1.0,
            summary=json.dumps({"input": MARKER, "decision": _decision(turn_id="00").to_dict()})))
        legacy.close()
        backend = ReadingBackend(lambda text: reading(conversation(text)),
                                 drafts=[f"A plain reply number {i}." for i in range(12)])
        pipe = CognitivePipeline(llm_backend=backend, db_path=db, runtime_config=RuntimeConfig(data_dir=str(data)),
                                 expression_reviewer=ScriptedReviewer(passed()))
        decision = _decision()
        marked = pipe.study_log.begin(
            person="alice", turn_id="0", user_input=MARKER, decision=decision.to_dict(),
            counterfactual={"available": True, "note": MARKER})
        pipe.study_log.complete(marked, {"input": MARKER, "decision": decision.to_dict(), "delivered": MARKER})
        for text in ("Hello", "What are you thinking about?", "Tell me more"):
            pipe.process(text, user_id="alice")
        pipe.end_session("alice")
        assert any(backend.reading_calls) and len(backend.calls) >= 6  # readings, drafts and reviews really ran
        assert not any(MARKER in system + user for system, user in backend.calls)
        assert pipe.study_log.count() >= 4  # the marker entries are there and were left alone

    def test_only_the_documented_writer_sites_name_the_study_log(self):
        named = []
        for folder in ("core", "pipeline", "runtime"):
            for path in (ROOT / folder).rglob("*.py"):
                relative = path.relative_to(ROOT).as_posix()
                if relative in {"core/memory/study_log.py", "core/study_record.py"}:
                    continue
                if re.search(r"study_log|StudyLog|study_record|counterfactual", path.read_text(encoding="utf-8")):
                    named.append(relative)
        assert sorted(named) == ["core/memory/relationship.py", "pipeline/core.py", "runtime/life_history.py"]
        source = (ROOT / "pipeline/core.py").read_text(encoding="utf-8")
        assert re.findall(r"study_log\.(?!begin\b|think\b|complete\b|note\b|migrate_relationship_records\b|close\b)\w+", source) == []

    def test_the_store_is_imported_only_by_the_writer_and_the_owner_routes(self):
        importers = []
        for folder in ("core", "pipeline", "runtime", "interface", "openrook_tools", "evals"):
            for path in (ROOT / folder).rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    names = ([node.module] if isinstance(node, ast.ImportFrom) and node.module else
                             [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                    if "core.memory.study_log" in names:
                        importers.append(path.relative_to(ROOT).as_posix())
        assert set(importers) <= WRITER_SITES
        assert "pipeline/core.py" in importers


# ---------------------------------------------------------------------------
# Evaluation tools read the record as the owner
# ---------------------------------------------------------------------------

class TestEvaluationToolsReadOwnerRecords:
    def test_roleplay_client_merges_the_owner_record_into_a_reply_only_chat(self):
        import httpx
        from openrook_tools.roleplay_eval.api import PublicAPI

        seen = []

        def server(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path, dict(request.url.params)))
            if request.url.path == "/chat":
                return httpx.Response(200, json={"response": "hi"})
            return httpx.Response(200, json={"entry": None, "debug": {"delivery_outcome": "delivered"}})

        async def run():
            api = PublicAPI("http://runtime.invalid", transport=httpx.MockTransport(server))
            try:
                return await api.request("POST", "/chat", json={"message": "x", "user_id": "u", "chat_id": "c"})
            finally:
                await api.close()

        response = asyncio.run(run())
        assert response.data == {"response": "hi", "debug": {"delivery_outcome": "delivered"}}
        assert seen == [("POST", "/chat", {}), ("GET", "/study/last-turn", {"user_id": "u", "chat_id": "c"})]

    def test_roleplay_client_asks_for_nothing_extra_when_chat_already_has_the_record(self):
        import httpx
        from openrook_tools.roleplay_eval.api import PublicAPI

        seen = []

        def server(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            return httpx.Response(200, json={"response": "hi", "debug": {}})

        async def run():
            api = PublicAPI("http://runtime.invalid", transport=httpx.MockTransport(server))
            try:
                await api.request("POST", "/chat", json={"message": "x", "user_id": "u", "chat_id": "c"})
            finally:
                await api.close()

        asyncio.run(run())
        assert seen == ["/chat"]

    def test_heldout_runner_reads_the_record_from_the_owner_endpoint(self, served):
        from openrook_tools.heldout_eval.runner import ServerConfig, call_server

        with served(api_key="chat-token", owner_token="owner-token", with_owner_header=False) as client:
            class Session:
                def post(self, url, **kwargs):
                    return self._wrap(client.post(url.removeprefix("http://runtime.invalid"),
                                                  headers=kwargs["headers"], json=kwargs["json"]))

                def get(self, url, **kwargs):
                    return self._wrap(client.get(url.removeprefix("http://runtime.invalid"),
                                                 headers=kwargs["headers"], params=kwargs["params"]))

                @staticmethod
                def _wrap(response):
                    response.raise_for_status = lambda: None
                    return response

            outcome = call_server(
                ServerConfig(
                    base_url="http://runtime.invalid",
                    api_key="chat-token",
                    owner_key="owner-token",
                    timeout=30,
                ),
                "Hello there",
                session=Session(),
            )
        assert "error" not in outcome, outcome
        assert outcome["payload"]["response"]
        assert outcome["payload"]["debug"]["turn_decision"]


# ---------------------------------------------------------------------------
# Where the log lives
# ---------------------------------------------------------------------------

class TestPlacement:
    def test_a_default_config_pipeline_creates_nothing_under_data(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        for db in (":memory:", str(tmp_path / "elsewhere.db")):
            pipe = CognitivePipeline(llm_backend=VaryingMockLLMBackend(response="Fine."), db_path=db,
                                     runtime_config=RuntimeConfig())
            pipe.process("Hello", user_id="alice")
            assert pipe.study_log.count() == 1 and pipe.study_log.db_path == ":memory:"
            pipe.close()
        assert not (tmp_path / "data").exists()

    def test_a_session_under_the_data_dir_persists_its_log(self, tmp_path):
        data = tmp_path / "data"
        (data / "web_a").mkdir(parents=True)
        pipe = CognitivePipeline(llm_backend=VaryingMockLLMBackend(response="Fine."),
                                 db_path=str(data / "web_a" / "openrook.db"), runtime_config=RuntimeConfig(data_dir=str(data)))
        pipe.process("Hello", user_id="a")
        pipe.close()
        assert StudyLog(study_log_path(str(data))).entries(full=True)[0]["relationship"] == "web_a"


# ---------------------------------------------------------------------------
# A failing log never touches a turn
# ---------------------------------------------------------------------------

def _session_pipeline(tmp_path):
    data = tmp_path / "data"
    (data / "web_a").mkdir(parents=True, exist_ok=True)
    return CognitivePipeline(llm_backend=VaryingMockLLMBackend(response="Still replying."),
                             db_path=str(data / "web_a" / "openrook.db"),
                             runtime_config=RuntimeConfig(data_dir=str(data))), data


class TestFailuresNeverBreakATurn:
    def test_a_corrupt_log_file_falls_back_to_memory(self, tmp_path):
        data = tmp_path / "data"
        (data / "shared").mkdir(parents=True)
        Path(study_log_path(str(data))).write_bytes(b"this is not a database" * 50)
        pipe, _ = _session_pipeline(tmp_path)
        assert pipe.study_log.degraded
        assert pipe.process("Hello", user_id="a").response.startswith("Still replying.")
        assert pipe.study_log.count() == 1
        pipe.close()

    def test_a_locked_log_does_not_block_or_fail_the_turn(self, tmp_path):
        pipe, data = _session_pipeline(tmp_path)
        locker = sqlite3.connect(study_log_path(str(data)), timeout=0.1)
        locker.execute("BEGIN EXCLUSIVE")
        try:
            started = time.monotonic()
            assert pipe.process("Hello", user_id="a").response.startswith("Still replying.")
            assert time.monotonic() - started < 20
        finally:
            locker.rollback()
            locker.close()
            pipe.close()

    def test_a_record_that_cannot_be_serialised_is_stored_as_text(self):
        log = StudyLog()
        entry_id = _begin(log)
        log.complete(entry_id, {"input": "x", "decision": {}, "delivered": "said", "odd": object()})
        assert log.get(entry_id)["status"] == "complete" and "object object" in json.dumps(log.get(entry_id)["record"])

    def test_a_log_that_raises_is_replaced_not_propagated(self):
        log = StudyLog()
        log._conn.close()  # every later statement on this connection now fails
        entry_id = _begin(log)
        assert entry_id and log.degraded and log.get(entry_id) is not None

    def test_a_failing_counterfactual_does_not_stop_the_reply(self, tmp_path, monkeypatch):
        import pipeline.core as core_module

        def broken(_decision):
            raise RuntimeError("counterfactual broke")

        monkeypatch.setattr(core_module, "counterfactual", broken)
        pipe, _ = _session_pipeline(tmp_path)
        assert pipe.process("Hello", user_id="a").response.startswith("Still replying.")
        assert pipe.study_log.latest(person="a")["counterfactual"]["available"] is False
        pipe.close()

    def test_a_failing_serialiser_does_not_stop_the_reply(self, tmp_path, monkeypatch):
        monkeypatch.setattr(study_module, "_dumps", lambda _value: (_ for _ in ()).throw(TypeError("no")))
        pipe, _ = _session_pipeline(tmp_path)
        assert pipe.process("Hello", user_id="a").response.startswith("Still replying.")
        pipe.close()


# ---------------------------------------------------------------------------
# The owner token
# ---------------------------------------------------------------------------

CHAT_ROUTES = [("post", "/chat", {"message": "hi", "user_id": "u", "chat_id": "c"}),
               ("post", "/v1/chat", {"message": "hi", "user_id": "u"}),
               ("get", "/session/history?user_id=u&chat_id=c", None)]
OWNER_ROUTES = [("post", "/rest", {"hours": 1.0, "user_id": "u", "chat_id": "c"}),
                ("post", "/v1/sessions/rest", {"hours": 1.0, "user_id": "u"}),
                ("post", "/session/end", {"user_id": "u", "chat_id": "c"}),
                ("post", "/v1/sessions/end", {"user_id": "u"}),
                ("get", "/study/entries", None), ("get", "/study/export", None),
                ("get", "/study/last-turn?user_id=u&chat_id=c", None), ("get", "/study/entries/x", None),
                ("get", "/admin/status", None), ("get", "/admin/config", None), ("get", "/admin/persona/state", None),
                ("get", "/debug", None), ("get", "/config", None),
                ("post", "/admin/rest", {"hours": 1.0, "user_id": "u", "chat_id": "c"}),
                ("post", "/admin/session/end", {"user_id": "u", "chat_id": "c"}),
                ("post", "/v1/owner/sessions/end", {"user_id": "u"}),
                ("post", "/v1/owner/sessions/rest", {"hours": 1.0, "user_id": "u"}),
                ("get", "/v1/sessions", None), ("get", "/v1/sessions/web:u:c", None),
                ("get", "/v1/config", None), ("get", "/v1/tools", None), ("get", "/v1/soul", None),
                ("get", "/v1/persona/state?user_id=u&chat_id=c", None),
                ("get", "/v1/memory/relationship?user_id=u", None),
                ("delete", "/v1/users/web/nobody", None)]


def _call(client, route, token):
    method, path, body = route
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return getattr(client, method)(path, headers=headers, **({"json": body} if body is not None else {}))


class TestOwnerToken:
    def test_the_chat_token_is_refused_everywhere_in_the_owner_area(self, served):
        with served(api_key="chat-token", owner_token="owner-token", with_owner_header=False) as client:
            for route in OWNER_ROUTES:
                assert _call(client, route, "chat-token").status_code == 401, route
                assert _call(client, route, None).status_code == 401, route
                assert _call(client, route, "wrong-token").status_code == 401, route

    def test_the_owner_token_is_accepted_in_the_owner_area_and_refused_for_chat(self, served):
        with served(api_key="chat-token", owner_token="owner-token", with_owner_header=False) as client:
            for route in OWNER_ROUTES:
                assert _call(client, route, "owner-token").status_code != 401, route
            for route in CHAT_ROUTES:
                assert _call(client, route, "owner-token").status_code == 401, route

    def test_chat_keeps_using_the_chat_token(self, served):
        with served(api_key="chat-token", owner_token="owner-token", with_owner_header=False) as client:
            for route in CHAT_ROUTES:
                assert _call(client, route, "chat-token").status_code != 401, route
                assert _call(client, route, None).status_code == 401, route

    def test_without_an_owner_token_the_owner_area_refuses_even_the_chat_token(self, served, tmp_path):
        mark_setup_complete(tmp_path / "data")
        with served(api_key="chat-token", owner_token="", with_owner_header=False) as client:
            for route in OWNER_ROUTES:
                assert _call(client, route, None).status_code == 401, route
                assert _call(client, route, "chat-token").status_code == 401, route

    def test_with_nothing_set_chat_is_open_and_owner_area_is_closed(self, served, tmp_path):
        mark_setup_complete(tmp_path / "data")
        with served(api_key="", owner_token="", with_owner_header=False) as client:
            for route in CHAT_ROUTES:
                assert _call(client, route, None).status_code != 401, route
            for route in OWNER_ROUTES:
                assert _call(client, route, None).status_code == 401, route

    def test_include_debug_needs_the_owner_token(self, served, tmp_path):
        body = {"message": "hello", "user_id": "u", "include_debug": True}
        with served(api_key="chat-token", owner_token="owner-token", with_owner_header=False) as client:
            assert client.post("/v1/chat", json=body, headers={"Authorization": "Bearer chat-token"}).status_code == 401
            reply = client.post("/v1/chat", json=body, headers={"Authorization": "Bearer owner-token"})
            assert reply.status_code == 401  # the chat route itself still wants the chat token
            plain = client.post("/v1/chat", json={**body, "include_debug": False},
                                headers={"Authorization": "Bearer chat-token"})
            assert plain.status_code == 200 and "debug" not in plain.json()
        mark_setup_complete(tmp_path / "data")
        with served(api_key="chat-token", owner_token="", with_owner_header=False) as client:
            assert client.post("/v1/chat", json=body, headers={"Authorization": "Bearer chat-token"}).status_code == 401
        with served(api_key="", owner_token="", with_owner_header=False) as client:
            assert client.post("/v1/chat", json=body).status_code == 401
        with served(api_key="", owner_token="owner-token", with_owner_header=False) as client:
            ok = client.post("/v1/chat", json=body, headers={"Authorization": "Bearer owner-token"})
            assert ok.status_code == 200 and "debug" in ok.json()

    def test_the_owner_token_is_a_secret_in_the_config(self):
        config = RuntimeConfig(owner_token="owner-token")
        assert config.to_public_dict()["owner_token"] == "" and config.secret_status()["owner_token"] is True

    def test_the_eval_client_sends_each_token_where_it_belongs(self):
        import httpx
        from openrook_tools.roleplay_eval.api import PublicAPI

        seen = {}

        def server(request: httpx.Request) -> httpx.Response:
            seen[request.url.path] = request.headers.get("authorization")
            return httpx.Response(200, json={"response": "x", "debug": {}})

        async def run():
            api = PublicAPI("http://runtime.invalid", key="chat-token", owner_key="owner-token",
                            transport=httpx.MockTransport(server))
            try:
                await api.request("POST", "/chat", json={"message": "m", "user_id": "u", "chat_id": "c"})
                await api.request("GET", "/admin/config")
                await api.request("GET", "/v1/sessions/web:u:c")
                await api.request("POST", "/v1/sessions/end", json={})
            finally:
                await api.close()

        asyncio.run(run())
        assert seen == {"/chat": "Bearer chat-token", "/admin/config": "Bearer owner-token",
                        "/v1/sessions/web:u:c": "Bearer owner-token", "/v1/sessions/end": "Bearer owner-token"}


# ---------------------------------------------------------------------------
# Pairing a chat with its own record, and wiping a user
# ---------------------------------------------------------------------------

class TestLastTurnPairing:
    def test_two_chats_of_one_user_and_two_platforms_never_mix(self, served):
        with served() as client:
            for platform, chat, text in (("web", "c1", "message in chat one"), ("web", "c2", "message in chat two"),
                                         ("other", "c1", "message on another platform")):
                client.post("/v1/chat", json={"message": text, "user_id": "u", "chat_id": chat, "platform": platform})
            for platform, chat, text in (("web", "c1", "message in chat one"), ("web", "c2", "message in chat two"),
                                         ("other", "c1", "message on another platform")):
                body = client.get("/study/last-turn", params={"user_id": "u", "chat_id": chat, "platform": platform}).json()
                assert body["entry"]["user_input"] == text
                assert body["debug"]["user_message"] == text

    def test_an_unknown_session_is_a_404_and_creates_nothing(self, served):
        with served() as client:
            manager = interface_api.get_session_manager()
            assert client.get("/study/last-turn", params={"user_id": "ghost", "chat_id": "none"}).status_code == 404
            assert not any(key.startswith("web:ghost") for key in manager.active_sessions)

    def test_each_entry_belongs_to_the_pipeline_that_wrote_it(self, served):
        with served() as client:
            client.post("/chat", json={"message": "one", "user_id": "u", "chat_id": "a"})
            client.post("/chat", json={"message": "two", "user_id": "u", "chat_id": "b"})
            sources = {e["record"]["input"]: e for e in
                       client.get("/study/export").json()["entries"]}
            assert set(sources) == {"one", "two"}


class TestDeleteUser:
    def test_a_users_study_entries_go_with_their_data(self, served):
        with served() as client:
            client.post("/v1/chat", json={"message": "mine", "user_id": "gone"})
            client.post("/v1/chat", json={"message": "mine too", "user_id": "gone", "chat_id": "second"})
            client.post("/v1/chat", json={"message": "someone else", "user_id": "kept"})
            assert client.get("/study/entries").json()["total"] == 3
            result = client.delete("/v1/users/web/gone").json()
            assert result["study_entries_deleted"] == 2
            # The sessions were closed without ending the conversations: ending them would have
            # digested the dialogue being deleted into the character.
            assert result["pending_episodes_removed"] == 0
            from runtime.life_history import LifeHistoryStore
            config = interface_api._load_runtime_config()
            with LifeHistoryStore(config) as store:
                assert store.pending_development() == [] and store.list_experiences() == []
            remaining = client.get("/study/entries").json()
            assert remaining["total"] == 1 and remaining["entries"][0]["person"] == "kept"


# ---------------------------------------------------------------------------
# Own activity, counterfactual flags, paging, and what chat may show
# ---------------------------------------------------------------------------

class TestOwnActivityAndFlags:
    def test_an_independent_activity_entry_is_completed(self):
        pipe = CognitivePipeline(llm_backend=VaryingMockLLMBackend(response="Fine."))
        pipe._research_user_id = "alice"
        pipe.process_autonomous("look around", [])
        own = pipe.study_log.entries(kind="own_activity", full=True)
        assert len(own) == 1 and own[0]["status"] == "complete"
        assert own[0]["record"]["delivery_outcome"] == "self_directed_activity" and own[0]["self_initiated"]

    def test_closing_a_conversation_is_not_self_initiated(self):
        from core.memory.study_log import _flags
        close = {"components": [], "scope": "user", "selected_intention": {"kind": "close"}}
        pursue = {"components": [], "scope": "user", "selected_intention": {"kind": "pursue"}}
        assert _flags(close) == (False, False) and _flags(pursue) == (False, True)

    def test_the_stance_shift_is_recorded_apart_from_the_outcome_flag(self):
        cf = counterfactual(_decision(0.05))
        assert "noise_changed_stance" in cf and cf["stance_shift_max"] >= 0
        assert cf["noise_changed_outcome"] in (True, False)
        assert counterfactual(_decision(0.0))["noise_changed_stance"] is False

    def test_entries_page_by_cursor(self):
        log = StudyLog()
        for turn in range(5):
            _begin(log, _decision(turn_id=str(turn)), text=f"m{turn}")
        first = log.entries(limit=2)
        second = log.entries(limit=2, before=tuple(first[-1]["cursor"]))
        assert [e["user_input"] for e in first + second] == ["m4", "m3", "m2", "m1"]

    def test_export_streams_every_entry_as_json(self, served):
        with served() as client:
            for text in ("a", "b", "c"):
                client.post("/chat", json={"message": text, "user_id": "u", "chat_id": "c"})
            body = client.get("/study/export", params={"declined": "false"}).json()
            assert sorted(entry["kind"] for entry in body["entries"]) == ["chat_turn"] * 3 + ["learning_cycle"]
            assert body["filters"] == []


class TestChatSeesNothingInside:
    def test_chat_page_never_shows_energy_or_digest_internals(self, served):
        with served() as client:
            client.post("/chat", json={"message": "hi", "user_id": "u", "chat_id": "c"})
            assert client.post("/rest", json={"hours": 1.0, "user_id": "u", "chat_id": "c"}).json() == {"hours": 1.0}
            assert set(client.post("/session/end", json={"user_id": "u", "chat_id": "c"}).json()) == {"memories_written"}
            owner = client.post("/admin/rest", json={"hours": 1.0, "user_id": "u", "chat_id": "c"}).json()
            assert {"energy_before", "energy_after"} <= set(owner)
        script = (ROOT / "interface/static/chat.js").read_text(encoding="utf-8")
        assert "Modeled energy" not in script and "explanation" not in script and "moodLabel" not in script
