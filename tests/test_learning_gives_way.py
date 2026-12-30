"""Background learning waits for what a turn still owes, and gives way to live chat.

It starts only while nobody waits for a reply and no private thought or lie capture is owed. The
next message, whoever sends it, breaks its request off: on a real server the connection closes. The
turns it was digesting stay held and are digested with the new ones at the next quiet moment. What a
session end, a wake, an offer or a study read completes runs to its end.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import select
import socket
import threading
import time

import pytest
import requests

from core import inference
from core.abortable_http import AbortableRequest, make_abortable
from core.inference import (
    CallCapReached, InferencePreempted, Preemption, WorkStopped, active_phase, call_with_deadline, generate,
    inference_turn, is_timeout, is_transport_failure, preemptible, remaining_calls,
)
from core.lie_memory import CaptureResult
from core.memory.digestion import digest_pending_sessions
from core.provider_client import FastChatCompletionsClient
from core.thought import Thought
from pipeline.pending_thought import PendingLieCapture, drain_pending_thoughts, schedule_session_thought
from runtime.config import RuntimeConfig
from runtime.developing_self import DESCRIPTION_AFTER, DevelopingSelf
from runtime.life_history import LifeHistoryStore
from runtime.llm.backend import OpenAICompatibleLLMBackend
from runtime.people import session_key_for
from runtime.sessions.live_chat import LiveChat
from runtime.sessions.manager import SessionManager
from tests.support.readings import ReadingBackend, plain

EMPTY_DIGEST = json.dumps({"summary": "An ordinary exchange.", "confidence": 1.0, "salience": 0.1,
                           "self_updates": []})


# ---------------------------------------------------------------------------
# A model server of our own, on a real socket
# ---------------------------------------------------------------------------

class _Answers(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"       # connections are kept open between requests

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        server = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server.requests.append(body["messages"][-1]["content"])
        server.connections.add(self.client_address)
        server.asked.set()
        while not server.answering.is_set():
            # As a model server does while it works on an answer: notice that the client has gone.
            if select.select([self.connection], [], [], 0.01)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                server.broken_off += 1
                server.gone.set()
                self.close_connection = True
                return
        answer = json.dumps({"choices": [{"message": {"content": EMPTY_DIGEST}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)


class ModelServer(ThreadingHTTPServer):
    """It answers while ``answering`` is set, and otherwise works on the request until its client is gone."""

    daemon_threads = True

    def __init__(self) -> None:
        self.answering, self.asked, self.gone = threading.Event(), threading.Event(), threading.Event()
        self.answering.set()
        self.requests: list[str] = []
        self.connections: set = set()
        self.broken_off = 0
        super().__init__(("127.0.0.1", 0), _Answers)
        self.url = f"http://127.0.0.1:{self.server_port}/v1"
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def work_slowly(self) -> None:
        self.answering.clear()
        self.asked.clear()
        self.gone.clear()

    def close(self) -> None:
        self.answering.set()
        self.shutdown()
        self.server_close()


@pytest.fixture
def server():
    running = ModelServer()
    yield running
    running.close()


CLIENTS = {
    "openai_compatible": lambda url, **options: OpenAICompatibleLLMBackend(base_url=url, model="offline-fixture", **options),
    "chat_completions": lambda url, **options: FastChatCompletionsClient(api_key="k", base_url=url,
                                                                        model="offline-fixture", **options),
}


@pytest.fixture(params=sorted(CLIENTS))
def client(request, server):
    made = []

    def make(**options):
        made.append(CLIENTS[request.param](server.url, **options))
        return made[-1]

    yield make
    for backend in made:
        backend.close()


@contextmanager
def in_background(work):
    """Run ``work`` on a thread of its own; ``outcome`` holds what it returned or raised once it ended."""
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["value"] = work()
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    yield outcome, thread
    thread.join(10)
    assert not thread.is_alive()


def learn(backend, calls: list, preemption: Preemption | None = None) -> str:
    with inference_turn(calls, max_calls=2), preemptible(preemption):
        return generate(backend, "self_development", "Interpret this.", "An episode.", optional=True)


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kept_open", [False, True], ids=["new_connection", "kept_open_connection"])
def test_a_request_that_gives_way_closes_its_connection_and_is_not_repeated(server, client, kept_open):
    backend, preemption, calls = client(), Preemption(), []
    if kept_open:
        assert learn(backend, []) == EMPTY_DIGEST
    before = len(server.requests)
    server.work_slowly()
    with in_background(lambda: learn(backend, calls, preemption)) as (outcome, thread):
        assert server.asked.wait(10)
        started = time.monotonic()
        preemption.request()
        asking = time.monotonic() - started
        thread.join(5)
        assert server.gone.wait(5)                  # the server learned of it while it still had no answer
        took = time.monotonic() - started
    assert isinstance(outcome["error"], InferencePreempted)
    assert asking < 0.5 and took < 2                # nobody waited for the request
    assert len(server.requests) == before + 1 and server.broken_off == 1
    if kept_open:
        assert len(server.connections) == 1         # it was the connection of the request before
    # The next request of the same client is answered, on a connection of its own.
    server.answering.set()
    assert learn(backend, []) == EMPTY_DIGEST and len(server.connections) == 2


def test_a_call_that_gave_way_is_recorded_but_not_spent_and_no_cooldown_starts(server, client):
    backend, calls = client(), []
    for _ in range(inference.AUXILIARY_TIMEOUT_THRESHOLD + 1):
        server.work_slowly()
        preemption = Preemption()
        with in_background(lambda: learn(backend, calls, preemption)):
            assert server.asked.wait(10)
            preemption.request()
    assert [(item["status"], item["preempted"]) for item in calls] == [("InferencePreempted", True)] * 3
    health = inference._health_for(backend, "self_development")
    assert health.timeouts == 0 and health.retry_after == 0
    with inference_turn(calls, max_calls=2):
        assert remaining_calls() == 2
    server.answering.set()
    assert learn(backend, calls) == EMPTY_DIGEST
    assert "preempted" not in calls[-1]
    with inference_turn(calls, max_calls=2):
        assert remaining_calls() == 1


def test_nothing_is_asked_once_the_work_was_told_to_give_way(server, client):
    preemption, calls = Preemption(), []
    preemption.request()
    with pytest.raises(InferencePreempted):
        learn(client(), calls, preemption)
    assert server.requests == [] and calls == []


def test_work_that_does_not_give_way_is_asked_as_ever_and_keeps_its_deadline(server, client):
    other = Preemption()
    other.request()                                 # somebody else's work gave way
    assert learn(client(), []) == EMPTY_DIGEST
    server.work_slowly()
    calls: list = []
    with pytest.raises(requests.ReadTimeout):       # work that may give way still ends at its deadline
        learn(client(timeout=0.3), calls, Preemption())
    assert calls[0]["status"] == "ReadTimeout" and "preempted" not in calls[0]


def test_an_answer_that_had_already_come_is_used():
    preemption, told, worker = Preemption(), threading.Event(), []

    def call() -> str:
        worker.append(threading.current_thread())
        preemption.request()                        # the message arrives as the answer does
        return "the answer"

    def abort() -> None:
        told.set()

    with preemptible(preemption):
        assert call_with_deadline(call, 5, abort=abort) == "the answer"
        assert told.is_set()
        # Told to give way before it starts, the call is not made.
        with pytest.raises(InferencePreempted):
            call_with_deadline(call, 5, abort=abort)
    assert len(worker) == 1


def test_a_transport_that_cannot_break_a_request_off_finishes_it():
    preemption = Preemption()

    def call() -> str:
        preemption.request()
        return "the answer"

    with preemptible(preemption):
        assert call_with_deadline(call, 5) == "the answer"


def test_a_request_broken_off_before_it_connected_is_never_sent(server):
    session, request = make_abortable(requests.Session()), AbortableRequest()
    request.abort()
    try:
        with request.sending(), pytest.raises(requests.ConnectionError):
            session.post(f"{server.url}/chat/completions", json={"messages": [{"content": "x"}]}, timeout=5)
        assert server.requests == []
        # Once a request is over, breaking it off reaches no later request on the same connection.
        done = AbortableRequest()
        for _ in range(2):
            with done.sending():
                assert session.post(f"{server.url}/chat/completions", json={"messages": [{"content": "x"}]},
                                    timeout=5).status_code == 200
            done.abort()
            done = AbortableRequest()
        assert len(server.connections) == 1
    finally:
        session.close()


def test_giving_way_is_neither_a_timeout_nor_a_backend_error_and_neither_is_the_call_cap():
    for stopped in (InferencePreempted("gave way"), CallCapReached("used up")):
        assert isinstance(stopped, WorkStopped)
        assert not is_timeout(stopped) and not is_transport_failure(stopped)


# ---------------------------------------------------------------------------
# Who is waiting for a reply
# ---------------------------------------------------------------------------

def test_the_moment_is_quiet_only_once_every_message_is_answered():
    async def run():
        live = LiveChat()
        assert live.quiet
        with live.learning() as earlier:
            first, second = live.message(), live.message()
            first.__enter__()
            assert earlier.requested and not live.quiet
            second.__enter__()
            waiting = asyncio.create_task(live.until_quiet())
            first.__exit__(None, None, None)
            await asyncio.sleep(0)
            assert not live.quiet and not waiting.done()
            second.__exit__(None, None, None)
            await asyncio.wait_for(waiting, 1)
            assert live.quiet
        with live.learning() as later:              # it started after the messages: nothing told it to stop
            assert not later.requested
        with live.message():
            assert not later.requested              # and it was over before the next one came
        with pytest.raises(ValueError), live.message():
            raise ValueError("a turn that failed is over too")
        assert live.quiet

    asyncio.run(run())


# ---------------------------------------------------------------------------
# In a session
# ---------------------------------------------------------------------------

class TurnModel(ReadingBackend):
    """The model of the turns: it can hold a turn up, and notes the purpose of every call."""

    def __init__(self, order: list[str]) -> None:
        super().__init__(plain, drafts=("Noted.",))
        self.order = order
        self.answering, self.asked = threading.Event(), threading.Event()
        self.answering.set()

    def generate(self, system_prompt: str, user_message: str) -> str:
        self.order.append(active_phase() or "unnamed")
        self.asked.set()
        assert self.answering.wait(20)
        return super().generate(system_prompt, user_message)


class Chat:
    """A manager whose turns are scripted in process and whose background learning asks the real server."""

    def __init__(self, folder: Path, server: ModelServer) -> None:
        self.order: list[str] = []
        self.turns: list[TurnModel] = []
        self.server = server
        self.config = RuntimeConfig(data_dir=str(folder / "data"))
        self.manager = SessionManager(self.config, backend_factory=self._turn_model)

    def _turn_model(self) -> TurnModel:
        self.turns.append(TurnModel(self.order))
        return self.turns[-1]

    async def say(self, text: str, *, who: str = "pat", chat: str = "chat") -> str:
        reply = await self.manager.handle_message("web", who, chat, text)
        # Its background work asks the server, over HTTP, as a configured backend does.
        after = self.session(who, chat).pipeline._after_reply_backend
        if after._backend is None:
            after._factory = lambda: OpenAICompatibleLLMBackend(base_url=self.server.url, model="offline-fixture")
        return reply

    def key(self, who: str = "pat", chat: str = "chat") -> str:
        return session_key_for(self.config, "web", who, chat)

    def session(self, who: str = "pat", chat: str = "chat"):
        return self.manager.active_sessions[self.key(who, chat)]

    async def reply_is_out(self, who: str = "pat", chat: str = "chat") -> None:
        await schedule_session_thought(self.manager, self.key(who, chat))

    def waiting_elsewhere(self) -> list[dict]:
        with LifeHistoryStore(self.config) as store:
            return store.pending_development()


def in_chat(tmp_path: Path, server: ModelServer, scenario) -> None:
    async def run():
        chat = Chat(tmp_path, server)
        try:
            await asyncio.wait_for(scenario(chat), 40)
        finally:
            server.answering.set()
            for model in chat.turns:
                model.answering.set()
            await chat.manager.shutdown()

    asyncio.run(run())


async def happened(event: threading.Event, seconds: float = 10) -> bool:
    return await asyncio.to_thread(event.wait, seconds)


@pytest.mark.parametrize("who, chat", [("pat", "chat"), ("pat", "another chat"), ("sam", "chat")],
                         ids=["same_chat", "another_chat_of_theirs", "somebody_else"])
def test_a_message_breaks_the_learning_off_and_its_turns_wait_for_the_next_quiet_moment(tmp_path, server, who, chat):
    async def scenario(live: Chat):
        await live.say("The ferry leaves at noon.")
        await live.say("The harbour smells of tar.")
        session = live.session()
        pipeline, entry = session.pipeline, session.pipeline._pending_developments[0].entry_id
        server.work_slowly()
        await live.reply_is_out()
        assert await happened(server.asked)
        assert session.has_active_work                      # learning is under way
        assert await asyncio.wait_for(live.say("The gulls are loud today.", who=who, chat=chat), 10) == "Noted."
        assert await happened(server.gone, 2)               # the server has dropped the request
        # Nothing was dropped or tried in vain: the turns are held, with the one said meanwhile.
        held = ["The ferry leaves at noon.", "The harbour smells of tar."]
        if (who, chat) == ("pat", "chat"):
            held.append("The gulls are loud today.")
        assert [turn["user"] for turn in pipeline._development_history] == held
        assert pipeline._development_new == len(held)
        assert pipeline.has_pending_development and live.waiting_elsewhere() == []
        # At the next quiet moment they are digested, together and once. The work goes on by itself.
        server.answering.set()
        await drain_pending_thoughts(timeout=20)
        assert len(server.requests) == 2 and server.broken_off == 1
        assert all(text in server.requests[1] for text in held)
        assert ("The gulls are loud today." in server.requests[0]) is False
        assert not pipeline.has_pending_development and pipeline._development_history == []
        assert pipeline._development_new == 0 and live.waiting_elsewhere() == []
        assert not session.has_active_work
        # The owner's log shows both calls, and the development they led to.
        record = pipeline.study_log.get(entry)["record"]
        learned = [item for item in record["llm_calls"] if item["phase"] == "self_development"]
        assert [(item["status"], item.get("preempted", False)) for item in learned] == [
            ("InferencePreempted", True), ("ok", False)]
        assert record["self_development"]["status"] == "digested"

    in_chat(tmp_path, server, scenario)


def test_messages_in_a_row_each_break_it_off_and_no_turn_is_lost(tmp_path, server):
    said = [f"Pier {index} was painted this spring." for index in range(5)]

    async def scenario(live: Chat):
        await live.say(said[0])
        await live.say(said[1])
        for text in said[2:]:
            server.work_slowly()
            await live.reply_is_out()
            assert await happened(server.asked)
            await live.say(text)
            assert await happened(server.gone, 2)
        pipeline = live.session().pipeline
        assert [turn["user"] for turn in pipeline._development_history] == said
        server.answering.set()
        await live.reply_is_out()
        await drain_pending_thoughts(timeout=20)
        assert server.broken_off == 3 and all(text in server.requests[-1] for text in said)
        assert pipeline._development_history == [] and not pipeline.has_pending_development
        assert live.waiting_elsewhere() == []

    in_chat(tmp_path, server, scenario)


def thinking_aloud(pipeline, order: list[str], name: str) -> None:
    """Give a pipeline a thought writer and a lie capturer that only note that they ran."""
    pipeline._thought_writer = lambda *, backend, evidence: order.append(f"{name}: thought") or Thought("written", "Hm.")
    pipeline._lie_capturer = lambda *, backend, evidence: order.append(f"{name}: lie capture") or CaptureResult("captured")


def owes_a_lie_capture(pipeline) -> None:
    pipeline._pending_lie_capture = PendingLieCapture(entry_id="", turn_id="t", user_id="u", evidence={})


@pytest.mark.parametrize("who", ["pat", "sam"], ids=["same_chat", "somebody_else"])
def test_learning_starts_after_the_thought_and_the_lie_capture_of_a_turn_that_came_meanwhile(tmp_path, server, who):
    # The learning an earlier turn owes waits for a quiet moment. When the next turn is over it must not
    # start beside that turn's thought: the message after it would wait for the thought.
    async def scenario(live: Chat):
        await live.say("The ferry leaves at noon.")
        await live.say("The harbour smells of tar.")
        if who != "pat":
            await live.say("Good morning.", who=who)
        for name in {"pat", who}:
            thinking_aloud(live.session(name).pipeline, live.order, name)
        server_asked = server.asked
        turn = live.session(who).pipeline._llm_backend.initialize()
        turn.answering.clear()
        turn.asked.clear()
        speaking = asyncio.create_task(live.say("The gulls are loud today.", who=who))
        assert await happened(turn.asked)
        await live.reply_is_out()                           # what the turn before it owes is scheduled now
        for _ in range(5):
            await asyncio.sleep(0.01)
        assert not server_asked.is_set()                    # a message is being answered
        assert not live.session(who).live_chat.quiet
        pipeline = live.session(who).pipeline
        finish = pipeline._stage_post_process

        def finish_and_owe(st):
            result = finish(st)
            owes_a_lie_capture(pipeline)
            return result

        pipeline._stage_post_process = finish_and_owe
        digested: list[list[str]] = []
        work = live.session().pipeline.work_pending_development

        def watched_work(preemption):
            digested.append(list(live.order))               # what had been done when learning started
            return work(preemption)

        live.session().pipeline.work_pending_development = watched_work
        turn.answering.set()
        await asyncio.wait_for(speaking, 10)
        await drain_pending_thoughts(timeout=20)            # nobody scheduled the new turn's own work
        assert digested and len(server.requests) == 1
        assert digested[0][-2:] == [f"{who}: thought", f"{who}: lie capture"]

    in_chat(tmp_path, server, scenario)


def test_a_turns_own_thought_and_lie_capture_come_before_its_learning(tmp_path, server):
    async def scenario(live: Chat):
        await live.say("The ferry leaves at noon.")
        pipeline = live.session().pipeline
        thinking_aloud(pipeline, live.order, "pat")
        await live.say("The harbour smells of tar.")
        owes_a_lie_capture(pipeline)
        del live.order[:]
        started: list[list[str]] = []
        work = pipeline.work_pending_development
        pipeline.work_pending_development = lambda preemption: started.append(list(live.order)) or work(preemption)
        await live.reply_is_out()
        await drain_pending_thoughts(timeout=20)
        assert started[0] == ["pat: thought", "pat: lie capture"] and len(server.requests) == 1

    in_chat(tmp_path, server, scenario)


@pytest.mark.parametrize("what", ["session_end", "idle", "wake_offer_or_study_read"])
def test_what_has_to_be_complete_is_not_stopped_by_a_message(tmp_path, server, what):
    async def scenario(live: Chat):
        await live.say("The ferry leaves at noon.")
        await live.say("The harbour smells of tar.")
        session = live.session()
        server.work_slowly()
        work = {"session_end": session.end_session, "idle": session.digest_idle,
                "wake_offer_or_study_read": lambda: asyncio.to_thread(session.pipeline.complete_pending_development)}[what]
        running = asyncio.create_task(work())
        assert await happened(server.asked)
        await asyncio.wait_for(live.say("Good morning.", who="sam"), 10)
        if what == "wake_offer_or_study_read":              # the others hold this person's lock
            await asyncio.wait_for(live.say("The gulls are loud today."), 10)
        assert not server.gone.is_set() and not running.done()
        server.answering.set()
        await asyncio.wait_for(running, 10)
        assert server.broken_off == 0 and len(server.requests) == 1
        assert not any(turn["user"] == "The ferry leaves at noon." for turn in session.pipeline._development_history)

    in_chat(tmp_path, server, scenario)


def test_what_completes_owed_work_takes_over_from_learning_that_gave_way(tmp_path, server):
    # A study read waits for the learning under way; a message breaks that off, and the read then does the work itself.
    async def scenario(live: Chat):
        await live.say("The ferry leaves at noon.")
        await live.say("The harbour smells of tar.")
        pipeline = live.session().pipeline
        server.work_slowly()
        await live.reply_is_out()
        assert await happened(server.asked)
        reading = asyncio.create_task(asyncio.to_thread(pipeline.complete_pending_development))
        await asyncio.sleep(0.05)
        server.asked.clear()
        await live.say("Good morning.", who="sam")
        assert await happened(server.gone, 2) and await happened(server.asked)
        await live.say("Good evening.", who="sam")
        server.answering.set()
        assert await asyncio.wait_for(reading, 10) is True
        assert server.broken_off == 1 and len(server.requests) == 2 and pipeline._development_history == []
        await drain_pending_thoughts(timeout=20)
        assert len(server.requests) == 2

    in_chat(tmp_path, server, scenario)


# ---------------------------------------------------------------------------
# What it was doing is still to do
# ---------------------------------------------------------------------------

def test_a_unit_that_gives_way_after_its_development_keeps_what_it_found_and_goes_on_from_there(tmp_path, server):
    # The episode was digested; the question which skills the reply drew on was broken off.
    asked: list[str] = []

    class Model:
        gives_way = True

        def generate(self, system_prompt: str, user_message: str) -> str:
            asked.append(active_phase())
            if active_phase() == "self_development":
                return EMPTY_DIGEST
            if self.gives_way:
                raise InferencePreempted("gave way")
            return json.dumps({"used": ["knots"]})

    async def scenario(live: Chat):
        pipeline = (await live.manager.ensure_session("web", "pat", "chat")).pipeline
        pipeline._skill_provider = lambda **_: {"skills": [
            {"id": "knots", "name": "Knots", "description": "How to tie them.", "read": True, "content": "Over, under."}]}
        await live.say("The ferry leaves at noon.")
        await live.say("The harbour smells of tar.")
        model = Model()
        pipeline._after_reply_backend._backend = model
        entry = pipeline._pending_developments[0].entry_id
        assert pipeline.work_pending_development(Preemption()) is True
        assert asked == ["self_development", "skill_use"]
        await live.say("The gulls are loud today.")
        await live.say("The tide turns at six.")
        assert pipeline.apply_pending_development() is True
        # The digested turns are settled; those said meanwhile wait for the next episode.
        assert [turn["user"] for turn in pipeline._development_history] == [
            "The gulls are loud today.", "The tide turns at six."]
        assert pipeline.has_pending_development and pipeline._development_new == 2
        record = pipeline.study_log.get(entry)["record"]
        assert record["self_development"]["status"] == "digested"
        assert record["skills"] == {"offered": ["knots"], "used": None, "status": "unknown", "reason": "not_asked"}
        model.gives_way = False
        assert pipeline.complete_pending_development() is True
        # Only its question is asked again. What was said meanwhile is digested by the next turn's own work,
        # and each turn asks about its own reply.
        assert asked == ["self_development", "skill_use", "skill_use"] + ["self_development", "skill_use"] + [
            "skill_use"] * 2
        record = pipeline.study_log.get(entry)["record"]
        assert record["skills"]["used"] == ["knots"] and record["skills"]["status"] == "recorded"
        assert [item["phase"] for item in record["llm_calls"] if item["phase"] in asked] == [
            "self_development", "skill_use", "skill_use"]     # each call once
        assert pipeline._development_history == [] and not pipeline.has_pending_development

    in_chat(tmp_path, server, scenario)


class GivesWay:
    def generate(self, system_prompt: str, user_message: str, **options) -> str:
        raise InferencePreempted("gave way")


def test_giving_way_uses_up_no_attempt_of_anything_that_waits(tmp_path):
    with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path / "data"))) as store:
        store.hold_pending_development(title="Interaction episode with pat", text="They talked about tides at length.",
                                       source_ref="session:pat", participants=["Mira", "pat"],
                                       metadata={"occurrence_id": "autobiography:stopped"})
        offer = store.offer_document(title="Ferry notes", text="The ferry ran late every Tuesday that spring.")
        assert store.read_offer(offer["id"], llm_client=None)["status"] == "read_pending"
        state = store.developing.read()
        state["unwritten_change"] = DESCRIPTION_AFTER
        store.developing._save(state)
        store._conn.commit()
        for _ in range(6):
            for work in (lambda: store.digest_pending_development(GivesWay(), limit=1),
                         lambda: store.retry_pending_read(GivesWay()), lambda: store.describe_self(GivesWay())):
                with pytest.raises(InferencePreempted):
                    work()
        waiting, = store.pending_development()
        assert waiting["status"] == "waiting" and waiting["attempts"] == 0
        kept = store.get_offer(offer["id"])
        assert kept["status"] == "read_pending" and kept["read_attempts"] == 1
        assert DevelopingSelf.description_open(store.effective_self())


def test_an_ended_conversation_that_gave_way_waits_and_is_looked_for_again(tmp_path, server):
    async def scenario(live: Chat):
        await live.say("The ferry leaves at noon.")
        pipeline = live.session().pipeline
        pipeline.discard_pending_development()
        pipeline.long_term.save_pending_session(
            episode_id="ended", source_person="pat", short_term_entries=pipeline.short_term.export_state(),
            conversation_history=[{"role": "user", "content": "The ferry leaves at noon."}])
        for _ in range(3):
            with pytest.raises(InferencePreempted):
                digest_pending_sessions(pipeline.long_term, llm_client=GivesWay(), limit=1)
        waiting, = pipeline.long_term.list_pending_sessions(status="waiting")
        assert waiting["attempts"] == 0
        # A session that believed nothing older waited looks again after its work gave way.
        await live.say("The harbour smells of tar.")
        pipeline._development_history.clear()
        pipeline._development_backlog = False
        pipeline._after_reply_backend._backend = GivesWay()
        assert pipeline.work_pending_development(Preemption()) is True
        assert pipeline._development_backlog is None
        assert len(pipeline.long_term.list_pending_sessions(status="waiting")) == 1

    in_chat(tmp_path, server, scenario)
