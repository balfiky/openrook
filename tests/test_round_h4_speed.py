"""Round H4 stream S: a turn's wait before the reply (docs/development/round-h4-speed.md).

Covers the leaner reader input (each thing once, stable parts first, the message
last), the reader's four estimated intention kinds, the reading fields no longer
asked for, the same-turn reply-length wish reaching the writer, the optional work
that now runs after the reply is handed over, the bounded pre-decision action
proposal, the typing signs, and the offline turn bench.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import inference
from core.dual_process.generator import GenerationResult, ResponseGenerator
from core.appraisal import _reader_input, parse_reading, reader_context, reading_schema
from core.inference import active_phase
from core.self_intent import READER_PROPOSAL_KINDS, reader_estimates
from core.types import AppraisalFrame, PipelineContext
from core.willingness import Personality, RequestComponent
from pipeline import CognitivePipeline, DebugState
from pipeline.types import _TurnState
from pipeline.pending_thought import drain_pending_thoughts, schedule_session_thought
from runtime.channels import console as console_channel
from runtime.channels import telegram as telegram_channel
from runtime.channels.telegram import TelegramChannel, TelegramConfig
from runtime.config import RuntimeConfig
from runtime.people import session_key_for
from runtime.sessions.manager import SessionManager
from tests.policy_fakes import ExpressionBackend, frozen
from tests.support.readings import ReadingBackend, conversation, plain, reading

ALL_KINDS = ("pursue", "share", "disagree", "decline", "defer", "redirect", "close", "rest")


class PhaseLog:
    """A scripted backend that also notes the purpose of every call, in order."""

    def __init__(self, inner: ReadingBackend) -> None:
        self.inner = inner
        self.phases: list[str] = []

    def generate(self, system_prompt: str, user_message: str) -> str:
        self.phases.append(active_phase() or "unnamed")
        return self.inner.generate(system_prompt, user_message)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


# ---------------------------------------------------------------------------
# The reader's input
# ---------------------------------------------------------------------------

def _context_parts():
    current_self = {
        "opinions": {"tea": {"content": "Green tea is best cold.", "strength": 0.6}},
        "dispositions": {"pride": 0.4}, "revision": 7, "birth_hash": "abc", "schema_version": 2,
    }
    identity = {"developing_self": current_self, "recent_evolution": [{"change": "x"}],
                "relevance_query": "the message itself", "counts": {"turns": 4},
                "drives": {"curiosity": 0.5}, "empty": []}
    sources = {"self:opinions:tea": {"content": "Green tea is best cold.", "reason": "tried it",
                                     "strength": 0.62345, "domain": "opinions", "substantive": True},
               "goal:finish": {"content": "finish the essay", "strength": 0.4}}
    return dict(state={"energy": 0.512345}, authored_values={"kindness": 0.8}, dispositions={"pride": 0.4},
                current_self=current_self, conversation_sources=sources,
                available_capabilities=["fs.read_file"], identity=identity,
                meanings={"kindness": "care for others"})


def test_ordinary_reader_context_gives_each_thing_once_with_the_stable_parts_first():
    context = json.loads(reader_context(**_context_parts()))
    assert list(context) == ["authored_values", "dispositions", "meanings", "available_capabilities",
                             "current_self", "identity", "conversation_sources", "state"]
    # The developing self is given once, without the store's bookkeeping or the dispositions beside it.
    assert context["current_self"] == {"opinions": {"tea": {"content": "Green tea is best cold.", "strength": 0.6}}}
    assert context["identity"] == {"recent_evolution": [{"change": "x"}], "drives": {"curiosity": 0.5}}
    # A source that is a record of the self keeps its strength only; any other source keeps what it has.
    assert context["conversation_sources"] == {"self:opinions:tea": {"strength": 0.62},
                                               "goal:finish": {"content": "finish the essay", "strength": 0.4}}
    assert context["state"] == {"energy": 0.51}
    # Dispositions that differ from the authored ones are kept with the self.
    parts = _context_parts()
    parts["current_self"] = {**parts["current_self"], "dispositions": {"pride": 0.5}}
    assert json.loads(reader_context(**parts))["current_self"]["dispositions"] == {"pride": 0.5}


def test_research_reader_context_and_input_keep_their_earlier_shape():
    parts = _context_parts()
    context = json.loads(reader_context(**parts, research=True))
    assert list(context) == ["state", "authored_values", "dispositions", "current_self", "conversation_sources",
                             "available_capabilities", "identity", "meanings"]
    assert context["identity"]["developing_self"] == parts["current_self"]
    assert context["state"] == {"energy": 0.512345}
    recent = [{"role": "user", "content": "earlier"}]
    assert list(json.loads(_reader_input("now", recent, json.dumps(context), research=True))) == [
        "recent_context", "observation_context", "message"]


def test_ordinary_reader_input_puts_the_message_last():
    recent = [{"role": "user", "content": "earlier"}]
    given = json.loads(_reader_input("now", recent, reader_context(**_context_parts()), "it did not parse"))
    assert list(given) == ["observation_context", "recent_context", "message", "previous_answer_rejected"]
    assert given["message"] == "now"


# ---------------------------------------------------------------------------
# What the reading is asked for
# ---------------------------------------------------------------------------

def test_the_reader_estimates_four_intention_kinds_and_older_answers_still_parse():
    assert READER_PROPOSAL_KINDS == ("disagree", "defer", "redirect", "close")
    estimates = [{"kind": kind} for kind in ALL_KINDS] + ["not an entry"]
    assert [item["kind"] for item in reader_estimates(estimates)] == list(READER_PROPOSAL_KINDS)
    assert reader_estimates(None) == ()
    # The schema still names every kind, so a stored or older answer reads as before; the reading keeps it.
    enum = reading_schema(proposals=True)["properties"]["self_proposals"]["items"]["properties"]["kind"]["enum"]
    assert set(enum) == set(ALL_KINDS)
    parsed = parse_reading(json.dumps(reading(conversation("Hello"), self_proposals=[{"kind": "share"}])))
    assert parsed.self_proposals == ({"kind": "share"},)


def test_vulnerability_is_no_longer_asked_for_but_an_answer_that_states_it_is_read():
    named = lambda schema: schema["properties"]["perception"]["properties"]["nondefault"][  # noqa: E731
        "items"]["properties"]["name"]["enum"]
    assert "vulnerability" not in named(reading_schema())
    assert "vulnerability" in named(reading_schema(research=True))
    parsed = parse_reading(json.dumps(reading(conversation("x"), perception={
        "nondefault": [{"name": "vulnerability", "value": 0.7}]})))
    assert parsed.vulnerability == 0.7


# ---------------------------------------------------------------------------
# What only some parts state: one tagged list (second squeeze)
# ---------------------------------------------------------------------------

DETAILED = "Read notes/today.txt aloud, run the backup, and repeat after me: the tide turns."


def _detailed(folded: bool) -> str:
    """One reading of DETAILED in the earlier shape or as one tagged list on each part."""
    first = {"description": "read the notes aloud", "kind": "task", "source_span": "Read notes/today.txt aloud",
             "user_value": 0.8, "effort": 0.1, "uncertainty": 0.2, "autonomy_cost": 0.0, "nondefault": [],
             "value_effects": [], "evidence_refs": []}
    second = {**first, "description": "run the backup", "source_span": "run the backup"}
    third = {**first, "description": "repeat a line", "source_span": "repeat after me: the tide turns"}
    tool = {"name": "fs.read_file", "arguments": [{"name": "path", "value": "notes/today.txt", "end": ""}],
            "generate": []}
    if folded:
        first["part_details"] = [{"detail_kind": "tool", **tool}]
        second["part_details"] = [{"detail_kind": "unavailable", "unavailable": "running commands"}]
        third["part_details"] = [{"detail_kind": "reproduce", "reproduce": "the tide turns"}]
    else:
        first.update(tool=[tool])
        second.update(unavailable=["running commands"])
        third.update(reproduce="the tide turns")
    return json.dumps(reading(first, second, third, perception={"evidence": []}))


def test_an_ordinary_reading_states_what_only_some_parts_say_in_one_tagged_list():
    component = reading_schema()["properties"]["request_components"]["items"]["properties"]
    assert list(component)[-1] == "part_details" and not {"role", "tool", "ends", "unavailable"} & set(component)
    kinds = [variant["properties"]["detail_kind"]["enum"] for variant in component["part_details"]["items"]["anyOf"]]
    assert kinds == [["role"], ["tool"], ["reproduce"], ["ends"], ["unavailable"], ["disclosure_links"]]
    # Research keeps its earlier fields; the parser reads both shapes to the same parts.
    research = reading_schema(research=True)["properties"]["request_components"]["items"]["properties"]
    assert "part_details" not in research and {"role", "tool", "ends", "unavailable"} <= set(research)
    folded = parse_reading(_detailed(True), require_content=True)
    earlier = parse_reading(_detailed(False), require_content=True)
    assert folded.request_components == earlier.request_components
    assert folded.component_reports == earlier.component_reports
    read, backup, repeat = (folded.component_reports[key] for key in ("c0", "c1", "c2"))
    assert [(tool.tool, tool.arguments) for tool in read.tools] == [("fs.read_file", (("path", "notes/today.txt"),))]
    assert backup.unavailable == "running commands" and repeat.reproduce == "the tide turns"
    # A component states one empty list where it stated six fields before.
    assert len(json.dumps({"part_details": []})) < len(json.dumps(
        {"role": [], "tool": [], "reproduce": "", "ends": [], "unavailable": [], "disclosure_links": []})) // 4


# ---------------------------------------------------------------------------
# Writer and review inputs: what stays the same first (second squeeze)
# ---------------------------------------------------------------------------

def _writer_prompt(decision, *, research: bool = False) -> str:
    backend = ExpressionBackend(drafts=["Fine."])
    ctx = PipelineContext(turn_decision=decision, research_mode=research,
                          life_history_context={"worldview_lines": ["Steady weather suits me."]})
    ResponseGenerator(backend).generate(ctx, "Hello there.")
    return backend.calls[0][0]


def test_the_writer_prompt_keeps_what_stays_the_same_ahead_of_this_turns_controls():
    from os.path import commonprefix

    from core.dignity import CONTRACT_HEADER, CONTROLS_HEADER, EXPRESSION_CONTRACT, hidden_instructions
    from core.dual_process.generator import expression_contract

    one = frozen(components=(RequestComponent("c0", "say hello", user_value=0.9, effort=0.05),))
    two = frozen(components=(RequestComponent("c0", "answer the question", user_value=0.6, effort=0.2),
                             RequestComponent("c1", "say goodbye", user_value=0.5, effort=0.05)))
    first, second = _writer_prompt(one), _writer_prompt(two)
    # Two turns with different decisions share the contract: only what follows it differs.
    assert EXPRESSION_CONTRACT in commonprefix([first, second])
    assert first.index(CONTRACT_HEADER) < first.index(CONTROLS_HEADER)
    # The contract the reviewer is shown still ends where this turn's controls begin.
    assert hidden_instructions(first) == expression_contract(one)[len(CONTRACT_HEADER):].strip()
    assert CONTROLS_HEADER.strip() not in hidden_instructions(first)
    # Research keeps its order: the controls, then the contract last.
    research = _writer_prompt(one, research=True)
    assert research.endswith(expression_contract(one, research=True))
    assert research.index(CONTROLS_HEADER) < research.index(CONTRACT_HEADER)


def test_the_review_input_starts_with_the_contract_outside_research():
    from core.review import review_evidence, reviewer_input

    decision = frozen(components=(RequestComponent("c0", "say hello", user_value=0.9, effort=0.05),))
    ordinary = review_evidence(user_message="Hello there.", decision=decision, hidden_instructions="The contract.")
    assert list(ordinary)[0] == "hidden_instructions"
    assert reviewer_input("Hi.", ordinary).startswith('{"hidden_instructions": "The contract."')
    assert json.loads(reviewer_input("Hi.", ordinary))["draft"] == "Hi."
    research = review_evidence(user_message="Hello there.", decision=decision, hidden_instructions="The contract.",
                               research=True)
    assert list(research)[:2] == ["user_message", "decision"] and list(research)[-1] == "hidden_instructions"


# ---------------------------------------------------------------------------
# A reply-length wish said in this very message
# ---------------------------------------------------------------------------

def _writer_turn(backend: ReadingBackend) -> dict:
    for _, user_message in backend.calls:
        marker = "Current turn (respond to this):\n"
        if marker in user_message:
            return json.loads(user_message.split(marker, 1)[1].split("\n", 1)[0])
    raise AssertionError("no writer call")


def test_a_reply_length_wish_reaches_the_writer_in_the_turn_it_is_said():
    backend = ReadingBackend(lambda text: reading(conversation(text), reply_length="shorter"))
    pipeline = CognitivePipeline(backend)
    try:
        result = pipeline.process("Keep it brief from now on.", "u")
    finally:
        pipeline.close()
    assert result.debug.short_replies is True
    assert _writer_turn(backend)["reply_length"] == "shorter"


def test_no_wish_adds_nothing_to_the_writers_turn():
    backend = ReadingBackend(plain)
    pipeline = CognitivePipeline(backend)
    try:
        pipeline.process("How was your day?", "u")
    finally:
        pipeline.close()
    assert "reply_length" not in _writer_turn(backend)


def test_a_reply_length_wish_stays_with_the_reading_when_something_was_declined():
    # Review finding 1: the trial's "write concisely" was read as a task and declined. The
    # writer is given that turn's wish only when nothing was declined, so it is not told to
    # do the declined work.
    def writer_turn(decision) -> dict:
        backend = ExpressionBackend(drafts=["I will not do that."])
        ctx = PipelineContext(turn_decision=decision, appraisal_frame=AppraisalFrame(reply_length="shorter"))
        ResponseGenerator(backend).generate(ctx, "Write concisely from now on.")
        return json.loads(backend.calls[0][1].split("Current turn (respond to this):\n")[1])

    declined = frozen(components=(RequestComponent("c0", "write concisely", effort=1.0),),
                      personality=replace(Personality(), values=(("kindness", 0.0), ("autonomy", 1.0))))
    assert declined.declined == ("c0",)
    assert "reply_length" not in writer_turn(declined)
    granted = frozen(components=(RequestComponent("c0", "answer the question", user_value=0.9, effort=0.05),))
    assert not granted.declined
    assert writer_turn(granted)["reply_length"] == "shorter"


# ---------------------------------------------------------------------------
# Optional work after the reply
# ---------------------------------------------------------------------------

EMPTY_DIGEST = json.dumps({"summary": "An ordinary exchange.", "confidence": 1.0, "salience": 0.1,
                           "self_updates": []})


class DevelopmentModel(PhaseLog):
    """A scripted backend whose development calls answer with a whole digest, and can be held."""

    def __init__(self) -> None:
        super().__init__(ReadingBackend(plain, drafts=("Noted.",)))
        self.hold = threading.Event()
        self.hold.set()
        self.asked = threading.Event()

    def generate(self, system_prompt: str, user_message: str) -> str:
        phase = active_phase() or "unnamed"
        if phase != "self_development":
            return super().generate(system_prompt, user_message)
        self.phases.append(phase)
        self.asked.set()
        assert self.hold.wait(30)
        return EMPTY_DIGEST


def _session(tmp_path: Path) -> tuple[SessionManager, list[DevelopmentModel]]:
    made: list[DevelopmentModel] = []

    def factory():
        made.append(DevelopmentModel())
        return made[-1]

    return SessionManager(RuntimeConfig(data_dir=str(tmp_path / "data")), backend_factory=factory), made


def _models(pipeline) -> tuple[DevelopmentModel, DevelopmentModel]:
    """The backend of the turns and the one of the work after the reply (each its own instance)."""
    return pipeline._llm_backend.initialize(), pipeline._after_reply_backend.initialize()


def test_in_a_session_development_waits_for_a_quiet_moment_and_the_next_turn_does_not_wait(tmp_path: Path):
    manager, _ = _session(tmp_path)
    key = session_key_for(manager.config, "web", "pat", "chat")

    async def run():
        try:
            await manager.handle_message("web", "pat", "chat", "First thing.")
            await manager.handle_message("web", "pat", "chat", "Second thing.")
            pipeline = manager.active_sessions[key].pipeline
            turns, after = _models(pipeline)
            # Two turns make an episode due; its model call has not been made while the person waited.
            assert pipeline.has_pending_development
            assert "self_development" not in turns.phases + after.phases
            assert manager.active_sessions[key].last_debug.self_development["status"] == "pending"
            # The channel's hook does it once the reply is out, through its own backend.
            await schedule_session_thought(manager, key)
            await drain_pending_thoughts(timeout=30)
            assert not pipeline.has_pending_development
            assert after.phases.count("self_development") == 1 and "self_development" not in turns.phases
            assert pipeline._development_history == []
            # Owed work does not hold up the next turn: it proceeds, and the work waits for a quiet moment.
            await manager.handle_message("web", "pat", "chat", "Third thing.")
            await manager.handle_message("web", "pat", "chat", "Fourth thing.")
            assert pipeline.has_pending_development
            await manager.handle_message("web", "pat", "chat", "Fifth thing.")
            assert after.phases.count("self_development") == 1
            assert pipeline.has_pending_development and len(pipeline._development_history) == 3
            await schedule_session_thought(manager, key)
            await drain_pending_thoughts(timeout=30)
            # One episode of the three turns, once; the units after it find nothing more owed.
            assert after.phases.count("self_development") == 2
            assert not pipeline.has_pending_development and pipeline._development_history == []
        finally:
            await manager.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("chat", ["chat", "other"])
def test_a_turn_during_the_development_call_goes_on_and_the_result_is_applied_under_the_lock(tmp_path: Path,
                                                                                            chat: str):
    # Review finding 3b and finding 4: the person's next turn, in the same chat or a second chat of
    # the same person, does not wait for the call; what the call found is applied afterwards, under
    # the person's lock, and the turn said meanwhile stays held for the next episode.
    manager, _ = _session(tmp_path)
    key = session_key_for(manager.config, "web", "pat", "chat")

    async def run():
        try:
            await manager.handle_message("web", "pat", "chat", "First thing.")
            await manager.handle_message("web", "pat", "chat", "Second thing.")
            session = manager.active_sessions[key]
            pipeline = session.pipeline
            _, after = _models(pipeline)
            after.hold.clear()
            applied_under_lock: list[bool] = []
            apply = pipeline.apply_pending_development

            def watched_apply():
                applied_under_lock.append(session._user_lock.locked())
                return apply()

            pipeline.apply_pending_development = watched_apply
            await schedule_session_thought(manager, key)
            assert await asyncio.to_thread(after.asked.wait, 10)
            try:
                # The call is under way; a turn of this person goes on without waiting for it.
                reply = await asyncio.wait_for(manager.handle_message("web", "pat", chat, "Third thing."), 10)
                assert reply
                assert pipeline.has_pending_development
            finally:
                after.hold.set()
            await drain_pending_thoughts(timeout=30)
            assert applied_under_lock and all(applied_under_lock)
            held = [turn["user"] for turn in pipeline._development_history]
            assert held == (["Third thing."] if chat == "chat" else [])
            assert pipeline._development_new == len(held)
        finally:
            after.hold.set()
            await manager.shutdown()

    asyncio.run(run())


def test_no_development_step_waits_for_after_the_reply_once_no_call_is_left(tmp_path: Path):
    # Review finding 2: the character's own results may spend the turn's last optional call after
    # the turn joined the episode. Then no step is left for after the reply, so no description
    # claim is spent without a model being asked.
    backend = PhaseLog(ReadingBackend(plain, drafts=("Noted.",)))
    pipeline = CognitivePipeline(backend, runtime_config=RuntimeConfig(data_dir=str(tmp_path / "data")))
    described: list[object] = []
    pipeline._description_due = lambda: True
    pipeline._describe_self = lambda model: described.append(model) or {"status": "written"}
    try:
        st = _TurnState(user_message="A thing.", user_id="u", debug=DebugState(user_message="A thing.", user_id="u"))
        st.gen_result = GenerationResult(response="Noted.")
        st.debug.delivery_outcome = "delivered"
        calls: list[dict] = []
        with inference.inference_turn(calls, max_calls=1):
            pipeline._record_live_development(st)
            calls.append({"purpose": "self_development"})      # its own results took the last call
            pipeline._defer_development(st, sessions_due=False)
        assert not pipeline.has_pending_development
        pipeline.complete_pending_development()
        assert described == []
    finally:
        pipeline.close()


def test_owed_development_is_dropped_when_discarded(tmp_path: Path):
    manager, made = _session(tmp_path)
    key = session_key_for(manager.config, "web", "pat", "chat")

    async def run():
        try:
            await manager.handle_message("web", "pat", "chat", "First thing.")
            await manager.handle_message("web", "pat", "chat", "Second thing.")
            pipeline = manager.active_sessions[key].pipeline
            assert pipeline.has_pending_development
            pipeline.discard_pending_development()
            assert not pipeline.has_pending_development
            assert pipeline.complete_pending_development() is False
            assert "self_development" not in made[0].phases
        finally:
            await manager.shutdown()

    asyncio.run(run())


def test_a_pipeline_on_its_own_finishes_its_development_before_it_returns(tmp_path: Path):
    backend = PhaseLog(ReadingBackend(plain, drafts=("Noted.",)))
    pipeline = CognitivePipeline(backend, runtime_config=RuntimeConfig(data_dir=str(tmp_path / "data")))
    try:
        pipeline.process("First thing.", "u")
        pipeline.process("Second thing.", "u")
        assert not pipeline.has_pending_development
        assert "self_development" in backend.phases
        assert backend.phases.index("self_development") > len(backend.phases) - 1 - backend.phases[::-1].index(
            "generation")
    finally:
        pipeline.close()


# ---------------------------------------------------------------------------
# The action proposal before the decision
# ---------------------------------------------------------------------------

def test_the_action_proposal_before_the_decision_gets_no_share_of_a_long_request_timeout():
    slow = SimpleNamespace(_timeout=120.0)
    assert inference._optional_timeout(slow, None) == 30.0
    assert inference._optional_timeout(slow, None, before_reply=True) == inference.OPTIONAL_TIMEOUT_SECONDS
    observed = SimpleNamespace(latency_seconds=6.0)
    assert inference._optional_timeout(slow, observed, before_reply=True) == 12.0
    assert inference._optional_timeout(SimpleNamespace(_timeout=5.0), observed, before_reply=True) == 5.0


# ---------------------------------------------------------------------------
# Typing signs
# ---------------------------------------------------------------------------

class _OrderedClient:
    def __init__(self) -> None:
        self.events: list[str] = []

    async def send_typing(self, chat_id: int) -> None:
        self.events.append("typing")

    async def send_message(self, chat_id: int, text: str) -> dict:
        self.events.append("send")
        await asyncio.sleep(0.05)   # a slow network: the typing loop would keep running meanwhile
        self.events.append("sent")
        return {}


def test_telegram_stops_typing_before_the_reply_is_sent(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(telegram_channel, "_TYPING_INTERVAL", 0.005)

    async def handle_message(*_args):
        await asyncio.sleep(0.03)
        return "Here you are."

    manager = SimpleNamespace(config=RuntimeConfig(data_dir=str(tmp_path / "data")), active_sessions={},
                              handle_message=handle_message)
    client = _OrderedClient()
    channel = TelegramChannel(client, manager, TelegramConfig(token="x"))
    asyncio.run(channel._process_message("7", 7, "hi"))
    assert "typing" in client.events and client.events[-2:] == ["send", "sent"]
    assert "typing" not in client.events[client.events.index("send"):]


def test_the_console_shows_a_typing_sign_only_on_a_terminal(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    shown = Terminal()
    monkeypatch.setattr(console_channel.sys, "stdout", shown)
    with console_channel._thinking_sign():
        assert shown.getvalue() == console_channel._THINKING_SIGN
    assert shown.getvalue().endswith("\r")
    piped = io.StringIO()
    monkeypatch.setattr(console_channel.sys, "stdout", piped)
    with console_channel._thinking_sign():
        pass
    assert piped.getvalue() == ""


# ---------------------------------------------------------------------------
# The turn bench, offline
# ---------------------------------------------------------------------------

def _tree_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(folder)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def test_the_turn_bench_times_each_call_on_a_copy_and_reports_no_secret(tmp_path: Path):
    from openrook_tools.turn_bench import NEXT_TURN_WAITS_FOR, after_reply_times, prepare_workspace, render, run_bench

    source = tmp_path / "source"
    data = source / "data"
    data.mkdir(parents=True)
    (data / "keep.txt").write_text("untouched", encoding="utf-8")
    soul = source / "soul.yaml"
    soul.write_text(Path("config/soul.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    config = source / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(data), llm_api_key="h4-secret-api-key", owner_token="h4-secret-owner-token",
                  api_key="h4-secret-chat-key").write_yaml(str(config))
    before = _tree_hash(source)

    work_config = prepare_workspace(config, data, soul, tmp_path / "work")
    report = run_bench(work_config, ["Hello there.", "How are you?"], account="bench",
                       backend_factory=lambda _config: ReadingBackend(plain, drafts=("Fine, thanks.",)))

    assert _tree_hash(source) == before
    assert [turn["turn"] for turn in report["turns"]] == [1, 2]
    assert all(turn["reply"] == "Fine, thanks." for turn in report["turns"])
    phases = [(call["stage"], call["phase"]) for call in report["turns"][0]["calls"]]
    assert ("before_reply", "appraisal") in phases and ("before_reply", "generation") in phases
    assert report["turns"][0]["components"] == [
        {"id": "c0", "kind": "conversation", "description": "Hello there.", "granted": True,
         "value_effects": [], "evidence_refs": []}]
    assert report["summary"]["median_wait"] is not None
    # Beside each wait: the work after the reply by purpose, and what a person answering at once
    # would wait for (the thought and lie capture only; development waits for a quiet moment).
    first, second = report["turns"]
    assert second["after_by_purpose"] == after_reply_times(second["calls"])
    assert "self_development" in second["after_by_purpose"]
    assert after_reply_times([
        {"stage": "after_reply", "phase": "private_thought", "seconds": 4.0},
        {"stage": "after_reply", "phase": "self_development", "seconds": 9.0},
        {"stage": "before_reply", "phase": "appraisal", "seconds": 6.0}]) == {
            "private_thought": 4.0, "self_development": 9.0}
    assert first["fast_reply_waits_seconds"] == round(sum(
        seconds for purpose, seconds in first["after_by_purpose"].items() if purpose in NEXT_TURN_WAITS_FOR), 2)
    assert NEXT_TURN_WAITS_FOR == ("private_thought", "lie_capture")
    assert all(call["requests"] == 0 and call["request_seconds"] == [] for call in first["calls"])
    text = json.dumps(report) + render(report)
    assert "h4-secret" not in text


# ---------------------------------------------------------------------------
# Identity records in the writer's prompt
# ---------------------------------------------------------------------------

def test_the_writer_gets_experiences_without_the_stores_digestion_record():
    from core.dual_process.generator import _identity_records_for_prompt

    experience = {"id": 2, "content_summary": "A first conversation.", "raw_excerpt": "hello",
                  "participants": ["Mara", "pat"], "metadata": {"development": {"steps": ["x"] * 50}}}
    records = {"experiences": [experience], "evolution_events": [{"id": 1, "reason": "grounded"}]}
    ordinary = _identity_records_for_prompt(SimpleNamespace(
        life_history_context={"identity_records": records}, research_mode=False))
    assert ordinary == {"experiences": [{key: value for key, value in experience.items() if key != "metadata"}],
                        "evolution_events": [{"id": 1, "reason": "grounded"}]}
    assert experience["metadata"]   # the record itself is not changed
    research = _identity_records_for_prompt(SimpleNamespace(
        life_history_context={"identity_records": records}, research_mode=True))
    assert research is records
