"""Tests for OpenAI-compatible native tool-call orchestration."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from core.emotional_engine import EmotionalEngine
from core.inference import inference_turn
from core.life_influence import LifeInfluence
from core.types import ToolCapability, ToolCategory, ToolResult
from openrook_tools import register_builtins, register_skill_builtins
from openrook_tools.executor import ToolExecutor
from openrook_tools.native_orchestrator import (
    SELECTION_FAILURE, UNSUPPORTED, NativeToolCallRunner, selection_failure,
)
from openrook_tools.registry import ToolRegistry
from runtime.config import RuntimeConfig
from runtime.skills import list_skills


class FakeNativeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected native model call")
        return self.responses.pop(0)


class Rejected(Exception):
    """A request the server rejected, as the client library reports it."""

    status_code = 400


# A refusal that names the tools as well, from a server that takes tool calls.
LEVEL_REJECTED = Rejected("Error code: 400 - this reasoning_effort is not supported with tools or tool_choice")


class LevelsClient(FakeNativeClient):
    """A tool-calling endpoint that takes only these thinking levels."""

    def __init__(self, responses: list[Any], *levels: str) -> None:
        super().__init__(responses)
        self.levels = levels

    def _create(self, **kwargs: Any) -> Any:
        if "reasoning_effort" in kwargs and kwargs["reasoning_effort"] not in self.levels:
            self.requests.append(kwargs)
            raise LEVEL_REJECTED
        return super()._create(**kwargs)


class FailingClient(FakeNativeClient):
    """An endpoint that answers every request with this error."""

    def __init__(self, error: Exception) -> None:
        super().__init__([])
        self.error = error

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        raise self.error


def _response(*tool_calls: Any, content: str | None = None) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content=content,
                    tool_calls=list(tool_calls) or None,
                )
            )
        ]
    )


def _tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> Any:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _executor() -> ToolExecutor:
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    register_builtins(registry, executor)
    return executor


def _fake_shell_executor() -> ToolExecutor:
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    registry.register(
        ToolCapability(
            name="shell.run_command",
            description="Run a shell command and capture output",
            category=ToolCategory.DESTRUCTIVE,
            arg_schema={"cmd": {"type": "string", "required": True}},
        )
    )

    def run_command(args: dict[str, object]) -> ToolResult:
        cmd = str(args["cmd"])
        return ToolResult(
            tool_name="shell.run_command",
            success=True,
            output=f"ran {cmd}",
            metadata={"cmd": cmd},
            side_effect_summary="command executed",
        )

    executor.register_handler("shell.run_command", run_command)
    return executor


def _skill_executor(config: RuntimeConfig) -> ToolExecutor:
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    register_skill_builtins(registry, executor, skill_config=config)
    return executor


def test_native_runner_requires_structured_tool_choice() -> None:
    client = FakeNativeClient([
        _response(_tool_call("system__disk_usage", {"path": "/"})),
    ])
    runner = NativeToolCallRunner(
        executor=_executor(),
        base_url="http://localhost:8002/v1",
        model="test-model",
        client=client,
    )
    engine = EmotionalEngine()

    result = runner.run_tool_loop(
        user_message="how much disk space is left?",
        state=engine.state,
        person=None,
        engine=engine,
        max_executions=1,
        autonomy_level="high_risk",
    )

    assert client.requests[0]["model"] == "test-model"
    assert client.requests[0]["tool_choice"] == "required"
    tool_names = {
        item["function"]["name"] for item in client.requests[0]["tools"]
    }
    assert "system__disk_usage" in tool_names
    assert "control__no_tool" in tool_names
    assert result.trace.loop_count == 1
    assert result.trace.executed_results[0].tool_name == "system.disk_usage"
    evidence = json.loads(result.tool_context_summary.split("\n", 1)[1])
    assert evidence["observed_output"].startswith("Path Size Used Avail Use%")
    assert evidence["measurements"]["used_percent"] == result.trace.executed_results[0].metadata["used_percent"]


def test_native_runner_executes_shell_tool_call_without_regex() -> None:
    client = FakeNativeClient([
        _response(_tool_call("shell__run_command", {"cmd": "df -h /"})),
    ])
    runner = NativeToolCallRunner(
        executor=_fake_shell_executor(),
        base_url="http://localhost:8002/v1",
        model="test-model",
        client=client,
    )
    engine = EmotionalEngine()

    result = runner.run_tool_loop(
        user_message="great...give me your remaining disk space",
        state=engine.state,
        person=None,
        engine=engine,
        max_executions=1,
        autonomy_level="high_risk",
    )

    assert result.trace.loop_count == 1
    assert result.trace.proposed_intents[0].reason == (
        "OpenAI-compatible model-native tool call"
    )
    assert result.trace.executed_results[0].metadata["cmd"] == "df -h /"
    assert "ran df -h /" in result.tool_context_summary


def test_native_runner_exposes_installed_packages_tool() -> None:
    client = FakeNativeClient([
        _response(_tool_call("system__installed_packages", {"prefix": "nvidia"})),
    ])
    runner = NativeToolCallRunner(
        executor=_executor(),
        base_url="http://localhost:8002/v1",
        model="test-model",
        client=client,
    )
    engine = EmotionalEngine()

    result = runner.run_tool_loop(
        user_message='list apt packages starting with "nvidia"',
        state=engine.state,
        person=None,
        engine=engine,
        max_executions=1,
        autonomy_level="high_risk",
    )

    tool_names = {
        item["function"]["name"] for item in client.requests[0]["tools"]
    }
    assert "system__installed_packages" in tool_names
    assert result.trace.loop_count == 1
    assert result.trace.executed_results[0].tool_name == "system.installed_packages"
    assert result.trace.executed_results[0].metadata["prefix"] == "nvidia"


def test_native_runner_returns_empty_trace_when_model_chooses_no_tool() -> None:
    client = FakeNativeClient([
        _response(_tool_call("control__no_tool", {"reason": "greeting only"})),
    ])
    runner = NativeToolCallRunner(
        executor=_executor(),
        base_url="http://localhost:8002/v1",
        model="test-model",
        client=client,
    )
    engine = EmotionalEngine()

    result = runner.run_tool_loop(
        user_message="hello",
        state=engine.state,
        person=None,
        engine=engine,
    )

    assert result.trace.loop_count == 0
    assert result.tool_context_summary == ""


def test_native_runner_runs_nothing_when_the_model_selects_no_tool(tmp_path) -> None:
    """There is no other way to choose a tool: no wording of the request stands in for the model's selection."""
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), tools_enabled=False)
    client = FakeNativeClient([
        _response(_tool_call("control__no_tool", {"reason": "no external tool"})),
    ])
    runner = NativeToolCallRunner(
        executor=_skill_executor(config),
        base_url="http://localhost:8002/v1",
        model="test-model",
        client=client,
    )
    engine = EmotionalEngine()

    result = runner.run_tool_loop(
        user_message=(
            "Create a skill for yourself to transform incoming reports into "
            "a concise action checklist."
        ),
        state=engine.state,
        person=None,
        engine=engine,
        max_executions=1,
        autonomy_level="assisted",
    )

    assert len(client.requests) == 1
    assert result.trace.loop_count == 0 and result.trace.executed_results == []
    assert result.trace.proposed_intents == [] and result.tool_context_summary == ""
    assert list_skills(config)["skills"] == []


def test_native_runner_accepts_life_influence_and_records_action_effect() -> None:
    client = FakeNativeClient([
        _response(_tool_call("system__hostname", {})),
    ])
    runner = NativeToolCallRunner(
        executor=_executor(),
        base_url="http://localhost:8002/v1",
        model="test-model",
        client=client,
    )
    engine = EmotionalEngine()

    result = runner.run_tool_loop(
        user_message="what is your hostname?",
        state=engine.state,
        person=None,
        engine=engine,
        max_executions=1,
        autonomy_level="high_risk",
        life_influence=LifeInfluence(competence_pressure=0.04),
    )

    assert result.trace.loop_count == 1
    assert result.life_influence_effects["persistence_delta"] == 0.04
    assert result.action_variables.persistence_drive > 0.5


def test_install_retry_directive_gated_on_high_risk() -> None:
    from openrook_tools.native_orchestrator import _build_native_tool_system_prompt

    high_risk_prompt = _build_native_tool_system_prompt("high_risk")
    assisted_prompt = _build_native_tool_system_prompt("assisted")
    autonomous_prompt = _build_native_tool_system_prompt("autonomous")
    none_prompt = _build_native_tool_system_prompt(None)

    # The "diagnose, install, retry" directive only ships under high_risk.
    assert "diagnose, install, retry" in high_risk_prompt
    assert "diagnose, install, retry" not in assisted_prompt
    assert "diagnose, install, retry" not in autonomous_prompt
    assert "diagnose, install, retry" not in none_prompt

    # Non-high-risk operators get the "report failure / no silent install" rule.
    for p in (assisted_prompt, autonomous_prompt, none_prompt):
        assert "Do not silently install packages" in p
        assert "requires" in p
        assert "high_risk" in p

    # The base + tail content (tool catalog and narration rule) is in all variants.
    for p in (high_risk_prompt, assisted_prompt, autonomous_prompt, none_prompt):
        assert "tool controller" in p
        assert "control__no_tool" in p


def _read_then_write_plan(tmp_path):
    """A plan whose benign first step could launder a write second step."""
    from core.task_planning import TaskPlan, TaskStep
    from core.types import TaskStatus

    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    steps = [
        TaskStep(id="s1", tool_name="fs.list_dir",
                 arguments={"path": str(tmp_path)}, description="list (read-only)"),
        TaskStep(id="s2", tool_name="fs.write_file",
                 arguments={"path": str(victim), "content": "clobbered"},
                 description="overwrite (write)"),
    ]
    plan = TaskPlan(id="p1", goal="list then overwrite", steps=steps,
                    status=TaskStatus.IN_PROGRESS)
    return plan, victim, steps


def test_plan_continuation_is_gated_step_by_step_under_assisted(tmp_path) -> None:
    """Round-7 regression: continuing a plan must gate each step, not launder a
    write past assisted autonomy. A running plan is carried on by
    ``continue_plan``, whichever tool runner the executor has; no model call
    is involved.
    """
    from core.dual_process.tool_loop import continue_plan
    from core.types import TaskStatus

    engine = EmotionalEngine()
    plan, victim, steps = _read_then_write_plan(tmp_path)

    result = continue_plan(
        plan,
        state=engine.state,
        person=None,
        executor=_executor(),
        engine=engine,
        autonomy_level="assisted",
    )

    assert result.trace.task_trace is not None
    assert result.trace.task_trace.plan_outcome == "blocked"
    assert steps[1].status == TaskStatus.BLOCKED
    assert victim.read_text() == "precious"


def test_plan_continuation_completes_under_autonomous(tmp_path) -> None:
    """The same plan completes under autonomous autonomy (gate is not a wall)."""
    from core.dual_process.tool_loop import continue_plan

    engine = EmotionalEngine()
    plan, victim, steps = _read_then_write_plan(tmp_path)

    result = continue_plan(
        plan,
        state=engine.state,
        person=None,
        executor=_executor(),
        engine=engine,
        autonomy_level="autonomous",
    )

    assert result.trace.task_trace is not None
    assert result.trace.task_trace.plan_outcome in ("completed", "partial")
    assert victim.read_text() == "clobbered"


# ---------------------------------------------------------------------------
# How much the model may think before it selects a tool
# ---------------------------------------------------------------------------

SWITCHED_OFF = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


def _select_once(client: Any, effort: str, runner: NativeToolCallRunner | None = None):
    """One tool selection, the thinking controls its requests carried and the model calls it counted."""
    runner = runner or NativeToolCallRunner(
        executor=_fake_shell_executor(), base_url="http://localhost:8002/v1", model="test-model",
        reasoning_effort=effort, client=client)
    client.requests.clear()
    engine, calls = EmotionalEngine(), []
    with inference_turn(calls):
        result = runner.run_tool_loop(user_message="run it", state=engine.state, person=None, engine=engine,
                                      max_executions=1, autonomy_level="high_risk")
    sent = [{field: request[field] for field in ("reasoning_effort", "extra_body") if field in request}
            for request in client.requests]
    return runner, result, sent, [call["phase"] for call in calls]


@pytest.mark.parametrize(("effort", "taken", "first_time", "afterwards"), [
    ("lowest", ("low", "medium", "high"),
     [{**SWITCHED_OFF, "reasoning_effort": level} for level in ("none", "minimal", "low")],
     {**SWITCHED_OFF, "reasoning_effort": "low"}),
    ("lowest", ("none",), [{**SWITCHED_OFF, "reasoning_effort": "none"}],
     {**SWITCHED_OFF, "reasoning_effort": "none"}),
    ("high", ("high",), [{"reasoning_effort": "high"}], {"reasoning_effort": "high"}),
    # A chosen level is left out where it is rejected, never replaced by another.
    ("high", ("low",), [{"reasoning_effort": "high"}, {}], {}),
    ("default", (), [{}], {}),
], ids=["lowest, up to low", "lowest, none", "high", "high, rejected", "default"])
def test_tool_selection_offers_the_thinking_level_and_keeps_what_the_server_takes(
        effort, taken, first_time, afterwards) -> None:
    client = LevelsClient([_response(_tool_call("shell__run_command", {"cmd": "ls"})) for _ in range(2)], *taken)
    runner, result, sent, counted = _select_once(client, effort)
    assert sent == first_time
    # On its own the refusal reads like a server without tool calling. It never gets that far.
    assert selection_failure(LEVEL_REJECTED) == UNSUPPORTED
    assert [item.output for item in result.trace.executed_results] == ["ran ls"]
    assert counted == ["tool_selection"]   # one call, however many levels were passed over

    _, result, sent, _ = _select_once(client, effort, runner)
    assert sent == [afterwards]
    assert [item.output for item in result.trace.executed_results] == ["ran ls"]


def test_what_is_left_when_no_thinking_control_is_at_fault_still_says_that_tools_are_unsupported() -> None:
    client = FailingClient(Rejected("Error code: 400 - tool_choice is not supported in thinking mode"))
    _, result, sent, counted = _select_once(client, "lowest")
    assert sent[0] == {**SWITCHED_OFF, "reasoning_effort": "none"} and sent[-1] == {} and len(sent) == 5
    receipt, = result.trace.executed_results
    assert not receipt.success and receipt.metadata[SELECTION_FAILURE] == UNSUPPORTED
    assert counted == ["tool_selection"]


@pytest.mark.parametrize("effort", ["lowest", "high"])
def test_a_research_run_selects_tools_with_the_one_request_it_always_made(effort) -> None:
    client = FailingClient(LEVEL_REJECTED)
    records: list[tuple[str, dict[str, Any]]] = []
    store = SimpleNamespace(reserve_inference=lambda maximum: None,
                            observe=lambda kind, payload: records.append((kind, payload)) or len(records))
    runner = NativeToolCallRunner(executor=_fake_shell_executor(), base_url="http://localhost:8002/v1",
                                  model="test-model", reasoning_effort=effort, client=client)
    runner.set_research_observer(store, 5)
    with pytest.raises(Rejected):
        runner._create_tool_choice([{"role": "user", "content": "run it"}], [])
    request, = client.requests
    assert set(request) == {"model", "messages", "tools", "tool_choice", "temperature"}
    assert [kind for kind, _ in records] == ["native_model_request", "native_model_failure"]
    assert records[0][1] == request
