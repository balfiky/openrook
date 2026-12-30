"""How much the model may think: the setting, the levels a server is offered, and what is remembered."""

from __future__ import annotations

import copy
import html
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient

from interface import api
from interface.routes_admin_config import AdminLLMTestRequest, _admin_config_for_llm_test
from interface.setup import _run_terminal_setup
from runtime.config import VALID_REASONING_EFFORTS, RuntimeConfig
from runtime.llm.backend import OpenAICompatibleLLMBackend, create_llm_backend
from runtime.llm.diagnostics import llm_health, record_llm_health
from runtime.research_store import ResearchStore
from runtime.tools import create_tool_executor

THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
LEAST = {**THINKING_OFF, "reasoning_effort": "none"}
SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
OWNER = {"Authorization": "Bearer owner-secret"}


def controls(request: dict) -> dict:
    """The thinking controls one request carried."""
    return {field: request[field] for field in ("chat_template_kwargs", "reasoning_effort") if field in request}


def server(*levels: str, unknown: tuple[str, ...] = ()):
    """A server that takes only these thinking levels and names whatever it rejects."""
    def answer(request: dict) -> tuple[int, str]:
        for field in unknown:
            if field in request:
                return 400, f"Unrecognized request argument supplied: {field}"
        level = request.get("reasoning_effort")
        if level is not None and level not in levels:
            return 400, f"Unsupported reasoning_effort: {level}"
        return 200, ""
    return answer


@pytest.fixture
def connect(monkeypatch):
    """Make a real backend whose server is ``answer(request) -> (status, error text)``."""
    made = []

    def attach(backend, answer):
        made.append(backend)
        sent: list[dict] = []

        def post(_url, **kwargs):
            sent.append(copy.deepcopy(kwargs["json"]))
            status, text = answer(sent[-1])
            response = requests.Response()
            response.status_code = status
            response._content = (text or json.dumps({"choices": [{"message": {"content": "ok"}}]})).encode()
            return response

        monkeypatch.setattr(backend._session, "post", post)
        return backend, sent

    def make(answer, **options):
        return attach(OpenAICompatibleLLMBackend(
            base_url="http://localhost:1/v1", model="offline-fixture", **options), answer)

    make.attach = attach
    yield make
    for backend in made:
        backend.close()


# ---------------------------------------------------------------------------
# "lowest": the least thinking the server accepts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("accepted", "offered"), [
    (("none", "low", "medium", "high"), ["none"]),
    (("minimal", "low", "medium", "high"), ["none", "minimal"]),
    (("low", "medium", "high"), ["none", "minimal", "low"]),
    ((), ["none", "minimal", "low", None]),
], ids=["none", "minimal", "low", "no level at all"])
def test_lowest_settles_on_the_first_accepted_level_and_starts_there_next_time(connect, accepted, offered):
    backend, sent = connect(server(*accepted))
    assert backend.generate("system", "user") == "ok"
    assert [request.get("reasoning_effort") for request in sent] == offered
    # The other control was never rejected, so it is still sent.
    assert all(request["chat_template_kwargs"] == {"enable_thinking": False} for request in sent)
    attempts = backend.last_response_metadata["transport_attempts"]
    assert [attempt["status_code"] for attempt in attempts] == [400] * (len(offered) - 1) + [200]
    assert backend._reasoning.unsupported == (set() if accepted else {"reasoning_effort"})

    settled = controls(sent[-1])
    sent.clear()
    assert backend.generate("system", "again") == "ok"
    assert [controls(request) for request in sent] == [settled]
    assert len(backend.last_response_metadata["transport_attempts"]) == 1


@pytest.mark.parametrize(("unknown", "levels", "settled"), [
    (("chat_template_kwargs",), ("low",), {"reasoning_effort": "low"}),
    (("response_format",), ("low",), {**THINKING_OFF, "reasoning_effort": "low"}),
    (("response_format", "chat_template_kwargs"), ("low",), {"reasoning_effort": "low"}),
    (("response_format", "chat_template_kwargs"), (), {}),
], ids=["template switch", "output format", "both", "both and every level"])
def test_one_call_has_room_for_everything_a_server_rejects(connect, unknown, levels, settled):
    backend, sent = connect(server(*levels, unknown=unknown))
    assert backend.generate("system", "user", response_schema=SCHEMA) == "ok"
    assert controls(sent[-1]) == settled
    assert ("response_format" in sent[-1]) is ("response_format" not in unknown)
    # One more request for each field left out and for each level passed over.
    levels_rejected = 2 if levels else 3
    assert len(sent) == len(unknown) + levels_rejected + 1

    sent.clear()
    assert backend.generate("system", "again", response_schema=SCHEMA) == "ok"
    assert [controls(request) for request in sent] == [settled]


def rejects(text: str, when):
    """A server that answers ``text`` to every request for which ``when(request)`` holds."""
    return lambda request: (400, text) if when(request) else (200, "")


@pytest.mark.parametrize(("configured", "answer", "expected"), [
    # Only what an error names is given up.
    ("lowest", rejects("Extra inputs are not permitted: chat_template_kwargs", lambda r: "chat_template_kwargs" in r),
     [{**THINKING_OFF, "reasoning_effort": "none"}, {"reasoning_effort": "none"}]),
    ("lowest", rejects("reasoning_effort: Input should be 'low'", lambda r: r.get("reasoning_effort") == "none"),
     [{**THINKING_OFF, "reasoning_effort": "none"}, {**THINKING_OFF, "reasoning_effort": "minimal"}]),
    ("lowest", rejects("unknown fields chat_template_kwargs, reasoning_effort", lambda r: "chat_template_kwargs" in r),
     [{**THINKING_OFF, "reasoning_effort": "none"}, {"reasoning_effort": "minimal"}]),
    ("lowest", rejects("enable_thinking cannot be off for reasoning models", lambda r: "chat_template_kwargs" in r),
     [{**THINKING_OFF, "reasoning_effort": "none"}, {"reasoning_effort": "none"}]),
    # Many servers describe the level without giving the field's name.
    ("lowest", rejects('invalid reasoning value: must be "high", "medium" or "low"',
                       lambda r: r.get("reasoning_effort") in ("none", "minimal")),
     [{**THINKING_OFF, "reasoning_effort": level} for level in ("none", "minimal", "low")]),
    ("lowest", rejects("this only works in thinking mode", lambda r: r.get("reasoning_effort") == "none"),
     [{**THINKING_OFF, "reasoning_effort": "none"}, {"reasoning_effort": "none"}, {"reasoning_effort": "minimal"}]),
    ("low", rejects('"offline-fixture" does not support thinking', lambda r: "reasoning_effort" in r),
     [{"reasoning_effort": "low"}, {}]),
    # An error that only says a field is unknown: the template switch goes first.
    ("lowest", rejects("Extra inputs are not permitted", lambda r: "chat_template_kwargs" in r),
     [{**THINKING_OFF, "reasoning_effort": "none"}, {"reasoning_effort": "none"}]),
    ("lowest", rejects("unrecognized request", lambda r: bool(controls(r))),
     [{**THINKING_OFF, "reasoning_effort": "none"},
      *({"reasoning_effort": level} for level in ("none", "minimal", "low")), {}]),
], ids=["names the switch", "names the level", "names both", "names the switch's setting",
        "describes the level", "asks for thinking", "no thinking at all", "unnamed switch", "unnamed, both"])
def test_only_the_rejected_control_is_given_up_however_the_server_words_it(connect, configured, answer, expected):
    backend, sent = connect(answer, reasoning_effort=configured)
    assert backend.generate("system", "user") == "ok"
    assert [controls(request) for request in sent] == expected
    sent.clear()
    assert backend.generate("system", "again") == "ok"
    assert [controls(request) for request in sent] == expected[-1:]


def test_a_call_that_fails_in_the_end_changes_nothing_for_the_next_one(connect):
    failing = True
    backend, sent = connect(lambda _request: (400, "unknown error while reasoning") if failing else (200, ""))
    with pytest.raises(requests.HTTPError):
        backend.generate("system", "user")
    failing = False
    sent.clear()
    assert backend.generate("system", "user") == "ok"
    assert [controls(request) for request in sent] == [{**THINKING_OFF, "reasoning_effort": "none"}]


def test_a_call_overtaken_by_another_one_goes_to_the_level_that_one_settled_on(connect):
    overtaken = False

    def answer(request):
        nonlocal overtaken
        if not overtaken:
            overtaken = True
            # A second call starts and ends while the first request is still on its way.
            assert backend.generate("system", "the other call") == "ok"
        return server("low")(request)

    backend, sent = connect(answer)
    assert backend.generate("system", "the first call") == "ok"
    first = [request["reasoning_effort"] for request in sent if "first" in request["messages"][1]["content"]]
    other = [request["reasoning_effort"] for request in sent if "other" in request["messages"][1]["content"]]
    assert first == ["none", "low"] and other == ["none", "minimal", "low"]


@pytest.mark.parametrize(("configured", "levels", "stray", "that_call"), [
    ("lowest", ("low",), ["invalid reasoning value"], [THINKING_OFF]),
    ("lowest", ("low",), ["Unsupported reasoning_effort: low"], [THINKING_OFF]),
    # There are levels left above this one, and still the call goes on without any.
    ("lowest", ("none", "minimal", "low"), ["invalid reasoning value"], [THINKING_OFF]),
    ("lowest", ("low",), ["Extra inputs are not permitted"], [{"reasoning_effort": "low"}]),
    ("lowest", ("low",), ["Extra inputs are not permitted"] * 2, [{"reasoning_effort": "low"}, {}]),
    ("high", ("high",), ["invalid reasoning value"], [{}]),
], ids=["describes the level", "names the level", "settled on none", "unnamed", "unnamed, both", "a chosen level"])
def test_a_control_the_server_has_taken_is_left_out_of_the_call_that_rejects_it_alone(
        connect, configured, levels, stray, that_call):
    pending: list[str] = []
    takes = server(*levels)
    backend, sent = connect(lambda request: (400, pending.pop()) if pending else takes(request),
                            reasoning_effort=configured)
    assert backend.generate("system", "user") == "ok"
    settled = controls(sent[-1])
    for _ in range(2):   # it can happen again, and still nothing is given up for good
        pending.extend(stray)
        sent.clear()
        assert backend.generate("system", "a stray rejection") == "ok"
        assert [controls(request) for request in sent] == [settled, *that_call]
        sent.clear()
        assert backend.generate("system", "again") == "ok"
        assert [controls(request) for request in sent] == [settled]


def test_a_control_one_call_gave_up_is_back_once_another_call_was_accepted_with_it(connect):
    overtaken = False

    def answer(request):
        nonlocal overtaken
        if overtaken:
            return server()(request)
        overtaken = True
        # A second call starts and ends without any level while the first request is on its way.
        assert backend.generate("system", "the other call") == "ok"
        assert controls(sent[-1]) == THINKING_OFF
        return 200, ""

    backend, sent = connect(answer)
    assert backend.generate("system", "the first call") == "ok"
    sent.clear()
    assert backend.generate("system", "again") == "ok"
    assert controls(sent[0]) == LEAST


# A model's name may hold the very words that describe a rejected control.
MODEL = "vendor/fixture-thinking-reasoning"


@pytest.mark.parametrize("error", [
    "unknown model",
    json.dumps({"error": {"message": f"Unknown model: {MODEL}", "type": "invalid_request_error",
                          "param": "model", "code": "unknown_model"}}),
    f"{MODEL} is not a valid model ID",
    "unknown error",
    "Unrecognized role in message 2",
    'strict mode: unknown keyword: "additionalProperties"',
    "Extra data: line 1 column 5",
    "context length exceeded",
])
def test_an_error_about_something_else_costs_one_request_and_teaches_nothing(connect, error):
    backend, sent = connect.attach(
        OpenAICompatibleLLMBackend(base_url="http://localhost:1/v1", model=MODEL), lambda _request: (400, error))
    for _ in range(2):
        with pytest.raises(requests.HTTPError):
            backend.generate("system", "user")
    assert [controls(request) for request in sent] == [LEAST, LEAST]


@pytest.mark.parametrize("error", [
    "Extra inputs are not permitted",
    "extra fields not permitted",
    "Unrecognized request arguments supplied",
    json.dumps({"error": {"message": "Unknown parameter", "param": None, "code": "unknown_parameter"}}),
    "the request has an unknown field",
    "Forbidden property",
    f'"{MODEL}" does not support thinking',
])
def test_a_rejection_that_names_no_control_is_still_recognised(connect, error):
    backend, sent = connect.attach(
        OpenAICompatibleLLMBackend(base_url="http://localhost:1/v1", model=MODEL),
        rejects(error, lambda request: "chat_template_kwargs" in request))
    assert backend.generate("system", "user") == "ok"
    assert [controls(request) for request in sent] == [LEAST, {"reasoning_effort": "none"}]


# ---------------------------------------------------------------------------
# A level the operator chose, and the server's own default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("configured", "expected"), [
    ("none", {**THINKING_OFF, "reasoning_effort": "none"}),
    ("minimal", {"reasoning_effort": "minimal"}),
    ("low", {"reasoning_effort": "low"}),
    ("medium", {"reasoning_effort": "medium"}),
    ("high", {"reasoning_effort": "high"}),
    ("default", {}),
])
def test_a_chosen_level_is_sent_as_it_is_and_never_replaced_by_another(connect, configured, expected):
    backend, sent = connect(server(*VALID_REASONING_EFFORTS), reasoning_effort=configured)
    assert backend.generate("system", "user") == "ok"
    assert [controls(request) for request in sent] == [expected]

    backend, sent = connect(server(), reasoning_effort=configured)
    without_level = {field: value for field, value in expected.items() if field != "reasoning_effort"}
    assert backend.generate("system", "user") == "ok"
    assert [controls(request) for request in sent] == [expected, without_level][:1 if configured == "default" else 2]
    sent.clear()
    assert backend.generate("system", "again") == "ok"
    assert [controls(request) for request in sent] == [without_level]


def test_the_server_default_has_nothing_to_give_up(connect):
    backend, sent = connect(lambda _request: (400, "reasoning_effort is required"), reasoning_effort="default")
    with pytest.raises(requests.HTTPError):
        backend.generate("system", "user")
    assert len(sent) == 1


# ---------------------------------------------------------------------------
# Research keeps the request it always made
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("configured", VALID_REASONING_EFFORTS)
@pytest.mark.parametrize("bounded", [True, False], ids=["bounded study", "no transport retries"])
def test_a_single_research_attempt_carries_no_thinking_control_whatever_is_configured(connect, configured, bounded):
    backend, sent = connect(lambda _request: (400, "Unsupported reasoning_effort"), reasoning_effort=configured)
    if bounded:
        backend.set_research_limits(output_tokens=100, timeout=25)
    else:
        backend.disable_transport_retries()
    with pytest.raises(requests.HTTPError):
        backend.generate("system", "user", response_schema=SCHEMA)
    assert len(sent) == 1 and controls(sent[0]) == {}
    assert list(sent[0])[:3] == ["model", "messages", "max_tokens"]
    assert len(backend.last_response_metadata["transport_attempts"]) == 1


@pytest.mark.parametrize("configured", ["lowest", "high", "default"])
def test_research_mode_does_not_follow_the_setting_and_its_manifest_does_not_mention_it(connect, tmp_path, configured):
    config = RuntimeConfig(data_dir=str(tmp_path / "research"), research_mode=True, llm_backend="provider",
                           llm_base_url="http://localhost:1/v1", llm_model="offline-fixture",
                           llm_reasoning_effort=configured)
    backend, sent = connect.attach(create_llm_backend(config), server("low"))
    assert backend.generate("system", "user") == "ok"
    # As before this setting existed: no thinking is asked for, and a rejected level is left out.
    assert [controls(request) for request in sent] == [{**THINKING_OFF, "reasoning_effort": "none"}, THINKING_OFF]
    assert "llm_reasoning_effort" not in ResearchStore(config).initialize_run(config)["runtime"]


@pytest.mark.parametrize(("answer", "outcomes"), [
    # Something unknown costs both controls at once, for good.
    (rejects("Extra inputs are not permitted", lambda request: bool(controls(request))),
     [("ok", [LEAST, {}]), ("ok", [{}])]),
    # That is learned even from a call that fails in the end.
    (rejects("Extra inputs are not permitted", lambda _request: True), [(None, [LEAST, {}]), (None, [{}])]),
    # A level that is only described is not given up and not asked again.
    (rejects("invalid reasoning value", lambda request: "reasoning_effort" in request),
     [(None, [LEAST]), (None, [LEAST])]),
], ids=["an unknown field", "an unknown field, whatever is sent", "a described level"])
def test_a_research_run_without_limits_answers_an_unnamed_rejection_as_it_always_did(
        connect, tmp_path, answer, outcomes):
    config = RuntimeConfig(data_dir=str(tmp_path), research_mode=True, llm_backend="provider",
                           llm_base_url="http://localhost:1/v1", llm_model="offline-fixture")
    backend, sent = connect.attach(create_llm_backend(config), answer)
    assert not backend._research_single_attempt   # no resource limits, so rejections are answered at all
    for reply, expected in outcomes:
        sent.clear()
        if reply is None:
            with pytest.raises(requests.HTTPError):
                backend.generate("system", "user")
        else:
            assert backend.generate("system", "user") == reply
        assert [controls(request) for request in sent] == expected


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------


def test_the_setting_is_normalized_and_an_old_or_empty_one_means_lowest(tmp_path):
    assert RuntimeConfig().llm_reasoning_effort == "lowest"
    assert RuntimeConfig(llm_reasoning_effort="  Medium ").llm_reasoning_effort == "medium"
    path = tmp_path / "runtime_config.yaml"
    for text in ("console_enabled: false\n", "llm_reasoning_effort:\n", "llm_reasoning_effort: ''\n"):
        path.write_text(text, encoding="utf-8")
        assert RuntimeConfig.from_yaml(str(path)).llm_reasoning_effort == "lowest"
    for level in VALID_REASONING_EFFORTS:
        RuntimeConfig(llm_reasoning_effort=level).write_yaml(str(path))
        assert RuntimeConfig.from_yaml(str(path)).llm_reasoning_effort == level


# An unquoted ``off`` in YAML is read as false.
@pytest.mark.parametrize("value", ["turbo", "none low", False, 0, ["low"]])
def test_an_unknown_level_is_refused_with_the_choices(value):
    for refuse in (lambda: RuntimeConfig(llm_reasoning_effort=value),
                   lambda: OpenAICompatibleLLMBackend(base_url="http://localhost:1/v1", model="offline-fixture",
                                                      reasoning_effort=value)):
        with pytest.raises(ValueError, match="llm_reasoning_effort.*lowest, none, minimal, low, medium, high, default"):
            refuse()


@pytest.mark.parametrize("backend_type", ["provider", "openai_compatible", "auto"])
def test_the_configured_level_reaches_the_backend(connect, backend_type):
    config = RuntimeConfig(llm_backend=backend_type, llm_base_url="http://localhost:1/v1",
                           llm_model="offline-fixture", llm_reasoning_effort="high")
    backend, sent = connect.attach(create_llm_backend(config), server("high"))
    assert backend.generate("system", "user") == "ok"
    assert [controls(request) for request in sent] == [{"reasoning_effort": "high"}]


def test_a_connection_result_belongs_to_the_level_it_was_tested_with(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path), llm_base_url="http://localhost:1/v1", llm_model="offline-fixture")
    record_llm_health(config)
    assert llm_health(config)["status"] == "ok"
    config.llm_reasoning_effort = "high"
    assert llm_health(config)["status"] == "untested"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@pytest.fixture
def model_server():
    """A loopback model server that takes thinking levels from low upwards, and what it was asked for."""
    asked: list[str | None] = []
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(request)
            asked.append(request.get("reasoning_effort"))
            status, text = server("low", "medium", "high")(request)
            body = (json.dumps({"error": {"message": text}}) if text
                    else json.dumps({"choices": [{"message": {"content": "ok"}}]})).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    listener = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=listener.serve_forever, daemon=True).start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{listener.server_port}/v1", asked=asked, received=received)
    finally:
        listener.shutdown()
        listener.server_close()


def test_a_saved_level_is_persisted_and_the_reloaded_runtime_starts_afresh_with_it(monkeypatch, tmp_path, model_server):
    path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="owner-secret", llm_backend="openai_compatible",
                  llm_base_url=model_server.url, llm_model="offline-fixture", life_enabled=False).write_yaml(str(path))
    monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(path))
    api.set_pipeline(None)
    api.set_session_manager(None)

    def asked_by(backend):
        model_server.asked.clear()
        assert backend.generate("system", "user") == "ok"
        return list(model_server.asked)

    with TestClient(api.app) as client:
        shown = client.get("/admin/config", headers=OWNER).json()
        assert shown["config"]["llm_reasoning_effort"] == "lowest"
        field = next(item for item in shown["field_metadata"] if item["name"] == "llm_reasoning_effort")
        assert field["allowed_values"] == list(VALID_REASONING_EFFORTS)
        assert field["section"] == "model" and field["session_manager_reload"]
        assert not field["secret"] and not field["restart_required"]

        manager = api.get_session_manager()
        backend = manager._create_backend()
        assert asked_by(backend) == ["none", "minimal", "low"] and asked_by(backend) == ["low"]
        backend.close()

        # Saved in lower case, and the runtime that had settled on a level is replaced.
        answer = client.post("/admin/config", json={"llm_reasoning_effort": "Medium"}, headers=OWNER)
        assert answer.status_code == 200 and answer.json()["config"]["llm_reasoning_effort"] == "medium"
        assert answer.json()["reloaded_web_manager"] is True
        assert RuntimeConfig.from_yaml(str(path)).llm_reasoning_effort == "medium"
        assert client.get("/admin/config", headers=OWNER).json()["config"]["llm_reasoning_effort"] == "medium"
        assert api.get_session_manager() is not manager
        backend = api.get_session_manager()._create_backend()
        assert asked_by(backend) == ["medium"]
        backend.close()

        # Another setting is saved without touching the level, and an unknown level changes nothing.
        assert client.post("/admin/config", json={"max_queue_per_user": 5}, headers=OWNER).status_code == 200
        before = path.read_text(encoding="utf-8")
        for route in ("/admin/config", "/config"):
            refused = client.post(route, json={"llm_reasoning_effort": "turbo"}, headers=OWNER)
            assert refused.status_code == 422 and "llm_reasoning_effort" in refused.json()["detail"]
        assert client.post("/admin/config", json={"llm_reasoning_effort": 3}, headers=OWNER).status_code == 422
        assert path.read_text(encoding="utf-8") == before
        assert RuntimeConfig.from_yaml(str(path)).llm_reasoning_effort == "medium"

        # Back to an empty value, which is the default: what the server accepts is found out again.
        assert client.post("/admin/config", json={"llm_reasoning_effort": ""}, headers=OWNER).status_code == 200
        assert RuntimeConfig.from_yaml(str(path)).llm_reasoning_effort == "lowest"
        backend = api.get_session_manager()._create_backend()
        assert asked_by(backend) == ["none", "minimal", "low"]
        backend.close()

        # The connection test tries the level on the page before it is saved.
        model_server.asked.clear()
        tested = client.post("/admin/test/llm", json={"llm_reasoning_effort": "high", "live": True}, headers=OWNER)
        assert tested.json()["ok"] is True and model_server.asked == ["high"]
        assert client.post("/admin/test/llm", json={"llm_reasoning_effort": "turbo"}, headers=OWNER).status_code == 422
        assert RuntimeConfig.from_yaml(str(path)).llm_reasoning_effort == "lowest"


@pytest.mark.parametrize(("options", "first_time", "afterwards"), [
    ({}, [{**THINKING_OFF, "reasoning_effort": level} for level in ("none", "minimal", "low")],
     {**THINKING_OFF, "reasoning_effort": "low"}),
    ({"llm_reasoning_effort": "medium"}, [{"reasoning_effort": "medium"}], {"reasoning_effort": "medium"}),
    ({"llm_reasoning_effort": "minimal"}, [{"reasoning_effort": "minimal"}, {}], {}),
    ({"llm_reasoning_effort": "default"}, [{}], {}),
    ({"research_mode": True}, [{}], {}),
    # Replies follow the setting through the OpenAI-compatible backend only, and so does this.
    ({"llm_backend": "a hosted client of its own"}, [{}], {}),
], ids=["lowest", "a chosen level", "a rejected level", "server default", "research", "another client"])
def test_the_configured_level_reaches_tool_selection_as_fields_of_the_request(
        tmp_path, model_server, options, first_time, afterwards):
    config = RuntimeConfig(data_dir=str(tmp_path), tools_enabled=True, tools_workspace=str(tmp_path),
                           llm_base_url=model_server.url, llm_model="offline-fixture", **options)
    executor = create_tool_executor(config)
    ask = [{"role": "user", "content": "look around"}], [{"type": "function", "function": {"name": "look"}}]
    try:
        for expected in (first_time, [afterwards]):
            model_server.received.clear()
            assert executor.tool_runner._create_tool_choice(*ask).content == "ok"
            assert [controls(request) for request in model_server.received] == expected
            for request in model_server.received:
                assert request["tool_choice"] == "required" and "extra_body" not in request
    finally:
        for resource in executor.owned_resources:
            resource.close()


def test_a_connection_test_without_a_level_uses_the_saved_one():
    saved = RuntimeConfig(llm_reasoning_effort="medium")
    assert _admin_config_for_llm_test(saved, AdminLLMTestRequest()).llm_reasoning_effort == "medium"
    assert _admin_config_for_llm_test(saved, AdminLLMTestRequest(llm_reasoning_effort=" LOW ")).llm_reasoning_effort == "low"
    assert saved.llm_reasoning_effort == "medium"


def test_terminal_setup_keeps_the_saved_level_without_asking(tmp_path):
    path = tmp_path / "runtime_config.yaml"
    path.write_text(f"data_dir: {tmp_path / 'data'}\nllm_reasoning_effort: medium\n", encoding="utf-8")
    # One answer for each question there was before; one more question would find none left.
    answers = iter(["", "codex", "", "n", "n", "n", "", "", ""])
    config = _run_terminal_setup(config_path=path, data_dir="data", force=False,
                                 input_fn=lambda _prompt: next(answers), output_fn=lambda _line: None,
                                 environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")})
    assert next(answers, "none left") == "none left"
    assert config.llm_reasoning_effort == "medium"
    assert RuntimeConfig.from_yaml(str(path)).llm_reasoning_effort == "medium"


def test_the_chat_settings_list_offers_every_level_by_its_plain_name():
    page = (Path(api.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    listed = re.search(r'<select id="cfg-llm_reasoning_effort">(.*?)</select>', page, re.S).group(1)
    options = {value: html.unescape(label) for value, label in
               re.findall(r'<option value="([^"]*)"[^>]*>([^<]*)</option>', listed)}
    assert options == {
        "lowest": "Lowest supported (fastest)", "none": "Off (none)", "minimal": "Minimal", "low": "Low",
        "medium": "Medium", "high": "High", "default": "Server default",
    }
    assert tuple(options) == VALID_REASONING_EFFORTS


def test_both_settings_pages_say_that_thinking_can_use_up_the_reply_limit():
    static = Path(api.__file__).parent / "static"
    chat = re.search(r'<select id="cfg-llm_reasoning_effort">.*?</select><div class="secret-hint">(.*?)</div>',
                     (static / "index.html").read_text(encoding="utf-8"), re.S).group(1)
    settings = re.search(r'llm_reasoning_effort: "(How much .*?)",',
                         (static / "admin.js").read_text(encoding="utf-8")).group(1)
    assert html.unescape(chat) == settings
    assert "max_tokens, Medium and High share the reply's output limit" in settings
