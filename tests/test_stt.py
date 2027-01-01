"""Speech to text: the request and its answers, its errors, and its four settings.

The key and the address are in no error, no page and no research record. What the Telegram channel makes of a
transcript is in tests/test_telegram_media.py. No request leaves the test.
"""

from __future__ import annotations

import asyncio
import email
import inspect
import json
import traceback
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from config import loader as config_loader
from core.types import ToolResult
from evals.research import validate_protocol
from evals.research_comparison import run_comparison
from evals.research_environment import create_local_executor
from interface import api as interface_api
from interface.api import app, set_pipeline, set_session_manager
from openrook_tools.types import ToolCapability, ToolCategory
from pipeline import CognitivePipeline
from runtime.config import SPEECH_FIELDS, RuntimeConfig
from runtime.llm.diagnostics import redact_llm_detail
from runtime.research_store import ResearchStore
from runtime.stt import TranscriptionError, transcribe_audio
from runtime.tools import create_tool_executor
from tests._fakes import MockLLMBackend
from tests.support.auth import TEST_OWNER_TOKEN, mark_setup_complete, owner_headers

ROOT = Path(__file__).resolve().parents[1]
KEY = "speech-key-that-nobody-sees"
HOST = "speech.example"
ADDRESS = f"https://{HOST}/v1"
SOUND = b"OggS\x00\x02\xff\xfe a recording"
SPEECH = {"stt_base_url": ADDRESS, "stt_model": "a-speech-model", "stt_api_key": KEY, "stt_language": "ar"}


@pytest.fixture
def server(monkeypatch):
    """A speech-to-text server that answers by ``answer``. Gives the requests it gets."""
    real = httpx.AsyncClient

    def start(answer) -> list[httpx.Request]:
        asked: list[httpx.Request] = []

        async def handle(request):
            asked.append(request)
            result = answer(request)
            return await result if inspect.isawaitable(result) else result

        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **options: real(transport=httpx.MockTransport(handle), **options))
        return asked

    return start


def transcribe(**changed) -> str:
    told = {"filename": "voice.ogg", "content_type": "audio/ogg", "base_url": ADDRESS, "model": "a-speech-model"}
    return asyncio.run(transcribe_audio(SOUND, **{**told, **changed}))


def form_of(request: httpx.Request) -> dict[str, tuple]:
    """The form a request carries, by field: the file name, the type and the content."""
    head = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n"
    return {part.get_param("name", header="content-disposition"): (
        part.get_filename(), part.get_content_type(), part.get_payload(decode=True))
        for part in email.message_from_bytes(head + request.content).get_payload()}


# ---------------------------------------------------------------------------
# The request and its answers
# ---------------------------------------------------------------------------


def test_the_request_holds_the_recording_the_model_and_nothing_that_is_not_set(server):
    asked = server(lambda _: httpx.Response(200, json={"text": "hello there"}))
    assert transcribe() == "hello there"
    assert transcribe(api_key=KEY, language="ar") == "hello there"
    plain, full = asked
    assert plain.method == "POST" and str(plain.url) == f"{ADDRESS}/audio/transcriptions"
    sent = {"file": ("voice.ogg", "audio/ogg", SOUND), "model": (None, "text/plain", b"a-speech-model")}
    assert form_of(plain) == sent and "authorization" not in plain.headers
    assert form_of(full) == {**sent, "language": (None, "text/plain", b"ar")}
    assert full.headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize("address", [
    ADDRESS, f"{ADDRESS}/", f" {ADDRESS}/audio/transcriptions\n", f"{ADDRESS}/audio/transcriptions/"])
def test_the_setting_may_be_the_base_or_the_whole_address(server, address):
    asked = server(lambda _: httpx.Response(200, json={"text": "hello"}))
    transcribe(base_url=address)
    assert [str(request.url) for request in asked] == [f"{ADDRESS}/audio/transcriptions"]


@pytest.mark.parametrize(("answer", "transcript"), [
    ({"json": {"text": "one two", "segments": []}}, "one two"),
    ({"json": {"text": ""}}, ""),
    ({"text": "one two\n"}, "one two\n"),
    ({"text": "12"}, "12"),             # plain text that happens to be JSON
    ({"text": ""}, ""),
])
def test_a_transcript_comes_as_json_or_as_plain_text(server, answer, transcript):
    server(lambda _: httpx.Response(200, **answer))
    assert transcribe() == transcript


@pytest.mark.parametrize("answer", [
    {"json": {"error": "no such model"}}, {"json": {"text": None}}, {"html": "<html>Sign in</html>"},
], ids=["an error in an answer that says ok", "no text", "a web page"])
def test_an_answer_without_a_transcript_is_an_error(server, answer):
    server(lambda _: httpx.Response(200, **answer))
    with pytest.raises(TranscriptionError, match="^The speech-to-text server answered without a transcript$"):
        transcribe()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def refuse(status: int, **more):
    """A server that quotes what it was sent, as some do."""
    return lambda request: httpx.Response(status, text=f"{request.headers['authorization']} at {request.url}", **more)


def fail(kind):
    def answer(request):
        raise kind(f"Something is wrong with {request.url} and {KEY}", request=request)

    return answer


@pytest.mark.parametrize(("answer", "changed", "says"), [
    (refuse(401), {}, "answered with status 401"),
    (refuse(500), {}, "answered with status 500"),
    (refuse(302, headers={"location": f"https://elsewhere.example/?key={KEY}"}), {}, "answered with status 302"),
    (fail(httpx.ConnectError), {}, "could not be asked (ConnectError)"),
    (fail(httpx.ReadTimeout), {}, "did not answer in time"),
    (lambda _: asyncio.sleep(3), {"timeout": 0.02}, "did not answer in time"),
    (None, {"base_url": f"{HOST}/v1"}, "could not be asked with these settings"),
    (None, {"base_url": f"https://{HOST}:port/v1"}, "could not be asked with these settings"),
    (None, {"api_key": f"{KEY}-é"}, "could not be asked with these settings"),
], ids=["401", "500", "a redirect", "no connection", "too slow", "no end", "no address", "a wrong port", "a wrong key"])
def test_an_error_says_what_went_wrong_and_quotes_nothing(server, answer, changed, says):
    asked = server(answer)
    with pytest.raises(TranscriptionError) as raised:
        transcribe(**{"api_key": KEY, **changed})
    error = raised.value
    assert str(error) == f"The speech-to-text server {says}"
    assert len(asked) == (0 if answer is None else 1)          # a redirect is not followed
    shown = repr(error) + "".join(traceback.format_exception(error))
    assert KEY not in shown and HOST not in shown
    # Nothing leads back to the original, which can hold both.
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize("address", ["http://10.0.0.5/v1", "http://169.254.169.254/v1", "http://inside.example/v1"])
def test_an_address_on_the_private_network_is_asked_only_when_the_operator_allows_it(server, monkeypatch, address):
    asked = server(lambda _: httpx.Response(200, json={"text": "hello"}))
    monkeypatch.setattr("runtime.security._resolve_hostname", lambda _host, _port: ["10.0.0.5"])
    with pytest.raises(TranscriptionError):
        transcribe(base_url=address)
    assert asked == []
    monkeypatch.setenv("OPENROOK_ALLOW_PRIVATE_LLM_URLS", "1")
    assert transcribe(base_url=address) == "hello"


@pytest.mark.parametrize("address", ["http://localhost:9000/v1", "http://127.0.0.1:9000/v1"])
def test_a_server_on_this_machine_needs_no_permission(server, address):
    server(lambda _: httpx.Response(200, json={"text": "hello"}))
    assert transcribe(base_url=address) == "hello"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class Settings:
    """The settings page's view of a configuration file."""

    def __init__(self, path: Path, client: TestClient) -> None:
        self.path, self.client = path, client
        self.pages: list[str] = []          # whatever was answered

    def save(self, *, status: int = 200, **fields) -> dict:
        answer = self.client.post("/admin/config", json=fields, headers=owner_headers())
        assert answer.status_code == status, answer.text
        self.pages.append(answer.text)
        return answer.json()

    def open(self, page: str = "/admin/config") -> dict:
        answer = self.client.get(page, headers=owner_headers())
        assert answer.status_code == 200
        self.pages.append(answer.text)
        return answer.json()

    @property
    def stored(self) -> dict:
        config = RuntimeConfig.from_yaml(str(self.path))
        return {name: getattr(config, name) for name in SPEECH_FIELDS}


@pytest.fixture
def settings(monkeypatch, tmp_path):
    """Settings with speech-to-text set up. ``reloaded`` has each configuration the Telegram poller restarted with."""
    path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), llm_backend="mock", llm_model="a-model",
                  owner_token=TEST_OWNER_TOKEN, **SPEECH).write_yaml(str(path))
    mark_setup_complete(tmp_path / "data")
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(path))
    monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
    config_loader.reset_config()
    set_pipeline(None)
    set_session_manager(None)
    reloaded: list[RuntimeConfig] = []

    async def restart(config):
        reloaded.append(config)

    with TestClient(app) as client:
        monkeypatch.setattr(interface_api, "_restart_telegram_channel", restart)
        page = Settings(path, client)
        page.reloaded = reloaded
        yield page
    set_pipeline(None)
    set_session_manager(None)
    config_loader.reset_config()


def test_a_save_of_something_else_keeps_all_four(settings):
    settings.save(llm_model="another-model")
    assert RuntimeConfig.from_yaml(str(settings.path)).llm_model == "another-model"
    assert settings.stored == SPEECH


def test_the_key_is_kept_replaced_and_cleared_and_no_page_shows_it(settings):
    def shown(answer):
        config = answer["config"]
        return config["stt_api_key"], config["stt_api_key_set"], answer["secret_status"]["stt_api_key"]

    assert shown(settings.open()) == ("", True, True)
    assert shown(settings.save(stt_api_key="")) == ("", True, True) and settings.stored == SPEECH
    other = KEY[::-1]
    assert shown(settings.save(stt_api_key=f" {other} ")) == ("", True, True)
    assert settings.stored == {**SPEECH, "stt_api_key": other}
    for page in ("/config", "/admin/status", "/admin/export/config"):
        settings.open(page)
    # Clearing wins, as it does for the other secrets.
    assert shown(settings.save(stt_api_key=KEY, clear_stt_api_key=True)) == ("", False, False)
    assert settings.stored == {**SPEECH, "stt_api_key": ""}
    assert not any(secret in page for secret in (KEY, other) for page in settings.pages)


def test_what_is_typed_is_trimmed_and_an_empty_field_turns_it_off(settings):
    settings.save(stt_base_url=" http://localhost:9000/v1 ", stt_model=" other ", stt_language=" en ")
    assert settings.stored == {**SPEECH, "stt_base_url": "http://localhost:9000/v1", "stt_model": "other",
                               "stt_language": "en"}
    settings.save(stt_base_url="", stt_model=" ", stt_language="")
    assert settings.stored == {"stt_base_url": "", "stt_model": "", "stt_api_key": KEY, "stt_language": ""}


@pytest.mark.parametrize("address", ["speech.example/v1", "ftp://speech.example/v1", "https://", "http://10.0.0.5/v1"])
def test_an_address_that_cannot_be_used_is_refused_and_nothing_is_saved(settings, address):
    before = settings.path.read_bytes()
    answer = settings.save(status=422, stt_base_url=address, llm_model="another-model")
    assert answer["detail"].startswith("stt_base_url: ")
    assert settings.path.read_bytes() == before and settings.reloaded == []


def test_an_address_that_is_already_stored_is_not_looked_up_again(settings, monkeypatch):
    """The page sends every field with every save, which has to work without a network as well."""
    def no_network(_host, _port):
        raise ValueError("no network")

    monkeypatch.setattr("runtime.security._resolve_hostname", no_network)
    settings.save(stt_base_url=ADDRESS, llm_model="another-model")
    assert settings.stored == SPEECH
    settings.save(status=422, stt_base_url="https://other.example/v1")


def test_a_save_reaches_the_running_channel_without_a_restart_of_the_server(settings):
    answer = settings.save(stt_model="other", stt_api_key="another-key")
    assert answer["apply_state"]["restart_required_fields"] == []
    config, = settings.reloaded
    assert (config.stt_model, config.stt_api_key) == ("other", "another-key")
    described = {field["name"]: field for field in settings.open()["field_metadata"]}
    for name in SPEECH_FIELDS:
        assert described[name]["section"] == "channels" and described[name]["live_reload"], name


def test_an_older_configuration_file_loads_with_speech_to_text_off(tmp_path):
    path = tmp_path / "runtime_config.yaml"
    path.write_text("telegram_token: ''\nllm_backend: auto\n", encoding="utf-8")
    config = RuntimeConfig.from_yaml(str(path))
    assert [getattr(config, name) for name in SPEECH_FIELDS] == ["", "", "", ""]


def test_whatever_hides_the_other_secrets_hides_this_one(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), tools_workspace=str(tmp_path / "workspace"), **SPEECH)
    assert redact_llm_detail(f"wrong key {KEY}", config) == "wrong key [redacted]"

    def raising(_arguments):
        raise RuntimeError(f"wrong key {KEY}")

    def returning(_arguments):
        return ToolResult(tool_name="test.returning", success=False, output="", error=f"wrong key {KEY}")

    def errors(executor) -> list[str]:
        for name, handler in (("test.raising", raising), ("test.returning", returning)):
            if executor.registry.get(name) is None:
                executor.registry.register(ToolCapability(name=name, description="", category=ToolCategory.READ_ONLY))
                executor.register_handler(name, handler)
        return [executor.execute(name, {}).error for name in ("test.raising", "test.returning")]

    research = RuntimeConfig(**{**config.to_yaml_dict(), "research_mode": True, "tools_enabled": True})
    for executor in (create_tool_executor(config), create_local_executor(research)):
        assert all("[redacted]" in error and KEY not in error for error in errors(executor))

    # A new owner token hands every running executor its secrets anew.
    executor = create_tool_executor(RuntimeConfig(data_dir=config.data_dir, tools_workspace=config.tools_workspace))
    assert all(KEY in error for error in errors(executor))
    set_pipeline(CognitivePipeline(MockLLMBackend(), tool_executor=executor, db_path=":memory:"))
    try:
        interface_api._sync_owner_token_secrets(config)
        assert not any(KEY in error for error in errors(executor))
    finally:
        set_pipeline(None)


# ---------------------------------------------------------------------------
# Research
# ---------------------------------------------------------------------------


def test_a_research_manifest_is_the_same_with_and_without_it(tmp_path):
    made = []
    for name, speech in (("without", {}), ("with", SPEECH)):
        config = RuntimeConfig(data_dir=str(tmp_path / name), research_mode=True, **speech)
        made.append(ResearchStore(config).initialize_run(config))
    without, with_it = made
    assert {**without["runtime"], "data_dir": ""} == {**with_it["runtime"], "data_dir": ""}
    assert without["credential_fingerprints"] == with_it["credential_fingerprints"]
    assert not set(SPEECH_FIELDS) & {*with_it["runtime"], *with_it["credential_fingerprints"]}
    assert KEY not in json.dumps(with_it)


def test_the_configuration_a_comparison_writes_has_none_of_it(tmp_path, monkeypatch):
    async def preflight(*_arguments, **_options):
        return {"passed": True}

    class Subject:
        returncode, pid = 0, 99999999

        async def wait(self):
            return 0

    async def launch(*command, **_options):
        output = Path(command[command.index("--output") + 1])
        output.mkdir(parents=True, exist_ok=True)
        (output / "validation.json").write_text('{"passed": true, "replays": [{"passed": true}]}', encoding="utf-8")
        return Subject()

    monkeypatch.setattr("evals.research_comparison.preflight_environment", preflight)
    monkeypatch.setattr("evals.research_comparison.asyncio.create_subprocess_exec", launch)
    design = json.loads((ROOT / "docs/research_framing_comparison.design.json").read_text(encoding="utf-8"))
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True, **SPEECH)
    batch = tmp_path / "batch"
    asyncio.run(run_comparison(config, {**design, "replicates": 1}, str(batch)))

    written = yaml.safe_load((batch / "config.yaml").read_text(encoding="utf-8"))
    assert set(written) == set(config.to_yaml_dict()) - set(SPEECH_FIELDS)
    assert not any(KEY.encode() in path.read_bytes() for path in batch.rglob("*") if path.is_file())


@pytest.mark.parametrize("name", SPEECH_FIELDS)
def test_a_protocol_that_names_one_of_them_is_refused(name):
    protocol = {"conditions": [{"name": "a", "runtime": {"research_mode": True}}], "steps": []}
    validate_protocol(protocol)
    protocol["conditions"][0]["runtime"][name] = "x"
    with pytest.raises(ValueError, match="overrides"):
        validate_protocol(protocol)
