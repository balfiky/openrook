"""A person's images on their way to the model, and a model that does not take them. No request leaves the test."""

from __future__ import annotations

import base64
import copy
import html
import json
import sys
import traceback

import pytest
import requests

from core.inference import accepts_images, generate, inference_turn
from core.inference_errors import MultimodalNotSupportedError
from core.provider_client import ChatCompletionsClient, FastChatCompletionsClient
from core.types import IMAGE_MEDIA_TYPES, ImageAttachment
from openrook_tools.turn_bench import RecordingBackend
from runtime.llm.backend import CodexCLIBackend, OpenAICompatibleLLMBackend
from runtime.llm.lazy import LazyLLMBackend
from runtime.research_store import ObservedBackend

MODEL = "vendor/plain-vision-7"
SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
PHOTO = ImageAttachment("image/jpeg", base64.b64encode(b"the first picture").decode())
DRAWING = ImageAttachment("image/png", base64.b64encode(b"the second picture").decode())


@pytest.fixture
def connect(monkeypatch):
    """A real backend whose server is ``answer(request) -> (status, text)``, and the requests it got."""
    made = []

    def make(answer=lambda _request: (200, ""), **options):
        backend = OpenAICompatibleLLMBackend(base_url="http://localhost:1/v1", model=MODEL, **options)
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

    yield make
    for backend in made:
        backend.close()


def has_image(request: dict) -> bool:
    return not isinstance(request["messages"][1]["content"], str)


def error(message: str, **more) -> str:
    """An error as servers write it."""
    return json.dumps({"error": {"message": message, **more}})


# ---------------------------------------------------------------------------
# The attachment and the request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("media_type", IMAGE_MEDIA_TYPES)
def test_an_image_type_a_model_takes_is_accepted(media_type):
    assert ImageAttachment(media_type, PHOTO.data_b64).media_type == media_type


@pytest.mark.parametrize(("media_type", "data"), [
    ("image/svg+xml", PHOTO.data_b64), ("application/pdf", PHOTO.data_b64), ("", PHOTO.data_b64),
    ("image/png", ""), ("image/png", "not base64!"), ("image/png", "abc"), ("image/png", None),
])
def test_anything_else_is_no_image(media_type, data):
    with pytest.raises(ValueError) as refused:
        ImageAttachment(media_type, data)
    assert not data or data not in str(refused.value)


def test_showing_an_attachment_does_not_show_the_image():
    assert PHOTO.data_b64 not in repr(PHOTO) and PHOTO.data_b64 not in repr([PHOTO]) + str((PHOTO,))
    assert "image/jpeg" in repr(PHOTO)


def test_a_request_without_images_is_what_it_always_was(connect):
    backend, sent = connect()
    backend.generate("system", "user", response_schema=SCHEMA)
    backend.generate("system", "user", response_schema=SCHEMA, images=())
    expected = {
        "model": MODEL,
        "messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "openrook_output", "schema": SCHEMA, "strict": True},
        },
    }
    assert [json.dumps(request) for request in sent] == [json.dumps(expected)] * 2


def test_the_images_follow_the_text_in_their_order(connect):
    backend, sent = connect()
    assert backend.generate("system", "what is this", images=(PHOTO, DRAWING)) == "ok"
    assert sent[0]["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{PHOTO.data_b64}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{DRAWING.data_b64}"}},
        ]},
    ]


# ---------------------------------------------------------------------------
# What a server says of the images
# ---------------------------------------------------------------------------


def refuses(status: int, text: str, when=has_image):
    return lambda request: (status, text) if when(request) else (200, "")


@pytest.mark.parametrize("status", [400, 422, 404, 415, 500, 501])
@pytest.mark.parametrize("text", [
    error("image input is not supported - hint: you may need to provide the mmproj", type="server_error"),
    error("No endpoints found that support Image Input"),
    error("This is not a multimodal model"),
    error("unknown variant `image_url`, expected `text`"),
    error("supports_vision is false for this model"),
    error("messages[1].content must be a string"),
    json.dumps({"detail": [{"loc": ["body", "messages", 1, "content"], "msg": "Input should be a valid string"}]}),
    json.dumps({"detail": [{"loc": ["body", "messages", 1, "content"], "msg": "a string"}]}, indent=8),
])
def test_an_error_that_names_the_images_is_their_refusal(connect, status, text):
    backend, sent = connect(refuses(status, text))
    with pytest.raises(MultimodalNotSupportedError) as refused:
        backend.generate("system", "user", images=(PHOTO,))
    assert refused.value.status_code == status
    assert len(sent) == 1   # not asked again


def test_a_request_too_large_is_about_the_images_whatever_the_answer_says(connect):
    backend, sent = connect(refuses(413, "<html>Request Entity Too Large</html>"))
    with pytest.raises(MultimodalNotSupportedError) as refused:
        backend.generate("system", "user", images=(PHOTO,))
    assert refused.value.status_code == 413 and len(sent) == 1


@pytest.mark.parametrize(("status", "text"), [
    # An outage's own page may hold any word.
    (500, "<html><img src='image.png'>Internal Server Error</html>"),
    (404, "<html>No such image</html>"),
    (501, "image service down"),
    # Another code is never about the images, whatever it says.
    (401, error("image input needs a valid key")),
    (403, error("image input is not in your plan")),
    (429, error("too many image requests")),
    (502, error("the image model is starting")),
    (503, error("the image model is starting")),
    # Errors about something else, one with the model's name in it, whole or without its vendor.
    (400, error("the prompt is too long")),
    (404, error(f"The model `{MODEL}` does not exist")),
    (404, error("The model `plain-vision-7` does not exist")),
    (500, error("the model revision is not available")),
    (422, error("messages[0].content is too long")),
])
def test_any_other_failure_stays_an_ordinary_one(connect, status, text):
    backend, sent = connect(refuses(status, text))
    with pytest.raises(requests.HTTPError) as failed:
        backend.generate("system", "user", images=(PHOTO,))
    assert failed.value.response.status_code == status
    assert len(sent) == 1


def test_a_rejected_output_format_is_left_out_and_the_image_stays(connect):
    backend, sent = connect(refuses(400, error("response_format is not supported"), lambda r: "response_format" in r))
    assert backend.generate("system", "user", response_schema=SCHEMA, images=(PHOTO,)) == "ok"
    assert ["response_format" in request for request in sent] == [True, False]
    assert all(has_image(request) for request in sent)


def test_a_rejected_thinking_control_gives_way_and_the_image_stays(connect):
    backend, sent = connect(refuses(400, error("Unsupported reasoning_effort for image requests"),
                                    lambda r: r.get("reasoning_effort") == "none"))
    assert backend.generate("system", "user", images=(PHOTO,)) == "ok"
    assert [request.get("reasoning_effort") for request in sent] == ["none", "minimal"]
    assert all(has_image(request) for request in sent)


def test_an_error_that_names_nothing_is_still_guessed_to_be_about_a_control(connect):
    backend, sent = connect(refuses(422, error("extra inputs are not permitted"),
                                    lambda r: "chat_template_kwargs" in r))
    assert backend.generate("system", "user", images=(PHOTO,)) == "ok"
    assert ["chat_template_kwargs" in request for request in sent] == [True, False]


@pytest.mark.parametrize("status", [400, 422])
def test_an_error_that_repeats_the_request_costs_no_more_than_the_call_has_room_for(connect, status):
    """It names every field the request still has, so each is given up before the image is known to be the reason."""
    backend, sent = connect(
        lambda request: (status, f"{error('image input is not supported')} for {json.dumps(request)}"))
    with pytest.raises(MultimodalNotSupportedError) as refused:
        backend.generate("system", "user", response_schema=SCHEMA, images=(PHOTO,))
    assert len(sent) <= 6
    assert not {"response_format", "reasoning_effort", "chat_template_kwargs"} & sent[-1].keys()
    assert all(has_image(request) for request in sent)
    assert PHOTO.data_b64 not in str(refused.value)


def test_every_control_named_alone_still_leaves_room_to_see_the_refusal(connect):
    order = ("response_format", "chat_template_kwargs", "reasoning_effort")

    def one_at_a_time(request):
        named = next((field for field in order if field in request), None)
        return 400, error(f"unsupported: {named}" if named else "image input is not supported")

    backend, sent = connect(one_at_a_time)
    with pytest.raises(MultimodalNotSupportedError):
        backend.generate("system", "user", response_schema=SCHEMA, images=(PHOTO,))
    assert len(sent) == 6   # the format, the switch, three levels and the refusal


@pytest.mark.parametrize("status", [400, 500, 413])
def test_the_error_holds_neither_the_answer_nor_the_image(connect, status):
    words = "what the person wrote"
    backend, sent = connect(lambda request: (status, error("no image input", received=request["messages"])))
    with pytest.raises(MultimodalNotSupportedError) as refused:
        backend.generate("system", words, images=(PHOTO,))
    assert PHOTO.data_b64 in json.dumps(sent[0])   # and so it stood in the answer
    shown = "".join(traceback.format_exception(refused.value)) + repr(refused.value) + repr(vars(refused.value))
    assert str(status) in shown
    assert not any(hidden in shown for hidden in (PHOTO.data_b64, words, "no image input", MODEL))
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def test_a_refused_image_leaves_later_calls_as_they_were(connect):
    fresh, expected = connect()
    fresh.generate("system", "words", response_schema=SCHEMA)
    backend, sent = connect(refuses(400, error("image input is not supported")))
    with pytest.raises(MultimodalNotSupportedError):
        backend.generate("system", "user", response_schema=SCHEMA, images=(PHOTO,))
    assert backend.generate("system", "words", response_schema=SCHEMA) == "ok"
    assert json.dumps(sent[1]) == json.dumps(expected[0])


def test_without_an_image_an_error_that_names_one_is_an_ordinary_error(connect):
    backend, _ = connect(lambda _request: (400, error("image input is not supported")))
    with pytest.raises(requests.HTTPError):
        backend.generate("system", "user")
    backend, _ = connect(lambda _request: (413, html.escape("too large")))
    with pytest.raises(requests.HTTPError):
        backend.generate("system", "user")


# ---------------------------------------------------------------------------
# Which backends take images
# ---------------------------------------------------------------------------


class Old:
    """A backend from before there were images."""

    def __init__(self):
        self.calls = []

    def generate(self, system_prompt, user_message, *, response_schema=None):
        self.calls.append((system_prompt, user_message))
        return "ok"


class Undeclared(Old):
    """It takes any keyword and says nothing about images, so nobody knows what it does with one."""

    def generate(self, system_prompt, user_message, **kwargs):
        self.calls.append((system_prompt, user_message, kwargs))
        return "ok"


class Seeing(Old):
    def generate(self, system_prompt, user_message, *, response_schema=None, images=()):
        self.calls.append((system_prompt, user_message, images))
        return "ok"


class Declined(Seeing):
    accepts_images = False


def test_the_configured_backends_say_whether_they_take_images(connect):
    backend, _ = connect()
    assert accepts_images(backend)
    assert accepts_images(LazyLLMBackend(lambda: backend))
    assert not accepts_images(LazyLLMBackend(Old))
    assert accepts_images(Seeing())
    assert not accepts_images(CodexCLIBackend(executable=sys.executable))
    for client in (ChatCompletionsClient, FastChatCompletionsClient):
        assert not accepts_images(client(api_key="key", base_url="http://localhost:1/v1", model=MODEL))


@pytest.mark.parametrize("backend", [Old(), Undeclared(), Declined(), object()])
def test_a_backend_that_does_not_say_so_takes_none(backend):
    assert not accepts_images(backend)


def test_a_wrapper_whose_own_call_cannot_carry_an_image_takes_none(connect):
    """Both hand on whatever is asked of them, so what they wrap would answer for them."""
    backend, _ = connect()
    observed = ObservedBackend(backend, store=None, maximum=1)
    assert observed.accepts_images()
    assert not accepts_images(observed)
    assert not accepts_images(RecordingBackend(backend, log=None))


def test_a_research_backend_takes_none(connect):
    assert not accepts_images(connect(research_mode=True)[0])
    bounded, _ = connect()
    bounded.set_research_limits(output_tokens=100, timeout=25)
    assert not accepts_images(bounded)
    single, _ = connect()
    single.disable_transport_retries()
    assert not accepts_images(single)


@pytest.mark.parametrize("backend", [Old(), Undeclared(), Declined()])
def test_images_a_backend_does_not_take_are_refused_before_a_call_is_counted(backend):
    calls: list[dict] = []
    with inference_turn(calls), pytest.raises(MultimodalNotSupportedError) as refused:
        generate(backend, "expression", "system", "user", images=(PHOTO,))
    assert refused.value.status_code is None
    assert calls == [] and backend.calls == []


def test_images_reach_a_backend_that_takes_them_and_the_record_of_the_call_has_none():
    backend, calls = Seeing(), []
    with inference_turn(calls):
        assert generate(backend, "expression", "system", "user", images=[PHOTO]) == "ok"
    assert backend.calls == [("system", "user", (PHOTO,))]
    assert len(calls) == 1 and PHOTO.data_b64 not in json.dumps(calls)


def test_without_images_a_backend_is_called_as_before():
    backend = Undeclared()
    with inference_turn([]):
        generate(backend, "expression", "system", "user", images=())
        generate(backend, "expression", "system", "user")
    assert backend.calls == [("system", "user", {})] * 2
