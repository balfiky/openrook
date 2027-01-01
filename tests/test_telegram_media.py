"""Photos, voice messages and other files that arrive over Telegram.

Who is answered comes first: nothing a blocked sender sends is fetched, transcribed or read. What did not work is said
in a plain notice, and the bot's token, which is part of every URL, reaches no error and no log line.
No request leaves the test: Telegram stands behind ``httpx.MockTransport``; speech-to-text and the model are scripted.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import logging
import traceback
from types import SimpleNamespace

import httpx
import pytest

from core.inference_errors import MultimodalNotSupportedError
from core.types import IMAGE_MEDIA_TYPES, ImageAttachment
from interface.notices import (
    DOWNLOAD_FAILED, FILE_TOO_LARGE, IMAGE_NOT_ACCEPTED, MEDIA_NOTICES, NO_SPEECH_FOUND, SPEECH_NOT_SET_UP,
    TRANSCRIPT_TOO_LONG, TRANSCRIPTION_FAILED,
)
from openrook_tools.builtin.self_actions import SelfActionContext
from runtime.channels import telegram
from runtime.channels.telegram import TelegramChannel, TelegramClient, TelegramConfig, TelegramFileTooLarge
from runtime.config import RuntimeConfig
from runtime.security import hide_bot_tokens
from runtime.sessions.manager import SessionManager
from runtime.stt import TranscriptionError
from runtime.tools import create_tool_executor
from runtime.unknown_accounts import UnknownAccountsStore
from tests.support.readings import ReadingBackend, conversation, is_reading_prompt, is_review_prompt, reading

SECRET = "AAH-this_is-not-a-real-one"
TOKEN = f"123456789:{SECRET}"
OWNER, STRANGER = 100, 300
SPEECH = {"stt_base_url": "https://speech.example/v1", "stt_model": "a-speech-model"}
REPLY = "So that is where you were."

PHOTO = {"photo": [{"file_id": "photo", "width": 90, "height": 90}]}
IMAGE_FILE = {"document": {"file_id": "scan", "mime_type": "image/png", "file_name": "scan.png"}}
VOICE = {"voice": {"file_id": "voice", "mime_type": "audio/ogg", "duration": 3}}
AUDIO = {"audio": {"file_id": "song", "mime_type": "audio/mpeg", "file_name": "For Ann, private.mp3"}}
MEDIA = {"photo": PHOTO, "image file": IMAGE_FILE, "voice": VOICE, "audio": AUDIO}
FILES = {"photo": ("photos/file_1.jpg", b"a jpeg"), "scan": ("documents/file_2.png", b"a png"),
         "voice": ("voice/file_3.oga", b"opus"), "song": ("music/file_4.mp3", b"mp3")}


class BotApi:
    """Stands in for Telegram. ``problems`` says which call fails and how: a status code or a kind of error.

    ``takes`` says how many seconds a call lasts that is not over at once.
    """

    def __init__(self, line: Line) -> None:
        self.line = line
        self.files = dict(FILES)
        self.says_sizes = True
        self.problems: dict[str, object] = {}
        self.takes: dict[str, float] = {}
        self.updates: list[list[dict]] = []     # one list for each time it is asked

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        _, *_, name = request.url.path.split("/", 2)
        what = json.loads(request.content) if request.content else dict(request.url.params)
        if request.url.path.startswith("/file/"):
            name, what = "file", request.url.path.split("/", 3)[3]
        self.line.log.append((name, what.get("text", what) if isinstance(what, dict) else what))
        await asyncio.sleep(self.takes.get(name, 0))
        if name in {"getFile", "file"}:
            await self.line.meanwhile()
        problem = self.problems.get(name)
        if callable(problem) and not isinstance(problem, type):
            problem = problem(what)
        if isinstance(problem, int):
            return httpx.Response(problem, json={"ok": False, "description": "refused"})
        if problem is not None:
            raise problem(f"Something is wrong with {request.url}", request=request)
        if name == "file":
            return httpx.Response(200, content=next(data for path, data in self.files.values() if path == what))
        result: object = True
        if name == "getFile":
            path, data = self.files[what["file_id"]]
            result = {"file_path": path, **({"file_size": len(data)} if self.says_sizes else {})}
        elif name == "getUpdates":
            result = self.updates.pop(0) if self.updates else self.line.hang_up()
        return httpx.Response(200, json={"ok": True, "result": result})


class Line:
    """A Telegram channel between scripted ends. ``log`` has what was asked of them as (name, what), in order."""

    def __init__(self, config: RuntimeConfig, *, allowlist: set[str] = frozenset()) -> None:
        self.log: list[tuple[str, object]] = []
        self.turns: list[tuple[str, tuple]] = []        # the text and the images of each
        self.recordings: list[dict] = []                # what speech-to-text was given
        self.hears: object = "what was said"
        self.answer: object = REPLY
        self.telegram = BotApi(self)
        self.config, self.active_sessions = config, {}  # all a channel looks at in a session manager
        self.client = TelegramClient(TOKEN)
        self.client.start = self.pick_up
        self.channel = TelegramChannel(self.client, self, TelegramConfig(token=TOKEN, allowlist=set(allowlist)))

    async def pick_up(self) -> None:
        self.client._http = httpx.AsyncClient(transport=httpx.MockTransport(self.telegram))

    def hang_up(self) -> list:
        """Nothing more comes in, so polling ends."""
        self.channel._running = False
        return []

    async def meanwhile(self) -> None:
        """What happens while somebody waits for an answer."""

    async def handle_message(self, platform, user_id, chat_id, text, *, images=()) -> str:
        self.log.append(("turn", user_id))
        self.turns.append((text, images))
        await self.meanwhile()
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    async def transcribe(self, recording: bytes, **told) -> str:
        self.log.append(("transcribe", told["filename"]))
        self.recordings.append({"recording": recording, **told})
        await self.meanwhile()
        if isinstance(self.hears, Exception):
            raise self.hears
        return self.hears

    def receive(self, *updates: dict) -> None:
        async def run():
            await self.client.start()
            try:
                for update in updates:
                    await self.channel.handle_update(update)
            finally:
                await self.client.close()

        asyncio.run(run())

    @property
    def done(self) -> list[str]:
        """What happened, apart from the typing sign."""
        return [name for name, _ in self.log if name != "sendChatAction"]

    @property
    def said(self) -> list[str]:
        return [text for name, text in self.log if name == "sendMessage"]


_numbers = itertools.count(1)


def message(content: dict, sender: int = OWNER, chat: dict | None = None) -> dict:
    """A Telegram update with one message that holds ``content``."""
    return {"update_id": next(_numbers), "message": {
        "from": {"id": sender, "first_name": "Somebody"}, "chat": chat or {"id": sender, "type": "private"}, **content}}


@pytest.fixture
def line(tmp_path, monkeypatch):
    """Makes a channel. Speech-to-text is set up unless the test says otherwise."""
    def make(*, allowlist=(), **settings) -> Line:
        made = Line(RuntimeConfig(data_dir=str(tmp_path / "data"), **{**SPEECH, **settings}), allowlist=set(allowlist))
        monkeypatch.setattr(telegram, "transcribe_audio", made.transcribe)
        return made

    return make


def image(data: bytes, media_type: str = "image/jpeg") -> ImageAttachment:
    return ImageAttachment(media_type, base64.b64encode(data).decode())


# ---------------------------------------------------------------------------
# Who is answered comes first
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("content", [*MEDIA.values(), {"sticker": {"file_id": "s"}}, {"text": "/start"}],
                         ids=[*MEDIA, "sticker", "command"])
@pytest.mark.parametrize(("who", "settings", "listed"), [
    ({"sender": STRANGER}, {"owner_only": True, "owner_chat_id": str(OWNER)}, [str(STRANGER)]),
    ({"chat": {"id": -500, "type": "group"}}, {"owner_only": True, "owner_chat_id": str(OWNER)}, []),
    ({"sender": STRANGER}, {"allowlist": {str(OWNER)}}, []),
], ids=["unknown in owner-only mode", "a group in owner-only mode", "not on the allowlist"])
def test_nothing_a_blocked_sender_sends_is_fetched_transcribed_or_answered(line, content, who, settings, listed):
    blocked = line(**settings)
    blocked.receive(message(content, **who))
    assert blocked.log == []      # no typing sign either
    # The owner finds an unknown account in Settings, whatever kind of message it sent.
    accounts = UnknownAccountsStore(blocked.config.data_dir).list()
    assert [account["account_id"] for account in accounts] == listed


@pytest.mark.parametrize("settings", [
    {"owner_only": True, "owner_chat_id": str(OWNER)}, {"allowlist": {str(OWNER)}}, {},
], ids=["owner-only mode", "on the allowlist", "no allowlist"])
@pytest.mark.parametrize("kind", MEDIA)
def test_the_same_messages_lead_to_a_reply_for_somebody_who_is_answered(line, kind, settings):
    open_line = line(**settings)
    open_line.receive(message(MEDIA[kind]))
    heard = ["transcribe"] if kind in {"voice", "audio"} else []
    assert open_line.done == ["getFile", "file", *heard, "turn", "sendMessage"]
    assert open_line.said == [REPLY]


def test_an_update_that_comes_twice_is_handled_once(line):
    twice = line()
    update = message(PHOTO)
    twice.receive(update, update)
    assert twice.done == ["getFile", "file", "turn", "sendMessage"]


def test_research_takes_text_alone(line):
    research = line(research_mode=True)
    research.receive(*map(message, MEDIA.values()))
    assert research.log == []
    research.receive(message({"text": "hello"}))
    assert research.turns == [("hello", ())]


# ---------------------------------------------------------------------------
# Photos and image files
# ---------------------------------------------------------------------------


def test_the_limits():
    assert telegram.MAX_PHOTO_BYTES == 10 * 1024 * 1024 and telegram.MAX_AUDIO_BYTES == 25 * 1024 * 1024


def test_a_photo_goes_on_with_its_caption_and_without_one_there_are_no_words(line):
    photos = line()
    photos.receive(message({**PHOTO, "caption": "our garden"}), message(PHOTO))
    assert photos.turns == [("our garden", (image(b"a jpeg"),)), ("", (image(b"a jpeg"),))]


@pytest.mark.parametrize(("sizes", "fetched"), [
    ({"small": 10, "medium": 60, "large": 100}, ["large"]),
    ({"small": 10, "medium": 60, "large": 101}, ["medium"]),
    ({"small": 101, "medium": 102, "large": 103}, []),
], ids=["the largest", "the next smaller one", "none"])
@pytest.mark.parametrize("says", ["in the message", "when asked", "nowhere"])
def test_the_largest_photo_that_fits_is_taken(line, monkeypatch, sizes, fetched, says):
    monkeypatch.setattr(telegram, "MAX_PHOTO_BYTES", 100)
    photos = line()
    photos.telegram.files = {name: (name, name[:1].encode() * size) for name, size in sizes.items()}
    photos.telegram.says_sizes = says != "nowhere"
    # Telegram lists the smallest first; nothing here rests on that.
    told = {name: {"file_size": size} if says == "in the message" else {} for name, size in sizes.items()}
    photos.receive(message({"photo": [{"file_id": name, "width": side, "height": side, **told[name]}
                                      for name, side in (("medium", 320), ("large", 1280), ("small", 90))]}))

    assert photos.turns == [("", (image(name[:1].encode() * sizes[name]),)) for name in fetched]
    assert photos.said == ([REPLY] if fetched else [MEDIA_NOTICES[FILE_TOO_LARGE]])
    # A size known beforehand saves the download, and one named in the message even the question.
    too_large = [name for name in ("large", "medium", "small") if sizes[name] > 100 and name not in fetched]
    assert [what for name, what in photos.log if name == "file"] == [
        *(too_large if says == "nowhere" else []), *fetched]
    assert [what["file_id"] for name, what in photos.log if name == "getFile"] == [
        *([] if says == "in the message" else too_large), *fetched]


@pytest.mark.parametrize("media_type", sorted(IMAGE_MEDIA_TYPES))
def test_an_image_sent_as_a_file_keeps_its_type(line, media_type):
    files = line()
    files.receive(message({"document": {"file_id": "scan", "mime_type": media_type}, "caption": "a scan"}))
    assert files.turns == [("a scan", (image(b"a png", media_type),))]


@pytest.mark.parametrize("content", [
    {"sticker": {"file_id": "x"}}, {"video": {"file_id": "x", "mime_type": "video/mp4"}},
    {"video_note": {"file_id": "x"}}, {"location": {"latitude": 1.0, "longitude": 2.0}},
    {"animation": {"file_id": "x"}, "document": {"file_id": "x", "mime_type": "video/mp4"}},
    {"document": {"file_id": "x", "mime_type": "application/pdf"}, "caption": "read this"},
    {"document": {"file_id": "x"}}, {"photo": []}, {"new_chat_title": "a title"},
], ids=lambda content: next(iter(content)))
def test_anything_else_is_ignored_without_a_word(line, content):
    quiet = line()
    quiet.receive(message(content))
    assert quiet.log == []


# ---------------------------------------------------------------------------
# Recordings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("content", "path", "name"), [
    (VOICE, "voice/file_3.oga", "voice.ogg"), (VOICE, "voice/file_3", "voice.ogg"),
    (AUDIO, "music/file_4.MP3", "audio.mp3"), (AUDIO, "music/file_4.m4a", "audio.m4a"),
])
def test_what_speech_to_text_is_given(line, content, path, name):
    """The recording, its format and the settings. The person's own name for a file stays here."""
    speech = line(stt_api_key="a-speech-key", stt_language="ar")
    (kind, sent), = content.items()
    speech.telegram.files[sent["file_id"]] = (path, b"sound")
    speech.receive(message(content))
    assert speech.recordings == [{
        "recording": b"sound", "filename": name, "content_type": sent["mime_type"],
        "base_url": SPEECH["stt_base_url"], "model": SPEECH["stt_model"], "api_key": "a-speech-key", "language": "ar"}]


def test_what_is_said_goes_on_as_the_message_after_a_caption(line):
    speech = line()
    speech.hears = "  Where did I leave it?\n"
    speech.receive(message(VOICE), message({**AUDIO, "caption": "from this morning"}))
    assert speech.turns == [("Where did I leave it?", ()), ("from this morning\n\nWhere did I leave it?", ())]


def test_a_caption_or_a_spoken_word_is_never_a_command(line):
    speech = line(owner_chat_id=str(OWNER))
    speech.hears = "/new"
    speech.receive(message({**PHOTO, "caption": "/reset"}), message(VOICE), message({**AUDIO, "caption": "/debug"}))
    assert [text for text, _ in speech.turns] == ["/reset", "/new", "/debug\n\n/new"]
    assert speech.said == [REPLY] * 3


def test_new_settings_count_from_the_next_recording_on(line):
    speech = line(stt_base_url="")
    speech.receive(message(VOICE))
    speech.config = RuntimeConfig(data_dir=speech.config.data_dir, **SPEECH)     # what a save in Settings leads to
    speech.receive(message(VOICE))
    assert speech.said == [MEDIA_NOTICES[SPEECH_NOT_SET_UP], REPLY]


# ---------------------------------------------------------------------------
# What is said when it did not work
# ---------------------------------------------------------------------------


def test_the_notices_as_they_were_agreed():
    assert MEDIA_NOTICES == {
        SPEECH_NOT_SET_UP: "[status] Voice messages need speech-to-text, which is not set up. "
                           "The owner can add it in Settings > Channels.",
        FILE_TOO_LARGE: "[status] This file is too large to process.",
        DOWNLOAD_FAILED: "[error] The file could not be downloaded from Telegram.",
        TRANSCRIPTION_FAILED: "[error] The voice message could not be transcribed.",
        NO_SPEECH_FOUND: "[status] No speech was found in the voice message.",
        TRANSCRIPT_TOO_LONG: "[status] This voice message is too long to process.",
        IMAGE_NOT_ACCEPTED: "[status] The configured language model does not accept this image, "
                            "so there is no reply to this message.",
    }


def sized(content: dict, size: int) -> dict:
    return {kind: {**sent, "file_size": size} for kind, sent in content.items()}


@pytest.mark.parametrize(("content", "set_up", "notice", "done"), [
    # Without speech-to-text nothing is downloaded, and a caption alone is not answered.
    (VOICE, {"config": {"stt_base_url": ""}}, SPEECH_NOT_SET_UP, []),
    ({**AUDIO, "caption": "listen"}, {"config": {"stt_model": ""}}, SPEECH_NOT_SET_UP, []),
    (sized(VOICE, telegram.MAX_AUDIO_BYTES + 1), {}, FILE_TOO_LARGE, []),
    (sized(IMAGE_FILE, telegram.MAX_PHOTO_BYTES + 1), {}, FILE_TOO_LARGE, []),
    (PHOTO, {"problems": {"getFile": 400}}, DOWNLOAD_FAILED, ["getFile"]),
    (VOICE, {"problems": {"file": 404}}, DOWNLOAD_FAILED, ["getFile", "file"]),
    (PHOTO, {"problems": {"file": httpx.ConnectError}}, DOWNLOAD_FAILED, ["getFile", "file"]),
    (PHOTO, {"files": {"photo": ("photos/file_1.jpg", b"")}}, DOWNLOAD_FAILED, ["getFile", "file"]),
    (VOICE, {"hears": TranscriptionError("no answer")}, TRANSCRIPTION_FAILED, ["getFile", "file", "transcribe"]),
    (VOICE, {"hears": RuntimeError("busy")}, TRANSCRIPTION_FAILED, ["getFile", "file", "transcribe"]),
    (VOICE, {"hears": ""}, NO_SPEECH_FOUND, ["getFile", "file", "transcribe"]),
    ({**VOICE, "caption": "listen"}, {"hears": " \n"}, NO_SPEECH_FOUND, ["getFile", "file", "transcribe"]),
    (VOICE, {"hears": "a" * 16_001}, TRANSCRIPT_TOO_LONG, ["getFile", "file", "transcribe"]),
    ({**VOICE, "caption": "abcd"}, {"hears": "a" * 15_995}, TRANSCRIPT_TOO_LONG, ["getFile", "file", "transcribe"]),
    (PHOTO, {"answer": MultimodalNotSupportedError("refused")}, IMAGE_NOT_ACCEPTED, ["getFile", "file", "turn"]),
], ids=["no address", "no model", "a long recording", "a large image file", "no such file", "a file that is gone",
        "no connection", "an empty file", "the server refuses", "another error", "silence", "a caption and silence",
        "a long transcript", "a long transcript with its caption", "a model that takes no image"])
def test_what_did_not_work_is_said_once_and_plainly(line, content, set_up, notice, done):
    failing = line(**set_up.get("config", {}))
    failing.hears = set_up.get("hears", failing.hears)
    failing.answer = set_up.get("answer", failing.answer)
    failing.telegram.files.update(set_up.get("files", {}))
    failing.telegram.problems.update(set_up.get("problems", {}))
    failing.receive(message(content))
    assert failing.done == [*done, "sendMessage"] and failing.said == [MEDIA_NOTICES[notice]]


def test_a_message_just_short_enough_is_answered(line):
    speech = line()
    speech.hears = "a" * 15_994
    speech.receive(message({**VOICE, "caption": "abcd"}))
    assert [len(text) for text, _ in speech.turns] == [16_000] and speech.said == [REPLY]


def test_a_download_that_does_not_end_is_given_up(line, monkeypatch):
    monkeypatch.setattr(telegram, "_DOWNLOAD_SECONDS", 0.02)
    slow = line()
    slow.telegram.takes["file"] = 3
    slow.receive(message(PHOTO))
    assert slow.said == [MEDIA_NOTICES[DOWNLOAD_FAILED]] and slow.turns == []


def test_what_an_error_quotes_is_in_no_notice_and_no_log(line, caplog):
    caplog.set_level(logging.DEBUG)
    speech = line(stt_api_key="a-speech-key")
    speech.hears = ValueError("a-speech-key is not welcome at https://speech.example/v1")
    speech.receive(message(VOICE))
    speech.hears = TranscriptionError("The speech-to-text server answered with status 401")
    speech.receive(message(VOICE))
    logged = [record.getMessage() for record in caplog.records if record.name == telegram.__name__]
    assert logged == ["A voice message was not transcribed. ValueError",
                      "A voice message was not transcribed. The speech-to-text server answered with status 401"]
    assert "a-speech-key" not in caplog.text and "speech.example" not in caplog.text


@pytest.mark.parametrize("content", [PHOTO, VOICE], ids=["photo", "voice"])
def test_the_typing_sign_covers_the_whole_wait_and_stops_before_the_reply(line, monkeypatch, content):
    monkeypatch.setattr(telegram, "_TYPING_INTERVAL", 0.002)
    typing = line()
    typing.telegram.takes["sendMessage"] = 0.05

    def signs() -> int:
        return sum(name == "sendChatAction" for name, _ in typing.log)

    async def until_two_more():
        """Every step lasts until the sign was sent anew, twice, since one of them may have been on its way."""
        before = signs()

        async def sent():
            while signs() < before + 2:
                await asyncio.sleep(0.001)

        await asyncio.wait_for(sent(), 10)

    async def run():
        await typing.client.start()
        typing.meanwhile = until_two_more
        await typing.channel.handle_update(message(content))
        await typing.client.close()

    asyncio.run(run())
    assert typing.log[-1] == ("sendMessage", REPLY)
    assert signs() >= 2 * (len(typing.done) - 1)


# ---------------------------------------------------------------------------
# The client: files
# ---------------------------------------------------------------------------


def fetch(handler, **options):
    """``download_file`` against a handler of its own, and the requests it made."""
    asked: list[httpx.Request] = []

    async def run():
        client = TelegramClient(TOKEN)
        client._http = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: asked.append(request) or handler(request)), **options)
        try:
            return await client.download_file("id", max_bytes=100)
        finally:
            await client.close()

    try:
        return asyncio.run(run()), asked
    except Exception as error:
        return error, asked


def serving(path: str, answer, **found):
    """Telegram with one file."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/getFile"):
            return httpx.Response(200, json={"ok": True, "result": {"file_path": path, **found}})
        return answer()

    return handler


def test_a_file_is_fetched_by_its_path_with_every_character_kept():
    path = "documents/two words?#1%2e.png"
    got, asked = fetch(serving(path, lambda: httpx.Response(200, content=b"data")))
    assert got == (b"data", path)
    assert asked[0].url.params["file_id"] == "id" and asked[1].headers["accept-encoding"] == "identity"
    assert asked[1].url.raw_path.decode() == f"/file/bot{TOKEN}/documents/two%20words%3F%231%252e.png"


def test_a_file_reported_as_too_large_is_not_asked_for():
    got, asked = fetch(serving("a", lambda: httpx.Response(200, content=b"data"), file_size=101))
    assert isinstance(got, TelegramFileTooLarge) and len(asked) == 1


def test_a_file_that_runs_over_is_not_read_to_its_end():
    read = []

    async def without_end():
        for part in itertools.count():
            read.append(part)
            yield b"x" * 40

    got, _ = fetch(serving("a", lambda: httpx.Response(200, content=without_end()), file_size=5))
    assert isinstance(got, TelegramFileTooLarge) and read == [0, 1, 2]


def test_a_redirect_is_not_followed():
    """Even where the client would: whoever the other address belongs to gets no request."""
    got, asked = fetch(serving("a", lambda: httpx.Response(302, headers={"location": "https://elsewhere.example/"})),
                       follow_redirects=True)
    assert isinstance(got, httpx.HTTPStatusError) and got.response.status_code == 302
    assert [request.url.host for request in asked] == ["api.telegram.org"] * 2


# ---------------------------------------------------------------------------
# The client: its token
# ---------------------------------------------------------------------------

CALLS = {
    "getUpdates": lambda client: client.get_updates(timeout=0),
    "sendMessage": lambda client: client.send_message(OWNER, "hello"),
    "getFile": lambda client: client.download_file("photo", max_bytes=100),
    "file": lambda client: client.download_file("photo", max_bytes=100),
}


@pytest.mark.parametrize("problem", [
    401, 403, 404, 500, httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError,
], ids=lambda problem: getattr(problem, "__name__", str(problem)))
@pytest.mark.parametrize("call", CALLS)
def test_an_error_keeps_its_kind_and_loses_the_token(line, caplog, call, problem):
    caplog.set_level(logging.DEBUG)
    failing = line()
    failing.telegram.problems[call] = problem

    async def run():
        await failing.client.start()
        try:
            await CALLS[call](failing.client)
        except httpx.HTTPError as error:
            return error
        finally:
            await failing.client.close()

    error = asyncio.run(run())
    shown = [str(error), repr(error), str(error.request.url), "".join(traceback.format_exception(error)), caplog.text]
    if isinstance(problem, int):
        assert type(error) is httpx.HTTPStatusError and error.response.status_code == problem
        shown.append(str(error.response.url))
    else:
        assert type(error) is problem
    assert "[redacted]" in str(error)      # it did quote the address
    assert not any(SECRET in text for text in shown)
    # Nothing leads back to the original, whose request holds the address.
    assert error.__cause__ is None and error.__context__ is None


def test_what_httpx_logs_of_each_request_has_no_token(line, caplog):
    caplog.set_level(logging.INFO)
    photos = line()
    photos.telegram.takes["getFile"] = 0.01     # long enough for a typing sign
    photos.receive(message(PHOTO))
    lines = [record.getMessage() for record in caplog.records if record.name == "httpx"]
    for address in ("bot[redacted]/getFile?file_id=photo", "file/bot[redacted]/photos/file_1.jpg",
                    "bot[redacted]/sendMessage", "bot[redacted]/sendChatAction"):
        assert any(f"https://api.telegram.org/{address} " in logged for logged in lines), address
    assert SECRET not in caplog.text


def test_one_filter_is_enough_for_any_number_of_clients():
    before = len(logging.getLogger("httpx").filters)
    TelegramClient(TOKEN)
    TelegramClient(TOKEN)
    assert len(logging.getLogger("httpx").filters) <= max(before, 1)


@pytest.mark.parametrize(("text", "shown"), [
    (f"GET https://api.telegram.org/bot{TOKEN}/getMe ok", "GET https://api.telegram.org/bot[redacted]/getMe ok"),
    (f"'https://api.telegram.org/file/bot{TOKEN}/a/b.jpg'", "'https://api.telegram.org/file/bot[redacted]/a/b.jpg'"),
    (f"http://localhost:8081/bot{TOKEN}/getMe", "http://localhost:8081/bot[redacted]/getMe"),
    (f"https://api.telegram.org/bot{TOKEN.replace(':', '%3A')}", "https://api.telegram.org/bot[redacted]"),
    ("https://api.telegram.org/botnot-even-a-token/getMe", "https://api.telegram.org/bot[redacted]/getMe"),
])
def test_a_token_is_found_in_any_bot_address(text, shown):
    assert hide_bot_tokens(text) == shown


@pytest.mark.parametrize("text", [
    "https://shop.example/bottles/12:30", "https://a.example/robots.txt", "/bot/1:2", "bot 1:2"])
def test_other_addresses_stay_as_they_are(text):
    assert hide_bot_tokens(text) == text


@pytest.mark.parametrize("problem", [403, httpx.ConnectError], ids=["refused", "no connection"])
def test_an_alert_that_failed_leaves_no_token_in_its_receipt(monkeypatch, tmp_path, caplog, problem):
    """``self.alert_owner`` writes to Telegram by itself, and its receipt reaches the model and the study log."""
    caplog.set_level(logging.DEBUG)

    def answer(request):
        if isinstance(problem, int):
            return httpx.Response(problem)
        raise problem(f"No way to {request.url}", request=request)

    def post(url, **options):
        with httpx.Client(transport=httpx.MockTransport(answer)) as client:
            return client.post(url, **options)

    monkeypatch.setattr(httpx, "post", post)
    executor = create_tool_executor(RuntimeConfig(
        data_dir=str(tmp_path / "data"), tools_workspace=str(tmp_path / "workspace"), telegram_token=TOKEN))
    executor.set_self_action_context(SelfActionContext(owner_chat_id=str(OWNER), telegram_token=TOKEN))
    receipt = executor.execute("self.alert_owner", {"reason": "a reason", "detail": "a detail"})
    assert not receipt.success and "telegram send failed" in receipt.error and "[redacted]" in receipt.error
    assert SECRET not in repr(receipt) and SECRET not in caplog.text


# ---------------------------------------------------------------------------
# Polling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("content", [{"text": "hello"}, PHOTO], ids=["text", "photo"])
def test_a_person_who_blocked_the_bot_does_not_stop_it_for_the_others(line, caplog, content):
    """Telegram answers 403 to a message for somebody who has blocked the bot."""
    polling = line()
    first, second = message(content, sender=200), message({"text": "still there?"})
    polling.telegram.updates = [[first, second]]
    polling.telegram.problems["sendMessage"] = lambda text: 403 if len(polling.turns) < 2 else None
    asyncio.run(polling.channel.start())

    assert [who for name, who in polling.log if name == "turn"] == ["200", str(OWNER)]
    # It was asked again afterwards, for what comes after both.
    assert [what.get("offset") for name, what in polling.log if name == "getUpdates"] == [
        None, str(second["update_id"] + 1)]
    assert f"Telegram update {first['update_id']} could not be handled" in caplog.text
    assert SECRET not in caplog.text and "bot token was rejected" not in caplog.text


@pytest.mark.parametrize("status", [401, 403])
def test_a_token_that_telegram_rejects_still_stops_it(line, caplog, status):
    polling = line()
    # If it asked again there would be nothing more, and it would end for that reason.
    polling.telegram.problems["getUpdates"] = lambda _: status if polling.done == ["getUpdates"] else None
    asyncio.run(polling.channel.start())
    assert polling.done == ["getUpdates"]
    assert f"bot token was rejected with HTTP {status}" in caplog.text and SECRET not in caplog.text


# ---------------------------------------------------------------------------
# From Telegram to the model and back
# ---------------------------------------------------------------------------


def test_a_photo_and_a_voice_message_reach_the_model_and_are_answered(line, caplog):
    caplog.set_level(logging.DEBUG)
    photo = b"\xff\xd8\xff" + bytes(range(256)) * 2
    in_text = base64.b64encode(photo).decode()
    backend = ReadingBackend(lambda text: reading(conversation(text) if text else {
        "description": "a dog on a beach", "kind": "conversation", "source_span": ""}), drafts=[REPLY, "On the sofa."])
    chat = line()
    chat.telegram.files["photo"] = ("photos/file_1.jpg", photo)
    chat.hears = "Where is he now?"

    async def run():
        manager = SessionManager(chat.config, backend_factory=lambda: backend)
        chat.channel.set_session_manager(manager)
        await chat.client.start()
        try:
            await chat.channel.handle_update(message(PHOTO))
            await chat.channel.handle_update(message(VOICE))
            session, = manager.active_sessions.values()
            return SimpleNamespace(history=list(session.pipeline._conversation_history))
        finally:
            await chat.client.close()
            await manager.shutdown()

    kept = asyncio.run(run())
    assert chat.said == [REPLY, "On the sofa."]
    shown = {"reading": [], "draft": [], "review": []}
    for (system, _), images in zip(backend.calls, backend.images, strict=True):
        kind = "reading" if is_reading_prompt(system) else "review" if is_review_prompt(system) else "draft"
        shown[kind].append(images)
    assert shown["reading"] == shown["draft"][:2] == [(image(photo),), ()] and not any(shown["review"])
    # What was said is an ordinary message of the person's, and the photo is a count and a description.
    assert backend.reading_calls == ["", "Where is he now?"]
    assert kept.history == [
        {"role": "user", "content": "", "images_attached": 1, "images_as_read": "a dog on a beach"},
        {"role": "assistant", "content": REPLY},
        {"role": "user", "content": "Where is he now?"}, {"role": "assistant", "content": "On the sofa."}]
    pieces = [in_text[start:start + 24] for start in range(0, len(in_text) - 24, 24)]
    assert not any(piece in caplog.text for piece in pieces)
