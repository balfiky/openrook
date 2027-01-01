"""Telegram channel — long-polling adapter with allowlist, dedupe, and typing.

It takes text, photos and image files, voice messages and audio files. A photo goes to the character with
its caption; what is said in a recording is transcribed (``runtime/stt.py``) and goes on as text. Neither
file is kept. Anything else somebody sends is ignored.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote

import httpx

from core.inference_errors import MultimodalNotSupportedError
from core.types import IMAGE_MEDIA_TYPES, ImageAttachment
from interface.notices import (
    DOWNLOAD_FAILED, FILE_TOO_LARGE, IMAGE_NOT_ACCEPTED, NO_SPEECH_FOUND, SPEECH_NOT_SET_UP, TRANSCRIPT_TOO_LONG,
    TRANSCRIPTION_FAILED, empty_kind_for_error, media_notice, status_notice_for,
)
from pipeline.pending_thought import schedule_session_thought
from pipeline.types import EMPTY_BACKEND_FAILURE, EMPTY_EXPRESSION_FAILURE
from runtime.debug.explain import explain_turn
from runtime.debug.mental_state import (
    bar as _bar,
    health_label as _mental_health_label,
    modulator_names,
    resting_valence,
    rests_at,
    stability_score as _mental_stability_score,
)
from runtime.debug.persona_view import build_persona_view
from runtime.debug.relationship_view import build_relationship_view
from runtime.people import answered, owner_only_active, person_for, session_key_for
from runtime.security import hide_bot_tokens, hide_bot_tokens_in_logs
from runtime.sessions.manager import SessionManager
from runtime.stt import TranscriptionError, transcribe_audio
from runtime.unknown_accounts import UnknownAccountsStore
from runtime.llm.diagnostics import diagnose_llm_error, record_llm_health

log = logging.getLogger(__name__)

# Typing action expires after 5 s on Telegram; resend every 4 s.
_TYPING_INTERVAL = 4.0

# Telegram sendMessage caps text at 4096 chars; leave headroom for safety.
_MAX_MESSAGE_LEN = 4000

MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024
# A message is not longer than the chat page takes, however it was given.
MAX_TRANSCRIPT_CHARS = 16_000
# Updates are handled one after another, so a download may not hold up the next one for ever.
_DOWNLOAD_SECONDS = 120.0


def _chunk_text(text: str, limit: int = _MAX_MESSAGE_LEN) -> list[str]:
    """Split text into Telegram-sized chunks, preferring newline boundaries."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    if remaining:
        chunks.append(remaining)
    return chunks


def is_telegram_token_pollable(token: str) -> bool:
    """Return true for tokens that are shaped enough to start polling.

    Admin validation may store draft tokens so operators can fix them later,
    but the runtime should not hammer Telegram with obviously malformed values.
    A real Bot API token starts with a numeric bot id, then a colon, then a
    non-empty secret.
    """
    value = (token or "").strip()
    if not value or any(ch.isspace() for ch in value):
        return False
    bot_id, sep, secret = value.partition(":")
    return bool(sep and bot_id.isdigit() and secret)


# ---------------------------------------------------------------------------
# Dedupe cache
# ---------------------------------------------------------------------------

class DedupeCache:
    """TTL cache of recently seen Telegram update IDs."""

    def __init__(self, ttl: float = 60.0) -> None:
        self._seen: dict[int, float] = {}
        self._ttl = ttl

    def is_duplicate(self, update_id: int) -> bool:
        self._evict_expired()
        return update_id in self._seen

    def mark(self, update_id: int) -> None:
        self._seen[update_id] = time.time()

    def _evict_expired(self) -> None:
        cutoff = time.time() - self._ttl
        self._seen = {k: v for k, v in self._seen.items() if v > cutoff}

    def __len__(self) -> int:
        self._evict_expired()
        return len(self._seen)


# ---------------------------------------------------------------------------
# Thin Telegram Bot API client
# ---------------------------------------------------------------------------

class TelegramFileTooLarge(Exception):
    """A file is larger than was asked for."""


class TelegramClient:
    """Minimal async wrapper around the Telegram Bot API (httpx).

    The bot's token is part of every URL, which ``httpx`` puts in its errors and its log. It is taken out
    of both: an error raised here has the same type and status code and no request that leads to the token.
    """

    def __init__(self, token: str, timeout: float = 60.0) -> None:
        hide_bot_tokens_in_logs()
        self._token = token
        self._base = f"https://api.telegram.org/bot{token}"
        self._files = f"https://api.telegram.org/file/bot{token}"
        self._timeout = timeout
        self._http: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._http = httpx.AsyncClient(timeout=self._timeout)

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def get_updates(
        self, offset: int | None = None, timeout: int = 30,
    ) -> list[dict]:
        params: dict = {"timeout": timeout, "allowed_updates": '["message"]'}
        if offset is not None:
            params["offset"] = offset
        resp = await self._request("GET", "getUpdates", params=params, timeout=timeout + 10)
        return resp.json()["result"]

    async def send_message(self, chat_id: int, text: str) -> dict:
        result: dict = {}
        for chunk in _chunk_text(text):
            resp = await self._request("POST", "sendMessage", json={"chat_id": chat_id, "text": chunk})
            result = resp.json().get("result", {})
        return result

    async def download_file(self, file_id: str, *, max_bytes: int) -> tuple[bytes, str]:
        """A file somebody sent, and the path Telegram has for it.

        A file over ``max_bytes`` is :class:`TelegramFileTooLarge`: before the download where Telegram
        says how large it is, and otherwise as soon as more than that has come in.
        """
        found = (await self._request("GET", "getFile", params={"file_id": file_id})).json()["result"]
        if (found.get("file_size") or 0) > max_bytes:
            raise TelegramFileTooLarge(f"More than {max_bytes} bytes")
        path, data = str(found["file_path"]), bytearray()
        try:
            async with self._http.stream("GET", f"{self._files}/{quote(path)}", follow_redirects=False,
                                         headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                async for part in response.aiter_bytes():
                    data += part
                    if len(data) > max_bytes:
                        raise TelegramFileTooLarge(f"More than {max_bytes} bytes")
            return bytes(data), path
        except httpx.HTTPError as error:
            failure = self._without_token(error)
        raise failure

    async def send_typing(self, chat_id: int) -> None:
        try:
            await self._http.post(
                f"{self._base}/sendChatAction",
                json={"chat_id": chat_id, "action": "typing"},
            )
        except Exception:
            pass  # typing indicator is best-effort

    async def _request(self, method: str, name: str, **options: Any) -> httpx.Response:
        """One call of the Bot API that succeeded."""
        try:
            response = await self._http.request(method, f"{self._base}/{name}", **options)
            return response.raise_for_status()
        except httpx.HTTPError as error:
            failure = self._without_token(error)
        # Out here the original is neither its cause nor its context, so no traceback shows that one.
        raise failure

    def _without_token(self, error: httpx.HTTPError) -> httpx.HTTPError:
        """The same failure, without the URL that the token is part of."""
        text = hide_bot_tokens(str(error))
        if self._token:
            text = text.replace(self._token, "[redacted]")
        request = httpx.Request("GET", "https://api.telegram.org/")
        if isinstance(error, httpx.HTTPStatusError):
            return httpx.HTTPStatusError(
                text, request=request, response=httpx.Response(error.response.status_code, request=request))
        return type(error)(text, request=request)


# ---------------------------------------------------------------------------
# Telegram channel
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Media:
    """A photo or a recording in a message: the files it is offered as, the preferred one first."""
    kind: str   # "image", "voice" or "audio"
    files: tuple[dict, ...]
    media_type: str
    max_bytes: int


class _MediaProblem(Exception):
    """Why a photo or a recording led to no turn, as a kind of ``interface.notices.media_notice``."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def _media_of(message: dict) -> _Media | None:
    """The photo, image file or recording in a message, or None when it holds something else."""
    if message.get("photo"):
        # Telegram keeps a photo as JPEG in several sizes.
        sizes = sorted(message["photo"], key=lambda size: size.get("width", 0) * size.get("height", 0), reverse=True)
        return _Media("image", tuple(sizes), "image/jpeg", MAX_PHOTO_BYTES)
    document = message.get("document") or {}
    if document.get("mime_type") in IMAGE_MEDIA_TYPES:
        return _Media("image", (document,), document["mime_type"], MAX_PHOTO_BYTES)
    for kind in ("voice", "audio"):
        if message.get(kind):
            return _Media(kind, (message[kind],), message[kind].get("mime_type") or "audio/ogg", MAX_AUDIO_BYTES)
    return None


def _recording_name(kind: str, path: str) -> str:
    """The name a recording is sent on with. Its ending tells the format; the person's own name for it is left out."""
    ending = PurePosixPath(path).suffix.lower()
    return kind + (".ogg" if ending in {"", ".oga"} else ending)


@dataclass
class TelegramConfig:
    """Telegram-specific configuration."""
    token: str = ""
    allowlist: set[str] = field(default_factory=set)
    poll_timeout: int = 30
    dedupe_ttl: float = 60.0


class TelegramChannel:
    """Telegram long-polling channel.

    Features:
    - Allowlist by numeric user ID (empty = allow all)
    - Per-update dedupe with TTL cache
    - Photos, and recordings where speech-to-text is set up
    - Typing indicators resent every 4 s while OpenRook processes
    - Commands: /help, /status, /mental, /mood, /new, /reset, /debug
    """

    def __init__(
        self,
        client: TelegramClient,
        session_manager: SessionManager,
        config: TelegramConfig,
    ) -> None:
        self._client = client
        self._manager = session_manager
        self._config = config
        self._allowlist = config.allowlist
        self._dedupe = DedupeCache(ttl=config.dedupe_ttl)
        self._running = False

    def set_session_manager(self, session_manager: SessionManager) -> None:
        """Rebind live polling to a fresh runtime manager after admin reloads."""
        self._manager = session_manager

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Run the long-polling loop until stopped."""
        self._running = True
        await self._client.start()
        log.info("Telegram channel started (polling)")

        offset: int | None = None
        while self._running:
            try:
                updates = await self._client.get_updates(
                    offset=offset, timeout=self._config.poll_timeout,
                )
                for update in updates:
                    update_id = update["update_id"]
                    offset = update_id + 1
                    try:
                        await self.handle_update(update)
                    except Exception:
                        # It concerns this update alone. A person who has blocked the bot makes Telegram
                        # answer 403 to the reply, which says nothing about the token.
                        if self._running:
                            log.exception("Telegram update %s could not be handled", update_id)
            except asyncio.CancelledError:
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in {401, 403}:
                    log.error(
                        "Telegram polling stopped: bot token was rejected with HTTP %s",
                        exc.response.status_code,
                    )
                    self._running = False
                    break
                if self._running:
                    log.exception("Telegram polling error")
                    await asyncio.sleep(1)
            except Exception:
                if self._running:
                    log.exception("Telegram polling error")
                    await asyncio.sleep(1)

    async def stop(self) -> None:
        self._running = False
        await self._client.close()

    # ------------------------------------------------------------------
    # Update handling (public for testability)
    # ------------------------------------------------------------------

    async def handle_update(self, update: dict) -> None:
        """Process a single Telegram update."""
        update_id = update.get("update_id")
        if update_id is None:
            return

        # Dedupe
        if self._dedupe.is_duplicate(update_id):
            log.debug("Duplicate update %d dropped", update_id)
            return
        self._dedupe.mark(update_id)

        # Extract message
        msg = update.get("message")
        if msg is None:
            return

        from_user = msg.get("from")
        if from_user is None:
            return
        user_id = str(from_user["id"])
        chat = msg["chat"]
        chat_id: int = chat["id"]
        chat_type: str = str(chat.get("type") or "").strip().lower()

        # Who is answered comes first: nothing a blocked sender sends is looked at any further.
        # Owner-only mode: private chats only, allowlist has no effect,
        # unknown private senders are dropped and recorded for Settings.
        config = self._manager.config
        if owner_only_active(config):
            is_private = (
                chat_type == "private" if chat_type else str(chat_id) == user_id
            )
            if not is_private:
                log.debug("Ignoring non-private Telegram chat %s in owner-only mode", chat_id)
                return
            if not answered(config, "telegram", user_id):
                display_name = _telegram_display_name(from_user)
                data_dir = str(getattr(config, "data_dir", "") or "").strip()
                if data_dir:
                    try:
                        await asyncio.to_thread(
                            UnknownAccountsStore(data_dir).record,
                            "telegram",
                            user_id,
                            display_name,
                        )
                    except Exception:
                        log.exception("Could not record unknown Telegram account %s", user_id)
                log.debug("Dropping Telegram message from unlinked account %s in owner-only mode", user_id)
                return
        elif self._allowlist and user_id not in self._allowlist:
            log.debug("User %s not in allowlist, ignoring", user_id)
            return

        if "text" in msg:
            text: str = msg["text"]
            if text.startswith("/"):
                await self._handle_command(text, user_id, chat_id, chat_type=chat_type)
                return
            # Regular message — process with typing indicator
            await self._process_message(user_id, chat_id, text)
            return

        # A caption is never a command, and neither is what somebody says. Research takes text alone.
        media = None if config.research_mode else _media_of(msg)
        if media is not None:
            await self._process_message(user_id, chat_id, msg.get("caption") or "", media=media)

    # ------------------------------------------------------------------
    # Message processing with typing
    # ------------------------------------------------------------------

    async def _process_message(
        self, user_id: str, chat_id: int, text: str, *, media: _Media | None = None,
    ) -> None:
        typing_task = asyncio.create_task(self._typing_loop(chat_id))
        session_key = session_key_for(self._manager.config, "telegram", user_id, str(chat_id))
        try:
            given: dict[str, Any] = {}
            if media is not None and media.kind == "image":
                given["images"] = (await self._image(media),)
            elif media is not None:
                text = "\n\n".join(part for part in (text, await self._spoken(media)) if part)
                if len(text) > MAX_TRANSCRIPT_CHARS:
                    raise _MediaProblem(TRANSCRIPT_TOO_LONG)
            response = await self._manager.handle_message(
                "telegram", user_id, str(chat_id), text, **given,
            )
            # The typing sign stops before anything is sent, so it never shows after the reply.
            await self._stop_typing(typing_task)
            if response:
                await self._client.send_message(chat_id, response)
        except Exception as exc:
            await self._stop_typing(typing_task)
            diagnosis = diagnose_llm_error(exc, self._manager.config)
            empty_kind = empty_kind_for_error(exc, has_backend_diagnosis=diagnosis is not None)
            if isinstance(exc, _MediaProblem):
                message = media_notice(exc.kind)
            elif isinstance(exc, MultimodalNotSupportedError):
                message = media_notice(IMAGE_NOT_ACCEPTED)
            elif empty_kind == EMPTY_EXPRESSION_FAILURE:
                message = f"[status] {status_notice_for(EMPTY_EXPRESSION_FAILURE)}"
            elif diagnosis:
                record_llm_health(self._manager.config, diagnosis)
                message = f"[error] {diagnosis['message']} {diagnosis['action']}"
            elif empty_kind == EMPTY_BACKEND_FAILURE:
                message = f"[error] {status_notice_for(EMPTY_BACKEND_FAILURE)}"
            elif isinstance(exc, RuntimeError):
                message = f"[busy] {exc}"
            else:
                log.exception("Error processing Telegram message from %s", user_id)
                message = "[error] Something went wrong."
            await self._client.send_message(chat_id, message)
        finally:
            await self._stop_typing(typing_task)
            await schedule_session_thought(self._manager, session_key)

    async def _image(self, media: _Media) -> ImageAttachment:
        data, _ = await self._download(media)
        return ImageAttachment(media.media_type, base64.b64encode(data).decode("ascii"))

    async def _spoken(self, media: _Media) -> str:
        """What is said in a recording, by the speech-to-text server the owner has set up."""
        config = self._manager.config
        if not (config.stt_base_url and config.stt_model):
            raise _MediaProblem(SPEECH_NOT_SET_UP)
        data, path = await self._download(media)
        try:
            transcript = await transcribe_audio(
                data, filename=_recording_name(media.kind, path), content_type=media.media_type,
                base_url=config.stt_base_url, model=config.stt_model, api_key=config.stt_api_key,
                language=config.stt_language)
        except Exception as error:
            # Only its own kind of error is known to quote neither the key nor the address.
            log.warning("A voice message was not transcribed. %s",
                        error if isinstance(error, TranscriptionError) else type(error).__name__)
            raise _MediaProblem(TRANSCRIPTION_FAILED) from None
        if not transcript.strip():
            raise _MediaProblem(NO_SPEECH_FOUND)
        return transcript.strip()

    async def _download(self, media: _Media) -> tuple[bytes, str]:
        """The first of its files that is not too large, and its path."""
        for file in media.files:
            if (file.get("file_size") or 0) > media.max_bytes:
                continue
            try:
                data, path = await asyncio.wait_for(
                    self._client.download_file(file["file_id"], max_bytes=media.max_bytes), _DOWNLOAD_SECONDS)
            except TelegramFileTooLarge:
                continue
            except Exception as error:
                log.warning("A file was not downloaded from Telegram. %s: %s", type(error).__name__, error)
                raise _MediaProblem(DOWNLOAD_FAILED) from None
            if not data:
                raise _MediaProblem(DOWNLOAD_FAILED)
            return data, path
        raise _MediaProblem(FILE_TOO_LARGE)

    @staticmethod
    async def _stop_typing(typing_task: asyncio.Task) -> None:
        """Cancel the typing loop and wait until it has stopped; safe to call more than once."""
        if typing_task.done():
            return
        typing_task.cancel()
        try:
            await typing_task
        except asyncio.CancelledError:
            pass

    async def _typing_loop(self, chat_id: int) -> None:
        """Send typing indicators every 4 s until cancelled."""
        try:
            while True:
                await self._client.send_typing(chat_id)
                await asyncio.sleep(_TYPING_INTERVAL)
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    async def _handle_command(
        self, text: str, user_id: str, chat_id: int, *, chat_type: str = "",
    ) -> None:
        cmd = text.split()[0].lower().split("@")[0]  # strip @botname suffix
        is_owner_private = self._is_owner_private_chat(user_id, chat_id, chat_type)

        if cmd in _OWNER_COMMANDS:
            if not self._is_owner(user_id):
                await self._client.send_message(chat_id, "That command is only for the owner.")
                return
            if not is_owner_private:
                await self._client.send_message(
                    chat_id, "Owner commands are only available in a private chat.",
                )
                return

        if cmd in {"/help", "/commands"}:
            await self._cmd_help(chat_id, include_owner=is_owner_private)
        elif cmd == "/status":
            await self._cmd_status(user_id, chat_id)
        elif cmd in {"/mental", "/mood"}:
            await self._cmd_mental(user_id, chat_id)
        elif cmd == "/new":
            await self._cmd_new(user_id, chat_id)
        elif cmd == "/reset":
            await self._cmd_reset(user_id, chat_id)
        elif cmd == "/debug":
            await self._cmd_debug(user_id, chat_id)
        elif cmd == "/state":
            await self._cmd_state(user_id, chat_id)
        elif cmd == "/why":
            await self._cmd_why(user_id, chat_id)
        elif cmd == "/memory":
            await self._cmd_memory(user_id, chat_id)
        elif cmd == "/loops":
            await self._cmd_loops(user_id, chat_id)
        elif cmd == "/repair":
            await self._cmd_repair(user_id, chat_id)
        elif cmd == "/persona":
            await self._cmd_persona(text, user_id, chat_id)
        elif cmd == "/start":
            await self._client.send_message(
                chat_id,
                "Hello. Send me a message.\n\n" + _telegram_help_text(include_owner=is_owner_private),
            )
        else:
            await self._client.send_message(
                chat_id,
                f"Unknown command: {cmd}\n\n" + _telegram_help_text(include_owner=is_owner_private),
            )

    def _is_owner(self, user_id: str) -> bool:
        """The owner is the configured ``owner_chat_id``; with none configured, nobody is."""
        owner = str(getattr(self._manager.config, "owner_chat_id", "") or "").strip()
        return bool(owner) and user_id == owner

    def _is_owner_private_chat(
        self, user_id: str, chat_id: int, chat_type: str = "",
    ) -> bool:
        """True only when the configured owner writes in their own private chat."""
        if not self._is_owner(user_id):
            return False
        if chat_type and chat_type != "private":
            return False
        owner = str(getattr(self._manager.config, "owner_chat_id", "") or "").strip()
        return str(chat_id) == owner

    async def _cmd_help(self, chat_id: int, *, include_owner: bool = False) -> None:
        await self._client.send_message(chat_id, _telegram_help_text(include_owner=include_owner))

    async def _cmd_status(self, user_id: str, chat_id: int) -> None:
        session_key = session_key_for(self._manager.config, "telegram", user_id, str(chat_id))
        session = self._manager.active_sessions.get(session_key)
        if session is None:
            await self._client.send_message(chat_id, "No active session.")
            return

        engine = session.pipeline.engine
        lines = [f"Emotion: {engine.to_emotion_label()}"]
        lines += _mood_lines(engine.mood(), resting_valence(engine=engine))
        await self._client.send_message(chat_id, "\n".join(lines))

    async def _cmd_mental(self, user_id: str, chat_id: int) -> None:
        session = await self._manager.ensure_session(
            "telegram",
            user_id,
            str(chat_id),
        )
        engine = session.pipeline.engine
        snap, home = engine.mood(), resting_valence(engine=engine)
        label = engine.to_emotion_label()
        active_loops = engine.active_unresolved()
        stability = _mental_stability_score(snap, home=home)
        lines = [
            f"Mental state: {label}",
            f"Mental health: {_mental_health_label(stability)} ({stability}/100)",
        ]
        lines += _mood_lines(snap, home)
        lines.append(f"Open loops: {len(active_loops)}")

        last_debug = session.last_debug
        if last_debug is not None:
            lines.append(
                "Last self-check: "
                f"{'passed' if last_debug.self_check_passed else 'failed'}"
            )
            if last_debug.response_strategy:
                lines.append(f"Strategy: {last_debug.response_strategy}")
            if last_debug.tool_trace is not None:
                lines.append(f"Tool executions: {last_debug.tool_trace.loop_count}")

        await self._client.send_message(chat_id, "\n".join(lines))

    async def _cmd_reset(self, user_id: str, chat_id: int) -> None:
        from interface.routes_study import record_testing_action

        session_key = session_key_for(self._manager.config, "telegram", user_id, str(chat_id))
        session = self._manager.active_sessions.get(session_key)
        if session is None:
            await self._client.send_message(chat_id, "No active session to reset.")
            return

        await self._manager.evict_session(session_key)
        for path in (
            self._manager.config.session_history_path(session_key),
        ):
            _remove_file_if_exists(path)
            _remove_file_if_exists(path + ".tmp")
        if getattr(self._manager.config, "data_dir", ""):
            record_testing_action(
                self._manager.config,
                "session_reset",
                {"session_key": session_key, "surface": "telegram"},
                use_override=False,
            )
        await self._client.send_message(
            chat_id, "Session digested, state saved, session closed.",
        )

    async def _cmd_new(self, user_id: str, chat_id: int) -> None:
        """Close the current Telegram chat session and discard hot state."""
        from interface.routes_study import record_testing_action

        session_key = session_key_for(self._manager.config, "telegram", user_id, str(chat_id))
        rel_key, _resolved_uid = person_for(self._manager.config, "telegram", user_id)

        if session_key in self._manager.active_sessions:
            await self._manager.evict_session(session_key)

        removed = False
        for path in (
            self._manager.config.session_state_path(session_key),
            self._manager.config.session_history_path(session_key),
            self._manager.config.user_state_path(rel_key),
        ):
            removed = _remove_file_if_exists(path) or removed
            removed = _remove_file_if_exists(path + ".tmp") or removed

        await self._manager.ensure_session("telegram", user_id, str(chat_id))
        if getattr(self._manager.config, "data_dir", ""):
            record_testing_action(
                self._manager.config,
                "session_new",
                {"session_key": session_key, "surface": "telegram"},
                use_override=False,
            )

        message = "Started a new conversation. Relationship memory remains available."
        if not removed:
            message = "Started a new conversation."
        await self._client.send_message(chat_id, message)

    async def _cmd_debug(self, user_id: str, chat_id: int) -> None:
        session_key = session_key_for(self._manager.config, "telegram", user_id, str(chat_id))
        session = self._manager.active_sessions.get(session_key)
        if session is None:
            await self._client.send_message(
                chat_id,
                "Debug: no active session. Send a message first, or use /mental "
                "to create and inspect one.",
            )
            return

        last_debug = session.last_debug
        engine = session.pipeline.engine
        home = resting_valence(engine=engine)
        lines = [
            f"Debug session: {session_key}",
            f"Emotion: {engine.to_emotion_label()}",
            *([] if home is None else [f"Valence: {engine.mood()['valence']:.2f}{rests_at(home)}"]),
            f"Last turn: {'yes' if last_debug else 'none'}",
        ]
        if last_debug is not None:
            lines.append(
                "Self-check: "
                f"{'passed' if last_debug.self_check_passed else 'failed'}"
            )
            if last_debug.response_strategy:
                lines.append(f"Strategy: {last_debug.response_strategy}")
            if last_debug.tool_trace is not None:
                lines.append(f"Tool loops: {last_debug.tool_trace.loop_count}")
        await self._client.send_message(chat_id, "\n".join(lines))

    async def _cmd_state(self, user_id: str, chat_id: int) -> None:
        session = self._active_session(user_id, chat_id)
        if session is None:
            await self._client.send_message(chat_id, "No active session. Send a message first.")
            return

        last_debug = session.last_debug
        engine = session.pipeline.engine
        snap = engine.mood()
        places = {"valence": rests_at(resting_valence(engine=engine))}
        label = engine.to_emotion_label()
        strategy = getattr(last_debug, "response_strategy", "") if last_debug else ""
        open_loop_count = 0
        if last_debug is not None:
            view = build_relationship_view(last_debug)
            open_loop_count = len(view.get("open_loops", []))

        lines = [
            "OpenRook state:",
            f"emotion: {label}",
        ]
        if strategy:
            lines.append(f"strategy: {strategy}")
        lines.append(
            " · ".join(
                f"{mod} {snap[mod]:.2f}{places.get(mod, '')}"
                for mod in modulator_names("energy" in snap) if mod != "certainty"
            )
        )
        lines.append(f"open loops: {open_loop_count}")
        await self._client.send_message(chat_id, "\n".join(lines))

    async def _cmd_why(self, user_id: str, chat_id: int) -> None:
        session = self._active_session(user_id, chat_id)
        if session is None:
            await self._client.send_message(chat_id, "No active session. Send a message first.")
            return
        if session.last_debug is None:
            await self._client.send_message(chat_id, "No turn explanation is available yet.")
            return

        explanation = explain_turn(session.last_debug)
        lines = [
            "Why this response:",
            explanation.get("interpretation", ""),
            explanation.get("strategy", ""),
            explanation.get("memory", ""),
            explanation.get("life_history", ""),
            explanation.get("tools", ""),
        ]
        await self._client.send_message(chat_id, "\n".join(line for line in lines if line))

    async def _cmd_memory(self, user_id: str, chat_id: int) -> None:
        session = self._active_session(user_id, chat_id)
        if session is None:
            await self._client.send_message(chat_id, "No active session. Send a message first.")
            return
        if session.last_debug is None:
            await self._client.send_message(chat_id, "No turn memory summary is available yet.")
            return

        debug = session.last_debug
        view = build_relationship_view(debug)
        relationship = getattr(debug, "relationship_context", None)
        summary = getattr(relationship, "summary", "") if relationship else ""
        lines = ["What I remember right now:"]
        if summary:
            lines.append(f"relationship: {summary}")
        lines.append(f"open loops: {len(view.get('open_loops', []))}")
        lines.append(f"recent relationship events: {len(view.get('recent_relationship_events', []))}")
        memory_used = view.get("memory_used", {})
        lines.append(f"long-term memories used: {memory_used.get('long_term_count', 0)}")
        lines.append(f"semantic memories used: {memory_used.get('semantic_count', 0)}")
        await self._client.send_message(chat_id, "\n".join(lines))

    async def _cmd_loops(self, user_id: str, chat_id: int) -> None:
        session = self._active_session(user_id, chat_id)
        if session is None:
            await self._client.send_message(chat_id, "No active session. Send a message first.")
            return
        if session.last_debug is None:
            await self._client.send_message(chat_id, "No open-loop summary is available yet.")
            return

        loops = build_relationship_view(session.last_debug).get("open_loops", [])
        if not loops:
            await self._client.send_message(chat_id, "No active relationship loops.")
            return
        lines = ["Active loops:"]
        for loop in loops[:5]:
            topic = loop.get("topic") or loop.get("loop_kind") or "relationship"
            description = loop.get("description") or ""
            intensity = float(loop.get("intensity") or 0.0)
            status = loop.get("status") or "open"
            lines.append(f"- {topic}: {description} ({status}, intensity {intensity:.2f})")
        await self._client.send_message(chat_id, "\n".join(lines))

    async def _cmd_repair(self, user_id: str, chat_id: int) -> None:
        session = self._active_session(user_id, chat_id)
        if session is None:
            await self._client.send_message(chat_id, "No active session. Send a message first.")
            return
        if session.last_debug is None:
            await self._client.send_message(chat_id, "No repair context is available yet.")
            return

        view = build_relationship_view(session.last_debug)
        events = view.get("recent_relationship_events", [])
        loops = view.get("open_loops", [])
        latest: dict[str, dict] = {}
        for event in events:
            kind = event.get("event_kind", "")
            if kind in {"rupture", "repair", "commitment", "recurring_tension"} and kind not in latest:
                latest[kind] = event

        lines = ["Repair context:"]
        for kind in ("rupture", "repair", "recurring_tension", "commitment"):
            event = latest.get(kind)
            if event:
                topic = event.get("topic") or "relationship"
                lines.append(f"{kind.replace('_', ' ')}: {topic}")
        lines.append(f"open loops remain: {len(loops)}")
        await self._client.send_message(chat_id, "\n".join(lines))

    async def _cmd_persona(self, text: str, user_id: str, chat_id: int) -> None:
        session = self._active_session(user_id, chat_id)
        if session is None:
            await self._client.send_message(chat_id, "No active session. Send a message first.")
            return

        parts = text.split(maxsplit=1)
        section = parts[1].strip().lower() if len(parts) > 1 else "summary"
        if section not in {"summary", "emotions", "emotion", "perception", "life", "skills", "tools", "memory", "all"}:
            section = "summary"
        session_key = session_key_for(self._manager.config, "telegram", user_id, str(chat_id))
        view = build_persona_view(session=session, session_key=session_key)

        if section in {"emotions", "emotion"}:
            message = _format_persona_emotions(view)
        elif section == "perception":
            message = _format_persona_perception(view)
        elif section == "life":
            message = _format_persona_life(view)
        elif section in {"skills", "tools"}:
            message = _format_persona_skills_tools(view)
        elif section == "memory":
            message = _format_persona_memory(view)
        elif section == "all":
            message = "\n\n".join([
                _format_persona_summary(view),
                _format_persona_perception(view),
                _format_persona_life(view),
                _format_persona_memory(view),
                _format_persona_skills_tools(view),
            ])
        else:
            message = _format_persona_summary(view)
        await self._client.send_message(chat_id, message)

    def _active_session(self, user_id: str, chat_id: int):
        session_key = session_key_for(self._manager.config, "telegram", user_id, str(chat_id))
        return self._manager.active_sessions.get(session_key)


def _telegram_display_name(from_user: dict) -> str:
    """Best-effort plain display label from a Telegram ``from`` user object."""
    first = str(from_user.get("first_name") or "").strip()
    last = str(from_user.get("last_name") or "").strip()
    username = str(from_user.get("username") or "").strip()
    full = " ".join(part for part in (first, last) if part)
    if full and username:
        return f"{full} (@{username})"
    if full:
        return full
    if username:
        return f"@{username}"
    return ""


# What went on inside the character is for the owner, not for whoever is chatting.
_OWNER_COMMANDS = frozenset({"/debug", "/state", "/why", "/status", "/mental", "/mood", "/persona", "/memory",
                             "/loops", "/repair", "/new", "/reset"})


def _mood_lines(mood: dict[str, float], home: float | None) -> list[str]:
    """The mood as bars, with where it rests after the valence."""
    return [f"  {name:11s} {_bar(mood[name])} {mood[name]:.2f}" + (rests_at(home) if name == "valence" else "")
            for name in modulator_names("energy" in mood)]


def _telegram_help_text(*, include_owner: bool = False) -> str:
    lines = [
        "Commands:",
        "/help - show this command list",
    ]
    if include_owner:
        lines.extend([
            "/status - owner only: show active emotional modulators",
            "/mental or /mood - owner only: create/inspect current mental state",
            "/new - owner only: start a fresh hot conversation",
            "/reset - owner only: digest, save, and close the active session",
            "/debug - owner only: show last-turn debug summary",
            "/state - owner only: show compact cognitive state",
            "/why - owner only: explain the last response",
            "/memory - owner only: summarize current-turn memory context",
            "/loops - owner only: list active relationship loops",
            "/repair - owner only: show recent rupture/repair context",
            "/persona - owner only: unified persona state; add emotions, perception, life, memory, skills, or all",
        ])
    return "\n".join(lines)


def _format_persona_summary(view: dict) -> str:
    emotions = view.get("emotions", {}) or {}
    relationship = view.get("relationship", {}) or {}
    perception = view.get("perception", {}) or {}
    life = view.get("life", {}) or {}
    skills_tools = view.get("skills_tools", {}) or {}
    drivers = ", ".join((emotions.get("drivers") or [])[:3]) or "balanced state"
    lines = [
        "Persona:",
        f"emotion: {emotions.get('simple_label') or emotions.get('primary') or 'neutral'}"
        f" ({emotions.get('primary') or 'neutral'})",
        f"drivers: {drivers}",
        f"strategy: {relationship.get('strategy') or 'none'}",
        f"perception: {perception.get('summary') or 'No perception recorded.'}",
        f"open loops: {relationship.get('open_loop_count', 0)}",
        f"life pressures: {len(life.get('active_pressures') or {})}",
        f"skills/tools: {skills_tools.get('enabled_skill_count', 0)} skill(s), "
        f"{skills_tools.get('tools_used', 0)} tool(s) used",
    ]
    return "\n".join(lines)


def _format_persona_emotions(view: dict) -> str:
    emotions = view.get("emotions", {}) or {}
    mods = emotions.get("modulators", {}) or {}
    secondary = ", ".join(emotions.get("secondary") or []) or "none"
    lines = [
        "Persona emotions:",
        f"primary: {emotions.get('primary') or 'neutral'}",
        f"simple: {emotions.get('simple_label') or 'neutral'}",
        f"secondary: {secondary}",
        f"intensity: {float(emotions.get('intensity') or 0.0):.2f}",
        f"confidence: {float(emotions.get('confidence') or 0.0):.2f}",
        "drivers: " + (", ".join(emotions.get("drivers") or []) or "balanced state"),
    ]
    for name in modulator_names("energy" in mods):
        item = mods.get(name, {}) or {}
        lines.append(
            f"{name}: {float(item.get('value') or 0.0):.2f}"
            f" ({item.get('level') or 'medium'})" + rests_at(item.get("rests_at"))
        )
    return "\n".join(lines)


def _format_persona_perception(view: dict) -> str:
    perception = view.get("perception", {}) or {}
    lines = [
        "Persona perception:",
        perception.get("summary") or "No perception recorded.",
        f"target: {perception.get('target') or 'none'}",
        f"social move: {perception.get('social_move') or 'none'}",
        f"intent: {perception.get('intent') or 'none'}",
        f"vulnerability: {float(perception.get('vulnerability') or 0.0):.2f}",
        f"action need: {float(perception.get('action_need') or 0.0):.2f}",
    ]
    return "\n".join(lines)


def _format_persona_life(view: dict) -> str:
    life = view.get("life", {}) or {}
    pressures = life.get("active_pressures") or {}
    effects = life.get("effects") or {}
    pressure_text = ", ".join(
        f"{key.replace('_pressure', '')} {float(value):+.2f}"
        for key, value in pressures.items()
    ) or "none"
    effect_text = ", ".join(str(key) for key in effects.keys()) or "none"
    lines = [
        "Persona life:",
        f"context available: {'yes' if life.get('context_available') else 'no'}",
        f"beliefs: {life.get('belief_count', 0)}",
        f"drives: {life.get('drive_count', 0)}",
        f"recent evolution: {life.get('recent_evolution_count', 0)}",
        f"active pressures: {pressure_text}",
        f"bounded effects: {effect_text}",
    ]
    return "\n".join(lines)


def _format_persona_memory(view: dict) -> str:
    memory = view.get("memory", {}) or {}
    lines = [
        "Persona memory:",
        f"relationship used: {'yes' if memory.get('relationship_context_used') else 'no'}",
        f"open loops: {memory.get('open_loop_count', 0)}",
        f"recent relationship events: {memory.get('recent_event_count', 0)}",
        f"long-term memories: {memory.get('long_term_count', 0)}",
        f"semantic memories: {memory.get('semantic_count', 0)}",
    ]
    for summary in (memory.get("long_term_summaries") or [])[:2]:
        if summary:
            lines.append(f"long-term: {summary}")
    for summary in (memory.get("semantic_summaries") or [])[:2]:
        if summary:
            lines.append(f"semantic: {summary}")
    return "\n".join(lines)


def _format_persona_skills_tools(view: dict) -> str:
    skills_tools = view.get("skills_tools", {}) or {}
    skills = skills_tools.get("enabled_skills") or []
    tool_names = skills_tools.get("tool_names") or []
    lines = [
        "Persona skills/tools:",
        f"enabled skills: {skills_tools.get('enabled_skill_count', 0)}",
        f"tools considered: {skills_tools.get('tools_considered', 0)}",
        f"tools used: {skills_tools.get('tools_used', 0)}",
        skills_tools.get("summary") or "No tools were considered.",
    ]
    for skill in skills[:3]:
        name = skill.get("name") or skill.get("id") or "skill"
        lines.append(f"skill: {name}")
    if tool_names:
        lines.append("used: " + ", ".join(tool_names[:5]))
    return "\n".join(lines)


def _remove_file_if_exists(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        log.warning("Could not remove Telegram session state file: %s", path)
        return False
