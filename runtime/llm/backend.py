"""LLM backends for the runtime."""

from __future__ import annotations

from config.environment import project_env

import os
import json
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Sequence

import requests

from core.abortable_http import make_abortable, post_with_deadline
from core.provider_client import FastChatCompletionsClient
from core.inference import output_token_limit, request_timeout, sampling_parameters
from core.inference_errors import MultimodalNotSupportedError
from core.llm_content import reply_text
from core.dual_process.generator import LLMBackend
from core.reasoning_effort import ReasoningControls, ResearchReasoningControls
from core.types import ImageAttachment
from runtime.security import validate_http_url


class OpenAICompatibleLLMBackend:
    """Sync OpenAI-compatible chat-completions backend.

    Intended for local/self-hosted runtimes and hosted providers that speak
    the standard ``/chat/completions`` API and do not rely on MiniMax-
    specific request fields such as ``thinking``.

    ``reasoning_effort`` says how much the model may think before it answers
    (``core.reasoning_effort.ReasoningControls``). A backend of a research run
    (``research_mode``) does not follow it and keeps the requests it always made.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 600.0,
        reasoning_effort: str = "lowest",
        research_mode: bool = False,
    ) -> None:
        if not base_url:
            raise ValueError("OpenAI-compatible backend requires llm_base_url")
        if not model.strip():
            raise ValueError("OpenAI-compatible backend requires llm_model")
        safe_base_url = validate_http_url(
            base_url,
            allow_loopback=True,
            allow_private_env="OPENROOK_ALLOW_PRIVATE_LLM_URLS",
        )
        self._base_url = safe_base_url.rstrip("/").removesuffix("/chat/completions")
        self._model = model.strip()
        self._timeout = timeout
        self._max_output_tokens = 2048
        self._research_mode = research_mode
        self._research_single_attempt = False
        self._reasoning = (
            ResearchReasoningControls(self._model) if research_mode
            else ReasoningControls(reasoning_effort, self._model)
        )
        # Requests left to send without structured output after the server
        # explicitly rejected it. It is offered again afterwards.
        self._structured_output_pause = 0
        self.last_response_metadata: dict[str, Any] = {}
        self._headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._session = self._new_session()
        self._last_request_at: float | None = None

    def set_output_token_limit(self, output_tokens: int) -> None:
        if type(output_tokens) is not int or not 1 <= output_tokens <= 8192:
            raise ValueError("Invalid output token limit")
        self._max_output_tokens = output_tokens

    def set_research_limits(self, *, output_tokens: int, timeout: float) -> None:
        if type(output_tokens) is not int or not 1 <= output_tokens <= 8192 or not 0 < timeout <= 120:
            raise ValueError("Invalid bounded generation settings")
        self._max_output_tokens = output_tokens
        self._timeout = timeout
        self._research_single_attempt = True

    def disable_transport_retries(self) -> None:
        self._research_single_attempt = True

    def accepts_images(self) -> bool:
        """A research run keeps the requests it always made. Otherwise the server says so itself."""
        return not (self._research_mode or self._research_single_attempt)

    def _new_session(self) -> requests.Session:
        session = make_abortable(requests.Session())
        session.headers.update(self._headers)
        return session

    def _reset_session(self) -> None:
        self._session.close()
        self._session = self._new_session()

    def _abandon_session(self) -> None:
        """Drop the pool after a deadline or a broken-off request, so its connection is never reused."""
        session, self._session = self._session, self._new_session()
        session.close()

    def _post(
        self, url: str, payload: dict[str, Any], attempts: list[dict[str, Any]]
    ) -> requests.Response:
        while True:
            started = time.monotonic()
            session = self._session
            limit = self._timeout if self._research_single_attempt else request_timeout(self._timeout)
            extra = {"allow_redirects": False} if self._research_single_attempt else {}
            try:
                # ``timeout`` alone is per-socket-read; the deadline bounds the whole call.
                response = post_with_deadline(
                    session, url, limit, on_expire=self._abandon_session, json=payload, timeout=limit, **extra)
            except requests.RequestException as error:
                attempts.append(
                    {
                        "error_type": type(error).__name__,
                        "duration_ms": (time.monotonic() - started) * 1000,
                    }
                )
                if (
                    self._research_single_attempt
                    or isinstance(error, requests.Timeout)
                    or not isinstance(error, requests.ConnectionError)
                    or sum("error_type" in attempt for attempt in attempts) > 1
                ):
                    raise
                self._reset_session()
            else:
                attempts.append(
                    {
                        "status_code": response.status_code,
                        "duration_ms": (time.monotonic() - started) * 1000,
                    }
                )
                if self._research_single_attempt and 300 <= response.status_code < 400:
                    raise RuntimeError("Bounded model requests do not follow redirects")
                return response
            finally:
                self._last_request_at = time.monotonic()

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        response_schema: dict[str, Any] | None = None,
        images: Sequence[ImageAttachment] = (),
    ) -> str:
        idle_reset = (
            self._last_request_at is not None and time.monotonic() - self._last_request_at > 60
        )
        if idle_reset:
            self._reset_session()
        attempts: list[dict[str, Any]] = []
        self.last_response_metadata = {
            "transport_attempts": attempts,
            "idle_session_reset": idle_reset,
        }
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _with_images(user_message, images)},
            ],
            "max_tokens": output_token_limit(self._max_output_tokens),
            **({} if self._research_single_attempt else self._reasoning.offered()),
            **sampling_parameters(),
        }
        if response_schema is not None and self._structured_output_pause and not self._research_single_attempt:
            # The server recently said it cannot do this. Ask in plain JSON for now.
            self._structured_output_pause -= 1
            self.last_response_metadata["structured_output_paused"] = True
        elif response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "openrook_output", "schema": response_schema, "strict": True},
            }
            self.last_response_metadata["structured_output_requested"] = True
        response = self._post(url, payload, attempts)
        # Servers implement different subsets of these documented controls. Give up
        # only what was rejected; remember the capability for later calls. The first
        # call has room for the output format, the template switch and every thinking
        # level to be rejected one after the other.
        for _ in range(6):
            if self._research_single_attempt or response.status_code not in _REJECTED_REQUEST:
                break
            if _rejected_response_format(response, payload):
                # Only the server's own refusal of this parameter counts; a
                # timeout or server error says nothing about support for it.
                retry = {field: value for field, value in payload.items() if field != "response_format"}
                self._structured_output_pause = STRUCTURED_OUTPUT_RETRY_AFTER
                self.last_response_metadata["structured_output_rejected"] = True
            elif (images and not self._reasoning.names_control(payload, response.text)
                  and _refused_images(response, self._model)):
                raise MultimodalNotSupportedError(response.status_code)
            else:
                retry = self._reasoning.after_rejection(payload, response.text)
            if retry is None:
                break
            payload = retry
            response = self._post(url, payload, attempts)
        if images and _refused_images(response, self._model):
            raise MultimodalNotSupportedError(response.status_code)
        response.raise_for_status()
        if not self._research_single_attempt:
            self._reasoning.remember(payload)
        data: dict[str, Any] = response.json()
        self.last_response_metadata.update(
            {key: data.get(key) for key in ("model", "usage", "id", "created")}
        )
        choice = data["choices"][0]
        # How the answer ended. "length" means the server stopped at the output
        # limit, so the text is incomplete however well-formed it looks.
        self.last_response_metadata.update(finish_facts(choice, data.get("usage"), payload.get("max_tokens")))
        return reply_text(choice["message"])

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._session.close()


def finish_facts(choice: Any, usage: Any, max_tokens: Any = None) -> dict[str, Any]:
    """The finish reason, completion-token count and output limit of one chat completion."""
    facts: dict[str, Any] = {}
    finish = choice.get("finish_reason") if isinstance(choice, dict) else None
    if isinstance(finish, str) and finish:
        facts["finish_reason"] = finish
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if type(tokens) is int:
        facts["completion_tokens"] = tokens
    if type(max_tokens) is int:
        facts["max_tokens"] = max_tokens
    return facts


class CodexCLIBackend:
    """LLM backend that delegates generation to ``codex exec``.

    The Codex CLI is agentic, so this wrapper runs it in read-only,
    ephemeral mode and captures only the final message. By default each
    call uses a temporary working directory so normal chat turns do not give
    Codex a project workspace to edit or inspect. Operators can opt into a
    stable read-only workdir with ``OPENROOK_CODEX_WORKDIR``.
    """

    def __init__(
        self,
        *,
        model: str = "",
        timeout: float | None = None,
        executable: str | None = None,
        workdir: str | None = None,
    ) -> None:
        self._executable = executable or project_env("CODEX_BIN", "codex")
        if not shutil.which(self._executable):
            raise ValueError("Codex backend requires the codex CLI on PATH")
        self._model = (model or "").strip()
        self._timeout = _codex_timeout(timeout)
        self._workdir = (workdir or project_env("CODEX_WORKDIR", "")).strip()
        if self._workdir and not os.path.isdir(self._workdir):
            raise ValueError(f"OPENROOK_CODEX_WORKDIR does not exist: {self._workdir}")

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        # Codex CLI does not take an inline JSON schema here; ignore it and let
        # the caller's ordinary response parser handle the output.
        del response_schema
        with tempfile.TemporaryDirectory(prefix="openrook-codex-") as tmpdir:
            workdir = self._workdir or tmpdir
            output_path = os.path.join(tmpdir, "last_message.txt")
            cmd = [
                self._executable,
                "exec",
                "--sandbox",
                "read-only",
                "--ephemeral",
                "--skip-git-repo-check",
                "--ignore-rules",
                "--color",
                "never",
                "--output-last-message",
                output_path,
                "-C",
                workdir,
            ]
            if self._model:
                cmd.extend(["--model", self._model])
            cmd.append("-")
            try:
                result = subprocess.run(
                    cmd,
                    input=_codex_prompt(system_prompt, user_message),
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=request_timeout(self._timeout),
                    cwd=workdir,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Codex backend timed out after {self._timeout:.0f}s") from exc
            if result.returncode != 0:
                detail = _trim_error(result.stderr or result.stdout)
                raise RuntimeError(f"Codex backend failed with exit code {result.returncode}: {detail}")
            content = ""
            try:
                with open(output_path, encoding="utf-8") as handle:
                    content = handle.read()
            except FileNotFoundError:
                content = result.stdout
            content = content.strip()
            if not content:
                raise RuntimeError("Codex backend returned an empty response")
            return content


def codex_cli_available(executable: str | None = None) -> bool:
    """Return whether the configured Codex CLI executable is available."""
    return shutil.which(executable or project_env("CODEX_BIN", "codex")) is not None


def list_codex_models(
    executable: str | None = None,
    timeout: float | None = None,
) -> list[dict[str, Any]]:
    """Return the safe Codex model catalog for UI selection."""
    exe = executable or project_env("CODEX_BIN", "codex")
    if not shutil.which(exe):
        raise ValueError("Codex backend requires the codex CLI on PATH")
    catalog_timeout = timeout if timeout is not None else 20.0
    try:
        result = subprocess.run(
            [exe, "debug", "models"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=catalog_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Codex model catalog timed out after {catalog_timeout:.0f}s") from exc

    if result.returncode == 0:
        return _normalize_codex_model_catalog(result.stdout)

    cached = _read_codex_models_cache()
    if cached:
        return _normalize_codex_model_catalog(cached)
    detail = _trim_error(result.stderr or result.stdout)
    raise RuntimeError(f"Codex model catalog failed with exit code {result.returncode}: {detail}")


def _codex_timeout(timeout: float | None) -> float:
    if timeout is not None:
        return timeout
    raw = project_env("CODEX_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return 300.0
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 300.0


def _read_codex_models_cache() -> str:
    cache_path = project_env("CODEX_MODELS_CACHE", "").strip()
    path = cache_path or os.path.expanduser("~/.codex/models_cache.json")
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ""


def _normalize_codex_model_catalog(raw: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError("Codex model catalog returned invalid JSON") from exc
    models = data.get("models", []) if isinstance(data, dict) else []
    if not isinstance(models, list):
        raise RuntimeError("Codex model catalog did not contain a models list")

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in models:
        if not isinstance(item, dict):
            continue
        slug = str(item.get("slug") or "").strip()
        if not slug or slug in seen:
            continue
        visibility = str(item.get("visibility") or "list").strip()
        if visibility and visibility != "list":
            continue
        seen.add(slug)
        normalized.append({
            "slug": slug,
            "display_name": _codex_catalog_text(item.get("display_name")) or slug,
            "description": _codex_catalog_text(item.get("description")),
            "default_reasoning_level": _codex_catalog_text(item.get("default_reasoning_level")),
            "supported_reasoning_levels": _codex_reasoning_levels(item.get("supported_reasoning_levels")),
        })
    return normalized


def _codex_catalog_text(value: Any) -> str:
    return str(value or "").strip()


def _codex_reasoning_levels(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    levels: list[str] = []
    for item in value:
        if isinstance(item, dict):
            effort = _codex_catalog_text(item.get("effort"))
        else:
            effort = _codex_catalog_text(item)
        if effort:
            levels.append(effort)
    return levels


def _codex_prompt(system_prompt: str, user_message: str) -> str:
    return (
        "You are acting as OpenRook's response-generation backend.\n"
        "Return only the assistant response that should be shown to the user.\n"
        "Do not edit files, do not run commands, and do not mention this backend wrapper.\n\n"
        "OpenRook system prompt:\n"
        "<system_prompt>\n"
        f"{system_prompt}\n"
        "</system_prompt>\n\n"
        "User message:\n"
        "<user_message>\n"
        f"{user_message}\n"
        "</user_message>\n"
    )


def _trim_error(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _with_images(text: str, images: Sequence[ImageAttachment]) -> str | list[dict[str, Any]]:
    """The content of a user message: the text as it is, or the text followed by each image."""
    if not images:
        return text
    return [
        {"type": "text", "text": text},
        *({"type": "image_url", "image_url": {"url": f"data:{image.media_type};base64,{image.data_b64}"}}
          for image in images),
    ]


STRUCTURED_OUTPUT_RETRY_AFTER = 20
# Status codes with which a server rejects a request parameter.
_REJECTED_REQUEST = (400, 422)
# Others with which servers refuse an image. An outage has them too, and then the error page of a proxy
# may hold any word, so they count only with an answer in JSON.
_REFUSED_IN_JSON = (404, 415, 500, 501)
# How a server's error names the images of a request: in words, or by where the user message's content stands.
_IMAGE_PART = re.compile(r"image|multi[-_ ]?modal|(?<![a-z])vision(?![a-z])|messages\W*1\W*content")


def _rejected_response_format(response: requests.Response, payload: dict) -> bool:
    """The server's explicit refusal of structured output, named in its own error."""
    if response.status_code not in _REJECTED_REQUEST or "response_format" not in payload:
        return False
    text = response.text.lower()
    return "response_format" in text or "json_schema" in text


def _refused_images(response: requests.Response, model: str) -> bool:
    """Whether the server refused a request that has images because of them, by its status and its own error."""
    if response.status_code == 413:
        return True   # only the images make a request that large
    if response.status_code in _REFUSED_IN_JSON:
        try:
            json.loads(response.text)
        except ValueError:
            return False
    elif response.status_code not in _REJECTED_REQUEST:
        return False
    text = response.text.lower()
    # The model's own name may hold such a word. A gateway's error may give it without the vendor.
    for name in filter(None, (model.lower(), model.lower().rsplit("/", 1)[-1])):
        text = text.replace(name, "model")
    return _IMAGE_PART.search(text) is not None


def create_llm_backend(config=None) -> LLMBackend:
    """Create an LLM backend based on runtime config and environment.

    OpenRook requires a real LLM backend to operate. There is no mock or
    fallback path — when intelligence is required, the configured model is
    called. The factory raises ``ValueError`` if no usable backend can be
    constructed from the provided config.

    Backend selection (``config.llm_backend``):
        "provider"           → generic hosted-provider / gateway backend
        "openai_compatible"  → local/self-hosted compatible backend
        "codex"              → local Codex CLI backend
        "minimax"            → legacy MiniMax-specific backend using llm_api_key
        "auto"               → openai_compatible if base_url + model configured;
                               raises otherwise
    """
    backend_type = "auto"
    generic_key = os.environ.get("LLM_API_KEY", "")
    base_url = ""
    model = ""
    timeout = getattr(config, "llm_request_timeout_seconds", 600.0)
    reasoning_effort = getattr(config, "llm_reasoning_effort", "lowest")
    research_mode = getattr(config, "research_mode", False)

    if config is not None:
        backend_type = getattr(config, "llm_backend", "auto")
        base_url = getattr(config, "llm_base_url", "")
        model = getattr(config, "llm_model", "")
        configured_generic_key = getattr(config, "llm_api_key", "")
        generic_key = configured_generic_key or generic_key

    effective_key = generic_key

    if backend_type == "mock":
        raise ValueError(
            "llm_backend='mock' is no longer supported. OpenRook requires a real "
            "LLM backend (provider, openai_compatible, codex, or minimax). "
            "Configure llm_backend in runtime_config.yaml."
        )

    if backend_type == "codex":
        return CodexCLIBackend(model=model, timeout=timeout)

    if backend_type in {"provider", "openai_compatible"}:
        return OpenAICompatibleLLMBackend(
            base_url=base_url,
            model=model,
            api_key=effective_key,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            research_mode=research_mode,
        )

    if backend_type == "minimax":
        return FastChatCompletionsClient(
            api_key=effective_key or None,
            base_url=base_url or "https://api.minimax.io/v1",
            model=model,
            timeout=timeout,
        )

    if backend_type == "auto":
        if base_url and model:
            return OpenAICompatibleLLMBackend(
                base_url=base_url,
                model=model,
                api_key=effective_key,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
                research_mode=research_mode,
            )
        raise ValueError(
            "llm_backend='auto' requires llm_base_url and llm_model to be "
            "configured. Set them in runtime_config.yaml or specify an "
            "explicit backend (provider, openai_compatible, codex, minimax)."
        )

    raise ValueError(
        f"Unknown llm_backend value: {backend_type!r}. "
        "Valid options: provider, openai_compatible, codex, minimax, auto."
    )
