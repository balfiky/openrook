"""Provider-neutral chat-completions clients.

The legacy provider URL is retained for compatibility. A model must always
be chosen explicitly by the caller.
"""

from __future__ import annotations

from typing import Any

from core.inference import (
    call_with_deadline, output_token_limit, request_timeout, requested_output_tokens, reviewing_expression,
    sampling_parameters,
)
from core.llm_content import reply_text

import os

import requests

from runtime.security import validate_http_url


class ChatCompletionsClient:
    """Sync chat-completions client conforming to the LLMBackend protocol.

    Uses a persistent requests.Session for HTTP connection reuse
    (keep-alive), avoiding repeated TCP + TLS handshakes to the API server.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.minimax.io/v1",
        model: str = "",
        thinking: bool = True,
        timeout: float = 600.0,
    ) -> None:
        if not model.strip():
            raise ValueError("Chat-completions backend requires llm_model; choose a model in Settings.")
        self._api_key = api_key or os.environ.get("LLM_API_KEY", "")
        safe_base_url = validate_http_url(
            base_url,
            allow_loopback=True,
            allow_private_env="OPENROOK_ALLOW_PRIVATE_LLM_URLS",
        )
        self._base_url = safe_base_url.rstrip("/").removesuffix("/chat/completions")
        self._model = model.strip()
        self._thinking = thinking
        self._timeout = timeout
        self.last_response_metadata: dict = {}
        self._session = self._new_session()

    def _abandon_session(self) -> None:
        session, self._session = self._session, self._new_session()
        session.close()

    def _new_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update({
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        })
        return session

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        """Send a chat completion request and return the response text."""
        # Hosted gateways on this client vary widely in json_schema support;
        # ignore response_schema here and let the caller's ordinary parser run.
        del response_schema
        self.last_response_metadata = {}
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            **sampling_parameters(),
        }

        # Disable thinking mode when not needed (faster responses)
        if not self._thinking or reviewing_expression():
            payload["thinking"] = {"type": "disabled"}
        if reviewing_expression():
            payload["max_tokens"] = output_token_limit(512)
        elif requested_output_tokens() is not None:
            # A call that asked for its own output limit, such as the reading.
            payload["max_tokens"] = requested_output_tokens()

        # Retry once on connection error (server closes idle keep-alive connections)
        def post():
            limit = request_timeout(self._timeout)
            session = self._session
            return call_with_deadline(
                lambda: session.post(url, json=payload, timeout=limit),
                limit,
                on_expire=self._abandon_session,
                timeout_error=requests.ReadTimeout,
            )

        try:
            resp = post()
        except requests.ConnectionError as error:
            if isinstance(error, requests.Timeout):
                raise
            resp = post()
        if resp.status_code != 200:
            import logging

            logging.getLogger(__name__).error(
                "LLM API error %s: %s", resp.status_code, resp.text[:500]
            )
        resp.raise_for_status()

        data = resp.json()
        choice = data["choices"][0]
        usage = data.get("usage")
        finish = choice.get("finish_reason")
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        # How the answer ended; "length" means it stopped at the output limit.
        self.last_response_metadata = {
            key: value for key, value in (
                ("usage", usage if isinstance(usage, dict) else None),
                ("finish_reason", finish if isinstance(finish, str) and finish else None),
                ("completion_tokens", tokens if type(tokens) is int else None),
                ("max_tokens", payload.get("max_tokens")),
            ) if value is not None}
        return reply_text(choice["message"])

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._session.close()


class FastChatCompletionsClient(ChatCompletionsClient):
    """Chat-completions client with thinking mode disabled."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.minimax.io/v1",
        model: str = "",
        timeout: float = 600.0,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, model=model, thinking=False, timeout=timeout)
