"""Speech to text, by an OpenAI-compatible server the owner has set up (Settings > Channels).

A spoken message is transcribed here and goes on as an ordinary message. The recording is sent to that
server alone and is not kept.
"""

from __future__ import annotations

import asyncio

import httpx

from runtime.security import validate_http_url

_ROUTE = "/audio/transcriptions"


class TranscriptionError(RuntimeError):
    """There is no transcript, and this says why: a status code or a kind of failure.

    The key, the address and the server's own words are never in it.
    """


def transcription_url(base_url: str) -> str:
    """Where recordings go. The setting may be the server's base URL or already the whole address."""
    address = base_url.strip().rstrip("/")
    return address if address.endswith(_ROUTE) else address + _ROUTE


def check_speech_url(base_url: str) -> None:
    """Hold the configured URL to the rules for language model servers; ``ValueError`` when it breaks them.

    It can look up the host's addresses, which takes as long as the system's resolver does.
    """
    validate_http_url(transcription_url(base_url), allow_loopback=True,
                      allow_private_env="OPENROOK_ALLOW_PRIVATE_LLM_URLS")


async def transcribe_audio(audio_bytes: bytes, *, filename: str, content_type: str, base_url: str, model: str,
                           api_key: str = "", language: str = "", timeout: float = 60.0) -> str:
    """What is said in a recording.

    Servers tell the format by the ending of ``filename``. ``language`` is a hint; without one the server
    finds the language itself. ``timeout`` bounds the whole request, in seconds.
    """
    fields = {"model": model, **({"language": language} if language else {})}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        await asyncio.to_thread(check_speech_url, base_url)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await asyncio.wait_for(
                client.post(transcription_url(base_url), headers=headers, data=fields,
                            files={"file": (filename, audio_bytes, content_type)}, follow_redirects=False),
                timeout)
            problem = "" if response.is_success else f"answered with status {response.status_code}"
    except (asyncio.TimeoutError, httpx.TimeoutException):
        problem = "did not answer in time"
    except httpx.HTTPError as error:
        problem = f"could not be asked ({type(error).__name__})"
    except (ValueError, httpx.InvalidURL):
        problem = "could not be asked with these settings"
    # Raised here and not where it was caught: those errors can quote the key or the address.
    if problem:
        raise TranscriptionError(f"The speech-to-text server {problem}")
    transcript = _transcript(response)
    if transcript is None:
        raise TranscriptionError("The speech-to-text server answered without a transcript")
    return transcript


def _transcript(response: httpx.Response) -> str | None:
    """The transcript in an answer: ``{"text": …}``, or the whole of an answer that is plain text."""
    try:
        answer = response.json()
    except ValueError:
        answer = None
    if isinstance(answer, dict):
        text = answer.get("text")
        return text if isinstance(text, str) else None
    # A web page is what an address that is no such server answers with.
    return None if "html" in response.headers.get("content-type", "") else response.text
