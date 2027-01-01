"""Interface-layer status notices for empty replies, independent of any character.

Notice text lives here (and in the web chat frontend) — never in the pipeline —
so it stays the same for every character and can be translated later.
"""

from __future__ import annotations

from pipeline.types import (
    EMPTY_BACKEND_FAILURE,
    EMPTY_CHOSEN_SILENCE,
    EMPTY_EXPRESSION_FAILURE,
    EmptyReplyError,
)

# Plain status text clearly from the app, never in any character's voice.
# Chosen silence displays nothing (no message, no notice, no error).
EMPTY_REPLY_NOTICES: dict[str, str] = {
    EMPTY_CHOSEN_SILENCE: "",
    EMPTY_EXPRESSION_FAILURE: "No reply could be sent for this turn.",
    EMPTY_BACKEND_FAILURE: "The language model backend could not be reached.",
}

# Plain interface notice for an unlinked browser when Owner only is enabled.
# Identical for every character, never in the character's voice.
NOT_LINKED_KIND = "not_linked"
NOT_LINKED_NOTICE = (
    "This browser is not linked to the owner. "
    "Open Settings, enter the owner key, and choose Link this browser under Who it talks to."
)


# Why a photo or a spoken message led to no turn, or to one without a reply.
SPEECH_NOT_SET_UP = "speech_not_set_up"
FILE_TOO_LARGE = "file_too_large"
DOWNLOAD_FAILED = "download_failed"
TRANSCRIPTION_FAILED = "transcription_failed"
NO_SPEECH_FOUND = "no_speech_found"
TRANSCRIPT_TOO_LONG = "transcript_too_long"
IMAGE_NOT_ACCEPTED = "image_not_accepted"
MEDIA_NOTICES: dict[str, str] = {
    SPEECH_NOT_SET_UP: "[status] Voice messages need speech-to-text, which is not set up. "
                       "The owner can add it in Settings > Channels.",
    FILE_TOO_LARGE: "[status] This file is too large to process.",
    DOWNLOAD_FAILED: "[error] The file could not be downloaded from Telegram.",
    TRANSCRIPTION_FAILED: "[error] The voice message could not be transcribed.",
    NO_SPEECH_FOUND: "[status] No speech was found in the voice message.",
    TRANSCRIPT_TOO_LONG: "[status] This voice message is too long to process.",
    # Servers word "takes no images" and "cannot read this one" alike.
    IMAGE_NOT_ACCEPTED: "[status] The configured language model does not accept this image, "
                        "so there is no reply to this message.",
}


def media_notice(kind: str) -> str:
    """Plain interface-layer notice for a photo or a spoken message that could not be taken in."""
    return MEDIA_NOTICES[kind]


def not_linked_notice() -> str:
    """Plain interface-layer notice shown when Owner only is on for an unlinked browser."""
    return NOT_LINKED_NOTICE


def empty_kind_for_error(exc: Exception, *, has_backend_diagnosis: bool = False) -> str:
    """Return the empty-reply machine kind for ``exc``, or '' for unrelated errors."""
    kind = getattr(exc, "empty_kind", "")
    if kind in (EMPTY_EXPRESSION_FAILURE, EMPTY_BACKEND_FAILURE):
        return kind
    if isinstance(exc, EmptyReplyError):
        return exc.empty_kind
    if has_backend_diagnosis:
        return EMPTY_BACKEND_FAILURE
    return ""


def status_notice_for(empty_kind: str, detail: str = "") -> str:
    """Plain interface-layer status notice for ``empty_kind``."""
    if empty_kind == EMPTY_CHOSEN_SILENCE:
        return ""
    base = EMPTY_REPLY_NOTICES.get(empty_kind, "")
    if empty_kind == EMPTY_BACKEND_FAILURE and detail:
        return detail
    return base or detail
