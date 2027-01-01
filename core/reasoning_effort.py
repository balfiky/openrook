"""How much the model may think: what a client asks for, and what its server takes of it.

Two request fields say it, ``reasoning_effort`` and the chat template's ``enable_thinking``, and
servers take different subsets of them. Replies (``runtime/llm/backend.py``) and tool selection
(``openrook_tools/native_orchestrator.py``) reach the server through different clients, so each
holds controls of its own and finds out for itself what is accepted.
"""

from __future__ import annotations

import re
from typing import Any

from runtime.config import normalize_reasoning_effort

_SWITCH, _LEVEL = "chat_template_kwargs", "reasoning_effort"
# The names an error message may give them.
_NAMES = {_SWITCH: (_SWITCH, "enable_thinking"), _LEVEL: (_LEVEL,)}
# An error that says some field is unknown without naming it: "extra inputs are not permitted",
# "unrecognized request arguments". An unknown model or an unknown error is another matter.
_UNKNOWN_FIELD = re.compile(
    r"\b(?:extra|unknown|unrecognized|forbidden)[\s_]+"
    r"(?:request|field|input|param|parameter|argument|property|properties)s?\b"
)


class ReasoningControls:
    """The thinking controls of one client, for one of ``runtime.config.VALID_REASONING_EFFORTS``.

    ``lowest`` offers none, minimal and low in turn and stays with the first level the server
    accepts. Any other level is sent as it is, or left out where the server rejects it.
    ``default`` sends nothing.
    """

    def __init__(self, effort: str, model: str) -> None:
        effort = normalize_reasoning_effort(effort)
        self._model = model.strip().lower()
        self._switch_off = effort in ("lowest", "none")
        # The levels left to offer, the one to send first. Once one is accepted it is the only one.
        self._levels: tuple[str, ...] = {
            "lowest": ("none", "minimal", "low"),
            "default": (),
        }.get(effort, (effort,))
        self.unsupported: set[str] = set()
        self._accepted: set[str] = set()

    def offered(self) -> dict[str, Any]:
        """The controls to start a call with: what is configured, less what this server never took."""
        controls: dict[str, Any] = {}
        if self._switch_off:
            controls[_SWITCH] = {"enable_thinking": False}
        if self._levels:
            controls[_LEVEL] = self._levels[0]
        return {field: value for field, value in controls.items() if field not in self.unsupported}

    def after_rejection(self, request: dict[str, Any], error: str) -> dict[str, Any] | None:
        """What to send next when the server rejected ``request`` with ``error`` (status 400 or 422).

        Only the control the error is about is given up, and a level gives way to the next one, if
        any is left. ``None`` when the error is about something else: asking again would not help.
        """
        rejected = self._rejected(request, error.lower())
        if not rejected:
            return None
        if _LEVEL in rejected:
            level, levels = request[_LEVEL], self._levels
            # A call running at the same time may already have settled on another level.
            left = levels[levels.index(level) + 1:] if level in levels else levels
            if left:
                request = {**request, _LEVEL: left[0]}
                rejected = rejected - {_LEVEL}
        return {field: value for field, value in request.items() if field not in rejected}

    def remember(self, accepted: dict[str, Any]) -> None:
        """Let later calls start with the controls of a request the server accepted.

        A control that was accepted once is kept: rejected later, it is left out of that call
        alone. Nothing is learned from a call that fails, so an error that only reads like a
        rejection does not leave the model thinking at its server's default for good.
        """
        sent = _NAMES.keys() & accepted.keys()
        self.unsupported |= self.offered().keys() - sent - self._accepted
        self.unsupported -= sent
        self._accepted |= sent
        if accepted.get(_LEVEL) in self._levels:
            self._levels = (accepted[_LEVEL],)

    def names_control(self, request: dict[str, Any], error: str) -> bool:
        """Whether an error gives the name of a control that ``request`` has."""
        return bool(self._named(request, error.lower()))

    def _named(self, request: dict[str, Any], text: str) -> set[str]:
        return {field for field in _NAMES if field in request and any(name in text for name in _NAMES[field])}

    def _rejected(self, request: dict[str, Any], text: str) -> set[str]:
        """The controls of ``request`` that an error is about."""
        named = self._named(request, text)
        if named:
            return named
        sent = [field for field in _NAMES if field in request]
        # Some servers only describe the control ("invalid reasoning value", "does not support
        # thinking") or say that a field is unknown. Give up the likelier one; if the server
        # still objects, the other one is next. The model's own name may hold such a word too.
        if self._model:
            text = text.replace(self._model, "model")
        if "reasoning" in text:
            return set(sent[-1:])
        if "thinking" in text or _UNKNOWN_FIELD.search(text):
            return set(sent[:1])
        return set()


class ResearchReasoningControls(ReasoningControls):
    """The controls of a research run, which keeps the requests it always made.

    It follows no setting: thinking is switched off, and a rejected control is left out from then
    on, whether or not the call succeeds. An error that names neither control but says that
    something is unknown costs both; any other one is not asked again.
    """

    def __init__(self, model: str) -> None:
        super().__init__("none", model)

    def after_rejection(self, request: dict[str, Any], error: str) -> dict[str, Any] | None:
        text = error.lower()
        sent = _NAMES.keys() & request.keys()
        rejected = {field for field in sent if field in text}
        if not rejected and any(word in text for word in ("extra", "unknown", "unrecognized", "forbidden")):
            rejected = sent
        if not rejected:
            return None
        self.unsupported |= rejected
        return {field: value for field, value in request.items() if field not in rejected}

    def remember(self, accepted: dict[str, Any]) -> None:
        """Nothing is left to learn: a rejection counted at once."""
