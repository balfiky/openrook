"""Per-turn inference accounting and bounded optional calls, without unwrapping backends."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import inspect
import logging
import threading
import time
from weakref import WeakKeyDictionary

from core.inference_errors import MultimodalNotSupportedError
from core.llm_content import strip_reasoning

log = logging.getLogger(__name__)
_calls = ContextVar("inference_calls", default=None)
_research = ContextVar("research_inference", default=False)
_phase = ContextVar("inference_phase", default=None)
_active_phase = ContextVar("active_inference_phase", default=None)
_timeout = ContextVar("optional_inference_timeout", default=None)
_limit = ContextVar("turn_inference_limit", default=None)
_reserved_calls = ContextVar("reserved_expression_calls", default=0)
_primary_tool_calls = ContextVar("primary_tool_calls", default=0)
_expression_sampling = ContextVar("expression_sampling", default=None)
_required_expression = ContextVar("required_expression", default=False)
_delivery_recovery = ContextVar("delivery_recovery", default=False)
_delivery_recovery_used = ContextVar("delivery_recovery_used", default=False)
_output_tokens = ContextVar("call_output_tokens", default=None)
# A caller's own gate on every model call made inside it, whatever kind of call it is: the life
# loop's hourly cap. The gate is called before each request and raises when none is left.
_call_gate = ContextVar("model_call_gate", default=None)
# What tells the model calls made inside to give way to a person's message; None for work that runs
# to its end (:func:`preemptible`).
_preemption = ContextVar("inference_preemption", default=None)
OPTIONAL_TIMEOUT_SECONDS = 8.0
AUXILIARY_TIMEOUT_THRESHOLD = 2
AUXILIARY_COOLDOWN_SECONDS = 30.0
# Reading the message is required work with its own allowance: one call, and
# one retry when the answer is unusable. It is accounted in the same telemetry
# and is not charged against the calls that fund expression, rewrites and tools.
READING_CALLS = 2
# The reading has its own output limit, apart from expression's. A model that
# reasons before it answers spends that reasoning out of the same limit, so the
# default leaves room for both; a cut-off first answer is asked again with more.
READING_OUTPUT_TOKENS = 4096
READING_OUTPUT_TOKENS_RANGE = (256, 32768)
# Reviewing a draft against the frozen decision is required work too, with its
# own allowance for the whole turn. It is sized by what a turn can produce: six
# generations at most, each of which can leave one excision remainder, so twelve
# candidates each get their one review. One more review is kept back for the
# single confirmation a turn may ask for before it ends without a reply
# (``pipeline/delivery.py::DeliveryGate.confirm``); no candidate's review can use
# it up. A second call for the same draft, after an unusable answer, comes out
# of a separate, smaller allowance, so retries can never use up a later draft's
# review. Like the reading, reviews are accounted in the same telemetry and are
# not charged against the calls that fund expression, rewrites and tools.
#
# All review calls of a turn share one wall-clock budget, the request timeout
# in force, and stop for the turn after one of them timed out or could not
# reach the model: a slow or absent reviewer costs a turn one timeout, not one
# per candidate.
REVIEW_CONFIRMATIONS = 1
# A fixed-limit finding is not cleared by one disagreeing confirmation: when the
# first review reports a fixed limit and the confirmation does not, one third
# independent review decides (two of three). It has its own place here, kept
# apart from candidate reviews and the confirmation.
REVIEW_TIEBREAKERS = 1
REVIEW_CALLS = 12 + REVIEW_CONFIRMATIONS + REVIEW_TIEBREAKERS
REVIEW_RETRIES = 4
REVIEW_ATTEMPTS = 2
# A review is a short object. A cut-off answer is asked again with twice the room.
REVIEW_OUTPUT_TOKENS = 2048
REVIEW_OUTPUT_TOKENS_MAX = 8192
# The private thought (``core/thought.py``) has its own allowance, outside the five base
# calls, so it can never take a call from the reply: one call, and a second only for an answer
# that was cut off, which gets twice the room. It is not required work: it runs under the
# auxiliary deadline and cooldown, and a turn goes on without it. Like the reading it has its
# own output limit, roomy enough for a model that reasons before it answers (reasoning counts
# toward the limit), and ``llm_thought_max_output_tokens`` overrides it.
THOUGHT_CALLS = 2
THOUGHT_OUTPUT_TOKENS = 4096
# Post-reply lie capture (``core/lie_memory.py``) has its own optional allowance,
# outside the five base calls, running after the reply is returned so it never
# delays the person: one call, plus one retry with twice the room only if cut off.
LIE_CAPTURE_CALLS = 2
LIE_CAPTURE_OUTPUT_TOKENS = 2048
# Proposing a concrete tool step of the character's own during a conversation
# (``core/self_intent.py::propose_conversation_action``) is optional work with
# its own allowance, outside the five base calls so it can never take a call
# from the reply: at most one call per turn, run only when structured state
# gives a reason to, under the auxiliary deadline and cooldown. When the
# allowance is spent, the turn budget is gone, the phase is cooling down, or
# the model cannot be reached, the turn proceeds without an action proposal.
ACTION_PROPOSAL_CALLS = 1
ACTION_PROPOSAL_OUTPUT_TOKENS = 1024
# Finish reasons with which a server says it stopped at the output limit.
_STOPPED_AT_LIMIT = frozenset({"length", "max_tokens"})


@dataclass(frozen=True)
class _AuxiliaryPolicy:
    request_seconds: float | None = None
    timeout_seconds: float | None = None
    cooldown_seconds: float = AUXILIARY_COOLDOWN_SECONDS
    reading_output_tokens: int | None = None
    thought_output_tokens: int | None = None


_auxiliary_policy = ContextVar("auxiliary_inference_policy", default=_AuxiliaryPolicy())


class OptionalInferenceCooldown(TimeoutError):
    """An unhealthy optional phase uses its existing deterministic fallback."""


@dataclass
class _AuxiliaryHealth:
    timeouts: int = 0
    retry_after: float = 0.0
    latency_seconds: float = 0.0


_auxiliary_health: WeakKeyDictionary = WeakKeyDictionary()


def _health_for(backend, phase: str) -> _AuxiliaryHealth | None:
    if backend is None:
        return None
    try:
        phases = _auxiliary_health.setdefault(backend, {})
    except TypeError:
        # Unhashable backend adapters can still own their health without a
        # global reference extending their lifetime.
        phases = getattr(backend, "_optional_inference_health", None)
        if phases is None:
            phases = {}
            try:
                backend._optional_inference_health = phases
            except (AttributeError, TypeError):
                return None
    return phases.setdefault(phase, _AuxiliaryHealth())


@contextmanager
def inference_turn(calls, *, research=False, max_calls=None, request_timeout_seconds=None,
                   auxiliary_timeout_seconds=None, auxiliary_cooldown_seconds=AUXILIARY_COOLDOWN_SECONDS,
                   reading_output_tokens=None, thought_output_tokens=None):
    call_token = _calls.set(calls)
    research_token = _research.set(research)
    limit_token = _limit.set(max_calls)
    recovery_token = _delivery_recovery_used.set(False)
    policy_token = _auxiliary_policy.set(_AuxiliaryPolicy(
        request_timeout_seconds, auxiliary_timeout_seconds, auxiliary_cooldown_seconds,
        reading_output_tokens if valid_reading_output_tokens(reading_output_tokens) else None,
        thought_output_tokens if valid_reading_output_tokens(thought_output_tokens) else None))
    try:
        yield
    finally:
        _auxiliary_policy.reset(policy_token)
        _limit.reset(limit_token)
        _delivery_recovery_used.reset(recovery_token)
        _research.reset(research_token)
        _calls.reset(call_token)


class WorkStopped(Exception):
    """Work somebody stopped. It did not fail: what it was working on stays as it was, and no attempt is counted.

    Whatever handles the failure of a model call lets this pass, up to whoever stopped the work.
    """


class CallCapReached(WorkStopped):
    """A caller's cap on model calls is used up; no request was made.

    It is its own condition: not a timeout (nothing waited on a model) and not a
    backend failure (no backend was asked). Work stopped by it is stopped, not failed.
    """


class InferencePreempted(WorkStopped):
    """Background work gave way to a person's message; it is taken up again at the next quiet moment.

    Its request was broken off, or its next one was not made. It is its own condition: not a
    timeout, not a backend failure, and no call of the work's allowance is spent on it.
    """


class Preemption:
    """How background work is told to give way: :meth:`request` stops the model calls made inside :func:`preemptible`.

    No further call is made. A request in flight is broken off where its transport can do that
    (``abort`` of :func:`call_with_deadline`); any other finishes, and its answer is used.
    ``request`` waits for nothing, so an event loop can call it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._aborts: list = []
        self.requested = False

    def request(self) -> None:
        with self._lock:
            self.requested = True
            aborts, self._aborts = self._aborts, []
        for abort in aborts:
            try:
                abort()
            except Exception:
                log.debug("Breaking off a request failed", exc_info=True)

    def check(self) -> None:
        if self.requested:
            raise InferencePreempted("Background work gave way to a message")

    @contextmanager
    def breaking_off(self, abort):
        """``abort`` is what breaks off the request made in the block, should this be requested meanwhile."""
        with self._lock:
            self.check()
            self._aborts.append(abort)
        try:
            yield
        finally:
            with self._lock:
                if abort in self._aborts:
                    self._aborts.remove(abort)


@contextmanager
def preemptible(preemption: Preemption | None):
    """The model calls made inside give way when ``preemption`` is requested; without one they run to their end."""
    token = _preemption.set(preemption)
    try:
        yield
    finally:
        _preemption.reset(token)


@contextmanager
def call_gate(gate):
    """Hold every model call made inside to ``gate``: called before each request, it raises to refuse it.

    Every refusal is counted (:func:`call_cap_refusals`), so work that swallowed the
    exception somewhere below can still be told it was stopped by the cap.
    """
    token = _call_gate.set((gate, {"refused": 0}))
    try:
        yield
    finally:
        _call_gate.reset(token)


def call_cap_refusals() -> int:
    """How many requests the caller's gate has refused so far inside the current :func:`call_gate`."""
    held = _call_gate.get()
    return held[1]["refused"] if held is not None else 0


def remaining_calls() -> int:
    limit = _limit.get()
    spent = sum(not (item.get("primary_tool", False) or item.get("reading", False) or item.get("review", False)
                     or item.get("thought", False) or item.get("lie_capture", False)
                     or item.get("action_proposal", False) or item.get("preempted", False))
                for item in _calls.get() or [])
    return max(0, limit - spent - _reserved_calls.get()) if limit is not None else 1000000


def monotonic() -> float:
    """The clock every inference deadline in a turn is measured on."""
    return time.monotonic()


def primary_deadline(backend) -> float | None:
    """The request timeout in force for required calls, when one is known."""
    seconds = _auxiliary_policy.get().request_seconds
    if seconds is None:
        inner = backend
        initialize = getattr(backend, "initialize", None)
        if callable(initialize):
            try:
                inner = initialize()
            except Exception:
                return None
        seconds = getattr(inner, "_timeout", None)
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0:
        return None
    return float(seconds)


def valid_reading_output_tokens(value) -> bool:
    low, high = READING_OUTPUT_TOKENS_RANGE
    return type(value) is int and low <= value <= high


def reading_output_tokens(*, after_cut_off: bool = False) -> int:
    """The output limit of a reading call: the configured one, else the default.

    After an answer that was cut off the next attempt gets twice as much, up
    to the ceiling, so asking again can succeed where the first could not.
    """
    limit = _auxiliary_policy.get().reading_output_tokens or READING_OUTPUT_TOKENS
    return min(READING_OUTPUT_TOKENS_RANGE[1], 2 * limit) if after_cut_off else limit


def thought_output_tokens(*, after_cut_off: bool = False) -> int:
    """The output limit of a thought call: the configured one, else the default; twice as much after a cut-off answer.

    It has the reading's range (``READING_OUTPUT_TOKENS_RANGE``).
    """
    limit = _auxiliary_policy.get().thought_output_tokens or THOUGHT_OUTPUT_TOKENS
    return min(READING_OUTPUT_TOKENS_RANGE[1], 2 * limit) if after_cut_off else limit


def lie_capture_output_tokens(*, after_cut_off: bool = False) -> int:
    """The output limit of a post-reply lie-capture call; twice as much after a cut-off answer."""
    return min(REVIEW_OUTPUT_TOKENS_MAX, 2 * LIE_CAPTURE_OUTPUT_TOKENS) if after_cut_off else LIE_CAPTURE_OUTPUT_TOKENS


def action_proposal_output_tokens() -> int:
    """The output limit of an in-conversation self-action proposal call."""
    return ACTION_PROPOSAL_OUTPUT_TOKENS


def response_facts(backend) -> dict:
    """How the backend's last answer ended, when the backend says.

    ``finish_reason`` and ``completion_tokens`` are reported as the server gave
    them; ``truncated`` is true when the server stopped at the output limit. A
    backend that reports nothing yields an empty mapping.
    """
    try:
        metadata = getattr(backend, "last_response_metadata", None)
    except Exception:
        return {}
    if not isinstance(metadata, dict):
        return {}
    facts = {}
    finish = metadata.get("finish_reason")
    if isinstance(finish, str) and finish:
        facts["finish_reason"] = finish
        facts["truncated"] = finish.strip().lower() in _STOPPED_AT_LIMIT
    usage = metadata.get("usage")
    tokens = metadata.get("completion_tokens", usage.get("completion_tokens") if isinstance(usage, dict) else None)
    if type(tokens) is int and tokens >= 0:
        facts["completion_tokens"] = tokens
    return facts


def token_usage(backend) -> dict:
    """The tokens the backend's last call took, when the backend says.

    ``prompt_tokens`` is the whole input, ``cached_tokens`` the part of it the server took from its prompt
    cache, ``reasoning_tokens`` what the model spent on thinking before the answer. Each is given as the
    server counted it; one it does not report, or reports as anything but a count, is left out.
    :func:`response_facts` has the completion tokens.
    """
    try:
        metadata = getattr(backend, "last_response_metadata", None)
    except Exception:
        return {}
    usage = metadata.get("usage") if isinstance(metadata, dict) else None
    if not isinstance(usage, dict):
        return {}
    prompt, completion = usage.get("prompt_tokens_details"), usage.get("completion_tokens_details")
    cached = prompt.get("cached_tokens") if isinstance(prompt, dict) else None
    counts = dict(
        prompt_tokens=usage.get("prompt_tokens"),
        cached_tokens=cached if _is_count(cached) else usage.get("prompt_cache_hit_tokens"),
        reasoning_tokens=completion.get("reasoning_tokens") if isinstance(completion, dict) else None,
    )
    return {name: tokens for name, tokens in counts.items() if _is_count(tokens)}


def _is_count(value) -> bool:
    return type(value) is int and value >= 0


def remaining_reading_calls() -> int:
    if _limit.get() is None:
        return READING_CALLS
    return max(0, READING_CALLS - sum(bool(item.get("reading")) for item in _calls.get() or []))


def remaining_thought_calls() -> int:
    if _limit.get() is None:
        return THOUGHT_CALLS
    return max(0, THOUGHT_CALLS - sum(bool(item.get("thought")) for item in _calls.get() or []))


def remaining_lie_capture_calls() -> int:
    if _limit.get() is None:
        return LIE_CAPTURE_CALLS
    return max(0, LIE_CAPTURE_CALLS - sum(bool(item.get("lie_capture")) for item in _calls.get() or []))


def remaining_action_proposal_calls() -> int:
    limit = _limit.get()
    if limit is None:
        return ACTION_PROPOSAL_CALLS
    if limit <= 0:
        return 0
    return max(0, ACTION_PROPOSAL_CALLS - sum(bool(item.get("action_proposal")) for item in _calls.get() or []))


def remaining_review_calls(*, retry: bool = False, confirmation: bool = False, tiebreaker: bool = False) -> int:
    """How many reviews this turn may still start.

    With ``retry``: how many second calls for a draft already asked about.
    With ``confirmation``: whether the turn's one confirmation is still to be
    had. With ``tiebreaker``: whether the turn's one fixed-limit deciding call
    is still to be had. Otherwise: how many candidates can still get their
    review, leaving both reserved calls alone.
    """
    if retry:
        allowance = REVIEW_RETRIES
    elif tiebreaker:
        allowance = REVIEW_TIEBREAKERS
    elif confirmation:
        allowance = REVIEW_CONFIRMATIONS
    else:
        allowance = REVIEW_CALLS - REVIEW_CONFIRMATIONS - REVIEW_TIEBREAKERS
    if _limit.get() is None:
        return allowance
    if retry:
        spent = sum(bool(item.get("review")) and bool(item.get("review_retry"))
                    for item in _calls.get() or [])
    elif tiebreaker:
        spent = sum(bool(item.get("review")) and not item.get("review_retry")
                    and bool(item.get("review_tiebreaker")) for item in _calls.get() or [])
    elif confirmation:
        spent = sum(bool(item.get("review")) and not item.get("review_retry")
                    and bool(item.get("review_confirmation")) for item in _calls.get() or [])
    else:
        spent = sum(bool(item.get("review")) and not item.get("review_retry")
                    and not item.get("review_confirmation") and not item.get("review_tiebreaker")
                    for item in _calls.get() or [])
    return max(0, allowance - spent)


def review_time_left(backend) -> float | None:
    """What is left of the turn's review time, in seconds; None when no request timeout is known.

    Every review call of a turn draws on one budget: the request timeout in
    force. What earlier review calls of the turn took is taken off it, whether
    they answered or failed.
    """
    budget = primary_deadline(backend)
    if budget is None:
        return None
    spent = sum(item.get("duration_ms", 0.0) for item in _calls.get() or [] if item.get("review"))
    return budget - spent / 1000


def review_closed() -> bool:
    """Whether a review call of this turn timed out or could not reach the model.

    After that no further review call is made in the turn: the next would wait
    on the same endpoint for as long again.
    """
    return any(item.get("review") and item.get("transport_failure") for item in _calls.get() or [])


def review_output_tokens(*, after_cut_off: bool = False) -> int:
    """The output limit of a review call; twice as much after a cut-off answer."""
    return min(REVIEW_OUTPUT_TOKENS_MAX, 2 * REVIEW_OUTPUT_TOKENS) if after_cut_off else REVIEW_OUTPUT_TOKENS


def _declares(backend, name: str, parameter: str) -> bool:
    """What a backend answers under ``name``, or else whether its ``generate`` takes ``parameter``."""
    declared = getattr(backend, name, None)
    if callable(declared):
        try:
            return bool(declared())
        except Exception:
            return False
    if isinstance(declared, bool):
        return declared
    try:
        return parameter in inspect.signature(backend.generate).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def accepts_response_schema(backend) -> bool:
    """Whether a backend declares structured output. A wrapper answers for what it wraps."""
    return _declares(backend, "accepts_response_schema", "response_schema")


def accepts_images(backend) -> bool:
    """Whether a backend can be given a person's images.

    A wrapper may hand on the answer of what it wraps and still have a ``generate`` of its own that
    cannot carry them there, so that is looked at as well.
    """
    try:
        parameters = inspect.signature(backend.generate).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    carries = "images" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
    return carries and _declares(backend, "accepts_images", "images")


def call_telemetry() -> list[dict]:
    """A snapshot for durable turn evidence before the outer call returns."""
    return [dict(item) for item in _calls.get() or []]


# The calls that produce what a granted task needs before it can run: the
# selection of its tool call, or the text of a file it asked to have written.
GRANTED_TASK_PHASES = ("tool_selection", "artifact_draft")


@contextmanager
def primary_tool_inference():
    """One protected call for this granted task, independent of optional work.

    The call is the task's tool selection or, for a task that asked for text
    to be written to a file, the draft of that text; a task makes one or the
    other. At most eight atomic grants exist. Additional selections still
    share the ordinary turn budget; every actual call remains in the same
    telemetry.
    """
    token = _primary_tool_calls.set(1)
    try:
        yield
    finally:
        _primary_tool_calls.reset(token)


def tool_selection_available() -> bool:
    return bool(_primary_tool_calls.get() or remaining_calls())


@contextmanager
def reserve_expression_calls(count: int = 3):
    """Protect expression, one rewrite and one fresh attempt if review rules a draft out."""
    token = _reserved_calls.set(count)
    try:
        yield
    finally:
        _reserved_calls.reset(token)


def request_timeout(default: float) -> float:
    limit = _timeout.get()
    return min(default, limit) if limit is not None else default


def call_with_deadline(call, seconds: float, *, on_expire=None, timeout_error=TimeoutError, abort=None):
    """Run a blocking transport call with a hard wall-clock limit.

    Library read timeouts reset on every received byte, so a peer that trickles
    data (or a proxy that keeps the socket alive) can hold a request open
    indefinitely. The call runs on a daemon worker; if it has not finished when
    the monotonic deadline passes, ``on_expire`` closes the transport and
    ``timeout_error`` is raised. The worker's late result is discarded.

    ``abort`` breaks the request itself off, from another thread. It is used where the call belongs
    to work that gives way (:func:`preemptible`): the request ends then, and
    :class:`InferencePreempted` is raised at once, unless the answer had already come.
    """
    outcome: dict = {}
    done = threading.Event()
    preemption = _preemption.get() if abort is not None else None

    def run() -> None:
        try:
            outcome["value"] = call()
        except BaseException as error:  # re-raised on the caller's thread
            outcome["error"] = error
        finally:
            done.set()

    def give_way() -> None:
        try:
            abort()
        finally:
            done.set()

    with nullcontext() if preemption is None else preemption.breaking_off(give_way):
        threading.Thread(target=run, name="llm-call", daemon=True).start()
        finished = done.wait(seconds)
    gave_way = preemption is not None and preemption.requested and "value" not in outcome
    if gave_way or not finished:
        if on_expire is not None:
            try:
                on_expire()
            except Exception:
                log.debug("transport cleanup after deadline failed", exc_info=True)
        if gave_way:
            raise InferencePreempted("The request was broken off for a message")
        raise timeout_error(f"LLM request exceeded its {seconds:g}s wall-clock deadline")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def is_timeout(error: BaseException) -> bool:
    """Whether a failed model call ran out of time, by exception class alone."""
    return any("timeout" in type(cause).__name__.lower()
               for cause in (error, error.__cause__) if cause is not None)


def is_transport_failure(error: BaseException) -> bool:
    """Whether a failed model call never got an answer: it timed out or the connection failed.

    By exception class alone, as with :func:`is_timeout`. A server that
    answered with an error did answer; asking it again in another form can work.
    """
    return is_timeout(error) or any(
        isinstance(cause, ConnectionError) or "connect" in type(cause).__name__.lower()
        for cause in (error, error.__cause__) if cause is not None)


def reviewing_expression() -> bool:
    """Request-scoped transport controls also work through lazy backend wrappers."""
    return _active_phase.get() == "expression_review"


def active_phase() -> str:
    """The purpose of the model call now being made (``appraisal``, ``generation`` ...); empty outside one."""
    return _active_phase.get() or ""


def requested_output_tokens() -> int | None:
    """The output limit this call asked for itself, if it asked for one."""
    return _output_tokens.get()


def output_token_limit(default: int) -> int:
    requested = _output_tokens.get()
    if requested is not None:
        return requested  # a call that asked for its own limit, such as the reading or the review
    if reviewing_expression():
        return min(default, 512)
    return default


def _optional_timeout(backend, latency: _AuxiliaryHealth | None, *, before_reply: bool = False) -> float:
    policy = _auxiliary_policy.get()
    primary = policy.request_seconds or getattr(backend, "_timeout", OPTIONAL_TIMEOUT_SECONDS)
    if policy.timeout_seconds is not None:
        return min(primary, policy.timeout_seconds)
    # A configured slow backend gets a useful first review deadline. Successful
    # generation then supplies measured latency, including across user turns.
    observed = latency.latency_seconds if latency else 0.0
    if before_reply:
        # Optional work the person waits for (the action proposal before the decision, Round H4)
        # gets no share of a long request timeout: at least OPTIONAL_TIMEOUT_SECONDS, and twice
        # what expression has been taking.
        return min(primary, max(OPTIONAL_TIMEOUT_SECONDS, 2 * observed))
    return min(primary, max(OPTIONAL_TIMEOUT_SECONDS, primary / 4, 2 * observed))


@contextmanager
def inference_phase(phase: str):
    token = _phase.set(phase)
    try:
        yield
    finally:
        _phase.reset(token)


@contextmanager
def expression_retry(seed: int, attempt: int, *, required: bool):
    """Vary fresh expression through backend wrappers, without changing choice."""
    sampling = _expression_sampling.set({
        "seed": (seed + attempt * 104729) % (2**31),
        "temperature": min(1.15, 0.65 + 0.15 * attempt),
    })
    mandatory = _required_expression.set(required)
    try:
        yield
    finally:
        _required_expression.reset(mandatory)
        _expression_sampling.reset(sampling)


def sampling_parameters() -> dict:
    """Transport controls apply only to the fresh expression call, never review."""
    return dict(_expression_sampling.get() or {}) if _active_phase.get() == "regeneration" else {}


@contextmanager
def final_expression_attempt():
    """One protected delivery attempt after bounded drafts excise to empty.

    It cannot fund the reading or tools; its review comes out of the review's
    own allowance. Research limits still apply at the backend, and telemetry
    records this extra call separately.
    """
    token = _delivery_recovery.set(True)
    try:
        yield
    finally:
        _delivery_recovery.reset(token)


@contextmanager
def model_call(phase: str, *, optional=False, backend=None, primary_tool=False, reading=False,
               review=False, review_retry=False, review_confirmation=False, review_tiebreaker=False,
               limit_seconds=None, output_tokens=None, thought=False, lie_capture=False,
               action_proposal=False):
    phase = _phase.get() or phase
    primary_tool = primary_tool and phase in GRANTED_TASK_PHASES and _primary_tool_calls.get() > 0
    if primary_tool:
        _primary_tool_calls.set(_primary_tool_calls.get() - 1)
        optional = False
    if reading:
        # Required: the primary deadline, no auxiliary cooldown, its own allowance.
        optional = False
        if not remaining_reading_calls():
            raise OptionalInferenceCooldown("Per-turn reading allowance exhausted")
    if review:
        # Required as well: the primary deadline, no auxiliary cooldown, its own allowance.
        optional = False
        if not remaining_review_calls(
            retry=review_retry, confirmation=review_confirmation, tiebreaker=review_tiebreaker,
        ):
            raise OptionalInferenceCooldown("Per-turn review allowance exhausted")
    if thought:
        # Never required: the auxiliary deadline and cooldown, and its own allowance of one.
        optional = True
        if not remaining_thought_calls():
            raise OptionalInferenceCooldown("Per-turn thought allowance exhausted")
    if lie_capture:
        # Never required: the auxiliary deadline and cooldown, and its own allowance.
        optional = True
        if not remaining_lie_capture_calls():
            raise OptionalInferenceCooldown("Per-turn lie capture allowance exhausted")
    if action_proposal:
        # Never required: the auxiliary deadline and cooldown, and its own allowance of one.
        optional = True
        if not remaining_action_proposal_calls():
            raise OptionalInferenceCooldown("Per-turn action proposal allowance exhausted")
    optional = optional or phase == "regeneration"
    if phase == "regeneration" and _required_expression.get():
        optional = False
    recovery = phase == "regeneration" and _delivery_recovery.get() and not _delivery_recovery_used.get()
    if recovery:
        _delivery_recovery_used.set(True)
        optional = False
    if (not primary_tool and not recovery and not reading and not review
            and not thought and not lie_capture and not action_proposal and remaining_calls() == 0):
        raise OptionalInferenceCooldown("Per-turn inference budget exhausted")
    health = _health_for(backend, phase) if optional and not _research.get() else None
    # Optional deadlines adapt to how long expression takes. The reading and the
    # review are different, required calls with their own inputs; their latency is kept apart.
    latency = _health_for(backend, "reading_latency" if reading else "review_latency" if review
                          else "generation_latency") if not _research.get() else None
    if health is not None and health.retry_after > time.monotonic():
        # No request was made: don't count or log each skipped attempt.
        raise OptionalInferenceCooldown("Optional inference is cooling down")
    deadline = (_optional_timeout(backend, latency, before_reply=action_proposal)
                if optional and not _research.get() else None)
    if limit_seconds is not None and not _research.get():
        # A caller's own wall-clock budget, such as what is left of the reading's.
        deadline = limit_seconds if deadline is None else min(deadline, limit_seconds)
    if _research.get():
        output_tokens = None  # a study's own bounded limits stand
    preemption = _preemption.get()
    if preemption is not None:
        preemption.check()   # gives way before the request is made
    held = _call_gate.get()
    if held is not None:
        try:
            held[0](phase)   # counts the request, or raises before it is made
        except CallCapReached:
            held[1]["refused"] += 1
            raise
    token = _timeout.set(deadline)
    tokens_token = _output_tokens.set(output_tokens)
    phase_token = _active_phase.set(phase)
    started = time.monotonic()
    status = "ok"
    timed_out = unreached = preempted = False
    try:
        yield
    except Exception as error:
        status = type(error).__name__
        preempted = isinstance(error, InferencePreempted)
        timed_out = is_timeout(error)
        unreached = is_transport_failure(error)
        raise
    finally:
        elapsed = (time.monotonic() - started) * 1000
        if latency is not None and status == "ok" and not optional:
            latency.latency_seconds = elapsed / 1000
        if health is not None:
            if timed_out:
                health.timeouts += 1
                if health.timeouts >= AUXILIARY_TIMEOUT_THRESHOLD:
                    cooldown = _auxiliary_policy.get().cooldown_seconds
                    health.retry_after = time.monotonic() + cooldown
                    log.warning("LLM auxiliary cooldown phase=%s cooldown_seconds=%.0f; retaining explicit review uncertainty",
                                phase, cooldown)
            elif status == "ok":
                health.timeouts = 0
                health.retry_after = 0.0
        item = {"phase": phase, "duration_ms": round(elapsed, 2), "status": status,
                "optional": optional}
        if phase == "regeneration" and _expression_sampling.get():
            item["sampling"] = dict(_expression_sampling.get())
        if primary_tool:
            item["primary_tool"] = True
        if reading:
            item["reading"] = True
        if thought:
            item["thought"] = True
        if lie_capture:
            item["lie_capture"] = True
        if action_proposal:
            item["action_proposal"] = True
        if review:
            item["review"] = True
            if review_retry:
                item["review_retry"] = True
            if review_confirmation:
                item["review_confirmation"] = True
            if review_tiebreaker:
                item["review_tiebreaker"] = True
            if unreached:
                item["transport_failure"] = True
        if recovery:
            item["delivery_recovery"] = True
        if preempted:
            item["preempted"] = True   # it gave way: no call of the allowance is spent on it
        if deadline is not None:
            item["timeout_seconds"] = deadline
        if output_tokens is not None:
            item["max_output_tokens"] = output_tokens
        if status == "ok" and backend is not None:
            # How the answer ended: an answer stopped at the output limit is incomplete.
            item.update(response_facts(backend))
            if not _research.get():
                item.update(token_usage(backend))
        calls = _calls.get()
        if calls is not None:
            calls.append(item)
        # Exception messages can contain URLs, headers, prompts, or credentials.
        # Log only the purpose, elapsed time, and exception class.
        purpose = "tool_loop" if phase == "tool_selection" else phase
        logger = log.info if status == "ok" or preempted else log.warning
        logger("LLM call purpose=%s phase=%s duration_ms=%.1f status=%s timeout=%s",
               purpose, phase, elapsed, status, timed_out)
        _timeout.reset(token)
        _output_tokens.reset(tokens_token)
        _active_phase.reset(phase_token)


def generate(backend, phase, system_prompt, user_message, *, optional=False, reading=False, review=False,
             review_retry=False, review_confirmation=False, review_tiebreaker=False, limit_seconds=None,
             output_tokens=None, primary_tool=False, thought=False, lie_capture=False, action_proposal=False,
             images=(), **kwargs):
    if images:
        # Never dropped in silence: the model would describe a picture it has not seen.
        if not accepts_images(backend):
            raise MultimodalNotSupportedError()
        kwargs["images"] = tuple(images)
    with model_call(phase, optional=optional, backend=backend, reading=reading, review=review,
                    review_retry=review_retry, review_confirmation=review_confirmation,
                    review_tiebreaker=review_tiebreaker,
                    limit_seconds=limit_seconds, output_tokens=output_tokens, primary_tool=primary_tool,
                    thought=thought, lie_capture=lie_capture, action_proposal=action_proposal):
        result = backend.generate(system_prompt, user_message, **kwargs)
        return strip_reasoning(result) if isinstance(result, str) else result
