"""Post-session digestion.

After each conversation, analyze the emotional arc, extract patterns,
and write distilled memories to long-term storage. Raw short-term data
dies — only the residue survives.

This module defines the digestion pipeline. Uses the model (or an injected
summarizer) for summarization; when the model cannot be reached, nothing is
written and the episode stays pending in short-term memory to be digested later.
"""

from __future__ import annotations

import json
import socket
import ssl
import urllib.error
from core.clock import clock as time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from config.loader import get_config
from core.conversation_marks import image_note
from core.inference import OptionalInferenceCooldown, WorkStopped, is_transport_failure
from core.inference_errors import ResearchBudgetExceeded, ResearchStudyLimit
from core.types import EmotionalEvent, EventType, LongTermEntry
from core.memory.short_term import ShortTermMemory
from core.memory.long_term import LongTermMemory, PENDING_SESSION_ATTEMPTS
from core.memory.relationship import RelationshipMemory

if TYPE_CHECKING:
    from core.dual_process.generator import LLMBackend

# ---------------------------------------------------------------------------
# Config-driven spike threshold (matches emotional_engine)
#
# Read lazily — importing this module performs no config I/O. The
# historical module-level name ``SPIKE_INTENSITY_THRESHOLD`` keeps
# working via module ``__getattr__`` and always reflects the current
# ``get_config()`` singleton.
# ---------------------------------------------------------------------------


def _spike_threshold() -> float:
    return get_config().spike_threshold


def __getattr__(name: str):
    """Lazy module attributes for config-driven constants (PEP 562)."""
    if name == "SPIKE_INTENSITY_THRESHOLD":
        return _spike_threshold()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Digestion output
# ---------------------------------------------------------------------------

PENDING_MODEL_UNREACHABLE = "model_unreachable"
PENDING_UNUSABLE_ANSWER = "unusable_answer"


@dataclass
class DigestedSession:
    """Result of digesting a session's short-term memory."""
    summary: str = ""
    emotional_arc_label: str = ""  # e.g. "tense → resolved", "warm throughout"
    average_intensity: float = 0.0
    peak_intensity: float = 0.0
    valence_drift: float = 0.0
    trust_delta: float = 0.0
    topics: list[str] = field(default_factory=list)
    unresolved_flags: list[str] = field(default_factory=list)
    spike_events: list[EmotionalEvent] = field(default_factory=list)
    memories_written: int = 0
    energy_drain: float = 0.0
    pending: bool = False
    pending_reason: str = ""


def _exception_causes(error: BaseException, *, limit: int = 6):
    """Yield ``error`` and its explicit ``__cause__`` chain without cycling."""
    seen: set[int] = set()
    cur: BaseException | None = error
    for _ in range(limit):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__


def _is_model_unreachable(error: BaseException) -> bool:
    """Whether a failed model call never reached a model, by exception type alone.

    Uses only exception classes, ``core.inference`` structured outcomes and
    numeric HTTP status codes; never reads exception message text.
    """
    if isinstance(error, (OptionalInferenceCooldown, TimeoutError, ConnectionError)):
        return True
    if is_transport_failure(error):
        return True

    try:
        from requests import exceptions as req_exceptions
        req_transport: tuple[type[BaseException], ...] = (
            req_exceptions.Timeout,
            req_exceptions.ConnectionError,
            req_exceptions.ChunkedEncodingError,
        )
        req_http: tuple[type[BaseException], ...] = (req_exceptions.HTTPError,)
    except Exception:
        req_transport = ()
        req_http = ()

    try:
        import httpx
        httpx_transport: tuple[type[BaseException], ...] = (
            httpx.TimeoutException,
            httpx.TransportError,
        )
    except Exception:
        httpx_transport = ()

    for cause in _exception_causes(error):
        if isinstance(cause, (
            OptionalInferenceCooldown,
            TimeoutError,
            ConnectionError,
            socket.gaierror,
            ssl.SSLError,
            *req_transport,
            *httpx_transport,
        )):
            return True
        if isinstance(cause, urllib.error.URLError) and not isinstance(cause, urllib.error.HTTPError):
            return True
        if req_http and isinstance(cause, req_http):
            response = cause.response
            status = response.status_code if response is not None else None
            if status is None or status in (408, 429) or status >= 500:
                return True
    return False


# ---------------------------------------------------------------------------
# LLM summarizer type
# ---------------------------------------------------------------------------

# Signature: (emotional_arc, events) -> (summary, arc_label, topics, unresolved_flags)
LLMSummarizer = Callable[
    [list[dict[str, float]], list[EmotionalEvent]],
    tuple[str, str, list[str], list[str]],
]


def _llm_summarizer(
    llm_client: LLMBackend,
    arc: list[dict[str, float]],
    events: list[EmotionalEvent],
    conversation_history: list[dict[str, str]] | None = None,
    *,
    use_energy: bool = True,
) -> tuple[tuple[str, str, list[str], list[str]] | None, str]:
    """Use LLM for session summarization.

    Returns ``(summary_tuple, "")`` on success, or ``(None, pending_reason)``
    distinguishing ``PENDING_MODEL_UNREACHABLE`` (no model was reached) from
    ``PENDING_UNUSABLE_ANSWER`` (a model answered with unusable output). The arc
    it is given names the energy only with ``use_energy``.
    """
    template = get_config().digestion_prompt
    if not template:
        return None, PENDING_MODEL_UNREACHABLE

    # Format arc data
    arc_summary = []
    for i, point in enumerate(arc[:20]):  # limit to 20 points
        arc_summary.append(
            f"Step {i}: valence={point.get('valence', 0.5):.2f} "
            f"arousal={point.get('arousal', 0.5):.2f}"
            + (f" energy={point.get('energy', 1.0):.2f}" if use_energy else "")
        )
    arc_str = "\n".join(arc_summary) if arc_summary else "No arc data"

    # Format events
    event_strs = []
    for e in events[:30]:  # limit
        event_strs.append(f"- {e.event_type.value} (intensity={e.intensity:.2f})")
    events_str = "\n".join(event_strs) if event_strs else "No events"

    agent_name = get_config().soul.name or "Assistant"

    # Format conversation
    conv_str = "No conversation history"
    if conversation_history:
        conv_lines = []
        for msg in conversation_history[-20:]:
            if msg.get("not_chosen"):
                continue
            role = "User" if msg["role"] == "user" else agent_name
            conv_lines.append(f"{role}: {msg['content']}")
            note = image_note(msg)   # of a person's message: the images that came with it, apart from their words
            if note:
                conv_lines.append(note)
        conv_str = "\n".join(conv_lines)

    prompt = template
    prompt = prompt.replace("{agent_name}", agent_name)
    prompt = prompt.replace("{emotional_arc}", arc_str)
    prompt = prompt.replace("{events}", events_str)
    prompt = prompt.replace("{conversation_history}", conv_str)

    try:
        result_text = llm_client.generate(prompt, "Analyze this session.")
    except (ResearchBudgetExceeded, ResearchStudyLimit, WorkStopped):
        raise
    except Exception as exc:
        if _is_model_unreachable(exc):
            return None, PENDING_MODEL_UNREACHABLE
        return None, PENDING_UNUSABLE_ANSWER

    if not isinstance(result_text, str):
        return None, PENDING_UNUSABLE_ANSWER
    result_text = result_text.strip()
    if not result_text:
        return None, PENDING_UNUSABLE_ANSWER

    # Extract JSON from potential markdown wrapping
    if "```json" in result_text:
        result_text = result_text.split("```json")[1].split("```")[0].strip()
    elif "```" in result_text:
        result_text = result_text.split("```")[1].split("```")[0].strip()

    try:
        data = json.loads(result_text)
        if not isinstance(data, dict):
            return None, PENDING_UNUSABLE_ANSWER
        summary = str(data.get("summary") or "").strip()
        if not summary:
            return None, PENDING_UNUSABLE_ANSWER
        return (
            (
                summary,
                str(data.get("arc_label") or ""),
                list(data.get("topics") or []),
                list(data.get("unresolved_flags") or []),
            ),
            "",
        )
    except Exception:
        return None, PENDING_UNUSABLE_ANSWER


# ---------------------------------------------------------------------------
# Main digestion function
# ---------------------------------------------------------------------------

def digest_session(
    short_term: ShortTermMemory,
    long_term: LongTermMemory,
    source_person: str = "",
    relationship_memory: RelationshipMemory | None = None,
    summarizer: LLMSummarizer | None = None,
    llm_client: LLMBackend | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    *,
    spikes_already_stored: bool = False,
    use_energy: bool = True,
) -> DigestedSession:
    """Digest a session's short-term memory into long-term storage.

    Steps:
    1. Analyze the emotional arc
    2. Summarize via LLM (or injected summarizer); if no usable summary can be
       obtained, write nothing and keep short-term memory pending for later
    3. Identify spike events for immediate heavy write
    4. Compute trust delta (asymmetric)
    5. Write to long-term if confidence passes threshold
    6. Clear short-term memory

    ``use_energy`` is whether the character has a reserve of energy (research
    mode). Without one ``energy_drain`` stays 0 and the summary's arc names none.

    Returns a DigestedSession with what was extracted and stored.
    """
    entries = short_term.all()
    if not entries:
        return DigestedSession()

    # ---- Gather stats ----
    arc = short_term.emotional_arc()
    events = [e.event for e in entries]
    avg_intensity = short_term.average_intensity()
    peak = short_term.peak_intensity()
    drift = short_term.valence_drift()

    result = DigestedSession(
        average_intensity=avg_intensity,
        peak_intensity=peak,
        valence_drift=drift,
    )

    # ---- Summarization: LLM or injectable; no local stand-in ----
    summarized: tuple[str, str, list[str], list[str]] | None = None
    pending_reason = ""
    if llm_client is not None and summarizer is None:
        summarized, pending_reason = _llm_summarizer(
            llm_client, arc, events, conversation_history, use_energy=use_energy
        )
    elif summarizer is not None:
        summarized = summarizer(arc, events)
        if summarized is None or not str(summarized[0] or "").strip():
            pending_reason = PENDING_UNUSABLE_ANSWER
    else:
        pending_reason = PENDING_MODEL_UNREACHABLE

    if summarized is None or not str(summarized[0] or "").strip():
        result.pending = True
        result.pending_reason = pending_reason or PENDING_UNUSABLE_ANSWER
        return result

    summary, arc_label, topics, unresolved = summarized

    # ---- Spike events: bypass gradual, write heavy ----
    spike_events = [e for e in events if e.intensity >= _spike_threshold()]
    result.spike_events = spike_events

    if not spikes_already_stored:
        for spike_event in spike_events:
            spike_valence = _event_valence(spike_event)
            spike_entry = LongTermEntry(
                timestamp=spike_event.timestamp,
                summary=(
                    f"Spike: {spike_event.event_type.value} "
                    f"(intensity={spike_event.intensity:.2f})"
                ),
                emotional_valence=spike_valence,
                trust_delta=LongTermMemory.compute_trust_delta(spike_valence),
                topic=spike_event.metadata.get("topic", ""),
                source_person=source_person,
                confidence=1.0,
                spike=True,
            )
            long_term.store_spike(spike_entry)
            result.memories_written += 1

    result.summary = summary
    result.emotional_arc_label = arc_label
    result.topics = topics
    result.unresolved_flags = unresolved

    # ---- Compute session-level trust delta ----
    # Aggregate: positive events build slowly, negative events break fast
    trust_delta = 0.0
    for event in events:
        ev = _event_valence(event)
        trust_delta += LongTermMemory.compute_trust_delta(ev)
    result.trust_delta = trust_delta

    # ---- Confidence assessment ----
    # Signal consistency: how stable was the valence direction?
    if len(arc) >= 2:
        valences = [a.get("valence", 0.5) for a in arc]
        diffs = [valences[i + 1] - valences[i] for i in range(len(valences) - 1)]
        if diffs:
            positive_count = sum(1 for d in diffs if d > 0)
            negative_count = sum(1 for d in diffs if d < 0)
            total = len(diffs)
            # Consistency = proportion of diffs in the dominant direction
            consistency = max(positive_count, negative_count) / total
        else:
            consistency = 0.5
    else:
        consistency = 0.5

    # ---- Write distilled session memory ----
    session_entry = LongTermEntry(
        timestamp=time.time(),
        summary=summary,
        emotional_valence=drift,  # net mood change as the valence
        trust_delta=trust_delta,
        topic=", ".join(topics) if topics else "",
        source_person=source_person,
        confidence=consistency,
        spike=False,
    )
    row_id = long_term.store(session_entry)
    if row_id is not None:
        result.memories_written += 1

    # Relationship arc memory is written by each turn from its committed decision and its
    # reading. Nothing is added here by looking for words in what either side said.

    # ---- Energy drain estimate ----
    # Proportional to session length and intensity
    if use_energy:
        result.energy_drain = len(entries) * 0.01 + avg_intensity * 0.05

    # ---- Clear short-term ----
    short_term.clear()

    return result


def digest_pending_sessions(
    long_term: LongTermMemory,
    *,
    llm_client: LLMBackend | None = None,
    summarizer: LLMSummarizer | None = None,
    relationship_memory: RelationshipMemory | None = None,
    limit: int | None = None,
    max_attempts: int = PENDING_SESSION_ATTEMPTS,
    use_energy: bool = True,
) -> list[tuple[dict[str, Any], DigestedSession]]:
    """Digest waiting ended-session episodes against their own saved transcripts.

    Each pending episode is reconstructed into an isolated ``ShortTermMemory``
    so it is never merged into another conversation. Episodes whose digest
    succeeds are deleted from ``pending_sessions``. An attempt is counted only
    when a model was actually reached and returned unusable output; a pass in
    which no model could be reached leaves the episode ``waiting`` with its
    attempt count unchanged, rotates it behind younger waiting episodes, and
    stops the pass.
    """
    if llm_client is None and summarizer is None:
        return []
    waiting = long_term.list_pending_sessions(status="waiting", queue_order=True)
    if limit is not None:
        waiting = waiting[: max(0, limit)]
    digested: list[tuple[dict[str, Any], DigestedSession]] = []
    for episode in waiting:
        isolated = ShortTermMemory()
        isolated.restore_state(episode["short_term"])
        if not isolated.all():
            long_term.delete_pending_session(episode["episode_id"])
            continue
        res = digest_session(
            isolated,
            long_term,
            source_person=episode["source_person"],
            relationship_memory=relationship_memory,
            summarizer=summarizer,
            llm_client=llm_client,
            conversation_history=episode["conversation_history"],
            spikes_already_stored=episode["spikes_already_stored"],
            use_energy=use_energy,
        )
        if res.pending:
            if res.pending_reason == PENDING_UNUSABLE_ANSWER:
                long_term.mark_pending_session_attempt(
                    episode["episode_id"],
                    reason=res.pending_reason,
                    max_attempts=max_attempts,
                )
            else:
                long_term.defer_pending_session(episode["episode_id"])
            break
        long_term.delete_pending_session(episode["episode_id"])
        digested.append((episode, res))
    return digested


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _event_valence(event: EmotionalEvent) -> float:
    """Map an event to a signed valence (-1.0 to 1.0) for trust math."""
    if event.metadata.get("policy_version") == "willingness-1" or event.metadata.get("legacy_not_reappraised"):
        return 0.0  # reliability was integrated once at decision time
    positive_types = {
        EventType.POSITIVE_FEEDBACK,
        EventType.RESOLUTION,
        EventType.WARMTH,
    }
    negative_types = {
        EventType.NEGATIVE_FEEDBACK,
        EventType.CONFLICT,
        EventType.BETRAYAL,
    }
    targets_assistant = bool(event.metadata.get("targets_assistant", True))
    if event.event_type in positive_types:
        if not targets_assistant:
            return 0.0
        return event.intensity
    elif event.event_type in negative_types:
        if not targets_assistant:
            return 0.0
        return -event.intensity
    return 0.0
