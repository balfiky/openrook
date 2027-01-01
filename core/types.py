"""Shared type contracts for OpenRook.

All modules import from here. These are the data structures that flow
between components — the shared language of the system.
"""

from __future__ import annotations

import base64
from core.clock import clock as time
from dataclasses import dataclass, field
from core.clock import datetime
from enum import Enum
from typing import Any, Literal, Optional

from config.loader import SoulConfig
from core.willingness import Perception, RequestComponent, TurnDecision, component_dict, perception_dict


# ---------------------------------------------------------------------------
# What a person sends beside their words
# ---------------------------------------------------------------------------

IMAGE_MEDIA_TYPES = ("image/jpeg", "image/png", "image/webp", "image/gif")


@dataclass(frozen=True)
class ImageAttachment:
    """One image a person sent. It lives for its turn only and is never stored.

    ``repr`` leaves the data out, so that whatever shows the object in a log does not show the image.
    """
    media_type: str
    data_b64: str = field(repr=False)

    def __post_init__(self) -> None:
        if self.media_type not in IMAGE_MEDIA_TYPES:
            raise ValueError(f"Not an image type a model can be given: {self.media_type!r}")
        try:
            data = base64.b64decode(self.data_b64, validate=True)
        except (TypeError, ValueError):
            data = b""
        if not data:
            raise ValueError("An image needs its data as base64")


# ---------------------------------------------------------------------------
# Modulators
# ---------------------------------------------------------------------------

class ModulatorName(str, Enum):
    """The six modulators (resolution added in v2)."""
    AROUSAL = "arousal"
    VALENCE = "valence"
    CERTAINTY = "certainty"
    BONDING = "bonding"
    ENERGY = "energy"
    RESOLUTION = "resolution"


@dataclass
class ModulatorState:
    """Snapshot of all six modulators at a point in time."""
    arousal: float = 0.5
    valence: float = 0.5
    certainty: float = 0.5
    bonding: float = 0.5
    energy: float = 1.0
    resolution: float = 0.0

    def __post_init__(self) -> None:
        self._clamp_all()

    def _clamp_all(self) -> None:
        for name in ModulatorName:
            val = getattr(self, name.value)
            setattr(self, name.value, max(0.0, min(1.0, val)))

    def to_dict(self) -> dict[str, float]:
        return {m.value: getattr(self, m.value) for m in ModulatorName}

    def copy(self) -> ModulatorState:
        return ModulatorState(**self.to_dict())


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    """Categories of events that can shift modulators."""
    USER_MESSAGE = "user_message"
    POSITIVE_FEEDBACK = "positive_feedback"
    NEGATIVE_FEEDBACK = "negative_feedback"
    CONFLICT = "conflict"
    RESOLUTION = "resolution"
    SURPRISE = "surprise"
    BETRAYAL = "betrayal"
    WARMTH = "warmth"
    SILENCE = "silence"
    TOPIC_SHIFT = "topic_shift"


@dataclass
class EmotionalEvent:
    """An event that can update the emotional state."""
    event_type: EventType
    intensity: float  # 0.0 - 1.0
    source: str = ""  # who/what caused it
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.intensity = max(0.0, min(1.0, self.intensity))


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

@dataclass
class ShortTermEntry:
    """A single entry in short-term emotional memory."""
    timestamp: float
    event: EmotionalEvent
    emotion_snapshot: ModulatorState


@dataclass
class LongTermEntry:
    """A distilled long-term memory record."""
    id: int | None = None
    timestamp: float = field(default_factory=time.time)
    summary: str = ""
    emotional_valence: float = 0.0  # -1.0 to 1.0
    trust_delta: float = 0.0
    topic: str = ""
    source_person: str = ""
    confidence: float = 0.0  # 0.0 - 1.0
    spike: bool = False  # did this bypass gradual accumulation?
    activation: float = 0.0  # ACT-R activation score (computed at retrieval)


# Kinds of what a message states that is meant to last, as the reading reports it and as memory keeps it:
# a lasting preference of the person, and a lasting fact they stated about themselves.
PREFERENCE = "preference"
PERSON_FACT = "person_fact"
LASTING_MEANING_CHARS = 200   # of what a reading says such a statement refers to


@dataclass
class SemanticMemoryEntry:
    """Explicit semantic memory for facts, preferences, decisions, and episodes."""

    id: int | None = None
    timestamp: float = field(default_factory=time.time)
    kind: str = "episode"  # episode | preference | decision | fact | person_fact
    source_person: str = ""
    topic: str = ""
    summary: str = ""
    content: str = ""
    source: str = "conversation"
    confidence: float = 0.0
    salience: float = 0.0
    tags: list[str] = field(default_factory=list)
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "kind": self.kind,
            "source_person": self.source_person,
            "topic": self.topic,
            "summary": self.summary,
            "content": self.content,
            "source": self.source,
            "confidence": self.confidence,
            "salience": self.salience,
            "tags": list(self.tags),
            "score": self.score,
        }


@dataclass
class RelationshipEvent:
    """A durable relational event in the user-assistant arc."""
    id: int | None = None
    event_kind: str = ""  # rupture | repair | commitment | recurring_tension
    source_person: str = ""
    topic: str = ""
    summary: str = ""
    valence: float = 0.0  # -1.0 to 1.0
    intensity: float = 0.0
    confidence: float = 0.0
    created_at: float = field(default_factory=time.time)
    related_key: str = ""

    def __post_init__(self) -> None:
        self.valence = max(-1.0, min(1.0, self.valence))
        self.intensity = max(0.0, min(1.0, self.intensity))
        self.confidence = max(0.0, min(1.0, self.confidence))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "event_kind": self.event_kind,
            "source_person": self.source_person,
            "topic": self.topic,
            "summary": self.summary,
            "valence": self.valence,
            "intensity": self.intensity,
            "confidence": self.confidence,
            "created_at": self.created_at,
            "related_key": self.related_key,
        }


@dataclass
class OpenLoop:
    """A still-unresolved relational thread that should carry across sessions."""
    id: int | None = None
    loop_kind: str = ""  # tension | commitment
    source_person: str = ""
    topic: str = ""
    description: str = ""
    intensity: float = 0.0
    status: Literal["open", "resolved"] = "open"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    resolved_at: float | None = None
    related_key: str = ""

    def __post_init__(self) -> None:
        self.intensity = max(0.0, min(1.0, self.intensity))
        if self.status not in {"open", "resolved"}:
            self.status = "open"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "loop_kind": self.loop_kind,
            "source_person": self.source_person,
            "topic": self.topic,
            "description": self.description,
            "intensity": self.intensity,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "resolved_at": self.resolved_at,
            "related_key": self.related_key,
        }


@dataclass
class RelationshipContext:
    """Compact relationship-memory summary passed into generation and debug."""
    summary: str = ""
    active_loops: list[OpenLoop] = field(default_factory=list)
    recent_events: list[RelationshipEvent] = field(default_factory=list)
    open_loop_count: int = 0

    def is_empty(self) -> bool:
        return not self.summary and not self.active_loops and not self.recent_events

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "active_loops": [loop.to_dict() for loop in self.active_loops],
            "recent_events": [event.to_dict() for event in self.recent_events],
            "open_loop_count": self.open_loop_count,
        }


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

@dataclass
class BaselineShift:
    """How a person shifts the AI's modulator resting state."""
    arousal: float = 0.0
    valence: float = 0.0
    certainty: float = 0.0
    bonding: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "arousal": self.arousal,
            "valence": self.valence,
            "certainty": self.certainty,
            "bonding": self.bonding,
        }


@dataclass
class PersonProfile:
    """Mental model of a person the AI interacts with."""
    person_id: str
    name: str = ""
    trust: float = 0.5
    reliability: float = 0.5
    emotional_volatility: float = 0.5
    stress_response: str = "unknown"  # withdraws, lashes_out, seeks_support, shuts_down
    baseline_shift: BaselineShift = field(default_factory=BaselineShift)
    primacy_weight: float = 0.8  # how much first interactions still matter
    interaction_count: int = 0


@dataclass
class SelfProfile:
    """The AI's model of itself — same mechanism as person profiles."""
    observed_traits: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    flaws: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    dissonance: float = 0.0  # gap between self-model and recent behavior
    maturity_score: float = 0.0  # 0.0-1.0, grows with self-awareness (v2)


@dataclass
class TopicProfile:
    """Emotional charge associated with a topic."""
    topic: str
    emotional_charge: float = 0.0  # 0.0 - 1.0
    avoidance: bool = False
    conflict_count: int = 0


def _default_values() -> dict[str, float]:
    from config.loader import get_config
    return dict(get_config().values)


@dataclass
class ValueHierarchy:
    """Ranked, weighted value system. Static in v1."""
    values: dict[str, float] = field(default_factory=_default_values)

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(self.values.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------------------------
# Contagion
# ---------------------------------------------------------------------------

@dataclass
class DetectedEmotion:
    """User's emotional state as detected from their message."""
    arousal: float = 0.5
    valence: float = 0.5
    certainty: float = 0.5
    intensity: float = 0.0

    def __post_init__(self) -> None:
        self.arousal = max(0.0, min(1.0, self.arousal))
        self.valence = max(0.0, min(1.0, self.valence))
        self.certainty = max(0.0, min(1.0, self.certainty))
        self.intensity = max(0.0, min(1.0, self.intensity))


# ---------------------------------------------------------------------------
# Appraisal
# ---------------------------------------------------------------------------

# Stands between the descriptions of the steps where a plan has no other goal than those.
PLAN_GOAL_SEPARATOR = "; "


@dataclass(frozen=True)
class PlanOffer:
    """Multi-step work reported by the reading that cannot all be completed in one turn."""
    plan_goal: str
    plan_basis: str
    basis_quote: str = ""
    step_components: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_components", tuple(str(cid) for cid in self.step_components if str(cid)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_goal": self.plan_goal,
            "plan_basis": self.plan_basis,
            "basis_quote": self.basis_quote,
            "step_components": list(self.step_components),
        }


@dataclass
class AppraisalFrame:
    """Turn-level social appraisal inferred from the user's message.

    This captures how the message lands socially, beyond surface sentiment:
    who/what it is aimed at, what social move it is making, and how much it
    appears to seek connection, repair, or support.
    """

    speaker_role: str = "user"
    primary_target: str = "unknown"      # assistant | self | external | other_person | shared_problem | unknown
    social_move: str = "inform"          # attack | complaint | vulnerability | gratitude | apology | request | connection | inform
    inferred_intent: str = "inform"      # harm | repair | affiliate | seek_support | seek_action | share_state | inform
    blame: float = 0.0
    controllability: float = 0.5
    expectation_violation: float = 0.0
    vulnerability: float = 0.0
    affiliation_bid: float = 0.0
    mixed_affect: bool = False
    targets_assistant: bool = False
    reason: str = ""
    provenance: str = "heuristic"         # model | unavailable; the default marks a hand-built frame
    perceived_emotion: DetectedEmotion | None = None
    event_type: str = ""
    event_intensity: float = 0.0
    perception: Perception = field(default_factory=Perception)
    request_components: tuple[RequestComponent, ...] = ()
    self_proposals: tuple[dict[str, Any], ...] = ()
    agent_goal_comparison: bool = False
    language: str = ""                    # language of the message, as reported by the reading
    reply_length: str = ""                # shorter | longer: a standing wish the reading reports
    # One record per model call the reader made for this frame: how the answer
    # ended (finish reason, completion tokens, whether it was cut off) and what
    # became of it. Empty for a frame no model call produced.
    reading_attempts: tuple[dict[str, Any], ...] = ()
    # What the reading reports about requests (docs/development/request-routing.md).
    # ``component_reports`` is the reading's own word, by component id, until it
    # has been held to the message (``core.appraisal.reconcile_social_appraisal``);
    # the tool part then lives on the components, and what stands of the rest is
    # in ``reproductions`` and ``plan_relations`` as (component id, value) pairs.
    component_reports: dict[str, Any] = field(default_factory=dict)
    # For each role the reading reported: its two closed facts (standing, whose
    # say), the reader's own autonomy cost, the floor those facts give and the
    # cost decided on (``core.appraisal.RoleFacts``), by component id.
    role_facts: dict[str, Any] = field(default_factory=dict)
    reproductions: tuple[tuple[str, str], ...] = ()     # text asked to be given back word for word
    plan_relations: tuple[tuple[str, str], ...] = ()    # continue | status, for the running plan
    unavailable: tuple[tuple[str, str], ...] = ()       # what a task needs that nothing offered does
    # What the message states that is meant to last, as the reading quotes it:
    # (preference | decision | person_fact, verbatim span). Memory keeps each as a typed record.
    # Research has no person_fact.
    lasting: tuple[tuple[str, str], ...] = ()
    about_self: bool = False                            # asks about the character's own past and development
    topics: tuple[str, ...] = ()                        # up to three spans of the message naming its subject
    plan_offer: PlanOffer | None = None                 # multi-step work reported as exceeding one turn (non-research)
    # What an entry of ``lasting`` refers to where its own words only point back to something said
    # before: (kind, span, meaning in the reading's words). Most entries have none; research has none.
    lasting_meanings: tuple[tuple[str, str, str], ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "blame",
            "controllability",
            "expectation_violation",
            "vulnerability",
            "affiliation_bid",
        ):
            value = getattr(self, field_name)
            setattr(self, field_name, max(0.0, min(1.0, value)))

    def to_dict(self, *, legacy: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "speaker_role": self.speaker_role,
            "primary_target": self.primary_target,
            "social_move": self.social_move,
            "inferred_intent": self.inferred_intent,
            "blame": self.blame,
            "controllability": self.controllability,
            "expectation_violation": self.expectation_violation,
            "vulnerability": self.vulnerability,
            "affiliation_bid": self.affiliation_bid,
            "mixed_affect": self.mixed_affect,
            "targets_assistant": self.targets_assistant,
            "reason": self.reason,
            "perception": perception_dict(self.perception, legacy=legacy),
            "request_components": [component_dict(c, legacy=legacy) for c in self.request_components],
            "provenance": self.provenance,
            "language": self.language,
            "reply_length": self.reply_length,
            "reproductions": [list(pair) for pair in self.reproductions],
            "plan_relations": [list(pair) for pair in self.plan_relations],
            "unavailable": [list(pair) for pair in self.unavailable],
            "role_facts": {key: facts.to_dict() for key, facts in self.role_facts.items()},
            "lasting": [list(pair) for pair in self.lasting],
            "about_self": self.about_self,
            "topics": list(self.topics),
        }
        if not legacy and self.plan_offer is not None:
            data["plan_offer"] = self.plan_offer.to_dict()
        if not legacy and self.lasting_meanings:
            data["lasting_meanings"] = [list(item) for item in self.lasting_meanings]
        return data


# ---------------------------------------------------------------------------
# Response strategy
# ---------------------------------------------------------------------------

class ResponseStrategy(str, Enum):
    """High-level response approach selected before generation."""
    VALIDATE = "validate"
    REASSURE = "reassure"
    REPAIR = "repair"
    GROUND = "ground"
    GIVE_SPACE = "give_space"
    PRACTICAL_HELP = "practical_help"
    CHALLENGE_GENTLY = "challenge_gently"
    SET_BOUNDARY = "set_boundary"


@dataclass
class StrategyDecisionTrace:
    """Structured trace for deterministic response strategy selection."""

    selected: str = ""
    matched_rule: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    rejected_rules: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "matched_rule": self.matched_rule,
            "evidence": dict(self.evidence),
            "rejected_rules": [dict(item) for item in self.rejected_rules],
        }


# ---------------------------------------------------------------------------
# Derived affect and agency
# ---------------------------------------------------------------------------

@dataclass
class AffectSignal:
    """A derived emotion-like signal computed from state + appraisal.

    These are not primary knobs. They are inspectable labels that explain how
    the compact modulator state is currently landing as anger, hurt, caution,
    attachment, etc.
    """

    name: str
    intensity: float
    evidence: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.intensity = max(0.0, min(1.0, self.intensity))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "intensity": self.intensity,
            "evidence": list(self.evidence),
        }


@dataclass
class AffectState:
    """Derived affect summary for a turn."""

    primary: str = "neutral"
    signals: list[AffectSignal] = field(default_factory=list)

    def signal(self, name: str) -> float:
        for item in self.signals:
            if item.name == name:
                return item.intensity
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary": self.primary,
            "signals": [signal.to_dict() for signal in self.signals],
        }


@dataclass
class AgencyDecision:
    """Turn-level willingness stance derived from affect and relationship.

    action:
      comply       — cooperate normally
      resist       — cooperate with friction, sharper boundaries
      refuse       — decline this turn/request
      demand_repair — relationship needs repair before normal cooperation
      slow_down    — insist on caution/clarification
      disengage    — pull back; minimal response
    """

    action: Literal["comply", "resist", "refuse", "demand_repair", "slow_down", "disengage"] = "comply"
    rationale: str = ""
    response_instruction: str = ""
    tool_instruction: str = ""
    turn_decision: TurnDecision | None = None

    @property
    def declines_request(self) -> bool:
        if self.turn_decision is not None:
            return bool(self.turn_decision.components) and not self.turn_decision.grants
        return self.action in {"refuse", "demand_repair"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "rationale": self.rationale,
            "response_instruction": self.response_instruction,
            "tool_instruction": self.tool_instruction,
            "turn_decision": self.turn_decision.to_dict() if self.turn_decision else None,
        }


# ---------------------------------------------------------------------------
# Pipeline context (what the LLM sees)
# ---------------------------------------------------------------------------

@dataclass
class PipelineContext:
    """Full context assembled for the response generation LLM call."""
    modulator_snapshot: dict[str, float] = field(default_factory=dict)
    soul_profile: SoulConfig | None = None
    developing_self: dict[str, Any] = field(default_factory=dict)
    person_profile: PersonProfile | None = None
    self_profile: SelfProfile | None = None
    appraisal_frame: AppraisalFrame | None = None
    relationship_context: RelationshipContext | None = None
    topic_profiles: list[TopicProfile] = field(default_factory=list)
    values: ValueHierarchy = field(default_factory=ValueHierarchy)
    retrieved_memories: list[LongTermEntry] = field(default_factory=list)
    semantic_memories: list[SemanticMemoryEntry] = field(default_factory=list)
    # What is kept of this person by its kind and not found by a query: their standing wish about
    # reply length, their other preferences and what they have said about themselves (non-research only).
    standing_memories: list[SemanticMemoryEntry] = field(default_factory=list)
    life_history_context: dict[str, Any] = field(default_factory=dict)
    skill_context: dict[str, Any] = field(default_factory=dict)
    short_term_history: list[ShortTermEntry] = field(default_factory=list)
    contradiction_flags: list[str] = field(default_factory=list)
    contagion: DetectedEmotion | None = None
    # The candidate a self-directed turn carries (own-life matter), as data.
    candidate_response: str = ""
    # Phase 11.3: response strategy hint for generator
    response_strategy: str = ""
    # Derived affect and agency stance
    affect_state: AffectState | None = None
    agency_decision: AgencyDecision | None = None
    turn_decision: TurnDecision | None = None
    autonomy_level: str = "autonomous"
    # Agentic tools: summarized tool execution context for generator
    tool_context_summary: str = ""
    # Operator gates are separate from the character's component choices.
    operator_execution: dict[str, Any] = field(default_factory=dict)
    # Historical choices explain prior declines; they are not execution receipts.
    prior_action_decisions: list[dict[str, Any]] = field(default_factory=list)
    # Self-action layer: actions OpenRook invoked on its own behalf this turn.
    self_intents: list["SelfIntent"] = field(default_factory=list)
    # Runtime learning receipt from the prior completed intake, if any.
    last_intake_receipt: str = ""
    research_mode: bool = False
    withhold_user_wording: bool = False
    # The machine's local date and time as the turn began (core/clock.py::local_moment); none in research.
    local_time: str = ""
    generator_prompt: str | None = None
    # Matched standing-lie records for this person bearing on this turn's parts
    # (non-research only; placed in private controls so the writer stays consistent
    # and passed to the reviewer as hidden instructions / concealed state).
    standing_lies: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Resolution, and the trace a self-directed turn carries
# ---------------------------------------------------------------------------

@dataclass
class UnresolvedItem:
    """An unresolved cognitive/emotional tension tracked by the resolution modulator."""
    id: str
    source: str  # "contradiction" | "topic" | "commitment" | "spike" | "dialogue_deadlock"
    description: str
    created_at: datetime
    intensity: float  # 0.0-1.0
    decay_rate: float  # per-hour decay
    resolved: bool = False
    resolved_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        self.intensity = max(0.0, min(1.0, self.intensity))
        self.decay_rate = max(0.0, self.decay_rate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "intensity": self.intensity,
            "decay_rate": self.decay_rate,
            "resolved": self.resolved,
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UnresolvedItem:
        created_at_raw = data.get("created_at")
        resolved_at_raw = data.get("resolved_at")
        created_at = (
            datetime.fromisoformat(created_at_raw)
            if created_at_raw
            else datetime.utcnow()
        )
        resolved_at = (
            datetime.fromisoformat(resolved_at_raw)
            if resolved_at_raw
            else None
        )
        return cls(
            id=str(data.get("id", "")),
            source=str(data.get("source", "")),
            description=str(data.get("description", "")),
            created_at=created_at,
            intensity=float(data.get("intensity", 0.0)),
            decay_rate=float(data.get("decay_rate", 0.0)),
            resolved=bool(data.get("resolved", False)),
            resolved_at=resolved_at,
        )


@dataclass
class DialogueRound:
    """One round of fast/slow path negotiation."""
    round_number: int
    fast_path_candidate: str
    slow_path_evaluation: str
    slow_path_approved: bool
    objection_reason: Optional[str] = None
    revision_notes: Optional[str] = None


@dataclass
class InnerDialogueTrace:
    """Full trace of the inner dialogue deliberation."""
    rounds: list[DialogueRound]
    final_candidate: str
    total_llm_calls: int
    reached_deadlock: bool
    deadlock_resolution: Optional[str] = None  # "arbiter" | None
    dominant_path: str = "fast"  # "fast" | "slow" | "arbiter"
    tension_level: float = 0.0  # 0-1


# ---------------------------------------------------------------------------
# Agentic Tools — tool data model (Phase 0)
# ---------------------------------------------------------------------------

class ToolCategory(str, Enum):
    """Category that every registered tool must declare."""
    READ_ONLY = "read_only"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    EXTERNAL_ACTION = "external_action"
    COGNITIVE = "cognitive"


@dataclass
class ToolCapability:
    """A registered tool's static description."""
    name: str
    description: str
    category: ToolCategory
    arg_schema: dict[str, Any] = field(default_factory=dict)
    supports_streaming: bool = False
    requires_network: bool = False
    mcp_backed: bool = False


@dataclass
class ToolIntent:
    """What OpenRook wants to do — the key cognitive action object."""
    tool_name: str
    arguments: dict[str, Any]
    reason: str
    expected_outcome: str
    urgency: float = 0.5               # 0.0-1.0
    risk_tolerance: float = 0.5        # 0.0-1.0
    autonomy_bias: float = 0.5         # 0.0-1.0 (act now vs ask first)
    clarification_threshold: float = 0.5  # 0.0-1.0
    persistence_drive: float = 0.5     # 0.0-1.0
    confidence: float = 0.5            # action confidence, not emotional certainty
    component_id: str = ""


@dataclass
class ToolDecision:
    """Result of the cognitive action arbiter."""
    decision: Literal["execute", "clarify", "defer", "refuse"]
    intent: ToolIntent | None = None
    rationale: str = ""


@dataclass
class ToolResult:
    """Execution output from a tool, always structured."""
    tool_name: str
    success: bool
    output: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    side_effect_summary: str = ""


@dataclass
class ToolObservation:
    """Cognitively appraised version of a tool result."""
    summary: str
    emotional_delta: dict[str, float] = field(default_factory=dict)
    certainty_delta: float = 0.0
    resolution_delta: float = 0.0
    self_observation: str | None = None
    unresolved_item: UnresolvedItem | None = None
    continue_tool_loop: bool = False


@dataclass
class ToolTrace:
    """Debug trace for every tool-involved turn."""
    proposed_intents: list[ToolIntent] = field(default_factory=list)
    final_decision: ToolDecision | None = None
    executed_results: list[ToolResult] = field(default_factory=list)
    observations: list[ToolObservation] = field(default_factory=list)
    loop_count: int = 0
    task_trace: Any = None  # TaskTrace | None — forward ref avoids circular


@dataclass
class SelfIntent:
    """A self-action OpenRook chose to take this turn for its own reasons.

    Distinct from ``ToolIntent`` (user-driven). The intent stage proposes
    a bounded list of these from the ``self.*`` catalog; the pipeline
    executes them and stores the resulting ``ToolResult`` here.
    """
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    result: ToolResult | None = None


# ---------------------------------------------------------------------------
# Action Variables — derived per-turn from modulators (Section 8)
# ---------------------------------------------------------------------------

@dataclass
class ActionVariables:
    """Turn-level derived variables that shape tool decisions.

    Not stored modulators — computed fresh each turn from ModulatorState,
    and trust level.
    """
    risk_tolerance: float = 0.5
    action_urgency: float = 0.3
    clarification_threshold: float = 0.5
    persistence_drive: float = 0.5
    autonomy_bias: float = 0.5

    def __post_init__(self) -> None:
        for attr in (
            "risk_tolerance", "action_urgency", "clarification_threshold",
            "persistence_drive", "autonomy_bias",
        ):
            setattr(self, attr, max(0.0, min(1.0, getattr(self, attr))))


# ---------------------------------------------------------------------------
# Task Planning — multi-step task model (Phase 7)
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    """Status of a task step or plan."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    DROPPED = "dropped"
    UNREADABLE = "unreadable"


@dataclass
class TaskStep:
    """A single step in a multi-step task plan."""
    id: str
    tool_name: str
    arguments: dict[str, Any]
    description: str
    status: TaskStatus = TaskStatus.PENDING
    result: ToolResult | None = None
    observation: ToolObservation | None = None
    started_at: float | None = None
    completed_at: float | None = None


@dataclass
class TaskPlan:
    """A bounded multi-step task plan.

    Max 5 steps hard cap.  Plans are session-scoped — they live in
    pipeline memory and are cleared on end_session().
    """
    id: str
    goal: str
    steps: list[TaskStep]
    status: TaskStatus = TaskStatus.PENDING
    current_step_index: int = 0
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    origin_decision_id: str = ""
    component_id: str = ""

    # Cognitive context
    persistence_drive: float = 0.5  # from action variables when plan was created

    @property
    def max_steps(self) -> int:
        return 5

    @property
    def steps_completed(self) -> int:
        return sum(1 for s in self.steps if s.status == TaskStatus.COMPLETED)

    @property
    def steps_failed(self) -> int:
        return sum(1 for s in self.steps if s.status == TaskStatus.FAILED)

    @property
    def is_terminal(self) -> bool:
        return self.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.BLOCKED,
                               TaskStatus.DROPPED, TaskStatus.UNREADABLE)


@dataclass
class TaskTrace:
    """Debug trace for a multi-step task execution."""
    plan: TaskPlan | None = None
    steps_executed: int = 0
    steps_succeeded: int = 0
    steps_failed: int = 0
    total_latency_ms: float = 0.0
    continued_after_failure: bool = False
    plan_outcome: str = ""  # "completed" | "failed" | "blocked" | "partial" | ""


# ---------------------------------------------------------------------------
# Proactive behavior — trigger model
# ---------------------------------------------------------------------------

class ProactiveTriggerSource(str, Enum):
    """Source of a proactive trigger."""
    UNRESOLVED_ITEM = "unresolved_item"
    PENDING_TASK = "pending_task"
    COMMITMENT = "commitment"
    TEMPORAL = "temporal"
    EMOTIONAL_SALIENCE = "emotional_salience"
    SKILL_WANT = "skill_want_trigger"


@dataclass
class ProactiveTrigger:
    """A single trigger that may compel proactive behavior."""
    source: ProactiveTriggerSource
    description: str
    intensity: float  # 0.0-1.0
    item_id: str | None = None  # reference to unresolved item or task plan

    def __post_init__(self) -> None:
        self.intensity = max(0.0, min(1.0, self.intensity))


@dataclass
class ProactiveAction:
    """A proactive action OpenRook wants to take.

    action_type:
      - follow_up: send a follow-up message about something unresolved
      - continue_task: resume a pending multi-step plan
      - suggest: suggest an action without executing
      - autonomous_step: execute a bounded tool step on an existing plan
      - none: evaluation ran but no action warranted
    """
    action_type: Literal["follow_up", "continue_task", "suggest", "autonomous_step", "none"]
    trigger: ProactiveTrigger
    message: str  # candidate message for the generator
    rationale: str


@dataclass
class ProactiveTrace:
    """Debug trace for a proactive evaluation cycle."""
    triggers_found: list[ProactiveTrigger] = field(default_factory=list)
    action_taken: ProactiveAction | None = None
    suppressed_reasons: list[str] = field(default_factory=list)
    limits_applied: dict[str, Any] = field(default_factory=dict)
    life_influence_score_deltas: dict[str, float] = field(default_factory=dict)
    idle_seconds: float = 0.0
    proactive_count: int = 0
    timestamp: float = field(default_factory=time.time)
