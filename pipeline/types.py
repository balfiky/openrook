"""Pipeline dataclasses: debug state, response, and per-turn state."""

from __future__ import annotations

from core.clock import clock as time
from dataclasses import asdict, dataclass, field
from typing import Any

from core.character_vector import CharacterVector
from core.life_influence import LifeInfluence
from core.mood_profile import MoodPassage
from core.tool_memory import ToolMemoryEffects
from core.willingness import POOL_FIELDS, POOL_STATE_VERSION, RelationshipDynamics, TurnDecision, as_written
from core.types import (
    ActionVariables,
    AffectState,
    AgencyDecision,
    AppraisalFrame,
    DetectedEmotion,
    EmotionalEvent,
    ImageAttachment,
    InnerDialogueTrace,
    LongTermEntry,
    PersonProfile,
    PipelineContext,
    ProactiveTrace,
    RelationshipContext,
    ResponseStrategy,
    SelfIntent,
    SelfProfile,
    SemanticMemoryEntry,
    StrategyDecisionTrace,
    TaskTrace,
    ToolTrace,
    TopicProfile,
    UnresolvedItem,
)

# ---------------------------------------------------------------------------
# Debug state — full transparency into what happened
# ---------------------------------------------------------------------------

def _in_its_version(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    """``dict_factory``: a relationship state is written without the fields its version does not have,
    and a decision, or the reading of a message, without later fields that say nothing."""
    record = as_written(fields)
    if record.get("lasting_meanings") == ():   # research reads none
        del record["lasting_meanings"]
    if record.keys() >= set(POOL_FIELDS) and record["schema_version"] < POOL_STATE_VERSION:
        for name in POOL_FIELDS:
            del record[name]
    return record


@dataclass
class DebugState:
    """Complete debug snapshot of a single pipeline run."""
    timestamp: float = field(default_factory=time.time)
    user_message: str = ""
    user_id: str = ""

    # Step 2: Contagion
    detected_emotion: DetectedEmotion | None = None

    # Step 3: The reading of the message
    appraisal_frame: AppraisalFrame | None = None
    # provenance is "model" for a reading and "unavailable" when none was obtained.
    reading: dict[str, Any] = field(default_factory=dict)

    # Step 4: Context switch
    baseline_shift_applied: dict[str, float] = field(default_factory=dict)

    # Step 5: Modulator update
    event_classified: str = ""
    event_intensity: float = 0.0
    is_spike: bool = False
    modulator_snapshot: dict[str, float] = field(default_factory=dict)
    # Where this character's mood rests, how far it swings and how long half of the way back takes
    # (``core/mood_profile.py``), as the snapshot beside it was taken. Empty in research mode.
    mood_profile: dict[str, float] = field(default_factory=dict)

    # Step 7: Memory retrieval
    retrieved_memories: list[LongTermEntry] = field(default_factory=list)
    semantic_memories: list[SemanticMemoryEntry] = field(default_factory=list)
    life_history_context: dict[str, Any] = field(default_factory=dict)
    self_development: dict[str, Any] = field(default_factory=dict)
    character_vector: CharacterVector | None = None
    life_influence: LifeInfluence = field(default_factory=LifeInfluence)
    life_influence_effects: dict[str, Any] = field(default_factory=dict)
    skill_context: dict[str, Any] = field(default_factory=dict)
    # Which know-how was offered this turn and which the reply drew on (the owner's study log).
    skill_use: dict[str, Any] = field(default_factory=dict)
    relationship_context: RelationshipContext | None = None
    # Current ledger for display; keep retrieved context as evidence of memory used.
    relationship_context_after_turn: RelationshipContext | None = None

    # Step 8: Profiles
    person_profile: PersonProfile | None = None
    self_profile: SelfProfile | None = None
    topic_profiles: list[TopicProfile] = field(default_factory=list)

    # Step 9: Contradictions
    contradiction_flags: list[str] = field(default_factory=list)

    # Steps 10-11: Generation
    response: str = ""
    self_check_passed: bool = True
    self_check_issues: list[str] = field(default_factory=list)
    correction_note: str = ""
    generation_attempts: int = 0
    raw_response: str = ""
    deliberate_silence: bool = False
    social_state: dict[str, Any] = field(default_factory=dict)
    short_replies: bool = False
    grounding_outcome: str = "clear"
    dignity_outcome: str = "clear"
    dignity_issues: list[str] = field(default_factory=list)
    decision_snapshots: list[dict[str, Any]] = field(default_factory=list)
    turn_decision: TurnDecision | None = None
    expression_reviews: list[dict[str, Any]] = field(default_factory=list)
    expression_excision: dict[str, Any] = field(default_factory=dict)
    expression_delivery: dict[str, Any] = field(default_factory=dict)
    delivery_outcome: str = "pending"
    # The character chose to end this conversation (a delivered ``leave`` intention).
    conversation_left: bool = False
    residual_semantic_risk: bool = False

    # Step 14: Energy left after the turn (research mode; an ordinary turn has none)
    energy_after: float | None = None

    # Emotion label (for display)
    emotion_label: str = ""

    # What a self-directed turn carries as data
    dialogue_trace: InnerDialogueTrace | None = None

    # v2: Resolution
    unresolved_count: int = 0
    unresolved_items: list[UnresolvedItem] = field(default_factory=list)

    # Agentic tools (Phase 0+)
    tool_trace: ToolTrace | None = None
    action_variables: ActionVariables | None = None
    tool_memory_effects: ToolMemoryEffects | None = None
    task_trace: TaskTrace | None = None
    # Model tool selection in this turn: how many requests were made, and why
    # one was not made or failed (docs/development/request-routing.md).
    tool_selection: dict[str, Any] = field(default_factory=dict)
    strategy_trace: StrategyDecisionTrace | None = None

    # Phase 11.3: Response strategy
    response_strategy: str = ""

    # Derived affect and agency
    affect_state: AffectState | None = None
    agency_decision: AgencyDecision | None = None
    autonomy_level: str = ""

    # Self-action layer (v0.30): what OpenRook chose to do for itself this turn.
    self_intents: list[SelfIntent] = field(default_factory=list)

    # Proactive behavior
    proactive_trace: ProactiveTrace | None = None

    # Timing instrumentation (ms)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)

    def research_record(self) -> dict[str, Any]:
        """Every field a research turn has, as a research run stores this snapshot."""
        record = asdict(self, dict_factory=_in_its_version)
        del record["mood_profile"]
        if record["energy_after"] is None:   # a self-directed activity reports none, and is stored with 0.0
            record["energy_after"] = 0.0
        return record

# ---------------------------------------------------------------------------
# Empty-reply machine kinds and errors
# ---------------------------------------------------------------------------

EMPTY_CHOSEN_SILENCE = "chosen_silence"
EMPTY_EXPRESSION_FAILURE = "expression_failure"
EMPTY_BACKEND_FAILURE = "backend_failure"
EMPTY_REPLY_KINDS = (
    EMPTY_CHOSEN_SILENCE,
    EMPTY_EXPRESSION_FAILURE,
    EMPTY_BACKEND_FAILURE,
)


class EmptyReplyError(RuntimeError):
    """Turn produced no reply due to a failure (never chosen silence)."""

    empty_kind: str = EMPTY_EXPRESSION_FAILURE

    def __init__(self, message: str = "", *, empty_kind: str | None = None, cause: str = "") -> None:
        super().__init__(message)
        if empty_kind is not None:
            self.empty_kind = empty_kind
        self.cause = cause


class ExpressionFailureError(EmptyReplyError):
    """The model could not produce a reply matching the character's decision."""

    empty_kind = EMPTY_EXPRESSION_FAILURE


class BackendFailureError(EmptyReplyError):
    """The model backend failed or returned no expression."""

    empty_kind = EMPTY_BACKEND_FAILURE


# ---------------------------------------------------------------------------
# Pipeline response
# ---------------------------------------------------------------------------

@dataclass
class PipelineResponse:
    """What the pipeline returns to the caller."""
    response: str
    debug: DebugState
    backend_error: Exception | None = field(default=None, repr=False, compare=False)

    @property
    def empty_reply_kind(self) -> str:
        """Machine kind when this turn produced no reply, or '' when text was delivered."""
        if self.response.strip():
            return ""
        outcome = getattr(self.debug, "delivery_outcome", "")
        if outcome == EMPTY_BACKEND_FAILURE:
            return EMPTY_BACKEND_FAILURE
        if outcome == EMPTY_CHOSEN_SILENCE or self.debug.deliberate_silence:
            return EMPTY_CHOSEN_SILENCE
        return EMPTY_EXPRESSION_FAILURE

    def raise_for_backend_failure(self) -> None:
        """Transports report service failure after retaining the turn's debug."""
        if self.debug.delivery_outcome == EMPTY_BACKEND_FAILURE:
            if self.backend_error is not None:
                try:
                    setattr(self.backend_error, "empty_kind", EMPTY_BACKEND_FAILURE)
                except (AttributeError, TypeError):
                    pass
                raise self.backend_error
            raise BackendFailureError("Backend returned no expression.")
        if not self.response.strip() and not self.debug.deliberate_silence:
            cause = str((self.debug.expression_delivery or {}).get("cause") or "")
            raise ExpressionFailureError(
                "Expression generation returned no deliverable text.",
                cause=cause,
            )


# ---------------------------------------------------------------------------
# Per-turn state threaded through the process() stage methods
# ---------------------------------------------------------------------------

@dataclass
class _TurnState:
    """Mutable per-turn state shared by the process() stage methods."""
    user_message: str
    user_id: str
    debug: DebugState
    # The images that came with the message. The model is given them in this turn alone and they are let go
    # when it ends: they are in no debug record, history, memory or log.
    images: tuple[ImageAttachment, ...] = ()
    # What is kept of them: how many, and what the reading said they show (``core.conversation_marks``).
    image_marks: dict[str, Any] = field(default_factory=dict)
    # Whether the reading of this message was given images, or told what those of a recent turn showed.
    images_read: bool = False
    social_state: Any = None
    dynamics: RelationshipDynamics = field(default_factory=RelationshipDynamics)
    turn_decision: TurnDecision | None = None
    turn_id: str = ""
    study_entry: str = ""
    # The mood this moment found, once time had passed for it, and the profile it was lived by: for the
    # study log (``CognitivePipeline._note_mood``). None in research mode.
    mood: MoodPassage | None = None
    # The record written to the study log for this turn, kept so that what is only known later can be added to it.
    turn_record: dict | None = None
    # The private thought of this moment (``core.thought.Thought``). It is kept here and in the
    # study log only: never in the debug record, the conversation or any prompt.
    thought: Any = None
    # Other known people (settled trust and dynamics) sampled once for reader/loyalty in non-research turns.
    known_people_records: list[dict[str, Any]] | None = None
    # Whether the recorded random draw changed the chosen outcome of this moment.
    noise_changed_outcome: bool = False
    # Deferred chat-turn thought awaiting completion after the reply is sent.
    pending_thought: Any = None
    # Deferred post-reply lie capture awaiting completion after the reply is sent.
    pending_lie_capture: Any = None
    # Whether this turn joined the episode held for development, so a development step may follow
    # its reply (chosen then: ``CognitivePipeline._development_step``).
    development_due: bool = False
    # The optional work this turn left for after its reply (``pipeline.pending_thought.PendingDevelopment``).
    after_reply: Any = None
    # Standing lies of this person structurally matched to this turn's components.
    matched_lies: dict[str, list[Any]] = field(default_factory=dict)
    standing_lies: list[dict[str, Any]] = field(default_factory=list)
    lies_marked_known: list[dict[str, Any]] = field(default_factory=list)
    # In-conversation self-action proposal, permission/execution record, and receipt (non-research only).
    self_action_proposal: Any = None
    self_action_record: dict[str, Any] | None = None
    self_action_receipt: Any = None
    # Multi-step plans offered on this turn and lifecycle events recorded in the Study log.
    open_plans_for_turn: list[Any] = field(default_factory=list)
    plan_events: list[dict[str, Any]] = field(default_factory=list)
    own_plan_receipts: list[Any] = field(default_factory=list)
    learning_episode_input: str | None = None
    elapsed: float = 0.0
    trust_delta: float = 0.0
    short_replies: bool = False
    # Model tool selection is left alone this turn: the backend failed a
    # tool-calling request in this turn or in one of the turns before it.
    tool_selection_paused: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    t_total: float = 0.0
    turn_started_at: float = 0.0
    # Its own messages to this person still unanswered when the person wrote this turn (Round H4).
    own_unanswered: int = 0
    # A message it chose to write at a wake: how far there is room again for talk for its own sake with
    # this person (``core.own_life.time_apart``, willingness-1.15). 1 wherever that does not enter.
    time_apart: float = 1.0
    person: PersonProfile | None = None
    detected: DetectedEmotion | None = None
    life_history_context: dict[str, Any] = field(default_factory=dict)
    developing_self: dict[str, Any] = field(default_factory=dict)
    life_influence: LifeInfluence = field(default_factory=LifeInfluence)
    appraisal: AppraisalFrame | None = None
    event: EmotionalEvent | None = None
    retrieved: list[LongTermEntry] = field(default_factory=list)
    self_prof: SelfProfile | None = None
    active_topics: list[TopicProfile] = field(default_factory=list)
    relationship_topic: str = ""
    relationship_context: RelationshipContext | None = None
    semantic_memories: list[SemanticMemoryEntry] = field(default_factory=list)
    standing_memories: list[SemanticMemoryEntry] = field(default_factory=list)   # read back by kind; none in research
    skill_context: dict[str, Any] = field(default_factory=dict)
    contradiction_flags: list[str] = field(default_factory=list)
    affect_state: AffectState | None = None
    agency_decision: AgencyDecision | None = None
    dialogue_trace: InnerDialogueTrace | None = None
    character_vector: CharacterVector | None = None
    tool_context_summary: str = ""
    filtered_output: str = ""
    strategy: ResponseStrategy | None = None
    ctx: PipelineContext | None = None
    gen_result: Any = None
    backend_error: Exception | None = None
    self_directed: bool = False
    # A moment or a message of the character's own life (pipeline/own_life.py).
    own_life: bool = False
    # What a pursuit of its own may still do: the most tool actions the owner allows a wake and how
    # many it took; in research mode also the energy each uses and used (pipeline/own_life.py::own_pursuit).
    own_budget: dict[str, Any] | None = None
    action_context: dict[str, Any] | None = None
