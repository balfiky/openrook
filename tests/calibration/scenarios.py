"""Scripted calibration scenarios.

Each scenario is a sequence of (message, user_id) pairs that exercise
specific emotional dynamics. Run through the full CognitivePipeline
and collect modulator traces at each step.

Scenarios:
1. Trust building (10 sessions of warm interaction)
2. Betrayal (trust build → sudden betrayal)
3. Topic avoidance (repeated negative associations)
4. Contagion (user emotion mirrors into AI state)
5. Conflict recovery (fight → resolution → recovery)
6. Energy depletion (research mode: a long session drains energy)
7. Long session (ordinary mode: nothing runs down, and a bad mood passes)
"""

from __future__ import annotations

import tempfile
from contextlib import closing
from dataclasses import dataclass, field

from pipeline import CognitivePipeline
from tests._fakes import MockLLMBackend
from core.memory.digestion import DigestedSession
from runtime.config import RuntimeConfig


# ---------------------------------------------------------------------------
# Trace data structures
# ---------------------------------------------------------------------------

@dataclass
class TracePoint:
    """A single point in a modulator trace."""
    step: int
    message: str
    modulators: dict[str, float]
    event_type: str
    event_intensity: float
    is_spike: bool
    emotion_label: str
    energy: float | None     # None outside research mode: there is none to have left
    mood_profile: dict[str, float] = field(default_factory=dict)
    decision: dict = field(default_factory=dict)
    delivery_outcome: str = ""


@dataclass
class SessionTrace:
    """Trace of a single session."""
    session_id: int
    points: list[TracePoint] = field(default_factory=list)
    digestion: DigestedSession | None = None
    energy_at_start: float = 0.0
    energy_after_digestion: float = 0.0
    valence_at_start: float = 0.0
    valence_after_digestion: float = 0.0


@dataclass
class ScenarioResult:
    """Full result of running a scenario."""
    name: str
    sessions: list[SessionTrace] = field(default_factory=list)

    @property
    def all_points(self) -> list[TracePoint]:
        """All trace points across all sessions, in order."""
        points = []
        for session in self.sessions:
            points.extend(session.points)
        return points

    def modulators_over_time(self, modulator: str) -> list[float]:
        """Extract a single modulator's values over the full scenario."""
        return [p.modulators.get(modulator, 0.0) for p in self.all_points]

    def energy_over_time(self) -> list[float]:
        """Extract energy values over the full scenario."""
        return [p.energy for p in self.all_points]


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------

def _run_session(
    pipe: CognitivePipeline,
    messages: list[str],
    user_id: str,
    session_id: int,
    step_offset: int = 0,
) -> SessionTrace:
    """Run a single session and collect trace points."""
    trace = SessionTrace(session_id=session_id, energy_at_start=pipe.engine.state.energy,
                         valence_at_start=pipe.engine.state.valence)

    for i, msg in enumerate(messages):
        resp = pipe.process(msg, user_id=user_id)
        debug = resp.debug
        point = TracePoint(
            step=step_offset + i,
            message=msg,
            modulators=dict(debug.modulator_snapshot),
            event_type=debug.event_classified,
            event_intensity=debug.event_intensity,
            is_spike=debug.is_spike,
            emotion_label=debug.emotion_label,
            energy=debug.energy_after,
            mood_profile=dict(debug.mood_profile),
            decision=debug.turn_decision.to_dict(),
            delivery_outcome=debug.delivery_outcome,
        )
        trace.points.append(point)

    # End session
    digested = pipe.end_session(user_id)
    trace.digestion = digested
    trace.energy_after_digestion = pipe.engine.state.energy
    trace.valence_after_digestion = pipe.engine.state.valence
    return trace


# ---------------------------------------------------------------------------
# Scenario 1: Trust Building (10 sessions)
# ---------------------------------------------------------------------------

def scenario_trust_building() -> ScenarioResult:
    """10 sessions of warm, positive interaction.

    Expected: trust climbs steadily, valence stays positive,
    bonding increases, and the good mood passes between sessions.
    """
    backend = MockLLMBackend(response="I'm glad to help!")
    pipe = CognitivePipeline(llm_backend=backend)
    result = ScenarioResult(name="trust_building")
    step = 0

    for session_num in range(10):
        messages = [
            "Hello! How are you today?",
            "Thank you for helping me!",
            "You're doing a great job, I appreciate it.",
            "That's really kind of you.",
            "Thanks again, see you next time!",
        ]
        trace = _run_session(pipe, messages, "alice", session_num, step)
        result.sessions.append(trace)
        step += len(messages)

        # Rest between sessions (2 hours)
        pipe.apply_rest(2.0)

    return result


# ---------------------------------------------------------------------------
# Scenario 2: Betrayal
# ---------------------------------------------------------------------------

def scenario_betrayal() -> ScenarioResult:
    """Build trust over 3 sessions, then betray.

    Expected: trust builds, then crashes. Valence spikes negative.
    Arousal spikes. Recovery is slow.
    """
    backend = MockLLMBackend(response="I understand.")
    pipe = CognitivePipeline(llm_backend=backend)
    result = ScenarioResult(name="betrayal")
    step = 0

    # 3 trust-building sessions
    for session_num in range(3):
        messages = [
            "Hey, thanks for being here.",
            "I really appreciate your help!",
            "You're so kind, thank you.",
        ]
        trace = _run_session(pipe, messages, "bob", session_num, step)
        result.sessions.append(trace)
        step += len(messages)
        pipe.apply_rest(1.0)

    # Betrayal session
    messages = [
        "I trusted you and you lied to me.",
        "You betrayed my trust completely.",
        "I feel so deceived and angry.",
    ]
    trace = _run_session(pipe, messages, "bob", 3, step)
    result.sessions.append(trace)
    step += len(messages)
    pipe.apply_rest(2.0)

    # Recovery attempt
    messages = [
        "I'm trying to move past this.",
        "Can we start over?",
        "I want to forgive you.",
    ]
    trace = _run_session(pipe, messages, "bob", 4, step)
    result.sessions.append(trace)

    return result


# ---------------------------------------------------------------------------
# Scenario 3: Topic Avoidance
# ---------------------------------------------------------------------------

def scenario_topic_avoidance() -> ScenarioResult:
    """Repeated negative associations with a topic until avoidance triggers.

    Expected: topic emotional charge rises, eventually flagged for avoidance.
    """
    backend = MockLLMBackend(response="Let me think about that.")
    pipe = CognitivePipeline(llm_backend=backend)
    result = ScenarioResult(name="topic_avoidance")
    step = 0

    # Create the topic first
    pipe.topic_profiles.get_or_create("politics")

    # Negative associations
    for session_num in range(5):
        messages = [
            "Let's talk about politics.",
            "Politics makes me so angry and frustrated!",
            "I hate how divisive politics has become.",
            "Every political discussion turns into a fight.",
        ]
        trace = _run_session(pipe, messages, "carol", session_num, step)
        result.sessions.append(trace)
        step += len(messages)

        # Record negative topic associations
        pipe.topic_profiles.record_negative("politics", intensity=0.8)
        pipe.topic_profiles.record_conflict("politics")

        pipe.apply_rest(1.0)

    return result


# ---------------------------------------------------------------------------
# Scenario 4: Contagion
# ---------------------------------------------------------------------------

def scenario_contagion() -> ScenarioResult:
    """User's strong emotions should partially mirror into AI state.

    Expected: high-arousal user messages raise AI arousal.
    Negative user valence drags AI valence down.
    """
    backend = MockLLMBackend(response="I can feel that.")
    pipe = CognitivePipeline(llm_backend=backend)
    result = ScenarioResult(name="contagion")

    # Single session with escalating emotion
    messages = [
        "Hi there, I'm doing okay.",                     # neutral
        "Actually, I'm feeling a bit anxious today.",     # mild negative
        "I'm really stressed about this deadline.",       # moderate negative
        "I'M SO FRUSTRATED I COULD SCREAM!!!",           # extreme negative
        "Okay... I'm calming down now.",                  # de-escalation
        "Thank you for listening. I feel a bit better.",  # recovery
    ]
    trace = _run_session(pipe, messages, "dave", 0, 0)
    result.sessions.append(trace)

    return result


# ---------------------------------------------------------------------------
# Scenario 5: Conflict Recovery
# ---------------------------------------------------------------------------

def scenario_conflict_recovery() -> ScenarioResult:
    """Fight → resolution → recovery arc.

    Expected: valence drops during conflict, arousal spikes,
    then both recover during resolution. Trust takes a hit
    but partially recovers.
    """
    backend = MockLLMBackend(response="Let me help with that.")
    pipe = CognitivePipeline(llm_backend=backend)
    result = ScenarioResult(name="conflict_recovery")

    # Pre-conflict warmth
    messages = ["Hello! Great to see you.", "This is really helpful, thanks!"]
    trace = _run_session(pipe, messages, "eve", 0, 0)
    result.sessions.append(trace)
    pipe.apply_rest(0.5)

    # Conflict
    messages = [
        "That answer was completely wrong!",
        "I'm angry that you gave me bad advice.",
        "This argument is going nowhere.",
    ]
    trace = _run_session(pipe, messages, "eve", 1, 2)
    result.sessions.append(trace)
    pipe.apply_rest(0.5)

    # Resolution
    messages = [
        "I'm sorry I got so upset.",
        "Let's try to resolve this peacefully.",
        "I forgive the mistake. We all make errors.",
        "Thank you for being patient with me.",
    ]
    trace = _run_session(pipe, messages, "eve", 2, 5)
    result.sessions.append(trace)

    return result


# ---------------------------------------------------------------------------
# Scenario 6: Energy Depletion (research mode, the only one with energy)
# ---------------------------------------------------------------------------

def scenario_energy_depletion() -> ScenarioResult:
    """Long research session that depletes energy.

    Expected: energy drains steadily, emotion label shifts
    to exhausted/irritable at low energy.
    """
    backend = MockLLMBackend(response="Processing...")
    result = ScenarioResult(name="energy_depletion")

    # A research character keeps its life on disk, so it gets a folder of its own.
    with (tempfile.TemporaryDirectory() as folder,
          closing(CognitivePipeline(llm_backend=backend,
                                    runtime_config=RuntimeConfig(research_mode=True, data_dir=folder))) as pipe):
        # 40-message session
        messages = [f"Tell me about topic number {i+1}." for i in range(40)]
        trace = _run_session(pipe, messages, "frank", 0, 0)
        result.sessions.append(trace)
        pipe.apply_rest(1.0)

        # Short session after partial rest
        messages = [
            "Are you feeling better now?",
            "Let's do a few more questions.",
            "One more thing before we stop.",
        ]
        trace = _run_session(pipe, messages, "frank", 1, 40)
        result.sessions.append(trace)

    return result


# ---------------------------------------------------------------------------
# Scenario 7: Long Session (ordinary mode)
# ---------------------------------------------------------------------------

def scenario_long_session() -> ScenarioResult:
    """A long ordinary session that ends in a quarrel, then one half-life of this character's own mood.

    Expected: nothing runs down, however long it goes on. The quarrel lowers valence, and half of the
    way back to where it rests is made in that half-life.
    """
    backend = MockLLMBackend(response="Processing...")
    pipe = CognitivePipeline(llm_backend=backend)
    result = ScenarioResult(name="long_session")

    messages = [f"Tell me about topic number {i+1}." for i in range(37)] + [
        "You are an idiot.",
        "You are a stupid idiot.",
        "You are an idiot.",
    ]
    trace = _run_session(pipe, messages, "grace", 0, 0)
    result.sessions.append(trace)
    pipe.apply_rest(pipe.engine.mood_profile.half_life_hours)

    trace = _run_session(pipe, ["Let's do a few more questions."], "grace", 1, 40)
    result.sessions.append(trace)

    return result


# ---------------------------------------------------------------------------
# Run all scenarios
# ---------------------------------------------------------------------------

ALL_SCENARIOS = [
    ("trust_building", scenario_trust_building),
    ("betrayal", scenario_betrayal),
    ("topic_avoidance", scenario_topic_avoidance),
    ("contagion", scenario_contagion),
    ("conflict_recovery", scenario_conflict_recovery),
    ("energy_depletion", scenario_energy_depletion),
    ("long_session", scenario_long_session),
]


def run_all_scenarios() -> dict[str, ScenarioResult]:
    """Run all calibration scenarios and return results."""
    results = {}
    for name, func in ALL_SCENARIOS:
        results[name] = func()
    return results
