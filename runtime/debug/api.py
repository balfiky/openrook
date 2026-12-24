"""Runtime-aware debug API — session-based inspection.

Replaces the old single-pipeline debug model with live session awareness.
All data is read from the SessionManager — no separate pipeline.

Endpoints:
    GET  /sessions                    — list active sessions
    GET  /sessions/{session_key}/debug    — per-session debug view
    POST /sessions/{session_key}/reset    — evict (digest + persist) a session
"""

from __future__ import annotations

import time
from collections.abc import Callable

from fastapi import Depends, FastAPI, Header, HTTPException, status

from core.policy_versions import PolicyFeature, has_policy_feature
from runtime.debug.explain import explain_turn
from runtime.debug.mental_state import has_energy
from runtime.debug.persona_view import build_persona_view
from runtime.debug.relationship_view import build_relationship_view
from runtime.security import tokens_equal
from runtime.sessions.manager import SessionManager


def create_debug_app(
    session_manager: SessionManager,
    owner_token_getter: Callable[[], str] | None = None,
) -> FastAPI:
    """Build a FastAPI application wired to a live SessionManager."""

    app = FastAPI(title="OpenRook Runtime Debug", version="0.9.0")

    async def require_auth(authorization: str | None = Header(default=None)) -> None:
        expected = str(
            owner_token_getter()
            if owner_token_getter is not None
            else getattr(session_manager.config, "owner_token", "")
        ).strip()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Owner token is not configured",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization.split(" ", 1)[1].strip()
        if not tokens_equal(token, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    # ------------------------------------------------------------------
    # GET /sessions — list active sessions
    # ------------------------------------------------------------------

    @app.get("/sessions", dependencies=[Depends(require_auth)])
    async def list_sessions() -> list[dict]:
        sessions = session_manager.active_sessions
        now = time.time()
        return [
            {
                "session_key": key,
                "rel_key": session.rel_key,
                "user_id": session.user_id,
                "last_activity": session.last_activity,
                "idle_seconds": round(now - session.last_activity, 1),
                "queue_size": session._queue.qsize(),
                "has_debug": session.last_debug is not None,
            }
            for key, session in sessions.items()
        ]

    # ------------------------------------------------------------------
    # GET /sessions/{session_key}/debug — per-session debug view
    # ------------------------------------------------------------------

    @app.get("/sessions/{session_key}/debug", dependencies=[Depends(require_auth)])
    async def session_debug(session_key: str) -> dict:
        sessions = session_manager.active_sessions
        session = sessions.get(session_key)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        pipeline = session.pipeline
        engine = pipeline.engine
        unresolved = engine.active_unresolved()

        result: dict = {
            "session_key": session_key,
            "rel_key": session.rel_key,
            "user_id": session.user_id,
            "last_activity": session.last_activity,
            # Live modulator state
            "modulators": engine.mood(),
            **({} if engine.mood_profile is None else {"mood_profile": engine.mood_profile.to_dict()}),
            "emotion_label": engine.to_emotion_label(),
            # Memory counts
            "memory": {
                "short_term": len(pipeline.short_term),
                "long_term": pipeline.long_term.count(),
                "relationship_events": pipeline.relationship_memory.count_events(session.user_id),
                "open_loops": pipeline.relationship_memory.count_open_loops(session.user_id),
            },
            # Resolution
            "unresolved_count": len(unresolved),
            "unresolved_items": [
                {
                    "id": item.id,
                    "source": item.source,
                    "description": item.description,
                    "intensity": item.intensity,
                    "decay_rate": item.decay_rate,
                    "created_at": item.created_at.isoformat(),
                }
                for item in unresolved
            ],
            # Last turn's full debug snapshot
            "last_turn": (
                _debug_to_dict(session.last_debug, research_mode=bool(getattr(pipeline, "_research_mode", False)))
                if session.last_debug else None
            ),
            "persona_view": build_persona_view(session=session, session_key=session_key),
        }
        return result

    # ------------------------------------------------------------------
    # POST /sessions/{session_key}/reset — evict session
    # ------------------------------------------------------------------

    @app.post("/sessions/{session_key}/reset", dependencies=[Depends(require_auth)])
    async def reset_session(session_key: str) -> dict:
        from interface.routes_study import record_testing_action

        sessions = session_manager.active_sessions
        if session_key not in sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        await session_manager.evict_session(session_key)
        entry_id = ""
        cfg = getattr(session_manager, "config", None)
        if cfg is not None and getattr(cfg, "data_dir", ""):
            entry_id = record_testing_action(
                cfg,
                "session_reset",
                {"session_key": session_key, "surface": "debug_api"},
                use_override=False,
            )
        return {"status": "evicted", "session_key": session_key, "recorded_entry_id": entry_id}

    return app


# ---------------------------------------------------------------------------
# Debug-state serialization (preserves existing OpenRook debug fields)
# ---------------------------------------------------------------------------

def _uses_legacy_frame(debug, *, research_mode: bool = False) -> bool:
    """Pre-1.7 decisions and research debug states without a decision keep the legacy frame shape."""
    decision = getattr(debug, "turn_decision", None)
    if decision is not None:
        version = str(getattr(decision, "policy_version", "") or "")
        if version:
            return not has_policy_feature(version, PolicyFeature.PER_PART_OPENNESS)
    return bool(research_mode or getattr(debug, "_research_mode", False) or getattr(debug, "research_mode", False))


def is_taken_up(result) -> bool:
    """A learning receipt that says the material was accepted for a later wake, still unread."""
    return result.tool_name == "learning.intake" and result.metadata.get("intake_status") == "taken_up"


def _debug_to_dict(debug, *, research_mode: bool = False) -> dict:
    """Convert a DebugState to a JSON-serializable dict.

    Mirrors the field set from the v1/v2 debug dashboard so existing
    tooling and inspection workflows keep working. A moment without energy
    (``has_energy``) names none, and carries the profile of its mood instead.
    """
    d: dict = {}
    energy = has_energy(debug, research_mode=research_mode)

    def kept(mood: dict) -> dict:
        return mood if energy else {name: value for name, value in mood.items() if name != "energy"}

    # Basics
    d["user_message"] = debug.user_message
    d["user_id"] = debug.user_id
    d["timestamp"] = debug.timestamp

    # Contagion
    d["detected_emotion"] = (
        {"arousal": debug.detected_emotion.arousal, "valence": debug.detected_emotion.valence}
        if debug.detected_emotion else None
    )

    # Appraisal
    legacy_frame = _uses_legacy_frame(debug, research_mode=research_mode)
    d["appraisal_frame"] = (
        debug.appraisal_frame.to_dict(legacy=legacy_frame) if getattr(debug, "appraisal_frame", None) else None
    )
    # Whether the model's reading of the message was obtained ("model") or not ("unavailable").
    d["reading"] = dict(getattr(debug, "reading", None) or {})

    # Context switch
    d["baseline_shift_applied"] = kept(debug.baseline_shift_applied)

    # Event classification
    d["event_classified"] = debug.event_classified
    d["event_intensity"] = debug.event_intensity
    d["is_spike"] = debug.is_spike
    d["modulator_snapshot"] = kept(debug.modulator_snapshot)
    if not energy:
        d["mood_profile"] = dict(debug.mood_profile)

    # Memory retrieval
    d["retrieved_memories"] = [
        {"summary": m.summary, "valence": m.emotional_valence, "spike": m.spike,
         "activation": round(m.activation, 3)}
        for m in debug.retrieved_memories
    ]
    d["semantic_memories"] = [
        {
            "kind": m.kind,
            "summary": m.summary,
            "topic": m.topic,
            "source": m.source,
            "score": m.score,
        }
        for m in getattr(debug, "semantic_memories", [])
    ]
    d["life_history_context"] = getattr(debug, "life_history_context", {}) or {}
    life_influence = getattr(debug, "life_influence", None)
    d["life_influence"] = life_influence.to_dict() if life_influence else {}
    d["life_influence_effects"] = getattr(debug, "life_influence_effects", {}) or {}
    d["explanation"] = explain_turn(debug, research_mode=research_mode)
    d["relationship_view"] = build_relationship_view(debug, research_mode=research_mode)
    d["persona_view"] = build_persona_view(debug, research_mode=research_mode)
    d["skill_context"] = getattr(debug, "skill_context", {}) or {}
    d["relationship_context"] = (
        debug.relationship_context.to_dict()
        if getattr(debug, "relationship_context", None)
        else None
    )
    d["relationship_context_after_turn"] = (
        debug.relationship_context_after_turn.to_dict()
        if getattr(debug, "relationship_context_after_turn", None)
        else None
    )

    # Profiles
    d["person_profile"] = (
        {
            "person_id": debug.person_profile.person_id,
            "trust": debug.person_profile.trust,
            "interaction_count": debug.person_profile.interaction_count,
        }
        if debug.person_profile else None
    )
    d["self_profile"] = (
        {
            "strengths": debug.self_profile.strengths,
            "flaws": debug.self_profile.flaws,
            "triggers": debug.self_profile.triggers,
            "dissonance": debug.self_profile.dissonance,
        }
        if debug.self_profile else None
    )
    d["topic_profiles"] = [
        {"topic": t.topic, "charge": t.emotional_charge, "avoidance": t.avoidance}
        for t in debug.topic_profiles
    ]

    # Contradiction flags
    d["contradiction_flags"] = debug.contradiction_flags

    # Response strategy
    d["response_strategy"] = getattr(debug, "response_strategy", "") or ""
    strategy_trace = getattr(debug, "strategy_trace", None)
    d["strategy_trace"] = strategy_trace.to_dict() if strategy_trace else None
    d["affect_state"] = (
        debug.affect_state.to_dict()
        if getattr(debug, "affect_state", None)
        else None
    )
    d["agency_decision"] = (
        debug.agency_decision.to_dict()
        if getattr(debug, "agency_decision", None)
        else None
    )
    d["autonomy_level"] = getattr(debug, "autonomy_level", "") or ""

    # Generation
    d["response"] = debug.response
    d["self_check_passed"] = debug.self_check_passed
    d["self_check_issues"] = debug.self_check_issues
    d["social_state"] = debug.social_state
    d["turn_decision"] = debug.turn_decision.to_dict() if debug.turn_decision else None
    d["expression_reviews"] = debug.expression_reviews
    d["expression_excision"] = debug.expression_excision
    d["expression_delivery"] = debug.expression_delivery
    d["delivery_outcome"] = debug.delivery_outcome
    d["residual_semantic_risk"] = debug.residual_semantic_risk
    d["short_replies"] = debug.short_replies
    d["grounding_outcome"] = debug.grounding_outcome
    d["dignity_outcome"] = debug.dignity_outcome
    d["dignity_issues"] = debug.dignity_issues
    d["correction_note"] = debug.correction_note
    d["generation_attempts"] = debug.generation_attempts

    # A research moment that measured none has 0.
    if energy:
        d["energy_after"] = 0.0 if research_mode and debug.energy_after is None else debug.energy_after
    d["emotion_label"] = debug.emotion_label

    # v2: Inner dialogue
    trace = debug.dialogue_trace
    if trace:
        d["dialogue_trace"] = {
            "rounds": [
                {
                    "round_number": r.round_number,
                    "fast_path_candidate": r.fast_path_candidate,
                    "slow_path_evaluation": r.slow_path_evaluation,
                    "slow_path_approved": r.slow_path_approved,
                    "objection_reason": r.objection_reason,
                    "revision_notes": r.revision_notes,
                }
                for r in trace.rounds
            ],
            "final_candidate": trace.final_candidate,
            "total_llm_calls": trace.total_llm_calls,
            "reached_deadlock": trace.reached_deadlock,
            "deadlock_resolution": trace.deadlock_resolution,
            "dominant_path": trace.dominant_path,
            "tension_level": trace.tension_level,
        }
    else:
        d["dialogue_trace"] = None

    # v2: Resolution
    d["unresolved_count"] = debug.unresolved_count
    d["unresolved_items"] = [
        {
            "id": item.id,
            "source": item.source,
            "description": item.description,
            "intensity": item.intensity,
            "decay_rate": item.decay_rate,
            "created_at": item.created_at.isoformat(),
        }
        for item in (debug.unresolved_items or [])
    ]

    # Agentic tools
    tt = debug.tool_trace
    if tt:
        d["tool_trace"] = {
            "proposed_intents": [
                {
                    "tool_name": i.tool_name,
                    "arguments": i.arguments,
                    "reason": i.reason,
                    "expected_outcome": i.expected_outcome,
                    "urgency": i.urgency,
                    "risk_tolerance": i.risk_tolerance,
                    "autonomy_bias": i.autonomy_bias,
                    "clarification_threshold": i.clarification_threshold,
                    "persistence_drive": i.persistence_drive,
                    "confidence": i.confidence,
                }
                for i in tt.proposed_intents
            ],
            "final_decision": (
                {
                    "decision": tt.final_decision.decision,
                    "rationale": tt.final_decision.rationale,
                }
                if tt.final_decision else None
            ),
            "executed_results": [
                {
                    "tool_name": r.tool_name,
                    "success": None if is_taken_up(r) else r.success,
                    **({"outcome": "taken_up"} if is_taken_up(r) else {}),
                    "error": r.error,
                    "latency_ms": r.latency_ms,
                    "side_effect_summary": r.side_effect_summary,
                    "output": r.output,
                    "metadata": r.metadata,
                }
                for r in tt.executed_results
            ],
            "observations": [
                {
                    "summary": o.summary,
                    "emotional_delta": kept(o.emotional_delta),
                    "certainty_delta": o.certainty_delta,
                    "resolution_delta": o.resolution_delta,
                    "self_observation": o.self_observation,
                    "continue_tool_loop": o.continue_tool_loop,
                }
                for o in tt.observations
            ],
            "loop_count": tt.loop_count,
        }
    else:
        d["tool_trace"] = None

    # Task trace (Phase 7)
    tt_task = getattr(debug, "task_trace", None)
    if tt_task and tt_task.plan:
        plan = tt_task.plan
        d["task_trace"] = {
            "plan": {
                "id": plan.id,
                "goal": plan.goal,
                "status": plan.status.value if hasattr(plan.status, "value") else str(plan.status),
                "steps": [
                    {
                        "id": s.id,
                        "tool_name": s.tool_name,
                        "description": s.description,
                        "status": s.status.value if hasattr(s.status, "value") else str(s.status),
                        "success": s.result.success if s.result else None,
                        "error": s.result.error if s.result and not s.result.success else None,
                    }
                    for s in plan.steps
                ],
                "steps_completed": plan.steps_completed,
                "steps_failed": plan.steps_failed,
                "current_step_index": plan.current_step_index,
                "persistence_drive": plan.persistence_drive,
            },
            "steps_executed": tt_task.steps_executed,
            "steps_succeeded": tt_task.steps_succeeded,
            "steps_failed": tt_task.steps_failed,
            "total_latency_ms": tt_task.total_latency_ms,
            "continued_after_failure": tt_task.continued_after_failure,
            "plan_outcome": tt_task.plan_outcome,
        }
    else:
        d["task_trace"] = None

    # Agentic tools: compact summary for quick inspection
    d["tool_summary"] = _build_tool_summary(debug)

    av = debug.action_variables
    d["action_variables"] = (
        {
            "risk_tolerance": av.risk_tolerance,
            "action_urgency": av.action_urgency,
            "clarification_threshold": av.clarification_threshold,
            "persistence_drive": av.persistence_drive,
            "autonomy_bias": av.autonomy_bias,
        }
        if av else None
    )

    # Tool memory effects (Phase 3)
    tme = debug.tool_memory_effects
    d["tool_memory_effects"] = (
        {
            "short_term_recorded": tme.short_term_recorded,
            "long_term_written": tme.long_term_written,
            "long_term_summary": tme.long_term_summary,
            "self_observations": tme.self_observations,
            "unresolved_items_created": tme.unresolved_items_created,
            "operational_issues": tme.operational_issues,
            "trust_delta": tme.trust_delta,
        }
        if tme else None
    )

    # Proactive behavior
    pt = getattr(debug, "proactive_trace", None)
    if pt:
        d["proactive_trace"] = {
            "triggers_found": [
                {
                    "source": t.source.value if hasattr(t.source, "value") else str(t.source),
                    "description": t.description,
                    "intensity": t.intensity,
                    "item_id": t.item_id,
                }
                for t in pt.triggers_found
            ],
            "action_taken": (
                {
                    "action_type": pt.action_taken.action_type,
                    "message": pt.action_taken.message,
                    "rationale": pt.action_taken.rationale,
                    "trigger_source": (
                        pt.action_taken.trigger.source.value
                        if hasattr(pt.action_taken.trigger.source, "value")
                        else str(pt.action_taken.trigger.source)
                    ),
                }
                if pt.action_taken else None
            ),
            "suppressed_reasons": pt.suppressed_reasons,
            "limits_applied": pt.limits_applied,
            "life_influence_score_deltas": getattr(pt, "life_influence_score_deltas", {}),
            "idle_seconds": pt.idle_seconds,
            "proactive_count": pt.proactive_count,
            "timestamp": pt.timestamp,
        }
    else:
        d["proactive_trace"] = None

    # Timing
    d["stage_timings_ms"] = debug.stage_timings_ms
    d["llm_calls"] = debug.llm_calls

    return d


def _build_tool_summary(debug) -> dict | None:
    """Build a compact tool-activity summary for quick inspection.

    Returns None when no tool activity occurred this turn.
    """
    tt = debug.tool_trace
    if tt is None:
        return None

    executed = tt.executed_results
    if not executed and not tt.proposed_intents:
        return None

    last = executed[-1] if executed else None
    return {
        "tool_used": len(executed) > 0,
        "tools_executed": len(executed),
        "last_tool_name": last.tool_name if last else None,
        "last_tool_success": None if last is None or is_taken_up(last) else last.success,
        "decision": tt.final_decision.decision if tt.final_decision else None,
        "loop_count": tt.loop_count,
    }
