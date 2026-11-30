"""The record of an own moment, in the shape the debug view and the evaluations read.

Whether the character does something of its own is decided by
``core.willingness.decide`` over the options ``core.own_life`` builds from its
agenda. This module decides nothing. It holds no threshold, no trigger rule and
no text for the character to say: it only restates a made decision as a
``ProactiveTrace``.
"""

from __future__ import annotations

from core.own_life import FOLLOW_UP, GOAL, PLAN, action_of, matter_of
from core.types import ProactiveAction, ProactiveTrace, ProactiveTrigger, ProactiveTriggerSource
from core.willingness import TurnDecision

_SOURCES = {PLAN: ProactiveTriggerSource.PENDING_TASK, FOLLOW_UP: ProactiveTriggerSource.COMMITMENT,
            GOAL: ProactiveTriggerSource.SKILL_WANT}


def trace_of(decision: TurnDecision, matters=()) -> ProactiveTrace:
    """What was on the agenda and what the decision selected, as a trace. Nothing is chosen here."""
    triggers = {m.id: ProactiveTrigger(_SOURCES.get(m.kind, ProactiveTriggerSource.UNRESOLVED_ITEM),
                                       m.content, m.strength, m.id) for m in matters}
    trace = ProactiveTrace(triggers_found=list(triggers.values()))
    trace.limits_applied = {"options": [proposal.id for proposal in decision.proposals],
                            "utilities": dict(decision.proposal_utilities)}
    chosen = decision.selected_intention
    action = action_of(decision)
    if chosen is None or action in {"nothing", "rest"}:
        trace.suppressed_reasons.append(f"The decision selected {action}")
        return trace
    matter = matter_of(chosen)
    trigger = triggers.get(matter) or ProactiveTrigger(ProactiveTriggerSource.UNRESOLVED_ITEM, chosen.content,
                                                       chosen.character_value, matter)
    kind = "continue_task" if trigger.source == ProactiveTriggerSource.PENDING_TASK else (
        "follow_up" if action == "contact" else "suggest")
    trace.action_taken = ProactiveAction(action_type=kind, trigger=trigger, message=chosen.content,
                                         rationale=chosen.reason)
    return trace
