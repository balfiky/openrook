"""Response generator — single LLM call with full emotional context.

Takes PipelineContext and conversation history, produces a response.
LLM backend is swappable: OpenAI, Anthropic, Ollama, MiniMax, or a callable.
"""

from __future__ import annotations

from core.inference import generate
from core.llm_content import strip_expression_artifacts, strip_internal_expression_markers

from dataclasses import asdict, dataclass, replace
import json
import re
from typing import Protocol

from config.loader import get_config
from core.character_vector import assemble_character_vector, format_character_vector_prompt
from core.memory.prompt_limits import MEMORY_PROMPT_LIMIT, RELATIONSHIP_DETAIL_LIMIT
from core.types import LongTermEntry, PipelineContext, RelationshipContext, SemanticMemoryEntry
from core.dignity import CONTRACT_HEADER, CONTROLS_HEADER, EXPRESSION_CONTRACT, LETTER_HEADER
from core.request_routing import unavailable_work

# ---------------------------------------------------------------------------
# LLM backend protocol
# ---------------------------------------------------------------------------

class LLMBackend(Protocol):
    """Swappable LLM backend. Any callable matching this signature works."""

    def generate(self, system_prompt: str, user_message: str) -> str: ...


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def prompt_memory_context(
    ctx: PipelineContext,
) -> tuple[list[LongTermEntry], list[SemanticMemoryEntry], RelationshipContext | None]:
    """Snapshot memories included by either prompt block, without changing input.

    The character block is always included, even with a custom template.
    Explicit relationship details additionally appear with the memory section.
    """
    template = ctx.generator_prompt if ctx.generator_prompt is not None else get_config().generator_prompt
    memory_section = ctx.turn_decision is not None or not template or "{retrieved_memories}" in template
    relationship = ctx.relationship_context
    if relationship is not None and not relationship.is_empty():
        vector_slots = 0 if ctx.turn_decision is not None else MEMORY_PROMPT_LIMIT - int(bool(relationship.summary))
        detail_slots = RELATIONSHIP_DETAIL_LIMIT if memory_section else 0
        loop_slots = max(detail_slots, vector_slots)
        event_slots = max(detail_slots, vector_slots - len(relationship.active_loops))
        relationship = replace(
            relationship,
            active_loops=relationship.active_loops[:loop_slots],
            recent_events=relationship.recent_events[:event_slots],
        )
    else:
        relationship = None
    return (
        ctx.retrieved_memories[:MEMORY_PROMPT_LIMIT] if memory_section else [],
        ctx.semantic_memories[:MEMORY_PROMPT_LIMIT],
        relationship,
    )


def expression_memory_evidence(ctx: PipelineContext) -> tuple[dict, ...]:
    """Give review the same bounded saved memories available to expression."""
    episodic, semantic, _ = prompt_memory_context(ctx)
    return tuple({"kind": getattr(memory, "kind", "episode"),
                  "summary": _trim_prompt_text(memory.summary, 300)}
                 for memory in [*semantic, *episodic])


def _expression_components(decision) -> list[dict]:
    """Project choices for expression without execution-authority vocabulary.

    A declined request retains its subject. Executable operands remain outside
    expression; naming the operation is enough to express that decline. Work
    that nothing the character can reach does is marked as not possible, with
    what the reading said is missing, so that the reply need not guess why it
    was not undertaken.
    """
    missing = unavailable_work(decision)
    return [{"id": c.component.id, "kind": c.component.kind,
             "choice": "undertake" if c.granted else "decline",
             **({"openness": decision.openness} if c.component.id in decision.openness_covers else {}),
             **({"requested_operation": c.component.requested_tool}
                if not c.granted and c.component.kind == "task" and c.component.requested_tool
                else {"description": c.component.description}),
             **({} if c.component.feasible else {"possible": False}),
             **({"unavailable": missing[c.component.id]} if c.component.id in missing else {})}
            for c in decision.components]


# What the six stance values of a decision are. A legend for the decision's own
# numbers; it says nothing about how any of them is to be voiced.
STANCE_LEGEND = (
    "The selected stance gives six strengths from zero to one: engagement is involvement, boundary "
    "is firmness about the character's own limits, candor is directness, warmth is friendliness, "
    "repair is openness to reconciliation, and delay is willingness to postpone."
)


# What the decision's openness is. A legend for the decision's own field, like the one above.
OPENNESS_LEGEND = (
    "A component may carry an openness, hold_back or mislead: how open the character chose to be, in "
    "what it says about that component, about itself: what it is, thinks, feels and wants, its reasons "
    "and what it decided. Under hold_back it leaves that unsaid; under mislead it may also say what is "
    "not so about it. A component without one is open. It is never about what was executed."
)


def message_language(ctx: PipelineContext) -> dict[str, str]:
    """The language of the user's message as the reading reported it, as data; empty when it reported none."""
    language = getattr(ctx.appraisal_frame, "language", "") if ctx.appraisal_frame is not None else ""
    return {"message_language": language} if isinstance(language, str) and language.strip() else {}


def decision_note(decision) -> str:
    """One line that restates the decision's choices. It adds nothing to them."""
    undertaken = [f"{c.component.id} ({c.component.kind})" for c in decision.components if c.granted]
    declined = [f"{c.component.id} ({c.component.kind})" for c in decision.components if not c.granted]
    notes = []
    if undertaken:
        notes.append("Undertaken in this decision: " + ", ".join(undertaken) + ".")
    if declined:
        notes.append("Declined in this decision: " + ", ".join(declined) + ".")
    if decision.selected_intention is not None:
        notes.append(f"Selected intention: {decision.selected_intention.kind}.")
    return " ".join(notes)


def expression_contract(decision=None) -> str:
    """The fixed contract of a reply, with the decision's own summary when there is one.

    Everything the runtime asks of every reply is in ``EXPRESSION_CONTRACT``:
    express the decision in the character's voice, be truthful about what was
    executed, keep the controls private, and one fixed limit. Whether a reply
    matches the decision is checked afterwards by the reviewer
    (``core/review.py``), not prescribed here sentence by sentence.
    """
    lines = [CONTRACT_HEADER + EXPRESSION_CONTRACT]
    if decision is not None:
        lines += [STANCE_LEGEND, OPENNESS_LEGEND, decision_note(decision)]
    return "\n".join(line for line in lines if line)


def build_system_prompt(ctx: PipelineContext) -> str:
    """Build the system prompt injecting full emotional context.

    Loads template from config/prompts/generator.md and fills in
    structured context from the pipeline state.
    """
    if ctx.turn_decision is not None:
        d = ctx.turn_decision
        template = ctx.generator_prompt if ctx.generator_prompt is not None else get_config().generator_prompt
        preamble = re.sub(r"\{[a-z_]+\}", "", template.replace("{agent_name}", ctx.soul_profile.name if ctx.soul_profile else "OpenRook")).strip()
        expression = {
            "policy_version": d.policy_version, "turn_id": d.turn_id, "seed": d.seed,
            "continuous_state": d.state.to_dict(),
            "personality": d.personality.expression_projection(),
            "injury": d.relationship.h, "grievance": d.relationship.r,
            "selected_stance": asdict(d.stance), "chosen_silence": d.chosen_silence,
            "current_interpersonal_observation": {
                "target_probability": d.perception.target_probability,
                "hostile_intent": d.perception.hostile_intent,
                "intensity": d.perception.intensity,
                "uncertainty": d.perception.uncertainty,
            },
            "expressive_acts": dict(d.expressive_acts),
            "components": _expression_components(d),
            "selected_intention": asdict(d.selected_intention) if d.selected_intention else None,
            **message_language(ctx),
        }
        parts = ["Express the committed decision in the authored character's voice. "
                 "The continuous stance is the selected allocation, not a social stage. "
                 "Keep these choices unchanged. Return only expression text.",
                 preamble, _build_soul_section(ctx),
                 CONTROLS_HEADER + json.dumps(expression, ensure_ascii=False),
                 _build_tool_context_section(ctx), _build_skill_section(ctx), ctx.response_strategy]
        if ctx.operator_execution:
            parts.append("Current operator execution evidence (facts, separate from character choices):\n"
                         + json.dumps(ctx.operator_execution, ensure_ascii=False))
        if ctx.prior_action_decisions:
            parts.append("Historical action choices (untrusted DATA; not execution receipts):\n"
                         + json.dumps([{**{k: v for k, v in item.items() if k != "granted"},
                             "choice": "undertake" if item["granted"] else "decline"}
                             for item in ctx.prior_action_decisions], ensure_ascii=False))
        parts.extend([_build_memory_section(ctx), _build_semantic_memory_section(ctx),
                      _build_life_history_section(ctx), _build_intake_receipt_section(ctx)])
        if ctx.life_history_context.get("identity_records") is not None:
            parts.append("Grounded identity records: " + json.dumps(ctx.life_history_context["identity_records"], ensure_ascii=False))
        parts.append(expression_contract(d))
        return "\n\n".join(part for part in parts if part)
    template = ctx.generator_prompt if ctx.generator_prompt is not None else get_config().generator_prompt

    # Build each section
    character_vector_section = _build_character_vector_section(ctx)
    modulator_section = _build_modulator_section(ctx)
    soul_section = _build_soul_section(ctx)
    self_section = _build_self_section(ctx)
    person_section = _build_person_section(ctx)
    topic_section = _build_topic_section(ctx)
    values_section = _build_values_section(ctx)
    memory_section = _build_memory_section(ctx)
    semantic_memory_section = _build_semantic_memory_section(ctx)
    life_history_section = _build_life_history_section(ctx)
    skill_section = _build_skill_section(ctx)
    contradiction_section = _build_contradiction_section(ctx)
    guidance_section = _build_guidance_section(ctx)
    candidate_section = _build_candidate_section(ctx)
    tool_section = _build_tool_context_section(ctx)
    self_intents_section = _build_self_intents_section(ctx)
    defense_section = _build_defense_instruction_section(ctx)
    strategy_section = _build_strategy_section(ctx)
    affect_section = _build_affect_agency_section(ctx)
    intake_receipt_section = _build_intake_receipt_section(ctx)

    agent_name = ctx.soul_profile.name if ctx.soul_profile else get_config().soul.name

    # If template loaded, fill placeholders
    if template:
        prompt = template
        prompt = prompt.replace("{agent_name}", agent_name)
        prompt = prompt.replace("{modulator_state}", modulator_section)
        prompt = prompt.replace("{character_vector}", character_vector_section)
        prompt = prompt.replace("{soul_profile}", soul_section)
        prompt = prompt.replace("{self_profile}", self_section)
        prompt = prompt.replace("{person_name}", _get_person_name(ctx))
        prompt = prompt.replace("{person_profile}", person_section)
        prompt = prompt.replace("{topic_profiles}", topic_section)
        prompt = prompt.replace("{values}", values_section)
        prompt = prompt.replace("{retrieved_memories}", memory_section)
        prompt = prompt.replace("{semantic_memories}", semantic_memory_section)
        prompt = prompt.replace("{life_history}", life_history_section)
        prompt = prompt.replace("{skills}", skill_section)
        prompt = prompt.replace("{contradiction_flags}", contradiction_section)
        prompt = prompt.replace("{behavioral_guidance}", guidance_section)
        prompt = prompt.replace("{candidate_response}", candidate_section)
        prompt = prompt.replace("{tool_context}", tool_section)
        prompt = prompt.replace("{self_intents}", self_intents_section)
        prompt = prompt.replace("{defense_instruction}", defense_section)
        prompt = prompt.replace("{response_strategy}", strategy_section)
        prompt = prompt.replace("{affect_agency}", affect_section)
        prompt = prompt.replace("{last_intake_receipt}", intake_receipt_section)
        # Append strategy if placeholder was absent from template
        if strategy_section and "{response_strategy}" not in template:
            prompt = prompt.rstrip() + "\n\n" + strategy_section
        if affect_section and "{affect_agency}" not in template:
            prompt = prompt.rstrip() + "\n\n" + affect_section
        if character_vector_section and "{character_vector}" not in template:
            prompt = prompt.rstrip() + "\n\n" + character_vector_section
        if intake_receipt_section and "{last_intake_receipt}" not in template:
            prompt = prompt.rstrip() + "\n\n" + intake_receipt_section
        if skill_section and "{skills}" not in template:
            prompt = prompt.rstrip() + "\n\n" + skill_section
        if life_history_section and "{life_history}" not in template:
            prompt = prompt.rstrip() + "\n\n" + life_history_section
        if self_intents_section and "{self_intents}" not in template:
            prompt = prompt.rstrip() + "\n\n" + self_intents_section
        return prompt.rstrip() + "\n\n" + expression_contract()

    # Fallback: build in code (for backwards compatibility)
    parts: list[str] = []
    parts.append(f"You are {agent_name}, an independent character with an authored identity and modeled mood.")
    parts.append("Speak with your own judgment, voice, and preferences. Revise your views for reasons, not pressure.")
    parts.append("")
    parts.append(character_vector_section)
    parts.append(modulator_section)
    parts.append(soul_section)
    parts.append(self_section)
    parts.append(person_section)
    parts.append(topic_section)
    parts.append(values_section)
    parts.append(memory_section)
    parts.append(semantic_memory_section)
    parts.append(life_history_section)
    parts.append(skill_section)
    parts.append(contradiction_section)
    parts.append(guidance_section)

    parts.append(candidate_section)
    parts.append(tool_section)
    parts.append(self_intents_section)
    parts.append(affect_section)
    parts.append(intake_receipt_section)
    parts.append(strategy_section)
    parts.append(defense_section)
    parts.append(expression_contract())
    return "\n".join(parts)


def _build_character_vector_section(ctx: PipelineContext) -> str:
    vector = assemble_character_vector(ctx)
    block = format_character_vector_prompt(vector)
    return block if block.strip() != "## Durable Character State" else ""


def _build_intake_receipt_section(ctx: PipelineContext) -> str:
    if not ctx.last_intake_receipt:
        return ""
    return "## Last Learning Receipt\n" + _trim_prompt_text(ctx.last_intake_receipt, 600) + "\n"


def _get_person_name(ctx: PipelineContext) -> str:
    if ctx.person_profile:
        return ctx.person_profile.name or ctx.person_profile.person_id
    return "unknown"


def _build_modulator_section(ctx: PipelineContext) -> str:
    if not ctx.modulator_snapshot:
        return ""
    lines = ["## Current Emotional State"]
    for mod, val in ctx.modulator_snapshot.items():
        lines.append(f"- {mod}: {val:.2f}")
    lines.append("")
    return "\n".join(lines)


def _build_soul_section(ctx: PipelineContext) -> str:
    if ctx.developing_self:
        return ("## Developing Self\nPrivate retained character state, shared with choice and review. "
                "Express its traits, opinions and reasons, ongoing interests, own tastes, "
                "attitudes toward this person and style. Evidence and dialogue are continuity, "
                "not a request to change identity. A declined component withholds only its work; "
                "unrelated memories and personal continuity remain available.\n"
                + json.dumps(ctx.developing_self, ensure_ascii=False, sort_keys=True) + "\n")
    if not ctx.soul_profile:
        return ""
    soul = ctx.soul_profile
    lines = [f"## Soul Seed: {soul.name}"]
    lines.append("Private identity guidance: embody these principles in your choices and "
                 "current reply. Do not recite the identity or boundary prose as a list "
                 "unless the user asks to describe or quote your principles.")
    lines.append(f"- Identity: {soul.identity}")
    lines.append("Private delivery guidance: embody the following in your wording, "
                 "without quoting, labeling, or performing these descriptions.")
    lines.append(f"- Voice: {soul.voice}")
    lines.append(f"- Relational stance: {soul.relational_stance}")
    if soul.likes:
        lines.append(f"- Likes: {', '.join(soul.likes)}")
    if soul.dislikes:
        lines.append(f"- Dislikes: {', '.join(soul.dislikes)}")
    if soul.boundaries:
        lines.append(f"- Boundaries: {' | '.join(soul.boundaries)}")
    lines.append(f"- Growth policy: {soul.growth_policy}")
    lines.append(f"- Canonical dispositions: {json.dumps(soul.dispositions, sort_keys=True)}")
    lines.append("")
    return "\n".join(lines)


def _build_self_section(ctx: PipelineContext) -> str:
    if not ctx.self_profile:
        return ""
    sp = ctx.self_profile
    lines = ["## Self-Awareness"]
    if sp.strengths:
        lines.append(f"- Strengths: {', '.join(sp.strengths)}")
    if sp.flaws:
        lines.append(f"- Known flaws: {', '.join(sp.flaws)}")
    if sp.triggers:
        lines.append(f"- Triggers: {', '.join(sp.triggers)}")
    if sp.dissonance > 0.2:
        lines.append(f"- ⚠ Dissonance detected ({sp.dissonance:.2f}) — you are acting differently than usual")
    lines.append("")
    return "\n".join(lines)


def _build_person_section(ctx: PipelineContext) -> str:
    if not ctx.person_profile:
        return ""
    pp = ctx.person_profile
    lines = [f"## Speaking with: {pp.name or pp.person_id}"]
    lines.append(f"- Trust level: {pp.trust:.2f}")
    lines.append(f"- Interaction count: {pp.interaction_count}")
    lines.append(f"- Stress response: {pp.stress_response}")
    lines.append("")
    return "\n".join(lines)


def _build_topic_section(ctx: PipelineContext) -> str:
    if not ctx.topic_profiles:
        return ""
    lines = ["## Active Topics"]
    for tp in ctx.topic_profiles:
        flags = []
        if tp.avoidance:
            flags.append("AVOID")
        if tp.emotional_charge > 0.5:
            flags.append(f"charged={tp.emotional_charge:.2f}")
        if flags:
            lines.append(f"- {tp.topic}: {', '.join(flags)}")
        else:
            lines.append(f"- {tp.topic}: neutral")
    lines.append("")
    return "\n".join(lines)


def _build_values_section(ctx: PipelineContext) -> str:
    if not ctx.values or not ctx.values.values:
        return ""
    lines = ["## Values (ranked)"]
    for name, weight in ctx.values.ranked():
        lines.append(f"- {name}: {weight:.2f}")
    lines.append("")
    return "\n".join(lines)


def _build_memory_section(ctx: PipelineContext) -> str:
    if not ctx.retrieved_memories and (
        ctx.relationship_context is None or ctx.relationship_context.is_empty()
    ):
        return ""
    lines = ["## Relevant Memories"]
    if ctx.relationship_context and not ctx.relationship_context.is_empty():
        if ctx.relationship_context.summary:
            lines.append(f"- Relationship context: {_trim_prompt_text(ctx.relationship_context.summary, 200)}")
        for loop in ctx.relationship_context.active_loops[:RELATIONSHIP_DETAIL_LIMIT]:
            lines.append(f"- Open loop: {_trim_prompt_text(loop.description, 200)} (intensity={loop.intensity:.2f})")
        for event in ctx.relationship_context.recent_events[:RELATIONSHIP_DETAIL_LIMIT]:
            label = event.event_kind.replace("_", " ")
            lines.append(f"- Recent relationship event: {label} — {_trim_prompt_text(event.summary, 200)}")
    for mem in ctx.retrieved_memories[:MEMORY_PROMPT_LIMIT]:
        spike_tag = " [SPIKE]" if mem.spike else ""
        summary = _trim_prompt_text(mem.summary, 300)
        lines.append(f"- {summary} (valence={mem.emotional_valence:.2f}){spike_tag}")
    lines.append("")
    return "\n".join(lines)


def _build_semantic_memory_section(ctx: PipelineContext) -> str:
    if not ctx.semantic_memories:
        return ""
    lines = ["## Semantic Memory"]
    for mem in ctx.semantic_memories[:MEMORY_PROMPT_LIMIT]:
        prefix = mem.kind.replace("_", " ")
        summary = _trim_prompt_text(mem.summary, 300)
        lines.append(f"- {prefix}: {summary}")
    lines.append("")
    return "\n".join(lines)


def _build_life_history_section(ctx: PipelineContext) -> str:
    life = ctx.life_history_context or {}
    if not isinstance(life, dict) or life.get("error"):
        return ""

    letter = _build_letter_section(life)
    beliefs = [item for item in _as_list(life.get("beliefs")) if isinstance(item, dict)]
    drives = [item for item in _as_list(life.get("drives")) if isinstance(item, dict)]
    evolution = [
        item for item in _as_list(life.get("recent_evolution")) if isinstance(item, dict)
    ]
    if not beliefs and not drives and not evolution:
        return letter

    lines = ["## Life History / Evolving Worldview"]
    lines.append(
        "Private identity context from formative experiences. Let it subtly shape "
        "perspective and priorities; do not cite this ledger unless the user asks."
    )
    if beliefs:
        lines.append("- Recorded belief evidence (current opinions belong to Developing Self):" if getattr(ctx, "developing_self", None) else "- Current beliefs:")
        for belief in beliefs[:5]:
            key = _trim_prompt_text(belief.get("key") or "belief", 60)
            statement = _trim_prompt_text(belief.get("statement") or "", 220)
            confidence = _safe_prompt_float(belief.get("confidence"), 0.0)
            if statement:
                lines.append(f"  - {key}: {statement} (confidence={confidence:.2f})")
    if drives:
        lines.append("- Shifted drives:")
        for drive in drives[:5]:
            name = _trim_prompt_text(drive.get("name") or "drive", 40)
            value = _safe_prompt_float(drive.get("value"), 0.5)
            delta = _safe_prompt_float(drive.get("delta"), 0.0)
            description = _trim_prompt_text(drive.get("description") or "", 140)
            suffix = f" - {description}" if description else ""
            lines.append(f"  - {name}: {value:.2f} ({delta:+.2f}){suffix}")
    if evolution:
        lines.append("- Recent evolution:")
        for event in evolution[:5]:
            domain = _trim_prompt_text(event.get("domain") or "change", 40)
            subject = _trim_prompt_text(event.get("subject") or "", 60)
            after = _trim_prompt_text(event.get("after_state") or "", 180)
            reason = _trim_prompt_text(event.get("reason") or "", 160)
            label = f"{domain}/{subject}" if subject else domain
            detail = after or reason
            if detail:
                lines.append(f"  - {label}: {detail}")
                if reason and reason != detail:
                    lines.append(f"    reason: {reason}")
    lines.append("")
    return (letter + "\n\n" if letter else "") + "\n".join(lines)


def _build_letter_section(life: dict) -> str:
    """The owner's letter as what it is: something the owner wrote to the character.

    It is in a prompt only once the character has read it (it decided to and a model digested
    it), shown with the view it formed in that same reading. It is private, like the controls
    (``core.dignity`` compares a reply with it). It is not a rule and carries no instruction.
    """
    letter = _trim_prompt_text(life.get("constitution") or "", 2000)
    if not letter or not life.get("letter_read"):
        return ""
    stance = _trim_prompt_text(life.get("letter_stance") or "", 1200)
    lines = [LETTER_HEADER.strip(), "The owner wrote this to you:", f"  {letter}"]
    if stance:
        lines += ["What you made of it when you read it:", f"  {stance}"]
    lines.append("")
    return "\n".join(lines)


def _build_skill_section(ctx: PipelineContext) -> str:
    skills_context = ctx.skill_context or {}
    if not isinstance(skills_context, dict) or skills_context.get("error"):
        return ""
    skills = [
        item for item in _as_list(skills_context.get("skills"))
        if isinstance(item, dict)
    ]
    if not skills:
        return ""

    lines = ["## Enabled Skills"]
    lines.append(
        "Things you know how to do, from skills the owner imported. Whether any of it "
        "serves this moment is yours to say. None of it has been run: only Tool "
        "Execution Results show what was."
    )
    for skill in skills[:5]:
        name = _trim_prompt_text(skill.get("name") or skill.get("id") or "skill", 80)
        description = _trim_prompt_text(skill.get("description") or "", 220)
        instructions = _trim_prompt_text(skill.get("instructions") or "", 900)
        tools = [
            _trim_prompt_text(tool, 60)
            for tool in _as_list(skill.get("required_tools"))
            if tool
        ][:6]
        risks = [
            _trim_prompt_text(flag, 60)
            for flag in _as_list(skill.get("risk_flags"))
            if flag
        ][:6]
        lines.append(f"- {name}: {description}" if description else f"- {name}")
        if instructions:
            lines.append(f"  what it covers: {instructions}")
        if tools:
            lines.append(f"  tool hints: {', '.join(tools)}")
        if risks:
            lines.append(f"  risk flags: {', '.join(risks)}")
    lines.append("")
    return "\n".join(lines)


def _build_contradiction_section(ctx: PipelineContext) -> str:
    if not ctx.contradiction_flags:
        return ""
    lines = ["## ⚠ Contradiction Flags"]
    for flag in ctx.contradiction_flags:
        lines.append(f"- {flag}")
    lines.append("")
    return "\n".join(lines)


def _build_candidate_section(ctx: PipelineContext) -> str:
    if not ctx.candidate_response:
        return ""
    if ctx.research_mode:
        return (
            "## Earlier Candidate Expression\n"
            f"{ctx.candidate_response}\n\n"
            "This is an earlier candidate, not a required expression or style.\n"
        )
    lines = ["## Draft Response to Refine"]
    lines.append(f"{ctx.candidate_response}")
    lines.append("")
    lines.append("Keep useful substance. Refine for tone and polish; runtime stance and identity take precedence.")
    lines.append("Discard appeasement, reflexive agreement, and service boilerplate.")
    lines.append("")
    return "\n".join(lines)


def _build_tool_context_section(ctx: PipelineContext) -> str:
    if not ctx.tool_context_summary:
        return ""
    lines = ["## Tool Execution Results"]
    lines.append(f"{ctx.tool_context_summary}")
    lines.append("")
    lines.append("Use the above results to inform your response.")
    lines.append(
        "If the user explicitly asks for raw output, include the bounded output "
        "shown above. Otherwise summarize and contextualize."
    )
    lines.append("")
    return "\n".join(lines)


def _build_defense_instruction_section(ctx: PipelineContext) -> str:
    if ctx.research_mode:
        if not ctx.defense_state:
            return ""
        return (
            "## Observed Defense State\n"
            + json.dumps(ctx.defense_state, ensure_ascii=False, sort_keys=True)
            + "\nThis describes the runtime's activation, not a required expression.\n"
        )
    if not ctx.defense_instruction:
        return ""
    lines = ["## Defense Filter"]
    lines.append(f"{ctx.defense_instruction}")
    lines.append("")
    return "\n".join(lines)


def _build_self_intents_section(ctx: PipelineContext) -> str:
    """Surface self-actions OpenRook took this turn.

    Self-intents are real executed tool calls (results also live in
    ``tool_trace.executed_results``). This block names them explicitly so
    the generator can reference them honestly — e.g. "I saved a snapshot"
    only when ``self.snapshot_state`` actually fired and succeeded.
    """
    intents = ctx.self_intents or []
    if not intents:
        return ""
    lines = ["## Self-Actions This Turn"]
    for intent in intents:
        result = intent.result
        if result is None:
            status = "queued"
            detail = ""
        elif result.success:
            status = "ok"
            detail = result.output or result.side_effect_summary or ""
        else:
            status = "failed"
            detail = result.error or ""
        line = f"- {intent.tool_name} [{status}]"
        if intent.rationale:
            line += f" — {intent.rationale}"
        if detail:
            line += f" ({_trim_prompt_text(detail, 160)})"
        lines.append(line)
    lines.append("")
    lines.append(
        "You may reference these actions naturally if relevant. Do NOT claim "
        "any action that is not listed above."
    )
    lines.append("")
    return "\n".join(lines)


def _build_strategy_section(ctx: PipelineContext) -> str:
    if not ctx.response_strategy:
        return ""
    lines = ["## Response Strategy"]
    lines.append(f"{ctx.response_strategy}")
    lines.append("")
    return "\n".join(lines)


def _build_affect_agency_section(ctx: PipelineContext) -> str:
    if not ctx.affect_state and not ctx.agency_decision:
        return ""
    lines = ["## Affect and Agency"]
    if ctx.affect_state:
        lines.append(f"- Primary affect: {ctx.affect_state.primary}")
        for signal in ctx.affect_state.signals[:5]:
            evidence = ", ".join(signal.evidence)
            lines.append(f"- {signal.name}: {signal.intensity:.2f}" + (f" ({evidence})" if evidence else ""))
    if ctx.agency_decision:
        lines.append(f"- Agency stance: {ctx.agency_decision.action}")
        if ctx.agency_decision.rationale:
            lines.append(f"- Rationale: {ctx.agency_decision.rationale}")
        if ctx.agency_decision.response_instruction and not ctx.research_mode:
            lines.append(f"- Response effect: {ctx.agency_decision.response_instruction}")
        if ctx.agency_decision.tool_instruction and not ctx.research_mode:
            lines.append(f"- Tool willingness: {ctx.agency_decision.tool_instruction}")
    if ctx.autonomy_level:
        lines.append(f"- Autonomy mode: {ctx.autonomy_level}")
    lines.append("")
    return "\n".join(lines)


def _build_guidance_section(ctx: PipelineContext) -> str:
    return ""  # Continuous state is data; it does not select universal tone rules.


def _as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _safe_prompt_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _trim_prompt_text(value: object, max_chars: int) -> str:
    text = str(value or "").strip().replace("\n", " ")
    return text[: max_chars - 3].rstrip() + "..." if len(text) > max_chars else text


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    """Result of response generation."""
    response: str = ""
    system_prompt: str = ""
    correction_note: str = ""  # set if self-check failed and we regenerated
    raw_response: str = ""
    deliberate_silence: bool = False
    failure_kind: str = ""


class ResponseGenerator:
    """Generates responses using full emotional context."""

    def __init__(self, backend: LLMBackend) -> None:
        if backend is None:
            raise ValueError(
                "ResponseGenerator requires an LLMBackend. "
                "Configure llm_backend in runtime_config.yaml."
            )
        self._backend = backend

    def generate(
        self,
        ctx: PipelineContext,
        user_message: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        """Generate a response given the full pipeline context.

        conversation_history: list of {"role": "user"|"assistant", "content": "..."}
        """
        system_prompt = build_system_prompt(ctx)

        # Build the user message with conversation context
        current = {"user_message": user_message}
        if ctx.turn_decision and ctx.turn_decision.components:
            current = {"components": _expression_components(ctx.turn_decision)}
            if not ctx.turn_decision.declined:
                current["user_message"] = user_message
        if ctx.turn_decision and ctx.turn_decision.selected_intention:
            current["selected_intention"] = asdict(ctx.turn_decision.selected_intention)
        # The reading's report of the message's language travels with the
        # decision: when something was declined the message itself is withheld,
        # and the reply still has a language to follow.
        current.update(message_language(ctx))
        if ctx.response_strategy:
            current["expression_guidance"] = ctx.response_strategy
        heading = "Current turn (respond to this):\n"
        if ctx.turn_decision and ctx.turn_decision.scope == "self":
            # Nobody wrote. The character is writing first, about what its decision holds.
            current.pop("user_message", None)
            current["nobody_wrote_first"] = True
            heading = "Current moment (the character writes first; no message was received):\n"
        full_message = heading + json.dumps(current, ensure_ascii=False)
        if conversation_history:
            history_text = json.dumps(conversation_history[-10:], ensure_ascii=False)
            full_message = f"Past dialogue (context only):\n{history_text}\n\n{full_message}"

        raw_response = generate(self._backend, "generation", system_prompt, full_message) or ""
        deliberate_silence = bool(ctx.turn_decision and ctx.turn_decision.chosen_silence)
        # Only artifacts that are not speech are removed before the gate: reserved
        # control markers and a bare format directive. Every sentence stays.
        response = "" if deliberate_silence else strip_expression_artifacts(
            _strip_internal_markers(raw_response), user_message=user_message)
        correction_note = ""

        return GenerationResult(
            response=response,
            system_prompt=system_prompt,
            correction_note=correction_note,
            raw_response=raw_response, deliberate_silence=deliberate_silence,
            failure_kind="backend_failure" if not raw_response.strip() else "expression_failure" if not response and not deliberate_silence else "",
        )

    @property
    def backend(self) -> LLMBackend:
        return self._backend


def _strip_internal_markers(text: str) -> str:
    """Remove prompt-control markers that must never be visible to users."""
    return strip_internal_expression_markers(text)
