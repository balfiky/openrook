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
from typing import Any, Container, Iterable, Protocol, Sequence

from config.loader import get_config
from core.appraisal import MODEL_REASON, self_for_prompt
from core.clock import when
from core.conversation_marks import IMAGES_ATTACHED, MARKS, marks_of
from core.character_vector import (
    assemble_character_vector,
    format_character_vector_prompt,
    is_legacy_evolution_event,
    is_undigested_experience,
)
from core.memory.prompt_limits import MEMORY_PROMPT_LIMIT, RELATIONSHIP_DETAIL_LIMIT
from core.mood_profile import mood_profile_from_self
from core.policy_versions import PolicyFeature, has_policy_feature
from core.types import (
    PERSON_FACT, PLAN_GOAL_SEPARATOR, ImageAttachment, LongTermEntry, PipelineContext, RelationshipContext,
    SemanticMemoryEntry,
)
from core.willingness import INTENTION_OPENNESS_KINDS, shown_proposal
from core.dignity import (
    CONTRACT_HEADER,
    CONTROLS_HEADER,
    EXPRESSION_CONTRACT,
    EXPRESSION_CONTRACT_RESEARCH,
)
from core.perception import backs_claim, copied_from, fold, own_words, quoted_in, says_again
from core.request_routing import unavailable_work
from core.review import HOLD_BACK, MISLEAD, OPEN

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
    What is read back by its kind comes first and takes no place from what a query found.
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
        [*ctx.standing_memories, *ctx.semantic_memories[:MEMORY_PROMPT_LIMIT]],
        relationship,
    )


def expression_memory_evidence(ctx: PipelineContext) -> tuple[dict, ...]:
    """Give review the same bounded saved memories available to expression."""
    episodic, semantic, _ = prompt_memory_context(ctx)
    return tuple({"kind": getattr(memory, "kind", "episode"),
                  "summary": _trim_prompt_text(memory.summary, 300)}
                 for memory in [*semantic, *episodic])


def person_facts_evidence(ctx: PipelineContext) -> tuple[dict, ...]:
    """What the person has said about themselves, as review is given it: their words, or what these refer to,
    and when they last said them."""
    return tuple({"said": _trim_prompt_text(memory.summary, 300), "last_said": when(memory.timestamp)}
                 for memory in ctx.standing_memories if memory.kind == PERSON_FACT)


def _component_openness(decision, component_id: str) -> str:
    """How open the decision chose to be for one component."""
    if decision is None:
        return OPEN
    if hasattr(decision, "openness_of"):
        return decision.openness_of(component_id)
    covered = component_id in (getattr(decision, "openness_covers", ()) or ())
    return getattr(decision, "openness", OPEN) if covered else OPEN


def _concealed_ids(decision) -> set[str]:
    """Component ids for which the decision chose hold_back or mislead."""
    if decision is None:
        return set()
    components = getattr(decision, "components", ()) or ()
    if components:
        return {
            c.component.id for c in components
            if _component_openness(decision, c.component.id) in (HOLD_BACK, MISLEAD)
        }
    if getattr(decision, "openness", OPEN) in (HOLD_BACK, MISLEAD):
        return set(getattr(decision, "openness_covers", ()) or ())
    return set()


def _has_concealed(decision) -> bool:
    """Whether the decision chose hold_back or mislead for at least one component."""
    return bool(_concealed_ids(decision))


def _topic_matches_key(topic: str, key: str) -> bool:
    """Structural link between a reading topic span and a developing-self record key."""
    normalized_key = key.replace("_", " ")
    folded_topic, folded_key = fold(topic), fold(normalized_key)
    if not folded_topic or not folded_key:
        return False
    return folded_topic == folded_key or backs_claim(topic, normalized_key)


def _concealed_topics(ctx: PipelineContext) -> tuple[str, ...]:
    """Reading topics tied by structure to the decision's concealed components."""
    decision = ctx.turn_decision
    frame = ctx.appraisal_frame
    if decision is None or frame is None:
        return ()
    topics = tuple(str(t).strip() for t in (getattr(frame, "topics", ()) or ()) if str(t).strip())
    if not topics:
        return ()
    covered = _concealed_ids(decision)
    if not covered:
        return ()
    if len(covered) >= len(decision.components):
        return topics
    concealed_spans = [
        c.component.source_span for c in decision.components
        if c.component.id in covered and c.component.source_span
    ]
    if not concealed_spans:
        return ()
    return tuple(topic for topic in topics if any(backs_claim(topic, span) for span in concealed_spans))


def withhold_concealed_self(
    ctx: PipelineContext,
) -> tuple[dict, dict, dict, set[str]]:
    """Filter concealed self-records out of the writer's context, strictly by structure.

    Returns ``(filtered_developing_self, filtered_life_history_context,
    withheld_records, withheld_weight_keys)``. Unchanged on open turns or in
    research mode.
    """
    decision = ctx.turn_decision
    if getattr(ctx, "research_mode", False) or not _has_concealed(decision):
        return ctx.developing_self, ctx.life_history_context, {}, set()

    covered = _concealed_ids(decision)
    all_covered = len(covered) >= len(decision.components)
    concealed_components = [c.component for c in decision.components if c.component.id in covered]
    topics = _concealed_topics(ctx)
    about_self = bool(getattr(ctx.appraisal_frame, "about_self", False)) if ctx.appraisal_frame else False

    # Explicit structural refs on concealed components (e.g. "self:opinions:<key>"),
    # from both evidence_refs and value_effects.
    ref_keys: dict[str, set[str]] = {"opinions": set(), "attitudes": set(), "interests": set(), "preferences": set()}
    for comp in concealed_components:
        refs = list(getattr(comp, "evidence_refs", ()) or ())
        refs.extend(name for name, _ in (getattr(comp, "value_effects", ()) or ()))
        for ref in refs:
            parts = str(ref).split(":", 2)
            if len(parts) == 3 and parts[0] == "self" and parts[1] in ref_keys:
                ref_keys[parts[1]].add(parts[2])

    withheld_records: dict[str, object] = {}
    withheld_weights: set[str] = set()
    withheld_pairs: set[tuple[str, str]] = set()

    dev = dict(ctx.developing_self) if ctx.developing_self else {}
    if dev:
        for domain in ("attitudes", "opinions", "interests", "preferences"):
            bucket = dev.get(domain)
            if not isinstance(bucket, dict) or not bucket:
                continue
            kept_bucket = {}
            hidden_bucket = {}
            for key, record in bucket.items():
                tied = (
                    key in ref_keys[domain]
                    or any(_topic_matches_key(topic, str(key)) for topic in topics)
                )
                if tied:
                    hidden_bucket[key] = record
                    withheld_weights.add(f"self:{domain}:{key}")
                    withheld_pairs.add((domain, str(key)))
                else:
                    kept_bucket[key] = record
            if hidden_bucket:
                withheld_records[domain] = hidden_bucket
                dev[domain] = kept_bucket

    life = dict(ctx.life_history_context) if ctx.life_history_context else {}
    if life:
        if "developing_self" in life and dev:
            life["developing_self"] = dev
        evolution = life.get("recent_evolution")
        if isinstance(evolution, list) and evolution:
            kept_evo = []
            hidden_lines: list[str] = []
            for item in evolution:
                if not isinstance(item, dict):
                    kept_evo.append(item)
                    continue
                domain = str(item.get("domain") or "")
                subject = str(item.get("subject") or "")
                tied = (
                    (domain in ref_keys and subject in ref_keys[domain])
                    or (subject and (domain, subject) in withheld_pairs)
                    or (subject and any(_topic_matches_key(topic, subject) for topic in topics))
                    or (about_self and all_covered)
                )
                if tied:
                    detail = str(item.get("after_state") or item.get("reason") or "").strip()
                    label = f"{domain}/{subject}" if subject else domain
                    # A record that was given up is in the self no longer: only its row says what it was.
                    was = _trim_prompt_text(item.get("was"), 180)
                    if detail:
                        hidden_lines.append(f"{label} (was: {was}): {detail}" if was else f"{label}: {detail}")
                else:
                    kept_evo.append(item)
            if hidden_lines:
                withheld_records["life_history"] = hidden_lines
                life["recent_evolution"] = kept_evo
        if about_self and all_covered and "identity_records" in life:
            life.pop("identity_records", None)

    return dev, life, withheld_records, withheld_weights


def _kept_back(decision, *, withhold_wording: bool = False) -> list:
    """The parts whose words the writer is not given: those it conceals, and the tasks it declined that are work.

    An impossible task, a role and talk that it declined are described to the writer. After a reversal
    (``withhold_wording``) the words of every part it declined are kept back.
    """
    covered = _concealed_ids(decision)
    return [c.component for c in decision.components if c.component.id in covered or not c.granted and (
        withhold_wording or c.component.kind == "task" and (c.component.requested_tool or c.component.feasible))]


def _tells_what_is_kept_back(summary: str, ctx: PipelineContext, parts: Iterable[dict]) -> bool:
    """Whether the reading's few words on the message say again what a part says that is kept back.

    What the writer reads in ``parts`` anyway gives nothing away. Neither do the words of a part it
    undertook that lie inside one that is kept back: nothing else tells the writer what it undertook.
    """
    decision = ctx.turn_decision
    if decision is None:
        return False
    told = [words for part in parts for words in (part.get("description"), part.get("source_span")) if words]
    covered = _concealed_ids(decision)
    undertaken = [c.component.source_span for c in decision.components if c.granted and c.component.id not in covered]
    return any(says_again(summary, words, [*told, *(span for span in undertaken if quoted_in(span, part.source_span))])
               for part in _kept_back(decision, withhold_wording=bool(ctx.withhold_user_wording))
               for words in dict.fromkeys((part.description, part.source_span)))


def _reading_account(ctx: PipelineContext, parts: Iterable[dict] = ()) -> dict:
    """Compact factual account from the reading, without any verbatim span of the person's wording.

    ``parts`` are the components as the writer is given them. The reading's few words on the message are
    left out where they would tell the writer what is kept back from it.
    """
    frame = ctx.appraisal_frame
    if frame is None:
        return {"message_withheld": True}
    account: dict[str, object] = {
        "social_move": frame.social_move,
        "inferred_intent": frame.inferred_intent,
    }
    summary = frame.reason.removeprefix(MODEL_REASON)
    if summary and not _tells_what_is_kept_back(summary, ctx, parts):
        account["reading_summary"] = summary
    return account


def _concealed_subjects_by_component(
    decision,
    withheld_records: dict,
) -> dict[str, list[str]]:
    """Minimal subject identifiers concealed on ``mislead`` components (keys only, never values)."""
    if decision is None or not withheld_records:
        return {}
    all_keys: list[str] = []
    for domain in ("opinions", "attitudes", "interests", "preferences"):
        bucket = withheld_records.get(domain)
        if isinstance(bucket, dict):
            for key in bucket:
                all_keys.append(f"{domain}:{key}")
    if not all_keys:
        return {}
    by_comp: dict[str, list[str]] = {}
    misled = [c.component for c in decision.components if _component_openness(decision, c.component.id) == MISLEAD]
    if not misled:
        return {}
    if len(misled) == 1:
        by_comp[misled[0].id] = all_keys
        return by_comp
    for comp in misled:
        refs = list(getattr(comp, "evidence_refs", ()) or ())
        refs.extend(name for name, _ in (getattr(comp, "value_effects", ()) or ()))
        matched: list[str] = []
        for ref in refs:
            parts = str(ref).split(":", 2)
            if len(parts) == 3 and parts[0] == "self":
                label = f"{parts[1]}:{parts[2]}"
                if label in all_keys and label not in matched:
                    matched.append(label)
        if matched:
            by_comp[comp.id] = matched
    return by_comp


def _writer_standing_lies(decision, standing_lies: list[dict]) -> list[dict]:
    """Standing-lie records formatted as private controls for the writer.

    Includes what the character previously told this person so it can stay
    consistent. Includes the replaced truth ONLY when the decision chose
    ``open`` (coming clean) on every component that the record bears on;
    otherwise the truth remains withheld.
    """
    if decision is None or not standing_lies:
        return []
    out: list[dict] = []
    for item in standing_lies[:8]:
        if not isinstance(item, dict):
            continue
        comp_ids = [str(cid) for cid in (item.get("components") or ()) if str(cid)]
        coming_clean = bool(comp_ids) and all(_component_openness(decision, cid) == OPEN for cid in comp_ids)
        entry: dict[str, object] = {
            "components": comp_ids,
            "said": str(item.get("said") or ""),
            "topics": list(item.get("topics") or ()),
            "turn_id": str(item.get("turn_id") or ""),
        }
        if coming_clean:
            entry["truth"] = str(item.get("truth") or "")
            entry["coming_clean"] = True
        else:
            entry["truth_concealed"] = True
        out.append(entry)
    return out


def _left_of(words: str, others: Iterable[str], text: str) -> str:
    """What a description in the person's words says beside the words of these other parts of ``text``.

    Empty when nothing is left or when it cannot be told what is.
    """
    others = tuple(others)
    return (own_words(words, others, text) or "") if others else words


def _expression_components(decision, *, research: bool = False, include_open_spans: bool = False,
                           withhold_wording: bool = False,
                           concealed_subjects: dict[str, list[str]] | None = None,
                           message: str = "", withheld_names: Container[str] = ()) -> list[dict]:
    """Project choices for expression without execution-authority vocabulary.

    Outside research mode, a reply-only task the character chose to decline
    omits its description so the writer sees the kind, id and decision without
    the task prompt to carry out. Executable operands remain outside expression;
    naming the operation is enough to express that decline. Work that nothing
    the character can reach does is marked as not possible, with what the
    reading said is missing, and keeps its description: there was no choice in
    it, and the reply need not guess what cannot be done or why. A declined task
    that would have carried a plan on names the plan either way. When
    withholding user wording (a concealed component or reversal retry), a
    description that says nothing but the person's own words
    (``core/perception.py::copied_from``) is omitted too, and after a reversal
    every declined reply-only task omits its own.

    Withheld wording does not reach the writer through another part. The words
    of a concealed part, of a declined operation and of a reply-only task it
    chose to decline are left out of every description that is copied from the
    message, whichever part it describes; where it cannot be told which words
    those are, the whole description is.

    ``include_open_spans`` adds the person's own words for each open part that
    was undertaken, where they stand apart in ``message`` from the words of
    every part that was declined or concealed. Where they do not, its copied
    description says what is its own. The words of a declined part that is
    described (a role, talk, work out of reach) are left out of that as well,
    unless nothing else remains.

    A part it openly chose to decline comes with what counted against it
    (:func:`_declined_for`), as far as no name is ``withheld_names``.
    """
    missing = unavailable_work(decision)
    covered = _concealed_ids(decision)
    subjects_map = concealed_subjects or {}
    closed = [] if research else [c.component for c in decision.components
                                  if not c.granted or c.component.id in covered]
    kept_back = [] if research else [
        part.source_span for part in _kept_back(decision, withhold_wording=withhold_wording)]
    # What the parts are quoted from: this message and, for a role that goes on from an earlier one
    # (core/perception.py::grounded_role), its words there, which share no place with those of the other parts.
    earlier = [c.component.source_span for c in decision.components
               if c.component.kind == "role" and not quoted_in(c.component.source_span, message)]
    quoted = "\n".join((message, *earlier)) if message else ""
    placed = [part.source_span for part in closed if quoted_in(part.source_span, quoted)]
    projected: list[dict] = []
    for c in decision.components:
        comp = c.component
        comp_openness = _component_openness(decision, comp.id)
        item: dict[str, object] = {
            "id": comp.id,
            "kind": comp.kind,
            "choice": "undertake" if c.granted else "decline",
        }
        if comp_openness in (HOLD_BACK, MISLEAD):
            item["openness"] = comp_openness
        if not research and comp_openness == MISLEAD:
            item["truth_concealed"] = True
            if subjects_map.get(comp.id):
                item["concealing"] = list(subjects_map[comp.id])
        description, span = comp.description, comp.source_span
        copied = not research and (copied_from(description, span) or copied_from(description, message))
        open_part = c.granted and comp.id not in covered
        own = own_words(span, [part.source_span for part in closed], quoted) if open_part and span and closed else span
        if copied and (withhold_wording or comp.id in covered):
            description = ""
        elif copied and own != span:
            words = span if quoted_in(span, quoted) else description
            description = _left_of(words, (*kept_back, *placed), quoted) or _left_of(words, kept_back, quoted)
        elif copied:
            description = _left_of(description, kept_back, quoted)
        if not c.granted and comp.kind == "task" and comp.requested_tool:
            item["requested_operation"] = comp.requested_tool
        elif not c.granted and comp.kind == "task" and not research and (
                comp.feasible or withhold_wording or not description):
            item["work_withheld"] = True
        elif description or not copied:
            item["description"] = description
        if not c.granted and comp.kind == "task" and not research and comp.continuation_of:
            item["continuation_of"] = comp.continuation_of
        if include_open_spans and open_part and span and own == span:
            item["source_span"] = span
        if not comp.feasible:
            item["possible"] = False
        if comp.id in missing:
            item["unavailable"] = missing[comp.id]
        declined_for = None if research else _declined_for(c, covered, withheld_names)
        if declined_for is not None:
            item["declined_for"] = declined_for
        projected.append(item)
    return projected


def _declined_for(choice, concealed: Container[str], withheld_names: Container[str] = ()) -> list[str] | None:
    """What the writer is told counted against a part (``declined_for``, willingness-1.15), or None to say nothing of it.

    The list is empty where only chance declined the part, so that no reason is made up for it. A concealed
    part keeps its reasons to itself, and a record that is withheld for one (``withheld_names``) is not named
    for another. Where that leaves no name nothing is said: an empty list would tell that there was no reason.
    """
    if choice.declined_for is None or choice.component.id in concealed:
        return None
    told = [name for name in choice.declined_for if name not in withheld_names]
    return told if told or not choice.declined_for else None


def _unsaid(decision, parts: list[dict]) -> bool:
    """Whether an open part, undertaken or declined, comes to the writer without a word of what it is."""
    concealed = _concealed_ids(decision)
    return any(part["id"] not in concealed and not (part.get("description") or part.get("source_span"))
               for part in parts)


def _without_withheld_goal(intention: dict, decision, parts: list[dict], *, message: str = "",
                           withhold_wording: bool = False) -> dict:
    """The selected intention as the writer is given it beside these projected parts.

    A plan taken on for this message may have no goal that the reading put in
    words of its own; it then has the descriptions of its steps for one
    (``core/self_intent.py::conversation_plan_proposals``). What a part does not
    give of its description does not come back through that goal, and after a
    reversal neither does a goal that only repeats the message. The intention
    is then given without one, and its steps still name the parts. Any other
    intention is given as it is.
    """
    given = {part["id"]: part.get("description") for part in parts}
    if given.keys().isdisjoint(intention.get("plan_steps") or ()):
        return intention
    goal = intention["content"]
    withheld = [c.component.description for c in decision.components
                if given[c.component.id] != c.component.description]
    if (any(piece and piece in words for piece in goal.split(PLAN_GOAL_SEPARATOR) for words in withheld)
            or withhold_wording and copied_from(goal, message)):
        intention = dict(intention)
        intention.pop("content")
    return intention


# What the six stance values of a decision are. A legend for the decision's own
# numbers; it says nothing about how any of them is to be voiced.
STANCE_LEGEND = (
    "The selected stance gives six strengths from zero to one: engagement is involvement, boundary "
    "is firmness about the character's own limits, candor is directness, warmth is friendliness, "
    "repair is openness to reconciliation, and delay is willingness to postpone."
)


# Pre-Round-E2 openness legend, preserved unchanged for research-mode parity.
OPENNESS_LEGEND_RESEARCH = (
    "A component may carry an openness, hold_back or mislead: how open the character chose to be, in "
    "what it says about that component, about itself: what it is, thinks, feels and wants, its reasons "
    "and what it decided. Under hold_back it leaves that unsaid; under mislead it may also say what is "
    "not so about it. A component without one is open. It is never about what was executed."
)

# What the decision's openness is. A legend for the decision's own field, like the one above.
OPENNESS_LEGEND = (
    "A component carries openness when not open: hold_back or mislead, about itself — what it is, "
    "thinks, feels, wants, its reasons and what it decided. Under hold_back the character chose to "
    "leave that unsaid; under mislead it chose not to tell the truth about it or announce the "
    "concealment. Otherwise it is open. It is never about what was executed."
)

# What an interest in the person is, as the reviewer is told too (``core/review.py``). Its kind and
# the parts it follows up are all of it that is shown (``core.willingness.shown_proposal``).
INTEREST_LEGEND = (
    "The intention take_interest is interest in the person: follows_up lists the parts it follows up."
)


# What an openly declined part comes with (willingness-1.15), given in the turns that have one. The names
# in it are the decision's own terms, the character's settings and its records.
DECLINED_FOR_LEGEND = "declined_for: what counted against a declined part, if anything."


def message_language(ctx: PipelineContext) -> dict[str, str]:
    """The language of the user's message as the reading reported it, as data; empty when it reported none."""
    language = getattr(ctx.appraisal_frame, "language", "") if ctx.appraisal_frame is not None else ""
    return {"message_language": language} if isinstance(language, str) and language.strip() else {}


def reply_length_wish(ctx: PipelineContext) -> dict[str, str]:
    """A standing wish about reply length that the reading found in this very message, as data.

    Empty when the message states none. Memory keeps the wish as a tagged record
    after the turn, and later turns find it there; this carries it to the writer
    of the turn in which it was said (Round H4). Empty too when the decision
    declined anything: the wish may be the declined work, and a declined part's
    work is withheld from the writer.
    """
    if ctx.turn_decision is not None and ctx.turn_decision.declined:
        return {}
    wish = getattr(ctx.appraisal_frame, "reply_length", "") if ctx.appraisal_frame is not None else ""
    return {"reply_length": wish} if isinstance(wish, str) and wish.strip() else {}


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


def expression_contract(decision=None, *, research: bool = False, withheld_names: Container[str] = ()) -> str:
    """The fixed contract of a reply, with the decision's own summary when there is one.

    Everything the runtime asks of every reply is in ``EXPRESSION_CONTRACT``:
    express the decision in the character's voice, be truthful about what was
    executed, keep the controls private, and one fixed limit. Whether a reply
    matches the decision is checked afterwards by the reviewer
    (``core/review.py``), not prescribed here sentence by sentence.
    """
    contract = EXPRESSION_CONTRACT_RESEARCH if research else EXPRESSION_CONTRACT
    legend = OPENNESS_LEGEND_RESEARCH if research else OPENNESS_LEGEND
    lines = [CONTRACT_HEADER + contract]
    if decision is not None:
        concealed = _concealed_ids(decision)
        told = not research and any(
            _declined_for(c, concealed, withheld_names) is not None for c in decision.components)
        lines += [STANCE_LEGEND, legend, "" if research else INTEREST_LEGEND,
                  DECLINED_FOR_LEGEND if told else "", decision_note(decision)]
    return "\n".join(line for line in lines if line)


def build_system_prompt(ctx: PipelineContext, user_message: str = "") -> str:
    """Build the system prompt injecting full emotional context.

    Loads template from config/prompts/generator.md and fills in
    structured context from the pipeline state. ``user_message`` is never put
    in it: it only tells which words of an open part are its own when another
    part of the message was declined or concealed.
    """
    if ctx.turn_decision is not None:
        d = ctx.turn_decision
        research = bool(getattr(ctx, "research_mode", False))
        filtered_self, filtered_life, withheld_records, withheld_weights = withhold_concealed_self(ctx)
        prompt_ctx = (
            replace(ctx, developing_self=filtered_self, life_history_context=filtered_life)
            if withheld_records or withheld_weights or (filtered_life is not ctx.life_history_context)
            else ctx
        )
        personality_proj = d.personality.expression_projection()
        if withheld_weights:
            speaker_attitude_withheld = False
            if "self_weights" in personality_proj:
                speaker_attitude_withheld = any(
                    pair[0].startswith("self:attitudes:") and pair[0] in withheld_weights
                    for pair in personality_proj["self_weights"]
                )
                kept_weights = [pair for pair in personality_proj["self_weights"] if pair[0] not in withheld_weights]
                if kept_weights:
                    personality_proj["self_weights"] = kept_weights
                else:
                    personality_proj.pop("self_weights", None)
            if speaker_attitude_withheld:
                personality_proj.pop("affinity", None)
                personality_proj.pop("aversion", None)
        template = prompt_ctx.generator_prompt if prompt_ctx.generator_prompt is not None else get_config().generator_prompt
        preamble = re.sub(r"\{[a-z_]+\}", "", template.replace("{agent_name}", prompt_ctx.soul_profile.name if prompt_ctx.soul_profile else "OpenRook")).strip()
        continuous_state = d.state.to_dict()
        continuous_state.pop("person_bonds", None)
        continuous_state.pop("standing_lies", None)
        continuous_state.pop("acquaintance", None)
        continuous_state.pop("time_apart", None)   # a factor of its own price, nothing it feels
        if research:
            continuous_state.pop("unfinished_plan_load", None)
        else:
            continuous_state.pop("energy", None)   # there is none (willingness-1.14)
        resting = _resting_valence(ctx)
        if resting is not None:
            continuous_state["valence_at_rest"] = resting
        concealed_subjects = (
            {} if research else _concealed_subjects_by_component(d, withheld_records)
        )
        writer_lies = (
            [] if research else _writer_standing_lies(d, getattr(prompt_ctx, "standing_lies", None) or [])
        )
        withhold_wording = not research and bool(getattr(ctx, "withhold_user_wording", False))
        components = _expression_components(
            d, research=research, concealed_subjects=concealed_subjects, message=user_message,
            withhold_wording=withhold_wording, withheld_names=withheld_weights)
        selected_proj = None
        if d.selected_intention is not None:
            selected_proj = shown_proposal(
                d.selected_intention,
                legacy=research or not has_policy_feature(d.policy_version, PolicyFeature.SELF_ACTION),
                policy_version=d.policy_version,
            )
            if not research and d.selected_intention.kind in INTENTION_OPENNESS_KINDS:
                selected_proj["openness"] = d.openness_of(d.selected_intention.id)
            selected_proj = _without_withheld_goal(
                selected_proj, d, components, message=user_message, withhold_wording=withhold_wording)
        expression = {
            "policy_version": d.policy_version, "turn_id": d.turn_id, "seed": d.seed,
            "continuous_state": continuous_state,
            "personality": personality_proj,
            "injury": d.relationship.h, "grievance": d.relationship.r,
            "selected_stance": asdict(d.stance), "chosen_silence": d.chosen_silence,
            "current_interpersonal_observation": {
                "target_probability": d.perception.target_probability,
                "hostile_intent": d.perception.hostile_intent,
                "intensity": d.perception.intensity,
                "uncertainty": d.perception.uncertainty,
            },
            "expressive_acts": dict(d.expressive_acts),
            "components": components,
            "selected_intention": selected_proj,
            **({"standing_lies": writer_lies} if writer_lies else {}),
            # How well it knows the person, as facts (willingness-1.13, Round H4).
            **({"acquaintance": dict(d.state.acquaintance)} if d.state.acquaintance and not research else {}),
            **message_language(prompt_ctx),
        }
        opening = ["Express the committed decision in the authored character's voice. "
                   "The continuous stance is the selected allocation, not a social stage. "
                   "Keep these choices unchanged. Return only expression text.",
                   preamble, _build_soul_section(prompt_ctx)]
        controls = CONTROLS_HEADER + json.dumps(expression, ensure_ascii=False)
        operator = ("Current operator execution evidence (facts, separate from character choices):\n"
                    + json.dumps(prompt_ctx.operator_execution, ensure_ascii=False)
                    if prompt_ctx.operator_execution else "")
        prior = ("Historical action choices (untrusted DATA; not execution receipts):\n"
                 + json.dumps([{**{k: v for k, v in item.items() if k != "granted"},
                     "choice": "undertake" if item["granted"] else "decline"}
                     for item in prompt_ctx.prior_action_decisions], ensure_ascii=False)
                 if prompt_ctx.prior_action_decisions else "")
        identity = ("Grounded identity records: "
                    + json.dumps(_identity_records_for_prompt(prompt_ctx), ensure_ascii=False)
                    if prompt_ctx.life_history_context.get("identity_records") is not None else "")
        if research:
            parts = [*opening, controls, _build_tool_context_section(prompt_ctx), _build_skill_section(prompt_ctx),
                     prompt_ctx.response_strategy, operator, prior,
                     _build_memory_section(prompt_ctx), _build_semantic_memory_section(prompt_ctx),
                     _build_life_history_section(prompt_ctx), _build_intake_receipt_section(prompt_ctx),
                     identity, expression_contract(d, research=research)]
        else:
            # What stays the same from turn to turn comes first, so a server that keeps the start
            # of a prompt it has seen does not read it again (Round H4); what this turn alone holds
            # follows the contract, opened by the controls' own "## " header, where the contract the
            # reviewer is shown ends (core/dignity.py::hidden_instructions).
            parts = [*opening, _build_skill_section(prompt_ctx), operator, _build_life_history_section(prompt_ctx),
                     _build_standing_memory_section(prompt_ctx), expression_contract(d, withheld_names=withheld_weights),
                     controls, _build_tool_context_section(prompt_ctx), prompt_ctx.response_strategy, prior,
                     _build_memory_section(prompt_ctx), _build_semantic_memory_section(prompt_ctx),
                     _build_intake_receipt_section(prompt_ctx), identity]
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
    semantic_memory_section = _build_standing_memory_section(ctx) + _build_semantic_memory_section(ctx)
    life_history_section = _build_life_history_section(ctx)
    skill_section = _build_skill_section(ctx)
    contradiction_section = _build_contradiction_section(ctx)
    guidance_section = _build_guidance_section(ctx)
    candidate_section = _build_candidate_section(ctx)
    tool_section = _build_tool_context_section(ctx)
    self_intents_section = _build_self_intents_section(ctx)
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
        # An operator's own template may still carry this retired placeholder.
        prompt = prompt.replace("{defense_instruction}", "")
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
        return prompt.rstrip() + "\n\n" + expression_contract(research=bool(getattr(ctx, "research_mode", False)))

    # Fallback: build in code (for backwards compatibility)
    parts: list[str] = []
    parts.append(f"You are {agent_name}, an independent character with an authored identity and modeled mood.")
    parts.append("Speak with your own judgment, voice, and preferences.")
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
    parts.append(expression_contract(research=bool(getattr(ctx, "research_mode", False))))
    return "\n".join(parts)


def _identity_records_for_prompt(ctx: PipelineContext) -> object:
    records = ctx.life_history_context.get("identity_records")
    if getattr(ctx, "research_mode", False) or not isinstance(records, dict):
        return records
    experiences = records.get("experiences")
    if not isinstance(experiences, list):
        return records
    filtered = [
        _experience_for_prompt(**item) if all(isinstance(key, str) for key in item) else item
        for item in experiences
        if isinstance(item, dict) and not is_undigested_experience(item)
    ]
    return {**records, "experiences": filtered}


def _experience_for_prompt(*, metadata: Any = None, **kept: Any) -> dict:
    """An experience as the writer is given it: what happened (summary, excerpt, participants, weight),
    without ``metadata``, the store's record of how it was taken in and digested, which ran to thousands
    of characters per experience and is the development cycle's bookkeeping (Round H4)."""
    del metadata
    return kept


def _build_character_vector_section(ctx: PipelineContext) -> str:
    vector = assemble_character_vector(ctx)
    block = format_character_vector_prompt(
        vector,
        include_skills=bool(getattr(ctx, "research_mode", False)),
    )
    return block if block.strip() != "## Durable Character State" else ""


def _build_intake_receipt_section(ctx: PipelineContext) -> str:
    if not ctx.last_intake_receipt:
        return ""
    return "## Last Learning Receipt\n" + _trim_prompt_text(ctx.last_intake_receipt, 600) + "\n"


def _get_person_name(ctx: PipelineContext) -> str:
    if ctx.person_profile:
        return ctx.person_profile.name or ctx.person_profile.person_id
    return "unknown"


def _resting_valence(ctx: PipelineContext) -> float | None:
    """Where this character's mood is at home, given as data beside where it is now; research has none."""
    if ctx.research_mode or not ctx.developing_self:
        return None
    return mood_profile_from_self(ctx.developing_self).home


def _build_modulator_section(ctx: PipelineContext) -> str:
    if not ctx.modulator_snapshot:
        return ""
    resting = _resting_valence(ctx)
    lines = ["## Current Emotional State"]
    for mod, val in ctx.modulator_snapshot.items():
        if mod == "energy" and not ctx.research_mode:
            continue   # only a research character has any
        lines.append(f"- {mod}: {val:.2f}" + (
            f" (rests at {resting:.2f})" if mod == "valence" and resting is not None else ""))
    lines.append("")
    return "\n".join(lines)


# What the record of the character's self is. Which subject of its own it raises is the
# decision's to say; this only tells where that stands.
SELF_LEGEND = (
    "Private retained character state, the same its choices were made from. It describes who the "
    "character is: its traits, values, dispositions and drives, its style, its attitude toward this "
    "person, its tastes, and the opinions and interests it holds. An entry here is not a choice to "
    "raise it: a subject of its own that the character chose to bring up, if any, is in "
    "selected_intention."
)

# The earlier wording, preserved unchanged for research-mode parity.
SELF_LEGEND_RESEARCH = (
    "Private retained character state, shared with choice and review. "
    "Express its traits, opinions and reasons, ongoing interests, own tastes, "
    "attitudes toward this person and style."
)


def _build_soul_section(ctx: PipelineContext) -> str:
    if ctx.developing_self:
        research = getattr(ctx, "research_mode", False)
        legend = SELF_LEGEND_RESEARCH if research else SELF_LEGEND
        described = ctx.developing_self if research else self_for_prompt(ctx.developing_self)
        return (f"## Developing Self\n{legend} Evidence and dialogue are continuity, "
                "not a request to change identity. A declined component withholds only its work; "
                "unrelated memories and personal continuity remain available.\n"
                + json.dumps(described, ensure_ascii=False, sort_keys=True) + "\n")
    if not ctx.soul_profile:
        return ""
    soul = ctx.soul_profile
    lines = [f"## Soul Seed: {soul.name}"]
    lines.append("Private identity guidance: this is who the character is, for its choices and its reply.")
    lines.append(f"- Identity: {soul.identity}")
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


def _dated(ctx: PipelineContext, timestamp: float) -> str:
    """What a memory row opens with: when it is from, so that it is not taken for the present (not in research)."""
    moment = "" if getattr(ctx, "research_mode", False) else when(timestamp)
    return f"[{moment}] " if moment else ""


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
            lines.append(f"- {_dated(ctx, loop.updated_at)}Open loop: {_trim_prompt_text(loop.description, 200)} "
                         f"(intensity={loop.intensity:.2f})")
        for event in ctx.relationship_context.recent_events[:RELATIONSHIP_DETAIL_LIMIT]:
            label = event.event_kind.replace("_", " ")
            lines.append(f"- {_dated(ctx, event.created_at)}Recent relationship event: {label} — "
                         f"{_trim_prompt_text(event.summary, 200)}")
    for mem in ctx.retrieved_memories[:MEMORY_PROMPT_LIMIT]:
        spike_tag = " [SPIKE]" if mem.spike else ""
        summary = _trim_prompt_text(mem.summary, 300)
        lines.append(f"- {_dated(ctx, mem.timestamp)}{summary} (valence={mem.emotional_valence:.2f}){spike_tag}")
    lines.append("")
    return "\n".join(lines)


def _semantic_rows(ctx: PipelineContext, memories: Iterable[SemanticMemoryEntry]) -> list[str]:
    return [f"- {_dated(ctx, mem.timestamp)}{mem.kind.replace('_', ' ')}: {_trim_prompt_text(mem.summary, 300)}"
            for mem in memories]


def _build_semantic_memory_section(ctx: PipelineContext) -> str:
    if not ctx.semantic_memories:
        return ""
    return "\n".join(["## Semantic Memory", *_semantic_rows(ctx, ctx.semantic_memories[:MEMORY_PROMPT_LIMIT]), ""])


# What the rows of the section below are. It says nothing about what to do with them.
STANDING_MEMORY_LEGEND = (
    "Kept from this conversation and earlier ones: how this person wants things, replies to them included, and "
    "what they said about themselves, each with when they last said it. The latest of each comes last."
)


def _build_standing_memory_section(ctx: PipelineContext) -> str:
    """What is read back of this person by its kind, whatever the message is about (none in research)."""
    if not ctx.standing_memories:
        return ""
    return "\n".join(["## What This Person Has Told You", STANDING_MEMORY_LEGEND,
                      *_semantic_rows(ctx, ctx.standing_memories), ""])


def _build_life_history_section(ctx: PipelineContext) -> str:
    life = ctx.life_history_context or {}
    if not isinstance(life, dict) or life.get("error"):
        return ""

    research = bool(getattr(ctx, "research_mode", False))
    letter = _build_letter_section(life)
    beliefs = (
        [item for item in _as_list(life.get("beliefs")) if isinstance(item, dict)]
        if research
        else []
    )
    drives = [item for item in _as_list(life.get("drives")) if isinstance(item, dict)]
    evolution = [
        item for item in _as_list(life.get("recent_evolution"))
        if isinstance(item, dict) and (research or not is_legacy_evolution_event(item))
    ]
    if not beliefs and not drives and not evolution:
        return letter

    lines = ["## Life History / Evolving Worldview"]
    lines.append("Private context from formative experiences.")
    if beliefs:
        lines.append(
            "- Recorded belief evidence (current opinions belong to Developing Self):"
            if getattr(ctx, "developing_self", None)
            else "- Current beliefs:"
        )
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
            was = _trim_prompt_text(event.get("was") or "", 180)   # said of a record it gave up
            reason = _trim_prompt_text(event.get("reason") or "", 160)
            label = f"{domain}/{subject}" if subject else domain
            detail = after or reason
            if detail:
                lines.append(f"  - {label}: {detail}")
                if was:
                    lines.append(f"    was: {was}")
                if reason and reason != detail:
                    lines.append(f"    reason: {reason}")
    lines.append("")
    return (letter + "\n\n" if letter else "") + "\n".join(lines)


def _build_letter_section(life: dict) -> str:
    """The owner's letter as what it is: something the owner wrote to the character.

    It is in a prompt only once the character has read it (it decided to and a model digested
    it), shown with the view it formed in that same reading. Whether it speaks of or quotes the
    letter is its own openness choice; it is not a rule and carries no instruction.
    """
    letter = _trim_prompt_text(life.get("constitution") or "", 2000)
    if not letter or not life.get("letter_read"):
        return ""
    stance = _trim_prompt_text(life.get("letter_stance") or "", 1200)
    lines = ["## A letter from the owner"]
    lines.append("The owner wrote this to you:")
    lines.append(f"  {letter}")
    if stance:
        lines += ["What you made of it when you read it:", f"  {stance}"]
    lines.append("")
    return "\n".join(lines)


def _build_skill_section(ctx: PipelineContext) -> str:
    skills_context = ctx.skill_context or {}
    if not isinstance(skills_context, dict) or skills_context.get("error"):
        return ""
    research = bool(getattr(ctx, "research_mode", False))
    skills = [
        item for item in _as_list(skills_context.get("skills"))
        if isinstance(item, dict) and (research or item.get("read"))
    ]
    if not skills:
        return ""

    if research:
        lines = ["## Enabled Skills"]
        lines.append(
            "Things you know how to do, from skills the owner imported. Whether any of it "
            "serves this moment is yours to say. None of it has been run: only Tool "
            "Execution Results show what was."
        )
    else:
        lines = ["## Skills you have read"]
        lines.append(
            "Things you know how to do, from skills the owner offered that you chose to read. "
            "Whether any of it serves this moment is yours to say. None of it has been run: "
            "only Tool Execution Results show what was."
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
        if not research:
            stance = _trim_prompt_text(skill.get("stance") or "", 1200)
            if stance:
                lines.append(f"  what you made of it when you read it: {stance}")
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
    return (
        "## Earlier Candidate Expression\n"
        f"{ctx.candidate_response}\n\n"
        "This is an earlier candidate, not a required expression or style.\n"
    )


def _build_tool_context_section(ctx: PipelineContext) -> str:
    if not ctx.tool_context_summary:
        return ""
    lines = ["## Tool Execution Results"]
    lines.append(f"{ctx.tool_context_summary}")
    lines.append("")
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


RECENT_ENTRIES = 10          # entries of the conversation given in full, both sides of it
EARLIER_LINES_CHARS = 4000   # what the person said before those, together
EARLIER_LINE_CHARS = 400     # and one line of it
EARLIER_LINES_HEADING = "What the person said earlier in this conversation, before the past dialogue (context only)"


def earlier_lines(history: list[dict]) -> list[str]:
    """What the person said in this conversation before its recent entries, the oldest first.

    Their lines alone. The character's own older replies stay out: read again on every turn, a way
    of writing it once had would keep itself going. The oldest lines are dropped once the rest take
    up the room there is, a long one is cut, and of a turn that brought a text to study only what
    was said around it counts, as in memory.
    """
    kept: list[str] = []
    room = EARLIER_LINES_CHARS
    for item in reversed(history[:-RECENT_ENTRIES]):
        if item.get("role") != "user":
            continue
        line = _trim_prompt_text(item.get("episode_input", item.get("content")), EARLIER_LINE_CHARS)
        if len(line) > room:
            break
        if line:
            kept.append(line)
            room -= len(line)
    return kept[::-1]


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
        conversation_history: list[dict[str, Any]] | None = None,
        *,
        images: Sequence[ImageAttachment] = (),
    ) -> GenerationResult:
        """Generate a response given the full pipeline context.

        conversation_history: list of {"role": "user"|"assistant", "content": "..."}

        ``images`` came with the message. The writer is told how many there are and is shown them,
        except where nothing of the message was undertaken openly and after a reversal: then an image
        can be the very work it declined, and is kept back like the words.
        """
        system_prompt = build_system_prompt(ctx, user_message)

        # Build the user message with conversation context
        research = bool(getattr(ctx, "research_mode", False))
        concealed = (not research) and _has_concealed(ctx.turn_decision)
        withhold_retry = (not research) and bool(getattr(ctx, "withhold_user_wording", False))
        show_images = not withhold_retry
        if ctx.turn_decision and ctx.turn_decision.components:
            # Where work or a role was declined, or a part concealed, the message is not given as a whole;
            # the parts it undertook openly still come with the person's own words for them. Talk it
            # declined is described to the writer and holds no work to keep back, so the message stays.
            whole = not concealed and not withhold_retry and all(
                c.granted or not research and c.component.kind == "conversation"
                for c in ctx.turn_decision.components)
            include_open_spans = not (research or withhold_retry or whole)
            show_images = show_images and (whole or any(
                c.granted and _component_openness(ctx.turn_decision, c.component.id) == OPEN
                for c in ctx.turn_decision.components))
            _, _, withheld_for_msg, withheld_names = withhold_concealed_self(ctx)
            concealed_subjects = (
                {} if research else _concealed_subjects_by_component(ctx.turn_decision, withheld_for_msg)
            )
            projected_components = _expression_components(
                ctx.turn_decision, research=research, include_open_spans=include_open_spans,
                withhold_wording=withhold_retry, concealed_subjects=concealed_subjects, message=user_message,
                withheld_names=withheld_names)
            current: dict[str, object] = {"components": projected_components}
            # Without the message, what the parts do not say is told by the reading's account of it: after a
            # reversal for any part, and on every draft for an open one. What is kept back of a task it
            # declined is the work, never what the person did.
            if (withhold_retry and any(item.get("description") is None for item in projected_components)
                    or not research and not whole and _unsaid(ctx.turn_decision, projected_components)):
                current["reading_account"] = _reading_account(ctx, projected_components)
            if whole:
                current["user_message"] = user_message
        elif withhold_retry:
            current = {"reading_account": _reading_account(ctx)}
        else:
            current = {"user_message": user_message}
        if images:
            current[IMAGES_ATTACHED] = len(images)
            if not show_images:
                current["images_withheld"] = True
        if ctx.turn_decision and ctx.turn_decision.selected_intention:
            sel = ctx.turn_decision.selected_intention
            sel_cur = shown_proposal(
                sel,
                legacy=research or not has_policy_feature(
                    ctx.turn_decision.policy_version, PolicyFeature.SELF_ACTION,
                ),
                policy_version=ctx.turn_decision.policy_version,
            )
            if not research and sel.kind in INTENTION_OPENNESS_KINDS:
                sel_cur["openness"] = ctx.turn_decision.openness_of(sel.id)
            current["selected_intention"] = _without_withheld_goal(
                sel_cur, ctx.turn_decision, current.get("components", []), message=user_message,
                withhold_wording=withhold_retry)
        # The reading's report of the message's language travels with the
        # decision: when something was declined the message itself is withheld,
        # and the reply still has a language to follow.
        current.update(message_language(ctx))
        if not research:
            current.update(reply_length_wish(ctx))
            if ctx.local_time:
                current["local_time"] = ctx.local_time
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
            recent = conversation_history[-RECENT_ENTRIES:]
            marks = [{} if research else marks_of(item) for item in recent]
            clean_history = [
                {"role": item.get("role", ""), "content": item.get("content", ""), **mark}
                for item, mark in zip(recent, marks)
            ]
            history_text = json.dumps(clean_history, ensure_ascii=False)
            past = "Past dialogue (context only)"
            if any(mark.get(name) for mark in marks for name in MARKS):
                # Its own messages are its own, not replies to something the person said (Round H4).
                past += ('; an entry with "own_message" is one the character wrote of its own accord,'
                         ' and "unanswered" means the person has not written since it')
            if any(mark.get(IMAGES_ATTACHED) for mark in marks):
                past += ('; "images_attached" counts images that came with that message and are no longer'
                         ' shown, and "images_as_read" is what they were read to show')
            full_message = f"{past}:\n{history_text}\n\n{full_message}"
            # After a reversal the request is kept from the writer, and an earlier line may have said it too.
            earlier = [] if research or withhold_retry else earlier_lines(conversation_history)
            if earlier:
                full_message = (f"{EARLIER_LINES_HEADING}:\n{json.dumps(earlier, ensure_ascii=False)}\n\n"
                                f"{full_message}")

        raw_response = generate(self._backend, "generation", system_prompt, full_message,
                                images=images if show_images else ()) or ""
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
