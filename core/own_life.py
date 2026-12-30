"""What the character may do with a moment of its own, as options for its one decision function.

Between conversations the runtime wakes the character now and then
(``runtime/own_life.py``). On a wake it may do nothing, reflect on
experience it has not digested, pursue something of its own with tools, or
contact someone. This module turns its agenda into those options. It chooses
nothing: ``core.willingness.decide`` prices the options and picks one, or none,
as a decision of scope ``self`` (:func:`decide_wake`).

The agenda is what the character already has: its interests, open questions and
goals, plans it has not finished, matters it left open with a person,
experience that waits to be digested, and how it feels about each person it
knows. Nothing here reads wording, counts turns, applies a threshold or holds a
timer: every number is a continuous estimate from modelled state, and how much
something has already been done only makes it worth less (:data:`SATED`,
:data:`UNANSWERED`) or cost more (:data:`UNANSWERED_PRICE`).

Before willingness-1.14 the character also had a reserve of energy: an option had
to fit into what was left of it, and a depleted one made ``rest`` an option.
Research mode and the replay of earlier wakes keep that.

All coefficients are a versioned, inspectable preference model, like those of
``core/willingness.py``. No IO, no model calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Iterable

from core.policy_versions import PolicyFeature, has_policy_feature
from core.self_intent import conversation_sources, plan_step_costs
from core.types import TaskStatus
from core.willingness import (
    COMPANY, MAX_PROPOSALS, POLICY_VERSION,
    DecisionState, Perception, Personality, RelationshipDynamics, SelfProposal,
    TurnDecision, closeness, decide, effort_limit, plan_bond, plan_duty, resentment, state_version_for, unit,
    update_relationship,
)

# The five core things a wake can come to. ``nothing`` is the decision that selects no intention.
# Kept unchanged so earlier simulations and tables reproduce identically.
ACTIONS = ("nothing", "rest", "reflect", "pursue", "contact")
PLAN_ACTIONS = ("continue_plan", "drop_plan", "start_plan")
LOOK_BACK = "look_back"
WAKE_ACTIONS = (*ACTIONS, *PLAN_ACTIONS, LOOK_BACK)

# Kinds of matter on the agenda.
INTEREST, QUESTION, GOAL, PLAN, FOLLOW_UP, BACKLOG, GRIEVANCE = (
    "interest", "question", "goal", "plan", "follow_up", "backlog", "grievance")
# What can be open between it and a person: the id of such a matter begins with its kind.
_OPEN_WITH_A_PERSON = tuple(f"{kind}:" for kind in (FOLLOW_UP, GRIEVANCE, PLAN))

# What each activity asks of the character, as the effort the decision prices (by its mood, and
# before willingness-1.14 against its energy).
# Looking back uses 0.18 effort to read and compare the episodes, beside reflection's 0.15.
EFFORT = {"rest": 0.0, "reflect": 0.15, LOOK_BACK: 0.18, "pursue": 0.3, "contact": 0.2}
ENERGY_USE = 0.25   # before willingness-1.14: energy an activity uses, per unit of its effort
# Company is missed gradually: the share of it felt after an absence is 1 - exp(-hours / this).
ABSENCE_HOURS = 24.0
# Talk for its own sake (something to share, the company of a message it writes) has just been had when
# they spoke a moment ago. How far there is room for it again (willingness-1.15) is
# 1 - exp(-(hours / APART_HOURS) ** APART_RISE): next to nothing within the first hour, about two thirds
# of it after four hours, nearly all of it after six (:func:`time_apart`).
APART_HOURS = 4.0
APART_RISE = 3.0
# What is left of a reason to write to someone, for each message of its own they have not answered.
UNANSWERED = 0.35
# And what each of those messages adds to the cost of writing to them again (willingness-1.14): this
# much to the proudest character, half of it to one without any pride (:func:`unanswered_cost`).
UNANSWERED_PRICE = 0.1
# What is left of a matter's pull for each recent time it was already taken up. "Recent" fades
# over real time (:func:`sated`), so this is satiation that wears off, never a waiting period.
SATED = 0.5
SATED_HOURS = 12.0
# An open matter with a person fades over real time unless it is taken up.
FOLLOW_UP_HOURS = 72.0
# How much each waiting experience adds to the pull of reflecting: 1 - REFLECT ** count.
REFLECT = 0.6
# Accepted change gathered before a self-description rewrite is due (mirrors runtime.developing_self).
DESCRIPTION_AFTER = 2.0
# How strongly thinking over an open question, unresolved tension, or live grievance pulls
# relative to its underlying state strength. Priced by the same decision function from state.
REFLECT_QUESTION = 0.6
REFLECT_GRIEVANCE = 0.4
REFLECT_QUESTION_UNCERTAINTY = 0.4
REFLECT_GRIEVANCE_UNCERTAINTY = 0.45
LOOK_BACK_CHANGE = 3.0
LOOK_BACK_UNCERTAINTY = 0.25
# Before willingness-1.14: while the character rests, time restores this much more energy than while
# it is merely idle.
REST_RECOVERY = 2.0


@dataclass(frozen=True)
class Matter:
    """One thing on the agenda. ``person`` is the key of whom it concerns, when it concerns someone."""
    id: str
    kind: str
    content: str
    strength: float
    reason: str = ""
    person: str = ""
    refs: tuple[str, ...] = ()
    substantive: bool = True   # it has content of its own to share, not only a name

    def __post_init__(self):
        object.__setattr__(self, "refs", tuple(self.refs))
        if not self.id or not self.content.strip():
            raise ValueError("A matter needs an id and content")
        if not math.isfinite(self.strength) or not 0 <= self.strength <= 1:
            raise ValueError("A matter's strength is in [0, 1]")


@dataclass(frozen=True)
class Person:
    """Someone the character knows and how things stand with them. All of it is modelled state."""
    key: str                      # where they are reached (a session key)
    name: str                     # who they are to the character (the user id)
    dynamics: RelationshipDynamics = field(default_factory=RelationshipDynamics)
    trust: float = 0.5
    absence: float = 0.0          # seconds since the last exchange with them
    unanswered: int = 0           # messages of its own they have not answered
    reachable: bool = True        # a channel exists on which a message can reach them
    rel_key: str = ""             # the relationship shared by this person's conversations
    spoken: bool = True           # they have written to it at least once: else there is no last exchange
    own_message_age: float | None = None   # seconds since its own last message to them; None when it wrote none


def sated(times: tuple[float, ...] | list[float], now: float) -> float:
    """How much a matter was recently taken up: each time counts 1 at first and fades over real time."""
    return sum(math.exp(-max(0.0, now - at) / (SATED_HOURS * 3600)) for at in times)


def time_apart(person: Person) -> float:
    """How far the time since they last spoke has made room for talk for its own sake again, in [0, 1].

    It counts from whichever of them wrote last. Where neither ever has, there is nothing it could follow
    too soon, and it is 1: a first message waits for nothing. It rises smoothly with real time and is no
    waiting period: it only makes such talk worth less while the last of it is fresh.
    """
    since = [age for age in (person.absence if person.spoken else None, person.own_message_age) if age is not None]
    return 1 - math.exp(-(max(0.0, min(since)) / (APART_HOURS * 3600)) ** APART_RISE) if since else 1.0


def faded(strength: float, age_seconds: float) -> float:
    """What is left of an open matter with a person after it has waited this long."""
    return unit(strength * 0.5 ** (max(0.0, age_seconds) / (FOLLOW_UP_HOURS * 3600)))


def settle(dynamics: RelationshipDynamics, personality: Personality, state: DecisionState,
           now: float) -> RelationshipDynamics:
    """Injury and grievance as they stand now: what time alone has taken off since they were last updated.

    A look, not a write: the state keeps its version and its pace, so it does not matter how often it is taken.
    """
    if not dynamics.updated_at or now <= dynamics.updated_at:
        return dynamics
    settled, _ = update_relationship(dynamics, personality, Perception(), state,
                                     elapsed=now - dynamics.updated_at, now=now, turn_id=f"settle:{now}",
                                     keep_pace=True)
    return settled


def latest_by_relationship(records: list[dict]) -> dict[str, dict]:
    """One person can have several chats; the record of the one last used stands for them, by relationship key.

    Last used by either of them. A chat in which nobody has written yet comes with the person's last exchange
    in another one, and does not hide what the character has written there since.
    """
    def last_used(record: dict) -> float:
        return max(record.get("last_exchange_at") or 0, record.get("last_own_message_at") or 0)

    latest: dict[str, dict] = {}
    for record in records:
        known = latest.get(record["rel_key"])
        if known is None or last_used(record) >= last_used(known):
            latest[record["rel_key"]] = record
    return latest


def settled_dynamics(record: dict, personality: Personality, state: DecisionState, now: float) -> RelationshipDynamics:
    """How things stand now with the person of a stored record: its dynamics, eased for the time since (:func:`settle`)."""
    try:
        return settle(RelationshipDynamics.from_dict(record.get("dynamics"), keep_version=True),
                      personality, state, now)
    except (ValueError, TypeError):
        return RelationshipDynamics()


def unanswered_cost(unanswered: int, pride: float) -> float:
    """What it costs the character to write again to someone who has not answered this many of its messages."""
    return UNANSWERED_PRICE * max(0, unanswered) * (0.5 + 0.5 * unit(pride))


def own_matters(current_self: dict, context: dict, energy: float = 1.0,
                *, include_questions: bool = False, policy_version: str = POLICY_VERSION) -> tuple[Matter, ...]:
    """The character's own subjects: its interests, opinions and goals, as its retained self has them."""
    kinds = (
        {"interests": INTEREST, "questions": QUESTION, "goals": GOAL, "opinions": "opinion"}
        if include_questions
        else {"interests": INTEREST, "goals": GOAL, "opinions": "opinion"}
    )
    matters = []
    for ref, record in conversation_sources(current_self, context, energy, include_questions=include_questions,
                                            policy_version=policy_version).items():
        kind = kinds.get(record["domain"])
        if kind is None or record.get("negative") or not record["strength"]:
            continue
        matters.append(Matter(ref, kind, record["content"] or ref, unit(record["strength"]), record["reason"],
                              refs=tuple(str(item) for item in record.get("evidence_refs", [])),
                              substantive=bool(record.get("substantive", True))))
    return tuple(matters)


def _sociable(p: Personality) -> float:
    return 0.5 * (max(0.0, p.value("self:drives:attachment")) + max(0.0, p.value("self:traits:warm")))


def _description_open(current_self: dict) -> bool:
    """Whether enough accepted change has gathered for a self-description rewrite not yet tried."""
    if not isinstance(current_self, dict):
        return False
    try:
        unwritten = float(current_self.get("unwritten_change") or 0.0)
    except (TypeError, ValueError):
        return False
    return unwritten >= DESCRIPTION_AFTER and current_self.get("description_tried_at") != current_self.get("revision")


def wake_options(current_self: dict, matters: tuple[Matter, ...], people: tuple[Person, ...],
                 state: DecisionState, *, tools: bool, taken_up: dict[str, float] | None = None,
                 reflect: bool = True,
                 plans: Iterable[Any] = (),
                 plan_proposals: Iterable[SelfProposal] = (),
                 capability_lookup: Callable[[str], Any] | None = None,
                 policy_version: str = POLICY_VERSION,
                 ) -> tuple[SelfProposal, ...]:
    """Every option this moment holds, with the estimates the decision will price.

    * ``rest``: before willingness-1.14 only. A depleted reserve makes it an
      option, worth the square of the fatigue, and an option that asks for more
      effort than there is energy left is not offered.
    * ``reflect``: experience that waits to be digested (:data:`BACKLOG`
      matters), a self-description that is due, or something in state to think
      over (an open question in its developing self, an unresolved item, or a
      live injury/grievance). Offered only when ``reflect`` is true (reflection
      can be carried out). Priced from state like the other options.
    * ``look_back``: an accepted change in view that bears on past exchanges.
      The step's size and the connection or hurt with the person price it.
    * ``pursue``: an interest, question, goal or unfinished plan of its own, or
      what it holds against someone. It needs tools; without any, nothing can
      be pursued. A subject recently taken up is worth less (``taken_up``).
    * ``contact``: per reachable person, the strongest reason to write: an open
      matter with them, a subject of its own to share, their company after an
      absence, or what it holds against them. What it holds against them is a
      cost of every other reason; trust and bonding raise the worth of company;
      messages of its own they have not answered make writing again worth less
      and, by its pride, cost more (:func:`unanswered_cost`, willingness-1.14).
      Something to share gains its worth with the time since they last spoke
      (:func:`time_apart`, willingness-1.15); what is open between them does not
      wait for that.

    Options are estimates. Listing one neither selects nor permits it.
    """
    taken_up = taken_up or {}
    no_energy = has_policy_feature(policy_version, PolicyFeature.NO_ENERGY)
    energy = state.energy
    limit = effort_limit(energy, policy_version)
    options: dict[str, SelfProposal] = {}

    def add(kind: str, key: str, content: str, reason: str, refs, value: float, *, cost: float = 0.0,
            urgency: float = 0.0, uncertainty: float = 0.0) -> None:
        value = unit(value * SATED ** taken_up.get(key, 0.0))
        if (not value and kind != LOOK_BACK) or EFFORT[kind] > limit:
            return
        identifier = f"own:{kind}:{key}"
        options[identifier] = SelfProposal(identifier, kind, content, reason or content,
                                           tuple(dict.fromkeys((key, *refs))), value, effort=EFFORT[kind],
                                           character_cost=unit(cost), urgency=unit(urgency),
                                           uncertainty=unit(uncertainty))

    if not no_energy and energy <= 1 - energy:
        add("rest", "resource:energy", f"Remaining energy: {energy:.4f}", "Conserve remaining resources.",
            (), (1 - energy) ** 2)
    everyone = Personality.from_self(current_self, "") if current_self else Personality()
    by_key = {person.key: person for person in people}
    if reflect:
        waiting = [m for m in matters if m.kind == BACKLOG]
        if waiting:
            count = len(waiting)
            add("reflect", "experience:undigested", "\n".join(m.content for m in waiting),
                "Experience it has not yet digested.", tuple(m.id for m in waiting),
                (1 - REFLECT ** count) * (0.4 + 0.6 * everyone.curiosity))
        if _description_open(current_self):
            add("reflect", "self:description", "Self-description due for revision.",
                "Enough accepted change has gathered since the last description.", ("self:description",),
                (1 - REFLECT) * (0.4 + 0.6 * everyone.curiosity))
        think_over: list[tuple[float, str, str, str, tuple[str, ...], float, float]] = []
        for topic, item in (current_self.get("interests") or {}).items() if isinstance(current_self, dict) else ():
            if not isinstance(item, dict):
                continue
            questions = [q.strip() for q in (item.get("questions") or []) if isinstance(q, str) and q.strip()]
            if not questions:
                continue
            try:
                raw_weight = float(item.get("weight") or 0.0)
                if raw_weight <= 0:
                    continue
                strength = unit(raw_weight)
                if "confidence" in item:
                    strength = min(strength, unit(float(item["confidence"] or 0.0)))
            except (TypeError, ValueError):
                continue
            if not strength:
                continue
            key = f"self:interests:{topic}"
            raw_val = unit(strength * REFLECT_QUESTION * (0.4 + 0.6 * everyone.curiosity))
            eff_val = unit(raw_val * SATED ** taken_up.get(key, 0.0))
            if eff_val:
                refs = tuple(str(r) for r in (item.get("evidence_refs") or []))
                think_over.append((eff_val, key, f"{topic}: " + "; ".join(questions),
                                   "An open question in its developing self.", refs, raw_val,
                                   REFLECT_QUESTION_UNCERTAINTY))
        for matter in matters:
            if matter.id.startswith("unresolved:") and matter.strength:
                raw_val = unit(matter.strength * REFLECT_QUESTION * (0.4 + 0.6 * everyone.curiosity))
                eff_val = unit(raw_val * SATED ** taken_up.get(matter.id, 0.0))
                if eff_val:
                    think_over.append((eff_val, matter.id, matter.content,
                                       matter.reason or "Something left unresolved.", matter.refs, raw_val,
                                       REFLECT_QUESTION_UNCERTAINTY))
        seen_grievance: set[str] = set()
        for person in people:
            if person.dynamics.h <= 0 and person.dynamics.r <= 0:
                continue
            felt = Personality.from_self(current_self, person.name) if current_self else everyone
            held = unit(resentment(felt, person.dynamics))
            if not held:
                continue
            key = f"grievance:{person.key}"
            seen_grievance.add(key)
            raw_val = unit(held * REFLECT_GRIEVANCE)
            eff_val = unit(raw_val * SATED ** taken_up.get(key, 0.0))
            if eff_val:
                think_over.append((eff_val, key, f"Unresolved injury or grievance with {person.name}",
                                   "A live injury or grievance to think over.", (f"person:{person.key}",),
                                   raw_val, REFLECT_GRIEVANCE_UNCERTAINTY))
        for matter in matters:
            if matter.kind == GRIEVANCE and matter.id not in seen_grievance and matter.strength:
                person = by_key.get(matter.person)
                felt = Personality.from_self(current_self, person.name) if (current_self and person) else everyone
                held = unit(resentment(felt, person.dynamics)) if person else matter.strength
                if not held:
                    continue
                raw_val = unit(held * REFLECT_GRIEVANCE)
                eff_val = unit(raw_val * SATED ** taken_up.get(matter.id, 0.0))
                if eff_val:
                    refs = (f"person:{matter.person}", *matter.refs) if matter.person else matter.refs
                    think_over.append((eff_val, matter.id, matter.content,
                                       matter.reason or "A live injury or grievance to think over.", refs,
                                       raw_val, REFLECT_GRIEVANCE_UNCERTAINTY))
        if think_over:
            _, key, content, reason, refs, raw_val, unc = max(think_over, key=lambda item: (item[0], item[1]))
            add("reflect", key, content, reason, refs, raw_val, uncertainty=unc)
        if has_policy_feature(policy_version, PolicyFeature.LOOK_BACK):
            for matter in matters:
                if matter.kind != LOOK_BACK or matter.person not in by_key:
                    continue
                person = by_key[matter.person]
                felt = Personality.from_self(current_self, person.name) if current_self else everyone
                pull = max(closeness(felt, person.trust, state.bonding), resentment(felt, person.dynamics))
                add(LOOK_BACK, matter.id, matter.content, matter.reason, (f"person:{person.key}", *matter.refs),
                    LOOK_BACK_CHANGE * matter.strength * unit(pull), uncertainty=LOOK_BACK_UNCERTAINTY)
    plan_list = tuple(plans or ())
    managed_plan_ids = {
        str(getattr(getattr(rec, "plan", rec), "id", "") or getattr(rec, "id", ""))
        for rec in plan_list
    }
    if tools:
        for matter in matters:
            if matter.kind in {INTEREST, QUESTION, GOAL}:
                add("pursue", matter.id, matter.content, matter.reason, matter.refs, matter.strength,
                    uncertainty=0.3)
            elif matter.kind == PLAN:
                if matter.id.startswith("plan:") and matter.id[len("plan:"):] in managed_plan_ids:
                    continue
                # Unfinished work it started is a commitment: its pull does not wait for a mood.
                add("pursue", matter.id, matter.content, matter.reason, matter.refs, matter.strength,
                    urgency=0.3 * matter.strength, uncertainty=0.2)
            elif matter.kind == GRIEVANCE and matter.person in by_key:
                person = by_key[matter.person]
                felt = Personality.from_self(current_self, person.name) if current_self else everyone
                add("pursue", matter.id, matter.content, matter.reason, matter.refs,
                    unit(resentment(felt, person.dynamics)) * (1 - felt.forgiveness), uncertainty=0.3)
    # Carried plans (willingness-1.10+): continue_plan and drop_plan beside pursue/contact/reflect/rest.
    stalled_plan_contacts: dict[str, list[tuple[float, str, str, str, tuple[str, ...], float]]] = {}
    raw_interests = current_self.get("interests") if isinstance(current_self, dict) else {}
    for rec in plan_list:
        plan = getattr(rec, "plan", rec)
        plan_id = str(getattr(plan, "id", "") or getattr(rec, "id", ""))
        if not plan_id or not getattr(plan, "origin_decision_id", ""):
            continue
        status = getattr(plan, "status", None)
        if status not in (TaskStatus.PENDING, TaskStatus.IN_PROGRESS, TaskStatus.FAILED, TaskStatus.BLOCKED):
            continue
        steps = getattr(plan, "steps", ()) or ()
        remaining = [s for s in steps if s.status not in (TaskStatus.COMPLETED, TaskStatus.DROPPED)]
        if not remaining:
            continue
        stalled = status in (TaskStatus.FAILED, TaskStatus.BLOCKED)
        progress = plan.steps_completed / max(1, len(steps))
        step_tools = tuple(dict.fromkeys(s.tool_name for s in steps if s.tool_name))
        next_eff, next_risk, next_unc, rem_eff = plan_step_costs(plan, capability_lookup)
        plan_ref = f"plan:{plan_id}"
        sated_count = max(0.0, float(taken_up.get(plan_ref, 0.0)))
        retry_cost = unit(0.25 * min(2.0, sated_count)) if stalled else 0.0
        owner_kind = getattr(rec, "owner_kind", "person")
        if owner_kind == "person":
            rec_session = str(getattr(rec, "session_key", "") or "")
            rec_rel = str(getattr(rec, "rel_key", "") or "")
            person = by_key.get(rec_session) or by_key.get(rec_rel) or next(
                (p for p in people if rec_rel and (p.key == rec_rel or p.key.startswith(rec_rel + ":"))),
                None,
            )
            felt = Personality.from_self(current_self, person.name) if (current_self and person) else everyone
            trust = person.trust if person is not None else 0.5
            bond = plan_bond(trust, state.bonding, felt.affinity)
            resent = max(0.0, resentment(felt, person.dynamics)) if person is not None else 0.0
            absence_hours = max(0.0, (person.absence if person is not None else 0.0) / 3600.0)
            target_key = person.key if person is not None else (rec_session or rec_rel)
            person_ref = f"person:{target_key}" if target_key else plan_ref
            refs = tuple(dict.fromkeys((plan_ref, person_ref)))
            if next_eff <= limit and (tools or not step_tools):
                cont_id = f"own:continue_plan:{plan_id}"
                options[cont_id] = SelfProposal(
                    cont_id, "continue_plan", (plan.goal or plan_id)[:240],
                    "Continue accepted plan.", refs,
                    unit(0.20 * SATED ** sated_count),
                    effort=next_eff, character_cost=retry_cost, uncertainty=next_unc,
                    risk=next_risk, plan_id=plan_id,
                    plan_steps=tuple(s.id for s in remaining), plan_tools=step_tools,
                    plan_step_count=len(steps), plan_total_effort=rem_eff,
                    plan_progress=progress, plan_bond=bond, plan_resentment=resent,
                    plan_for_person=True, plan_accepted=True, plan_stalled=stalled,
                    plan_absence_hours=absence_hours,
                )
            drop_id = f"own:drop_plan:{plan_id}"
            options[drop_id] = SelfProposal(
                drop_id, "drop_plan", (plan.goal or plan_id)[:240],
                "Drop accepted plan.", refs,
                0.0, effort=0.0, risk=next_risk,
                disclosure_cost=unit(0.25 + 0.55 * bond * plan_duty(felt)),
                plan_id=plan_id,
                plan_steps=tuple(s.id for s in remaining), plan_tools=step_tools,
                plan_step_count=len(steps), plan_total_effort=rem_eff,
                plan_progress=progress, plan_bond=bond, plan_resentment=resent,
                plan_for_person=True, plan_accepted=True, plan_stalled=stalled,
                plan_absence_hours=absence_hours,
            )
            if stalled and person is not None and person.reachable:
                held = unit(resentment(felt, person.dynamics))
                worth = unit(0.55 * bond * (0.5 + 0.5 * felt.value("honesty")))
                stalled_plan_contacts.setdefault(person.key, []).append((
                    worth, plan_ref, (plan.goal or plan_id)[:240],
                    "A step in their plan stalled and could not finish.",
                    (plan_ref,), 0.5 * held,
                ))
        else:
            interest_key = str(getattr(rec, "interest_key", "") or "")
            interest_w = 0.5
            if interest_key.startswith("self:interests:") and isinstance(raw_interests, dict):
                irec = raw_interests.get(interest_key[len("self:interests:"):])
                if isinstance(irec, dict):
                    try:
                        interest_w = unit(abs(float(irec.get("weight", 0.5))))
                    except (TypeError, ValueError):
                        interest_w = 0.5
            refs = tuple(dict.fromkeys(r for r in (plan_ref, interest_key) if r))
            if next_eff <= limit and (tools or not step_tools):
                cont_id = f"own:continue_plan:{plan_id}"
                options[cont_id] = SelfProposal(
                    cont_id, "continue_plan", (plan.goal or plan_id)[:240],
                    "Continue own multi-step plan.", refs,
                    unit(interest_w * SATED ** sated_count),
                    effort=next_eff, character_cost=retry_cost, uncertainty=next_unc,
                    risk=next_risk, plan_id=plan_id,
                    plan_steps=tuple(s.id for s in remaining), plan_tools=step_tools,
                    plan_step_count=len(steps), plan_total_effort=rem_eff,
                    plan_progress=progress, plan_for_person=False, plan_accepted=True,
                    plan_stalled=stalled,
                )
            drop_id = f"own:drop_plan:{plan_id}"
            options[drop_id] = SelfProposal(
                drop_id, "drop_plan", (plan.goal or plan_id)[:240],
                "Drop own plan.", refs,
                interest_w, effort=0.0, risk=next_risk,
                plan_id=plan_id,
                plan_steps=tuple(s.id for s in remaining), plan_tools=step_tools,
                plan_step_count=len(steps), plan_total_effort=rem_eff,
                plan_progress=progress, plan_for_person=False, plan_accepted=True,
                plan_stalled=stalled,
            )
    for prop in plan_proposals or ():
        if isinstance(prop, SelfProposal) and prop.effort <= limit:
            options[prop.id] = prop
    shareable = max((m for m in matters if m.kind in {INTEREST, QUESTION, "opinion"} and m.substantive),
                    key=lambda m: m.strength * SATED ** taken_up.get(m.id, 0.0), default=None)
    for person in people:
        if not person.reachable:
            continue
        felt = Personality.from_self(current_self, person.name) if current_self else everyone
        held = unit(resentment(felt, person.dynamics))
        missed = 1 - math.exp(-max(0.0, person.absence) / (ABSENCE_HOURS * 3600))
        ease = (1 - person.dynamics.h) * (1 - person.dynamics.r)
        reasons = []   # (worth, key, content, reason, refs, cost)
        for matter in matters:
            if matter.person != person.key:
                continue
            if matter.kind == FOLLOW_UP:
                care = 0.5 + 0.25 * (felt.value("kindness") + felt.value("loyalty"))
                reasons.append((matter.strength * care, matter.id, matter.content, matter.reason, matter.refs,
                                0.5 * held))
            elif matter.kind == GRIEVANCE:
                # Having it out is its own reason, by how assertive the character is.
                reasons.append((held * felt.assertiveness, matter.id, matter.content, matter.reason,
                                matter.refs, 0.3 * closeness(felt, person.trust, state.bonding)))
        if shareable is not None:
            sharing = shareable.strength * (0.4 + 0.6 * _sociable(felt)) * (0.5 + 0.5 * person.trust) * ease
            if has_policy_feature(policy_version, PolicyFeature.TIME_APART):
                sharing *= time_apart(person)
            reasons.append((sharing, shareable.id, shareable.content, shareable.reason, shareable.refs, 0.5 * held))
        if person.key in stalled_plan_contacts:
            reasons.extend(stalled_plan_contacts[person.key])
        company = (COMPANY * _sociable(felt) * (0.5 + 0.5 * state.bonding) * ease + 0.35 * felt.affinity) * missed
        reasons.append((company, f"person:{person.key}", f"Time since the last exchange with {person.name}",
                        "Their company.", (), 0.5 * held))
        worth, key, content, reason, refs, cost = max(reasons, key=lambda item: item[0] - item[5])
        if no_energy:
            cost += unanswered_cost(person.unanswered, felt.pride)
        option_key = f"{person.key}|{key}"
        value = unit(worth) * UNANSWERED ** max(0, person.unanswered) * SATED ** taken_up.get(key, 0.0)
        if value and EFFORT["contact"] <= limit:
            identifier = f"own:contact:{option_key}"
            options[identifier] = SelfProposal(
                identifier, "contact", content, reason or content,
                tuple(dict.fromkeys((f"person:{person.key}", key, *refs))), unit(value),
                effort=EFFORT["contact"], character_cost=unit(cost), uncertainty=unit(0.3 * (1 - person.trust)))
    # A computational bound on alternatives, never a behavioural quota.
    # When plans are present and total options exceed MAX_PROPOSALS, keep plan moves first
    # so zero-character_value drop_plan options are not dropped behind low-weight items.
    ordered = sorted(options.values(), key=lambda o: (-o.character_value, o.id))
    if len(ordered) <= MAX_PROPOSALS or (not plan_list and not plan_proposals):
        return tuple(ordered[:MAX_PROPOSALS])
    plan_opts = [o for o in ordered if o.kind in PLAN_ACTIONS]
    other_opts = [o for o in ordered if o.kind not in PLAN_ACTIONS]
    kept = (plan_opts + other_opts)[:MAX_PROPOSALS]
    return tuple(sorted(kept, key=lambda o: (-o.character_value, o.id)))


def decide_wake(personality: Personality, state: DecisionState, options: tuple[SelfProposal, ...], *,
                character_seed: int, turn_id: str, soul_version: int = 2,
                draw: tuple[float, ...] | None = None, draw_source: str = "",
                policy_version: str = POLICY_VERSION) -> TurnDecision:
    """The one decision of a wake: the same function, scope ``self``, no request, the options as intentions."""
    relationship = RelationshipDynamics(schema_version=state_version_for(policy_version))
    return decide(personality, state, relationship, Perception(), (),
                  character_seed=character_seed, relationship_id="self", turn_id=turn_id,
                  soul_version=soul_version, scope="self", proposals=options, draw=draw,
                  draw_source=draw_source, policy_version=policy_version)


def action_of(decision: TurnDecision) -> str:
    """Which action a wake's decision came to."""
    chosen = decision.selected_intention
    return chosen.kind if chosen is not None and chosen.kind in WAKE_ACTIONS else "nothing"


def contact_target(intention: SelfProposal) -> str:
    """The key of the person a ``contact`` intention is for."""
    for ref in intention.evidence_refs:
        if ref.startswith("person:"):
            return ref[len("person:"):]
    return ""


def matter_of(intention: SelfProposal) -> str:
    """The id of the matter an intention takes up (what satiation is counted against)."""
    refs = [ref for ref in intention.evidence_refs if not ref.startswith("person:")]
    return refs[0] if refs else (intention.evidence_refs[0] if intention.evidence_refs else "")


def about_something_open(intention: SelfProposal) -> bool:
    """Whether it takes up what is open with a person: what it put off, a grievance, word of a plan.

    That does not wait for the time since they last spoke (:func:`time_apart`), as talk for its own sake does.
    """
    return matter_of(intention).startswith(_OPEN_WITH_A_PERSON)


def worth_over_nothing(decision: TurnDecision) -> dict[str, tuple[float | None, float | None]]:
    """What each option of a wake was worth beyond doing nothing, by its id: before chance, and after it.

    Before chance is the same decision made again without its random element. Doing nothing is worth what
    the moment is worth with no option in it: nobody is there to be spoken to, so chance enters the worth of
    an option and never that of doing nothing. None stands for an option that could not be taken.
    """
    def without_chance(options: tuple[SelfProposal, ...]) -> TurnDecision:
        return decide(decision.personality, decision.state, decision.relationship, decision.perception, (),
                      character_seed=0, relationship_id="self", turn_id=decision.turn_id,
                      soul_version=decision.soul_version, scope=decision.scope, proposals=options, noise=0.0,
                      policy_version=decision.policy_version)

    nothing = without_chance(()).utility
    before = dict(without_chance(decision.proposals).proposal_utilities)
    return {name: tuple(None if worth is None else worth - nothing for worth in (before[name], after))
            for name, after in decision.proposal_utilities}


def describe(options: tuple[SelfProposal, ...], decision: TurnDecision | None = None) -> list[dict[str, Any]]:
    """The options as a record for the study log.

    With the wake's ``decision``, also what each was worth over doing nothing (:func:`worth_over_nothing`).
    """
    record = [{"id": o.id, "kind": o.kind, "value": round(o.character_value, 4), "cost": round(o.character_cost, 4),
               "effort": o.effort, "urgency": round(o.urgency, 4), "uncertainty": round(o.uncertainty, 4)}
              for o in options]
    if decision is not None:
        worth = worth_over_nothing(decision)
        for item in record:
            before, after = worth[item["id"]]
            item["worth_over_nothing_without_draw"] = None if before is None else round(before, 4)
            item["worth_over_nothing"] = None if after is None else round(after, 4)
    return record
