"""The character's own moments, as the pipeline carries them out.

A wake of the life loop is one decision of scope ``self`` made by
``core.willingness.decide`` over the options ``core.own_life`` builds from the
agenda. What it selects is then carried out here:

* nothing or rest: nothing runs;
* reflect: one waiting experience is digested (the fast lane develops), and the
  character's own description is rewritten when that is due;
* look_back: one change of view is brought to bear on earlier exchanges with a person;
* pursue: tools of its own choosing, inside the owner's permission level and
  its own folder, under the execution scope of that decision; or the next steps
  of a plan it had started;
* contact: a message to a person. The message is a decision of its own, made
  with that person's relationship, and it is written, thought about, reviewed
  and gated exactly like a reply.

Every one of these leaves a study-log entry of kind ``own_activity`` with the
decision, the private thought and the receipts. Nothing here reads wording,
holds a threshold or supplies text for the character to say.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import logging
import os
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Callable

from core import spontaneity
from core.action_variables import derive_action_variables
from core.affect import resolve_affect
from core.clock import clock as time
from core.clock import identifiers as uuid
from core.clock import local_moment
from core.conversation_marks import OWN_MESSAGE, UNANSWERED
from core.dual_process.generator import prompt_memory_context
from core.dual_process.tool_loop import _refusal_receipt, continue_plan, plan_step_gate
from core.grants import execution_scope, plan_step_operands
from core.inference import CallCapReached, call_cap_refusals, call_telemetry, generate, inference_turn
from core.inference_errors import ResearchBudgetExceeded, ResearchStudyLimit
from core.own_life import (
    ENERGY_USE, FOLLOW_UP, GOAL, GRIEVANCE, LOOK_BACK, PLAN, QUESTION, Matter, Person, about_something_open, action_of,
    contact_target, decide_wake, describe, faded, matter_of, own_matters, settle, time_apart, unanswered_cost, wake_options,
)
from core.policy_versions import PolicyFeature, has_policy_feature
from core.proactive import trace_of
from core.request_routing import LEARNING
from core.self_intent import propose_own_plan, unfinished_plan_load
from core.strategy import agency_summary
from core.task_planning import prepare_retry
from core.types import (
    AppraisalFrame, InnerDialogueTrace, PipelineContext, TaskPlan, TaskStatus, TaskStep, ToolCategory, ToolResult, ToolTrace,
)
from core.willingness import (
    DecisionState, Personality, RelationshipDynamics, RequestComponent, SelfProposal, TurnDecision,
    as_written, closeness, commit_relationship, draw_size, injury_pools, proposal_terms, relationship_mood_deltas,
    relationship_snapshot, resentment, unit,
)
from pipeline.types import DebugState, PipelineResponse, _TurnState
from runtime.learning_reach import ReachContext

log = logging.getLogger(__name__)

OWN_FOLDER = "own"          # the character's own folder, inside the tools workspace
MESSAGE = "message"         # the one component of a message of its own
OWN_CALLS = 5               # generation calls one own moment may spend, like a turn
OWN_ACTIONS = 3             # the most tool actions one wake may take, when no owner setting says (life_actions_per_wake)
# Which tools a moment of its own may never use, whatever the owner's level. Skills are the
# owner's settings, and no level lets its own activity change them. A person, the owner
# included, is reached only through a message of its own, which is decided, written, reviewed
# and gated (own_message): never through a tool.
OWNER_SETTINGS = "skills."
REACHES_A_PERSON = frozenset({"self.alert_owner"})
OWN_WEB_READING = frozenset({"web.search", "web.fetch"})
WIDE_LEVELS = frozenset({"autonomous", "high_risk"})
# Machine reason codes returned by the single own-tool permission table
# (shared by between-chats pursuits and in-conversation own actions).
OWN_TOOL_ALLOWED = "allowed"
REFUSE_TOOLS_DISABLED = "tools_disabled"
REFUSE_NOT_ENABLED = "tool_not_enabled"
REFUSE_OWNER_SETTINGS = "owner_settings"
REFUSE_REACHES_A_PERSON = "reaches_a_person"
REFUSE_AUTONOMY_OFF = "autonomy_off"
REFUSE_NETWORK_DISALLOWED = "network_disallowed"
REFUSE_OUTSIDE_OWN_FOLDER = "outside_own_folder"
REFUSE_LEVEL_TOO_LOW = "level_too_low"
# What a message of its own came to, besides the delivery gate's own outcomes.
CAP_STOPPED = "stopped_by_call_cap"     # the hourly cap on its own calls stopped it: nothing was sent
PLAN_NOT_TAKEN = "not_taken"            # another path held the plan it chose, so nothing of it ran (Round H3)
NOT_DELIVERED = "not_delivered"         # approved, but the channel did not take it
DELIVERED = frozenset({"posted", "sent", "returned"})   # a delivery report's status when the message arrived


@dataclass
class OwnMoment:
    """One wake between its decision and its record."""
    st: _TurnState
    decision: TurnDecision
    options: tuple[SelfProposal, ...]
    matters: tuple[Matter, ...]
    people: tuple[Person, ...]
    record: dict[str, Any] = field(default_factory=dict)
    plans: tuple[Any, ...] = ()
    plan_proposal_outcome: Any = None
    # How close each of ``people`` is, by key, as the options were weighed: for the study log.
    closeness: dict[str, float] = field(default_factory=dict)

    @property
    def action(self) -> str:
        return action_of(self.decision)

    @property
    def intention(self) -> SelfProposal | None:
        return self.decision.selected_intention

    @property
    def matter(self) -> Matter | None:
        chosen = self.intention
        if chosen is None:
            return None
        wanted = matter_of(chosen)
        return next((m for m in self.matters if m.id == wanted), None)

    @property
    def learning_plan(self) -> Any | None:
        chosen = self.intention
        if chosen is None or chosen.kind not in ("continue_plan", "drop_plan"):
            return None
        return next((rec for rec in self.plans if rec.id == chosen.plan_id and rec.is_learning), None)

    @property
    def target(self) -> str:
        """The person a contact, look-back or plan concerns."""
        chosen = self.intention
        if chosen is None:
            return ""
        if chosen.kind in ("contact", LOOK_BACK):
            return contact_target(chosen)
        if chosen.kind in ("continue_plan", "drop_plan") and chosen.plan_for_person:
            person_ref = contact_target(chosen)
            if person_ref:
                return person_ref
            for rec in self.plans:
                if getattr(rec, "id", "") == chosen.plan_id:
                    return str(getattr(rec, "session_key", "") or getattr(rec, "rel_key", "") or "")
        matter = self.matter
        return matter.person if matter is not None and matter.kind == PLAN else ""


class OwnLifeMixin:
    """Mixed into ``CognitivePipeline``. Uses its stores, backends, study log and delivery gate."""

    def _learning_context(self, *, include_relationship: bool = True) -> ReachContext | None:
        """Live relationship state and the very engine the next turn/wake will use."""
        if self._research_mode:
            return None
        canonical = self._own_life_rel_key if include_relationship else ""
        live = {canonical: self._dynamics} if canonical and self._dynamics is not None else {}
        return ReachContext(live=live, engine=self.engine,
                            shared_mood=self._shared_mood, source_person=canonical,
                            backend=self._llm_backend_fast)

    # ------------------------------------------------------------------
    # What this conversation leaves open with its person
    # ------------------------------------------------------------------

    def person_matters(self, key: str = "") -> tuple[Matter, ...]:
        """Open matters between the character and this pipeline's person, from recorded state only."""
        key = key or self._own_life_session_key or self._own_life_rel_key or (self._bound_user_id or "")
        now = time.time()
        matters = []
        plan = self._running_plan()
        if plan is not None:
            remaining = sum(1 for step in plan.steps if step.status == TaskStatus.PENDING)
            if remaining:
                matters.append(Matter(f"plan:{plan.id}", PLAN, plan.goal or plan.id,
                                      unit(0.5 + 0.5 * remaining / max(1, len(plan.steps))),
                                      "Work it started and has not finished.", person=key))
        for item in self._follow_ups.values():
            strength = faded(float(item.get("strength", 0.0)), now - float(item.get("created_at", now)))
            if strength:
                matters.append(Matter(item["id"], FOLLOW_UP, item["description"], strength,
                                      "A matter it left open with this person.", person=key))
        dynamics = self._dynamics or RelationshipDynamics(schema_version=self._state_version)
        if dynamics.h or dynamics.r:
            matters.append(Matter(f"grievance:{key}", GRIEVANCE,
                                  json.dumps({"person": self._bound_user_id or key, "injury": round(dynamics.h, 3),
                                              "grievance": round(dynamics.r, 3)}),
                                  unit(max(dynamics.h, dynamics.r)), "What it holds against this person.",
                                  person=key))
        return tuple(matters)

    def inner_matters(self) -> tuple[Matter, ...]:
        """Matters of its own that this pipeline holds: unresolved tension and work it could not do."""
        matters = [Matter(f"unresolved:{item.id}", QUESTION, item.description or item.id, unit(item.intensity),
                          "Something left unresolved.")
                   for item in self.engine.active_unresolved() if item.intensity and (item.description or "").strip()]
        for gap in self._capability_gaps.values():
            need = str(gap.get("gap_type") or "").strip()
            if not need:
                continue
            try:
                weight = unit(0.25 + 0.06 * float(gap.get("recent_recurrence") or 0.0)
                              + 0.35 * float(gap.get("frustration_intensity") or 0.0))
            except (TypeError, ValueError):
                continue
            if weight:
                matters.append(Matter(f"gap:{gap.get('id') or need}", GOAL, need, weight,
                                      "Work it was asked for and had no means to do."))
        return tuple(matters)

    def as_person(self, key: str = "", *, reachable: bool = True) -> Person:
        from runtime.people import owner_only_active, resolve_rel_key, session_key_for

        cfg = getattr(self, "_runtime_config", None)
        rel_key = self._own_life_rel_key
        person_key = key
        if cfg is not None and owner_only_active(cfg):
            if rel_key:
                rel_key = resolve_rel_key(cfg, rel_key)
            if person_key and ":" in person_key:
                parts = person_key.split(":", 2)
                if len(parts) == 3:
                    person_key = session_key_for(cfg, parts[0], parts[1], parts[2])
                elif len(parts) == 2:
                    person_key = resolve_rel_key(cfg, person_key)
        user_id = self._bound_user_id or rel_key.partition(":")[2] or person_key
        if rel_key:
            self._refresh_relationship_state(user_id)
        profile = self.person_profiles.get_or_create(user_id)
        last = self._last_external_input_at if self._last_external_input_at is not None else self._last_turn_time
        if last is None and not self._research_mode:
            # Nobody has written in this chat (a new one, or one whose saved state was lost): that says
            # nothing of when they last wrote, and the relationship knows every chat with them.
            last = self.relationship_memory.last_exchange(user_id)
        wrote, now = self._last_own_message_at, time.time()
        return Person(person_key or user_id, user_id,
                      self._dynamics or RelationshipDynamics(schema_version=self._state_version),
                      unit(profile.trust),
                      absence=max(0.0, now - last) if last is not None else 0.0,
                      unanswered=self._own_unanswered, reachable=reachable, rel_key=rel_key,
                      spoken=last is not None,
                      own_message_age=max(0.0, now - wrote) if wrote is not None else None)

    def _note_open_matters(self, st: _TurnState) -> None:
        """Keep what a delivered turn left open with the person, from the decision and the receipts.

        * A delivered ``defer`` intention put off the parts it stood in for.
        * A granted task that names a capability and for which nothing was
          executed this turn was undertaken and not carried out.

        Neither is read from what was said.
        """
        decision = st.turn_decision
        if decision is None or decision.scope != "user" or not st.debug.delivery_outcome.startswith("delivered"):
            return
        chosen_delivery = (
            st.debug.delivery_outcome.startswith("delivered")
            if self._research_mode
            else st.debug.delivery_outcome in {"delivered", "delivered_uncertain"}
        )
        self._own_unanswered = 0
        components = {item.component.id: item for item in decision.components}
        left = []
        chosen = decision.selected_intention
        if chosen is not None and chosen.kind == "defer" and chosen_delivery:
            left += [components[cid].component for cid in chosen.instead_of if cid in components]
        deferred_plan_steps = (
            frozenset(chosen.plan_steps[chosen.plan_turn_carry:])
            if not self._research_mode and chosen is not None and chosen.kind == "accept_plan"
            else frozenset()
        )
        trace = st.debug.tool_trace
        ran = {str(receipt.metadata.get("component_id") or "") for receipt in (trace.executed_results if trace else ())}
        left += [item.component for item in decision.components
                 if item.granted and item.component.kind == "task" and item.component.capability_requirements
                 and item.component.id not in ran and not item.component.continuation_of
                 and item.component.id not in deferred_plan_steps]
        for component in left:
            identifier = f"follow_up:{self._bound_user_id}:{decision.turn_id}:{component.id}"
            self._follow_ups[identifier] = {
                "id": identifier, "description": self._asked_in_words(st, component),
                "strength": unit(max(component.user_value, component.user_urgency)),
                "created_at": time.time(), "turn_id": decision.turn_id, "component": component.id}
        for stale in sorted(self._follow_ups, key=lambda k: self._follow_ups[k]["created_at"])[:-16]:
            self._follow_ups.pop(stale)   # a bound on what is kept, oldest first

    # ------------------------------------------------------------------
    # Its own tools
    # ------------------------------------------------------------------

    def own_folder(self) -> str:
        """The character's own folder in the workspace; empty when no workspace is configured."""
        resolver = getattr(self._runtime_config, "resolved_tools_workspace", None)
        if not resolver or not getattr(self._runtime_config, "tools_enabled", False):
            return ""
        return os.path.join(os.path.realpath(resolver), OWN_FOLDER)

    def _inside_own_folder(self, arguments: dict | None) -> bool:
        folder = self.own_folder()
        path = (arguments or {}).get("path")
        if not folder or not isinstance(path, str) or not path.strip():
            return False
        root = os.path.dirname(folder)
        resolved = os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))
        return resolved == folder or resolved.startswith(folder + os.sep)

    def own_tools(self) -> list[str]:
        """The tools the character's own activity is offered: those allowed at the owner's level.

        Uses the single permission table (:meth:`own_tool_permission`) shared by
        between-chats activity and in-conversation actions. Nothing else is
        offered, so nothing else is proposed in normal operation. With tools
        off it is offered none.
        """
        if self._tool_executor is None:
            return []
        return [cap.name for cap in self._tool_executor.registry.list_tools()
                if self.own_tool_permission(cap.name)[0]]

    def own_tool_specs(self) -> list[dict[str, Any]]:
        """Allowed own-activity tools with their one-line purposes and schemas, as data."""
        if self._tool_executor is None:
            return []
        specs: list[dict[str, Any]] = []
        for cap in self._tool_executor.registry.list_tools():
            if not self.own_tool_permission(cap.name)[0]:
                continue
            specs.append({
                "name": cap.name,
                "description": str(cap.description or "").splitlines()[0].strip(),
                "category": cap.category.value,
                "requires_network": bool(getattr(cap, "requires_network", False)),
                "arg_schema": dict(cap.arg_schema or {}),
            })
        return specs

    def own_tool_permission(self, name: str, arguments: dict | None = None) -> tuple[bool, str, str]:
        """Single permission table for the character's own tool use (between chats and in chat).

        Returns ``(allowed, machine_reason_code, detail)``. With ``arguments``
        None it is asked only whether the tool can be offered.

        * Tools off: none at all.
        * Never, at any level: the owner's skills, and a tool that reaches a person.
        * ``off``: only its own inner tools (``self.*`` that reach no network and nobody).
        * ``assisted`` (the default): those, local reading, web search and web
          fetch (named explicitly), and writing inside its own folder. No
          browser tools, shell, or writing outside its own folder.
        * ``autonomous``, ``high_risk``: whatever else the owner enabled.
        """
        config = self._runtime_config
        if self._tool_executor is None or (config is not None and not getattr(config, "tools_enabled", False)):
            return False, REFUSE_TOOLS_DISABLED, "The owner has not enabled tools."
        capability = self._tool_executor.registry.get(name)
        if capability is None:
            return False, REFUSE_NOT_ENABLED, "Not a tool the owner enabled."
        if name.startswith(OWNER_SETTINGS):
            return False, REFUSE_OWNER_SETTINGS, (
                "Skills are the owner's settings; no permission level lets its own activity change them."
            )
        if name in REACHES_A_PERSON:
            return False, REFUSE_REACHES_A_PERSON, (
                "A person is reached only through a message of its own, never through a tool."
            )
        level = (self._autonomy_level or "assisted").strip().lower()
        network = bool(getattr(capability, "requires_network", False))
        if name.startswith("self.") and not network and capability.category != ToolCategory.EXTERNAL_ACTION:
            return True, OWN_TOOL_ALLOWED, ""   # its own inner tools: notes and logs of its own, which reach nobody
        if level in WIDE_LEVELS:
            return True, OWN_TOOL_ALLOWED, ""
        if level == "off":
            return False, REFUSE_AUTONOMY_OFF, (
                "Tool autonomy is off: its own activity uses only its own inner tools."
            )
        if name in OWN_WEB_READING:
            return True, OWN_TOOL_ALLOWED, ""
        if network:
            return False, REFUSE_NETWORK_DISALLOWED, (
                f"{name!r} reaches the network, which the owner's level ({level}) does not allow its own activity."
            )
        if capability.category in (ToolCategory.READ_ONLY, ToolCategory.COGNITIVE):
            return True, OWN_TOOL_ALLOWED, ""
        if capability.category == ToolCategory.WRITE and _takes_path(capability):
            if arguments is None or self._inside_own_folder(arguments):
                return True, OWN_TOOL_ALLOWED, ""
            return False, REFUSE_OUTSIDE_OWN_FOLDER, (
                f"At the {level} level its own activity writes only inside its own folder."
            )
        return False, REFUSE_LEVEL_TOO_LOW, (
            f"{capability.category.value} tool {name!r} needs a wider level than {level}."
        )

    def _own_tool_refusal(self, name: str, arguments: dict | None = None) -> str | None:
        """Why the character's own activity may not use this tool, or None when it may.

        Delegates directly to :meth:`own_tool_permission` so between-chats
        activity and in-conversation own actions share one table.
        """
        allowed, _code, reason = self.own_tool_permission(name, arguments)
        return None if allowed else reason

    def _own_action_limit(self) -> int:
        try:
            return max(0, int(getattr(self._runtime_config, "life_actions_per_wake", OWN_ACTIONS)))
        except (TypeError, ValueError):
            return OWN_ACTIONS

    def _own_action_stop(self, st: _TurnState) -> str:
        """Why a pursuit takes no further tool action: the owner's limit is reached (research: or its energy is spent)."""
        budget = st.own_budget
        if budget is None:
            return ""
        if budget["taken"] >= budget["limit"]:
            return "the most tool actions the owner allows one wake were taken"
        if self.engine.uses_energy and self.engine.state.energy < budget["per_action"]:
            return "its energy is spent"
        return ""

    def _spend_own_action(self, st: _TurnState) -> None:
        budget = st.own_budget
        if budget is not None:
            budget["taken"] += 1
            if self.engine.uses_energy:
                budget["energy_used"] += self.use_energy(budget["per_action"])

    def use_energy(self, amount: float) -> float:
        """Take what carried-out activity used from the one reserve, where there is one. Returns what was taken."""
        engine = self.engine
        if not engine.uses_energy:
            return 0.0
        with engine.lock:
            before = engine.state.energy
            engine.state.energy = max(0.0, before - max(0.0, amount))
            return before - engine.state.energy

    def charge(self, moment: OwnMoment, amount: float) -> None:
        """Charge a moment for what it carried out, once, and keep the amount in its record (research mode only)."""
        if self.engine.uses_energy:
            moment.record["energy_used"] = round(moment.record.get("energy_used", 0.0) + self.use_energy(amount), 6)

    # ------------------------------------------------------------------
    # A wake
    # ------------------------------------------------------------------

    def can_reflect(self) -> bool:
        """Whether this pipeline can carry out a reflection wake."""
        config = self._runtime_config
        return bool(
            config is not None
            and getattr(config, "data_dir", None)
            and self._features.life_history_context
            and self._autobiographical_learning
        )

    def _look_back_matters(self, people: tuple[Person, ...]) -> tuple[Matter, ...]:
        if (not has_policy_feature(self._policy_version, PolicyFeature.LOOK_BACK)
                or not self.can_reflect() or not self._features.relationship_memory
                or self._llm_backend_fast is None):
            return ()
        from runtime.life_history import LifeHistoryStore, life_history_db_path

        by_relationship = {person.rel_key: person.key for person in people if person.rel_key}
        if not by_relationship or not os.path.isfile(life_history_db_path(self._runtime_config)):
            return ()
        now = time.time()
        with LifeHistoryStore(self._runtime_config, read_only=True) as history:
            return tuple(
                Matter(item["id"], LOOK_BACK, "A changed view bears on earlier exchanges.",
                       faded(abs(item["size"]), now - item["at"]), person=by_relationship[item["person"]])
                for item in history.pending_look_backs() if item["person"] in by_relationship
            )

    def begin_wake(self, matters: tuple[Matter, ...] = (), people: tuple[Person, ...] = (), *,
                   taken_up: dict[str, float] | None = None,
                   plans: tuple[Any, ...] | list[Any] | None = None) -> OwnMoment:
        """Decide what to do with this moment and write the private thought. Nothing is carried out yet."""
        self.complete_pending_thought()
        self.complete_pending_lie_capture()
        self.complete_pending_development()
        user_id = self._bound_user_id or "self"
        self._ensure_bound_user(user_id)
        debug = DebugState(user_message="[own moment]", user_id=user_id)
        if self._research_mode:
            debug._research_mode = True
        st = _TurnState(user_message="", user_id=user_id, debug=debug, self_directed=True, own_life=True)
        st.t_total = time.perf_counter()
        st.life_history_context = self._load_life_history_context()
        self._capture_developing_self(st)
        if self._shared_mood is None:   # else the life loop has just done it
            self._pass_time()
        self._note_mood(st)
        self._turn_index += 1
        st.turn_id = f"wake:{self._turn_index}"
        whole = self._effective_self or st.developing_self
        policy_version = self._policy_version
        has_plans = has_policy_feature(policy_version, PolicyFeature.PLANS)
        open_plans: tuple[Any, ...] = ()
        if has_plans:
            if plans is not None:
                open_plans = tuple(plans)
            else:
                all_open, _ = self._load_open_plans(user_id)
                open_plans = tuple(all_open)
        plan_load = unfinished_plan_load(open_plans) if has_plans else 0.0
        state = self._decision_state(trust=0.5, unfinished_plan_load=plan_load)
        matters = (*own_matters(st.developing_self, st.life_history_context, state.energy,
                                include_questions=self._research_mode, policy_version=policy_version),
                   *self.inner_matters(), *matters, *self._look_back_matters(tuple(people)))
        matters = tuple({m.id: m for m in matters}.values())
        cap_lookup = self._tool_executor.registry.get if self._tool_executor is not None else None
        base_options = wake_options(
            whole, matters, tuple(people), state, tools=bool(self.own_tools()),
            taken_up=taken_up, reflect=self.can_reflect(),
            plans=open_plans, capability_lookup=cap_lookup, policy_version=policy_version,
        )
        personality = Personality.from_self(st.developing_self, "")
        plan_outcome = None
        options = base_options
        if (has_plans and self._tool_executor is not None and self.own_tools()
                and self._action_proposer is not None and self._llm_backend_fast is not None):
            plan_outcome = propose_own_plan(
                backend=self._llm_backend_fast,
                current_self=st.developing_self,
                personality=personality,
                state=state,
                tool_specs=self.own_tool_specs(),
                capability_lookup=cap_lookup,
                taken_up=taken_up,
                own_folder=OWN_FOLDER if self.own_folder() else "",
                own_folder_entries=self._own_folder_entries(),
                existing_plans=[
                    {"id": r.id, "goal": r.plan.goal[:120], "status": r.status}
                    for r in open_plans[:8]
                ],
                competing=base_options,
                prefix="own",
                policy_version=policy_version,
            )
            if plan_outcome.proposal is not None:
                options = wake_options(
                    whole, matters, tuple(people), state, tools=bool(self.own_tools()),
                    taken_up=taken_up, reflect=self.can_reflect(),
                    plans=open_plans, plan_proposals=(plan_outcome.proposal,),
                    capability_lookup=cap_lookup, policy_version=policy_version,
                )
        size = draw_size(0, len(options), policy_version=policy_version)
        if self._draw_source is not None:
            random_element = dict(draw=self._draw_source(size), draw_source="injected")
        elif self._research_mode:
            random_element = {}
        else:
            random_element = dict(draw=spontaneity.fresh_draw(size), draw_source=spontaneity.SOURCE)
        decision = decide_wake(personality, state, options,
                               character_seed=self.soul.character_seed, turn_id=st.turn_id,
                               soul_version=self.soul.schema_version,
                               policy_version=policy_version, **random_element)
        chosen = decision.selected_intention
        st.user_message = chosen.content if chosen is not None else ""
        st.turn_decision = decision
        st.agency_decision = agency_summary(decision)
        debug.turn_decision, debug.agency_decision = decision, st.agency_decision
        debug.decision_snapshots.append({"stage": "committed_before_execution", **decision.to_dict()})
        debug.proactive_trace = trace_of(decision, matters)
        self._study_begin(st, decision)
        # A moment in which it does nothing without chance changing anything stays cheap:
        # no thought is asked for, and no call spent. When chance changed the outcome to
        # nothing, write the private thought like for any other spontaneous choice.
        ask_thought = chosen is not None or st.noise_changed_outcome
        self._think(st, own_activity=True, not_due="" if ask_thought else "nothing was chosen")
        return OwnMoment(
            st, decision, options, matters, tuple(people),
            plans=open_plans, plan_proposal_outcome=plan_outcome,
            closeness={person.key: closeness(Personality.from_self(whole, person.name), person.trust, state.bonding)
                       for person in people if injury_pools(person.dynamics)},
        )

    def end_wake(self, moment: OwnMoment, *, delivered: str = "", outcome: str = "") -> dict:
        """Complete the study entry. In research mode energy was charged as the activity was carried out (:meth:`charge`)."""
        st = moment.st
        if self.engine.uses_energy:
            moment.record.setdefault("energy_used", 0.0)
        plan_out = moment.plan_proposal_outcome
        if not self._research_mode and plan_out is not None:
            plan_prop = getattr(plan_out, "proposal", None)
            if plan_prop is not None and moment.action != "start_plan":
                now_ts = time.time()
                plan_prices = {
                    name: round(float(val), 4)
                    for name, val in proposal_terms(
                        plan_prop, moment.decision.personality, moment.decision.state,
                        policy_version=moment.decision.policy_version,
                    )
                }
                draw_vals = [round(float(u), 4) for u in moment.decision.draw]
                steps_total = int(
                    getattr(plan_prop, "plan_step_count", 0)
                    or len(getattr(plan_out, "steps_spec", ()) or ())
                )
                st.plan_events.extend([
                    {
                        "at": now_ts,
                        "kind": "proposed",
                        "plan_id": "",
                        "goal": plan_prop.content,
                        "interest_key": matter_of(plan_prop),
                        "steps_total": steps_total,
                        "source": "wake",
                        "turn_id": st.turn_id,
                        "entry_id": st.study_entry,
                    },
                    {
                        "at": now_ts,
                        "kind": "declined",
                        "plan_id": "",
                        "goal": plan_prop.content,
                        "interest_key": matter_of(plan_prop),
                        "utility": round(float(moment.decision.utility), 4),
                        "prices": plan_prices,
                        "draw": draw_vals,
                        "source": "wake",
                        "turn_id": st.turn_id,
                        "entry_id": st.study_entry,
                    },
                ])
            if getattr(plan_out, "proposed_plan", None) or getattr(plan_out, "skipped_reason", ""):
                moment.record.setdefault("plan_proposal", {
                    "status": getattr(plan_out, "status", ""),
                    "skipped_reason": getattr(plan_out, "skipped_reason", ""),
                    "proposed_plan": getattr(plan_out, "proposed_plan", None),
                })
        self._show_mood(st.debug)
        st.debug.delivery_outcome = outcome or f"own_{moment.action}"
        record = self._own_activity_record(st, delivered, st.debug.delivery_outcome)
        plans_summary = [
            {
                "id": getattr(rec, "id", ""),
                "owner_kind": getattr(rec, "owner_kind", ""),
                "rel_key": getattr(rec, "rel_key", ""),
                "session_key": getattr(rec, "session_key", ""),
                "goal": getattr(getattr(rec, "plan", rec), "goal", "")[:160],
                "status": getattr(rec, "status", ""),
            }
            for rec in (moment.plans or ())
        ]
        record.update({"action": moment.action,
                       "options": describe(moment.options, None if self._research_mode else moment.decision),
                       "agenda": [asdict(m) for m in moment.matters],
                       "people": [{"key": p.key, "name": p.name, "injury": p.dynamics.h, "grievance": p.dynamics.r,
                                   "trust": p.trust, "absence_seconds": round(p.absence),
                                   "unanswered": p.unanswered, "reachable": p.reachable,
                                   **({"time_apart": round(time_apart(p), 4)}
                                      if has_policy_feature(self._policy_version, PolicyFeature.TIME_APART) else {}),
                                   **injury_pools(p.dynamics),
                                   **({"closeness": moment.closeness[p.key]} if p.key in moment.closeness else {})}
                                  for p in moment.people],
                       **({"plans": plans_summary} if plans_summary else {}),
                       **moment.record})
        trace = st.debug.tool_trace
        if trace is not None:
            record["receipts"] = [{"tool": r.tool_name, "success": r.success, "output": str(r.output)[:2000],
                                   "error": r.error} for r in trace.executed_results]
        self._study_complete(st, record)
        return record

    def _reflection_subject(self, moment: OwnMoment, current_self: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Build the data-only subject payload for a bounded non-backlog reflection."""
        chosen = moment.intention
        wanted = matter_of(chosen) if chosen is not None else ""
        matter = moment.matter
        if wanted.startswith("self:interests:"):
            from runtime.developing_self import record_id

            topic = wanted[len("self:interests:"):]
            record = (current_self.get("interests") or {}).get(topic)
            record = record if isinstance(record, dict) else {}
            questions = [q.strip() for q in (record.get("questions") or []) if isinstance(q, str) and q.strip()]
            return {
                "kind": "open_question",
                "key": wanted,
                "record_id": record_id("interests", topic),
                "domain": "interests",
                "topic": topic,
                "questions": questions,
                "description": str(record.get("description") or ""),
                "evidence_refs": list(record.get("evidence_refs") or []),
            }, []
        if wanted.startswith("unresolved:"):
            item_id = wanted[len("unresolved:"):]
            item = next((u for u in self.engine.active_unresolved() if str(u.id) == item_id), None)
            summary = (
                str(item.description or item.id)
                if item is not None
                else (matter.content if matter is not None else (chosen.content if chosen is not None else item_id))
            )
            intensity = round(float(item.intensity), 4) if item is not None else (
                round(float(matter.strength), 4) if matter is not None else 0.0
            )
            return {
                "kind": "unresolved",
                "key": wanted,
                "topic": summary[:120],
                "summary": summary,
                "intensity": intensity,
                "evidence_refs": list(matter.refs) if matter is not None else [],
            }, []
        if wanted.startswith("grievance:"):
            person_key = wanted[len("grievance:"):]
            if not person_key and chosen is not None:
                person_key = contact_target(chosen)
            person = next((p for p in moment.people if p.key == person_key), None)
            person_name = person.name if person is not None else (
                matter.person if matter is not None and matter.person else person_key
            )
            injury = round(float(person.dynamics.h), 4) if person is not None else (
                round(float(matter.strength), 4) if matter is not None else 0.0
            )
            grievance = round(float(person.dynamics.r), 4) if person is not None else 0.0
            return {
                "kind": "grievance",
                "key": wanted,
                "person": person_name,
                "person_key": person_key,
                "topic": person_name,
                "injury": injury,
                "grievance": grievance,
                "evidence_refs": list(matter.refs) if matter is not None else [],
            }, ([person_name] if person_name else [])
        return {
            "kind": "open_matter",
            "key": wanted,
            "topic": (chosen.content if chosen is not None else wanted)[:120],
            "summary": chosen.content if chosen is not None else "",
            "evidence_refs": list(matter.refs) if matter is not None else [],
        }, []

    def own_reflection(self, moment: OwnMoment | None = None) -> dict:
        """Carry out a chosen reflection: backlog digestion, due self-description, or thinking over state."""
        self.complete_pending_thought()
        self.complete_pending_lie_capture()
        self.complete_pending_development()
        config = self._runtime_config
        if not self.can_reflect():
            return {"status": "unavailable", "reason": "no life history"}
        from runtime.developing_self import DevelopingSelf
        from runtime.life_history import LifeHistoryStore
        backend = (
            None
            if self._llm_backend is None
            else SimpleNamespace(backend=self._llm_backend, generate=lambda system, user: generate(
                self._llm_backend, "self_development", system, user, optional=True))
        )
        wanted = matter_of(moment.intention) if (moment is not None and moment.intention is not None) else ""
        result: dict[str, Any] = {"status": "nothing_waiting"}
        try:
            with LifeHistoryStore(config) as store:
                store.reach = self._learning_context()
                if wanted == "self:description":
                    subject = {"kind": "self_description", "key": "self:description"}
                    if backend is None:
                        result = {"status": "unavailable", "subject": subject, "reason": "no_model"}
                    elif DevelopingSelf.description_open(store.effective_self()):
                        desc = store.describe_self(backend)
                        self._effective_self = store.effective_self()
                        status = "described" if desc.get("status") in {"written", "kept"} else desc.get("status", "unavailable")
                        result = {
                            "status": status,
                            "subject": subject,
                            "changed": bool(desc.get("changed")),
                            "description": desc,
                        }
                    else:
                        result = {"status": "nothing_waiting", "subject": subject}
                elif wanted and wanted != "experience:undigested":
                    subject, participants = self._reflection_subject(moment, store.effective_self())
                    result = store.reflect_on_subject(
                        subject=subject, llm_client=backend, participants=participants
                    )
                    if result.get("changed"):
                        self._effective_self = store.effective_self()
                else:
                    from runtime.people import is_owner_or_self_pending

                    held = tuple(
                        item["occurrence_id"] for item in store.pending_development(status="waiting")
                        if (item.get("metadata") or {}).get("held_by_session")
                        or not is_owner_or_self_pending(config, item)
                    )
                    digested = store.digest_pending_development(backend, limit=1, exclude=held)
                    if digested:
                        any_digested = any(item.get("status") != "undigested" for item in digested)
                        result = {"status": "digested" if any_digested else "not_digested", "backlog": digested}
                        if any_digested:
                            self._effective_self = store.effective_self()
                    elif store.pending_reads():
                        # A document or letter it decided to read that no model has read yet is
                        # undigested experience too, tried within the same bounded attempts.
                        reads = store.retry_pending_read(backend)
                        if reads:
                            digested = [item for item in reads if item.get("read")]
                            result = {"status": "digested" if digested else "not_digested", "reads": reads}
                            if digested:
                                self._effective_self = store.effective_self()
                    if not digested and self.long_term.has_pending_sessions():
                        sessions = self.digest_pending_sessions(llm_client=backend, limit=1)
                        if sessions:
                            digested = [
                                {"kind": "pending_session_digest", "summary": item.summary}
                                for item in sessions
                            ]
                            result = {"status": "digested", "backlog": digested}
                    if backend is not None and DevelopingSelf.description_open(store.effective_self()):
                        result["description"] = store.describe_self(backend)
                        self._effective_self = store.effective_self()
                        result["status"] = "digested" if result.get("status") == "digested" else "described"
        except (ResearchBudgetExceeded, ResearchStudyLimit, CallCapReached):
            raise
        except Exception as error:
            log.exception("Reflection failed")
            result = {"status": "unavailable", "error": type(error).__name__}
        if moment is not None and result.get("status") in {"reflected", "described"}:
            moment.record["self_development"] = {
                "subject": result.get("subject"),
                "changed": bool(result.get("changed")),
                **({"thought": result["thought"]} if result.get("thought") else {}),
                **({"records_consulted": result["records_consulted"]} if "records_consulted" in result else {}),
                **({"description": result["description"]} if "description" in result else {}),
                **(result.get("development") or {}),
            }
        return result

    def own_look_back(self, moment: OwnMoment, person: Person, *, turn_index: int = 0) -> dict:
        """Read and settle a selected look-back under the person's relationship lock."""
        if self._research_mode or moment.action != LOOK_BACK or moment.target != person.key or not person.rel_key:
            return {"status": "unavailable"}
        from core.memory.relationship import RelationshipMemory
        from runtime.life_history import LifeHistoryStore
        from runtime.look_back import apply_hindsight, read_look_back
        from runtime.storage import existing_user_db_path

        config = self._runtime_config
        user_dir = config.user_data_dir(person.rel_key)
        path = existing_user_db_path(user_dir)
        if not os.path.isfile(path):
            return {"status": "unavailable", "reason": "no_relationship"}
        identifier = matter_of(moment.intention)
        with LifeHistoryStore(config) as history, closing(RelationshipMemory(config.user_db_path(person.rel_key))) as ledger:
            matter = history.pending_look_back(identifier, person.rel_key)
            if matter is None:
                return {"status": "nothing_waiting"}
            result = ledger.look_back_result(person.name, identifier)
            if result is None:
                change = matter["change"]
                reading = read_look_back(self._llm_backend_fast, person=person.rel_key,
                                         change=change, episodes=matter["episodes"])
                now = time.time()
                current = history.effective_self()
                held = history.developing.held(current, change["domain"], change["key"])
                standing = held["standing"] if held else 0.0
                p = Personality.from_self(current, person.name)
                with self.engine.lock:
                    previous, index, trust = ledger.look_back_state(person.name)
                    mood_before = self.engine.mood()
                    state = DecisionState.from_mood(mood_before, self._policy_version, trust=trust)
                    previous = settle(previous, p, state, now)
                    dynamics, after = apply_hindsight(
                        reading["facts"], previous, p, state, standing=standing, now=now, matter=identifier,
                        target_version=self._state_version,
                    )
                    # What it does to the mood, the character's own swing included, is recorded as it is applied.
                    felt = relationship_mood_deltas(p, previous, dynamics, bonding=state.bonding)
                    mood_after = {**mood_before, **self.engine.after_deltas(felt)}
                    result = {
                        **matter, **reading, "looked_back_at": now, "standing": standing,
                        "before": relationship_snapshot(p, previous, state),
                        "after": relationship_snapshot(p, dynamics, after),
                        "mood": {"before": mood_before, "after": mood_after},
                    }
                    if reading["status"] == "reviewed":
                        moved = dynamics != previous or after.trust != state.trust
                        updated = replace(dynamics, updated_at=now, last_turn_id=identifier) if moved else None
                        saved = ledger.save_look_back(person.name, identifier, result, dynamics=updated,
                                                      turn_index=max(turn_index, index) + 1, trust=after.trust)
                        if saved:
                            self.engine.apply_deltas(felt)
                        else:
                            result = ledger.look_back_result(person.name, identifier)
                if self._own_life_store is not None:
                    self._own_life_store.take_up(identifier, rel_key=person.rel_key)
            entry = history.publish_look_back(person.name, result)
            return {"status": result["status"], "entry_id": entry, "reason": result.get("reason", "")}

    def reflect_on_held(self, user_id: str) -> dict:
        """Digest the turns this conversation still holds undigested (its person is not talking now)."""
        self.complete_pending_development()
        if (self._research_mode or not self._autobiographical_learning or not self._development_history
                or self._runtime_config is None):
            return {"status": "nothing_waiting"}
        backend = SimpleNamespace(backend=self._llm_backend, generate=lambda system, user: generate(
            self._llm_backend, "self_development", system, user, optional=True))
        try:
            held = self._ingest_live_development(user_id, backend)
            return {"status": "not_digested" if held.get("pending") else "digested", "held": held}
        except (ResearchBudgetExceeded, ResearchStudyLimit, CallCapReached):
            raise
        except Exception as error:
            return {"status": "unavailable", "error": type(error).__name__}

    def _develop_from_own_results(
        self,
        turn_id: str,
        chosen: SelfProposal | None,
        results: list[Any],
        *,
        occurrence_prefix: str = "pursuit",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Feed successful, non-refused own-action tool outputs into grounded two-lane development."""
        read_items = [
            {"tool": r.tool_name, "output": str(r.output or "").strip()[:6000]}
            for r in results
            if r.success and not (r.metadata or {}).get("refused") and str(r.output or "").strip()
        ]
        read_summary = [{"tool": item["tool"], "output": item["output"][:1000]} for item in read_items]
        if not read_items:
            return [], {
                "status": "nothing_read",
                "proposals": 0,
                "accepted_evidence": 0,
                "changes": 0,
                "steps": [],
            }
        config = self._runtime_config
        if (self._research_mode or config is None or not getattr(config, "data_dir", None)
                or not self._features.life_history_context or not self._autobiographical_learning):
            return read_summary, {
                "status": "skipped",
                "reason": "life_history_disabled",
                "proposals": 0,
                "accepted_evidence": 0,
                "changes": 0,
                "steps": [],
            }
        from runtime.life_history import OWN_PURSUIT, LifeHistoryStore

        subject_id = matter_of(chosen) if chosen is not None else "own_pursuit"
        subject_text = chosen.content if chosen is not None else ""
        payload = json.dumps(
            {
                "subject": subject_text,
                "matter": subject_id,
                "tool_outputs": read_items,
            },
            ensure_ascii=False,
        )
        occurrence_id = f"{occurrence_prefix}:{turn_id}:{uuid.uuid4().hex[:8]}"
        title = (f"Own pursuit: {subject_text}" if subject_text else "Own pursuit")[:180]
        meta = {
            "input_mode": OWN_PURSUIT,
            "development_only": True,
            "held_by_session": False,
            "occurrence_id": occurrence_id,
            "matter": subject_id,
        }
        backend = (
            None
            if self._llm_backend is None
            else SimpleNamespace(backend=self._llm_backend, generate=lambda system, user: generate(
                self._llm_backend, "self_development", system, user, optional=True))
        )
        try:
            with LifeHistoryStore(config, reach=self._learning_context()) as store:
                try:
                    ingested = store.ingest_external_text(
                        title=title,
                        text=payload,
                        source_type=OWN_PURSUIT,
                        source_ref=f"own_pursuit:{subject_id}",
                        participants=[],
                        llm_client=backend,
                        metadata=meta,
                    )
                    development = dict(ingested.get("development") or {})
                except CallCapReached:
                    development = store.hold_pending_development(
                        title=title,
                        text=payload,
                        source_ref=f"own_pursuit:{subject_id}",
                        participants=[],
                        metadata=meta,
                        source_type=OWN_PURSUIT,
                        reason="call_cap",
                    )
                if development.get("changes"):
                    self._effective_self = store.effective_self()
        except (ResearchBudgetExceeded, ResearchStudyLimit):
            raise
        except Exception as error:
            log.exception("Own-action development failed")
            development = {"status": "unavailable", "error": type(error).__name__,
                           "proposals": 0, "accepted_evidence": 0, "changes": 0, "steps": []}
        return read_summary, development

    def _develop_from_pursuit(self, moment: OwnMoment, results: list[Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Feed successful, non-refused pursuit tool outputs into grounded two-lane development."""
        return self._develop_from_own_results(moment.st.turn_id, moment.intention, results, occurrence_prefix="pursuit")

    def own_pursuit(self, moment: OwnMoment, *, earlier: list[dict] | None = None) -> dict:
        """Use tools for the matter this moment chose, inside its decision's own execution scope.

        The model proposes the calls; each is held to the owner's permission
        level and, at the default level, to reading and the character's own
        notes and folder. ``earlier`` is what earlier moments on the same
        matter returned, so that work can go on across wakes.
        """
        st, chosen = moment.st, moment.intention
        if chosen is None or not self.own_tools():
            return {"status": "unavailable", "reason": "no tools"}
        folder = self.own_folder()
        if folder:
            os.makedirs(folder, exist_ok=True)
        st.appraisal = AppraisalFrame()
        st.person = self.person_profiles.get_or_create(st.user_id)
        st.affect_state = resolve_affect(text="", state=self.engine.state, appraisal=st.appraisal, person=st.person,
                                         **self._affect_scale())
        st.dialogue_trace = InnerDialogueTrace(rounds=[], total_llm_calls=0, reached_deadlock=False,
                                              final_candidate=json.dumps({
                                                  "matter": chosen.content, "grounds": chosen.reason,
                                                  "own_folder": OWN_FOLDER if folder else "",
                                                  "permitted_tools": self.own_tools()}, ensure_ascii=False))
        st.action_context = {"selected_intention": asdict(chosen, dict_factory=as_written),
                             "recent_tool_receipts": list(earlier or [])[-8:]}
        # It stops at the owner's limit on actions per wake. In research mode each tool action it
        # carries out also uses energy, and it stops when that is spent.
        st.own_budget = {"limit": self._own_action_limit(), "taken": 0}
        if self.engine.uses_energy:
            st.own_budget.update(per_action=ENERGY_USE * chosen.effort, energy_used=0.0)
        try:
            with execution_scope(moment.decision, chosen.id, purpose="self"):
                self._run_self_intent_step(st)
        finally:
            if self.engine.uses_energy:
                moment.record["energy_used"] = round(moment.record.get("energy_used", 0.0)
                                                     + st.own_budget["energy_used"], 6)
        trace = st.debug.tool_trace
        results = list(trace.executed_results) if trace is not None else []
        read_summary, development = self._develop_from_pursuit(moment, results)
        outcome = {"status": "acted" if results else "no_action", "actions_taken": st.own_budget["taken"],
                   "steps": [{"tool": r.tool_name, "success": r.success, "output": str(r.output)[:1000],
                              "error": r.error} for r in results],
                   "read": read_summary, "development": development}
        if read_summary or development.get("status") not in (None, "nothing_read"):
            moment.record["self_development"] = {"read": read_summary, **development}
        if st.own_budget.get("not_attempted"):
            outcome["not_attempted"] = st.own_budget["not_attempted"]
        return outcome

    def _resolve_wake_plan(self, moment: OwnMoment, plan_record: Any | None = None) -> tuple[Any | None, TaskPlan | None]:
        """Resolve the persisted PlanRecord (if any) and TaskPlan for a wake plan action."""
        if plan_record is not None:
            return plan_record, plan_record.plan
        chosen = moment.intention
        plan_id = getattr(chosen, "plan_id", "") if chosen is not None else ""
        if plan_id:
            for rec in moment.plans:
                if getattr(rec, "id", "") == plan_id:
                    return rec, rec.plan
            store = self._own_life_store_handle()
            if store is not None:
                found = store.get_plan(plan_id)
                if found is not None:
                    return found, found.plan
        plan = self._open_active_plan() if not self._research_mode else self._running_plan()
        return None, plan

    def carry_plan(self, moment: OwnMoment, *, plan_record: Any | None = None) -> dict:
        """Carry a chosen accepted plan on during a wake under the exact gate for its owner kind.

        * Person plan at wake: covered by ``origin_decision_id`` and ``chosen.plan_tools``,
          gated by BOTH the own-activity permission table (``own_tool_permission``) AND
          the operator arbiter (``make_tool_decision``).
        * Self plan at wake: gated by ``chosen.plan_tools`` and the own-activity permission
          table (``own_tool_permission``) only; results feed two-lane development.
        """
        rec, plan = self._resolve_wake_plan(moment, plan_record=plan_record)
        chosen = moment.intention
        learning = rec is not None and rec.is_learning
        if (plan is None or not plan.origin_decision_id or chosen is None
                or (self._tool_executor is None and not learning)):
            return {"status": "unavailable", "reason": "no running plan"}
        if not learning and plan.status in (TaskStatus.FAILED, TaskStatus.BLOCKED):
            prepare_retry(plan)
        # Within the owner's limit on actions per wake; in research mode each step also uses energy.
        per_step = ENERGY_USE * chosen.effort
        steps = self._own_action_limit()
        if self.engine.uses_energy and per_step > 0:
            steps = min(steps, int(self.engine.state.energy // per_step))
        if steps <= 0:
            return {"status": "not_carried_on", "reason": (
                "its energy is spent or no action is allowed" if self.engine.uses_energy else "no action is allowed")}
        if learning:
            return self._study_learning_plan(moment, rec.id)
        is_self_plan = (rec is not None and rec.owner_kind == "self") or (
            chosen.kind == "continue_plan" and not chosen.plan_for_person
        )
        person = self.person_profiles.get_or_create(self._bound_user_id or moment.st.user_id)
        if is_self_plan:
            folder = self.own_folder()
            if folder:
                os.makedirs(folder, exist_ok=True)
        # One path at a time carries a stored plan on, from where it stands (Round H3). The plan is let
        # go once the step is saved, before anything is learnt from what it returned.
        with self._holding_plan(rec) as hold:
            if hold.why:
                return {"status": PLAN_NOT_TAKEN, "reason": hold.why}
            if rec is not None:
                plan = rec.plan   # as stored now; a stalled step is retried as above
                prepare_retry(plan)
            before_statuses = [s.status for s in plan.steps]
            plan.component_id = chosen.id
            with execution_scope(moment.decision, chosen.id, purpose="self"):
                result = continue_plan(
                    plan, state=self.engine.state, person=person,
                    executor=self._tool_executor, engine=self.engine,
                    agency_decision=moment.st.agency_decision, autonomy_level=self._autonomy_level,
                    max_steps=steps,
                    step_denial=self._own_step_denial,
                    use_arbiter=not is_self_plan,
                    step_runner=self._plan_step_runner(moment.st, []),
                )
            ran = result.trace.task_trace.steps_executed if result.trace.task_trace is not None else 0
            self.charge(moment, per_step * ran)
            moment.st.debug.tool_trace = result.trace
            self._record_capability_gaps(result.capability_gaps)
            self._receipt_history = (self._receipt_history + result.trace.executed_results)[-32:]
            task = result.trace.task_trace
            if task is not None and task.plan is not None:
                moment.st.debug.task_trace = task
                if not is_self_plan:
                    self._active_task_plan = (
                        None if task.plan.status in (TaskStatus.COMPLETED, TaskStatus.DROPPED) else task.plan
                    )
            new_results = [
                s.result for s, prev in zip(plan.steps, before_statuses)
                if s.result is not None and s.status != prev
            ]
            step_evs = self._collect_plan_step_events(
                plan.id, before_statuses, plan, source="wake",
                turn_id=moment.st.turn_id, entry_id=moment.st.study_entry,
                decision=moment.decision,
            )
            if rec is not None:
                rec.plan = plan
                rec.events.extend(step_evs)
                self._save_plan_record(rec)
        moment.st.plan_events.extend(step_evs)
        development: dict[str, Any] | None = None
        if is_self_plan and new_results:
            read_summary, development = self._develop_from_pursuit(moment, new_results)
            if read_summary or development.get("status") not in (None, "nothing_read"):
                moment.record["self_development"] = {"read": read_summary, **development}
        out = {
            "status": "carried_on", "plan": plan.id, "owner_kind": "self" if is_self_plan else "person",
            "outcome": task.plan_outcome if task else "", "summary": result.tool_context_summary,
            "steps_executed": ran,
        }
        if development is not None:
            out["development"] = development
        return out

    def _study_learning_plan(self, moment: OwnMoment, plan_id: str) -> dict:
        """Study one plan's material under the wake's continuation and the F2 fetch gates."""
        store = self._own_life_store_handle()
        chosen = moment.intention
        if (self._research_mode or moment.decision.scope != "self" or chosen is None
                or chosen.kind != "continue_plan" or not chosen.plan_accepted or chosen.plan_id != plan_id
                or store is None):
            return {"status": "unavailable", "reason": "no accepted study plan"}
        rec = store.get_plan(plan_id)
        payload = store.get_learning_payload(plan_id)
        if rec is None or not rec.is_open or payload is None:
            return {"status": "unavailable", "reason": "no unread material"}
        # One path at a time carries a stored plan on (Round H3). Studying the material is this plan's
        # one step, so the plan is held until what was learnt from it is saved.
        with self._holding_plan(rec) as hold:
            if hold.why:
                return {"status": PLAN_NOT_TAKEN, "reason": hold.why}
            return self._study_held_plan(moment, rec, payload)

    def _study_held_plan(self, moment: OwnMoment, rec: Any, payload: Any) -> dict:
        """The study itself, on the plan as stored now and held by this wake."""
        from runtime.learning_intake import LearningIntakeError, study_learning_payload
        from runtime.life_history import LifeHistoryStore

        store = self._own_life_store_handle()
        chosen = moment.intention
        plan_id = rec.id
        plan = rec.plan
        step, = plan.steps
        before = [step.status]
        reach = self._learning_context(include_relationship=False)
        reach.source_person = rec.rel_key
        person = next((p for p in moment.people if p.key == moment.target), None)
        if person is not None:
            reach.live[rec.rel_key] = person.dynamics
        trust = person.trust if person is not None else 0.5
        gate = plan_step_gate(
            derive_action_variables(self.engine.state, trust=trust, use_energy=self.engine.uses_energy),
            trust, moment.st.agency_decision, self._autonomy_level, step_denial=self._own_step_denial,
        )
        receipts: list[ToolResult] = []

        def fetch(url: str) -> str:
            operands = {"url": url}
            executor = self._tool_executor
            capability = executor.registry.get(step.tool_name) if executor is not None else None
            category = capability.category if capability is not None else ToolCategory.EXTERNAL_ACTION
            with plan_step_operands(step.tool_name, operands):
                if step.tool_name and capability is None:
                    # No executor at this wake, or the tool is not registered: blocked, not run.
                    result = _refusal_receipt(step.tool_name, "tool_unavailable",
                                              "The tool this step names is not available at this wake.")
                else:
                    result = gate(replace(step, arguments=operands), category)
                if result is None:
                    result = executor.execute(step.tool_name, operands)
            # The material goes to G1 at intake length. The tool receipt keeps no copy.
            receipts.append(replace(result, output=""))
            if not result.success:
                raise LearningIntakeError(result.error or "The source could not be fetched.")
            return result.output

        backend = reach.backend
        client = SimpleNamespace(backend=backend, generate=lambda system, user: generate(
            backend, "learning_intake", system, user, optional=True)) if backend is not None else None
        reason = ""
        development: dict[str, Any] = {}
        started = time.time()
        try:
            with execution_scope(moment.decision, chosen.id, purpose="self"), \
                    LifeHistoryStore(self._runtime_config, reach=reach) as history:
                result = study_learning_payload(history, payload, source_person=rec.rel_key,
                                                occurrence_id=f"learning:{plan_id}", fetch=fetch, llm_client=client)
                development = result["development"]
                if development.get("cycle_id"):
                    moment.record["learning_cycle"] = history.learning_cycle(development["cycle_id"])
                if development.get("changes"):
                    self._effective_self = history.effective_self()
        except LearningIntakeError as error:
            reason = str(error)
        finally:
            if receipts:
                moment.st.debug.tool_trace = ToolTrace(executed_results=receipts)

        refusal = next((receipt for receipt in receipts if receipt.metadata.get("refused")), None)
        if refusal is not None:
            step.status = plan.status = TaskStatus.BLOCKED
            step.result = refusal
        elif reason:
            plan.status = TaskStatus.UNREADABLE
            step.status = TaskStatus.FAILED
            step.result = ToolResult(step.tool_name or LEARNING, False, "", error=reason)
        elif development["status"] == "digested":
            step.status = plan.status = TaskStatus.COMPLETED
            step.result = ToolResult(step.tool_name or LEARNING, True, "")
            plan.current_step_index = len(plan.steps)
        else:
            step.status = plan.status = TaskStatus.PENDING
            step.result = None
            reason = development.get("reason", "")
        step.started_at = started if refusal is None else None
        step.completed_at = time.time() if step.result is not None else None
        plan.completed_at = step.completed_at if not rec.is_open else None
        events = self._collect_plan_step_events(
            plan.id, before, plan, source="wake", turn_id=moment.st.turn_id,
            entry_id=moment.st.study_entry, decision=moment.decision,
        )
        if plan.status == TaskStatus.UNREADABLE:
            events.append({"kind": "unreadable", "plan_id": plan.id, "reason": reason, "promise_price": 0.0,
                           "source": "wake", "turn_id": moment.st.turn_id, "entry_id": moment.st.study_entry})
        rec.events.extend(events)
        store.save_plan(rec)
        moment.st.plan_events.extend(events)
        outcome = {"status": "carried_on", "plan": plan.id, "owner_kind": "person", "outcome": rec.status}
        if reason:
            outcome["reason"] = reason
        return outcome

    def drop_plan_wake(self, moment: OwnMoment, *, plan_record: Any | None = None) -> dict:
        """Drop an accepted plan during a wake, recording promise price and what outweighed it."""
        rec, plan = self._resolve_wake_plan(moment, plan_record=plan_record)
        chosen = moment.intention
        if plan is None or chosen is None:
            return {"status": "unavailable", "reason": "no matching plan"}
        # One path at a time changes a stored plan, from where it stands (Round H3).
        with self._holding_plan(rec) as hold:
            if hold.why:
                return {"status": PLAN_NOT_TAKEN, "reason": hold.why}
            if rec is not None:
                plan = rec.plan
            plan.status = TaskStatus.DROPPED
            plan.completed_at = time.time()
            terms_map = {name: round(float(val), 4) for name, val in moment.decision.intention_contributions}
            p_price = abs(float(terms_map.get("promise_price", 0.0)))
            outweighed_by = {
                name: val for name, val in terms_map.items()
                if name != "promise_price" and val > 0.0
            }
            drop_ev = {
                "at": time.time(),
                "kind": "dropped",
                "plan_id": plan.id,
                "goal": plan.goal,
                "promise_price": round(p_price, 4),
                "outweighed_by": outweighed_by,
                "prices": terms_map,
                "steps_done": plan.steps_completed,
                "steps_total": len(plan.steps),
                "draw": [round(float(u), 4) for u in moment.decision.draw],
                "source": "wake",
                "turn_id": moment.st.turn_id,
                "entry_id": moment.st.study_entry,
            }
            if rec is not None:
                rec.plan = plan
                rec.events.append(drop_ev)
                self._save_plan_record(rec)
            elif self._active_task_plan is not None and self._active_task_plan.id == plan.id:
                self._active_task_plan = None
        moment.st.plan_events.append(drop_ev)
        return {
            "status": "dropped",
            "plan": plan.id,
            "owner_kind": rec.owner_kind if rec is not None else ("person" if chosen.plan_for_person else "self"),
            "promise_price": round(p_price, 4),
            "outweighed_by": outweighed_by,
            "summary": json.dumps({
                "plan_id": plan.id, "goal": plan.goal, "status": "dropped",
                "steps_done": plan.steps_completed, "steps_total": len(plan.steps),
            }, ensure_ascii=False),
        }

    def start_own_plan_wake(self, moment: OwnMoment) -> dict:
        """Create and begin a self-proposed multi-step plan at a wake under own_tool_permission only."""
        from runtime.own_life import PlanRecord

        chosen = moment.intention
        outcome = moment.plan_proposal_outcome
        steps_spec = getattr(outcome, "steps_spec", ()) if outcome is not None else ()
        if chosen is None or chosen.kind != "start_plan" or not steps_spec or self._tool_executor is None:
            return {"status": "unavailable", "reason": "no proposed plan steps"}
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"
        steps = [
            TaskStep(
                id=f"s{idx + 1}",
                tool_name=str(spec["tool_name"]),
                arguments=dict(spec.get("arguments") or {}),
                description=str(spec.get("description") or spec["tool_name"]),
                status=TaskStatus.PENDING,
            )
            for idx, spec in enumerate(steps_spec)
        ]
        plan = TaskPlan(
            id=plan_id,
            goal=chosen.content,
            steps=steps,
            status=TaskStatus.PENDING,
            current_step_index=0,
            origin_decision_id=moment.decision.turn_id,
            component_id=chosen.id,
        )
        now_ts = time.time()
        interest_ref = matter_of(chosen)
        proposed_ev = {
            "at": now_ts,
            "kind": "proposed",
            "plan_id": plan_id,
            "goal": plan.goal,
            "interest_key": interest_ref,
            "steps_total": len(steps),
            "source": "wake",
            "turn_id": moment.st.turn_id,
            "entry_id": moment.st.study_entry,
        }
        accepted_ev = {
            "at": now_ts,
            "kind": "accepted",
            "plan_id": plan_id,
            "goal": plan.goal,
            "origin_decision_id": moment.decision.turn_id,
            "utility": round(float(moment.decision.utility), 4),
            "prices": {name: round(float(val), 4) for name, val in moment.decision.intention_contributions},
            "draw": [round(float(u), 4) for u in moment.decision.draw],
            "source": "wake",
            "turn_id": moment.st.turn_id,
            "entry_id": moment.st.study_entry,
        }
        rec = PlanRecord(
            id=plan_id,
            owner_kind="self",
            rel_key="",
            session_key="",
            plan=plan,
            interest_key=interest_ref,
            plan_basis="own_initiative",
            events=[proposed_ev, accepted_ev],
            created_at=now_ts,
            updated_at=now_ts,
        )
        moment.st.plan_events.extend([proposed_ev, accepted_ev])

        folder = self.own_folder()
        if folder:
            os.makedirs(folder, exist_ok=True)
        before_statuses = [s.status for s in plan.steps]
        max_steps = min(1, self._own_action_limit())
        ran = 0
        new_results: list[Any] = []
        task_outcome = ""
        if max_steps > 0:
            person = self.person_profiles.get_or_create(self._bound_user_id or moment.st.user_id)
            with execution_scope(moment.decision, chosen.id, purpose="self"):
                result = continue_plan(
                    plan, state=self.engine.state, person=person,
                    executor=self._tool_executor, engine=self.engine,
                    agency_decision=moment.st.agency_decision, autonomy_level=self._autonomy_level,
                    max_steps=max_steps,
                    step_denial=self._own_step_denial,
                    use_arbiter=False,
                )
            ran = result.trace.task_trace.steps_executed if result.trace.task_trace is not None else 0
            task_outcome = result.trace.task_trace.plan_outcome if result.trace.task_trace is not None else ""
            moment.st.debug.tool_trace = result.trace
            new_results = [s.result for s in plan.steps if s.result is not None]
        step_evs = self._collect_plan_step_events(
            plan_id, before_statuses, plan, source="wake",
            turn_id=moment.st.turn_id, entry_id=moment.st.study_entry,
            decision=moment.decision,
        )
        rec.events.extend(step_evs)
        moment.st.plan_events.extend(step_evs)
        self._save_plan_record(rec)
        development: dict[str, Any] | None = None
        if new_results:
            read_summary, development = self._develop_from_pursuit(moment, new_results)
            if read_summary or development.get("status") not in (None, "nothing_read"):
                moment.record["self_development"] = {"read": read_summary, **development}
        out = {
            "status": "started", "plan": plan_id, "owner_kind": "self",
            "interest_key": interest_ref, "outcome": task_outcome,
            "steps_executed": ran, "steps_total": len(plan.steps),
        }
        if development is not None:
            out["development"] = development
        return out

    def _record_deferred_plans_wake(self, moment: OwnMoment) -> None:
        """Record a deferred event for every open plan on this wake's agenda that was not acted on."""
        chosen = moment.intention
        acted_id = (
            getattr(chosen, "plan_id", "")
            if chosen is not None and chosen.kind in ("continue_plan", "drop_plan")
            else ""
        )
        chosen_instead = chosen.id if chosen is not None else "nothing"
        store = self._own_life_store_handle()
        for rec in moment.plans or ():
            if rec.id == acted_id:
                continue
            ev = {
                "at": time.time(),
                "kind": "deferred",
                "plan_id": rec.id,
                "goal": rec.plan.goal,
                "chosen_instead": chosen_instead,
                "source": "wake",
                "turn_id": moment.st.turn_id,
                "entry_id": moment.st.study_entry,
            }
            moment.st.plan_events.append(ev)
            if store is not None:
                try:
                    store.append_plan_event(rec.id, ev)
                except Exception:
                    log.exception("Could not record deferred wake plan event for %s", rec.id)

    # ------------------------------------------------------------------
    # A message of its own
    # ------------------------------------------------------------------

    def own_message(self, user_id: str, intention: SelfProposal, *, tool_context: str = "",
                    tool_trace=None, deliver_later: bool = False) -> PipelineResponse | None:
        """Write to this person first. Decided, written, thought about, reviewed and gated like a reply.

        The decision is made with this person's relationship, so the stance,
        the openness and whether the message is sent at all follow from how
        things stand with them. Returns None when it decided against sending,
        when nothing could be delivered, or when the cap on its own model calls
        stopped it on the way (``stopped_by_call_cap``: nothing is sent and the
        draft is not kept as said).

        With ``deliver_later`` the approved message is returned and nothing is
        kept as said yet: the caller hands it to the channel and then calls
        :meth:`settle_own_message` with the delivery report. Only a message that
        arrived enters the conversation and counts as unanswered.
        """
        self.complete_pending_thought()
        self.complete_pending_lie_capture()
        self.complete_pending_development()
        refused = call_cap_refusals()
        self._pending_own_message = None
        self._ensure_bound_user(user_id)
        debug = DebugState(user_message="[own message]", user_id=user_id)
        if self._research_mode:
            debug._research_mode = True
        self._last_own_message_debug = debug
        person = self.person_profiles.get_or_create(user_id)
        self._refresh_relationship_state(user_id)
        self._turn_index += 1
        st = _TurnState(user_message="", user_id=user_id, debug=debug, person=person,
                        dynamics=self._dynamics or RelationshipDynamics(schema_version=self._state_version),
                        turn_id=f"own:{self._turn_index}",
                        appraisal=AppraisalFrame(), own_life=True)
        st.t_total = time.perf_counter()
        st.life_history_context = self._load_life_history_context(intention.content)
        self._capture_developing_self(st)
        self._note_mood(st)
        felt = Personality.from_self(st.developing_self, user_id)
        cost = intention.character_cost
        if intention.kind != "contact" and has_policy_feature(self._policy_version, PolicyFeature.NO_ENERGY):
            # Word of a plan goes to someone who may not have answered yet. A contact it chose at a wake
            # carries this price already (core/own_life.py::wake_options), so it is never paid twice.
            cost = unit(cost + unanswered_cost(self._own_unanswered, felt.pride))
        # What it holds against the person is what an open message would expose of it.
        st.appraisal.request_components = (RequestComponent(
            MESSAGE, intention.content, kind="conversation", user_value=0.1,
            character_value=intention.character_value, character_cost=cost,
            character_urgency=intention.urgency, effort=intention.effort, uncertainty=intention.uncertainty,
            evidence_refs=intention.evidence_refs, disclosure_cost=unit(resentment(felt, st.dynamics))),)
        if (intention.kind == "contact" and not about_something_open(intention)
                and has_policy_feature(self._policy_version, PolicyFeature.TIME_APART)):
            # Company they had a moment ago is no reason to write. Word of a plan, and what is open
            # between them, keep all of it, as they did at the wake.
            st.time_apart = time_apart(self.as_person())
        st.user_message = intention.content   # what the moment is about, for the log and the thought
        self._commit_turn_decision(st, scope="self")
        st.user_message = ""                  # nobody wrote: there is no message to answer or to copy
        decision = st.turn_decision
        if tool_trace is not None:
            debug.tool_trace = tool_trace
        if not decision.permits(MESSAGE) or decision.chosen_silence:
            debug.delivery_outcome = "own_message_not_sent"
            self._record_own_message(st, "", debug.delivery_outcome)
            return None
        if call_cap_refusals() > refused:
            return self._own_message_stopped(st)   # the cap refused its thought: the path cannot be completed
        semantic = self.semantic_memory.retrieve(intention.content, source_person=user_id,
                                                 limit=self._semantic_cfg.retrieval_limit)
        standing = self._standing_memories(user_id, self.semantic_memory.response_preference(user_id))
        debug.semantic_memories = [*standing, *semantic]
        ctx = PipelineContext(
            modulator_snapshot=self.engine.mood(), soul_profile=self.soul,
            developing_self=st.developing_self, person_profile=person,
            self_profile=self.self_profile.get_profile(), relationship_context=None,
            semantic_memories=semantic, standing_memories=standing, life_history_context=st.life_history_context,
            skill_context=self._load_skill_context(), turn_decision=decision,
            agency_decision=st.agency_decision, tool_context_summary=tool_context,
            last_intake_receipt=self.last_intake_receipt,
            research_mode=self._research_mode, local_time="" if self._research_mode else local_moment())
        relationship = self.relationship_memory.build_context(user_id)
        if not relationship.is_empty():
            ctx.relationship_context = relationship
        debug.retrieved_memories, debug.semantic_memories, debug.relationship_context = prompt_memory_context(ctx)
        st.ctx = ctx
        try:
            try:
                result = self.generator.generate(ctx, "", self._conversation_history)
            except (ResearchBudgetExceeded, ResearchStudyLimit, CallCapReached):
                raise
            except Exception as error:
                from core.dual_process.generator import GenerationResult
                st.backend_error = error
                result = GenerationResult(response="", failure_kind="backend_failure")
                debug.self_check_issues.append(f"generation: {type(error).__name__}")
            debug.generation_attempts = 1
            result = self._check_dignity(st, result)
        except CallCapReached:
            return self._own_message_stopped(st)
        if call_cap_refusals() > refused:
            return self._own_message_stopped(st)   # a call on the way was refused: the path was not completed
        st.gen_result = result
        debug.response = result.response
        approved = bool(result.response) and debug.delivery_outcome.startswith("delivered")
        if not approved:
            self._show_mood(debug)
            self._record_own_message(st, "", debug.delivery_outcome)
            return None
        response = PipelineResponse(response=result.response, debug=debug)
        self._pending_own_message = (st, intention, response)
        if not deliver_later:
            # Returned to a caller that sends it (research): what a written message uses is charged here.
            self.engine.drain_energy()
            self.settle_own_message({"status": "returned"})
        return response

    def settle_own_message(self, delivery: dict) -> bool:
        """What came of handing the approved message to its channel. Returns whether it arrived.

        A message that arrived enters the conversation, counts as unanswered and
        settles what it was about. One that did not is recorded as not
        delivered, with the reason, and is not kept as said.
        """
        pending, self._pending_own_message = self._pending_own_message, None
        if pending is None:
            return False
        st, intention, response = pending
        arrived = delivery.get("status") in DELIVERED
        if arrived:
            chosen_delivery = (
                st.debug.delivery_outcome.startswith("delivered")
                if self._research_mode
                else st.debug.delivery_outcome in {"delivered", "delivered_uncertain"}
            )
            entry = {"role": "assistant", "content": response.response}
            if not chosen_delivery:
                entry["not_chosen"] = True
            if not self._research_mode:
                # Its own message, not a reply: it is marked as its own and unanswered until the
                # person writes, for every prompt that reads the conversation (Round H4).
                entry.update({OWN_MESSAGE: True, UNANSWERED: True})
            self._append_conversation_history(entry)
            self._own_unanswered += 1
            self._last_own_message_at = time.time()
            if chosen_delivery:
                for ref in intention.evidence_refs:
                    self._follow_ups.pop(ref, None)
                    if ref.startswith("self:"):
                        self._delivered_subjects[ref] = self._delivered_subjects.get(ref, 0) + 1
        else:
            st.debug.delivery_outcome = NOT_DELIVERED
        self._show_mood(st.debug)
        self._record_own_message(st, response.response if arrived else "", st.debug.delivery_outcome,
                                 delivery=delivery)
        return arrived

    def _own_message_stopped(self, st: _TurnState) -> None:
        """The cap on its own model calls stopped the message on the way: nothing is sent, nothing kept as said."""
        st.debug.delivery_outcome = CAP_STOPPED
        st.debug.response = ""
        self._show_mood(st.debug)
        self._record_own_message(st, "", CAP_STOPPED)
        return None

    def _record_own_message(self, st: _TurnState, delivered: str, outcome: str, *,
                            delivery: dict | None = None) -> None:
        self._dynamics = commit_relationship(st.turn_decision)
        self.relationship_memory.save_dynamics(st.user_id, self._dynamics, self._turn_index)
        self._last_decision = st.turn_decision
        record = self._own_activity_record(st, delivered, outcome)
        record.update({"action": "message", "expression_reviews": st.debug.expression_reviews,
                       "expression_delivery": st.debug.expression_delivery})
        if not self._research_mode:
            decision = st.turn_decision
            record["relationship_state"] = relationship_snapshot(decision.personality, decision.relationship, decision.state)
        if not delivered:
            empty_kind = (
                "chosen_silence" if outcome in {"own_message_not_sent", "chosen_silence"}
                else "expression_failure" if outcome == "expression_failure"
                else "backend_failure" if outcome == "backend_failure"
                else ""
            )
            if empty_kind:
                record["empty_kind"] = empty_kind
        if delivery is not None:
            record["delivery"] = delivery
        self._study_complete(st, record)

    # ------------------------------------------------------------------
    # A whole moment in one pipeline (a single conversation, an offline tool, a test)
    # ------------------------------------------------------------------

    def own_moment(self, user_id: str | None = None, *, matters: tuple[Matter, ...] = (),
                   people: tuple[Person, ...] | None = None, taken_up: dict[str, float] | None = None,
                   reflect: Callable[[], dict] | None = None) -> tuple[OwnMoment, PipelineResponse | None]:
        """Decide and carry out one own moment with this pipeline's own person as the only one it knows."""
        user_id = user_id or self._bound_user_id or "self"
        if people is None:
            self._ensure_bound_user(user_id)
            self._refresh_relationship_state(user_id)
            people = (self.as_person(user_id),) if user_id != "self" else ()
            matters = (*matters, *(self.person_matters(user_id) if user_id != "self" else ()))
        moment = self.begin_wake(matters, people, taken_up=taken_up)
        response = None
        chosen = moment.intention

        def write(**context) -> PipelineResponse | None:
            # The caller of a single pipeline sends what is returned: handing it back is its arrival.
            written = self.own_message(user_id, chosen, deliver_later=True, **context)
            if written is not None and self.settle_own_message({"status": "returned"}):
                return written
            return None

        try:
            if moment.action == "reflect":
                moment.record["reflection"] = (
                    reflect() if reflect is not None else self.own_reflection(moment)
                )
                if moment.record["reflection"].get("status") in {"digested", "described", "reflected"}:
                    self.charge(moment, ENERGY_USE * chosen.effort)
            elif moment.action == LOOK_BACK:
                person = next(person for person in moment.people if person.key == moment.target)
                moment.record["look_back"] = self.own_look_back(moment, person, turn_index=self._turn_index)
                self._refresh_relationship_state(user_id)
            elif moment.action == "continue_plan":
                carried = self.carry_plan(moment)
                moment.record["plan"] = carried
                if (carried.get("status") == "carried_on" and moment.learning_plan is None
                        and chosen is not None and chosen.plan_for_person and user_id != "self"):
                    response = write(tool_context=carried.get("summary", ""), tool_trace=moment.st.debug.tool_trace)
            elif moment.action == "drop_plan":
                dropped = self.drop_plan_wake(moment)
                moment.record["plan"] = dropped
                if (dropped.get("status") == "dropped" and moment.learning_plan is None
                        and chosen is not None and chosen.plan_for_person and user_id != "self"):
                    response = write(tool_context=dropped.get("summary", ""))
            elif moment.action == "start_plan":
                moment.record["plan"] = self.start_own_plan_wake(moment)
            elif moment.action == "pursue" and moment.matter is not None and moment.matter.kind == PLAN:
                carried = self.carry_plan(moment)
                moment.record["plan"] = carried
                if carried.get("status") == "carried_on":
                    response = write(tool_context=carried.get("summary", ""), tool_trace=moment.st.debug.tool_trace)
            elif moment.action == "pursue":
                moment.record["pursuit"] = self.own_pursuit(moment)
            elif moment.action == "contact":
                response = write()
                msg_info: dict[str, Any] = {"to": moment.target, "sent": response is not None}
                if response is None:
                    last_outcome = getattr(getattr(self, "_last_own_message_debug", None), "delivery_outcome", "")
                    empty_kind = (
                        "chosen_silence" if last_outcome in {"own_message_not_sent", "chosen_silence"}
                        else "expression_failure" if last_outcome == "expression_failure"
                        else "backend_failure" if last_outcome == "backend_failure"
                        else ""
                    )
                    if empty_kind:
                        msg_info["empty_kind"] = empty_kind
                moment.record["message"] = msg_info
                if response is not None:
                    self.charge(moment, ENERGY_USE * chosen.effort)
        except CallCapReached:
            moment.record["stopped"] = "call_cap"
        finally:
            if not self._research_mode:
                self._record_deferred_plans_wake(moment)
            self.end_wake(moment, delivered=response.response if response else "")
        if response is not None:
            response.debug.proactive_trace = moment.st.debug.proactive_trace
        return moment, response

    def process_proactive(self, user_id: str = "default", **_former_thresholds) -> PipelineResponse | None:
        """One own moment in this conversation; the message when the character chose to write, else None.

        The former idle, density and recovery thresholds are accepted and
        ignored: whether it speaks is its decision, from its own state.
        """
        calls: list[dict] = []
        config = self._runtime_config
        with inference_turn(calls, research=self._research_mode, max_calls=OWN_CALLS,
                            request_timeout_seconds=getattr(config, "llm_request_timeout_seconds", None),
                            auxiliary_timeout_seconds=getattr(config, "llm_auxiliary_timeout_seconds", None),
                            auxiliary_cooldown_seconds=getattr(config, "llm_auxiliary_cooldown_seconds", 30.0),
                            thought_output_tokens=getattr(config, "llm_thought_max_output_tokens", None)):
            moment, response = self.own_moment(user_id)
            self.last_own_moment = moment
            if response is not None:
                response.debug.llm_calls = call_telemetry()
                if self._research_mode:
                    self.self_profile.record_behavior("proactive", 0.6, f"own_{moment.action}")
            return response


def _takes_path(capability) -> bool:
    """Whether a tool names the file it writes by a ``path`` argument (so its own folder can bound it)."""
    schema = capability.arg_schema or {}
    return "path" in schema or "path" in (schema.get("properties") or {})


__all__ = [
    "OwnLifeMixin", "OwnMoment", "OWN_FOLDER", "MESSAGE", "CAP_STOPPED", "NOT_DELIVERED", "DELIVERED",
    "OWN_TOOL_ALLOWED", "REFUSE_TOOLS_DISABLED", "REFUSE_NOT_ENABLED", "REFUSE_OWNER_SETTINGS",
    "REFUSE_REACHES_A_PERSON", "REFUSE_AUTONOMY_OFF", "REFUSE_NETWORK_DISALLOWED",
    "REFUSE_OUTSIDE_OWN_FOLDER", "REFUSE_LEVEL_TOO_LOW",
]
