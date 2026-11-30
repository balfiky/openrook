"""The character's own moments, as the pipeline carries them out.

A wake of the life loop is one decision of scope ``self`` made by
``core.willingness.decide`` over the options ``core.own_life`` builds from the
agenda. What it selects is then carried out here:

* nothing or rest: nothing runs;
* reflect: one waiting experience is digested (the fast lane develops), and the
  character's own description is rewritten when that is due;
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

from dataclasses import asdict, dataclass, field
import json
import logging
import os
from types import SimpleNamespace
from typing import Any, Callable

from core import spontaneity
from core.affect import resolve_affect
from core.clock import clock as time
from core.dual_process.generator import prompt_memory_context
from core.dual_process.tool_loop import continue_plan
from core.grants import execution_scope
from core.inference import call_telemetry, generate, inference_turn
from core.inference_errors import ResearchBudgetExceeded, ResearchStudyLimit
from core.own_life import (
    ENERGY_USE, FOLLOW_UP, GOAL, GRIEVANCE, PLAN, QUESTION, Matter, Person, action_of, contact_target,
    decide_wake, describe, faded, matter_of, own_matters, wake_options,
)
from core.proactive import trace_of
from core.strategy import agency_summary
from core.types import AppraisalFrame, InnerDialogueTrace, PipelineContext, TaskStatus
from core.willingness import (
    DecisionState, Personality, RelationshipDynamics, RequestComponent, SelfProposal, TurnDecision,
    commit_relationship, draw_size, resentment, unit,
)
from pipeline.types import DebugState, PipelineResponse, _TurnState

log = logging.getLogger(__name__)

OWN_FOLDER = "own"          # the character's own folder, inside the tools workspace
MESSAGE = "message"         # the one component of a message of its own
OWN_CALLS = 5               # generation calls one own moment may spend, like a turn


@dataclass
class OwnMoment:
    """One wake between its decision and its record."""
    st: _TurnState
    decision: TurnDecision
    options: tuple[SelfProposal, ...]
    matters: tuple[Matter, ...]
    people: tuple[Person, ...]
    record: dict[str, Any] = field(default_factory=dict)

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
    def target(self) -> str:
        """Whom a contact is for, or whose plan a pursuit carries on."""
        chosen = self.intention
        if chosen is None:
            return ""
        if chosen.kind == "contact":
            return contact_target(chosen)
        matter = self.matter
        return matter.person if matter is not None and matter.kind == PLAN else ""


class OwnLifeMixin:
    """Mixed into ``CognitivePipeline``. Uses its stores, backends, study log and delivery gate."""

    # ------------------------------------------------------------------
    # What this conversation leaves open with its person
    # ------------------------------------------------------------------

    def person_matters(self, key: str = "") -> tuple[Matter, ...]:
        """Open matters between the character and this pipeline's person, from recorded state only."""
        key = key or (self._bound_user_id or "")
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
        dynamics = self._dynamics or RelationshipDynamics()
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
        user_id = self._bound_user_id or key
        profile = self.person_profiles.get_or_create(user_id)
        last = self._last_external_input_at if self._last_external_input_at is not None else self._last_turn_time
        return Person(key or user_id, user_id, self._dynamics or RelationshipDynamics(), unit(profile.trust),
                      absence=max(0.0, time.time() - last) if last is not None else 0.0,
                      unanswered=self._own_unanswered, reachable=reachable)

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
        self._own_unanswered = 0
        components = {item.component.id: item for item in decision.components}
        left = []
        chosen = decision.selected_intention
        if chosen is not None and chosen.kind == "defer":
            left += [components[cid].component for cid in chosen.instead_of if cid in components]
        trace = st.debug.tool_trace
        ran = {str(receipt.metadata.get("component_id") or "") for receipt in (trace.executed_results if trace else ())}
        left += [item.component for item in decision.components
                 if item.granted and item.component.kind == "task" and item.component.capability_requirements
                 and item.component.id not in ran and not item.component.continuation_of]
        for component in left:
            identifier = f"follow_up:{self._bound_user_id}:{decision.turn_id}:{component.id}"
            self._follow_ups[identifier] = {
                "id": identifier, "description": component.description,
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
        """The tools its own activity may use at the owner's permission level (argument rules aside)."""
        if self._tool_executor is None:
            return []
        return [cap.name for cap in self._tool_executor.registry.list_tools()
                if self._self_intent_blocked_reason(cap.name, {"path": OWN_FOLDER}) is None]

    # ------------------------------------------------------------------
    # A wake
    # ------------------------------------------------------------------

    def begin_wake(self, matters: tuple[Matter, ...] = (), people: tuple[Person, ...] = (), *,
                   taken_up: dict[str, float] | None = None) -> OwnMoment:
        """Decide what to do with this moment and write the private thought. Nothing is carried out yet."""
        user_id = self._bound_user_id or "self"
        self._ensure_bound_user(user_id)
        debug = DebugState(user_message="[own moment]", user_id=user_id)
        st = _TurnState(user_message="", user_id=user_id, debug=debug, self_directed=True, own_life=True)
        st.t_total = time.perf_counter()
        st.life_history_context = self._load_life_history_context()
        self._capture_developing_self(st)
        if self._shared_mood is None:
            now = time.time()
            previous = self._last_state_update_at if self._last_state_update_at is not None else self._last_turn_time
            if previous is not None and now > previous:
                self.engine.decay(now - previous)
            self._last_state_update_at = now
        self._turn_index += 1
        st.turn_id = f"wake:{self._turn_index}"
        whole = self._effective_self or st.developing_self
        state = DecisionState(**self.engine.snapshot(), trust=0.5)
        matters = (*own_matters(st.developing_self, st.life_history_context, state.energy),
                   *self.inner_matters(), *matters)
        matters = tuple({m.id: m for m in matters}.values())
        options = wake_options(whole, matters, tuple(people), state, tools=bool(self.own_tools()),
                               taken_up=taken_up)
        size = draw_size(0, len(options))
        if self._draw_source is not None:
            random_element = dict(draw=self._draw_source(size), draw_source="injected")
        elif self._research_mode:
            random_element = {}
        else:
            random_element = dict(draw=spontaneity.fresh_draw(size), draw_source=spontaneity.SOURCE)
        decision = decide_wake(Personality.from_self(st.developing_self, ""), state, options,
                               character_seed=self.soul.character_seed, turn_id=st.turn_id,
                               soul_version=self.soul.schema_version, **random_element)
        chosen = decision.selected_intention
        st.user_message = chosen.content if chosen is not None else ""
        st.turn_decision = decision
        st.agency_decision = agency_summary(decision)
        debug.turn_decision, debug.agency_decision = decision, st.agency_decision
        debug.decision_snapshots.append({"stage": "committed_before_execution", **decision.to_dict()})
        debug.proactive_trace = trace_of(decision, matters)
        self._study_begin(st, decision)
        # A moment in which it does nothing is no activity: no thought is asked for, and no call spent.
        self._think(st, own_activity=True, not_due="" if chosen is not None else "nothing was chosen")
        return OwnMoment(st, decision, options, matters, tuple(people))

    def end_wake(self, moment: OwnMoment, *, delivered: str = "", outcome: str = "") -> dict:
        """Charge the energy the activity used and complete the study entry."""
        st, chosen = moment.st, moment.intention
        if chosen is not None and moment.record.get("carried_out", True):
            self.engine.state.energy = max(0.0, self.engine.state.energy - ENERGY_USE * chosen.effort)
        st.debug.modulator_snapshot = self.engine.snapshot()
        st.debug.delivery_outcome = outcome or f"own_{moment.action}"
        record = self._own_activity_record(st, delivered, st.debug.delivery_outcome)
        record.update({"action": moment.action, "options": describe(moment.options),
                       "agenda": [asdict(m) for m in moment.matters],
                       "people": [{"key": p.key, "name": p.name, "injury": p.dynamics.h, "grievance": p.dynamics.r,
                                   "trust": p.trust, "absence_seconds": round(p.absence),
                                   "unanswered": p.unanswered, "reachable": p.reachable} for p in moment.people],
                       **moment.record})
        trace = st.debug.tool_trace
        if trace is not None:
            record["receipts"] = [{"tool": r.tool_name, "success": r.success, "output": str(r.output)[:2000],
                                   "error": r.error} for r in trace.executed_results]
        self._study_complete(st, record)
        return record

    def own_reflection(self) -> dict:
        """Work through one experience no model has digested yet; rewrite the own description when due."""
        config = self._runtime_config
        if (config is None or not getattr(config, "data_dir", None) or not self._features.life_history_context
                or not self._autobiographical_learning):
            return {"status": "unavailable", "reason": "no life history"}
        from runtime.developing_self import DevelopingSelf
        from runtime.life_history import LifeHistoryStore
        backend = SimpleNamespace(generate=lambda system, user: generate(
            self._llm_backend, "self_development", system, user, optional=True))
        result: dict[str, Any] = {"status": "nothing_waiting"}
        try:
            with LifeHistoryStore(config) as store:
                held = tuple(item["occurrence_id"] for item in store.pending_development(status="waiting")
                             if (item.get("metadata") or {}).get("held_by_session"))
                digested = store.digest_pending_development(backend, limit=1, exclude=held)
                if digested:
                    result = {"status": "digested", "backlog": digested}
                if DevelopingSelf.description_open(store.effective_self()):
                    result["description"] = store.describe_self(backend)
                    result["status"] = "digested" if digested else "described"
        except (ResearchBudgetExceeded, ResearchStudyLimit):
            raise
        except Exception as error:
            log.exception("Reflection failed")
            result = {"status": "unavailable", "error": type(error).__name__}
        return result

    def reflect_on_held(self, user_id: str) -> dict:
        """Digest the turns this conversation still holds undigested (its person is not talking now)."""
        if (self._research_mode or not self._autobiographical_learning or not self._development_history
                or self._runtime_config is None):
            return {"status": "nothing_waiting"}
        backend = SimpleNamespace(generate=lambda system, user: generate(
            self._llm_backend, "self_development", system, user, optional=True))
        try:
            return {"status": "digested", "held": self._ingest_live_development(user_id, backend)}
        except (ResearchBudgetExceeded, ResearchStudyLimit):
            raise
        except Exception as error:
            return {"status": "unavailable", "error": type(error).__name__}

    def own_pursuit(self, moment: OwnMoment, *, earlier: list[dict] | None = None) -> dict:
        """Use tools for the matter this moment chose, inside its decision's own execution scope.

        The model proposes the calls; each is held to the owner's permission
        level and, at the default level, to reading and the character's own
        notes and folder. ``earlier`` is what earlier moments on the same
        matter returned, so that work can go on across wakes.
        """
        st, chosen = moment.st, moment.intention
        if chosen is None or self._tool_executor is None:
            return {"status": "unavailable", "reason": "no tools"}
        folder = self.own_folder()
        if folder:
            os.makedirs(folder, exist_ok=True)
        st.appraisal = AppraisalFrame()
        st.person = self.person_profiles.get_or_create(st.user_id)
        st.affect_state = resolve_affect(text="", state=self.engine.state, appraisal=st.appraisal, person=st.person)
        st.dialogue_trace = InnerDialogueTrace(rounds=[], total_llm_calls=0, reached_deadlock=False,
                                              final_candidate=json.dumps({
                                                  "matter": chosen.content, "grounds": chosen.reason,
                                                  "own_folder": OWN_FOLDER if folder else "",
                                                  "permitted_tools": self.own_tools()}, ensure_ascii=False))
        st.action_context = {"selected_intention": asdict(chosen), "recent_tool_receipts": list(earlier or [])[-8:]}
        with execution_scope(moment.decision, chosen.id, purpose="self"):
            self._run_self_intent_step(st)
        trace = st.debug.tool_trace
        results = list(trace.executed_results) if trace is not None else []
        return {"status": "acted" if results else "no_action",
                "steps": [{"tool": r.tool_name, "success": r.success, "output": str(r.output)[:1000],
                           "error": r.error} for r in results]}

    def carry_plan(self, moment: OwnMoment) -> dict:
        """Carry the running plan on because the character chose to, under that decision's scope."""
        plan = self._running_plan()
        chosen = moment.intention
        if plan is None or chosen is None or self._tool_executor is None:
            return {"status": "unavailable", "reason": "no running plan"}
        person = self.person_profiles.get_or_create(self._bound_user_id or moment.st.user_id)
        with execution_scope(moment.decision, chosen.id, purpose="self"):
            result = continue_plan(plan, state=self.engine.state, person=person, defense_active=False,
                                   executor=self._tool_executor, engine=self.engine,
                                   agency_decision=moment.st.agency_decision, autonomy_level=self._autonomy_level)
        moment.st.debug.tool_trace = result.trace
        self._record_capability_gaps(result.capability_gaps)
        self._receipt_history = (self._receipt_history + result.trace.executed_results)[-32:]
        task = result.trace.task_trace
        if task is not None and task.plan is not None:
            moment.st.debug.task_trace = task
            self._active_task_plan = None if task.plan.is_terminal else task.plan
        return {"status": "carried_on", "plan": plan.id, "outcome": task.plan_outcome if task else "",
                "summary": result.tool_context_summary}

    # ------------------------------------------------------------------
    # A message of its own
    # ------------------------------------------------------------------

    def own_message(self, user_id: str, intention: SelfProposal, *, tool_context: str = "",
                    tool_trace=None) -> PipelineResponse | None:
        """Write to this person first. Decided, written, thought about, reviewed and gated like a reply.

        The decision is made with this person's relationship, so the stance,
        the openness and whether the message is sent at all follow from how
        things stand with them. Returns None when it decided against sending.
        """
        self._ensure_bound_user(user_id)
        debug = DebugState(user_message="[own message]", user_id=user_id)
        self._last_own_message_debug = debug
        person = self.person_profiles.get_or_create(user_id)
        self._refresh_relationship_state(user_id)
        self._turn_index += 1
        st = _TurnState(user_message="", user_id=user_id, debug=debug, person=person,
                        dynamics=self._dynamics or RelationshipDynamics(), turn_id=f"own:{self._turn_index}",
                        appraisal=AppraisalFrame(), own_life=True)
        st.t_total = time.perf_counter()
        st.life_history_context = self._load_life_history_context(intention.content)
        self._capture_developing_self(st)
        felt = Personality.from_self(st.developing_self, user_id)
        # What it holds against the person is what an open message would expose of it.
        st.appraisal.request_components = (RequestComponent(
            MESSAGE, intention.content, kind="conversation", user_value=0.1,
            character_value=intention.character_value, character_cost=intention.character_cost,
            character_urgency=intention.urgency, effort=intention.effort, uncertainty=intention.uncertainty,
            evidence_refs=intention.evidence_refs, disclosure_cost=unit(resentment(felt, st.dynamics))),)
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
        semantic = self.semantic_memory.retrieve(intention.content, source_person=user_id,
                                                 limit=self._semantic_cfg.retrieval_limit)
        debug.semantic_memories = semantic
        ctx = PipelineContext(
            modulator_snapshot=self.engine.snapshot(), soul_profile=self.soul,
            developing_self=st.developing_self, person_profile=person,
            self_profile=self.self_profile.get_profile(), relationship_context=None,
            semantic_memories=semantic, life_history_context=st.life_history_context,
            skill_context=self._load_skill_context(), turn_decision=decision,
            agency_decision=st.agency_decision, tool_context_summary=tool_context,
            last_intake_receipt=self.last_intake_receipt)
        relationship = self.relationship_memory.build_context(user_id)
        if not relationship.is_empty():
            ctx.relationship_context = relationship
        debug.retrieved_memories, debug.semantic_memories, debug.relationship_context = prompt_memory_context(ctx)
        st.ctx = ctx
        try:
            result = self.generator.generate(ctx, "", self._conversation_history)
        except (ResearchBudgetExceeded, ResearchStudyLimit):
            raise
        except Exception as error:
            from core.dual_process.generator import GenerationResult
            st.backend_error = error
            result = GenerationResult(response="", failure_kind="backend_failure")
            debug.self_check_issues.append(f"generation: {type(error).__name__}")
        debug.generation_attempts = 1
        result = self._check_dignity(st, result)
        st.gen_result = result
        debug.response = result.response
        delivered = bool(result.response) and debug.delivery_outcome.startswith("delivered")
        if delivered:
            self.engine.drain_energy()
            self._append_conversation_history({"role": "assistant", "content": result.response})
            self._own_unanswered += 1
            for ref in intention.evidence_refs:
                self._follow_ups.pop(ref, None)
                if ref.startswith(("self:", "question:")):
                    self._delivered_subjects[ref] = self._delivered_subjects.get(ref, 0) + 1
        debug.modulator_snapshot = self.engine.snapshot()
        self._record_own_message(st, result.response if delivered else "", debug.delivery_outcome)
        if not delivered:
            return None
        return PipelineResponse(response=result.response, debug=debug)

    def _record_own_message(self, st: _TurnState, delivered: str, outcome: str) -> None:
        self._dynamics = commit_relationship(st.turn_decision)
        self.relationship_memory.save_dynamics(st.user_id, self._dynamics, self._turn_index)
        self._last_decision = st.turn_decision
        record = self._own_activity_record(st, delivered, outcome)
        record.update({"action": "message", "expression_reviews": st.debug.expression_reviews,
                       "expression_delivery": st.debug.expression_delivery})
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
        try:
            if moment.action == "reflect":
                moment.record["reflection"] = (reflect or self.own_reflection)()
            elif moment.action == "pursue" and moment.matter is not None and moment.matter.kind == PLAN:
                carried = self.carry_plan(moment)
                moment.record["plan"] = carried
                if carried.get("status") == "carried_on":
                    response = self.own_message(user_id, chosen, tool_context=carried.get("summary", ""),
                                                tool_trace=moment.st.debug.tool_trace)
            elif moment.action == "pursue":
                moment.record["pursuit"] = self.own_pursuit(moment)
            elif moment.action == "contact":
                response = self.own_message(user_id, chosen)
                moment.record["message"] = {"to": moment.target, "sent": response is not None}
        finally:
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
                self.self_profile.record_behavior("proactive", 0.6, f"own_{moment.action}")
            return response


__all__ = ["OwnLifeMixin", "OwnMoment", "OWN_FOLDER", "MESSAGE"]
