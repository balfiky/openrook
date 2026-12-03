"""Phase 5: the character's own life.

What it does with a moment of its own is one decision of the same function that
decides a turn; nothing here is a threshold, a quota, a timer or a line of text
for it to say. See docs/development/phase5-own-life.md.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import replace
from pathlib import Path

import pytest

from core import inference
from core.grants import execution_denial, execution_scope
from core.memory.study_log import OWN_ACTIVITY, StudyLog, study_log_path
from core.own_life import (
    ACTIONS, BACKLOG, ENERGY_USE, FOLLOW_UP, GRIEVANCE, PLAN, REST_RECOVERY, Matter, Person, action_of,
    contact_target, decide_wake, faded, own_matters, sated, settle, wake_options,
)
from core.self_intent import conversation_proposals
from core.study_record import counterfactual, decide_from_record
from core.types import TaskPlan, TaskStep, ToolCapability, ToolCategory, ToolResult
from core.willingness import (
    POLICY_VERSION, DecisionState, Perception, Personality, RelationshipDynamics, RequestComponent,
    SelfProposal, decide, draw_size, turning_away,
)
from openrook_tools import life_sim
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.own_life import LIFE_SESSION, LifeStore, OwnLife, own_life_path
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor
from tests.support.readings import ScriptedReader, WithReadings, is_review_prompt, plain, read_as

ROOT = Path(__file__).resolve().parents[1]
PASS = json.dumps({"verdict": "pass", "findings": [], "confidence": 0.9, "reason": "nothing departs"})
ZEROS = lambda size: (0.0,) * size   # noqa: E731


class Model:
    """Stands where the model stands. Reviews pass; tool proposals are what the test scripts; replies differ."""

    def __init__(self, actions=None, review=PASS):
        self.calls: list[tuple[str, str]] = []
        self.actions = actions if actions is not None else []
        self.review = review

    def generate(self, system_prompt, user_message, **options):
        self.calls.append((system_prompt, user_message))
        if is_review_prompt(system_prompt):
            return self.review
        if "JSON array" in system_prompt:
            return json.dumps(self.actions)
        return f"Something of its own, written as message {len(self.calls)}."

    def of(self, marker: str) -> list[tuple[str, str]]:
        return [call for call in self.calls if marker in call[0]]


def config_for(tmp_path, **settings) -> RuntimeConfig:
    return RuntimeConfig(data_dir=str(tmp_path / "data"), life_wake_interval_seconds=1000, **settings)


def manager_for(tmp_path, model=None, *, callback=None, **settings):
    model = model or Model()
    config = config_for(tmp_path, **settings)
    manager = SessionManager(config, backend_factory=lambda: WithReadings(model, lambda text: plain(text)),
                             tool_executor_factory=lambda: create_tool_executor(config),
                             proactive_callback=callback)
    return manager, model


def own_entries(data_dir: str) -> list[dict]:
    log = StudyLog(study_log_path(data_dir))
    try:
        return [log.get(item["entry_id"]) for item in reversed(log.entries(kind=OWN_ACTIVITY, limit=200))]
    finally:
        log.close()


def away(life: OwnLife, key: str, seconds: float, **changes) -> None:
    """Put the last exchange with a person this far back, as time would."""
    record = next(item for item in life.store.people() if item["key"] == key)
    data = {k: v for k, v in record.items() if k not in {"key", "rel_key", "user_id", "updated_at"}}
    data["last_exchange_at"] -= seconds
    data.update(changes)
    life.store.save_person(record["key"], record["rel_key"], record["user_id"], data)


ME = {"name": "Mira", "traits": {"calm": 0.8, "curious": 0.75, "blunt": 0.45, "warm": 0.6},
      "dispositions": {"pride": 0.65, "patience": 0.65, "forgiveness": 0.55, "assertiveness": 0.7},
      "values": {"kindness": 0.8, "loyalty": 0.75, "autonomy": 0.85, "honesty": 0.9},
      "drives": {"attachment": {"value": 0.5}, "curiosity": {"value": 0.7}},
      "interests": {"tides": {"description": "why tides lag the moon", "weight": 0.7,
                              "questions": ["Why do tides lag the moon?"]}},
      "opinions": {}, "preferences": {}, "attitudes": {}, "style": {}}
FRIEND = Person("web:ann:c1", "ann", trust=0.6, absence=2 * 86400)
# Something the character left open with a person, as the life store keeps it.
OPEN = {"id": "follow_up:ann:1:c0", "kind": "follow_up", "content": "The route it put off comparing",
        "strength": 0.9, "reason": "A matter it left open with this person.", "refs": [], "substantive": True}


def chosen(matters=(), people=(), *, energy=1.0, tools=True, taken_up=None, me=ME, draw=None):
    state = DecisionState(energy=energy)
    matters = (*own_matters(me, {}, energy), *matters)
    options = wake_options(me, matters, tuple(people), state, tools=tools, taken_up=taken_up)
    decision = decide_wake(Personality.from_self(me, ""), state, options, character_seed=3, turn_id="wake:1",
                           draw=draw if draw is not None else (0.0,) * draw_size(0, len(options)))
    return decision, options


# ---------------------------------------------------------------------------
# One decision function, scope self
# ---------------------------------------------------------------------------

def test_a_wake_is_one_decision_of_the_same_function_in_scope_self():
    decision, options = chosen(people=(FRIEND,))
    assert decision.policy_version == POLICY_VERSION == "willingness-1.6"
    assert decision.scope == "self" and decision.components == () and decision.proposals == options
    assert {option.kind for option in options} == {"pursue", "contact"}
    assert action_of(decision) == "pursue" and decision.selected_intention.id == "own:pursue:self:interests:tides"
    # Nobody is being spoken to: no conversational act is realised, and no floor is taken.
    assert set(decision.expressive_acts[i][1] for i in range(6)) == {0.0}
    assert dict(decision.intention_contributions)["taking_the_floor"] == 0.0
    # The stored record is enough to make the same decision again, and to see what chance did.
    stored = decision.to_dict()
    assert decide_from_record(stored).to_dict() == stored
    assert counterfactual(decision)["replay_matches"] is True


def test_each_of_the_five_things_comes_from_modelled_state_and_nothing_else():
    nothing, options = chosen(tools=False)
    assert options == () and action_of(nothing) == "nothing" and nothing.chosen_silence
    tired, options = chosen(energy=0.2, people=(FRIEND,))
    assert action_of(tired) == "rest" and not any(o.kind == "pursue" for o in options)   # no energy to pursue
    rested, options = chosen()
    assert not any(o.kind == "rest" for o in options)                                   # rest needs a depleted reserve
    waiting = (Matter("backlog:1", BACKLOG, "an episode", 1.0), Matter("backlog:2", BACKLOG, "another", 1.0))
    assert action_of(chosen(waiting, tools=False)[0]) == "reflect"
    assert not any(o.kind == "reflect" for o in chosen()[1])                            # nothing waits, nothing to reflect on
    open_matter = Matter("follow_up:ann:4:c0", FOLLOW_UP, "the route it put off", 0.7, person=FRIEND.key)
    reaching, options = chosen((open_matter,), (FRIEND,))
    assert action_of(reaching) == "contact" and contact_target(reaching.selected_intention) == FRIEND.key
    assert "follow_up:ann:4:c0" in reaching.selected_intention.evidence_refs
    # Someone it cannot reach is no option, whatever is open with them.
    assert not any(o.kind == "contact" for o in chosen((open_matter,), (replace(FRIEND, reachable=False),))[1])
    # Without tools nothing can be pursued.
    assert not any(o.kind == "pursue" for o in chosen(tools=False, people=(FRIEND,))[1])


def test_feelings_about_a_person_weigh_what_it_considers():
    def contact(person, matters=()):
        return next((o for o in chosen(matters, (person,), tools=False)[1] if o.kind == "contact"), None)

    friendly, resented = contact(FRIEND), contact(replace(FRIEND, dynamics=RelationshipDynamics(h=0.6, r=0.5)))
    # What it holds against someone is a cost of writing to them for company or to share.
    assert friendly.character_cost == 0 and (resented is None or resented.character_cost > 0.3)
    assert contact(replace(FRIEND, trust=0.9)).character_value > contact(replace(FRIEND, trust=0.1)).character_value
    # Messages of its own they have not answered make writing again worth less: no count is a limit.
    values = [contact(replace(FRIEND, unanswered=n)).character_value for n in (0, 1, 2)]
    assert values[0] > values[1] > values[2] > 0
    # A developed attitude counts: affection raises the pull of their company, aversion costs.
    fond = {**ME, "attitudes": {"ann": {"weight": 0.8}}}
    averse = {**ME, "attitudes": {"ann": {"weight": -0.8}}}
    company = lambda me: next(o for o in wake_options({**me, "interests": {}}, (), (FRIEND,), DecisionState(),  # noqa: E731
                                                       tools=False) if o.kind == "contact")
    assert company(fond).character_value > company(ME).character_value
    assert company(averse).character_cost > company(ME).character_cost
    # What it holds against a person is itself something to act on: to have it out, or with its tools.
    hurt = replace(FRIEND, dynamics=RelationshipDynamics(h=0.7, r=0.5))
    grievance = Matter(f"grievance:{FRIEND.key}", GRIEVANCE, "what was done to it", 0.7, person=FRIEND.key)
    offered = {o.id for o in chosen((grievance,), (hurt,))[1]}
    assert f"own:pursue:grievance:{FRIEND.key}" in offered
    assert f"own:contact:{FRIEND.key}|grievance:{FRIEND.key}" in offered


def test_satiation_wears_off_over_real_time_and_is_never_a_waiting_period():
    assert sated((100.0,), 100.0) == pytest.approx(1.0)
    assert 0 < sated((100.0,), 100.0 + 86400) < sated((100.0,), 100.0 + 3600) < 1
    fresh = chosen()[0].proposal_utilities[0][1]
    once = chosen(taken_up={"self:interests:tides": 1.0})[0].proposal_utilities[0][1]
    assert fresh > once                                # worth less, still an option the decision prices
    assert action_of(chosen(taken_up={"self:interests:tides": 3.0})[0]) == "nothing"
    assert faded(0.8, 0) == pytest.approx(0.8) and faded(0.8, 72 * 3600) == pytest.approx(0.4)


def test_the_own_action_table_differs_by_character_and_state():
    rows = {name: {row["state"]: row for row in life_sim.own_moments(name, wakes=300)} for name in life_sim.CHARACTERS}
    for name, by_state in rows.items():
        for row in by_state.values():
            assert sum(row[action] for action in ACTIONS) == pytest.approx(1.0)
        assert by_state["tired (energy 0.25)"]["rest"] > 0.9, name
        assert by_state["three experiences not yet digested"]["reflect"] > 0.8, name
        assert by_state["rested, nobody it knows"]["pursue"] > 0.8, name
        assert by_state["the same, each subject taken up twice today"]["nothing"] > 0.9, name
        assert by_state["the same, with no tools"]["pursue"] == 0, name
        assert by_state["it left something open with the friend"]["contact"] > 0.8, name
    hurt = "the friend mistreated it (injury 0.7, grievance 0.5)"
    # The same mistreatment leads different characters to different acts.
    assert rows["assertive and curious"][hurt]["contact"] > 0.9
    assert rows["meek, avoids confrontation"][hurt]["pursue"] > 0.9
    silent = "a friend silent for two days, subjects taken up twice"
    assert rows["packaged default"][silent]["contact"] > rows["meek, avoids confrontation"][silent]["contact"]


# ---------------------------------------------------------------------------
# Not answering and ending a conversation: from state, and wearing off
# ---------------------------------------------------------------------------

def test_turning_away_exists_only_where_something_is_held_against_the_person():
    person = Personality.from_self(ME, "ann")
    component = RequestComponent("c0", "a remark", "conversation", user_value=0.3, effort=0.1)
    worth, cost, facing = turning_away(person, DecisionState(), RelationshipDynamics())
    assert worth == 0
    assert not [p for p in conversation_proposals(ME, {}, (component,), 1.0, turn_away=(worth, cost, facing))
                if p.kind in {"withhold", "leave"}]
    worth, cost, facing = turning_away(person, DecisionState(), RelationshipDynamics(h=0.6, r=0.4))
    offered = {p.kind: p for p in conversation_proposals(ME, {}, (component,), 1.0, turn_away=(worth, cost, facing))}
    assert offered["withhold"].instead_of == offered["leave"].instead_of == ("c0",)
    assert offered["leave"].character_cost > offered["withhold"].character_cost      # ending it is said to their face
    from core.willingness import Stance

    meek = Personality(pride=0.15, assertiveness=0.1, patience=0.3)
    strained = RelationshipDynamics(h=0.9, r=0.8, previous_stance=Stance(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    options = tuple(p for p in conversation_proposals(ME, {}, (component,), 1.0, turn_away=turning_away(
        meek, DecisionState(), strained)) if p.kind in {"withhold", "leave"})
    silent = decide(meek, DecisionState(), strained, Perception(), (component,), character_seed=1,
                    relationship_id="ann", turn_id="1", noise=0.0, proposals=options)
    assert silent.selected_intention.kind == "withhold" and silent.chosen_silence and not silent.grants
    assert set(dict(silent.expressive_acts).values()) == {0.0}


def test_not_answering_and_leaving_arise_from_state_and_wear_off():
    table = {name: {(row["held"], row["when"]): row for row in life_sim.turning(name, turns=300)}
             for name in ("packaged default", "assertive and curious", "meek, avoids confrontation")}
    bad, mild = "badly mistreated (0.9, 0.8)", "mistreated (0.6, 0.4)"
    for name, rows in table.items():
        assert rows[("nothing", "now")]["answered"] == 1.0, name
        assert rows[("a slight (0.2, 0.1)", "now")]["answered"] == 1.0, name
        # It wears off through the modelled state: time takes the injury, then the grievance.
        assert rows[(bad, "now")]["answered"] < 0.2 < 0.95 < rows[(bad, "a week later")]["answered"], name
        assert rows[(bad, "a day later")]["injury"] < 0.01 < rows[(bad, "a day later")]["grievance"]
        assert rows[(mild, "after a repair")]["answered"] > rows[(mild, "now")]["answered"], name
    # Who speaks up ends the conversation; who avoids confrontation says nothing.
    assert table["assertive and curious"][(bad, "now")]["leave"] > 0.9
    assert table["meek, avoids confrontation"][(bad, "now")]["withhold"] > 0.9
    assert table["packaged default"][(mild, "now")]["leave"] > 0 == table["packaged default"][(mild, "now")]["withhold"]


def test_time_alone_settles_injury_and_grievance_at_the_characters_own_pace():
    hurt = RelationshipDynamics(h=0.8, r=0.6, updated_at=1000.0)
    forgiving = Personality(forgiveness=0.9, pride=0.2)
    grudging = Personality(forgiveness=0.1, pride=0.9)
    later = 1000.0 + 6 * 3600
    assert settle(hurt, forgiving, DecisionState(), later).r < settle(hurt, grudging, DecisionState(), later).r < 0.6
    assert settle(hurt, grudging, DecisionState(), 1000.0) is hurt


def test_older_stored_decisions_still_replay_to_themselves():
    for name, count in (("decisions_willingness_1_4.json", 2), ("decisions_willingness_1_5.json", 3)):
        records = json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))
        assert len(records) == count
        for stored in records:
            assert stored["policy_version"] != POLICY_VERSION
            assert decide_from_record(stored).to_dict() == stored


# ---------------------------------------------------------------------------
# No thresholds, no openers
# ---------------------------------------------------------------------------

def test_the_threshold_rules_and_fixed_openers_are_gone():
    source = (ROOT / "core/proactive.py").read_text(encoding="utf-8")
    assert not re.search(r"[<>]=?\s*\d", source)             # no comparison with a number
    assert "evaluate_proactive" not in source and "DEFAULT_" not in source
    for path in ("core/proactive.py", "core/own_life.py", "pipeline/own_life.py", "runtime/own_life.py"):
        text = (ROOT / path).read_text(encoding="utf-8")
        for former in ("on my mind", "been thinking", "Should I continue", "wanted to follow up"):
            assert former not in text, (path, former)
    assert "evaluate_proactive" not in (ROOT / "pipeline/core.py").read_text(encoding="utf-8")
    # The former thresholds are gone; a configuration file that still names them loads.
    assert not hasattr(RuntimeConfig(), "proactive_idle_threshold")
    assert RuntimeConfig().life_enabled is True


# ---------------------------------------------------------------------------
# Settings, scheduling, the cap
# ---------------------------------------------------------------------------

def test_the_life_loop_is_on_by_default_and_its_two_settings_are_checked():
    config = RuntimeConfig()
    assert config.life_enabled is True and config.life_wake_interval_seconds == 900.0
    assert config.life_calls_per_hour == 30
    for bad in ({"life_wake_interval_seconds": 0}, {"life_calls_per_hour": -1}, {"life_calls_per_hour": 1.5}):
        with pytest.raises(ValueError):
            RuntimeConfig(**bad)
    assert RuntimeConfig(research_mode=False, life_calls_per_hour=0).life_calls_per_hour == 0


@pytest.mark.asyncio
async def test_the_loop_wakes_at_the_owners_interval_and_not_before(tmp_path):
    manager, _ = manager_for(tmp_path)
    manager.config.life_wake_interval_seconds = 0.05
    woke = []

    async def wake():
        woke.append(asyncio.get_running_loop().time())
        return {}

    manager._life.wake = wake
    started = asyncio.get_running_loop().time()
    try:
        manager.start_background()
        task = manager._life._task
        manager.start_background()
        assert manager._life._task is task and manager._proactive_task is None     # one loop, started once
        await asyncio.sleep(0.02)
        assert woke == []                                                           # the first wake waits an interval
        await asyncio.sleep(0.2)
        assert len(woke) >= 2 and woke[0] - started >= 0.05
    finally:
        await manager.shutdown()
    assert manager._life._task is None
    count = len(woke)
    await asyncio.sleep(0.1)
    assert len(woke) == count                                                       # stopped with the runtime


@pytest.mark.asyncio
async def test_a_switched_off_life_does_not_wake_and_keeps_one_mood(tmp_path):
    manager, _ = manager_for(tmp_path, life_enabled=False)
    try:
        manager.start_background()
        assert manager._life._task is None
        session = await manager.ensure_session("web", "ann", "c1")
        assert session.pipeline.engine is manager._life.mood.engine
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_every_model_call_of_a_wake_counts_against_the_hourly_cap_which_is_hard(tmp_path, monkeypatch):
    model = Model(actions=[{"tool_name": "fs.list_dir", "arguments": {"path": "."}, "rationale": "look"}])
    manager, _ = manager_for(tmp_path, model, tools_enabled=True, life_calls_per_hour=2)
    life = manager._life
    try:
        from core.thought import write_thought

        pipeline = life._life_pipeline()
        pipeline._thought_writer = write_thought                  # the thought is a model call too
        assert life.calls_left() == 2
        first = await life.wake()
        # The thought and the choice of tools: two calls, both counted, and the cap is reached.
        assert first["action"] == "pursue" and first["calls"] == 2 and life.calls_left() == 0
        before = len(model.calls)
        assert await life.wake() == {"skipped": "call_cap"}        # nothing at all until the hour rolls
        assert len(model.calls) == before
        entries = len(own_entries(manager.config.data_dir))
        assert await life.wake() == {"skipped": "call_cap"} and len(own_entries(manager.config.data_dir)) == entries
        # Chat turns keep their own budgets: the cap is on its own life only.
        assert await manager.handle_message("web", "ann", "c1", "Hello there.")
        # The hour rolls.
        from runtime import own_life
        real = own_life.time.time
        monkeypatch.setattr(own_life.time, "time", lambda: real() + 3601)
        assert life.calls_left() == 2
    finally:
        await manager.shutdown()


def test_the_cap_refuses_a_call_before_it_is_made():
    made = []

    class Backend:
        def generate(self, system, user):
            made.append(system)
            return "text"

    left = [2]

    def gate(phase):
        if not left[0]:
            raise inference.CallCapReached("used up")
        left[0] -= 1

    with inference.inference_turn([], max_calls=5), inference.call_gate(gate):
        inference.generate(Backend(), "generation", "a", "b")
        inference.generate(Backend(), "expression_review", "a", "b", review=True)
        with pytest.raises(inference.CallCapReached):
            inference.generate(Backend(), "private_thought", "a", "b", thought=True)
    assert len(made) == 2
    inference.generate(Backend(), "generation", "a", "b")      # outside the gate nothing is capped
    assert len(made) == 3


# ---------------------------------------------------------------------------
# A wake in the running app
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_newborn_has_a_life_before_anyone_has_written(tmp_path):
    manager, model = manager_for(tmp_path, tools_enabled=True)
    try:
        outcome = await manager._life.wake()
        assert outcome["action"] == "pursue" and outcome["intention"].startswith("own:pursue:self:interests:")
        assert LIFE_SESSION[0] not in manager.active_sessions         # its own session is not a chat
        entry, = own_entries(manager.config.data_dir)
        assert entry["kind"] == OWN_ACTIVITY and entry["person"] == "self" and entry["turn_id"] == "wake:1"
        decision = entry["record"]["decision"]
        assert decision["scope"] == "self" and decision["components"] == []
        assert decision["selected_intention"]["id"] == outcome["intention"]
        assert entry["record"]["action"] == "pursue" and entry["record"]["options"]
        assert entry["counterfactual"]["replay_matches"] is True
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_its_own_tools_stay_inside_the_permission_level_and_its_own_folder(tmp_path):
    actions = [{"tool_name": "fs.write_file", "arguments": {"path": "own/notes.md", "content": "tides"}, "rationale": "a note"},
               {"tool_name": "fs.write_file", "arguments": {"path": "elsewhere.md", "content": "x"}, "rationale": "a note"},
               {"tool_name": "fs.write_file", "arguments": {"path": "own/../escaped.md", "content": "x"}, "rationale": "a note"},
               {"tool_name": "fs.delete_path", "arguments": {"path": "own/notes.md"}, "rationale": "tidy"},
               {"tool_name": "fs.list_dir", "arguments": {"path": "."}, "rationale": "look"},
               {"tool_name": "self.note", "arguments": {"topic": "tides", "text": "they lag"}, "rationale": "remember"}]
    manager, _ = manager_for(tmp_path, Model(actions=actions), tools_enabled=True)
    workspace = Path(manager.config.resolved_tools_workspace)
    try:
        assert manager.config.autonomy_level == "assisted"            # the owner's default level
        await manager._life.wake()
        receipts = {(r["tool"], r["success"]) for r in own_entries(manager.config.data_dir)[0]["record"]["receipts"]}
        assert ("fs.list_dir", True) in receipts and ("self.note", True) in receipts
        assert ("fs.write_file", True) in receipts and ("fs.write_file", False) in receipts
        assert ("fs.delete_path", False) in receipts
        assert (workspace / "own" / "notes.md").read_text() == "tides"
        assert not (workspace / "elsewhere.md").exists() and not (workspace / "escaped.md").exists()
        pipeline = manager._life._life_pipeline()
        assert pipeline.own_folder() == str(workspace / "own")
        assert "fs.read_file" in pipeline.own_tools() and "fs.delete_path" not in pipeline.own_tools()
    finally:
        await manager.shutdown()
    # A higher level widens it; no tools at all leaves nothing to pursue.
    wider, _ = manager_for(tmp_path / "wider", Model(actions=actions[1:2]), tools_enabled=True, autonomy_level="autonomous")
    try:
        await wider._life.wake()
        assert (Path(wider.config.resolved_tools_workspace) / "elsewhere.md").exists()
    finally:
        await wider.shutdown()
    off, _ = manager_for(tmp_path / "off", tools_enabled=True, autonomy_level="off")
    try:
        pipeline = off._life._life_pipeline()
        assert not [name for name in pipeline.own_tools() if not name.startswith("self.")]
    finally:
        await off.shutdown()


def test_only_a_decision_of_its_own_carries_its_own_execution_scope():
    wake, _ = chosen()
    picked = wake.selected_intention
    with execution_scope(wake, picked.id, purpose="self"):
        assert execution_denial("fs.read_file", arguments={"path": "a"}) == ""
    with execution_scope(wake, "own:pursue:something-else", purpose="self"):
        assert execution_denial("fs.read_file", arguments={"path": "a"})
    # An intention selected in a person's turn grants no tool, and a user decision cannot be relabelled.
    turn = decide(Personality(), DecisionState(), RelationshipDynamics(), Perception(affiliation=1.0),
                  (RequestComponent("c0", "idle talk", "conversation", user_value=0.1, effort=0.05),),
                  character_seed=1, relationship_id="ann", turn_id="1", noise=0.0,
                  proposals=(replace(picked, id="self:pursue:tides"),))
    with pytest.raises(ValueError):
        with execution_scope(turn, "self:pursue:tides", purpose="self"):
            pass
    with execution_scope(turn, "self:pursue:tides"):
        assert execution_denial("fs.read_file", arguments={"path": "a"})
    # A contact is a message, never a tool.
    reach, _ = chosen((Matter("follow_up:a", FOLLOW_UP, "open", 0.9, person=FRIEND.key),), (FRIEND,))
    with execution_scope(reach, reach.selected_intention.id, purpose="self"):
        assert execution_denial("fs.read_file", arguments={"path": "a"})


@pytest.mark.asyncio
async def test_it_writes_first_and_the_message_goes_through_writing_review_and_the_gate(tmp_path):
    manager, model = manager_for(tmp_path)
    life = manager._life
    try:
        await manager.handle_message("web", "ann", "c1", "Hello there, how are you today?")
        await manager.evict_session("web:ann:c1", end_conversation=False)      # the page is closed
        away(life, "web:ann:c1", 3 * 86400, matters=[OPEN])
        reviews = len(model.of("Review")) or len([c for c in model.calls if is_review_prompt(c[0])])
        outcome = await life.wake()
        assert outcome["action"] == "contact" and outcome["delivered"]
        written = [c for c in model.calls if c[0].startswith("Express the committed")][-1]
        assert "nobody_wrote_first" in written[1] and "no message was received" in written[1]
        assert len([c for c in model.calls if is_review_prompt(c[0])]) == reviews + 1   # reviewed like any reply
        wake_entry, message_entry = own_entries(manager.config.data_dir)[-2:]
        if wake_entry["turn_id"].startswith("own:"):
            wake_entry, message_entry = message_entry, wake_entry
        assert message_entry["person"] == "ann" and message_entry["reply"] == outcome["delivered"]
        record = message_entry["record"]
        assert record["decision"]["scope"] == "self" and record["decision"]["grants"] == ["message"]
        assert record["decision"]["openness"] == "open" and record["delivery_outcome"] == "delivered"
        assert record["expression_reviews"] and record["decision"]["stance"]["engagement"] > 0
        assert wake_entry["record"]["message"] == {"to": "web:ann:c1", "sent": True,
                                                   "delivery": wake_entry["record"]["message"]["delivery"]}
        assert wake_entry["record"]["message"]["delivery"]["via"] == "inbox"
        # It is part of the conversation the person returns to, and waits in their inbox.
        session = await manager.ensure_session("web", "ann", "c1")
        assert session.pipeline.export_conversation_history()[-1] == {"role": "assistant", "content": outcome["delivered"]}
        waiting = life.store.waiting("web:ann")
        assert [item["message"] for item in waiting] == [outcome["delivered"]]
        # They have not answered: writing again is worth less, and their answer restores it.
        assert session.pipeline._own_unanswered == 1
        await manager.handle_message("web", "ann", "c1", "Good to hear from you.")
        assert session.pipeline._own_unanswered == 0
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_message_the_review_convicts_is_not_sent(tmp_path):
    finding = json.dumps({"verdict": "violation", "confidence": 0.95, "reason": "claims an action",
                          "findings": [{"code": "unverified_external_action_claim", "span": "Something of its own"}]})
    manager, model = manager_for(tmp_path, Model(review=finding))
    life = manager._life
    try:
        model.review = PASS
        await manager.handle_message("web", "ann", "c1", "Hello there, how are you today?")
        model.review = finding
        await manager.evict_session("web:ann:c1", end_conversation=False)
        away(life, "web:ann:c1", 3 * 86400, matters=[OPEN])
        outcome = await life.wake()
        assert outcome["action"] == "contact" and outcome["delivered"] == ""
        assert life.store.waiting("web:ann") == []
        message_entry = next(e for e in own_entries(manager.config.data_dir) if e["turn_id"].startswith("own:"))
        assert message_entry["reply"] == "" and message_entry["record"]["delivery_outcome"] != "delivered"
        assert len(message_entry["record"]["expression_reviews"]) >= 2          # each draft was reviewed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_the_message_decision_is_made_with_that_persons_relationship(tmp_path):
    with_trust = None
    for held in (RelationshipDynamics(), RelationshipDynamics(h=0.9, r=0.9)):
        pipeline = CognitivePipeline(Model(), db_path=":memory:", message_reader=ScriptedReader(read_as()),
                                     draw_source=ZEROS)
        try:
            pipeline._ensure_bound_user("ann")
            pipeline._dynamics = replace(held, updated_at=__import__("time").time())
            intention = SelfProposal("own:contact:ann|person:ann", "contact", "Time since the last exchange",
                                     "Their company.", ("person:ann",), 0.3, effort=0.2)
            response = pipeline.own_message("ann", intention)
            decision = pipeline._last_decision
            assert decision.scope == "self" and decision.relationship.h == pytest.approx(held.h, abs=0.05)
            if not held.h:
                with_trust = decision
                assert response is not None and decision.permits("message")
            else:
                # Company is worth nothing with someone who hurt it: it decides against writing.
                assert response is None and not decision.permits("message")
                assert decision.components[0].margin < with_trust.components[0].margin
        finally:
            pipeline.close()


@pytest.mark.asyncio
async def test_reflection_works_through_undigested_experience(tmp_path, monkeypatch):
    manager, model = manager_for(tmp_path)
    life = manager._life
    try:
        await manager.handle_message("web", "ann", "c1", "Hello there, how are you today?")
        session = manager.active_sessions["web:ann:c1"]
        assert session.pipeline._development_history                       # a turn no model has digested
        people, matters, records = life.people(__import__("time").time())
        waiting = life.waiting_experience(records)
        assert [m.kind for m in waiting] == [BACKLOG] and waiting[0].person == "web:ann:c1"
        digested = []
        monkeypatch.setattr(type(session.pipeline), "_ingest_live_development",
                            lambda self, user_id, backend, **kw: digested.append(user_id) or {"steps": []})
        outcome = await life.wake()
        assert outcome["action"] == "reflect" and digested == ["ann"]
        entry = own_entries(manager.config.data_dir)[-1]
        assert entry["record"]["reflection"] == {"status": "digested", "held": {"steps": []}}
        # Having just reflected, doing it again is worth less.
        assert life.store.taken_up(__import__("time").time())["experience:undigested"] == pytest.approx(1.0, abs=0.01)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_reflection_digests_what_life_history_holds_and_develops_the_fast_lane(tmp_path, monkeypatch):
    from runtime import life_history

    manager, _ = manager_for(tmp_path)
    pipeline = manager._life._life_pipeline()
    seen = {}

    class Store:
        def __init__(self, config):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def pending_development(self, status=""):
            return [{"occurrence_id": "held", "metadata": {"held_by_session": True}},
                    {"occurrence_id": "free", "metadata": {}}]

        def digest_pending_development(self, backend, limit=1, exclude=()):
            seen.update(limit=limit, exclude=exclude)
            return [{"occurrence_id": "free", "steps": [{"lane": "fast", "accepted": True}]}]

        def effective_self(self):
            return {"description_open": False}

    monkeypatch.setattr(life_history, "LifeHistoryStore", Store)
    try:
        result = pipeline.own_reflection()
        assert result["status"] == "digested" and result["backlog"][0]["steps"][0]["lane"] == "fast"
        assert seen == {"limit": 1, "exclude": ("held",)}       # a turn a live chat still holds is left to it
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# Plans and matters left open
# ---------------------------------------------------------------------------

def plan_pipeline(model, tmp_path):
    from openrook_tools.executor import ToolExecutor
    from openrook_tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(ToolCapability(name="notes.read", description="Read a note", category=ToolCategory.READ_ONLY,
                                     arg_schema={"type": "object", "properties": {"name": {"type": "string"}}}))
    executor = ToolExecutor(registry)
    ran = []
    executor.register_handler("notes.read", lambda args: ran.append(args["name"]) or ToolResult(
        tool_name="notes.read", success=True, output=f"contents of {args['name']}"))
    pipeline = CognitivePipeline(model, db_path=":memory:", tool_executor=executor,
                                 message_reader=ScriptedReader(read_as()), draw_source=ZEROS)
    pipeline._ensure_bound_user("ann")
    pipeline._active_task_plan = TaskPlan(
        id="p1", goal="Read the three notes", origin_decision_id="7",
        steps=[TaskStep(id=f"s{i}", description=f"read note {i}", tool_name="notes.read",
                        arguments={"name": f"n{i}"}) for i in range(5)])
    return pipeline, ran


def test_a_plan_is_carried_on_between_turns_by_its_own_choice(tmp_path):
    model = Model()
    pipeline, ran = plan_pipeline(model, tmp_path)
    try:
        matter, = [m for m in pipeline.person_matters("ann") if m.kind == PLAN]
        assert matter.id == "plan:p1" and matter.person == "ann" and 0 < matter.strength <= 1
        # Leave only the plan on its agenda, so the choice is about the plan.
        pipeline._effective_self = {**pipeline._effective_self, "interests": {}, "opinions": {}}
        pipeline._birth_self = pipeline._effective_self
        moment, response = pipeline.own_moment("ann")
        assert moment.action == "pursue" and moment.intention.id == "own:pursue:plan:p1"
        assert moment.decision.scope == "self" and not moment.decision.components
        assert ran == ["n0", "n1", "n2"]                              # the next steps, a few per moment
        assert pipeline._active_task_plan.current_step_index == 3
        assert moment.record["plan"]["status"] == "carried_on"
        # It tells the person, in a message decided, written and reviewed like a reply, with the receipts.
        assert response is not None and response.debug.turn_decision.scope == "self"
        told = [c for c in model.calls if c[0].startswith("Express the committed")][-1]
        assert "Tool Execution Results" in told[0] and "notes.read" in told[0]
        moment, _ = pipeline.own_moment("ann")
        assert ran == ["n0", "n1", "n2", "n3", "n4"] and pipeline._active_task_plan is None
        assert not [m for m in pipeline.person_matters("ann") if m.kind == PLAN]      # finished: off the agenda
    finally:
        pipeline.close()


def test_a_plan_nobody_decided_on_and_a_plan_it_does_not_choose_stay_where_they_are(tmp_path):
    pipeline, ran = plan_pipeline(Model(), tmp_path)
    try:
        pipeline._active_task_plan.origin_decision_id = ""
        assert not [m for m in pipeline.person_matters("ann") if m.kind == PLAN]
        pipeline._active_task_plan.origin_decision_id = "7"
        pipeline.engine.state.energy = 0.1                              # too tired: it rests instead
        moment, response = pipeline.own_moment("ann")
        assert moment.action == "rest" and ran == [] and response is None
        assert any(o.id == "own:rest:resource:energy" for o in moment.options)
        assert pipeline._active_task_plan.current_step_index == 0
    finally:
        pipeline.close()


def test_what_it_put_off_becomes_an_open_matter_from_the_decision_never_from_wording(tmp_path):
    pipeline = CognitivePipeline(Model(), db_path=":memory:", message_reader=ScriptedReader(read_as()),
                                 draw_source=ZEROS)
    try:
        pipeline._ensure_bound_user("ann")
        asked = RequestComponent("c0", "Compare the two routes", "task", user_value=0.7, effort=0.4)
        talk = RequestComponent("c1", "How was your day", "conversation", user_value=0.2, effort=0.05)
        deferral = SelfProposal("self:defer:goal:x", "defer", "Finish the map first", "A competing pursuit.",
                                ("goal:x",), 1.0, instead_of=("c0",))
        decision = decide(Personality(), DecisionState(), RelationshipDynamics(), Perception(), (asked, talk),
                          character_seed=1, relationship_id="ann", turn_id="4", noise=0.0, proposals=(deferral,))
        assert decision.selected_intention.kind == "defer" and decision.declined == ("c0",)
        from pipeline.types import DebugState, _TurnState

        st = _TurnState(user_message="I'll get back to you, I promise", user_id="ann",
                        debug=DebugState(delivery_outcome="delivered"), turn_decision=decision)
        pipeline._note_open_matters(st)
        item, = pipeline._follow_ups.values()
        assert item["description"] == "Compare the two routes" and item["strength"] == 0.7
        matter, = [m for m in pipeline.person_matters("ann") if m.kind == FOLLOW_UP]
        assert matter.id == "follow_up:ann:4:c0" and matter.person == "ann"
        # The same words with a decision that deferred nothing leave nothing open.
        other = CognitivePipeline(Model(), db_path=":memory:", message_reader=ScriptedReader(read_as()))
        try:
            other._ensure_bound_user("ann")
            plain_turn = decide(Personality(), DecisionState(), RelationshipDynamics(), Perception(), (talk,),
                                character_seed=1, relationship_id="ann", turn_id="4", noise=0.0)
            other._note_open_matters(replace(st, turn_decision=plain_turn))
            assert other._follow_ups == {}
        finally:
            other.close()
        # A turn that was not delivered leaves nothing open either.
        pipeline._follow_ups.clear()
        pipeline._note_open_matters(replace(st, debug=DebugState(delivery_outcome="expression_failure")))
        assert pipeline._follow_ups == {}
        # It survives a restart, and is settled when the character gets back to the person.
        pipeline._note_open_matters(st)
        saved = pipeline.export_session_state()
        pipeline._follow_ups.clear()
        pipeline.restore_session_state(saved)
        moment, response = pipeline.own_moment("ann")
        assert moment.action == "contact" and "follow_up:ann:4:c0" in moment.intention.evidence_refs
        assert response is not None and pipeline._follow_ups == {}
    finally:
        pipeline.close()


def test_work_it_undertook_and_did_not_carry_out_is_left_open(tmp_path):
    pipeline = CognitivePipeline(Model(), db_path=":memory:", message_reader=ScriptedReader(read_as()))
    try:
        pipeline._ensure_bound_user("ann")
        from core.types import ToolTrace
        from pipeline.types import DebugState, _TurnState

        done = RequestComponent("c0", "Read a.txt", "task", user_value=0.6, capability_requirements=("fs.read_file",))
        left = RequestComponent("c1", "Read b.txt", "task", user_value=0.5, capability_requirements=("fs.read_file",))
        said = RequestComponent("c2", "Say what you think of it", "task", user_value=0.5)
        decision = decide(Personality(), DecisionState(), RelationshipDynamics(), Perception(), (done, left, said),
                          character_seed=1, relationship_id="ann", turn_id="9", noise=0.0)
        assert decision.grants == ("c0", "c1", "c2")
        trace = ToolTrace(executed_results=[ToolResult(tool_name="fs.read_file", success=True, output="a",
                                                       metadata={"component_id": "c0"})])
        pipeline._note_open_matters(_TurnState(user_message="", user_id="ann", turn_decision=decision,
                                               debug=DebugState(delivery_outcome="delivered", tool_trace=trace)))
        assert [item["component"] for item in pipeline._follow_ups.values()] == ["c1"]
    finally:
        pipeline.close()


# ---------------------------------------------------------------------------
# One mood
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mood_and_energy_are_the_characters_across_chats_and_restarts(tmp_path):
    manager, _ = manager_for(tmp_path)
    try:
        await manager.handle_message("web", "ann", "c1", "Hello there, how are you today?")
        first = manager.active_sessions["web:ann:c1"].pipeline
        energy = first.engine.state.energy
        assert energy < 1.0                                           # the turn used energy
        await manager.handle_message("telegram", "bo", "77", "Good morning to you.")
        second = manager.active_sessions["telegram:bo:77"].pipeline
        assert second.engine is first.engine is manager._life.mood.engine
        assert first.engine.state.energy < energy                     # the second chat spent the same reserve
        first.engine.state.valence = 0.123
        assert second.engine.snapshot()["valence"] == 0.123
        spent = first.engine.state.energy
        manager._life.mood.save()
    finally:
        await manager.shutdown()
    again, _ = manager_for(tmp_path)
    try:
        session = await again.ensure_session("web", "cy", "new")       # a chat that never existed before
        assert session.pipeline.engine.state.energy == pytest.approx(spent, abs=0.01)   # no fresh start
        assert session.pipeline.engine.state.valence == pytest.approx(0.123, abs=0.01)
    finally:
        await again.shutdown()


@pytest.mark.asyncio
async def test_activity_uses_energy_and_rest_restores_it_over_real_time_only(tmp_path):
    look = {"tool_name": "fs.list_dir", "arguments": {"path": "."}, "rationale": "look"}
    manager, _ = manager_for(tmp_path, Model(actions=[look]), tools_enabled=True)
    life = manager._life
    try:
        pipeline = life._life_pipeline()
        mood = life.mood
        mood.engine.state.energy = 1.0
        outcome = await life.wake()
        effort = 0.3
        # One tool action carried out: what it used, once.
        assert outcome["action"] == "pursue" and mood.engine.state.energy == pytest.approx(1 - ENERGY_USE * effort, abs=0.01)
        mood.engine.state.energy = 0.2
        resting = await life.wake()
        assert resting["action"] == "rest" and mood.resting is True
        assert mood.engine.state.energy == pytest.approx(0.2, abs=0.005)        # choosing rest recharges nothing
        idle = life.store  # noqa: F841
        rate = pipeline.engine._constants.recovery_rate
        mood.advance(mood.updated_at + 3600, talking=False)
        assert mood.engine.state.energy == pytest.approx(0.2 + REST_RECOVERY * rate, abs=0.005)   # an hour of rest
        mood.resting = False
        before = mood.engine.state.energy
        mood.advance(mood.updated_at + 3600, talking=False)
        assert mood.engine.state.energy == pytest.approx(before + rate, abs=0.005)             # an idle hour
        mood.resting = True
        mood.advance(mood.updated_at + 1.0)                                                       # a conversation
        assert mood.resting is False
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_time_passes_once_for_the_one_mood(tmp_path):
    manager, _ = manager_for(tmp_path)
    try:
        await manager.handle_message("web", "ann", "c1", "Hello there, how are you today?")
        await manager.handle_message("web", "bo", "c2", "Good morning to you.")
        mood = manager._life.mood
        mood.engine.state.energy = 0.5
        start = mood.updated_at
        elapsed = mood.advance(start + 1800)
        assert elapsed == 1800 and mood.advance(start + 1800) == 0
        rate = mood.engine._constants.recovery_rate
        assert mood.engine.state.energy == pytest.approx(0.5 + rate / 2, abs=0.002)   # half an hour, counted once
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# Feelings lead to action in a conversation
# ---------------------------------------------------------------------------

def hostile_pipeline(model, h, r, *, soul=None):
    pipeline = CognitivePipeline(model, db_path=":memory:", draw_source=ZEROS,
                                 message_reader=ScriptedReader(lambda text: plain(text)))
    pipeline._ensure_bound_user("ann")
    pipeline._refresh_relationship_state("ann")
    pipeline._dynamics = RelationshipDynamics(h=h, r=r, updated_at=__import__("time").time())
    pipeline.relationship_memory.save_dynamics("ann", pipeline._dynamics, 0)
    return pipeline


def test_ending_a_conversation_is_a_recorded_decision_and_nothing_is_ended_without_one():
    model = Model()
    pipeline = hostile_pipeline(model, 0.95, 0.9)
    seen = []
    pipeline._life_observer = lambda pipe, st: seen.append(st.debug.conversation_left)
    try:
        result = pipeline.process("So what do you say now", "ann")
        decision = result.debug.turn_decision
        assert decision.selected_intention.kind == "leave" and decision.declined == ("c0",)
        assert result.response and result.debug.conversation_left is True and seen == [True]
        entry = pipeline.study_log.latest(person="ann")
        full = pipeline.study_log.get(entry["entry_id"])
        assert full["record"]["conversation_left"] is True
        assert full["record"]["decision"]["selected_intention"]["kind"] == "leave"
        assert full["self_initiated"] == 0                      # leaving is not a pursuit of its own
    finally:
        pipeline.close()
    calm = hostile_pipeline(Model(), 0.0, 0.0)
    try:
        result = calm.process("So what do you say now", "ann")
        assert result.debug.conversation_left is False and result.debug.turn_decision.grants == ("c0",)
        assert not [p for p in result.debug.turn_decision.proposals if p.kind in {"leave", "withhold"}]
    finally:
        calm.close()


@pytest.mark.asyncio
async def test_the_runtime_ends_a_conversation_the_character_left(tmp_path):
    manager, _ = manager_for(tmp_path)
    try:
        await manager.handle_message("web", "ann", "c1", "Hello there, how are you today?")
        session = manager.active_sessions["web:ann:c1"]
        pipeline = session.pipeline
        pipeline._dynamics = RelationshipDynamics(h=0.95, r=0.9, updated_at=__import__("time").time())
        pipeline.relationship_memory.save_dynamics("ann", pipeline._dynamics, pipeline._turn_index)
        reply = await manager.handle_message("web", "ann", "c1", "So what do you say now")
        assert reply and session.last_debug.conversation_left is True
        for _ in range(400):
            if not pipeline.export_conversation_history():
                break
            await asyncio.sleep(0.01)
        assert pipeline.export_conversation_history() == []     # the conversation is over; the grudge is not
        assert pipeline._dynamics.r > 0.5
    finally:
        await manager.shutdown()


def test_not_answering_is_a_recorded_silence_and_returns_nothing_to_send():
    from config.loader import configuration_scope, get_config

    config = __import__("copy").deepcopy(get_config())
    config.soul.dispositions.update({"pride": 0.15, "assertiveness": 0.1, "patience": 0.3})
    with configuration_scope(config):
        model = Model()
        pipeline = hostile_pipeline(model, 0.95, 0.9)
        try:
            before = len(model.calls)
            result = pipeline.process("So what do you say now", "ann")
            decision = result.debug.turn_decision
            assert decision.selected_intention.kind == "withhold" and decision.chosen_silence
            assert result.response == "" and result.debug.delivery_outcome == "chosen_silence"
            assert not [c for c in model.calls[before:] if c[0].startswith("Express the committed")]
            result.raise_for_backend_failure()                  # an empty reply by choice is not a failure
            full = pipeline.study_log.get(pipeline.study_log.latest(person="ann")["entry_id"])
            assert full["record"]["decision"]["chosen_silence"] is True and full["reply"] == ""
        finally:
            pipeline.close()


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------

def test_the_inbox_keeps_a_message_until_it_reaches_the_person(tmp_path):
    store = LifeStore(own_life_path(str(tmp_path)))
    assert not store.exists() and store.waiting("web:ann") == [] and store.people() == []
    first = store.post("web:ann", "web:ann:c1", "one", via="inbox")
    store.post("web:bo", "web:bo:c1", "for someone else", via="inbox")
    store.post("web:ann", "web:ann:c2", "two", via="inbox")
    assert [item["message"] for item in store.waiting("web:ann")] == ["one", "two"]
    assert store.delivered("web:bo", [first]) == 0                  # nobody acknowledges another's message
    assert store.delivered("web:ann", [first]) == 1
    assert [item["message"] for item in store.waiting("web:ann")] == ["two"]
    store.forget_person("web:ann")
    assert store.waiting("web:ann") == [] and len(store.waiting("web:bo")) == 1


@pytest.mark.asyncio
async def test_the_live_channel_stays_open_until_a_message_arrives(tmp_path):
    manager, _ = manager_for(tmp_path)
    life = manager._life
    try:
        assert await life.inbox("web:ann") == []
        listening = asyncio.create_task(life.inbox("web:ann", wait=5))
        await asyncio.sleep(0.05)
        assert not listening.done()
        report = await life.deliver("web:ann:c1", "web:ann", "ann", "Are you there?")
        assert report["via"] == "inbox"
        arrived = await asyncio.wait_for(listening, timeout=2)
        assert [item["message"] for item in arrived] == ["Are you there?"]
        # Returned is not delivered: a page closed before it showed it gets it again.
        assert [item["id"] for item in await life.inbox("web:ann")] == [report["id"]]
        assert await life.acknowledge("web:ann", [report["id"]]) == 1
        assert await life.inbox("web:ann") == []                 # acknowledged: it arrived once
        started = asyncio.get_running_loop().time()
        assert await life.inbox("web:ann", wait=0.2) == []
        assert asyncio.get_running_loop().time() - started >= 0.15
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_telegram_and_console_use_their_own_paths(tmp_path):
    from runtime.own_life import Channel, NotDelivered

    sent, printed = [], []
    running = {"console": True, "telegram": True}

    async def console(chat_id, user_id, text):
        printed.append((chat_id, user_id, text))

    manager, _ = manager_for(tmp_path)
    life = manager._life
    try:
        life.senders["console"] = Channel(console, lambda: running["console"])
        assert life._reachable("console:me:direct") and life._reachable("web:ann:c1")
        assert (await life.deliver("console:me:direct", "console:me", "me", "hello"))["status"] == "sent"
        assert printed == [("direct", "me", "hello")]
        running["console"] = False                                # a channel that is not running reaches nobody
        assert not life._reachable("console:me:direct")
        assert (await life.deliver("console:me:direct", "console:me", "me", "x"))["status"] == "not_delivered"
        assert len(printed) == 1

        async def telegram(chat_id, user_id, text):
            sent.append((chat_id, user_id, text))

        life.senders["telegram"] = Channel(telegram, lambda: running["telegram"])
        assert (await life.deliver("telegram:42:9000", "telegram:42", "42", "hello"))["status"] == "sent"
        assert sent == [("9000", "42", "hello")]

        async def broken(chat_id, user_id, text):
            raise RuntimeError("down")

        life.senders["telegram"] = broken
        report = await life.deliver("telegram:42:9000", "telegram:42", "42", "hello")
        assert report["status"] == "failed" and report["error"] == "RuntimeError"

        async def stopped(chat_id, user_id, text):
            raise NotDelivered("Telegram is not running")

        life.senders["telegram"] = stopped
        assert await life.deliver("telegram:42:9000", "telegram:42", "42", "hello") == {
            "via": "telegram", "status": "not_delivered", "reason": "Telegram is not running"}
        assert not life.store.exists() or life.store.waiting("telegram:42") == []
    finally:
        await manager.shutdown()

    async def callback(session_key, user_id, message):
        raise AssertionError("a bare callback is not a channel")

    bare, _ = manager_for(tmp_path / "bare", callback=callback)
    try:
        # A callback alone does not make every platform reachable: without a channel that person is no option.
        assert not bare._life._reachable("telegram:42:9000") and not bare._life._reachable("console:me:direct")
        report = await bare._life.deliver("telegram:42:9000", "telegram:42", "42", "x")
        assert report["status"] == "not_delivered"
    finally:
        await bare.shutdown()


def test_the_web_chat_reads_its_inbox_and_the_page_listens(tmp_path):
    from fastapi.testclient import TestClient

    from interface import api

    manager, _ = manager_for(tmp_path)
    api.set_session_manager(manager)
    try:
        with TestClient(api.app) as client:
            assert client.get("/chat/inbox", params={"user_id": "ann"}).json() == {"messages": []}
            manager._life.store.post("web:ann", "web:ann:c1", "I kept thinking about the tides.", via="inbox")
            body = client.get("/chat/inbox", params={"user_id": "ann"}).json()
            assert [(m["message"], m["chat_id"]) for m in body["messages"]] == [("I kept thinking about the tides.", "c1")]
            # Not delivered until the page says it showed it: a reload gets it again.
            again = client.get("/chat/inbox", params={"user_id": "ann"}).json()
            assert [m["id"] for m in again["messages"]] == [m["id"] for m in body["messages"]]
            ids = [m["id"] for m in body["messages"]]
            assert client.post("/chat/inbox/ack", json={"user_id": "bo", "ids": ids}).json() == {"acknowledged": 0}
            assert len(client.get("/chat/inbox", params={"user_id": "ann"}).json()["messages"]) == 1
            assert client.post("/chat/inbox/ack", json={"user_id": "ann", "ids": ids}).json() == {"acknowledged": 1}
            assert client.get("/chat/inbox", params={"user_id": "ann"}).json() == {"messages": []}
            assert client.post("/chat/inbox/ack", json={"user_id": "../x", "ids": ids}).status_code == 422
            assert client.get("/chat/inbox", params={"user_id": "../x"}).status_code == 400
            page = client.get("/").text
            assert '/assets/arrivals.js' in page and 'cfg-life_calls_per_hour' in page
            script = client.get("/assets/arrivals.js").text
            assert "/chat/inbox" in script and "window.OpenRookChat" in script
            assert "/chat/inbox/ack" in script and "chat_id" in script and "chat.chatId" in script
    finally:
        api.set_session_manager(None)
    chat = (ROOT / "interface/static/chat.js").read_text(encoding="utf-8")
    assert "window.OpenRookChat" in chat and "life_calls_per_hour" in chat and "proactive_" not in chat
    assert "life_actions_per_wake" in chat and "chatId, historyReady" in chat


def test_the_owner_sets_how_often_it_wakes_and_the_cap(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from interface import api
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    cfg_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN).write_yaml(str(cfg_path))
    monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(cfg_path))
    with TestClient(api.app, headers=owner_headers()) as client:
        saved = client.post("/config", json={"life_wake_interval_seconds": 120, "life_calls_per_hour": 7,
                                             "life_enabled": False})
        assert saved.status_code == 200, saved.text
        config = client.get("/config").json()["config"]
        assert (config["life_wake_interval_seconds"], config["life_calls_per_hour"], config["life_enabled"]) == (120, 7, False)
        assert client.post("/config", json={"life_wake_interval_seconds": 1}).status_code == 422
        assert client.post("/config", json={"life_calls_per_hour": -1}).status_code == 422


# ---------------------------------------------------------------------------
# The character gate
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nothing_of_its_own_happens_while_the_character_is_being_replaced(tmp_path):
    from interface import api, character_gate

    manager, model = manager_for(tmp_path, tools_enabled=True)
    api._wire_own_life(manager)
    try:
        assert manager._life.paused is character_gate.is_closed
        assert character_gate.try_close()
        try:
            assert await manager._life.wake() == {"skipped": "paused"}
            assert model.calls == [] and own_entries(manager.config.data_dir) == []
            listening = asyncio.create_task(manager._life.inbox("web:ann", wait=5))
            assert await asyncio.wait_for(listening, timeout=2) == []        # the live channel lets go at once
        finally:
            character_gate.open_again()
        assert (await manager._life.wake())["action"] == "pursue"
    finally:
        await manager.shutdown()


def test_a_character_that_has_lived_resumes_its_life_when_the_app_starts(tmp_path, monkeypatch):
    from interface import api

    started = []

    class Manager:
        def start_background(self):
            started.append(True)

    monkeypatch.setattr(api, "get_session_manager", lambda: Manager())
    unborn = config_for(tmp_path / "unborn")
    api.start_background_work(unborn)
    assert started == []                                   # nobody has been born here yet
    lived = config_for(tmp_path / "lived")
    os.makedirs(os.path.join(lived.data_dir, "shared"))
    api.start_background_work(lived)                       # at startup, and after a restore
    assert started == [True]
    api.start_background_work(replace(lived, life_enabled=False))
    assert started == [True]


@pytest.mark.asyncio
async def test_it_stays_out_of_the_way_of_someone_who_is_talking_to_it(tmp_path):
    manager, model = manager_for(tmp_path, tools_enabled=True)
    try:
        session = await manager.ensure_session("web", "ann", "c1")
        session.mark_work_started()
        assert await manager._life.wake() == {"skipped": "in_conversation"}
        session.mark_work_finished()
        assert (await manager._life.wake())["action"] in ACTIONS
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# Research mode
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_message_the_research_subject_sends_is_decided_written_and_reviewed(tmp_path):
    from tests.test_decision_contract import ContractBackend, events_of
    from tests.test_research_runtime import manager as research_manager

    chosen_message = "I want to tell Ari about the tides."
    backend = ContractBackend([json.dumps({"action": "wait", "reason": "Observe"}),
                               json.dumps({"action": "contact", "session_key": "console:ari:direct",
                                           "message": chosen_message, "reason": "It is on my mind"})])
    delivered = []

    async def callback(session_key, user_id, message):
        delivered.append((session_key, message))

    runtime, _ = research_manager(tmp_path, backend)
    runtime._proactive_callback = callback
    try:
        assert runtime._agent.manifest["contact_contract_version"] == 2
        await runtime.handle_message("console", "ari", "direct", "Hello.")
        backend.response = "Ari, the tides lag the moon by about fifty minutes a day."
        await runtime._proactive_sweep()
        await runtime._proactive_sweep()
        written, = events_of(runtime, "contact_written")
        assert written["sent"] is True and written["reviews"] >= 1
        assert written["decision"]["scope"] == "self" and written["decision"]["grants"] == ["message"]
        (key, message), = delivered
        assert key == "console:ari:direct" and message and message != chosen_message   # written, not passed through
        record, = runtime._agent.store.list("delivery")
        assert record["message"] == message and record["status"] == "delivered"
        # A run recorded before this keeps what it did: the chosen text as sent.
        runtime._agent.manifest["contact_contract_version"] = 1
        backend.responses = iter([json.dumps({"action": "contact", "session_key": "console:ari:direct",
                                              "message": "verbatim", "reason": "old contract"})])
        await runtime._proactive_sweep()
        assert delivered[-1] == ("console:ari:direct", "verbatim")
    finally:
        await runtime.shutdown()


# ---------------------------------------------------------------------------
# The study log has every activity
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_every_own_activity_is_in_the_study_log_with_decision_thought_and_receipts(tmp_path):
    from core.thought import WRITTEN, Thought

    model = Model(actions=[{"tool_name": "fs.list_dir", "arguments": {"path": "."}, "rationale": "look"}])
    manager, _ = manager_for(tmp_path, model, tools_enabled=True)
    life = manager._life
    try:
        pipeline = life._life_pipeline()
        asked = []
        pipeline._thought_writer = lambda *, backend, evidence: asked.append(evidence) or Thought(WRITTEN, "Mine.")
        await life.wake()                                        # pursue
        pipeline.engine.state.energy = 0.2
        await life.wake()                                        # rest
        pipeline.engine.state.energy = 1.0
        for matter in [m.id for m in own_matters(pipeline._effective_self, {}, 1.0)]:
            for _ in range(4):
                life.store.take_up(matter)
        await life.wake()                                        # nothing left that is worth doing
        entries = own_entries(manager.config.data_dir)
        assert [entry["record"]["action"] for entry in entries] == ["pursue", "rest", "nothing"]
        for entry in entries:
            assert entry["kind"] == OWN_ACTIVITY and entry["status"] == "complete"
            assert entry["record"]["decision"]["scope"] == "self" and "state_after" in entry["record"]
            assert "calls_left_this_hour" in entry["record"] and isinstance(entry["record"]["agenda"], list)
        pursued, rested, idle = entries
        assert pursued["thought"] == "Mine." and pursued["thought_status"] == "written"
        assert pursued["record"]["receipts"] == [
            {"tool": "fs.list_dir", "success": True, "output": pursued["record"]["receipts"][0]["output"], "error": None}]
        assert rested["thought_status"] == "written"
        # A moment in which it does nothing asks for no thought and spends no call.
        assert idle["thought_status"] == "not_due" and idle["record"]["llm_calls"] == []
        # Only a moment in which it started something counts as self-initiated in the log's filter.
        assert (pursued["self_initiated"], rested["self_initiated"], idle["self_initiated"]) == (1, 0, 0)
        assert asked[0]["moment"]["kind"] == "own_activity" and asked[0]["moment"]["purpose"]
        # None of it is in any conversation or prompt.
        assert all("Mine." not in user for _, user in model.calls)
    finally:
        await manager.shutdown()
