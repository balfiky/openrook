"""Round H4 talk that fits (willingness-1.13): fit, the price of changing the subject,
interest in the person, acquaintance facts, own-message marks and life after setup.

See docs/development/round-h4-talk.md.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from core.appraisal import _reader_input
from core.conversation_marks import OWN_MESSAGE, UNANSWERED
from core.dual_process.generator import ResponseGenerator
from core.memory.relationship import NullRelationshipMemory, RelationshipMemory
from core.memory.study_log import _flags
from core.policy_versions import TALK_POLICY_VERSION, PolicyFeature, has_policy_feature, versions_with_feature
from core.review import _PROMPT_HEAD, _PROMPT_HEAD_RESEARCH, review_evidence
from core.self_intent import (
    ASKED_BEFORE,
    PERSON_UNKNOWN,
    conversation_proposals,
    familiarity,
    interest_proposal,
    subject_parts,
)
from core.study_record import counterfactual, decide_from_record
from core.thought import thought_evidence
from core.willingness import (
    POLICY_VERSION,
    TAKE_INTEREST,
    DecisionState,
    Perception,
    Personality,
    RelationshipDynamics,
    RequestComponent,
    SelfProposal,
    care,
    curiosity,
    decide,
    subject_price,
)
from openrook_tools import talk_sim
from pipeline import CognitivePipeline
from pipeline.types import PipelineContext
from runtime.config import RuntimeConfig
from tests.support.readings import ReadingBackend, plain

ROOT = Path(__file__).resolve().parents[1]
SOUL = "tests/fixtures/talk_trial_soul.yaml"
EARLIER = "willingness-1.12"


def trial() -> Personality:
    return Personality.from_self(talk_sim.soul_file_self(ROOT / SOUL)[1], "person")


def talk(description="a story about the day", **fields) -> RequestComponent:
    values = {"kind": "conversation", "user_value": 0.3, "effort": 0.2, "uncertainty": 0.2, **fields}
    return RequestComponent("c0", description, source_span=description, **values)


def subject(*, fits=(), kind="pursue", ref="self:interests:night_walks") -> SelfProposal:
    return SelfProposal(f"self:{kind}:{ref}", kind, "Night walks", "It walks at night.", (ref,), 0.8,
                        effort=0.2, fits=tuple(fits))


# ---------------------------------------------------------------------------
# Versions and replay
# ---------------------------------------------------------------------------


def test_talk_came_with_1_13_and_stored_1_12_and_1_13_decisions_replay_field_for_field():
    assert versions_with_feature(PolicyFeature.TALK)[0] == "willingness-1.13"
    assert has_policy_feature(POLICY_VERSION, PolicyFeature.TALK)
    assert not has_policy_feature(EARLIER, PolicyFeature.TALK)
    for version in (EARLIER, "willingness-1.13"):
        name = f"decisions_{version.replace('-', '_').replace('.', '_')}.json"
        records = json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))
        assert records
        for stored in records:
            assert stored["policy_version"] == version
            replayed = decide_from_record(stored)
            assert replayed.to_dict() == stored
            assert counterfactual(replayed)["replay_matches"] is True


def test_interest_in_the_person_does_not_exist_before_1_13_or_in_a_wake():
    p, interest = trial(), interest_proposal((talk(),), 0.0, 1.0)
    args = (p, DecisionState(), RelationshipDynamics(), Perception(affiliation=0.5), (talk(),))
    with pytest.raises(ValueError):
        decide(*args, character_seed=0, relationship_id="u", turn_id="t", proposals=(interest,),
               policy_version=EARLIER)
    with pytest.raises(ValueError):
        decide(p, DecisionState(), RelationshipDynamics(), Perception(), (), character_seed=0,
               relationship_id="u", turn_id="t", proposals=(interest,), scope="self")
    with pytest.raises(ValueError):
        SelfProposal("x", "pursue", "c", "r", ("self:interests:x",), 0.5, follows_up=("c0",))
    with pytest.raises(ValueError):
        SelfProposal("x", TAKE_INTEREST, "c", "r", (PERSON_UNKNOWN,), 0.5, fits=("c0",))


def test_records_of_earlier_versions_carry_none_of_the_new_fields_and_1_13_records_replay():
    p, component = trial(), talk()
    state = DecisionState(acquaintance=(("earlier_conversations", 2.0), ("days_known", 3.5), ("own_unanswered", 1.0)))
    own = subject(fits=("c0",))
    old = decide(p, state, RelationshipDynamics(), Perception(affiliation=0.4), (component,), character_seed=0,
                 relationship_id="u", turn_id="t", proposals=(own,), policy_version=EARLIER).to_dict()
    assert "acquaintance" not in old["state"]
    assert all(key not in item for item in old["proposals"] for key in ("fits", "follows_up", "familiarity"))
    assert "changing_the_subject" not in json.dumps(old["intention_contributions"])

    interest = interest_proposal((component,), 0.2, 1.0)
    new = decide(p, state, RelationshipDynamics(), Perception(affiliation=0.4), (component,), character_seed=0,
                 relationship_id="u", turn_id="t", proposals=(own, interest)).to_dict()
    assert dict(map(tuple, new["state"]["acquaintance"])) == dict(state.acquaintance)
    stored = {item["id"]: item for item in new["proposals"]}
    assert stored[own.id]["fits"] == ["c0"]
    assert stored[interest.id]["follows_up"] == ["c0"] and stored[interest.id]["familiarity"] == 0.2
    assert decide_from_record(new).to_dict() == new


# ---------------------------------------------------------------------------
# Fit and the price of a subject of its own
# ---------------------------------------------------------------------------


def test_a_subject_fits_by_the_records_the_reading_names_or_a_topic_either_way():
    named = talk(evidence_refs=("self:interests:night_walks",))
    valued = replace(talk(), id="c1", value_effects=(("self:interests:night_walks", 0.3),))
    plain_part = replace(talk(), id="c2")
    refs = ("self:interests:night_walks",)
    assert subject_parts(refs, (named, valued, plain_part)) == ("c0", "c1")
    # A topic that holds the key, or a key that holds the topic, fits; another topic does not.
    walks = talk("I love night walks too", user_value=0.6)
    assert subject_parts(refs, (walks,), topics=("love night walks",)) == ("c0",)
    assert subject_parts(refs, (walks,), topics=("walks",)) == ("c0",)
    assert subject_parts(refs, (walks,), topics=("too",)) == ()
    # A pursuit taken up in this conversation stands for the same record.
    assert subject_parts(("goal:conversation:self:interests:night_walks",), (named,)) == ("c0",)


def test_care_and_curiosity_come_from_whatever_the_character_holds():
    p = trial()
    assert p.value("kindness") == 0.0 and p.curiosity == 0.0
    assert care(p) == pytest.approx(0.85) and curiosity(p) == pytest.approx(0.8)   # attachment, drive
    nothing = replace(Personality(), values=(), curiosity=0.0)
    assert care(nothing) == 0.0 and curiosity(nothing) == 0.0


def test_changing_the_subject_has_a_price_a_subject_that_fits_does_not():
    p, component, warm = trial(), talk(), Perception(affiliation=0.6)
    priced = dict(subject_price(subject(), p, warm, (component,), closing=0.0))
    fitting = dict(subject_price(subject(fits=("c0",)), p, warm, (component,), closing=0.0))
    assert priced["changing_the_subject"] < 0.0 and fitting["changing_the_subject"] == 0.0
    # Warmth opens the floor only for a subject that fits.
    cold = dict(subject_price(subject(fits=("c0",)), p, Perception(), (component,), closing=0.0))
    assert fitting["taking_the_floor"] > cold["taking_the_floor"]
    assert dict(subject_price(subject(), p, Perception(), (component,), 0.0))["taking_the_floor"] == pytest.approx(
        priced["taking_the_floor"])
    # Less when the talk has run dry; less for an assertive, curious character; more with care.
    dry = dict(subject_price(subject(), p, warm, (component,), closing=1.0))
    assert priced["changing_the_subject"] < dry["changing_the_subject"] < 0.0
    gentle = replace(p, assertiveness=0.2)
    assert dict(subject_price(subject(), gentle, warm, (component,), 0.0))["changing_the_subject"] < priced[
        "changing_the_subject"]
    # Nothing asked of it: no change to pay for.
    assert dict(subject_price(subject(), p, warm, (), 0.0))["changing_the_subject"] == 0.0


def test_a_pursuit_of_this_conversation_is_raised_through_its_subject_not_twice():
    born = talk_sim.soul_file_self(ROOT / SOUL)[1]
    context = {"goals": [{"id": "conversation:self:interests:night walks", "status": "active",
                          "description": "Night walks"}]}
    before = conversation_proposals(born, context, (talk(),), 1.0)
    now = conversation_proposals(born, context, (talk(),), 1.0, talk=True)
    goal = "goal:conversation:self:interests:night walks"
    assert any(goal in item.evidence_refs and item.id.startswith("self:pursue:goal:") for item in before)
    assert not any(item.id.startswith("self:pursue:goal:") for item in now)
    walks, = (item for item in now if item.id == "self:pursue:self:interests:night walks")
    assert goal in walks.evidence_refs


# ---------------------------------------------------------------------------
# Interest in the person
# ---------------------------------------------------------------------------


def test_interest_is_worth_what_is_still_unknown_of_the_person():
    assert familiarity(0) == 0.0 and familiarity(3) == pytest.approx(1 - 2.718281828 ** -1, abs=1e-6)
    assert familiarity(0, attitude=-0.4) == pytest.approx(0.4) and familiarity(12) > familiarity(3)
    stranger = interest_proposal((talk(),), 0.0, 1.0)
    known = interest_proposal((talk(),), familiarity(12, 0.35), 1.0)
    asked = interest_proposal((talk(),), 0.0, 1.0, asked=1)
    assert stranger.kind == TAKE_INTEREST and stranger.follows_up == ("c0",)
    assert stranger.character_value == 1.0 > asked.character_value == ASKED_BEFORE > known.character_value
    # Too tired to ask: before willingness-1.14 only.
    assert interest_proposal((talk(),), 0.0, 0.05, policy_version="willingness-1.13") is None
    assert interest_proposal((talk(),), 0.0, 0.05) == stranger
    assert interest_proposal((talk(kind="task"),), 0.0, 1.0) is None             # nothing of theirs to follow up


def test_interest_is_not_a_subject_of_its_own_on_the_study_page():
    chosen = {"scope": "user", "components": [], "selected_intention": {"kind": TAKE_INTEREST}}
    assert _flags(chosen) == (False, False)
    assert _flags({**chosen, "selected_intention": {"kind": "pursue"}})[1] is True


# ---------------------------------------------------------------------------
# Acquaintance and own messages
# ---------------------------------------------------------------------------


def test_conversations_are_counted_per_conversation_never_per_turn():
    memory = RelationshipMemory(":memory:")
    for at in (10.0, 11.0, 12.0):
        memory.note_conversation("alice", "first", at)
    memory.note_conversation("alice", "second", 100.0)
    assert memory.acquaintance("alice", "second") == (1, 10.0)
    assert memory.acquaintance("bob", "x") == (0, None)
    assert NullRelationshipMemory().acquaintance("alice", "x") == (0, None)


def test_a_turn_knows_how_well_it_knows_the_person_and_can_take_an_interest(tmp_path):
    pipe = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."]),
                             runtime_config=RuntimeConfig(data_dir=str(tmp_path / "d")))
    try:
        first = pipe.process("hello there", user_id="alice").debug.turn_decision
        facts = dict(first.state.acquaintance)
        assert facts["earlier_conversations"] == 0.0 and facts["own_unanswered"] == 0.0
        assert any(item.kind == TAKE_INTEREST for item in first.proposals)
        pipe._episode_id = "a later conversation"
        later = pipe.process("hello again", user_id="alice").debug.turn_decision
        assert dict(later.state.acquaintance)["earlier_conversations"] == 1.0
        stored = later.to_dict()
        assert decide_from_record(stored).to_dict() == stored
    finally:
        pipe.close()


def own_history():
    return [{"role": "assistant", "content": "Tell me straight.", OWN_MESSAGE: True, UNANSWERED: True}]


def test_every_prompt_that_reads_the_conversation_gets_the_marks_research_none():
    history = own_history()
    marked = {"speaker": "character", "text": "Tell me straight.", OWN_MESSAGE: True, UNANSWERED: True}
    assert json.loads(_reader_input("ok", history, ""))["recent_context"] == [marked]
    assert review_evidence(user_message="ok", recent_context=history)["recent_context"] == [marked]
    assert review_evidence(user_message="ok", recent_context=history, research=True)["recent_context"] == [
        {"speaker": "character", "text": "Tell me straight."}]
    assert '"own_message"' in _PROMPT_HEAD and "own_message" not in _PROMPT_HEAD_RESEARCH
    assert "take_interest" in _PROMPT_HEAD and "take_interest" not in _PROMPT_HEAD_RESEARCH
    decision = decide(trial(), DecisionState(), RelationshipDynamics(), Perception(), (talk(),),
                      character_seed=0, relationship_id="u", turn_id="t")
    assert thought_evidence(decision=decision, message="ok", recent_context=history)["moment"][
        "recent_context"] == [marked]

    class Backend:
        calls: list[str] = []

        def generate(self, _system, user, **_options):
            Backend.calls.append(user)
            return "Fine."

    ResponseGenerator(Backend()).generate(PipelineContext(), "ok", history)
    assert '"own_message": true, "unanswered": true' in Backend.calls[-1]
    ResponseGenerator(Backend()).generate(replace(PipelineContext(), research_mode=True), "ok", history)
    assert "own_message" not in Backend.calls[-1]


def test_own_message_marks_survive_a_restart_in_either_order_and_stay_off_the_history(tmp_path):
    cfg = RuntimeConfig(data_dir=str(tmp_path / "d"))
    pipe = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."]), runtime_config=cfg)
    try:
        pipe._append_conversation_history(*own_history())
        saved = json.loads(json.dumps(pipe.export_session_state()))
        transcript = pipe.export_conversation_history()
        assert transcript == [{"role": "assistant", "content": "Tell me straight."}]
        assert saved["history_own_message_indices"] == [0] and saved["history_unanswered_indices"] == [0]
    finally:
        pipe.close()
    for order in ("state first", "history first"):
        again = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."]), runtime_config=cfg)
        try:
            if order == "state first":
                again.restore_session_state(saved)
                again.restore_conversation_history(transcript)
            else:
                again.restore_conversation_history(transcript)
                again.restore_session_state(saved)
            assert again._conversation_history[0].get(OWN_MESSAGE) is True, order
            assert again._conversation_history[0].get(UNANSWERED) is True, order
            again.process("you wanted it straight?", user_id="alice")
            # The person wrote: it stays its own message, no longer unanswered.
            assert again._conversation_history[0].get(OWN_MESSAGE) is True
            assert UNANSWERED not in again._conversation_history[0]
            assert again.export_conversation_history()[0] == {"role": "assistant", "content": "Tell me straight."}
        finally:
            again.close()


# ---------------------------------------------------------------------------
# Life after setup
# ---------------------------------------------------------------------------


def test_its_life_starts_only_once_setup_is_finished_or_it_has_lived(tmp_path, monkeypatch):
    from interface import api

    started = []

    class Manager:
        def start_background(self):
            started.append(True)

    monkeypatch.setattr(api, "get_session_manager", lambda: Manager())
    born = RuntimeConfig(data_dir=str(tmp_path / "born"))
    (tmp_path / "born" / "shared").mkdir(parents=True)          # born during setup, never lived
    assert not api.life_may_start(born)
    api.start_background_work(born)
    assert started == []
    (tmp_path / "born" / "admin_state.json").write_text(json.dumps({"setup_completed": True}), encoding="utf-8")
    assert api.life_may_start(born)
    api.start_background_work(born)
    assert started == [True]


def test_saving_the_end_of_setup_starts_its_life_without_a_restart(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from config import loader as config_loader
    from interface import api
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    config = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN)
    path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(path))
    monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(path))
    config_loader.reset_config()
    seen = []
    monkeypatch.setattr(api, "start_background_work", lambda cfg: seen.append(api.life_may_start(cfg)))
    response = TestClient(api.app, headers=owner_headers()).post("/admin/config", json={"setup_completed": True})
    assert response.status_code == 200, response.text
    assert seen == [True]                       # setup was recorded before its life was started


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


def test_interest_fades_in_its_conversation_and_starts_again_in_the_next(tmp_path):
    cfg = RuntimeConfig(data_dir=str(tmp_path / "d"))
    pipe = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."] * 8), runtime_config=cfg)

    def offered(on, message):
        decision = on.process(message, user_id="alice").debug.turn_decision
        interest, = (item for item in decision.proposals if item.kind == TAKE_INTEREST)
        return decision, interest

    try:
        first, fresh = offered(pipe, "hello there")
        assert first.selected_intention.kind == TAKE_INTEREST and fresh.character_value == 1.0
        _, again = offered(pipe, "how are you")
        assert again.character_value == pytest.approx(ASKED_BEFORE)        # taken once in this conversation
        assert (fresh.interest_left, again.interest_left) == (1.0, ASKED_BEFORE)
        mid_conversation = json.loads(json.dumps(pipe.export_session_state()))
        pipe.end_session("alice")
        _, next_time = offered(pipe, "back again")
        # Only what it has come to know of them (one earlier conversation) makes it worth less.
        assert next_time.familiarity == pytest.approx(familiarity(1), abs=1e-4)
        assert next_time.character_value == pytest.approx(1 - familiarity(1), abs=1e-4) and next_time.interest_left == 1.0
    finally:
        pipe.close()
    resumed = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."] * 4), runtime_config=cfg)
    try:
        resumed.restore_session_state(mid_conversation)      # the same conversation, after a restart
        _, kept = offered(resumed, "still here")
        assert kept.character_value < 1 - kept.familiarity and kept.interest_left < 1
    finally:
        resumed.close()


def test_a_goal_fits_when_the_reading_names_it_by_any_of_its_names():
    born = talk_sim.soul_file_self(ROOT / SOUL)[1]
    goal = "goal:conversation:self:interests:night walks"
    context = {"goals": [{"id": "conversation:self:interests:night walks", "status": "active",
                          "description": "Night walks"},
                         {"id": "plan:p1", "status": "active", "description": "Mend the fence"}]}
    named = talk(evidence_refs=(goal,))
    proposals = {item.id: item for item in conversation_proposals(born, context, (named,), 1.0, talk=True)}
    walks = proposals["self:pursue:self:interests:night walks"]
    assert goal in walks.evidence_refs and walks.fits == ("c0",)
    # Answering the subject it raised is no change of subject.
    priced = dict(subject_price(walks, trial(), Perception(affiliation=0.4), (named,), closing=0.0))
    assert priced["changing_the_subject"] == 0.0
    # Any other goal is a subject by itself, named by its reference or by its bare id.
    for name in ("goal:plan:p1", "plan:p1"):
        plan = conversation_proposals(born, context, (talk(evidence_refs=(name,)),), 1.0, talk=True)
        assert {item.id: item for item in plan}["self:pursue:goal:plan:p1"].fits == ("c0",), name
    assert subject_parts(("goal:plan:p1",), (talk(evidence_refs=("goal:plan:p2",)),)) == ()
    assert subject_parts(("goal:plan:p1",), (talk("p1"),), topics=("p1",)) == ()    # an id names no topic
    assert subject_parts(("self:interests:night walks",), (talk(evidence_refs=("conversation:self:interests:night walks",)),)) == ("c0",)


def known_before(tmp_path, *, days: float, turns: int, now: float = 1_000_000_000.0) -> tuple[RelationshipMemory, float]:
    from core.profiles.base import ProfileStore
    from core.profiles.person import PersonProfileManager

    path = str(tmp_path / f"person-{days}-{turns}.db")
    PersonProfileManager(ProfileStore(db_path=path), db_path=path).get_or_create("alice")
    memory = RelationshipMemory(path)
    memory._conn.execute("UPDATE person_profiles SET created_at = ?, interaction_count = ? WHERE person_id = ?",
                         (now - days * 86400.0, turns, "alice"))
    memory._conn.commit()
    return memory, now


def test_people_known_before_conversations_were_counted_are_not_strangers(tmp_path):
    # Months of talk before Round H4: one conversation for each turn, at most one a day it knew them.
    memory, now = known_before(tmp_path, days=90, turns=400)
    assert memory.acquaintance("alice", "today", at=now) == (91, now - 90 * 86400.0)
    assert familiarity(91) > 0.99
    # Few turns over a long time count as few conversations; many turns on the day they met as one.
    assert known_before(tmp_path, days=90, turns=3)[0].acquaintance("alice", "x", at=now)[0] == 3
    assert known_before(tmp_path, days=0.2, turns=30)[0].acquaintance("alice", "x", at=now)[0] == 1
    # The turns of recorded conversations are not counted twice, and the days end where recording began.
    memory, now = known_before(tmp_path, days=10, turns=6)
    memory.note_conversation("alice", "recorded", now - 2 * 86400.0)
    memory.note_conversation("alice", "recorded", now - 2 * 86400.0 + 60)       # its second turn
    assert memory.acquaintance("alice", "today", at=now)[0] == 1 + 4             # 6 - 2 turns, within 9 days
    # Someone met after conversations were counted has nothing before them.
    met_now, now = known_before(tmp_path, days=0, turns=2)
    met_now.note_conversation("alice", "first", now)
    met_now.note_conversation("alice", "first", now + 1)
    assert met_now.acquaintance("alice", "second", at=now + 2)[0] == 1


def test_a_person_known_for_months_is_not_asked_after_like_a_stranger(tmp_path):
    # As the app runs it: the person's profile and relationship memory share one database.
    pipe = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."]), db_path=str(tmp_path / "alice.db"),
                             runtime_config=RuntimeConfig(data_dir=str(tmp_path / "d")))
    try:
        pipe.person_profiles.get_or_create("alice")
        connection = pipe.person_profiles._conn
        connection.execute("UPDATE person_profiles SET created_at = created_at - ?, interaction_count = 200"
                           " WHERE person_id = 'alice'", (120 * 86400.0,))
        connection.commit()
        decision = pipe.process("hello", user_id="alice").debug.turn_decision
        facts = dict(decision.state.acquaintance)
        assert facts["earlier_conversations"] == 121.0 and facts["days_known"] >= 120.0
        interest, = (item for item in decision.proposals if item.kind == TAKE_INTEREST)
        assert interest.character_value < 0.01
    finally:
        pipe.close()


def test_its_unanswered_messages_are_counted_as_the_person_writes(tmp_path):
    pipe = CognitivePipeline(ReadingBackend(plain, drafts=["Fine."]),
                             runtime_config=RuntimeConfig(data_dir=str(tmp_path / "d")))
    try:
        pipe._own_unanswered = 2          # two messages of its own the person has not answered
        decision = pipe.process("sorry, I was away", user_id="alice").debug.turn_decision
        assert dict(decision.state.acquaintance)["own_unanswered"] == 2.0
        assert pipe._own_unanswered == 0                 # now they are answered
        assert decide_from_record(decision.to_dict()).to_dict() == decision.to_dict()
    finally:
        pipe.close()


@pytest.mark.parametrize("finished", [False, True])
def test_the_console_runtime_starts_its_life_only_once_setup_is_finished(tmp_path, monkeypatch, finished):
    import asyncio

    from runtime.app import OpenRookApp

    started = []
    data = tmp_path / "born"
    (data / "shared").mkdir(parents=True)                       # born during setup, never lived
    if finished:
        (data / "admin_state.json").write_text(json.dumps({"setup_completed": True}), encoding="utf-8")
    app = OpenRookApp.__new__(OpenRookApp)
    app.config = RuntimeConfig(data_dir=str(data), console_enabled=False, telegram_token="", proactive_enabled=False)
    app.session_manager = type("Manager", (), {"_life": object(),
                                               "start_background": lambda self: started.append(True)})()
    app._console, app._telegram, app._debug_server = None, None, None

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(app, "_start_debug_server", nothing, raising=False)
    monkeypatch.setattr(app, "shutdown", nothing, raising=False)

    async def run():
        app._shutdown_event = asyncio.Event()
        app._shutdown_event.set()
        await app.run()

    asyncio.run(run())
    assert started == ([True] if finished else [])


# ---------------------------------------------------------------------------
# The simulation, pinned to the round document
# ---------------------------------------------------------------------------


THE_ROUNDS = {"souls": (str(ROOT / SOUL),), "policy": TALK_POLICY_VERSION}   # what the document was made with


@pytest.fixture(scope="module")
def simulated():
    return talk_sim.simulate(**THE_ROUNDS), talk_sim.earlier(**THE_ROUNDS)


def test_the_round_document_holds_the_table_the_simulation_prints(simulated):
    doc = (ROOT / "docs/development/round-h4-talk.md").read_text(encoding="utf-8")
    assert talk_sim.table(*simulated, TALK_POLICY_VERSION) in doc


def test_the_round_document_says_how_often_interest_comes_again_as_the_simulation_finds():
    low, high = talk_sim.repeated(**THE_ROUNDS)
    first = talk_sim.repeated(**THE_ROUNDS, asked=0)
    assert 0.0 < low < high < first[0] <= first[1]       # it fades, and following up what they said does not
    doc = " ".join((ROOT / "docs/development/round-h4-talk.md").read_text(encoding="utf-8").split())
    assert f"six times in a conversation, it still does so in {talk_sim._percent(low)} to {talk_sim._percent(high)}" in doc


def test_the_simulation_meets_the_rounds_acceptance(simulated):
    rows, earlier = simulated
    row = {(r["character"], r["known"], r["scene"]): r for r in rows}
    then = {(r["character"], r["scene"]): r for r in earlier}
    names = sorted({r["character"] for r in rows})
    assert len(names) == 5
    for name in names:
        for scene in ("tells about their day", "asks it a question"):
            for known in ("unknown", "known for weeks"):
                assert row[name, known, scene]["off topic"] <= 0.10
        asked = "asks about its subject"
        assert row[name, "unknown", asked]["on topic"] > then[name, asked]["on topic"]
        greeting = row[name, "unknown", "first greeting"]
        assert greeting["interest"] == max(greeting[c] for c in talk_sim.CHOICES)
        assert row[name, "known for weeks", "first greeting"]["interest"] < greeting["interest"] - 0.2
    dry = row["trial", "unknown", "talk has run dry"]
    assert dry["off topic"] + dry["on topic"] >= 0.30
