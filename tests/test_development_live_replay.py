"""What the live check of Phase 4 showed, replayed offline.

A newborn packaged character talked about beekeeping with a person in two sittings, on a real
model. Digestion ran and answered with ids, yet nothing new was recorded: one authored interest
moved by 0.078. ``tests/fixtures/phase4_live_digests.json`` holds that dialogue and what each digest
proposed (see its ``about``). These tests put those same answers through the real digestion input
and the real store, and show what the runtime of that day did with them and what it does now.

No model is called. A second test gives the answer a digest following today's protocol could give
for the same dialogue; whether a real model gives it is for the live check to say.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from config.loader import configuration_scope, load_config
from core.self_intent import conversation_proposals
from pipeline import CognitivePipeline
from runtime import developing_self as lanes
from runtime.config import RuntimeConfig
from runtime.developing_self import birth_state, record_id
from runtime.life_history import LifeHistoryStore
from tests.support import digests

LIVE = json.loads((Path(__file__).parent / "fixtures/phase4_live_digests.json").read_text(encoding="utf-8"))
PERSON = "live"


class Replay:
    """Answers the real digestion prompt with a fixed list of self-updates, and keeps what it was asked."""

    def __init__(self, summary, confidence, updates):
        self.answer = json.dumps({"summary": summary, "confidence": confidence, "self_updates": updates})
        self.asked = []

    def generate(self, system_prompt, user_message):
        self.asked.append((system_prompt, user_message))
        return self.answer


@pytest.fixture
def store(tmp_path):
    configuration = load_config()        # the packaged default, as in the live check
    with configuration_scope(configuration), LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path))) as opened:
        opened.character = configuration.soul.name
        yield opened


def digest(store, index, episode, updates):
    """One episode as the pipeline hands it to Life History, with the given digest answer."""
    turns = [{"user": turn["user"], "expression": turn["reply"], "delivery_outcome": "delivered", "turn_id": str(n)}
             for n, turn in enumerate(episode["turns"])]
    backend = Replay(episode["summary"], episode["digest_confidence"], updates)
    result = store.ingest_external_text(
        title=f"Interaction episode with {PERSON}", text=json.dumps(CognitivePipeline._episode_material(turns), ensure_ascii=False),
        source_type="conversation_learning_text", source_ref=f"session:{PERSON}",
        participants=[store.character, PERSON], llm_client=backend,
        metadata={"input_mode": "autobiographical", "development_only": True,
                  "occurrence_id": f"autobiography:live-{index}", "sitting": f"session:live-{episode['sitting']}"})
    return result["development"], backend


def test_the_fixture_is_the_live_run_one_accepted_change_and_nothing_new():
    recorded = [item["recorded"] for episode in LIVE["episodes"] for item in episode["self_updates"]]
    assert Counter(item["status"] for item in recorded) == {
        "rejected": 14, "accepted": 1, "waiting_for_a_second_experience": 1}
    assert Counter(item["reason"] for item in recorded if item["status"] == "rejected") == {
        "evidence_not_in_material": 8, "no_change_stated": 5, "key_in_use": 1}
    assert [item for item in recorded if item["status"] == "accepted"] == [
        {"status": "accepted", "reason": None, "kind": "strengthened", "size": 0.077578}]
    # Every proposal was about a record it was born with; the one "new" used an existing record's name.
    born = birth_state(load_config().soul)
    for episode in LIVE["episodes"]:
        for item in episode["self_updates"]:
            proposal = item["proposal"]
            assert proposal["key"] in born[proposal["domain"]]
    # The model's own proposal, verbatim, named the direction in a field called "signed", not "delta".
    verbatim = [item["proposal"] for episode in LIVE["episodes"] for item in episode["self_updates"] if item["verbatim"]]
    assert [("delta" in proposal, "signed" in proposal) for proposal in verbatim] == [(True, False), (False, True)]
    assert LIVE["episodes"][2]["at"] == "session_end" and LIVE["episodes"][2]["self_updates"] == []


def test_the_same_answers_today_and_what_still_does_not_come_of_them(store):
    born = store.effective_self()
    outcomes = []
    for index, episode in enumerate(LIVE["episodes"]):
        development, backend = digest(store, index, episode, [item["proposal"] for item in episode["self_updates"]])
        assert development["status"] == "digested"
        outcomes.append(development["steps"])
        system, user = backend.asked[0]
        # The ids the live model answered with are the ids this input shows.
        shown = {entry["id"] for entry in digests.shown_records(user)}
        assert {item["proposal"]["record"] for item in episode["self_updates"]} <= shown | {"new"}
        assert f'People present (ids for attitudes): ["{store.character}", "{PERSON}"]' in user
    flat = [step for steps in outcomes for step in steps]
    by_reason = Counter(step.get("reason") for step in flat if step["status"] == "rejected")

    # 1. "new" under the exact name of a record names that record: it is no longer thrown away.
    named = outcomes[0][1]
    assert (named["record"], named["matched"], named["matched_by"]) == (
        "new", record_id("interests", "the history of everyday tools"), "key")
    assert (named["status"], named["kind"]) == ("accepted", "strengthened")
    assert "key_in_use" not in by_reason

    # 2. What the character said in reply to the person now grounds a view, taste or manner of its own.
    own = [step for step in flat if step.get("quoted") == "its_own_reply"]
    assert {(step["domain"], step["key"]) for step in own if step["status"] == "accepted"} == {
        ("opinions", "open disagreement"), ("preferences", "careful reasoning"), ("style", "voice"),
        ("opinions", "admitting ignorance")}
    assert all(step["lane"] == "fast" for step in own)
    # A trait is not shown by its own words: that quote still does not count for the slow lane.
    slow_quotes = [step for step in outcomes[4] if step["domain"] == "traits"]
    assert [step["reason"] for step in slow_quotes] == ["evidence_not_in_material"] * 2

    # 3. The slow-lane items are still not usable, and the record now says why: the digest gave the
    #    direction in a field called "signed". The protocol the model reads no longer invites that.
    unstated = [step for step in flat if step.get("reason") == "no_change_stated"]
    assert len(unstated) == 5 and all("signed" in step["given"] and "delta" not in step["given"] for step in unstated)
    system = backend.asked[0][0]
    assert "signed delta" not in system and "delta is a number" in system and "named exactly so" in system

    # 4. One sitting still counts once: the second batch of a sitting adds nothing to the same record.
    again = [step for step in outcomes[4] if step["key"] == "the history of everyday tools"]
    assert [step["reason"] for step in again] == ["sitting_already_counted"]

    # What these answers could not do, then or now: they propose nothing new. The character has no
    # record of bees, of the view it argued, or of the person. That part is the digest's answer.
    state = store.effective_self()
    for domain in ("opinions", "interests", "preferences", "style"):
        assert set(state[domain]) == set(born[domain]), domain
    assert state["attitudes"] == {} and state["values"] == born["values"] and state["traits"] == born["traits"]
    assert sum(step["status"] == "accepted" for step in flat) == 7      # it was 1


def test_an_answer_under_todays_protocol_records_what_the_conversation_showed(store):
    born = store.effective_self()
    turns = [turn for episode in LIVE["episodes"] for turn in episode["turns"]]
    asked_view, wants_to_know = turns[2], turns[4]
    assert asked_view["user"].endswith("What do you think?") and wants_to_know["user"].startswith("What would you want to know")
    common = {"record": "new", "delta": 1, "confidence": 0.7, "evidence_kind": "interaction"}
    said = {
        # The view it argued, in its own delivered words, in reply to the person's question.
        "view": {**common, "domain": "opinions", "key": "beginner beekeeping advice",
                 "proposition": "Beginner advice is generic because of how it is taught, not because it is wrong.",
                 "reason": "Asked what it thinks, it argued this against the person's claim.",
                 "evidence": "The advice isn't wrong because it's generic"},
        # The subject it took up and the question it said it wants answered.
        "bees": {**common, "domain": "interests", "key": "bees",
                 "questions": ["What do the returning foragers know that an observer at the entrance does not?"],
                 "reason": "Asked what it would want to know about bees, it named a question of its own.",
                 "evidence": "I want to know what the returning foragers know that I don't."},
        # How it came to regard the person, from what the person told it.
        "person": {**common, "domain": "attitudes", "key": PERSON, "leaning": 1,
                   "description": "Someone who watches closely before acting.",
                   "reason": "The person described learning from watching the hive entrance.",
                   "evidence": "watching the hive entrance for ten minutes tells me more than opening the box"},
        # A value does not move on one conversation.
        "value": {**common, "record": record_id("values", "kindness"), "domain": "values", "key": "kindness", "delta": 0.5,
                  "reason": "It was sorry about the lost colony.", "evidence": "Last winter I lost one colony to varroa mites"},
    }
    plan = {0: ["value"], 1: ["view", "person"], 2: ["bees"]}
    steps = {}
    for index, episode in enumerate(LIVE["episodes"][:3]):
        development, _ = digest(store, index, episode, [said[name] for name in plan[index]])
        steps.update(zip(plan[index], development["steps"]))
    assert {name: (step["status"], step.get("kind"), step.get("quoted")) for name, step in steps.items()} == {
        "value": ("waiting_for_a_second_experience", None, "what_was_said_to_it"),
        "view": ("accepted", "created", "its_own_reply"),
        "person": ("accepted", "created", "what_was_said_to_it"),
        "bees": ("accepted", "created", "its_own_reply"),
    }
    state = store.effective_self()
    assert state["opinions"]["beginner beekeeping advice"]["confidence"] == pytest.approx(lanes.FAST_FIRST * 0.7 * 0.55)
    assert state["interests"]["bees"]["questions"] == ["What do the returning foragers know that an observer at the entrance does not?"]
    assert state["attitudes"][PERSON]["weight"] > 0
    assert state["values"] == born["values"] and state["traits"] == born["traits"] and state["drives"] == born["drives"]
    # The new interest and view are things it can raise on a later turn, at their low confidence.
    proposals = {p.id: p for p in conversation_proposals(state, {}, (), 1.0)}
    bees, view = proposals["self:pursue:self:interests:bees"], proposals["self:share:self:opinions:beginner beekeeping advice"]
    assert "returning foragers" in bees.content and 0 < bees.character_value < 0.15 and 0 < view.character_value < 0.15
    # A second sitting that comes back to it strengthens it; the same sitting saying it again does not.
    again = {**said["bees"], "record": record_id("interests", "bees"), "evidence": "I caught the swarm with a cardboard box and a bedsheet."}
    development, _ = digest(store, 3, LIVE["episodes"][3], [again])
    assert (development["steps"][0]["kind"], development["steps"][0]["matched"]) == ("strengthened", record_id("interests", "bees"))
    assert store.effective_self()["interests"]["bees"]["weight"] > state["interests"]["bees"]["weight"]


def test_what_it_says_with_nothing_said_to_it_is_not_evidence(store):
    """Its reply to a person is tied to what the person said. Words of its own with nothing before them are a self-claim."""
    episode = {"sitting": 9, "summary": "It spoke first.", "digest_confidence": 0.9,
               "turns": [{"user": "", "reply": "I have always been fascinated by bees and their dances."},
                         {"user": "Tell me more about that then.", "reply": "The waggle dance encodes distance and direction."}]}
    claim = {"record": "new", "delta": 1, "confidence": 0.9, "evidence_kind": "interaction", "domain": "interests",
             "key": "bees", "questions": ["How do bees dance?"], "reason": "It said so.",
             "evidence": "I have always been fascinated by bees"}
    development, _ = digest(store, 0, episode, [claim])
    assert development["steps"][0]["reason"] == "evidence_not_in_material"
    development, _ = digest(store, 1, episode, [{**claim, "evidence": "The waggle dance encodes distance and direction."}])
    assert (development["steps"][0]["kind"], development["steps"][0]["quoted"]) == ("created", "its_own_reply")
    # Its own current description is never a source, whatever the digest quotes from it.
    identity = store.effective_self()["identity"]
    development, _ = digest(store, 2, {**episode, "sitting": 10}, [{**claim, "key": "itself", "evidence": identity}])
    assert development["steps"][0]["reason"] == "evidence_not_in_material"
