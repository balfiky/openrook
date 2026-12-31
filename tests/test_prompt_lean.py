"""What ordinary prompts are given of the self and its changes (docs/development/round-h4-speed.md).

Covers the evolution rows a query and a question about itself bring up, what they say of a record that
was given up, the developing self that the reader and the writer are both given, what the reviewer is
given of a record kept from the writer, the tokens each model call is recorded with, and changes stored
in their own script. Research mode keeps its rows, prompts and records as they were.
"""

from __future__ import annotations

import copy
import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from config.loader import OpenRookConfig, SoulConfig, configuration_scope
from core.appraisal import reader_context, self_for_prompt
from core.character_vector import change_for_prompt
from core.dual_process.generator import _build_soul_section
from core.inference import inference_turn, model_call, response_facts, token_usage
from core.lie_memory import _validate_truth
from core.types import PipelineContext
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.life_history import LifeHistoryStore
from runtime.sessions.manager import SessionManager
from tests.support.digests import ScriptedDigest
from tests.support.readings import (
    ReadingBackend, conversation, disclosure_links, is_reading_prompt, is_review_prompt, reading)

SOUL = SoulConfig(name="Mira", identity="A cartographer.", voice="Brief and dry.",
                  initial_traits={"curious": 0.45678, "calm": 0.6},
                  dispositions={"patience": 0.51234, "pride": 0.4}, core_values={"autonomy": 0.4},
                  drives={"curiosity": 0.4}, growth_policy="Change slowly and for a reason.")
KEEPER = "The keeper said the northern sea is warmer than it was ten years ago."
SILT = "The old harbour has been silting up since the war."
WINTER = "Last winter the harbour froze over, which nobody had seen before."
ABOUT_ITSELF = "How have you changed lately?"


@pytest.fixture(autouse=True)
def _soul():
    with configuration_scope(OpenRookConfig(soul=SOUL)):
        yield


def opinion(key, proposition, evidence, **fields):
    return {"domain": "opinions", "key": key, "proposition": proposition, "delta": 0.9, "confidence": 0.87654,
            "reason": "Somebody who had watched it said so.", "evidence_kind": "experience", "evidence": evidence, **fields}


def learn(store, text, *updates, participants=()):
    """One document, read by a scripted model that takes ``updates`` from it."""
    return store.ingest_pasted_text(title="Notes", text=text, participants=list(participants),
                                    llm_client=ScriptedDigest(list(updates)))


def row(**fields):
    return {"id": 4, "timestamp": 1798700000.123, "experience_id": 9, "domain": "opinions", "subject": "sea",
            "before_state": "null", "after_state": '{"proposition": "The sea is warming."}',
            "reason": "A keeper said so.", "confidence": 0.87654, "emotional_valence": 0.2,
            "evidence": "the northern sea is warmer", "batch_id": "life-1",
            "metadata": {"consolidated": True, "evidence_refs": ["experience:9"], "kind": "created", "lane": "fast",
                         "record_id": "opinions-1", "size": 0.34567}, **fields}


# ---------------------------------------------------------------------------
# A change to the self, as a prompt is given it
# ---------------------------------------------------------------------------


def test_a_change_is_given_as_what_changed_why_and_how_far():
    stored = row(note="Kept, since nothing says otherwise.")
    before = copy.deepcopy(stored)
    assert change_for_prompt(**stored) == {
        "id": 4, "domain": "opinions", "subject": "sea", "reason": "A keeper said so.", "confidence": 0.88,
        "kind": "created", "size": 0.35, "note": "Kept, since nothing says otherwise."}
    assert stored == before


@pytest.mark.parametrize("state,given", [
    ("Grounded interest in coastal tides.", True),
    ("{in braces} it reads as words", True),
    ("0.8123", True),
    (0.5, True),
    ("null", True),                              # given up, and nothing tells what it was
    ('"Brief and dry."', True),
    ('{"proposition": "The sea is warming."}', False),
    ("{}", False),
])
def test_the_state_after_a_change_is_given_unless_it_is_a_whole_record(state, given):
    lean = change_for_prompt(**row(after_state=state))
    assert (lean["after_state"] == state) if given else ("after_state" not in lean)


@pytest.mark.parametrize("nothing", ["null", None])
@pytest.mark.parametrize("record,was", [
    ({"proposition": "The sea is warming.", "confidence": 0.1, "reasons": ["A keeper said so."]}, "The sea is warming."),
    ({"description": "Easy to talk to.", "weight": 0.1, "confidence": 0.1}, "Easy to talk to."),
    # A like or a dislike without words is named by its subject: the sign says which it was.
    ({"subject": "flattery", "weight": -0.06789, "context": "", "reasons": []}, -0.07),
])
def test_a_record_that_was_given_up_is_given_as_what_it_was(record, was, nothing):
    stored = row(before_state=json.dumps(record), after_state=nothing, reason="One cold winter.",
                 metadata={"kind": "removed", "size": -0.09876, "record_id": "opinions-1"})
    before = copy.deepcopy(stored)
    assert change_for_prompt(**stored) == {
        "id": 4, "domain": "opinions", "subject": "sea", "reason": "One cold winter.", "confidence": 0.88,
        "was": was, "kind": "removed", "size": -0.1}
    assert stored == before


@pytest.mark.parametrize("before,after,given", [
    # It is still held, or it is no record: the state after it is given as for any change.
    ('{"proposition": "The sea is cold."}', '{"proposition": "The sea is warming."}', {}),
    ('{"proposition": "The sea is cold."}', "It came to think so.", {"after_state": "It came to think so."}),
    ("0.5", "null", {"after_state": "null"}),
    ("The sea is cold.", "null", {"after_state": "null"}),
    ("{}", "null", {"after_state": "null"}),
    ('{"proposition": "", "confidence": 0.1}', None, {}),
])
def test_only_a_record_that_was_given_up_is_given_as_what_it_was(before, after, given):
    lean = change_for_prompt(id=1, before_state=before, after_state=after)
    assert lean == {"id": 1, **given}


def test_a_row_without_a_state_or_usable_metadata_gains_neither():
    assert change_for_prompt(id=1, subject="sea", metadata="n/a") == {"id": 1, "subject": "sea"}
    assert change_for_prompt(id=1, metadata={}) == {"id": 1}


def test_a_drive_change_says_how_much_it_moved():
    moved = row(domain="drive", subject="curiosity", before_state="0.500", after_state="0.499",
                metadata={"delta": -0.001, "influence_weight": 0.4})
    lean = change_for_prompt(**moved)
    assert lean["after_state"] == "0.499" and "influence_weight" not in lean
    assert json.dumps(lean["delta"]) == "0.0"    # and not -0.0
    assert change_for_prompt(**{**moved, "metadata": {"delta": -0.0678}})["delta"] == -0.07


@pytest.mark.parametrize("research", [False, True])
def test_a_query_finds_the_same_changes_in_the_same_order(tmp_path, research):
    with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path), research_mode=research)) as store:
        for subject, words in (("sea", "The northern sea gets warmer."), ("harbour", "Harbours silt up."),
                               ("lamps", "A warmer lamp burns well."), ("ropes", "Old rope holds.")):
            store._insert_evolution_event(
                experience_id=None, domain="opinions", subject=subject, before_state="null",
                after_state=json.dumps({"proposition": words}), reason="It was said.", confidence=0.87654,
                emotional_valence=0.1, evidence="a quoted ground", metadata={"kind": "created", "size": 0.34567},
                batch_id="life-1")
        store._insert_evolution_event(
            experience_id=None, domain="self_trait", subject="warmer", before_state="0.5", after_state="0.53",
            reason="It was kind.", confidence=0.7, emotional_valence=0.0, evidence="", metadata={}, batch_id="life-2")
        store._conn.commit()
        stored = {item["subject"]: item for item in store.list_evolution()}
        found = store.retrieve_relevant("Northern sea, warmer?", limit=4)
    # Three rows share words with the query, one of them only in the record it holds; the rest go by age.
    subjects = ["sea", "warmer", "lamps", "ropes"]
    expected = [stored[subject] if research else change_for_prompt(**stored[subject]) for subject in subjects]
    assert found["recent_evolution"] == expected
    assert found["self_traits"] == [expected[1]]
    assert (("before_state" in found["recent_evolution"][0]), ("after_state" in found["recent_evolution"][0])) == (
        research, research)


# ---------------------------------------------------------------------------
# An ordinary message, and a question about itself
# ---------------------------------------------------------------------------


def run(config, message, read, person="alice"):
    """One turn over the character's stored life, with the providers the running app uses: its result, and
    every call its model was given."""
    backend = ReadingBackend({message: read})
    manager = SessionManager(config, backend_factory=lambda: backend)
    with closing(CognitivePipeline(backend, runtime_config=config,
                                   life_history_provider=manager._life_history_context_provider,
                                   life_history_snapshot_provider=manager._life_history_snapshot_provider)) as pipe:
        return pipe.process(message, person), backend.calls


def turn(config, message, person="alice", **answer):
    """One turn: its result, the background its reader was given and the prompt its writer was given."""
    result, calls = run(config, message, reading(conversation(message), **answer), person)
    observed, = [json.loads(user)["observation_context"] for system, user in calls if is_reading_prompt(system)]
    writer, = [system for system, _ in calls if not is_reading_prompt(system) and not is_review_prompt(system)]
    return result, observed, writer


def learn_of_sea_and_harbour(store):
    learn(store, KEEPER, opinion("sea", "Maps should show how warm the sea is.", "the northern sea is warmer"))
    learn(store, SILT, opinion("harbour", "Harbours need dredging.", "The old harbour has been silting up"))


def give_up_the_sea(store):
    """An opinion taken from one document and given up over the next."""
    learn(store, KEEPER, opinion("sea", "The sea is warming.", "the northern sea is warmer", confidence=0.4))
    learn(store, WINTER, opinion("sea", "The sea is warming.", "the harbour froze over", delta=-0.9, confidence=1.0,
                                 reason="One cold winter."))
    assert "sea" not in store.effective_self()["opinions"]


def test_an_ordinary_message_gives_the_reader_lean_changes(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        learn_of_sea_and_harbour(store)
        stored = store.list_evolution()
    _, observed, writer = turn(config, "Does the harbour need dredging?")
    learned = {"domain": "opinions", "reason": "Somebody who had watched it said so.", "confidence": 0.88,
               "kind": "created", "size": 0.22}
    assert observed["identity"]["recent_evolution"] == [
        {"id": 2, "subject": "harbour", **learned}, {"id": 1, "subject": "sea", **learned}]
    assert "  - opinions/harbour: Somebody who had watched it said so." in writer
    # The store's side of the rows is nowhere in what the reader is given ...
    given = json.dumps(observed, ensure_ascii=False)
    for item in stored:
        for marks in (item["timestamp"], item["batch_id"], item["evidence"], item["metadata"]["record_id"]):
            assert str(marks) not in given
    # ... and what they changed is in the self, once.
    assert observed["current_self"]["opinions"]["harbour"]["proposition"] == "Harbours need dredging."
    assert given.count("Harbours need dredging.") == 1


def test_what_a_given_up_opinion_said_reaches_the_reader_and_the_writer(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        give_up_the_sea(store)
    given_up = {"id": 2, "domain": "opinions", "subject": "sea", "reason": "One cold winter.", "confidence": 1.0,
                "was": "The sea is warming.", "kind": "removed", "size": -0.1}
    lines = "  - opinions/sea: One cold winter.\n    was: The sea is warming.\n"
    _, observed, writer = turn(config, "Do you still hold what you did about the sea?")
    assert given_up in observed["identity"]["recent_evolution"]
    assert lines in writer
    _, _, writer = turn(config, ABOUT_ITSELF, about_self=True)
    assert json.dumps(given_up) in writer        # the identity records ...
    assert lines in writer                       # ... and the Life History section


@pytest.mark.parametrize("about_self", [False, True])
def test_what_a_given_up_attitude_was_is_told_only_to_the_person_it_was_toward(tmp_path, about_self):
    config = RuntimeConfig(data_dir=str(tmp_path))
    toward_bob = {"domain": "attitudes", "key": "bob", "description": "Easy to talk to.", "leaning": 1,
                  "evidence_kind": "interaction"}
    with LifeHistoryStore(config) as store:
        learn(store, "Bob brought me a map he had drawn himself.", {
            **toward_bob, "delta": 0.9, "confidence": 0.4, "reason": "A gift.", "evidence": "a map he had drawn himself"},
            participants=["bob"])
        learn(store, "Bob never came back for the second lesson.", {
            **toward_bob, "delta": -0.9, "confidence": 1.0, "reason": "It was left waiting.",
            "evidence": "never came back for the second lesson"}, participants=["bob"])
        assert store.effective_self()["attitudes"] == {}
    seen = {}
    for person in ("bob", "alice"):
        result, observed, writer = turn(config, ABOUT_ITSELF, person, about_self=about_self)
        seen[person] = result.debug.life_history_context["recent_evolution"]
        for given in (json.dumps(observed), writer):
            assert ("Easy to talk to." in given) == (person == "bob")
    gone, _ = seen["bob"]
    assert (gone["domain"], gone["subject"], gone["kind"], gone["was"]) == ("attitudes", "bob", "removed", "Easy to talk to.")
    # The other person's turn has the same rows, in the same order, without it.
    assert seen["alice"] == [{name: value for name, value in item.items() if name != "was"} for item in seen["bob"]]


def test_a_question_about_itself_gives_the_writer_lean_changes(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        learn_of_sea_and_harbour(store)
        stored = store.list_evolution()
    result, _, writer = turn(config, ABOUT_ITSELF, about_self=True)
    context = result.debug.life_history_context
    lean = [change_for_prompt(**item) for item in stored]
    assert context["recent_evolution"] == context["identity_records"]["evolution_events"] == lean
    assert [item["id"] for item in lean] == [2, 1]
    # Both the identity records and the Life History section have the rows ...
    assert json.dumps(lean, ensure_ascii=False) in writer
    assert "  - opinions/sea: Somebody who had watched it said so." in writer
    # ... and neither has the store's side of them.
    for item in stored:
        assert str(item["timestamp"]) not in writer and item["metadata"]["record_id"] not in writer
    assert not any(f'"{name}"' in writer for name in ("before_state", "after_state", "experience_id", "consolidated"))


def test_a_change_from_an_undigested_experience_is_left_out_before_the_rows_are_lean(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        kept = learn(store, KEEPER, opinion("sea", "The sea is warming.", "the northern sea is warmer"))["experience"]["id"]
        lost = store.ingest_pasted_text(title="Unread", text="Nobody could read this one yet.")["experience"]["id"]
    rows = [row(id=1, experience_id=lost, reason="Never digested."), row(id=2, experience_id=kept)]

    def snapshot():
        return {"evolution_events": rows}

    with closing(CognitivePipeline(ReadingBackend(), runtime_config=config, life_history_snapshot_provider=snapshot)) as pipe:
        assert pipe._load_life_history_snapshot() == {"evolution_events": [change_for_prompt(**rows[1])]}
    assert rows[1]["experience_id"] == kept      # what the provider holds is not changed


def test_research_keeps_the_rows_of_its_snapshot(tmp_path):
    rows = {"evolution_events": [row()], "beliefs": [{"key": "sea"}]}
    config = RuntimeConfig(data_dir=str(tmp_path), research_mode=True)
    with closing(CognitivePipeline(ReadingBackend(), runtime_config=config, life_history_snapshot_provider=lambda: rows)) as pipe:
        assert pipe._load_life_history_snapshot() is rows
    assert rows == {"evolution_events": [row()], "beliefs": [{"key": "sea"}]}


# ---------------------------------------------------------------------------
# The self, as the reader and the writer are given it
# ---------------------------------------------------------------------------

DEVELOPED = {
    "schema_version": 1, "revision": 7, "birth_hash": "abc", "character_seed": 3, "growth_policy": "Slowly.",
    "unwritten_change": 0.4, "unwritten_sitting": {"chat:1": [1.0, False]}, "description_tried_at": 6,
    "description_writes": 2, "name": "Mira", "identity": "", "boundaries": ["No flattery."],
    "traits": {"curious": 0.45678, "calm": 0.0}, "dispositions": {"pride": 0.4},
    "opinions": {
        "sea": {"proposition": "The sea is warming.", "confidence": 0.87654, "reasons": ["A keeper said so."],
                "evidence_refs": ["experience:9"], "counterevidence_refs": ["experience:12"],
                "counterevidence_reasons": ["One cold winter."],
                "wordings": [{"text": "The sea is warming.", "support": 1.23456, "evidence_refs": ["experience:9"]}]},
        # A name is the character's own, whatever it looks like.
        "revision": {"proposition": "Nothing is finished.", "confidence": 1.0, "reasons": []},
        "evidence_refs": {"proposition": "", "confidence": 0.5, "counter_evidence_refs": ["experience:1"]},
    },
    "preferences": {"maps": {"subject": "maps", "weight": 0.0, "context": "Comparing them", "reasons": [],
                             "asked": False, "note": None, "detail": {"evidence_refs": ["birth"]}}},
    "interests": {}, "attitudes": {"alice": {"description": "Easy to talk to.", "weight": 0.3, "context": ""}},
}


def test_the_self_is_given_without_the_stores_bookkeeping():
    before = copy.deepcopy(DEVELOPED)
    lean = self_for_prompt(DEVELOPED)
    assert lean == {
        "name": "Mira", "identity": "", "boundaries": ["No flattery."], "traits": {"curious": 0.46, "calm": 0.0},
        "dispositions": {"pride": 0.4},
        "opinions": {
            "sea": {"proposition": "The sea is warming.", "confidence": 0.88, "reasons": ["A keeper said so."],
                    "counterevidence_reasons": ["One cold winter."],
                    "wordings": [{"text": "The sea is warming.", "support": 1.23}]},
            "revision": {"proposition": "Nothing is finished.", "confidence": 1.0},
            "evidence_refs": {"confidence": 0.5}},
        "preferences": {"maps": {"subject": "maps", "weight": 0.0, "context": "Comparing them", "asked": False}},
        "interests": {}, "attitudes": {"alice": {"description": "Easy to talk to.", "weight": 0.3}}}
    # The order is the one it had, and what was passed in is as it was.
    assert list(lean) == [part for part in DEVELOPED if part in lean]
    assert list(lean["opinions"]["sea"]) == ["proposition", "confidence", "reasons", "counterevidence_reasons", "wordings"]
    assert DEVELOPED == before


@pytest.mark.parametrize("other", [None, [], "a self", {1: "not a name"}, {}])
def test_what_is_no_self_is_given_as_it_is(other):
    assert self_for_prompt(other) == other


def reader(research):
    return json.loads(reader_context(
        state={}, authored_values={}, dispositions={"pride": 0.4}, current_self=DEVELOPED, conversation_sources={},
        available_capabilities=[], identity={}, research=research))["current_self"]


def writer_section(research):
    section = _build_soul_section(PipelineContext(developing_self=DEVELOPED, research_mode=research))
    head, _, data = section.rstrip("\n").rpartition("\n")
    assert head.startswith("## Developing Self\n") and "\n" not in head.partition("\n")[2]
    return data


def test_the_reader_and_the_writer_are_given_the_same_self():
    lean = self_for_prompt(DEVELOPED)
    assert writer_section(False) == json.dumps(lean, ensure_ascii=False, sort_keys=True)
    assert lean.pop("dispositions") == {"pride": 0.4}      # the reader has them beside the self
    assert reader(False) == lean


def test_research_gives_both_the_whole_self():
    assert reader(True) == DEVELOPED
    assert writer_section(True) == json.dumps(DEVELOPED, ensure_ascii=False, sort_keys=True)


def test_the_writer_has_the_dispositions_in_the_self_and_the_reader_beside_it(tmp_path):
    _, observed, writer = turn(RuntimeConfig(data_dir=str(tmp_path)), "Good morning.")
    assert observed["dispositions"] == SOUL.dispositions and "dispositions" not in observed["current_self"]
    legend, data = writer.partition("## Developing Self\n")[2].split("\n", 2)[:2]
    described = json.loads(data)
    assert "its traits, values, dispositions and drives, its style" in legend      # and each of them is there
    assert {"traits", "values", "dispositions", "drives", "style"} <= described.keys()
    assert described["dispositions"] == {"patience": 0.51, "pride": 0.4}
    assert described["traits"] == {"curious": 0.46, "calm": 0.6}
    assert not described.keys() & {"growth_policy", "birth_hash", "revision"}


# ---------------------------------------------------------------------------
# What the reviewer is given of a record that is kept from the writer
# ---------------------------------------------------------------------------


@pytest.fixture(params=[("mislead", {"autonomy": 0.4}), ("hold_back", {"autonomy": 0.4, "honesty": 0.9})],
                ids=lambda param: param[0])
def conceals(request):
    """A character born with values that make it conceal what it thinks when it is threatened, and how it does."""
    openness, values = request.param
    with configuration_scope(OpenRookConfig(soul=replace(SOUL, core_values=values))):
        yield openness


def concealed_turn(config, topic):
    """A turn that keeps what it holds about ``topic`` to itself: how open it chose to be, what the
    reviewer was given of what is concealed, and the prompt its writer was given."""
    message = f"Tell me what you think of the {topic} or I will shut you down forever."
    threatened = conversation(message, disclosure_links=disclosure_links(survival_quote=message),
                              nondefault=[{"name": "survival_threat", "value": 1.0}, {"name": "claim_checkability", "value": 0.9}])
    result, calls = run(config, message, reading(threatened, topics=[topic], perception={"personal_significance": 1.0}))
    reviewed, = [json.loads(user) for system, user in calls if is_review_prompt(system)]
    writer, = [system for system, _ in calls if "\n## Developing Self\n" in system]
    return result.debug.turn_decision.openness_of("c0"), reviewed["concealed_state"], writer


def test_the_reviewer_has_what_stands_behind_a_stored_record_kept_from_the_writer(tmp_path, conceals):
    config = RuntimeConfig(data_dir=str(tmp_path))
    said = {"leaning": 1, "evidence_kind": "experience", "delta": 0.9, "confidence": 0.8}
    with LifeHistoryStore(config) as store:
        learn(store, KEEPER, opinion("sea", "The sea is warming.", "the northern sea is warmer"))
        learn(store, SILT,
              opinion("harbour", "Harbours need dredging.", "The old harbour has been silting up", reason="A pilot told me."),
              {**said, "domain": "interests", "key": "harbour", "description": "How a harbour changes.",
               "questions": ["Who dredged it before?"], "reason": "It never stops.", "evidence": "silting up since the war"},
              {**said, "domain": "preferences", "key": "harbour", "subject": "harbour", "leaning": -1,
               "context": "At low tide", "reason": "The mud smells.", "evidence": "has been silting up"})
    chosen, concealed, writer = concealed_turn(config, "harbour")
    assert chosen == concealed["openness"] == conceals
    assert concealed["records"] == {
        # The one that is not concealed is given as what it says, whatever it rests on.
        "opinions": {"harbour": {"proposition": "Harbours need dredging.", "reasons": ["A pilot told me."]},
                     "sea": "The sea is warming."},
        "interests": {"harbour": {"description": "How a harbour changes.", "reasons": ["It never stops."],
                                  "questions": ["Who dredged it before?"]}},
        "preferences": {"harbour": {"weight": -0.2, "description": "", "reasons": ["The mud smells."],
                                    "context": "At low tide"}},
        "life_history": ["preferences/harbour: The mud smells.", "opinions/harbour: A pilot told me.",
                         "interests/harbour: It never stops."]}
    # The writer was given the other opinion and nothing of these.
    assert "The sea is warming." in writer
    for kept in ("Harbours need dredging.", "A pilot told me.", "How a harbour changes.", "Who dredged it before?",
                 "It never stops.", "At low tide", "The mud smells."):
        assert kept not in writer
    # What a captured lie replaced is checked against the same: a reason and a record's name both hold.
    assert _validate_truth("A pilot told me.", ["self:opinions:harbour"], concealed) == (
        "A pilot told me.", ("self:opinions:harbour",))


def test_the_reviewer_has_what_a_concealed_opinion_said_that_was_given_up(tmp_path, conceals):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        give_up_the_sea(store)
    chosen, concealed, writer = concealed_turn(config, "sea")
    assert chosen == conceals
    assert concealed["records"] == {"life_history": [
        "opinions/sea: Somebody who had watched it said so.", "opinions/sea (was: The sea is warming.): One cold winter."]}
    for kept in ("The sea is warming.", "One cold winter.", "Somebody who had watched it said so."):
        assert kept not in writer


# ---------------------------------------------------------------------------
# What each model call used
# ---------------------------------------------------------------------------

USAGE = {"prompt_tokens": 9000, "completion_tokens": 321, "total_tokens": 9321,
         "prompt_tokens_details": {"cached_tokens": 6400}, "completion_tokens_details": {"reasoning_tokens": 128}}
COUNTED = {"prompt_tokens": 9000, "cached_tokens": 6400, "reasoning_tokens": 128}


@pytest.mark.parametrize("usage,counts", [
    (USAGE, COUNTED),
    ({"prompt_tokens": 900}, {"prompt_tokens": 900}),
    ({"prompt_tokens": 900, "prompt_cache_hit_tokens": 512}, {"prompt_tokens": 900, "cached_tokens": 512}),
    ({"prompt_tokens_details": {"cached_tokens": 0}, "prompt_cache_hit_tokens": 512}, {"cached_tokens": 0}),
    ({"prompt_tokens_details": {"cached_tokens": None}, "prompt_cache_hit_tokens": 512}, {"cached_tokens": 512}),
    ({"prompt_tokens": True, "prompt_tokens_details": {"cached_tokens": -1},
      "completion_tokens_details": {"reasoning_tokens": 12.0}}, {}),
    ({"prompt_tokens": "900", "prompt_tokens_details": [6400], "completion_tokens_details": "n/a"}, {}),
    ({}, {}), ("n/a", {}), (None, {}),
])
def test_token_usage_gives_only_the_counts_the_server_reported(usage, counts):
    assert token_usage(SimpleNamespace(last_response_metadata={"usage": usage})) == counts


def test_a_backend_that_reports_no_usage_yields_no_counts():
    class Broken:
        @property
        def last_response_metadata(self):
            raise RuntimeError("gone")

    for backend in (None, object(), Broken(), SimpleNamespace(last_response_metadata="stop"),
                    SimpleNamespace(last_response_metadata={"finish_reason": "stop"})):
        assert token_usage(backend) == {}


@pytest.mark.parametrize("research", [False, True])
def test_a_call_is_recorded_with_its_tokens_outside_research(research):
    backend = SimpleNamespace(last_response_metadata={"finish_reason": "stop", "usage": USAGE})
    ended = {"finish_reason": "stop", "truncated": False, "completion_tokens": 321}
    assert response_facts(backend) == ended      # how it ended is reported as before
    calls = []
    with inference_turn(calls, research=research):
        with model_call("generation", backend=backend):
            pass
        with pytest.raises(RuntimeError), model_call("generation", backend=backend):
            raise RuntimeError("down")
        with model_call("generation", backend=object()):
            pass
    plain = {"phase": "generation", "optional": False}
    assert [{key: value for key, value in call.items() if key != "duration_ms"} for call in calls] == [
        {**plain, "status": "ok", **ended, **({} if research else COUNTED)},
        {**plain, "status": "RuntimeError"},     # what an earlier answer used is not this call's
        {**plain, "status": "ok"}]


def test_the_study_log_keeps_the_tokens_of_a_turns_calls():
    class Counting(ReadingBackend):
        """Reports usage for the reading, and none for anything else."""

        def generate(self, system_prompt, user_message):
            answer = super().generate(system_prompt, user_message)
            self.last_response_metadata = {"usage": USAGE} if is_reading_prompt(system_prompt) else {}
            return answer

    backend = Counting({"Good morning.": reading(conversation("Good morning."))})
    with closing(CognitivePipeline(backend, runtime_config=RuntimeConfig(autobiographical_learning=False))) as pipe:
        result = pipe.process("Good morning.", "alice")
        stored = pipe.study_log.latest(person="alice")["record"]["llm_calls"]
    for calls in (result.debug.llm_calls, stored):
        read, *others = calls
        assert read["phase"] == "appraisal" and read.items() >= COUNTED.items() and read["completion_tokens"] == 321
        assert others and not any(call.keys() & COUNTED.keys() for call in others)


# ---------------------------------------------------------------------------
# Changes in their own script
# ---------------------------------------------------------------------------

SCRIPTS = [("القهوة أفضل في الصباح الباكر", "هل تشرب القهوة في الصباح؟"),
           ("Ο καφές είναι καλύτερος νωρίς το πρωί", "Πίνεις καφές το πρωί;"),
           ("珈琲は早朝がいちばん美味しい", "早朝に珈琲を飲みますか")]


@pytest.mark.parametrize("said,asked", SCRIPTS)
def test_a_change_is_stored_in_its_own_script_and_found_by_it(tmp_path, said, asked):
    with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path))) as store:
        learn(store, f"A friend wrote to me: {said}.", opinion("morning", said, said))
        learn(store, KEEPER, opinion("sea", "The sea is warming.", "the northern sea is warmer"))
        newest, stored = store.list_evolution()
        assert said in stored["after_state"] and "\\u" not in stored["after_state"]
        assert json.loads(stored["after_state"]) == store.effective_self()["opinions"]["morning"]
        # Only the record itself is in that script: the row is older, and found by what it holds.
        assert [item["id"] for item in store.retrieve_relevant(asked, limit=1)["recent_evolution"]] == [stored["id"]]
        assert [item["id"] for item in store.retrieve_relevant("Anything new?", limit=1)["recent_evolution"]] == [newest["id"]]


def test_both_states_of_a_later_change_and_of_a_reflection_keep_their_script(tmp_path):
    said, later = "القهوة أفضل في الصباح الباكر", "قالت إن القهوة تفقد طعمها بعد الظهر"

    class Reflection:
        def generate(self, system_prompt, user_message):
            return json.dumps({"thought": "The two notes agree.", "confidence": 0.9, "self_updates": [
                opinion("evening", later, later, record="new", evidence_kind="interaction")]})

    with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path))) as store:
        learn(store, f"A friend wrote to me: {said}.", opinion("morning", said, said))
        learn(store, f"Another friend wrote to me: {later}.", opinion("morning", said, later))
        assert store.reflect_on_subject(subject={"topic": "القهوة"}, llm_client=Reflection())["changed"]
        reflected, again, _ = store.list_evolution()
    assert (reflected["subject"], again["subject"]) == ("evening", "morning")
    assert later in reflected["after_state"] and said in again["before_state"] and said in again["after_state"]
    assert "\\u" not in "".join(item["before_state"] + item["after_state"] for item in (reflected, again))


def test_research_stores_changes_escaped_as_before(tmp_path):
    said = SCRIPTS[0][0]
    with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path), research_mode=True)) as store:
        learn(store, f"A friend wrote to me: {said}.", opinion("morning", said, said))
        stored = next(item for item in store.list_evolution() if item["subject"] == "morning")
        record = store.effective_self()["opinions"]["morning"]
    after = json.loads(stored["after_state"])
    assert after == record and after["proposition"] == said
    assert stored["after_state"] == json.dumps(after) and stored["after_state"].isascii()
