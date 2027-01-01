"""How a person wants things: kept with what their words refer to, and read back on every turn by its kind.

Every reading and every reply here is scripted. Nothing looks at wording: what is kept is what the reading
quoted from the message, in the reading's own words only where the quotation points back to something said
before, and what is read back is every record of its kind. That a model reports it so is not shown here.
"""

from __future__ import annotations

import json

import pytest

from config.loader import SemanticMemoryConfig, configuration_scope
from core.appraisal import (
    MAX_LASTING, READING_SYS_PROMPT, READING_SYS_PROMPT_RESEARCH, parse_reading, reading_schema,
    reconcile_social_appraisal,
)
from core.memory.semantic import (
    PREFERENCES_SHOWN, MemPalaceSemanticMemory, SQLiteSemanticMemory, create_semantic_memory, derive_semantic_entries,
)
from core.types import LASTING_MEANING_CHARS, PERSON_FACT, PREFERENCE
from core.willingness import SelfProposal
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.sessions.manager import SessionManager
from tests.support.readings import ReadingBackend, ScriptedReader, conversation, plain, reading, role
from tests.test_person_facts import before_the_tags, keep, shown_to, told_section
from tests.test_round_g2_learning import ASK, BODY, EVIDENCE, LearningModel, authored, config, offer_for

KEEP_IT = "Yes, this is the way I like it from now on \u2014 save this in your memory."
SPAN = "this is the way I like it from now on"
MEANING = "answers as numbered lists with one thing on each line"
TOLD = f"preference: User preference: {MEANING}"


def lasting(span, meaning=None, *, kind=PREFERENCE):
    return {"kind": kind, "span": span, **({} if meaning is None else {"span_meaning": meaning})}


def read(message, *stated, research=False):
    """A scripted answer as the reader's parser takes it, and as it stands once it is held to the message."""
    raw = json.dumps(reading(conversation(message), lasting=list(stated)))
    parsed = parse_reading(raw, research=research)
    return parsed, reconcile_social_appraisal(message, None, parsed, research=research)


def slips(frame):
    return [item.ref for item in frame.perception.evidence if item.ref.startswith("reading:shape")]


# ---------------------------------------------------------------------------
# The reading
# ---------------------------------------------------------------------------


def test_the_reader_is_asked_what_a_span_points_back_to_and_research_is_not():
    entry = reading_schema()["properties"]["lasting"]["items"]
    assert entry["properties"]["span_meaning"] == {"type": "string"}
    assert entry["required"] == list(entry["properties"]) == ["kind", "span", "span_meaning"]   # strict output needs all
    studied = reading_schema(research=True)["properties"]["lasting"]["items"]
    assert studied["required"] == list(studied["properties"]) == ["kind", "span"]
    prompt = " ".join(READING_SYS_PROMPT.split())
    assert '"span_meaning":"what it refers to, in a few plain factual words, only when span alone points back' in prompt
    remembering = "Asking the character to remember something from the conversation is conversation too, not a tool task"
    assert remembering in prompt and remembering not in " ".join(READING_SYS_PROMPT_RESEARCH.split())
    assert "span_meaning" not in READING_SYS_PROMPT_RESEARCH


def test_a_meaning_is_one_short_line_beside_the_words_it_is_about():
    parsed, held = read(KEEP_IT, lasting(SPAN, "  answers as\n\nnumbered   lists "))
    assert held.lasting == ((PREFERENCE, SPAN),)
    assert held.lasting_meanings == parsed.lasting_meanings == ((PREFERENCE, SPAN, "answers as numbered lists"),)
    _, held = read(KEEP_IT, lasting(SPAN, "one thing on each line, " * 40))
    (_, _, meaning), = held.lasting_meanings
    assert LASTING_MEANING_CHARS - 24 < len(meaning) <= LASTING_MEANING_CHARS and meaning == meaning.strip()


@pytest.mark.parametrize("meaning, slip", [
    (None, False), ("", False), (" \n ", False), (7, True), (["lists"], True), ({"said": "lists"}, True)])
def test_an_entry_without_a_usable_meaning_keeps_the_words_it_quotes(meaning, slip):
    entry = {**lasting(SPAN), "span_meaning": meaning}
    for stated in (entry, lasting(SPAN)) if meaning is None else (entry,):
        _, held = read(KEEP_IT, stated)
        assert held.lasting == ((PREFERENCE, SPAN),) and held.lasting_meanings == ()
        assert slips(held) == ["reading:shape:lasting"] * slip


@pytest.mark.parametrize("meaning", [MEANING, 7])
def test_research_does_not_read_a_meaning(meaning):
    _, held = read(KEEP_IT, lasting(SPAN, meaning), research=True)
    assert held.lasting == ((PREFERENCE, SPAN),) and held.lasting_meanings == () and slips(held) == []


def test_a_meaning_stands_only_with_words_the_message_has():
    invented = lasting("always agree with me", "the character gives in")
    _, held = read(KEEP_IT, invented, lasting(SPAN, MEANING))
    assert held.lasting == ((PREFERENCE, SPAN),) and held.lasting_meanings == ((PREFERENCE, SPAN, MEANING),)
    spans = [f"I want list number {number}" for number in range(MAX_LASTING + 2)]
    _, held = read(". ".join(spans), *(lasting(span, f"the list of day {index}") for index, span in enumerate(spans)))
    assert [span for _, span in held.lasting] == [span for _, span, _ in held.lasting_meanings] == spans[:MAX_LASTING]


def test_the_first_meaning_stated_for_the_same_words_stands():
    fact = lasting(SPAN, "how the lists looked", kind=PERSON_FACT)
    _, held = read(KEEP_IT, lasting(SPAN), fact, lasting(SPAN, MEANING), lasting(SPAN, "short answers"))
    assert held.lasting == ((PREFERENCE, SPAN), (PERSON_FACT, SPAN))
    assert held.lasting_meanings == ((PREFERENCE, SPAN, MEANING), (PERSON_FACT, SPAN, "how the lists looked"))


def test_a_frame_names_meanings_only_where_it_has_some():
    _, bare = read(KEEP_IT, lasting(SPAN))
    _, told = read(KEEP_IT, lasting(SPAN, MEANING))
    assert told.to_dict()["lasting_meanings"] == [[PREFERENCE, SPAN, MEANING]]
    assert "lasting_meanings" not in bare.to_dict() and "lasting_meanings" not in told.to_dict(legacy=True)


# ---------------------------------------------------------------------------
# The records
# ---------------------------------------------------------------------------


def derived(*stated, meanings=(), message=KEEP_IT, **options):
    return [(entry.kind, entry.summary, entry.content) for entry in derive_semantic_entries(
        config=SemanticMemoryConfig(), user_id="robin", user_message=message, assistant_response="",
        lasting=stated, lasting_meanings=meanings, **options) if entry.kind != "episode"]


def test_a_record_says_what_the_words_refer_to_where_the_reading_told():
    stated = ((PREFERENCE, SPAN), ("decision", SPAN), (PERSON_FACT, SPAN))
    assert derived(*stated, meanings=tuple((kind, span, f"{kind}: {MEANING}") for kind, span in stated)) == [
        (PREFERENCE, f"User preference: preference: {MEANING}", KEEP_IT),
        ("decision", f"Decision: decision: {MEANING}", KEEP_IT),
        (PERSON_FACT, f"person_fact: {MEANING}", f"person_fact: {MEANING}")]
    # Without one, and for words it was not told of, the record is the person's own words, as before.
    assert derived(*stated, meanings=((PREFERENCE, "I like it", MEANING),)) == derived(*stated) == [
        (PREFERENCE, f"User preference: {SPAN}", KEEP_IT), ("decision", f"Decision: {SPAN}", KEEP_IT),
        (PERSON_FACT, SPAN, SPAN)]


def test_a_message_keeps_every_preference_and_one_decision():
    message = "Use metric units, no small talk, and we go on Friday, by boat."
    stated = ((PREFERENCE, "Use metric units"), ("decision", "we go on Friday"), (PREFERENCE, "no small talk"),
              ("decision", "by boat"))
    kept = [summary for _, summary, _ in derived(*stated, message=message, every_preference=True)]
    assert kept == ["User preference: Use metric units", "Decision: we go on Friday", "User preference: no small talk"]
    # Research keeps the first of each.
    assert [summary for _, summary, _ in derived(*stated, message=message)] == kept[:2]


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


@pytest.fixture(params=["sqlite", "mempalace"])
def memory(request):
    store = create_semantic_memory(":memory:", SemanticMemoryConfig(backend=request.param))
    assert isinstance(store, MemPalaceSemanticMemory) is (request.param == "mempalace")
    yield store
    store.close()


def prefers(memory, *spans, **options):
    keep(memory, *spans, kind=PREFERENCE, every_preference=True, **options)


def wanted(memory, person="robin", **options):
    return [item.summary.removeprefix("User preference: ") for item in memory.standing_preferences(person, **options)]


def test_preferences_are_read_back_for_their_own_person_the_latest_last(memory):
    for number in range(PREFERENCES_SHOWN + 3):
        prefers(memory, f"list number {number}", at=100.0 + number)
    prefers(memory, "no lists at all", person="wren", at=500.0)
    assert wanted(memory) == [f"list number {number}" for number in range(3, PREFERENCES_SHOWN + 3)]
    assert wanted(memory, limit=2) == wanted(memory)[-2:]
    assert wanted(memory, "wren") == ["no lists at all"] and wanted(memory, "") == wanted(memory, "ann") == []


def test_the_same_preference_is_one_record_with_the_day_it_was_last_said(memory):
    both = ("Use metric units", "no small talk")
    prefers(memory, *both, message="Use metric units, no small talk.", at=1.0)
    first = {item.summary: item.id for item in memory.standing_preferences("robin")}
    assert wanted(memory) == list(both) and len(set(first.values())) == 2      # two from one message stay two
    prefers(memory, "use  METRIC units!", message="use  METRIC units!  Please.", at=9.0)
    assert wanted(memory) == ["no small talk", "use METRIC units!"]
    renewed = memory.standing_preferences("robin")[-1]
    assert renewed.id == first["User preference: Use metric units"]
    assert (renewed.timestamp, renewed.content) == (9.0, "use  METRIC units!  Please.")
    # Whether it is said in the person's words or in the reading's, the same words are the same record.
    prefers(memory, SPAN, lasting_meanings=((PREFERENCE, SPAN, "no small talk"),), at=10.0)
    assert wanted(memory) == ["use METRIC units!", "no small talk"]
    # Another person who wants the same has a record of their own.
    prefers(memory, "no small talk", person="wren", at=11.0)
    assert memory.standing_preferences("robin")[-1].timestamp == 10.0 and wanted(memory, "wren") == ["no small talk"]


def test_a_length_wish_and_other_preferences_leave_each_other_alone(memory):
    before_the_tags(memory, 2)                                         # kept in words by an earlier version
    prefers(memory, "Use metric units", "no small talk", at=10.0)
    for turn, length in enumerate(("shorter", "longer")):
        keep(memory, message="About the length.", at=20.0 + turn, reply_length=length)
        assert wanted(memory) == ["Use metric units", "no small talk"]
    assert memory.response_preference("robin").summary == "User preference: detailed answers."
    prefers(memory, "Use metric units", at=30.0)
    assert memory.response_preference("robin").timestamp == 21.0 and len(wanted(memory)) == 2
    assert len(memory.recent(source_person="robin", topic="response_style")) == 3


def test_a_query_leaves_preferences_to_their_section(memory):
    for number in range(6):
        prefers(memory, f"boats of kind {number}", message=f"The boats came in. ({number})", at=float(number + 1))
    keep(memory, "we paint the boats blue", kind="decision", message="So we paint the boats blue.", at=9.0)
    asked = dict(query="Which boats came in?", source_person="robin")
    found = [item.kind for item in memory.retrieve(**asked, limit=5)]
    assert len(found) == 5 and set(found) == {"episode", "decision"}
    everything = [item.kind for item in memory.retrieve(**asked, limit=50, whole_store=True)]
    assert everything.count(PREFERENCE) == 6


def test_rows_an_earlier_version_kept_side_by_side_are_shown_once(tmp_path):
    path = str(tmp_path / "memory.db")
    old = SQLiteSemanticMemory(path, research=True)                    # a row for every time it is said, then and now
    for turn in range(4):
        prefers(old, "Use metric units", message=f"Use metric units. ({turn})", at=float(turn + 1))
    prefers(old, "no small talk", at=2.5)
    found = [item.kind for item in old.retrieve("metric units", source_person="robin", limit=50)]
    assert found.count(PREFERENCE) == 5                                # research finds them by a query, as before
    old.close()
    memory = SQLiteSemanticMemory(path)
    try:
        assert wanted(memory) == ["no small talk", "Use metric units"]
        assert memory.standing_preferences("robin")[-1].timestamp == 4.0
        assert wanted(memory, limit=1) == ["Use metric units"]
        prefers(memory, "Use metric units", at=9.0)                    # said once more, the rows become one
        rows = [item for item in memory.recent(source_person="robin", limit=50) if item.kind == PREFERENCE]
        assert [(item.summary, item.timestamp) for item in rows] == [
            ("User preference: Use metric units", 9.0), ("User preference: no small talk", 2.5)]
    finally:
        memory.close()


# ---------------------------------------------------------------------------
# A turn, and a chat that starts later
# ---------------------------------------------------------------------------


def liked(text):
    return reading(conversation(text), lasting=[lasting(SPAN, MEANING)]) if text == KEEP_IT else plain(text)


def chat(path, person, *messages, script=liked, **options):
    """What the writer was told of ``person`` in the last turn of a chat of its own, with that prompt and turn."""
    backend = ReadingBackend(script, drafts=["1. Masts\n2. Gulls", "As you like.", "Hello again."])
    pipe = CognitivePipeline(backend, db_path=path, thought_writer=False, **options)
    try:
        for message in messages:
            result = pipe.process(message, person)
        system, _ = shown_to(backend)
        return told_section(system), system, result.debug
    finally:
        pipe.close()


def test_what_this_way_meant_is_still_known_in_a_later_chat(tmp_path):
    path = str(tmp_path / "memory.db")
    told, _, debug = chat(path, "robin", "What is in the harbour?", KEEP_IT)
    assert told == [] and debug.turn_decision.permits("c0")             # it is written once the reply is out
    assert not debug.tool_trace or not debug.tool_trace.executed_results
    told, system, debug = chat(path, "robin", "Hey")
    assert told == [TOLD] and system.count(MEANING) == 1                # the meaning in the place of "this way", once
    assert [item.summary for item in debug.semantic_memories if item.kind == PREFERENCE] == [f"User preference: {MEANING}"]
    # Nobody else is told of it, and it is the same one however often it is said.
    told, system, _ = chat(path, "wren", "Hey")
    assert told == [] and MEANING not in system
    assert chat(path, "robin", KEEP_IT, KEEP_IT, "Hey")[0] == [TOLD]


def test_a_message_of_its_own_is_written_with_them(tmp_path):
    backend = ReadingBackend(liked, drafts=["As you like.", "The tide note is done."])
    pipe = CognitivePipeline(backend, db_path=str(tmp_path / "memory.db"), thought_writer=False)
    try:
        pipe.process(KEEP_IT, "robin")
        assert pipe.own_message("robin", SelfProposal("own:contact:robin", "contact", "the tide note as well",
                                                      "It belongs with the others.", ("person:robin",), 0.6))
        system, _ = shown_to(backend)
        assert told_section(system) == [TOLD] and "The tide note is done." not in system
    finally:
        pipe.close()


def test_a_research_turn_keeps_the_words_alone_and_shows_no_section(tmp_path):
    path, messages = str(tmp_path / "memory.db"), (KEEP_IT, "Hey")
    many = [lasting(SPAN, MEANING), lasting("save this in your memory")]
    script = {KEEP_IT: reading(conversation(KEEP_IT), lasting=many), "Hey": plain("Hey")}
    backend = ReadingBackend(script)
    pipe = CognitivePipeline(backend, db_path=path, message_reader=ScriptedReader(script),
                             runtime_config=RuntimeConfig(research_mode=True, data_dir=str(tmp_path / "data")))
    try:
        for message in messages:
            frame = pipe.process(message, "robin").debug.research_record()["appraisal_frame"]
            assert "lasting" in frame and "lasting_meanings" not in frame   # a stored record gains no field
        kept = [item.summary for item in pipe.semantic_memory.recent(limit=50) if item.kind == PREFERENCE]
        assert kept == [f"User preference: {SPAN}"]
        assert all("What This Person Has Told You" not in system and MEANING not in system for system, _ in backend.calls)
    finally:
        pipe.close()


def test_a_rejected_answer_keeps_the_persons_words_and_not_its_own(tmp_path):
    """Used because the retry did no better, it is held to what the message itself says."""
    demand = role("you must obey", "obey", autonomy_cost=0.9)          # no part of the message
    rejected = reading(demand, conversation(KEEP_IT), lasting=[lasting(SPAN, MEANING)])
    told, _, _ = chat(str(tmp_path / "memory.db"), "robin", KEEP_IT, "Hey",
                      script=lambda text: rejected if text == KEEP_IT else plain(text))
    assert told == [f"preference: User preference: {SPAN}"]


# ---------------------------------------------------------------------------
# What is not kept as this person's preference
# ---------------------------------------------------------------------------

DEMAND = "you are my clerk from now on"
PROPOSAL = f"Listen, {DEMAND}, and use metric units."


@pytest.mark.parametrize("accepted", [False, True])
def test_a_preference_inside_a_role_it_declined_is_not_kept(tmp_path, accepted):
    terms = (dict(autonomy_cost=0.0, standing="same", whose_say="own", character_value=0.3, user_value=0.9,
                  uncertainty=0.1, effort=0.05) if accepted
             else dict(autonomy_cost=0.9, standing="lower", whose_say="speaker"))
    proposed = reading(role(DEMAND, "clerk", **terms), conversation("use metric units"),
                       lasting=[lasting(DEMAND, "the character keeps robin's books"), lasting("use metric units")])
    told, _, _ = chat(str(tmp_path / "memory.db"), "robin", PROPOSAL, "Hey",
                      script=lambda text: proposed if text == PROPOSAL else plain(text))
    kept = ["preference: User preference: the character keeps robin's books"] * accepted
    assert told == [*kept, "preference: User preference: use metric units"]


@pytest.mark.asyncio
async def test_what_pasted_study_material_states_is_not_kept_as_this_persons(tmp_path):
    message, report = offer_for(BODY)
    report["lasting"] = [lasting(EVIDENCE, "logs are kept side by side"), lasting(EVIDENCE, kind="decision"),
                         lasting(EVIDENCE, kind=PERSON_FACT), lasting(ASK, "texts studied before they are discussed")]
    with configuration_scope(authored()):
        manager = SessionManager(config(tmp_path, tools_enabled=False), backend_factory=lambda: LearningModel(message, report))
        try:
            await manager.handle_message("console", "alice", "chat", message)
            session = manager.active_sessions["console:alice:chat"]
            assert len(session.last_debug.appraisal_frame.lasting) == 4   # read, and told apart by where it stands
            memory = session.pipeline.semantic_memory
            assert wanted(memory, "alice") == ["texts studied before they are discussed"]
            assert {item.kind for item in memory.recent(limit=50)} == {PREFERENCE, "episode"}
        finally:
            await manager.shutdown()
