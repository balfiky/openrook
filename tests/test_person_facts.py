"""What a person says about themselves, and how long they want replies: kept once, read back by its kind.

Every reading and every reply here is scripted. Nothing looks at wording: what is kept is what the
reading quoted from the message, and what is read back is every record of its kind.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import interface.api as interface_api
from config.loader import SemanticMemoryConfig
from core.appraisal import (
    MAX_LASTING, READING_SYS_PROMPT, READING_SYS_PROMPT_RESEARCH, parse_reading, reading_schema,
    reconcile_social_appraisal,
)
from core.memory.semantic import (
    BRIEF_REPLIES_TAG, DETAILED_REPLIES_TAG, PERSON_FACTS_SHOWN, SQLiteSemanticMemory, derive_semantic_entries,
)
from core.types import PERSON_FACT, SemanticMemoryEntry
from interface.api import app, set_pipeline, set_session_manager
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers
from tests.support.readings import ReadingBackend, ScriptedReader, conversation, is_review_prompt, plain, reading

INTRO = "Hi, I'm Robin. I repair clocks for a living, and my sister Wren keeps bees."
FACTS = ("I'm Robin", "I repair clocks for a living", "my sister Wren keeps bees")
LATER = "What do you make of the rain?"


def facts(*spans, kind=PERSON_FACT):
    return [{"kind": kind, "span": span} for span in spans]


def introduced(**fields):
    return reading(conversation(INTRO), lasting=facts(*FACTS), **fields)


def lasting_of(message, stated, *, research=False):
    raw = json.dumps(reading(conversation(message), lasting=stated))
    return reconcile_social_appraisal(message, None, parse_reading(raw, research=research), research=research).lasting


def keep(memory, *spans, person="robin", at=None, message=INTRO, kind=PERSON_FACT, **wish):
    """Store what one turn of ``person`` leaves in memory, as the pipeline does, at a moment of its own."""
    for entry in derive_semantic_entries(
            config=SemanticMemoryConfig(), user_id=person, user_message=message, assistant_response="",
            lasting=tuple((kind, span) for span in spans), **wish):
        if at is not None:
            entry.timestamp = at
        memory.store(entry)


# ---------------------------------------------------------------------------
# The reading
# ---------------------------------------------------------------------------


def test_one_message_can_state_several_facts_and_each_is_the_speakers_own_words():
    assert lasting_of(INTRO, facts(*FACTS)) == tuple((PERSON_FACT, span) for span in FACTS)
    # One that quotes nothing the person wrote is no fact, and the same words are one fact.
    said = facts(FACTS[0], "Robin lives by the sea", FACTS[0])
    assert lasting_of(INTRO, said) == ((PERSON_FACT, FACTS[0]),)
    many = " ".join(f"I own boat number {number}." for number in range(MAX_LASTING + 3))
    stated = [f"I own boat number {number}" for number in range(MAX_LASTING + 3)]
    assert [span for _, span in lasting_of(many, facts(*stated))] == stated[:MAX_LASTING]


def test_the_reader_is_asked_for_a_length_wish_in_one_field():
    """Reported in two, it was stored in two: one record that is kept up to date, and one more for every time."""
    prompt = " ".join(READING_SYS_PROMPT.split())
    assert "a standing one is reported as well, length in reply_length only, any other in lasting" in prompt
    assert "no wish for this turn alone, and none about reply length" in prompt
    assert "reported in reply_length and lasting" not in prompt


def test_research_is_not_asked_for_facts_and_keeps_none():
    kinds = reading_schema()["properties"]["lasting"]["items"]["properties"]["kind"]["enum"]
    assert kinds == ["preference", "decision", PERSON_FACT] and PERSON_FACT in READING_SYS_PROMPT
    shape = reading_schema(research=True)["properties"]["lasting"]["items"]["properties"]["kind"]["enum"]
    assert shape == ["preference", "decision"] and PERSON_FACT not in READING_SYS_PROMPT_RESEARCH
    stated = [*facts(*FACTS), *facts("I repair clocks", kind="decision")]
    assert lasting_of(INTRO, stated, research=True) == (("decision", "I repair clocks"),)


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


@pytest.fixture
def memory():
    store = SQLiteSemanticMemory(":memory:")
    yield store
    store.close()


def test_each_fact_is_a_record_of_its_own_in_the_persons_words(memory):
    keep(memory, *FACTS)
    kept = memory.person_facts("robin")
    assert [(item.kind, item.summary, item.content) for item in kept] == [(PERSON_FACT, span, span) for span in FACTS]
    # The message they stood in is the episode's, which is kept as before.
    assert [item.kind for item in memory.recent(source_person="robin") if item.kind != PERSON_FACT] == ["episode"]


def test_a_fact_said_again_is_kept_once_with_the_day_it_was_last_said(memory):
    keep(memory, *FACTS, at=1_000.0)
    first = {item.summary: item.id for item in memory.person_facts("robin")}
    keep(memory, "i\u2019m  ROBIN!", at=9_000.0)                       # the same words, typed in another way
    kept = memory.person_facts("robin")
    assert [(item.summary, item.timestamp) for item in kept] == [
        (FACTS[1], 1_000.0), (FACTS[2], 1_000.0), ("i\u2019m ROBIN!", 9_000.0)]
    assert kept[-1].id == first[FACTS[0]]                              # brought up to date in its place
    # Other words are another record, whatever they are about, and another person's are theirs.
    keep(memory, "I'm Robin Vale", at=9_500.0)
    keep(memory, FACTS[0], person="wren", at=9_600.0)
    assert [item.summary for item in memory.person_facts("robin")][-2:] == ["i\u2019m ROBIN!", "I'm Robin Vale"]
    assert [item.summary for item in memory.person_facts("wren")] == [FACTS[0]]
    assert memory.person_facts("") == []


def test_facts_are_read_back_by_kind_and_not_by_a_query(memory):
    keep(memory, *FACTS, at=1_000.0)
    keep(memory, message="The clocks at the station all stopped.")
    found = memory.retrieve("What do I do with clocks?", source_person="robin", limit=5)
    assert found and all(item.kind == "episode" for item in found)     # they take no place from what a query finds
    assert {item.summary for item in memory.retrieve("clocks", source_person="robin", limit=20, whole_store=True)
            if item.kind == PERSON_FACT} == set(FACTS)                 # the owner's search looks through everything
    for number in range(PERSON_FACTS_SHOWN + 4):
        keep(memory, f"I own boat number {number}", at=10_000.0 + number)
    shown = [item.summary for item in memory.person_facts("robin")]    # the latest of them, in the order they came
    assert shown == [f"I own boat number {number}" for number in range(4, PERSON_FACTS_SHOWN + 4)]


def wishes(memory, person="robin"):
    return [item for item in memory.recent(source_person=person, limit=100)
            if {BRIEF_REPLIES_TAG, DETAILED_REPLIES_TAG} & set(item.tags)]


def test_one_standing_wish_about_reply_length_is_kept_however_often_it_is_said(memory):
    for turn in range(6):
        keep(memory, at=float(turn + 1), message=f"Shorter, please. ({turn})", reply_length="shorter")
    wish, = wishes(memory)
    assert wish.timestamp == 6.0 and wish.content == "Shorter, please. (5)"
    keep(memory, at=7.0, message="Tell me more from now on.", reply_length="longer")
    changed, = wishes(memory)
    assert changed.id == wish.id and DETAILED_REPLIES_TAG in changed.tags and BRIEF_REPLIES_TAG not in changed.tags
    assert memory.response_preference("robin").id == wish.id
    keep(memory, person="wren", at=8.0, reply_length="shorter")        # another person's wish is another record
    assert len(wishes(memory)) == len(wishes(memory, "wren")) == 1


def test_wishes_an_earlier_version_kept_side_by_side_become_one(tmp_path):
    path = str(tmp_path / "memory.db")
    old = SQLiteSemanticMemory(path, research=True)                    # research still adds a row for every turn
    for turn in range(4):
        keep(old, at=float(turn + 1), message=f"Shorter. ({turn})", reply_length="shorter")
    assert len(wishes(old)) == 4
    old.close()
    memory = SQLiteSemanticMemory(path)
    try:
        assert memory.response_preference("robin").timestamp == 4.0    # the latest counts, before and after
        keep(memory, at=5.0, message="Shorter, as I said.", reply_length="shorter")
        wish, = wishes(memory)
        assert wish.timestamp == 5.0 and wish.content == "Shorter, as I said."
    finally:
        memory.close()


def test_the_wish_leaves_the_slots_to_what_a_query_finds(memory):
    subjects = ("answers about tides", "answers about rust", "answers about salt", "answers about bees", "answers about ink")
    for number, subject in enumerate(subjects):
        keep(memory, at=float(number + 1), message=f"Short {subject}.")
    keep(memory, at=9.0, message="Short answers only.", reply_length="shorter")
    found = memory.retrieve("Which short answers did I get?", source_person="robin", limit=5)
    assert len(found) == 5 and all(item.kind == "episode" for item in found)
    assert memory.response_preference("robin").summary == "User preference: short answers."


def before_the_tags(memory, count=1, *, person="robin"):
    """Wishes about reply length as an earlier version kept them: in words, with no tag that says which way."""
    for turn in range(count):
        memory.store(SemanticMemoryEntry(
            timestamp=float(turn + 1), kind="preference", source_person=person, topic="response_style",
            summary="User preference: I prefer detailed answers.", content="Give me detailed answers.",
            confidence=0.95, salience=0.65, tags=["preference", "response_style"]))


WISH = "Short answers from now on, and tell the time in words."


def test_a_length_wish_beside_another_preference_and_old_ones_leaves_the_slots_free(memory):
    before_the_tags(memory, 6)                                         # more than there are places
    for turn in range(3):
        keep(memory, message=f"The answers at the station were detailed. ({turn})", at=10.0 + turn)
    keep(memory, "tell the time in words", kind="preference", message=WISH, at=20.0, reply_length="shorter")
    asked = dict(query="Which detailed answers do I prefer?", source_person="robin")
    found = memory.retrieve(**asked, limit=5)
    assert [item.summary for item in found if item.kind == "preference"] == []
    assert [item.kind for item in found].count("episode") == 4 and "response_style" not in {item.topic for item in found}
    wish, = wishes(memory)                                             # the length has its one record, read by its tag
    assert memory.response_preference("robin").id == wish.id and wish.summary == "User preference: short answers."
    other, = memory.standing_preferences("robin")                      # and the other one is read back by its kind
    assert other.summary == "User preference: tell the time in words"
    # They are still there for the owner to find, and another person's search finds none either.
    assert [item.topic for item in memory.retrieve(**asked, limit=50, whole_store=True)].count("response_style") == 7
    assert memory.retrieve("detailed answers", source_person="wren") == []


def test_an_old_wish_does_not_reach_the_writer_beside_the_new_one(tmp_path):
    path, later = str(tmp_path / "memory.db"), "Which answers do I prefer, detailed ones?"
    old = SQLiteSemanticMemory(path)
    before_the_tags(old, 6)
    old.close()
    heard = reading(conversation(WISH), reply_length="shorter", lasting=facts("tell the time in words", kind="preference"))
    backend = ReadingBackend(lambda text: heard if text == WISH else plain(text), drafts=["Right.", "Short ones."])
    pipe = CognitivePipeline(backend, db_path=path, thought_writer=False)
    try:
        pipe.process(WISH, "robin")
        pipe.process(later, "robin")
        system, _ = shown_to(backend)
    finally:
        pipe.close()
    assert told_section(system) == ["preference: User preference: short answers.",
                                    "preference: User preference: tell the time in words"]
    assert system.count("User preference: tell the time in words") == 1 and "detailed answers" not in system


def test_research_keeps_the_store_it_had(tmp_path):
    memory = SQLiteSemanticMemory(str(tmp_path / "memory.db"), research=True)
    try:
        for turn in range(3):
            keep(memory, at=float(turn + 1), message="Short answers.", reply_length="shorter")
        assert len(wishes(memory)) == 3 and memory.write_count == 6
        found = memory.retrieve("short answers", source_person="robin", limit=5)
        assert any(BRIEF_REPLIES_TAG in item.tags for item in found)
        before_the_tags(memory)
        found = memory.retrieve("detailed answers", source_person="robin", limit=5)
        assert found[0].tags == ["preference", "response_style"]
    finally:
        memory.close()


# ---------------------------------------------------------------------------
# A turn, and a chat that starts later
# ---------------------------------------------------------------------------


def model(*drafts, **readings):
    return ReadingBackend(lambda text: introduced(**readings) if text == INTRO else plain(text),
                          drafts=drafts or ("Good to know.", "It suits me.", "Rain again, then."))


def shown_to(backend):
    """What the last turn gave the writer (its system prompt) and the reviewer (its evidence)."""
    from core.dignity import CONTROLS_HEADER

    written = [system for system, _ in backend.calls if CONTROLS_HEADER in system]
    reviewed = [json.loads(user) for system, user in backend.calls if is_review_prompt(system)]
    return written[-1], reviewed[-1]


def told_section(system):
    """The rows of what is read back by kind, without the day each opens with."""
    if "## What This Person Has Told You" not in system:
        return []
    rows = system.split("## What This Person Has Told You\n", 1)[1].split("\n\n", 1)[0].splitlines()[1:]
    return [row.split("] ", 1)[1] for row in rows if row.strip()]


def test_a_fact_reaches_the_writer_and_the_reviewer_in_a_later_chat_about_something_else(tmp_path):
    path = str(tmp_path / "memory.db")
    first = CognitivePipeline(model(reply_length="shorter"), db_path=path, thought_writer=False)
    try:
        assert first.process(INTRO, "robin").debug.appraisal_frame.lasting == tuple((PERSON_FACT, s) for s in FACTS)
    finally:
        first.close()
    backend = model()
    later = CognitivePipeline(backend, db_path=path, thought_writer=False)
    try:
        result = later.process(LATER, "robin")
        system, evidence = shown_to(backend)
        assert told_section(system) == ["preference: User preference: short answers.",
                                        *(f"person fact: {span}" for span in FACTS)]
        assert [item["said"] for item in evidence["person_facts"]] == list(FACTS)
        assert all(item["last_said"] for item in evidence["person_facts"])
        assert [item.kind for item in result.debug.semantic_memories][:4] == ["preference", *[PERSON_FACT] * 3]
    finally:
        later.close()
    # Somebody else's chat has none of it, even over the same database.
    backend = model()
    other = CognitivePipeline(backend, db_path=path, thought_writer=False)
    try:
        other.process(LATER, "wren")
        system, evidence = shown_to(backend)
        assert told_section(system) == [] and "person_facts" not in evidence
        assert not any(span in system for span in FACTS)
    finally:
        other.close()


def test_a_research_turn_keeps_no_fact_and_shows_none(tmp_path):
    config = RuntimeConfig(research_mode=True, data_dir=str(tmp_path / "data"))
    path = str(tmp_path / "memory.db")
    backend = model()
    pipe = CognitivePipeline(backend, db_path=path, runtime_config=config,
                             message_reader=ScriptedReader({INTRO: introduced(), LATER: plain(LATER)}))
    try:
        for message in (INTRO, LATER):
            pipe.process(message, "robin")
        assert not [item for item in pipe.semantic_memory.recent(limit=50) if item.kind == PERSON_FACT]
        assert all("What This Person Has Told You" not in system for system, _ in backend.calls)
    finally:
        pipe.close()


# ---------------------------------------------------------------------------
# Memory wipe
# ---------------------------------------------------------------------------


@pytest.fixture
def served(monkeypatch, tmp_path):
    """The web app over one scripted model, with what it was given."""
    from config.loader import reset_config

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "admin_state.json").write_text(json.dumps({"setup_completed": True}), encoding="utf-8")
    path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(data_dir), owner_token=TEST_OWNER_TOKEN).write_yaml(str(path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(path))
    monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
    backend = model("Good to know.", *(f"Remark number {number}." for number in range(40)))
    monkeypatch.setattr(interface_api, "create_llm_backend", lambda _config: backend)
    reset_config()
    set_pipeline(None)
    set_session_manager(None)
    yield TestClient(app, headers=owner_headers(TEST_OWNER_TOKEN)), backend, data_dir
    set_session_manager(None)
    set_pipeline(None)
    reset_config()


@pytest.mark.parametrize("via", ["admin", "v1"])
def test_facts_and_preferences_outlive_a_session_and_not_a_memory_wipe(served, via):
    client, backend, data_dir = served
    introduction = backend.readings
    wanted = reading(conversation(WISH), lasting=facts("tell the time in words", kind="preference"))
    backend.readings = lambda text: wanted if text == WISH else introduction(text)
    told = ["preference: User preference: tell the time in words", *(f"person fact: {span}" for span in FACTS)]

    def says(person, message):
        assert client.post("/v1/chat", json={"message": message, "user_id": person}).status_code == 200
        return told_section(shown_to(backend)[0])

    def ends(person):
        assert client.post("/v1/sessions/end", json={"user_id": person}).status_code == 200

    for person in ("alice", "bob"):
        says(person, INTRO)
        says(person, WISH)
        ends(person)
        assert says(person, LATER) == told
    if via == "admin":
        response = client.post("/admin/users/delete", json={
            "platform": "web", "user_id": "alice", "confirmation": "DELETE web:alice"})
    else:
        response = client.delete("/v1/users/web/alice")
    assert response.status_code == 200 and response.json()["complete"] is True
    assert not (data_dir / "web_alice").exists()
    assert says("alice", LATER) == []
    assert PERSON_FACT not in client.get("/v1/memory/semantic", params={"user_id": "alice", "query": "clocks"}).text
    assert PERSON_FACT in client.get("/v1/memory/semantic", params={"user_id": "bob", "query": "clocks"}).text
    assert says("bob", LATER) == told
