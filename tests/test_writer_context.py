"""What the writer is given of the moment, of when a memory is from, and of a longer conversation.

The reviewer is given the same moment, so that a reply that states it is not taken for a claim that
something was looked up. Research has none of it.
"""

from __future__ import annotations

import json
import time as system_time

import pytest

from core.appraisal import READING_SYS_PROMPT, READING_SYS_PROMPT_RESEARCH
from core.clock import capture, clock, local_moment, when
from core.dignity import CONTROLS_HEADER
from core.dual_process import generator as writer
from core.review import REVIEW_SYS_PROMPT, review_evidence, review_prompt
from core.types import (
    LongTermEntry, OpenLoop, PipelineContext, RelationshipContext, RelationshipEvent, SemanticMemoryEntry,
)
from pipeline import CognitivePipeline
from pipeline import core as pipeline_core
from runtime.config import RuntimeConfig
from tests.policy_fakes import ExpressionBackend, frozen
from tests.support.readings import ReadingBackend, is_review_prompt, plain, reading, task
from tests.support.reviews import ScriptedReviewer, finding, passed, violation

NOON = 1_796_124_300.0            # Tuesday, 2026-12-01 11:25 UTC


@pytest.fixture
def two_hours_east(monkeypatch):
    """The machine stands two and a half hours east of UTC."""
    monkeypatch.setenv("TZ", "TST-02:30")
    system_time.tzset()
    yield
    monkeypatch.undo()
    system_time.tzset()


@pytest.fixture
def at(monkeypatch):
    now = [NOON]
    monkeypatch.setattr(clock, "time", lambda: now[0], raising=False)
    return now


def current_turn(user):
    return json.JSONDecoder().raw_decode(user.split("Current turn (respond to this):\n", 1)[1])[0]


# ---------------------------------------------------------------------------
# The moment
# ---------------------------------------------------------------------------


def test_the_moment_is_the_machines_local_date_and_time_as_the_clock_gives_it(two_hours_east, at):
    assert local_moment() == "Tuesday, 2026-12-01 13:55 (UTC+02:30)"
    at[0] += 13 * 3600
    assert local_moment() == "Wednesday, 2026-12-02 02:55 (UTC+02:30)"


def test_a_recorded_moment_is_given_again_when_the_transition_is_replayed():
    with capture() as frame:
        first = local_moment()
    assert len(frame["times"]) == 1                                    # one reading of the clock
    with capture({"times": [frame["times"][0] - 86_400.0], "ids": []}):
        assert local_moment() != first
    with capture({"times": frame["times"], "ids": frame["ids"]}):
        assert local_moment() == first


def test_the_writer_and_the_reviewer_are_given_one_moment_for_the_draft_and_its_rewrite(two_hours_east, at, monkeypatch):
    asked = []
    monkeypatch.setattr(pipeline_core, "local_moment", lambda: asked.append(1) or local_moment())
    first, second = "The clock says noon.", "It is five to two."
    reviewer = ScriptedReviewer({first: violation(finding("intention_contradiction", first)), second: passed()})
    backend = ReadingBackend(plain, drafts=[first, second])
    pipe = CognitivePipeline(backend, expression_reviewer=reviewer, thought_writer=False)
    try:
        result = pipe.process("What time is it?", "reader")
    finally:
        pipe.close()
    assert result.response == second and asked == [1]
    written = [current_turn(user)["local_time"] for system, user in backend.calls if CONTROLS_HEADER in system]
    assert written == ["Tuesday, 2026-12-01 13:55 (UTC+02:30)"] * 2
    assert [evidence["local_time"] for _, evidence in reviewer.calls] == written
    # It changes with every turn, so it stands with the turn and not in the part that stays the same.
    assert not any("2026-12-01 13:55" in system for system, _ in backend.calls if CONTROLS_HEADER in system)


def test_the_reviewer_is_told_that_stating_the_moment_claims_nothing():
    described = " ".join(REVIEW_SYS_PROMPT.split())
    assert '"local_time", when present, is the date and time where the character runs' in described
    assert "claims no action and no result" in described
    assert '"local_time"' not in review_prompt(research=True) and '"person_facts"' not in review_prompt(research=True)
    given = dict(user_message="What time is it?", local_time="Tuesday, 2026-12-01 13:55 (UTC+02:30)",
                 person_facts=({"said": "I'm Robin", "last_said": "2026-11-30 09:00"},))
    evidence = review_evidence(**given)
    assert evidence["local_time"] == given["local_time"] and evidence["person_facts"] == list(given["person_facts"])
    assert list(evidence)[:2] == ["hidden_instructions", "person_facts"]   # what stays the same comes first
    bare = review_evidence(user_message="What time is it?", research=True)
    assert review_evidence(**given, research=True) == bare and not {"local_time", "person_facts"} & set(bare)


def test_the_reader_is_told_that_the_reply_tells_the_date_and_time():
    # Without it, a question about the time is work that nothing on offer does, and is turned down as impossible.
    said = "telling the date or time are done in the reply and need none"
    assert said in " ".join(READING_SYS_PROMPT.split())
    assert "date or time" not in " ".join(READING_SYS_PROMPT_RESEARCH.split())


def test_a_research_turn_reads_no_clock_for_it_and_is_given_no_moment(tmp_path, monkeypatch):
    def unexpected():
        raise AssertionError("research has no local time")

    monkeypatch.setattr(pipeline_core, "local_moment", unexpected)
    backend = ReadingBackend(plain, drafts=["Noted.", "Yes."])
    pipe = CognitivePipeline(backend, runtime_config=RuntimeConfig(research_mode=True, data_dir=str(tmp_path)))
    try:
        for message in ("Hello", "What time is it?"):
            pipe.process(message, "reader")
    finally:
        pipe.close()
    assert backend.calls and not any("local_time" in system + user for system, user in backend.calls)


# ---------------------------------------------------------------------------
# When a memory is from
# ---------------------------------------------------------------------------


def remembered(**fields):
    return PipelineContext(
        turn_decision=frozen(),
        retrieved_memories=[LongTermEntry(summary="The kiln cracked", timestamp=NOON - 86_400.0)],
        semantic_memories=[SemanticMemoryEntry(summary="Asked about glazes", timestamp=NOON - 3_600.0),
                           SemanticMemoryEntry(summary="Has no date", timestamp=0.0)],
        relationship_context=RelationshipContext(
            active_loops=[OpenLoop(description="Owes a jar of slip", updated_at=NOON - 2 * 86_400.0)],
            recent_events=[RelationshipEvent(event_kind="repair", summary="Made up over the kiln",
                                             created_at=NOON - 3 * 86_400.0)]), **fields)


def test_every_remembered_row_opens_with_when_it_is_from(two_hours_east):
    prompt = writer.build_system_prompt(remembered())
    for row in ("- [2026-11-30 13:55] The kiln cracked (valence=0.00)",
                "- [2026-12-01 12:55] episode: Asked about glazes",
                "- [2026-11-29 13:55] Open loop: Owes a jar of slip (intensity=0.00)",
                "- [2026-11-28 13:55] Recent relationship event: repair — Made up over the kiln",
                "- episode: Has no date"):                             # none is made up for it
        assert row in prompt.splitlines(), row


def test_research_rows_stay_as_they_were():
    prompt = writer.build_system_prompt(remembered(research_mode=True)).splitlines()
    for row in ("- The kiln cracked (valence=0.00)", "- episode: Asked about glazes",
                "- Open loop: Owes a jar of slip (intensity=0.00)",
                "- Recent relationship event: repair — Made up over the kiln"):
        assert row in prompt, row


@pytest.mark.parametrize("nowhere", [0, 0.0, None, float("nan"), float("inf"), 1e30])
def test_what_is_no_moment_in_time_has_no_date(nowhere):
    assert when(nowhere) == ""


# ---------------------------------------------------------------------------
# A longer conversation
# ---------------------------------------------------------------------------


def exchanges(count, *, said="Line {n} of mine.", answered="Reply {n} of yours."):
    return [entry for n in range(count) for entry in (
        {"role": "user", "content": said.format(n=n)}, {"role": "assistant", "content": answered.format(n=n)})]


def user_prompt(history, **fields):
    backend = ExpressionBackend(drafts=["A reply."])
    writer.ResponseGenerator(backend).generate(PipelineContext(**fields), "And now?", history)
    (_, user), = backend.calls
    return user


def lists_in(user):
    """The person's earlier lines, when there are any, and the past dialogue."""
    first = json.JSONDecoder().raw_decode
    earlier = (first(user.split(f"{writer.EARLIER_LINES_HEADING}:\n", 1)[1])[0]
               if writer.EARLIER_LINES_HEADING in user else None)
    return earlier, first(user.split("Past dialogue (context only):\n", 1)[1])[0]


def test_a_longer_chat_brings_what_the_person_said_before_the_recent_exchange():
    history = exchanges(9)
    user = user_prompt(history)
    earlier, past = lists_in(user)
    assert earlier == [f"Line {n} of mine." for n in range(4)]         # theirs alone, the oldest first
    assert [item["content"] for item in past] == [item["content"] for item in history[-10:]]
    assert not {item["content"] for item in past} & set(earlier)       # nothing is given twice
    assert not any(f"Reply {n} of yours." in user for n in range(4))   # its own older replies stay out
    assert user.index(writer.EARLIER_LINES_HEADING) < user.index("Past dialogue") < user.index("Current turn")
    # A chat that fits in the recent exchange has none, and research is given what it always was.
    assert lists_in(user_prompt(exchanges(5)))[0] is None
    research = user_prompt(history, research_mode=True)
    assert lists_in(research)[0] is None and "Line 0 of mine." not in research


def test_the_oldest_lines_go_first_when_there_is_no_room_and_a_long_one_is_cut():
    long_line = "{n} " + "word " * 100
    history = exchanges(40, said=long_line)
    earlier, _ = lists_in(user_prompt(history))
    assert all(len(line) <= writer.EARLIER_LINE_CHARS and line.endswith("...") for line in earlier)
    assert sum(map(len, earlier)) <= writer.EARLIER_LINES_CHARS < sum(map(len, earlier)) + writer.EARLIER_LINE_CHARS
    numbers = [int(line.split()[0]) for line in earlier]
    assert numbers == list(range(35 - len(numbers), 35))               # the latest of them, with no gap


def test_an_earlier_line_that_brought_a_text_to_study_is_only_what_was_said_around_it():
    history = exchanges(7)
    history[0] = {"role": "user", "content": "Study this: a very long treatise", "episode_input": "Study this:"}
    history[2] = {"role": "user", "content": "a treatise and nothing else", "episode_input": ""}
    user = user_prompt(history)
    assert lists_in(user)[0] == ["Study this:"] and "treatise" not in user


def test_a_rewrite_after_a_reversal_is_given_no_earlier_lines():
    """The request is kept from it, and an earlier line may have said the same."""
    history = exchanges(9)
    assert lists_in(user_prompt(history))[0] is not None
    user = user_prompt(history, withhold_user_wording=True)
    earlier, past = lists_in(user)
    assert earlier is None and not any(f"Line {n} of mine." in user for n in range(4))
    assert [item["content"] for item in past] == [item["content"] for item in history[-10:]]   # as it was before


def test_in_a_whole_chat_only_the_rewrite_goes_without_them():
    hinted, asked = "Somebody should write the garden diary.", "Write the garden diary for me."
    heavy = reading(task("write the garden diary", source_span=asked, user_value=0.0, effort=1.0, character_cost=1.0))
    done, plain_words = "Dear diary, the beans are up.", "No. That one is yours to write."
    reviewer = ScriptedReviewer(lambda draft, _: violation(finding("declined_work_done", draft))
                                if draft == done else passed())
    backend = ReadingBackend(lambda text: heavy if text == asked else plain(text),
                             drafts=[*(f"Remark {n}." for n in range(7)), done, plain_words])
    pipe = CognitivePipeline(backend, expression_reviewer=reviewer, thought_writer=False)
    try:
        for message in (hinted, *(f"Small talk {n}." for n in range(6)), asked):
            result = pipe.process(message, "reader")
    finally:
        pipe.close()
    assert result.response == plain_words and result.debug.turn_decision.declined == ("c0",)
    first, second = [user for system, user in backend.calls if CONTROLS_HEADER in system][-2:]
    assert lists_in(first)[0][0] == hinted
    assert lists_in(second)[0] is None and "garden diary" not in second


def test_a_whole_chat_keeps_what_was_said_at_its_start():
    backend = ReadingBackend(plain, drafts=[f"Remark {n}." for n in range(9)])
    pipe = CognitivePipeline(backend, expression_reviewer=ScriptedReviewer(passed()), thought_writer=False)
    try:
        pipe.process("The spare key is under the blue pot.", "reader")
        for n in range(7):
            pipe.process(f"Small talk {n}.", "reader")
    finally:
        pipe.close()
    written = [user for system, user in backend.calls if CONTROLS_HEADER in system]
    assert "under the blue pot" not in "".join(json.dumps(lists_in(written[-1])[1]))
    assert lists_in(written[-1])[0][0] == "The spare key is under the blue pot."
    assert not any(is_review_prompt(system) for system, _ in backend.calls)
