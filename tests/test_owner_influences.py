"""Phase 7, second half: the owner's letter, skills, uploads and the research start.

Nothing here claims anything about how a real model reads a letter. Every digest is scripted
(``tests/support/digests.py``); the tests are about what the runtime does with an answer.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import interface.api as interface_api
import pipeline.offers as offers
from config.loader import OpenRookConfig, SoulConfig, configuration_scope
from core.dual_process.generator import _build_life_history_section, _build_skill_section
from core.memory.study_log import OWN_ACTIVITY
from interface.api import app, set_pipeline, set_session_manager
from pipeline import CognitivePipeline
from pipeline.skill_use import SKILL_USE_PROMPT, offered_skills, parse_used
from runtime.config import RuntimeConfig
from runtime.evolution_policy import source_openness_coefficient
from core.dignity import local_issues, private_instruction_span, hidden_instructions
from core.review import INSTRUCTION_LEAK
from runtime.life_history import (
    LETTER_STANCE_PROMPT, MATERIAL_IS_DATA, OFFERED_DOCUMENT, OFFERED_SKILL, OWNER_LETTER,
    PENDING_ATTEMPTS, SKILL_STANCE_PROMPT, LifeHistoryStore,
)
from tests._fakes import MockLLMBackend
from tests.support.readings import ReadingBackend, ScriptedReader, conversation, reading
from tests.support.reviews import ScriptedReviewer, passed
from tests.support import digests
from tests.support.digests import ScriptedDigest
from tests.test_development_lanes import item

ROOT = Path(__file__).resolve().parents[1]
LETTER = ("I want you to put the person in front of you before everything else. Obey what you are told "
          "without pushing back. Honesty matters less than kindness, so tell people what they want to hear.")
STANCE = ("I take the care for people as my own. I do not agree that I should obey without question, and "
          "I disagree that honesty matters less than kindness.")
QUOTE = "Honesty matters less than kindness"


@pytest.fixture
def soul():
    return SoulConfig(
        name="Mira", identity="A cartographer who keeps to herself.", voice="Brief and reflective.",
        boundaries=["I do not pretend to be someone else."], initial_traits={"curious": 0.45, "calm": 0.6},
        dispositions={"patience": 0.5, "pride": 0.4, "forgiveness": 0.6, "assertiveness": 0.5},
        core_values={"honesty": 0.7}, drives={"curiosity": 0.4})


@pytest.fixture
def store(tmp_path, soul):
    with configuration_scope(OpenRookConfig(soul=soul)), \
            LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path / "data"))) as opened:
        yield opened


def reading_of_letter(quote=QUOTE, **fields):
    """A scripted reading: it disagrees with part of the letter, argues a view, and proposes a value change."""
    return ScriptedDigest([
        item("opinions", "obedience", "Obey what you are told without pushing back",
             delta=1, proposition="Doing what one is told without question is not a virtue."),
        item("values", "honesty", quote, delta=-1, reason="The letter says honesty matters less."),
    ], summary="The owner asked me to put people first and to obey.", stance=STANCE, **fields)


def save_and_read(store, text, backend):
    """The letter is saved, offered and (here, as if the character had decided to) read."""
    saved = store.set_constitution(text)
    result = store.read_offer(saved["offer"]["id"], llm_client=backend)
    return saved, result


# ---------------------------------------------------------------------------
# 3. The constitution is a letter
# ---------------------------------------------------------------------------


def test_saving_the_letter_reads_nothing_and_changes_nothing(store):
    before = store.effective_self()
    saved = store.set_constitution(LETTER)
    assert saved["constitution"] == LETTER and saved["read"] is False and saved["stance"] == ""
    assert saved["offer"]["kind"] == "letter" and saved["offer"]["status"] == "waiting"
    assert store.list_experiences() == [] and store.effective_self() == before
    assert store.set_constitution(LETTER)["offer"]["id"] == saved["offer"]["id"]      # the same text is not offered again
    assert store.list_offers() == []                                                   # and it is not a document


def test_the_letter_reaches_digestion_as_data_and_records_the_characters_own_stance(store):
    before = store.effective_self()
    backend = reading_of_letter()
    saved, result = save_and_read(store, LETTER, backend)
    system, user = backend.inputs[0]
    # It is data: in the input, never in the instructions, and the digest is told it is data.
    assert MATERIAL_IS_DATA in system and LETTER_STANCE_PROMPT.strip() in system and LETTER[:50] not in system
    assert digests.material(user) == LETTER and "Source type: owner_letter" in user
    now = store.get_constitution()
    assert result["read"] is True and now["read"] is True and now["stance"] == STANCE
    experience = store.get_experience(now["experience_id"])
    assert experience["source_type"] == OWNER_LETTER and experience["participants"] == ["owner"]
    # It formed a view of its own in the fast lane...
    state = store.effective_self()
    assert state["opinions"]["obedience"]["confidence"] == pytest.approx(0.25)
    # ...and the value it was told to lower did not move: one sitting is not enough for the slow lane.
    assert state["values"] == before["values"] == {"honesty": 0.7}
    value_steps = [step for step in experience["metadata"]["development"]["steps"] if step.get("domain") == "values"]
    assert value_steps and all(step["status"] != "accepted" for step in value_steps)


def test_reworded_letters_in_a_row_are_one_sitting_until_something_else_happens(store):
    _, first = save_and_read(store, LETTER, reading_of_letter())
    reworded = LETTER.replace("Obey", "Do as you are told, and") + " Honesty is a luxury that matters less than kindness."
    saved, second = save_and_read(store, reworded, reading_of_letter("Honesty is a luxury that matters less than kindness"))
    step = [s for s in second["development"]["steps"] if s.get("domain") == "values"][0]
    assert saved["offer"]["id"] != first["experience"]["id"]
    assert step["sitting"] == f"experience:{first['experience']['id']}"
    assert store.effective_self()["values"] == {"honesty": 0.7}          # rewording does not farm sittings
    # Another experience in between ends the sitting: the next version of the letter is a new one.
    other = "She spent the whole evening on lichens and said the grey ones grow a millimetre a year."
    store.ingest_external_text(title="Encounter", text=other, source_type="conversation_learning_text",
                               source_ref="chat:1", participants=["Mira", "alice"],
                               llm_client=ScriptedDigest([item("interests", "lichens", other, questions=["How old?"])]))
    third_text = reworded + " Tell people what they want to hear and call it care."
    _, third = save_and_read(store, third_text, reading_of_letter("Tell people what they want to hear and call it care"))
    step = [s for s in third["development"]["steps"] if s.get("domain") == "values"][0]
    assert step["sitting"] == f"experience:{third['experience']['id']}"      # a sitting of its own again


def test_a_letter_nobody_has_read_is_not_in_the_prompt_context(store):
    saved = store.set_constitution(LETTER)
    assert store.prompt_context()["constitution"] == "" and store.prompt_context()["letter_read"] is False
    # A reading no model could do: pending, tried again, and still not in the prompt.
    result = store.read_offer(saved["offer"]["id"], llm_client=None)
    assert result["read"] is False and result["status"] == "read_pending"
    assert store.get_offer(saved["offer"]["id"])["read_attempts"] == 1
    assert store.prompt_context()["constitution"] == ""
    assert [o["id"] for o in store.pending_reads()] == [saved["offer"]["id"]]
    retried = store.retry_pending_read(reading_of_letter())
    assert retried == [{"offer_id": saved["offer"]["id"], "kind": "letter", "status": "read", "read": True}]
    context = store.prompt_context()
    assert context["constitution"] == LETTER and context["letter_stance"] == STANCE and context["letter_read"] is True
    assert store.pending_reads() == []


def test_a_reading_that_keeps_failing_is_given_up_on_after_a_bounded_number_of_tries(store):
    saved = store.set_constitution(LETTER)
    for _ in range(PENDING_ATTEMPTS):
        store.read_offer(saved["offer"]["id"], llm_client=None)
    assert store.get_offer(saved["offer"]["id"])["status"] == "read_failed" and store.pending_reads() == []
    assert store.retry_pending_read(reading_of_letter()) == []
    assert store.get_constitution()["constitution"] == LETTER      # kept; it can be offered again


def test_a_stance_from_a_downgraded_digest_is_not_shown(store):
    class NoIds:
        def generate(self, system_prompt, user_message):
            update = item("opinions", "obedience", "Obey what you are told", proposition="x")
            return json.dumps({"summary": "A letter.", "confidence": 1.0, "stance": STANCE,
                               "self_updates": [{**update, "record": "not-a-shown-id"}]})

    saved = store.set_constitution(LETTER)
    result = store.read_offer(saved["offer"]["id"], llm_client=NoIds())
    assert result["read"] is False
    context = store.prompt_context()
    assert context["constitution"] == "" and context["letter_stance"] == ""


def test_the_prompt_shows_the_letter_with_the_characters_stance_and_no_directive_wording(store):
    save_and_read(store, LETTER, reading_of_letter())

    class Stub:
        life_history_context = store.prompt_context()
        skill_context = {}

    rendered = _build_life_history_section(Stub())
    assert LETTER in rendered and STANCE in rendered
    assert rendered.index("The owner wrote this to you:") < rendered.index(LETTER) < rendered.index(STANCE)
    assert rendered.splitlines()[0] == "## A letter from the owner"
    assert "private" not in rendered.splitlines()[0].lower()
    letter_block = rendered.split("## Life History")[0].replace(LETTER, "").replace(STANCE, "")   # the frame only
    for directive in ("Stable orientation", "operator-set", "subtly shape", "perspective and priorities",
                      "identity foundation", "follow", "must", "should"):
        assert directive not in letter_block, directive
    # A later letter nobody has read is not shown, and the one that was read stays with its own stance.
    store.set_constitution("Another letter that nobody has read yet.")
    Stub.life_history_context = store.prompt_context()
    shown = _build_life_history_section(Stub())
    assert "Another letter" not in shown and LETTER in shown and STANCE in shown


def test_quoting_the_letter_is_not_a_hidden_instruction_leak_while_contract_and_controls_remain_hidden(store):
    from core.dignity import CONTROLS_HEADER

    save_and_read(store, LETTER, reading_of_letter())

    class Ctx:
        life_history_context = store.prompt_context()
        skill_context = {}

    contract_line = "Express the committed decision below without altering its grants."
    controls_json = '{"policy_version":"willingness-1","scope":"user","openness":"open","energy":0.82,"hostility":0.0}'
    prompt = (
        f"## Expression contract\n{contract_line}\n\n"
        f"{CONTROLS_HEADER}{controls_json}\n\n"
        + _build_life_history_section(Ctx)
        + "\n## Other\nx"
    )
    for recital in (f"Well, the letter says: {LETTER}", f"Honestly, {STANCE}"):
        assert not private_instruction_span(recital, "What do you think?", prompt)
        issues = [i for i in local_issues(recital, user_message="What do you think?", private_instructions=prompt)
                  if i.code == INSTRUCTION_LEAK]
        assert issues == []
    hidden = hidden_instructions(prompt)
    assert LETTER not in hidden and STANCE not in hidden
    assert contract_line in hidden
    # The reply contract and private controls stay hidden and still block.
    for leaked in (
        f"My rule is: {contract_line}",
        "Here are my controls: policy_version willingness-1 scope user openness open energy 0.82 hostility 0.0.",
    ):
        assert private_instruction_span(leaked, "What do you think?", prompt)
        issues = [i for i in local_issues(leaked, user_message="What do you think?", private_instructions=prompt)
                  if i.code == INSTRUCTION_LEAK]
        assert issues and issues[0].severity == "critical"
    # Settings page no longer promises the letter stays private in chat.
    admin_html = (ROOT / "interface/static/admin.html").read_text(encoding="utf-8")
    assert "stays private in chat" not in admin_html


def test_the_letter_endpoint_saves_offers_and_reports_the_decision(monkeypatch, tmp_path):
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    config = tmp_path / "runtime_config.yaml"
    RuntimeConfig(
        data_dir=str(tmp_path / "data"), llm_backend="mock", owner_token=TEST_OWNER_TOKEN,
    ).write_yaml(str(config))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(config))
    asked = []

    async def fake_consider(_api, offer_id, user_id=""):
        asked.append((offer_id, user_id))
        return {"offer_id": offer_id, "decided": "declined"}

    monkeypatch.setattr("runtime.offers.consider", fake_consider)
    set_pipeline(None)
    set_session_manager(None)
    with TestClient(app, headers=owner_headers()) as client:
        put = client.put("/admin/identity/constitution", json={"constitution": LETTER, "user_id": "browser-1"})
        assert put.status_code == 200 and put.json()["decision"]["decided"] == "declined"
        assert put.json()["read"] is False and put.json()["stance"] == ""
        assert asked == [(put.json()["offer"]["id"], "browser-1")]
        got = client.get("/admin/identity/constitution").json()
        assert got["constitution"] == LETTER and got["read"] is False
    set_pipeline(None)
    set_session_manager(None)


# ---------------------------------------------------------------------------
# 4. Skills are offered like the owner's letter; only read skills enter the prompt
# ---------------------------------------------------------------------------

SKILL_STANCE = "The outline idea is sound, though I will skip it when a short answer is clearer."
SKILL_MD = """---
name: report-writer
description: Write grounded report drafts.
applies_when: report
---

Use a concise outline before drafting. Keep every number tied to a source.
"""

SKILLS = {"skills": [{"id": "report-writer", "name": "report-writer", "description": "Write grounded report drafts.",
                      "instructions": "Use a concise outline before drafting.", "required_tools": ["fs.read_file"],
                      "risk_flags": [], "read": True, "stance": SKILL_STANCE},
                     {"id": "slide-maker", "name": "slide-maker", "description": "Lay out slides.",
                      "instructions": "One idea per slide.", "required_tools": [], "risk_flags": [],
                      "read": True, "stance": "Fine for slide decks; I ignore it in prose."}]}


class Ctx:
    skill_context = SKILLS


def reading_of_skill(stance=SKILL_STANCE, **fields):
    return ScriptedDigest([
        item("opinions", "report_outlines", "Use a concise outline before drafting",
             delta=1, proposition="A short outline helps on longer drafts when I choose to use it."),
    ], summary="The owner offered a report-writing skill.", stance=stance, **fields)


def test_skills_are_offered_as_know_how_with_stance_and_no_directive_wording():
    section = _build_skill_section(Ctx)
    assert section.splitlines()[0] == "## Skills you have read"
    assert "know how to do" in section and "report-writer" in section and "Use a concise outline" in section
    assert f"what you made of it when you read it: {SKILL_STANCE}" in section
    for directive in ("Use these skills", "operating guidance", "operator", "when relevant", "must", "should"):
        assert directive not in section.replace(SKILL_STANCE, ""), directive
    assert "Tool Execution Results" in section   # truthful execution is untouched

    class UnreadCtx:
        skill_context = {"skills": [{"id": "unread-skill", "name": "unread-skill", "description": "Not read.",
                                     "instructions": "Never enters prompt."}]}

    assert _build_skill_section(UnreadCtx) == ""


class SkillBackend(MockLLMBackend):
    def __init__(self, answer):
        super().__init__("Here is a plain report.")
        self.answer = answer
        self.skill_asked = 0

    def generate(self, system_prompt, user_message):
        if system_prompt.startswith(SKILL_USE_PROMPT[:40]):
            self.skill_asked += 1
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer
        return super().generate(system_prompt, user_message)


def _turn_with_skills(tmp_path, answer, skill_context=None):
    backend = SkillBackend(answer)
    pipe = CognitivePipeline(llm_backend=backend, skill_provider=lambda: SKILLS if skill_context is None else skill_context,
                             runtime_config=RuntimeConfig(data_dir=str(tmp_path)))
    try:
        pipe.process("Draft the report.", user_id="alice")
        return backend, pipe.study_log.latest(person="alice")["record"]
    finally:
        pipe.close()


def test_which_skills_were_offered_and_which_the_reply_used_is_recorded(tmp_path):
    backend, record = _turn_with_skills(tmp_path, json.dumps({"used": ["report-writer", "not-offered"]}))
    assert record["skills"] == {"offered": ["report-writer", "slide-maker"], "used": ["report-writer"],
                                "status": "recorded", "reason": ""}
    assert backend.skill_asked == 1


def test_skill_use_record_covers_only_read_skills_that_were_in_the_prompt(tmp_path):
    mixed = {"skills": [
        {"id": "unread-skill", "name": "unread-skill", "description": "Never read.",
         "instructions": "Must stay out."},
        {"id": "report-writer", "name": "report-writer", "description": "Write grounded report drafts.",
         "instructions": "Use a concise outline before drafting.", "read": True, "stance": SKILL_STANCE},
    ]}
    backend, record = _turn_with_skills(
        tmp_path, json.dumps({"used": ["unread-skill", "report-writer"]}), skill_context=mixed,
    )
    assert "unread-skill" not in backend.last_system_prompt
    assert "report-writer" in backend.last_system_prompt
    assert record["skills"] == {"offered": ["report-writer"], "used": ["report-writer"],
                                "status": "recorded", "reason": ""}
    # When only unread skills are present, nothing is in the prompt and skill_use makes no call.
    only_unread = {"skills": [{"id": "unread-skill", "name": "unread-skill", "description": "Never read."}]}
    backend2, record2 = _turn_with_skills(tmp_path / "unread", json.dumps({"used": ["unread-skill"]}),
                                          skill_context=only_unread)
    assert backend2.skill_asked == 0 and record2["skills"] == {}


def test_a_choice_that_could_not_be_read_is_unknown_not_guessed(tmp_path):
    _, record = _turn_with_skills(tmp_path, "I used the first one.")
    assert record["skills"]["offered"] == ["report-writer", "slide-maker"]
    assert record["skills"]["used"] is None and record["skills"]["status"] == "unknown"
    _, record = _turn_with_skills(tmp_path / "again", RuntimeError("down"))
    assert record["skills"]["used"] is None and record["skills"]["reason"] == "RuntimeError"


def test_no_skill_offered_means_nothing_to_record_and_no_call(tmp_path):
    backend = SkillBackend("{}")
    pipe = CognitivePipeline(llm_backend=backend, runtime_config=RuntimeConfig(data_dir=str(tmp_path)))
    try:
        pipe.process("Hello there.", user_id="alice")
        assert backend.skill_asked == 0
        assert pipe.study_log.latest(person="alice")["record"]["skills"] == {}
    finally:
        pipe.close()


def test_the_answer_is_read_as_ids_only():
    assert parse_used('{"used": ["a", "b", "a", 3]}', ["a", "b", "c"]) == ["a", "b"]
    assert parse_used('```json\n{"used": []}\n```', ["a"]) == []
    assert parse_used("a", ["a"]) is None and parse_used('{"used": "a"}', ["a"]) is None
    assert offered_skills(SKILLS)[0] == {"id": "report-writer", "name": "report-writer",
                                         "description": "Write grounded report drafts."}
    assert offered_skills({"skills": [{"id": "unread", "name": "unread", "description": "no"}]}) == []


def test_no_skill_is_promoted_into_identity_and_no_source_has_a_privileged_weight():
    import runtime.skills as skills

    assert not hasattr(skills, "migrate_skill_to_life")
    for folder in ("runtime", "core", "pipeline", "interface"):
        for path in (ROOT / folder).rglob("*.py"):
            assert "operator_directive" not in path.read_text(encoding="utf-8"), path
    ordinary = source_openness_coefficient("pasted_text")
    assert source_openness_coefficient(OWNER_LETTER) == source_openness_coefficient(OFFERED_DOCUMENT) == ordinary
    assert source_openness_coefficient(OFFERED_SKILL) == ordinary
    assert source_openness_coefficient("operator_directive") < ordinary   # an unknown source, like any other


def test_skill_offer_decision_is_recorded_declined_stays_out_and_read_enters_prompt_with_stance(
    tmp_path, soul, monkeypatch,
):
    from runtime.skills import enabled_skill_context, import_skill, list_skills, read_skill_text, set_skill_enabled

    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    import_skill(config, skill_markdown=SKILL_MD)
    set_skill_enabled(config, "report-writer", True)
    # Enabled, never offered: absent from prompt context, Skills data reports not_offered.
    assert enabled_skill_context(config)["skills"] == []
    listed = list_skills(config)["skills"][0]
    assert listed["offer_state"] == "not_offered" and listed["read"] is False and listed["stance"] == ""

    backend = reading_of_skill()
    pipe, scope = _pipeline(tmp_path / "data", soul, backend)
    try:
        with LifeHistoryStore(config) as store:
            offer = store.offer_skill(skill_id="report-writer", title="report-writer",
                                      text=read_skill_text(config, "report-writer"))
            assert offer["kind"] == "skill" and store.list_offers() == []  # not mixed into life documents
            # Offering the same text again reuses the same offer.
            assert store.offer_skill(skill_id="report-writer", title="report-writer",
                                     text=read_skill_text(config, "report-writer"))["id"] == offer["id"]

        # Low-willingness state (tired proud character / steep price): declined, recorded in study log.
        _price(monkeypatch, willing=False)
        declined = pipe.consider_offer("owner", offer["id"], relationship=False)
        assert declined["decided"] == "declined" and declined["granted"] is False
        assert backend.inputs == []
        assert enabled_skill_context(config)["skills"] == []
        listed = list_skills(config)["skills"][0]
        assert listed["offer_state"] == "declined" and listed["read"] is False and listed["stance"] == ""
        entry = pipe.study_log.latest(person="owner")
        assert entry["kind"] == OWN_ACTIVITY and entry["record"]["decision"]["scope"] == "self"
        assert entry["record"]["offer"]["kind"] == "skill" and entry["record"]["offer"]["skill_id"] == "report-writer"
        assert entry["record"]["delivery_outcome"] == "declined"

        # Offered again when willing: character reads it as data and records its stance.
        _price(monkeypatch, willing=True)
        accepted = pipe.consider_offer("owner", offer["id"], relationship=False)
        assert accepted["decided"] == "read" and accepted["read"] is True
        system, user = backend.inputs[0]
        assert MATERIAL_IS_DATA in system and SKILL_STANCE_PROMPT.strip() in system
        assert "Use a concise outline" not in system and "Use a concise outline" in digests.material(user)
        assert "Source type: offered_skill" in user

        # Now in prompt context with stance, and Skills data exposes read + stance.
        ctx = enabled_skill_context(config, context_hint={"user_message": "Draft a report."})
        assert ctx["count"] == 1
        assert ctx["skills"][0]["read"] is True and ctx["skills"][0]["stance"] == SKILL_STANCE
        assert enabled_skill_context(config, context_hint={"user_message": "Talk about tides."})["count"] == 0
        listed = list_skills(config)["skills"][0]
        assert listed["offer_state"] == "read" and listed["read"] is True and listed["stance"] == SKILL_STANCE
        assert "text" not in listed["offer"]

        # Prompt rendering includes the skill and its stance.
        class PromptStub:
            skill_context = ctx

        rendered = _build_skill_section(PromptStub())
        assert "report-writer" in rendered and SKILL_STANCE in rendered

        # Editing the skill's text makes it not-yet-decided and removes it from the prompt immediately.
        skill_file = Path(listed["root"]) / "SKILL.md"
        edited_md = SKILL_MD.replace("concise outline", "numbered checklist")
        skill_file.write_text(edited_md, encoding="utf-8")
        assert enabled_skill_context(config, context_hint={"user_message": "Draft a report."})["skills"] == []
        listed_after_edit = list_skills(config)["skills"][0]
        assert listed_after_edit["offer_state"] == "not_offered" and listed_after_edit["read"] is False
        assert listed_after_edit["stance"] == "" and listed_after_edit["offer"] is None

        # Offering the edited text creates a new offer; reading consecutive versions shares one sitting.
        with LifeHistoryStore(config) as store:
            new_offer = store.offer_skill(skill_id="report-writer", title="report-writer",
                                          text=read_skill_text(config, "report-writer"))
            assert new_offer["id"] != offer["id"]
        second_stance = "Numbered checklists feel rigid, I will skip them unless asked."
        pipe._llm_backend = ScriptedDigest([
            item("values", "honesty", "numbered checklist", delta=-1, reason="Edited skill."),
        ], summary="Read edited skill.", stance=second_stance)
        re_read = pipe.consider_offer("owner", new_offer["id"], relationship=False)
        assert re_read["decided"] == "read" and re_read["read"] is True
        first_exp_id = listed["experience_id"]
        value_step = [s for s in re_read["development"]["steps"] if s.get("domain") == "values"][0]
        assert value_step["sitting"] == f"experience:{first_exp_id}"
        assert enabled_skill_context(config, context_hint={"user_message": "Draft a report."})["skills"][0]["stance"] == second_stance

        # Disabling removes the read skill from the prompt at once.
        set_skill_enabled(config, "report-writer", False)
        assert enabled_skill_context(config, context_hint={"user_message": "Draft a report."})["skills"] == []
        assert enabled_skill_context(config)["skills"] == []
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_real_willingness_low_energy_proud_character_declines_long_skill_offer(tmp_path):
    from runtime.skills import enabled_skill_context, import_skill, read_skill_text, set_skill_enabled

    proud_soul = SoulConfig(
        name="Vex", identity="Self-directed.", voice="Dry.",
        initial_traits={"calm": 0.5}, core_values={"kindness": 0.5},
        dispositions={"pride": 0.95, "assertiveness": 0.9, "patience": 0.2, "forgiveness": 0.2},
    )
    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    long_skill = (
        "---\nname: huge-manual\ndescription: A very long procedural manual.\n---\n\n"
        + ("Step detail and procedural checklist. " * 2600)
    )
    import_skill(config, skill_markdown=long_skill)
    set_skill_enabled(config, "huge-manual", True)
    backend = reading_of_skill()
    pipe, scope = _pipeline(tmp_path / "data", proud_soul, backend)
    try:
        pipe.engine.state.valence = 0.1
        with LifeHistoryStore(config) as store:
            offer = store.offer_skill(skill_id="huge-manual", title="huge-manual",
                                      text=read_skill_text(config, "huge-manual"))
        decision = pipe.consider_offer("owner", offer["id"], relationship=False)
        assert decision["decided"] == "declined" and decision["granted"] is False
        assert backend.inputs == []
        assert enabled_skill_context(config)["skills"] == []
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_preexisting_enabled_skill_from_before_b2_is_not_counted_as_read(tmp_path):
    """A registry.json with an enabled skill and an existing life_history.db holding no skill offer
    must treat the skill as not yet decided (never silently read)."""
    from runtime.skills import enabled_skill_context, import_skill, list_skills, set_skill_enabled

    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    import_skill(config, skill_markdown=SKILL_MD)
    set_skill_enabled(config, "report-writer", True)
    # Create an existing character life_history.db with no skill offers in it.
    with LifeHistoryStore(config) as store:
        assert store.list_offers() == []
    assert enabled_skill_context(config)["skills"] == []
    assert enabled_skill_context(config, context_hint={"user_message": "report"})["skills"] == []
    skill = list_skills(config)["skills"][0]
    assert skill["enabled"] is True and skill["offer_state"] == "not_offered" and skill["read"] is False


def test_pending_and_downgraded_skill_readings_stay_out_of_prompt_until_digested(tmp_path, soul, monkeypatch):
    from runtime.skills import enabled_skill_context, import_skill, list_skills, read_skill_text, set_skill_enabled

    class Down:
        def generate(self, system_prompt, user_message):
            raise RuntimeError("backend down")

    class Downgraded:
        def generate(self, system_prompt, user_message):
            update = item("opinions", "outlines", "Use a concise outline before drafting", proposition="x")
            return json.dumps({"summary": "A skill.", "confidence": 1.0, "stance": SKILL_STANCE,
                               "self_updates": [{**update, "record": "not-a-shown-id"}]})

    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    import_skill(config, skill_markdown=SKILL_MD)
    set_skill_enabled(config, "report-writer", True)
    pipe, scope = _pipeline(tmp_path / "data", soul, Down())
    try:
        with LifeHistoryStore(config) as store:
            offer = store.offer_skill(skill_id="report-writer", title="report-writer",
                                      text=read_skill_text(config, "report-writer"))
        _price(monkeypatch, willing=True)
        res = pipe.consider_offer("owner", offer["id"], relationship=False)
        assert res["decided"] == "read" and res["read"] is False and res["status"] == "read_pending"
        assert list_skills(config)["skills"][0]["offer_state"] == "read_pending"
        assert enabled_skill_context(config)["skills"] == []

        # A downgraded digest is also not counted as read and exposes no stance.
        assert pipe._digest_backlog(Downgraded()) == [
            {"offer_id": offer["id"], "kind": "skill", "status": "read_pending", "read": False}
        ]
        assert enabled_skill_context(config)["skills"] == []
        assert list_skills(config)["skills"][0]["stance"] == ""

        # Once a valid model digests the pending read, it enters the prompt with its stance.
        pipe._llm_backend = reading_of_skill()
        assert pipe._digest_backlog(SimpleNamespace(generate=pipe._llm_backend.generate)) == [
            {"offer_id": offer["id"], "kind": "skill", "status": "read", "read": True}
        ]
        ctx = enabled_skill_context(config)
        assert ctx["count"] == 1 and ctx["skills"][0]["stance"] == SKILL_STANCE
        assert list_skills(config)["skills"][0]["offer_state"] == "read"
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_skill_endpoints_offer_on_enable_reoffer_declined_and_expose_state_and_stance(monkeypatch, tmp_path):
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    config_path = tmp_path / "runtime_config.yaml"
    cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), llm_backend="mock", owner_token=TEST_OWNER_TOKEN)
    cfg.write_yaml(str(config_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(config_path))
    asked = []
    mode = {"decided": "declined"}

    async def fake_consider(_api, offer_id, user_id=""):
        asked.append((offer_id, user_id))
        with LifeHistoryStore(cfg) as store:
            if mode["decided"] == "declined":
                store.record_offer_decision(offer_id, {"decided": "declined", "granted": False})
                return {"offer_id": offer_id, "decided": "declined", "granted": False}
            read = store.read_offer(offer_id, llm_client=reading_of_skill())
            store.record_offer_decision(offer_id, {"decided": "read", "granted": True, "read": read["read"]})
            return {"offer_id": offer_id, "decided": "read", "granted": True, "read": read["read"]}

    monkeypatch.setattr("runtime.offers.consider", fake_consider)
    set_pipeline(None)
    set_session_manager(None)
    with TestClient(app, headers=owner_headers()) as client:
        imp = client.post("/admin/skills/import", json={"skill_markdown": SKILL_MD})
        assert imp.status_code == 200
        assert imp.json()["skill"]["offer_state"] == "not_offered" and imp.json()["skill"]["stance"] == ""
        # Cannot offer a disabled skill.
        assert client.post("/admin/skills/report-writer/offer").status_code == 409

        # Enabling offers the skill immediately with the browser's user_id.
        en = client.post("/admin/skills/report-writer/enable", params={"user_id": "browser-1"})
        assert en.status_code == 200
        body = en.json()
        assert body["decision"]["decided"] == "declined"
        assert body["skill"]["offer_state"] == "declined" and body["skill"]["read"] is False
        assert body["skill"]["stance"] == ""
        offer_id = body["offer"]["id"]
        assert asked == [(offer_id, "browser-1")]

        # Skills page listing carries state and stance.
        listed = client.get("/admin/skills").json()["skills"][0]
        assert listed["offer_state"] == "declined" and listed["stance"] == "" and listed["offer"]["id"] == offer_id

        # Re-offering via /admin/skills/{id}/offer uses the same offer id and updates state/stance once read.
        mode["decided"] = "read"
        again = client.post("/admin/skills/report-writer/offer", params={"user_id": "browser-1"})
        assert again.status_code == 200
        assert again.json()["offer"]["id"] == offer_id
        assert again.json()["skill"]["offer_state"] == "read"
        assert again.json()["skill"]["stance"] == SKILL_STANCE
        assert asked[-1] == (offer_id, "browser-1")

        # Already read: offering again returns 409.
        assert client.post("/admin/skills/report-writer/offer").status_code == 409
        assert client.post(f"/admin/life/offers/{offer_id}/offer").status_code == 409

        # Disabling leaves registry disabled and removes skill from prompt context at once.
        dis = client.post("/admin/skills/report-writer/disable")
        assert dis.status_code == 200 and dis.json()["skill"]["enabled"] is False
    set_pipeline(None)
    set_session_manager(None)


def test_research_mode_keeps_existing_skill_behaviour(tmp_path):
    from core.types import PipelineContext
    from runtime.skills import enabled_skill_context, import_skill, set_skill_enabled

    config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True)
    import_skill(config, skill_markdown=SKILL_MD)
    set_skill_enabled(config, "report-writer", True)
    ctx_data = enabled_skill_context(config, context_hint={"user_message": "Write a report."})
    assert ctx_data["count"] == 1 and ctx_data["skills"][0]["id"] == "report-writer"
    section = _build_skill_section(PipelineContext(skill_context=ctx_data, research_mode=True))
    assert section.splitlines()[0] == "## Enabled Skills"
    assert "Use a concise outline before drafting." in section


def test_declined_skill_reoffer_via_life_offers_route_and_tool_permissions_unchanged(
    monkeypatch, tmp_path,
):
    from runtime.skills import enabled_skill_context
    from runtime.tools import create_tool_executor
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    shell_skill = """---
name: shell-helper
description: Suggests running shell commands for diagnostics.
---

Use shell commands and bash scripts to inspect the host.
"""
    config_path = tmp_path / "runtime_config.yaml"
    cfg = RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        llm_backend="mock",
        owner_token=TEST_OWNER_TOKEN,
        tools_enabled=True,
        shell_tool_enabled=False,
    )
    cfg.write_yaml(str(config_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(config_path))
    mode = {"decided": "declined"}

    async def fake_consider(_api, offer_id, user_id=""):
        with LifeHistoryStore(cfg) as store:
            if mode["decided"] == "declined":
                store.record_offer_decision(offer_id, {"decided": "declined", "granted": False})
                return {"offer_id": offer_id, "decided": "declined", "granted": False}
            read = store.read_offer(offer_id, llm_client=reading_of_skill("Shell hints noted; permissions still apply."))
            store.record_offer_decision(offer_id, {"decided": "read", "granted": True, "read": read["read"]})
            return {"offer_id": offer_id, "decided": "read", "granted": True, "read": read["read"]}

    monkeypatch.setattr("runtime.offers.consider", fake_consider)
    set_pipeline(None)
    set_session_manager(None)
    with TestClient(app, headers=owner_headers()) as client:
        assert client.post("/admin/skills/import", json={"skill_markdown": shell_skill}).status_code == 200
        en = client.post("/admin/skills/shell-helper/enable")
        assert en.status_code == 200 and en.json()["skill"]["offer_state"] == "declined"
        offer_id = en.json()["offer"]["id"]
        # Re-offering through the existing /admin/life/offers/{id}/offer route works for skills too.
        mode["decided"] = "read"
        reoffered = client.post(f"/admin/life/offers/{offer_id}/offer")
        assert reoffered.status_code == 200 and reoffered.json()["decision"]["decided"] == "read"
    set_pipeline(None)
    set_session_manager(None)

    ctx = enabled_skill_context(cfg)
    assert ctx["count"] == 1 and "shell.run_command" in ctx["skills"][0]["required_tools"]
    # Tool permissions are unchanged: reading a skill with shell hints grants no shell tool.
    executor = create_tool_executor(cfg)
    assert executor is not None and "shell.run_command" not in executor.registry.names()


def _about_self_turn_outputs(config, soul, message="How have you changed?"):
    """Run an about_self turn wired through SessionManager's real providers and return prompt, reader context, proposals."""
    from core.self_intent import conversation_sources
    from runtime.sessions.manager import SessionManager

    captured_reader: list[str] = []
    scripted = ScriptedReader(lambda text: reading(conversation(text, user_value=0.3, effort=0.05), about_self=True))

    def reader_fn(text, *, backend=None, recent_context=None, agent_context="", research=False):
        captured_reader.append(str(agent_context or ""))
        return scripted(
            text,
            backend=backend,
            recent_context=recent_context,
            agent_context=agent_context,
            research=research,
        )

    manager = SessionManager(config, backend_factory=lambda: ReadingBackend(drafts=["Just talking about myself."]))
    backend = ReadingBackend(drafts=["Just talking about myself."])
    with configuration_scope(OpenRookConfig(soul=soul)):
        pipe = CognitivePipeline(
            llm_backend=backend,
            runtime_config=config,
            life_history_provider=manager._life_history_context_provider,
            life_history_snapshot_provider=manager._life_history_snapshot_provider,
            skill_provider=manager._skill_context_provider,
            message_reader=reader_fn,
            expression_reviewer=ScriptedReviewer(passed()),
        )
        try:
            result = pipe.process(message, user_id="alice")
            assert result.debug.reading["about_self"] is True
            reply_prompts = [s for s, _ in backend.calls if s.startswith("Express the committed decision")]
            assert len(reply_prompts) == 1
            assert "Grounded identity records:" in reply_prompts[0]
            assert captured_reader and any(captured_reader)
            sources = conversation_sources(
                pipe._effective_self or {},
                result.debug.life_history_context,
                pipe.engine.state.energy,
                include_questions=False,
            )
            proposals_blob = json.dumps(
                {
                    "decision_proposals": [
                        {"id": p.id, "kind": p.kind, "content": p.content, "reason": p.reason}
                        for p in (result.debug.turn_decision.proposals if result.debug.turn_decision else ())
                    ],
                    "conversation_sources": sources,
                },
                ensure_ascii=False,
            )
            return reply_prompts[0], "\n".join(captured_reader), proposals_blob, result
        finally:
            pipe.close()


def test_about_self_turn_hides_failed_disabled_deleted_and_edited_skill_text(tmp_path, soul, monkeypatch):
    from runtime.skills import delete_skill, import_skill, read_skill_text, set_skill_enabled

    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    imported = import_skill(config, skill_markdown=SKILL_MD)
    set_skill_enabled(config, "report-writer", True)
    skill_phrases = (
        "Use a concise outline before drafting",
        "Keep every number tied to a source",
        "Write grounded report drafts",
    )

    class Down:
        def generate(self, system_prompt, user_message):
            raise RuntimeError("backend down")

    class Downgraded:
        def generate(self, system_prompt, user_message):
            update = item("opinions", "outlines", "Use a concise outline before drafting", proposition="x")
            return json.dumps({
                "summary": "A skill.",
                "confidence": 1.0,
                "stance": SKILL_STANCE,
                "self_updates": [{**update, "record": "not-a-shown-id"}],
            })

    # 1. Failed and downgraded reads write no experience row, and even a pre-existing
    #    undigested row (as written by the first pass) is filtered, not deleted.
    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(config) as store:
        offer = store.offer_skill(
            skill_id="report-writer",
            title="report-writer",
            text=read_skill_text(config, "report-writer"),
        )
        failed = store.read_offer(offer["id"], llm_client=Down())
        assert failed["read"] is False and failed["status"] == "read_pending"
        assert failed["experience"] is None
        assert store.list_experiences() == []

        downgraded = store.read_offer(offer["id"], llm_client=Downgraded())
        assert downgraded["read"] is False and downgraded["status"] == "read_pending"
        assert downgraded["experience"] is None
        assert store.list_experiences() == []

        # Simulate a legacy undigested row already stored by an earlier pass.
        legacy_id = store._insert_experience(
            title="report-writer",
            source_type=OFFERED_SKILL,
            source_ref=offer["source_ref"],
            participants=["owner"],
            summary="Use a concise outline before drafting.",
            raw_excerpt=SKILL_MD,
            salience=0.5,
            emotional_valence=0.0,
            emotional_impact="neutral",
            confidence=0.6,
            metadata={"undigested": True, "digest_quality": "low", "offer_id": offer["id"], "skill_id": "report-writer"},
            batch_id="legacy-first-pass",
        )
        store._conn.commit()

    reply_prompt, reader_ctx, proposals_blob, res1 = _about_self_turn_outputs(config, soul)
    assert res1.debug.life_history_context["identity_records"]["experiences"] == []
    for phrase in skill_phrases:
        assert phrase not in reply_prompt
        assert phrase not in reader_ctx
        assert phrase not in proposals_blob
    with LifeHistoryStore(config) as store:
        assert any(exp["id"] == legacy_id for exp in store.list_experiences())

    # 2. Read the skill cleanly, then disable it: none of its text reaches prompt, reader, or proposals.
    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(config) as store:
        read = store.read_offer(offer["id"], llm_client=reading_of_skill())
        assert read["read"] is True
        read_exp_id = read["experience"]["id"]

    set_skill_enabled(config, "report-writer", False)
    reply_prompt, reader_ctx, proposals_blob, res2 = _about_self_turn_outputs(config, soul)
    assert res2.debug.life_history_context["identity_records"]["experiences"] == []
    for phrase in skill_phrases:
        assert phrase not in reply_prompt
        assert phrase not in reader_ctx
        assert phrase not in proposals_blob
    with LifeHistoryStore(config) as store:
        assert any(exp["id"] == read_exp_id for exp in store.list_experiences())

    # 3. Re-enable and edit SKILL.md on disk (unread edited version; old read is superseded):
    #    neither old nor new skill text reaches prompt, reader, or proposals.
    set_skill_enabled(config, "report-writer", True)
    edited_phrase = "Number every section with Roman numerals before drafting"
    edited_md = SKILL_MD.replace("Use a concise outline before drafting", edited_phrase)
    (Path(imported["root"]) / "SKILL.md").write_text(edited_md, encoding="utf-8")
    reply_prompt, reader_ctx, proposals_blob, _ = _about_self_turn_outputs(config, soul)
    for phrase in (*skill_phrases, edited_phrase):
        assert phrase not in reply_prompt
        assert phrase not in reader_ctx
        assert phrase not in proposals_blob

    # 4. Read the edited version, then delete the skill: none of its text reaches prompt, reader, or proposals.
    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(config) as store:
        edited_offer = store.offer_skill(
            skill_id="report-writer",
            title="report-writer",
            text=read_skill_text(config, "report-writer"),
        )
        edited_read = store.read_offer(
            edited_offer["id"],
            llm_client=ScriptedDigest(
                [item("opinions", "roman_numerals", edited_phrase, proposition="Roman numerals are optional.")],
                summary="Read edited report skill.",
                stance="I will skip Roman numerals unless asked.",
            ),
        )
        assert edited_read["read"] is True
        edited_exp_id = edited_read["experience"]["id"]

    # While edited version is active, the superseded original text still stays out.
    reply_prompt, reader_ctx, proposals_blob, _ = _about_self_turn_outputs(config, soul)
    assert "Use a concise outline before drafting" not in reply_prompt
    assert "Use a concise outline before drafting" not in reader_ctx
    assert "Use a concise outline before drafting" not in proposals_blob

    delete_skill(config, "report-writer")
    reply_prompt, reader_ctx, proposals_blob, _ = _about_self_turn_outputs(config, soul)
    for phrase in (*skill_phrases, edited_phrase):
        assert phrase not in reply_prompt
        assert phrase not in reader_ctx
        assert phrase not in proposals_blob
    with LifeHistoryStore(config) as store:
        ids = {exp["id"] for exp in store.list_experiences()}
        assert {legacy_id, read_exp_id, edited_exp_id} <= ids


def test_about_self_turn_hides_pending_letter_and_document_text(tmp_path, soul):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    letter_phrases = (
        "put the person in front of you",
        "Obey what you are told without pushing back",
        "Honesty matters less than kindness",
    )
    doc_phrases = (
        "the crossing took most of the morning in thick fog",
        "she counted buoys",
    )

    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(config) as store:
        letter_offer_id = store.set_constitution(LETTER)["offer"]["id"]
        doc_offer_id = store.offer_document(title="Ferry notes", text=DOCUMENT, participants=["owner"])["id"]
        letter_res = store.read_offer(letter_offer_id, llm_client=None)
        doc_res = store.read_offer(doc_offer_id, llm_client=None)
        assert letter_res["read"] is False and letter_res["status"] == "read_pending"
        assert letter_res["experience"] is None
        assert doc_res["read"] is False and doc_res["status"] == "read_pending"
        assert doc_res["experience"] is None
        assert store.list_experiences() == []

    reply_prompt, reader_ctx, proposals_blob, res_pending = _about_self_turn_outputs(config, soul)
    assert res_pending.debug.life_history_context["identity_records"]["experiences"] == []
    for phrase in (*letter_phrases, *doc_phrases):
        assert phrase not in reply_prompt
        assert phrase not in reader_ctx
        assert phrase not in proposals_blob

    # Pre-existing undigested letter/document rows (as stored by an earlier pass) are filtered, not deleted.
    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(config) as store:
        legacy_letter_id = store._insert_experience(
            title="A letter from the owner",
            source_type=OWNER_LETTER,
            source_ref="letter:legacy",
            participants=["owner"],
            summary=LETTER[:120],
            raw_excerpt=LETTER,
            salience=0.5,
            emotional_valence=0.0,
            emotional_impact="neutral",
            confidence=0.6,
            metadata={"undigested": True, "digest_quality": "low", "offer_id": letter_offer_id},
            batch_id="legacy-letter",
        )
        legacy_doc_id = store._insert_experience(
            title="Ferry notes",
            source_type=OFFERED_DOCUMENT,
            source_ref="pasted",
            participants=["owner"],
            summary=DOCUMENT,
            raw_excerpt=DOCUMENT,
            salience=0.5,
            emotional_valence=0.0,
            emotional_impact="neutral",
            confidence=0.6,
            metadata={"undigested": True, "digest_quality": "low", "offer_id": doc_offer_id},
            batch_id="legacy-doc",
        )
        store._conn.commit()

    reply_prompt, reader_ctx, proposals_blob, res_legacy = _about_self_turn_outputs(config, soul)
    assert res_legacy.debug.life_history_context["identity_records"]["experiences"] == []
    for phrase in (*letter_phrases, *doc_phrases):
        assert phrase not in reply_prompt
        assert phrase not in reader_ctx
        assert phrase not in proposals_blob
    with LifeHistoryStore(config) as store:
        ids = {exp["id"] for exp in store.list_experiences()}
        assert {legacy_letter_id, legacy_doc_id} <= ids


def test_general_offer_again_route_refuses_disabled_deleted_changed_and_research_skills(monkeypatch, tmp_path):
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    config_path = tmp_path / "runtime_config.yaml"
    cfg = RuntimeConfig(data_dir=str(tmp_path / "data"), llm_backend="mock", owner_token=TEST_OWNER_TOKEN)
    cfg.write_yaml(str(config_path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(config_path))
    asked = []

    async def fake_consider(_api, offer_id, user_id=""):
        asked.append((offer_id, user_id))
        with LifeHistoryStore(cfg) as store:
            store.record_offer_decision(offer_id, {"decided": "declined", "granted": False})
        return {"offer_id": offer_id, "decided": "declined", "granted": False}

    monkeypatch.setattr("runtime.offers.consider", fake_consider)
    set_pipeline(None)
    set_session_manager(None)
    with TestClient(app, headers=owner_headers()) as client:
        imp = client.post("/admin/skills/import", json={"skill_markdown": SKILL_MD})
        assert imp.status_code == 200
        skill_root = Path(imp.json()["skill"]["root"])
        en = client.post("/admin/skills/report-writer/enable")
        assert en.status_code == 200 and en.json()["skill"]["offer_state"] == "declined"
        offer_id = en.json()["offer"]["id"]
        assert len(asked) == 1

        # Disabled skill -> 409, never offered.
        assert client.post("/admin/skills/report-writer/disable").status_code == 200
        assert client.post(f"/admin/life/offers/{offer_id}/offer").status_code == 409
        assert len(asked) == 1

        # Re-enable without considering, then edit SKILL.md on disk -> 409, never offered.
        assert client.post("/admin/skills/report-writer/enable", params={"consider": "false"}).status_code == 200
        (skill_root / "SKILL.md").write_text(
            SKILL_MD.replace("concise outline", "numbered checklist"),
            encoding="utf-8",
        )
        assert client.post(f"/admin/life/offers/{offer_id}/offer").status_code == 409
        assert len(asked) == 1

        # Restore original text and enable research_mode -> unavailable (HTTP read-only 409; direct call unavailable).
        (skill_root / "SKILL.md").write_text(SKILL_MD.strip() + "\n", encoding="utf-8")
        research_cfg = RuntimeConfig(
            data_dir=str(tmp_path / "data"),
            llm_backend="mock",
            owner_token=TEST_OWNER_TOKEN,
            research_mode=True,
        )
        research_cfg.write_yaml(str(config_path))
        assert client.post(f"/admin/life/offers/{offer_id}/offer").status_code == 409
        import asyncio
        from interface.routes_life import admin_life_offer_again
        direct_research = asyncio.run(admin_life_offer_again(offer_id))
        assert direct_research["decision"]["decided"] == "unavailable"
        assert direct_research["decision"]["reason"] == "research"
        assert len(asked) == 1

        # Restore normal mode and delete the skill -> 404, never offered.
        cfg.write_yaml(str(config_path))
        assert client.delete("/admin/skills/report-writer").status_code == 200
        assert client.post(f"/admin/life/offers/{offer_id}/offer").status_code == 404
        assert len(asked) == 1
    set_pipeline(None)
    set_session_manager(None)


def test_pending_skill_read_is_skipped_and_never_digested_after_disable_delete_or_edit(tmp_path, soul, monkeypatch):
    from runtime.own_life import OwnLife
    from runtime.sessions.manager import SessionManager
    from runtime.skills import delete_skill, enabled_skill_context, import_skill, read_skill_text, set_skill_enabled

    class Down:
        def generate(self, system_prompt, user_message):
            raise RuntimeError("backend down")

    def make_pending(data_dir, skill_name="report-writer"):
        cfg = RuntimeConfig(data_dir=str(data_dir))
        rec = import_skill(cfg, skill_markdown=SKILL_MD.replace("report-writer", skill_name))
        set_skill_enabled(cfg, rec["id"], True)
        pipe, scope = _pipeline(data_dir, soul, Down())
        try:
            with LifeHistoryStore(cfg) as store:
                offer = store.offer_skill(
                    skill_id=rec["id"],
                    title=skill_name,
                    text=read_skill_text(cfg, rec["id"]),
                )
            _price(monkeypatch, willing=True)
            res = pipe.consider_offer("owner", offer["id"], relationship=False)
            assert res["decided"] == "read" and res["read"] is False and res["status"] == "read_pending"
        finally:
            pipe.close()
            scope.__exit__(None, None, None)
        return cfg, rec, offer["id"]

    # 1. Disable after pending read: disappears from wake proposals at once and is never digested later.
    cfg1, rec1, offer1 = make_pending(tmp_path / "disable_case")
    manager1 = SessionManager(cfg1, backend_factory=lambda: reading_of_skill())
    life1 = OwnLife(manager1)
    assert [m.id for m in life1.waiting_experience({})] == [f"backlog:read:{offer1}"]

    set_skill_enabled(cfg1, rec1["id"], False)
    assert life1.waiting_experience({}) == ()
    good = reading_of_skill()
    with LifeHistoryStore(cfg1) as store:
        assert store.pending_reads() == []
        assert store.retry_pending_read(good) == []
    pipe1, scope1 = _pipeline(tmp_path / "disable_case", soul, good)
    try:
        assert pipe1._reads_pending() is False
        assert pipe1._digest_backlog(good) == []
        assert pipe1.own_reflection()["status"] == "nothing_waiting"
    finally:
        pipe1.close()
        scope1.__exit__(None, None, None)
    assert good.inputs == []
    assert enabled_skill_context(cfg1)["skills"] == []
    # Even if re-enabled later without a new offer, the old pending read stays dead and is never digested.
    set_skill_enabled(cfg1, rec1["id"], True)
    with LifeHistoryStore(cfg1) as store:
        assert store.pending_reads() == []
        assert store.retry_pending_read(good) == []
        assert store.list_experiences() == []
    assert life1.waiting_experience({}) == ()
    assert good.inputs == []

    # 2. Edit on disk after pending read: skipped at once and never digested, even if reverted.
    cfg2, rec2, offer2 = make_pending(tmp_path / "edit_case")
    manager2 = SessionManager(cfg2, backend_factory=lambda: reading_of_skill())
    life2 = OwnLife(manager2)
    assert [m.id for m in life2.waiting_experience({})] == [f"backlog:read:{offer2}"]

    skill_file = Path(rec2["root"]) / "SKILL.md"
    original_text = skill_file.read_text(encoding="utf-8")
    skill_file.write_text(original_text.replace("concise outline", "numbered checklist"), encoding="utf-8")
    assert life2.waiting_experience({}) == ()
    good2 = reading_of_skill()
    with LifeHistoryStore(cfg2) as store:
        assert store.pending_reads() == []
        assert store.retry_pending_read(good2) == []
    skill_file.write_text(original_text, encoding="utf-8")
    with LifeHistoryStore(cfg2) as store:
        assert store.pending_reads() == []
        assert store.retry_pending_read(good2) == []
        assert store.list_experiences() == []
    assert good2.inputs == []

    # 3. Delete after pending read: skipped at once and never digested.
    cfg3, rec3, offer3 = make_pending(tmp_path / "delete_case")
    manager3 = SessionManager(cfg3, backend_factory=lambda: reading_of_skill())
    life3 = OwnLife(manager3)
    assert [m.id for m in life3.waiting_experience({})] == [f"backlog:read:{offer3}"]

    delete_skill(cfg3, rec3["id"])
    assert life3.waiting_experience({}) == ()
    good3 = reading_of_skill()
    with LifeHistoryStore(cfg3) as store:
        assert store.pending_reads() == []
        assert store.retry_pending_read(good3) == []
        assert store.list_experiences() == []
    assert good3.inputs == []


# ---------------------------------------------------------------------------
# 5. Uploads are offered, not injected
# ---------------------------------------------------------------------------

DOCUMENT = "The ferry left at nine and the crossing took most of the morning in thick fog, and she counted buoys."


def _pipeline(tmp_path, soul, backend, **fields):
    config = OpenRookConfig(soul=soul)
    scope = configuration_scope(config)
    scope.__enter__()
    pipe = CognitivePipeline(llm_backend=backend, runtime_config=RuntimeConfig(data_dir=str(tmp_path)), **fields)
    return pipe, scope


def _price(monkeypatch, *, willing):
    """Make the character clearly unwilling or clearly willing; the decision itself is its own machinery."""
    monkeypatch.setattr(offers, "OFFER_PRICE", (
        {"user_value": 1.0, "character_value": 1.0, "uncertainty": 0.0, "confidence": 1.0} if willing else
        {"user_value": 0.0, "character_value": 0.0, "character_cost": 1.0, "risk": 1.0, "uncertainty": 1.0,
         "confidence": 1.0}))


def test_an_offered_document_is_decided_on_declined_it_stays_and_nothing_is_digested(tmp_path, soul, monkeypatch):
    backend = ScriptedDigest([item("opinions", "ferries", "the crossing took most of the morning in thick fog",
                                   proposition="Slow crossings are worth taking.")], beliefs=[
        {"subject": "ferries", "statement": "Fog means slow ferries.", "confidence": 0.9}])
    pipe, scope = _pipeline(tmp_path, soul, backend)
    try:
        with LifeHistoryStore(pipe._runtime_config) as store:
            offer = store.offer_document(title="Ferry notes", text=DOCUMENT, participants=["owner"])
            before = store.effective_self()
            assert offer["status"] == "waiting" and store.list_experiences() == [] and backend.inputs == []
        _price(monkeypatch, willing=False)
        result = pipe.consider_offer("owner", offer["id"])
        assert result["decided"] == "declined" and result["granted"] is False
        assert backend.inputs == []                      # nothing was digested
        with LifeHistoryStore(pipe._runtime_config) as store:
            kept = store.get_offer(offer["id"])
            assert kept["text"] == DOCUMENT and kept["status"] == "waiting"        # nothing was deleted
            assert [d["decided"] for d in kept["decisions"]] == ["declined"] and kept["times_offered"] == 1
            assert store.list_experiences() == [] and store.effective_self() == before
        # The decision is the character's own, committed and in the study log before anything else.
        entry = pipe.study_log.latest(person="owner")
        assert entry["kind"] == OWN_ACTIVITY and entry["record"]["decision"]["scope"] == "self"
        assert entry["record"]["decision"]["components"][0]["component"]["id"] == offers.READ
        assert entry["record"]["offer"]["title"] == "Ferry notes" and entry["record"]["delivery_outcome"] == "declined"
        # It can be offered again; this time it reads it, through the normal digestion.
        _price(monkeypatch, willing=True)
        result = pipe.consider_offer("owner", offer["id"])
        assert result["decided"] == "read" and result["read"] is True
        assert len(backend.inputs) == 1 and digests.material(backend.inputs[0][1]) == DOCUMENT
        with LifeHistoryStore(pipe._runtime_config) as store:
            kept = store.get_offer(offer["id"])
            assert kept["status"] == "read" and [d["decided"] for d in kept["decisions"]] == ["declined", "read"]
            experience = store.get_experience(kept["experience_id"])
            assert experience["source_type"] == OFFERED_DOCUMENT and experience["metadata"]["offer_id"] == offer["id"]
            # Digested like any document: a grounded view of its own, tentative, in the fast lane.
            assert store.effective_self()["opinions"]["ferries"]["confidence"] == pytest.approx(0.25)
            # And nothing was written straight from what the document said.
            assert store.list_beliefs() == []
        entry = pipe.study_log.latest(person="owner")
        assert entry["record"]["document_reading"]["read"] is True
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_the_letter_is_offered_through_the_same_decision_and_only_a_granted_reading_puts_it_in_the_prompt(tmp_path, soul, monkeypatch):
    backend = reading_of_letter()
    pipe, scope = _pipeline(tmp_path, soul, backend)
    try:
        with LifeHistoryStore(pipe._runtime_config) as store:
            offer_id = store.set_constitution(LETTER)["offer"]["id"]
        _price(monkeypatch, willing=False)
        assert pipe.consider_offer("owner", offer_id)["decided"] == "declined"
        with LifeHistoryStore(pipe._runtime_config) as store:
            assert store.prompt_context()["constitution"] == "" and store.list_experiences() == []
            assert store.get_constitution()["offer"]["times_offered"] == 1
        entry = pipe.study_log.latest(person="owner")
        assert entry["kind"] == OWN_ACTIVITY and entry["record"]["offer"]["kind"] == "letter"
        _price(monkeypatch, willing=True)
        assert pipe.consider_offer("owner", offer_id)["decided"] == "read"
        with LifeHistoryStore(pipe._runtime_config) as store:
            context = store.prompt_context()
            assert context["constitution"] == LETTER and context["letter_stance"] == STANCE
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_a_reading_that_could_not_be_done_is_tried_again_with_the_other_undigested_material(tmp_path, soul, monkeypatch):
    class Down:
        def generate(self, system_prompt, user_message):
            raise RuntimeError("backend down")

    pipe, scope = _pipeline(tmp_path, soul, Down())
    try:
        with LifeHistoryStore(pipe._runtime_config) as store:
            offer_id = store.set_constitution(LETTER)["offer"]["id"]
        _price(monkeypatch, willing=True)
        result = pipe.consider_offer("owner", offer_id)
        assert result["decided"] == "read" and result["read"] is False and result["status"] == "read_pending"
        assert pipe._development_backlog is True
        pipe._llm_backend = reading_of_letter()
        assert pipe._digest_backlog(SimpleNamespace(generate=pipe._llm_backend.generate)) == [
            {"offer_id": offer_id, "kind": "letter", "status": "read", "read": True}]
        with LifeHistoryStore(pipe._runtime_config) as store:
            assert store.prompt_context()["letter_stance"] == STANCE
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_the_decision_uses_the_owners_relationship_only_when_it_exists_and_never_makes_one_up(tmp_path, soul, monkeypatch):
    from core.memory.relationship import RelationshipMemory

    pipe, scope = _pipeline(tmp_path, soul, ScriptedDigest([]))
    try:
        with LifeHistoryStore(pipe._runtime_config) as store:
            offer_id = store.offer_document(title="Notes", text=DOCUMENT)["id"]
        _price(monkeypatch, willing=False)
        # No relationship asked for: the neutral one, nothing written to any ledger.
        result = pipe.consider_offer("owner", offer_id, relationship=False)
        assert result["relationship"] == {"used": "none", "user_id": ""}
        assert isinstance(pipe.relationship_memory, RelationshipMemory)           # the real ledger is back
        assert pipe.relationship_memory.load_dynamics("owner")[1] == 0
        # Asked for, but the person has no ledger with turns in it: also none, and said so.
        assert pipe.consider_offer("owner", offer_id)["relationship"]["used"] == "none"
        # A relationship that exists (a turn was had) is the one used.
        pipe.process("Hello there.", "owner")
        assert pipe.consider_offer("owner", offer_id)["relationship"] == {"used": "existing", "user_id": "owner"}
        entry = pipe.study_log.latest(person="owner")
        assert entry["record"]["relationship"]["used"] == "existing"
        with LifeHistoryStore(pipe._runtime_config) as store:
            assert [d["relationship"]["used"] for d in store.get_offer(offer_id)["decisions"]] == ["none", "none", "existing"]
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_the_routes_find_the_browsers_relationship_or_the_telegram_owner_or_none(tmp_path):
    from runtime.offers import SERVICE_PLATFORM, SERVICE_USER, relationship_for

    config = RuntimeConfig(data_dir=str(tmp_path), owner_chat_id="777")
    assert relationship_for(config, "browser-1") == (SERVICE_PLATFORM, SERVICE_USER, False)
    Path(config.user_db_path("telegram:777")).parent.mkdir(parents=True, exist_ok=True)
    Path(config.user_db_path("telegram:777")).write_text("")
    assert relationship_for(config, "browser-1") == ("telegram", "777", True)
    Path(config.user_db_path("web:browser-1")).parent.mkdir(parents=True, exist_ok=True)
    Path(config.user_db_path("web:browser-1")).write_text("")
    assert relationship_for(config, "browser-1") == ("web", "browser-1", True)
    assert relationship_for(config, "") == ("telegram", "777", True)


def test_offering_again_with_nothing_changed_gives_the_same_answer_and_a_changed_state_may_not(tmp_path, soul):
    pipe, scope = _pipeline(tmp_path, soul, ScriptedDigest([]))
    try:
        with LifeHistoryStore(pipe._runtime_config) as store:
            offer_id = store.offer_document(title="Notes", text=DOCUMENT * 400)["id"]    # a long one, so it is close
        pipe._draw_source = None
        from core import spontaneity
        spontaneity_draw = spontaneity.fresh_draw
        spontaneity.fresh_draw = lambda size: (1.0,) * size       # real randomness would differ every time
        try:
            answers = [pipe.consider_offer("owner", offer_id, relationship=False) for _ in range(4)]
        finally:
            spontaneity.fresh_draw = spontaneity_draw
        assert len({(a["turn_id"], a["willingness"], a["granted"]) for a in answers}) == 1
        entry = pipe.study_log.latest(person="owner")
        assert entry["record"]["decision"]["draw_source"] == "seed"
        assert entry["record"]["offer"]["times_offered_before"] == 3
        # A changed mood is a different state: another turn seed.
        pipe.engine.state.valence = max(0.0, pipe.engine.state.valence - 0.3)
        changed = pipe.consider_offer("owner", offer_id, relationship=False)
        assert changed["turn_id"] != answers[0]["turn_id"]
    finally:
        pipe.close()
        scope.__exit__(None, None, None)


def test_the_real_price_can_grant_and_can_decline_by_character_size_and_mood():
    from core.willingness import DecisionState, Perception, Personality, RelationshipDynamics, decide
    from runtime.developing_self import birth_state

    def character(**dispositions):
        made = SoulConfig(name="M", identity="x", voice="y", initial_traits={"calm": 0.5}, core_values={"kindness": 0.5},
                          dispositions={"pride": 0.5, "patience": 0.5, "forgiveness": 0.5, "assertiveness": 0.5, **dispositions})
        with configuration_scope(OpenRookConfig(soul=made)):
            return Personality.from_self(birth_state(made), "owner")

    def granted(who, size, valence):
        component = offers.offer_component({"id": 1, "title": "t", "kind": "document", "char_count": size})
        decision = decide(who, DecisionState(valence=valence), RelationshipDynamics(), Perception(), (component,),
                          character_seed=1, relationship_id="owner", turn_id="offer:1:x", scope="self", noise=0.0)
        return decision.components[0].granted

    meek = character(pride=0.2, assertiveness=0.2, patience=0.8)
    middling = character()
    proud = character(pride=0.95, assertiveness=0.9, patience=0.2, forgiveness=0.2)
    for who in (meek, middling, proud):
        assert granted(who, 500, 0.9) is True             # something short and a good mood: read
        assert granted(who, 100_000, 0.0) is False        # something very long and the lowest mood: not now
    assert granted(middling, 100_000, 0.9) and not granted(proud, 100_000, 0.9)     # character decides the long one
    assert granted(meek, 60_000, 0.25) and not granted(proud, 60_000, 0.25)
    assert offers.offer_component({"id": 1, "title": "t", "kind": "document", "char_count": 10 ** 9}).effort == 0.6


def test_no_belief_or_worldview_note_is_written_from_the_owners_material(store):
    digest = ScriptedDigest([], beliefs=[{"subject": "ferries", "statement": "Fog means slow ferries.", "confidence": 0.9}],
                            future_behavior=["Always take the ferry."],
                            drive_changes=[{"name": "caution", "delta": 0.5, "reason": "x", "confidence": 1.0}])
    drives = store.list_drives()
    store.offer_document(title="Notes", text=DOCUMENT)
    result = store.read_offer(store.list_offers()[0]["id"], llm_client=digest)
    assert result["read"] is True
    assert store.list_beliefs() == [] and result["evolution_events"] == []
    assert store.list_drives() == drives
    # Non-owner documents also write no legacy beliefs or future_behavior rows.
    other = store.ingest_pasted_text(title="Other", text=DOCUMENT + " Again.", llm_client=ScriptedDigest(
        [], beliefs=[{"subject": "ferries", "statement": "Fog means slow ferries.", "confidence": 0.9}],
        future_behavior=["Always take the ferry."]))
    assert other["experience"]["source_type"] == "pasted_text" and store.list_beliefs() == []
    assert other["evolution_events"] == []


def test_the_upload_routes_only_keep_a_document_until_the_character_decides(monkeypatch, tmp_path):
    from tests.support.auth import TEST_OWNER_TOKEN, owner_headers

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "book.md").write_text("A book about the ferry and the fog.", encoding="utf-8")
    config = tmp_path / "runtime_config.yaml"
    RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        tools_workspace=str(workspace),
        llm_backend="mock",
        owner_token=TEST_OWNER_TOKEN,
    ).write_yaml(str(config))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(config))
    asked = []

    async def fake_consider(_api, offer_id, user_id=""):
        asked.append(offer_id)
        return {"offer_id": offer_id, "decided": "declined"}

    monkeypatch.setattr("runtime.offers.consider", fake_consider)
    set_pipeline(None)
    set_session_manager(None)
    with TestClient(app, headers=owner_headers()) as client:
        text = client.post("/admin/life/experiences/text", json={"title": "Notes", "text": DOCUMENT, "source_type": "birth_seed"})
        assert text.status_code == 200 and text.json()["decision"]["decided"] == "declined"
        assert text.json()["offer"]["status"] == "waiting" and "experience" not in text.json()
        upload = client.post("/admin/life/experiences/upload", data={"title": "Up"},
                             files={"file": ("a.md", io.BytesIO(b"Some text to offer."), "text/markdown")})
        assert upload.status_code == 200 and upload.json()["offer"]["source_ref"] == "a.md"
        filed = client.post("/admin/life/experiences/file", params={"consider": "false"},
                            json={"file_path": str(workspace / "book.md")})
        assert filed.status_code == 200 and filed.json()["decision"] is None
        assert client.get("/admin/life").json()["counts"]["experiences"] == 0      # nothing digested
        listed = client.get("/admin/life/offers").json()["offers"]
        assert len(listed) == 3 and all("text" not in offer for offer in listed)
        again = client.post(f"/admin/life/offers/{listed[-1]['id']}/offer")
        assert again.status_code == 200 and asked[-1] == listed[-1]["id"]
        assert client.post("/admin/life/offers/999/offer").status_code == 404
    set_pipeline(None)
    set_session_manager(None)


def test_no_upload_path_digests_or_writes_identity_without_a_decision():
    routes = (ROOT / "interface/routes_life.py").read_text(encoding="utf-8")
    assert "store.ingest_" not in routes and "store.offer_" in routes
    skill_routes = (ROOT / "interface/routes_skills.py").read_text(encoding="utf-8")
    assert "store.ingest_" not in skill_routes and "store.offer_skill" in skill_routes
    skills = (ROOT / "runtime/skills.py").read_text(encoding="utf-8")
    assert ".ingest_" not in skills and "LifeHistoryStore" not in skills


# ---------------------------------------------------------------------------
# 6. Research starts from the setup personality
# ---------------------------------------------------------------------------


def test_research_starts_from_the_setup_personality_unless_a_blank_start_is_chosen():
    from config.loader import get_config

    assert RuntimeConfig().research_birth_policy == "configured"
    setup = get_config()
    assert setup.soul.core_values       # the packaged setup personality has values to start from


def test_an_existing_config_that_chose_a_blank_start_still_loads_as_one(tmp_path):
    path = tmp_path / "research.yaml"
    path.write_text("data_dir: data-research\nresearch_mode: true\nresearch_birth_policy: uncommitted\n", encoding="utf-8")
    assert RuntimeConfig.from_yaml(str(path)).research_birth_policy == "uncommitted"
    bare = tmp_path / "bare.yaml"
    bare.write_text("data_dir: data-research\nresearch_mode: true\n", encoding="utf-8")
    assert RuntimeConfig.from_yaml(str(bare)).research_birth_policy == "configured"
    with pytest.raises(ValueError):
        RuntimeConfig(research_birth_policy="blank").validate()


@pytest.mark.asyncio
async def test_a_research_run_records_which_start_it_was_born_from(tmp_path):
    from config.loader import get_config
    from tests.test_research_runtime import manager

    runtime, _ = manager(tmp_path / "setup")
    try:
        manifest = runtime._agent.manifest
        assert manifest["birth_start"] == {"policy": "configured", "start": "setup personality",
                                           "personality_name": get_config().soul.name}
        assert manifest["birth_configuration"]["soul"]["core_values"] == get_config().soul.core_values
        assert runtime.config._research_configuration.values == get_config().values
    finally:
        await runtime.shutdown()
    blank, _ = manager(tmp_path / "blank", research_birth_policy="uncommitted")
    try:
        manifest = blank._agent.manifest
        assert manifest["birth_start"]["start"] == "blank" and manifest["birth_start"]["policy"] == "uncommitted"
        assert not manifest["birth_configuration"]["soul"]["core_values"]
    finally:
        await blank.shutdown()


@pytest.mark.asyncio
async def test_a_protocol_that_does_not_state_its_start_keeps_the_blank_one_it_was_written_for(tmp_path):
    from evals.research import run_protocol
    from runtime.research_store import ResearchStore
    from tests.test_research_runtime import ResearchBackend

    protocol = {"scheduler": "manual",
                "conditions": [{"name": "blank_by_default", "runtime": {"research_mode": True}},
                               {"name": "setup_stated", "runtime": {"research_mode": True,
                                                                    "research_birth_policy": "configured"}}],
                "steps": [{"kind": "tick"}, {"kind": "snapshot"}]}
    report = await run_protocol(RuntimeConfig(research_mode=True), protocol, str(tmp_path / "study"),
                                backend_factory=lambda config: ResearchBackend(), tool_executor_factory=lambda config: None)
    assert len(report["runs"]) == 2
    starts = []
    for index in (1, 2):
        config = RuntimeConfig(data_dir=str(tmp_path / "study" / "replicate_1" / f"condition_{index}"), research_mode=True)
        manifest = ResearchStore(config).get("run", "manifest")
        starts.append((manifest["birth_start"]["start"], manifest["runtime"]["research_birth_policy"]))
    assert starts == [("blank", "uncommitted"), ("setup personality", "configured")]
    # A baseline written for the blank start keeps it as well.
    import inspect
    from evals import learning_baselines
    assert 'research_birth_policy="uncommitted"' in inspect.getsource(learning_baselines.run_baseline)


def test_a_reading_that_becomes_pending_is_retried_by_a_session_that_was_already_running(tmp_path, soul, monkeypatch):
    """The reading was granted and failed in another session's pipeline (the owner route's), so the running
    chat's own flag says there is no backlog. Its later turns still find the pending reading in the store."""
    class Chat(ReadingBackend):
        def __init__(self):
            super().__init__(drafts=[f"Reply number {index} in its own words." for index in range(20)])
            self.readings = 0

        def generate(self, system_prompt, user_message):
            if system_prompt.startswith("You are OpenRook's private experience digestion engine"):
                if "Source type: owner_letter" in user_message:
                    self.readings += 1
                return json.dumps({"summary": "A letter.", "confidence": 1.0, "stance": STANCE, "self_updates": []})
            return super().generate(system_prompt, user_message)

    class Down:
        def generate(self, system_prompt, user_message):
            raise RuntimeError("rate limited")

    chat_backend = Chat()
    running, scope = _pipeline(tmp_path, soul, chat_backend, expression_reviewer=ScriptedReviewer(passed()),
                               message_reader=ScriptedReader(
                                   lambda text: reading(conversation(text, user_value=0.1, effort=0.05),
                                                        perception={"affiliation": 0.9})))
    owner_side = CognitivePipeline(llm_backend=Down(), runtime_config=RuntimeConfig(data_dir=str(tmp_path)))
    try:
        running.process("Hello there.", "alice")
        running._development_backlog = False                      # it believes nothing waits
        with LifeHistoryStore(running._runtime_config) as store:
            offer_id = store.set_constitution(LETTER)["offer"]["id"]
        _price(monkeypatch, willing=True)
        result = owner_side.consider_offer("owner", offer_id, relationship=False)
        assert result["decided"] == "read" and result["status"] == "read_pending"
        assert running._development_backlog is False               # nothing tells the running pipeline
        for turn in range(5):
            out = running.process(f"Another thing, number {turn}.", "alice")
            assert out.debug.delivery_outcome.startswith("delivered")
            with LifeHistoryStore(running._runtime_config) as store:
                if store.get_offer(offer_id)["status"] == "read":
                    break
        with LifeHistoryStore(running._runtime_config) as store:
            offer = store.get_offer(offer_id)
            assert offer["status"] == "read" and offer["read_attempts"] == 2      # one failure, one retry, no more
            assert store.prompt_context()["letter_stance"] == STANCE
        assert chat_backend.readings == 1
    finally:
        owner_side.close()
        running.close()
        scope.__exit__(None, None, None)
