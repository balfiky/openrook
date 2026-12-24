"""Round M3b: nothing shows an energy that is not there, and the owner's records say what the mood did.

An ordinary character has had no energy since ``willingness-1.14``. One day of its life is lived here in
the real app, offline: talk, a moment of its own, a message it sends, something it reads, and the end of
the conversation. Everything a model was given that day and everything its owner can open is searched for
energy. The study log says instead where the mood rests and what each moment did to it, how the hurt it
holds against someone fades, and when what it learned changed how its mood works.

Research mode keeps its energy, its views and its records, and is looked at beside it.
"""
from __future__ import annotations

import asyncio
import json
import re
import tempfile
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import interface.api as api
import pipeline.core as pipeline_core
from config.loader import configuration_scope
from config.presets import PRESET_ORDER
from core.clock import clock
from core.emotional_engine import EmotionalEngine
from core.memory.study_log import CHAT_TURN, OWN_ACTIVITY
from core.mood_profile import NEUTRAL_VALENCE, mood_profile_from_self
from core.study_record import decide_from_record
from core.willingness import (
    LEGACY_STATE_VERSION, RESEARCH_POLICY_VERSION, SCRUTINY_STATE_VERSION, RelationshipDynamics, closeness, injury_pools,
)
from openrook_tools import mood_sim
from pipeline import CognitivePipeline
from runtime.channels.telegram import TelegramChannel, TelegramConfig
from runtime.config import RuntimeConfig
from runtime.debug.api import create_debug_app
from runtime.debug.mental_state import mental_health
from runtime.debug.persona_view import build_persona_view
from runtime.life_history import LifeHistoryStore
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers
from tests.support.digests import ScriptedDigest
from tests.support.readings import (
    ReadingBackend, WithReadings, conversation, file_request, hostility, plain, reading,
)
from tests.test_own_life import OPEN, Model, away
from tests.test_research_runtime import manager as research_manager
from tests.test_round_g1_learning import core, read, record_tie, soul
from tests.test_round_g3_lookback import HEAD_RESEARCH, HEAD_WAKES, NOW, digest, earlier_wake, research_snapshot
from tests.test_round_m0_pins import VERSIONS, stored, to_the_last_digit
from tests.test_round_m2_mood_profile import eased, profile_of
from tests.test_telegram import MockTelegramClient, _make_update

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "interface/static"
WRITES_ITS_THOUGHT = pipeline_core.default_thought_writer   # before conftest stands in for it
HOUR, KEY = 3600.0, "web:ann:c"
ANN = {"user_id": "ann", "chat_id": "c", "platform": "web"}
GREETING, INSULT, QUESTION = "Good morning.", "You are useless and everyone knows it.", "What do you really make of me?"
ASKED_FOR_A_FILE = "read file notes.txt"
READINGS = {
    ASKED_FOR_A_FILE: file_request(ASKED_FOR_A_FILE),
    INSULT: reading(conversation(INSULT), target="assistant", move="attack", perception=hostility(INSULT)),
    # About itself, and costly for it to answer openly: a proud character with little honesty holds back.
    QUESTION: reading(conversation(QUESTION, user_value=0.4, effort=0.1,
                                   nondefault=[{"name": "disclosure_cost", "value": 0.95}]),
                      perception={"personal_significance": 0.95, "uncertainty": 0.2}),
}
# How each prompt of the day begins, and so what it is for.
READS, WRITES, CHECKS = "You read one user message", "Express the committed decision", "You check one draft reply"
PROMPTS = (READS, WRITES, CHECKS, "You write one private note", "You inspect a character's current state",
           "You inspect a character's retained interests", "You are considering tool actions",
           "Interpret the supplied interaction", "Interpret what the character read", "# Session Digestion")
OWNER_COMMANDS = ("/state", "/status", "/mental", "/mood", "/debug", "/why", "/persona", "/persona emotions", "/persona all")
REST_ROUTES = ("/rest", "/admin/rest", "/v1/sessions/rest", "/v1/owner/sessions/rest")
MOOD = {"valence_before", "valence_after", "home", "gain", "half_life_hours"}
POOLS = {"h_tail", "r_tail", "pace"}


def names_energy(shown) -> bool:
    return "energy" in (shown if isinstance(shown, str) else json.dumps(shown, default=str)).lower()


class Heard:
    """Keeps every prompt on its way to the scripted model."""

    def __init__(self, model):
        self.model, self.prompts = model, []

    def generate(self, system_prompt, user_message, **options):
        self.prompts.append((system_prompt, user_message))
        return self.model.generate(system_prompt, user_message, **options)

    def __getattr__(self, name):
        return getattr(self.model, name)


def client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=owner_headers())


async def wake(life) -> str:
    """A moment of its own, as soon as nobody is talking to it and the thought about its last reply is written."""
    async with asyncio.timeout(30):
        while "skipped" in (outcome := await life.wake()):
            await asyncio.sleep(0.01)
    return outcome["action"]


async def live_a_day(folder: Path, patch: pytest.MonkeyPatch) -> SimpleNamespace:
    now = [NOW]
    patch.setattr(clock, "time", lambda: now[0])
    patch.setattr(pipeline_core, "default_thought_writer", WRITES_ITS_THOUGHT)
    config = RuntimeConfig(data_dir=str(folder / "data"), owner_token=TEST_OWNER_TOKEN, owner_chat_id="100",
                           life_wake_interval_seconds=1000)
    patch.setattr(api, "RUNTIME_CONFIG_PATH", str(folder / "runtime_config.yaml"))
    config.write_yaml(api.RUNTIME_CONFIG_PATH)
    with LifeHistoryStore(config):
        pass   # born here: a turn's worker thread does not see the test's configuration
    model = Heard(WithReadings(
        Model(actions=[{"tool_name": "self.snapshot_state", "arguments": {"reason": "How am I?"}, "rationale": "look"}],
              digest={"summary": "An ordinary encounter.", "confidence": 1.0, "salience": 0.2, "self_updates": []}),
        lambda text: READINGS.get(text) or plain(text)))
    manager = SessionManager(config, backend_factory=lambda: model, tool_executor_factory=lambda: create_tool_executor(config))
    day = SimpleNamespace(prompts=model.prompts, views={}, told={}, wakes=[])
    api.set_pipeline(None)
    api.set_session_manager(manager)

    async def look(http, path, **asked):
        answer = await http.get(path, params=asked)
        assert answer.status_code == 200, (path, answer.text)
        day.views[path] = answer.text

    try:
        async with client(api.app) as http, client(create_debug_app(manager)) as port:
            for text in (GREETING, INSULT, QUESTION):
                assert (await http.post("/chat", json={"message": text, "user_id": "ann", "chat_id": "c"})).json()["response"]
                now[0] += HOUR
            now[0] += 24 * HOUR
            day.wakes.append(await wake(manager._life))
            snapshot, = Path(config.data_dir).glob("self/snapshots/*.json")
            day.snapshot = json.loads(snapshot.read_text(encoding="utf-8"))
            # An hour later the subject is still taken up, and something is open with someone who has gone.
            now[0] += HOUR
            await manager.evict_session(KEY, end_conversation=False)
            away(manager._life, KEY, 24 * HOUR, matters=[OPEN])
            day.wakes.append(await wake(manager._life))
            with LifeHistoryStore(config) as store:   # what it reads puts its calm in doubt
                day.read = read(store, ScriptedDigest([core(touches_records=[record_tie()])]))
            Path(config.resolved_tools_workspace, "notes.txt").write_text("High water at six.", encoding="utf-8")
            answer = await http.post("/v1/chat", json={"message": ASKED_FOR_A_FILE, "include_debug": True, **ANN})
            day.views["/v1/chat"] = answer.text
            # Every page and route its owner can open. Left out: routes that need an id, the research ones, one
            # that asks another program, and the old page addresses, which only lead to the pages.
            skipped = {"/admin/codex/models", "/admin", "/dashboard", "/persona", "/study"}
            for path, methods in api.app.openapi()["paths"].items():
                if "get" in methods and "{" not in path and "/research/" not in path and path not in skipped:
                    await look(http, path, **ANN)
            await look(http, f"/v1/sessions/{KEY}")
            await look(port, f"/sessions/{KEY}/debug")
            answer = await http.get("/v1/persona/state", params={**ANN, "user_id": "nobody"})
            day.views["a session there is not"] = answer.text

            telegram = MockTelegramClient()
            channel = TelegramChannel(telegram, manager, TelegramConfig(token="x"))
            for number, text in enumerate((GREETING, INSULT, *OWNER_COMMANDS)):
                await channel.handle_update(_make_update(number, text=text))
                day.told[text] = telegram.sent_messages[-1]["text"]

            day.ended = (await http.post("/v1/owner/sessions/end", json=ANN)).json()
            await look(http, "/study/export")
            day.entries = json.loads(day.views["/study/export"])["entries"][::-1]
            day.development = (await http.get("/study/development")).json()
    finally:
        api.set_session_manager(None)
        await manager.shutdown()
    return day


@lru_cache(maxsize=1)
def the_day() -> SimpleNamespace:
    """Lived once, by the first test that asks for it, and only read after that."""
    character = soul("mentor")
    character.soul.core_values["honesty"], character.soul.dispositions["pride"] = 0.05, 0.95
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch, configuration_scope(character):
        return asyncio.run(live_a_day(Path(folder), patch))


def moment(turn_id: str) -> dict:
    """What the study log kept of the first moment with this id: the talk with Ann comes before Telegram's."""
    return next(entry["record"] for entry in the_day().entries if entry["turn_id"] == turn_id)


# ---------------------------------------------------------------------------
# What a model is given
# ---------------------------------------------------------------------------


def test_no_prompt_of_its_day_names_energy():
    day = the_day()
    assert day.wakes == ["pursue", "contact"]
    for beginning in PROMPTS:
        assert any(system.startswith(beginning) for system, _ in day.prompts), beginning
    assert [system[:60] for system, _ in day.prompts if not system.startswith(PROMPTS)] == []
    assert [system[:60] for system, user in day.prompts if names_energy(system + user)] == []


def test_what_it_is_given_says_where_its_mood_rests_and_the_reviewer_sees_no_energy():
    prompts = the_day().prompts
    writer = next(system for system, _ in prompts if system.startswith(WRITES))
    assert '"valence": 0.605' in writer and '"valence_at_rest": 0.605' in writer
    reviews = [json.loads(user) for system, user in prompts if system.startswith(CHECKS)]
    held_back, = [review["concealed_state"]["state"] for review in reviews if "concealed_state" in review]
    assert set(held_back) == {"valence", "arousal", "trust", "bonding"}


def test_its_own_look_at_its_state_says_where_its_mood_rests():
    looked = the_day().snapshot
    assert not names_energy(looked)
    looked = looked.get("state", looked)
    assert set(looked["modulators"]) == {"arousal", "valence", "certainty", "bonding", "resolution"}
    assert looked["valence_at_rest"] == 0.605 and looked["modulators"]["valence"] == pytest.approx(0.605)


def test_research_mode_keeps_its_energy_in_prompts_views_and_records(tmp_path):
    """The same talk in research mode: nothing here is about a character that has none."""
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=True, tools_enabled=False,
                           autobiographical_learning=False)
    model = ReadingBackend(READINGS)
    with closing(CognitivePipeline(model, db_path=":memory:", runtime_config=config)) as pipe:
        debug = pipe.process(INSULT, "ann").debug
        looked = pipe._self_action_state_snapshot()
        view = build_persona_view(debug)
        entry = pipe.study_log.latest(person="ann")["record"]
    reader, writer = (next(system + user for system, user in model.calls if system.startswith(kind)) for kind in (READS, WRITES))
    assert "resource:energy" in reader and '"energy": 1.0' in writer and "valence_at_rest" not in reader + writer
    assert "energy" in looked["modulators"] and "valence_at_rest" not in looked
    assert "energy" in view["emotions"]["modulators"] and "rests_at" not in view["emotions"]["modulators"]["valence"]
    assert "energy" in entry["state_after"] and not {"mood", "relationship_state"} & set(entry)
    assert "energy" in debug.research_record()["modulator_snapshot"] and "mood_profile" not in debug.research_record()


# ---------------------------------------------------------------------------
# What its owner can open
# ---------------------------------------------------------------------------


def test_nothing_its_owner_can_open_names_energy():
    day = the_day()
    assert len(day.views) > 40 and {"/debug", "/v1/sessions", f"/v1/sessions/{KEY}", "/v1/persona/state",
                                    "/admin/persona/state", "/study/export", "/study/development"} <= set(day.views)
    ran, = json.loads(day.views["/v1/chat"])["debug"]["tool_trace"]["observations"]   # a tool moves the mood too
    assert ran["emotional_delta"]
    assert [path for path, shown in day.views.items() if names_energy(shown)] == []
    assert not names_energy(day.ended) and {"summary", "trust_delta", "memories_written"} <= set(day.ended)


def test_the_views_show_the_mood_beside_where_it_rests():
    day = the_day()
    profile = day.read["mood_profile"]["after"]   # as it is since it read the record
    session, debug, port = (json.loads(day.views[path]) for path in (
        f"/v1/sessions/{KEY}", "/debug", f"/sessions/{KEY}/debug"))
    listed, = json.loads(day.views["/v1/sessions"])["sessions"]
    assert session["mood_profile"] == debug["mood_profile"] == port["mood_profile"] == listed["mood_profile"] == profile
    assert session["modulators"] == debug["modulator_snapshot"] == port["modulators"]
    assert listed["valence"] == session["modulators"]["valence"]
    persona, = json.loads(day.views["/admin/persona/state"])["sessions"]
    for view in (persona["persona_view"], json.loads(day.views["/v1/persona/state"]), port["persona_view"],
                 json.loads(day.views["/v1/chat"])["debug"]["persona_view"]):
        assert list(view["emotions"]["modulators"]) == ["arousal", "valence", "certainty", "bonding", "resolution"]
        assert view["emotions"]["modulators"]["valence"]["rests_at"] == pytest.approx(profile["home"], abs=1e-6)
        assert f"(rests at {profile['home']:.2f})" in view["explanation"]["state"]


@pytest.mark.parametrize("fall", [0.0, 0.30])
def test_every_character_is_judged_from_where_its_mood_rests(fall):
    """At rest each one is well, whatever its valence there; and the same fall is the same trouble to each."""
    seen = []
    for name in PRESET_ORDER:
        engine, profile = EmotionalEngine(), profile_of(name)
        engine.set_profile(profile, initialize_valence=True)
        engine.state.valence -= fall
        view = build_persona_view(session=SimpleNamespace(pipeline=SimpleNamespace(engine=engine), last_debug=None))
        emotions = view["emotions"]
        assert emotions["modulators"]["valence"]["value"] == pytest.approx(profile.home - fall, abs=1e-6)
        seen.append((emotions["primary"], emotions["drivers"], emotions["mental_health"],
                     emotions["modulators"]["valence"]["level"]))
    assert all(one == seen[0] for one in seen)
    assert (seen[0][0] == "neutral" and seen[0][3] == "medium") is (fall == 0.0)


def test_health_without_energy_is_what_it_was_with_all_of_it():
    mood = {"arousal": 0.7, "valence": 0.3, "certainty": 0.4, "bonding": 0.5, "resolution": 0.2}
    assert mental_health(mood) == mental_health({**mood, "energy": 1.0})
    assert mental_health(mood)["score"] > mental_health({**mood, "energy": 0.2})["score"]
    assert mental_health({**mood, "valence": 0.18}, home=0.38) == mental_health(mood, home=NEUTRAL_VALENCE)


def test_telegram_shows_where_the_mood_rests_and_the_feeling_read_from_there():
    day = the_day()
    assert set(OWNER_COMMANDS) <= set(day.told)
    assert [command for command, shown in day.told.items() if names_energy(shown)] == []
    home = day.read["mood_profile"]["after"]["home"]
    for command in ("/state", "/status", "/mental", "/mood", "/debug", "/persona emotions"):
        assert f"(rests at {home:.2f})" in day.told[command], command
    # Its mood is lower than an hour ago and still near its rest: that is what it is told as.
    assert "\nemotion: neutral\n" in day.told["/state"]
    assert re.search(r"\narousal 0\.\d\d · valence 0\.\d\d \(rests at 0\.58\) · bonding 0\.\d\d · resolution 0\.\d\d\n",
                     day.told["/state"])


# ---------------------------------------------------------------------------
# No rest to ask for
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nobody_can_ask_it_to_rest_and_research_still_refuses(tmp_path, monkeypatch):
    config = RuntimeConfig(data_dir=str(tmp_path / "ordinary"), owner_token=TEST_OWNER_TOKEN)
    monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(tmp_path / "runtime_config.yaml"))
    config.write_yaml(api.RUNTIME_CONFIG_PATH)
    ordinary = SessionManager(config, backend_factory=lambda: ReadingBackend(plain))
    research, _ = research_manager(tmp_path / "research")
    api.set_pipeline(None)
    try:
        async with client(api.app) as http:
            for manager, statuses in ((ordinary, {404}), (research, {409, 404})):
                api.set_session_manager(manager)
                answers = {path: (await http.post(path, json={"hours": 2.0, "user_id": "ann"})).status_code
                           for path in REST_ROUTES}
                assert set(answers.values()) == statuses, answers
                assert not manager.active_sessions
            # In research the refusal is what it was; the owner's own route was never on its list.
            assert {path for path, status in answers.items() if status == 409} == set(REST_ROUTES[:3])
        assert not any("rest" in path.strip("/").split("/") for path in api.app.openapi()["paths"])
    finally:
        api.set_session_manager(None)
        await ordinary.shutdown()
        await research.shutdown()


def test_the_pages_have_no_rest_button_and_show_energy_only_where_a_research_character_has_it():
    pages = {path.name: path.read_text(encoding="utf-8") for path in STATIC.iterdir() if path.suffix in {".html", ".js", ".css"}}
    assert {"admin.html", "testing.js", "study.js", "persona.js"} <= set(pages)
    assert [name for name, page in pages.items() if "testingRestBtn" in page or re.search(r"/rest\b", page)] == []
    assert {name for name, page in pages.items() if names_energy(page)} == {"persona.js", "persona.css"}
    assert "modulators.energy ? [...emotionSeries, energySeries] : emotionSeries" in pages["persona.js"]
    assert "rests at" in pages["testing.js"] and "rests at" in pages["admin.js"] and "rests at" in pages["persona.js"]


# ---------------------------------------------------------------------------
# What the study log says of the mood and of the hurt it holds
# ---------------------------------------------------------------------------


def test_every_moment_says_what_it_did_to_the_mood():
    lived = [entry for entry in the_day().entries if entry["kind"] in {CHAT_TURN, OWN_ACTIVITY}]
    assert {entry["turn_id"].partition(":")[0] for entry in lived} >= {"1", "2", "3", "wake", "own"}
    for entry in lived:
        record = entry["record"]
        assert set(record["mood"]) == MOOD and "energy_used" not in record and not names_energy(record)
        assert record["mood"]["valence_after"] == record["state_after"]["valence"]
    born = profile_of("mentor")
    insulted, asked = moment("2")["mood"], moment("3")["mood"]
    assert insulted["valence_before"] == insulted["home"] == born.home > insulted["valence_after"]
    # What the next one finds is where the hour between them took it, by the profile both name.
    assert asked["valence_before"] == pytest.approx(eased(born, insulted["valence_after"], 1))
    assert {name: asked[name] for name in born.to_dict()} == born.to_dict()


def test_the_owner_sees_how_the_hurt_it_holds_fades():
    for turn_id in ("2", "3", "own:4"):
        record = moment(turn_id)
        standing, decision = record["relationship_state"], decide_from_record(record["decision"])
        held = decision.relationship
        assert {name: standing[name] for name in POOLS} == {name: getattr(held, name) for name in POOLS}
        assert (standing["injury"], standing["grievance"], standing["trust"]) == (held.h, held.r, decision.state.trust)
        # V: what the relationship is worth, which the pace follows (``relationship_pace``).
        assert standing["closeness"] == closeness(decision.personality, decision.state.trust, decision.state.bonding)
    insulted, asked = moment("2")["relationship_state"], moment("3")["relationship_state"]
    assert 0 < insulted["h_tail"] < insulted["injury"] and 0 < insulted["r_tail"] < insulted["grievance"]
    # An hour later the fast part is all but gone, and what is left is mostly the slow one.
    assert asked["injury"] < 0.6 * insulted["injury"] and asked["h_tail"] / asked["injury"] > 0.9
    person, = moment("wake:1")["people"]
    assert POOLS | {"closeness", "injury", "grievance", "trust"} <= set(person)
    assert 0 < person["r_tail"] < person["grievance"] < asked["grievance"]


def test_a_hurt_kept_from_before_shows_no_parts_it_does_not_have():
    for version in (LEGACY_STATE_VERSION, SCRUTINY_STATE_VERSION):
        assert injury_pools(RelationshipDynamics(schema_version=version, h=0.4, r=0.2)) == {}
    assert set(injury_pools(RelationshipDynamics(h=0.4, r=0.2))) == POOLS


@pytest.mark.parametrize(("domain", "key"), [
    ("traits", "calm"), ("traits", "warm"), ("drives", "attachment"), ("dispositions", "forgiveness"), ("traits", "curious")])
def test_learning_that_changes_how_its_mood_works_records_the_mood_before_and_after(tmp_path, domain, key):
    with configuration_scope(soul("mentor")), LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path / "data"))) as store:
        before = mood_profile_from_self(store.effective_self()).to_dict()
        result = read(store, ScriptedDigest([core(domain=domain, key=key, touches_records=[record_tie()])]))
        after = mood_profile_from_self(store.effective_self()).to_dict()
        assert result["steps"][0]["status"] == "accepted" and result["changes"] == 1
        cycle = store.learning_cycle(result["cycle_id"])
        if key == "curious":   # no part of its mood
            assert before == after and "mood_profile" not in result and "mood_profile" not in cycle
        else:
            assert before != after and result["mood_profile"] == cycle["mood_profile"] == {"before": before, "after": after}


def test_the_study_page_shows_what_the_study_log_keeps():
    day = the_day()
    change = day.read["mood_profile"]
    assert change["before"] == profile_of("mentor").to_dict() != change["after"]
    learned = [entry["record"]["learning_cycle"] for entry in day.entries if entry["kind"] == "learning_cycle"]
    assert [cycle["mood_profile"] for cycle in learned if "mood_profile" in cycle] == [change]
    assert [cycle["mood_profile"] for cycle in day.development["cycles"] if "mood_profile" in cycle] == [change]
    study, shared = ((STATIC / name).read_text(encoding="utf-8") for name in ("study.js", "learning-cycle.js"))
    for shown in ("moodBlock(record.mood)", "standingBlock(record.relationship_state)", "peopleBlock(record.people)",
                  "moodProfileChange(development.mood_profile)"):
        assert shown in study
    assert "moodProfileChange(cycle.mood_profile)" in shared
    assert all(f"{name}: " in shared for name in POOLS) and all(f"mood.{name}" in study for name in MOOD)


# ---------------------------------------------------------------------------
# Everything before it
# ---------------------------------------------------------------------------


@to_the_last_digit
@pytest.mark.parametrize("table", [
    lambda: mood_sim.mood_table(mood_sim.mood_rows()), mood_sim.curve_table,
    lambda: mood_sim.grievance_table(mood_sim.grievance_rows()),
], ids=["moods", "how a hurt fades", "grievance left"])
def test_the_round_document_holds_the_tables_mood_sim_prints(table):
    assert table() in (ROOT / "docs/development/round-m-mood.md").read_text(encoding="utf-8")


def test_every_stored_decision_and_research_mode_are_as_they_were(tmp_path, monkeypatch):
    monkeypatch.setattr(clock, "time", lambda: NOW)   # when the research run was recorded
    assert VERSIONS[0] == "1.4" and VERSIONS[-1] == "1.14" and RESEARCH_POLICY_VERSION == "willingness-1.6"
    for version in VERSIONS:
        for record in stored(version):
            assert decide_from_record(record).to_dict() == record, (version, record["turn_id"])
    assert {version: digest(earlier_wake(version).to_dict()) for version in HEAD_WAKES} == HEAD_WAKES
    assert research_snapshot(tmp_path) == HEAD_RESEARCH
