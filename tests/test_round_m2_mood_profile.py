"""Round M2: where a character's mood rests, how far it swings and how fast it returns.

All three follow from the character's own settings as they stand now (``core/mood_profile.py``) and are
set before any time passes for its mood, on every path. What it lives through moves valence by its own
swing; the tone of a message does not, because its weight already counts how calm the character is.
Research mode has no profile and keeps its mood.
"""
from __future__ import annotations

import json
import math
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import interface.api as interface_api
from config.glossary import meaning
from config.loader import OpenRookConfig, SoulConfig, configuration_scope, reset_config
from config.presets import PRESET_ORDER, identity_preset
from core.clock import clock
from core.contagion import tone_coupling
from core.dignity import CONTROLS_HEADER
from core.dual_process.generator import _build_modulator_section
from core.emotional_engine import EmotionalEngine
from core.mood_profile import MoodProfile, mood_profile_from_self, mood_profile_from_soul
from core.own_life import LOOK_BACK, settle
from core.policy_versions import POLICY_VERSIONS, PolicyFeature, has_policy_feature
from core.types import PipelineContext
from core.willingness import (
    DecisionState, Perception, Personality, RelationshipDynamics, RequestComponent, decide, relationship_mood,
    relationship_mood_deltas,
)
from openrook_tools import mood_sim
from pipeline import CognitivePipeline
from runtime.config import RuntimeConfig
from runtime.developing_self import birth_state, record_id
from runtime.learning_reach import ReachContext, move_mood
from runtime.life_history import LifeHistoryStore
from runtime.offers import consider
from runtime.own_life import LifeStore, SharedMood, own_life_path
from runtime.sessions.manager import SessionManager
from tests._fakes import VaryingMockLLMBackend
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers
from tests.support.digests import ScriptedDigest
from tests.support.readings import ReadingBackend, conversation, hostility, plain, reading
from tests.support.reviews import ScriptedReviewer, passed
from tests.test_round_f1_self_actions import _interest_self, _make_tool_executor, _scripted_proposer, _under_way
from tests.test_round_g1_learning import core, read, record_tie
from tests.test_round_g1_learning import soul as keeper_of_records
from tests.test_round_g3_lookback import Model, authored, learn, remember, store_episodes, study, wake_pipe

ROOT = Path(__file__).resolve().parents[1]
NOW = 1_810_000_000.0
HOUR = 3600.0
# Where the mood of each shipped preset rests, its swing, and the hours half of the way back takes.
PRESETS = {
    "steady": (0.50, 1.00, 3.6),
    "operator": (0.42, 1.25, 9.9),
    "researcher": (0.48, 1.05, 3.6),
    "mentor": (0.60, 1.00, 1.3),
    "melancholic": (0.38, 1.55, 17.3),
}
SETTINGS = {"calm": "traits", "warm": "traits", "attachment": "drives", "forgiveness": "dispositions"}
TONE = {"arousal": 1.0, "valence": 0.0, "intensity": 1.0}
LOW = 0.10


@pytest.fixture(autouse=True)
def time_at(monkeypatch):
    now = [NOW]
    monkeypatch.setattr(clock, "time", lambda: now[0])
    return now


def soul(name: str) -> SoulConfig:
    return SoulConfig(**identity_preset(name))


def living_as(name: str):
    return configuration_scope(OpenRookConfig(soul=soul(name)))


def profile_of(name: str) -> MoodProfile:
    return mood_profile_from_soul(soul(name))


def resting(name: str) -> EmotionalEngine:
    """The mood of a preset at rest."""
    engine = EmotionalEngine()
    engine.set_profile(profile_of(name), initialize_valence=True)
    return engine


def eased(profile: MoodProfile, valence: float, hours: float) -> float:
    """Where this many hours take a mood that rests, and returns, by this profile."""
    return profile.home + (valence - profile.home) * 2 ** (-hours / profile.half_life_hours)


def holding(**settings) -> dict:
    """A self that holds exactly these settings."""
    held: dict = {"traits": {}, "drives": {}, "dispositions": {}}
    for name, value in settings.items():
        held[SETTINGS[name]][name] = value
    return held


def talk(tmp_path, script=plain, *, research: bool = False, **options) -> CognitivePipeline:
    """A conversation on its own: no manager, no shared mood."""
    tmp_path.mkdir(exist_ok=True)
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), research_mode=research, tools_enabled=False,
                           autobiographical_learning=False)
    return CognitivePipeline(ReadingBackend(script), db_path=str(tmp_path / "person.db"), runtime_config=config, **options)


def manager_in(tmp_path) -> SessionManager:
    """The app over this folder, with the character of the configuration in force born in it."""
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), tools_enabled=False)
    with LifeHistoryStore(config):
        pass   # here and not in a turn, whose worker thread does not see the test's configuration
    return SessionManager(config, backend_factory=lambda: ReadingBackend(plain))


def shared_in(config: RuntimeConfig) -> SharedMood:
    return SharedMood(LifeStore(own_life_path(config.data_dir)))


# ---------------------------------------------------------------------------
# The profile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESETS)
def test_each_preset_has_a_mood_of_its_own(name):
    home, gain, half_life = PRESETS[name]
    born = soul(name)
    profile = mood_profile_from_soul(born)
    assert profile.home == pytest.approx(home, abs=0.01)
    assert profile.gain == pytest.approx(gain)
    assert profile.half_life_hours == pytest.approx(half_life, rel=0.05)
    assert profile.half_life_seconds == profile.half_life_hours * HOUR
    assert profile.to_dict() == {"home": profile.home, "gain": profile.gain, "half_life_hours": profile.half_life_hours}
    # The loaded personality, its stored record and the self it is born with all say the same.
    assert profile == mood_profile_from_soul(asdict(born)) == mood_profile_from_self(birth_state(born))


@pytest.mark.parametrize("held", [None, {}, {"traits": None, "drives": []}, holding(), {"traits": {"curious": 0.9}}])
def test_a_character_without_the_settings_has_the_neutral_mood(held):
    for profile in (mood_profile_from_self(held), mood_profile_from_soul(held)):
        assert (profile.home, profile.gain, profile.half_life_hours) == pytest.approx((0.50, 1.00, 3.6), rel=0.01)


def test_a_missing_setting_is_neutral_and_an_authored_zero_is_a_zero():
    some = dict.fromkeys(SETTINGS, 0.6)
    for name in SETTINGS:
        others = {other: value for other, value in some.items() if other != name}
        missing = mood_profile_from_self(holding(**others))
        for unusable in (None, math.nan, math.inf, True, "0.3"):
            assert mood_profile_from_self(holding(**others, **{name: unusable})) == missing
        assert mood_profile_from_self(holding(**others, **{name: 0.6})) != missing
        if name != "warm":   # no warmth is what a character that says nothing of it has
            assert mood_profile_from_self(holding(**others, **{name: 0.0})) != missing
    # A missing calm is not the calm of someone without any.
    assert mood_profile_from_self(holding()).gain == 1.0
    assert mood_profile_from_self(holding(calm=0.0)).gain == 1.8
    assert mood_profile_from_self(holding(calm=0.0)).home == pytest.approx(0.30)


def test_the_settings_span_the_whole_range_and_a_drive_counts_at_its_level():
    lowest, highest = (mood_profile_from_self(holding(**dict.fromkeys(SETTINGS, value))) for value in (0.0, 1.0))
    assert (lowest.home, lowest.gain, lowest.half_life_hours) == pytest.approx((0.30, 1.80, 72.0))
    assert (highest.home, highest.gain, highest.half_life_hours) == pytest.approx((0.70, 0.80, 0.5))
    assert mood_profile_from_self(holding(**dict.fromkeys(SETTINGS, 7.0))) == highest
    level = {"value": 0.9, "baseline": 0.2, "birth_baseline": 0.2}
    assert mood_profile_from_self(holding(attachment=level)) == mood_profile_from_self(holding(attachment=0.9))


def test_the_profile_came_with_1_14():
    having = [has_policy_feature(version, PolicyFeature.MOOD_PROFILE) for version in POLICY_VERSIONS]
    assert having == [False] * having.index(True) + [True] * having.count(True)   # and every policy since has it
    assert tuple(POLICY_VERSIONS)[having.index(True)] == "willingness-1.14"


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESETS)
def test_time_passing_every_minute_is_time_passing_once(name):
    stepped, once = resting(name), resting(name)
    profile = profile_of(name)
    stepped.state.valence = LOW
    for minute in range(1, 2 * 24 * 60 + 1):
        stepped.decay(60)
        once.state.valence = LOW
        once.decay(60 * minute)
        assert abs(stepped.state.valence - once.state.valence) < 1e-12
    once.state.valence = LOW
    once.decay(profile.half_life_seconds)
    assert once.state.valence == pytest.approx((LOW + profile.home) / 2, abs=1e-12)


def test_an_engine_without_a_profile_is_what_it_was():
    engine = EmotionalEngine()
    assert engine.mood_profile is None and engine.state.valence == engine.baseline.valence == 0.5
    engine.state.valence = LOW
    engine.decay(1000)
    assert engine.state.valence == 0.5 + (LOW - 0.5) * math.exp(-0.693 * 1000 / engine.half_lives["valence"])
    # Asked for a swing it does not have, it moves by what it is given.
    engine.state.valence = 0.5
    engine.apply_deltas({"valence": -0.2})
    assert engine.state.valence == 0.3
    plainly, asked = EmotionalEngine(), EmotionalEngine()
    plainly.apply_contagion(0.9, 0.1, 0.8)
    asked.apply_contagion(0.9, 0.1, 0.8, gain=True)
    assert plainly.snapshot() == asked.snapshot()


def test_only_valence_follows_the_profile():
    engine, without = resting("melancholic"), EmotionalEngine()
    for mood in (engine, without):
        mood.state.arousal = mood.state.certainty = mood.state.bonding = 0.9
        mood.decay(300)
    left, right = engine.snapshot(), without.snapshot()
    assert left.pop("valence") == pytest.approx(profile_of("melancholic").home) and right.pop("valence") == 0.5
    assert left == right


@pytest.mark.parametrize("name", PRESETS)
def test_what_is_felt_moves_valence_by_the_characters_own_swing(name):
    engine, profile = resting(name), profile_of(name)
    felt = {"valence": -0.1, "arousal": 0.1, "certainty": -0.05, "no such modulator": 1.0}
    after = engine.after_deltas(felt)
    assert engine.state.valence == profile.home   # so far it was only asked
    engine.apply_deltas(felt)
    state = engine.state
    assert after == {"valence": state.valence, "arousal": state.arousal, "certainty": state.certainty}
    assert (state.valence, state.arousal, state.certainty) == pytest.approx((profile.home - 0.1 * profile.gain, 0.6, 0.45))
    before = state.valence
    engine.apply_deltas({"valence": 0.05}, gain=False)
    assert state.valence == pytest.approx(before + 0.05)
    engine.apply_deltas({"valence": -5.0})
    assert state.valence == 0.0


@pytest.mark.parametrize("name", PRESETS)
def test_a_tone_counts_calm_once_and_a_text_moves_it_by_its_swing(name):
    profile = profile_of(name)

    def moved(move) -> dict[str, float]:
        engine = resting(name)
        before = engine.snapshot()
        move(engine)
        return {key: value - before[key] for key, value in engine.snapshot().items()}

    # The weight of a turn's tone is ``tone_coupling``, which holds ``1 - calm``: no swing on top.
    weight = tone_coupling(soul(name).initial_traits["calm"], 0.5)
    assert moved(lambda engine: engine.apply_contagion(1.0, 0.0, weight))["valence"] == pytest.approx(
        -profile.home * weight * 0.3)
    text = moved(lambda engine: move_mood(engine, TONE, 1.0))
    assert text["valence"] == pytest.approx(-profile.home * 0.15 * 0.3 * profile.gain)
    assert text["arousal"] == pytest.approx(0.5 * 0.15 * 0.3)
    # However far it swings, one contagion stays within its bound.
    assert moved(lambda engine: engine.apply_contagion(1.0, 0.0, 9.0, gain=True))["valence"] == pytest.approx(-0.15)


@pytest.mark.parametrize("name", PRESETS)
def test_every_character_reads_as_neutral_at_rest_and_the_same_fall_reads_the_same(name):
    engine, steady = resting(name), resting("steady")
    assert engine.to_emotion_label() == "neutral"
    labels = set()
    for fall in (0.0, 0.04, 0.1, 0.25, 0.35):
        for arousal in (0.2, 0.5, 0.8):
            for mood in (engine, steady):
                mood.state.valence = mood.mood_profile.home - fall
                mood.state.arousal = arousal
            assert engine.to_emotion_label() == steady.to_emotion_label()
            labels.add(engine.to_emotion_label())
    assert {"neutral", "irritated", "sad", "fearful"} <= labels
    # Without a profile valence is read as it is.
    research = EmotionalEngine()
    research.state.valence = profile_of("melancholic").home
    assert research.to_emotion_label() == "irritated"


# ---------------------------------------------------------------------------
# Birth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "research", "rests"), [
    ("melancholic", False, 0.38), ("mentor", False, 0.60), ("melancholic", True, 0.50), ("mentor", True, 0.50)])
def test_a_newborn_starts_where_its_mood_rests(tmp_path, name, research, rests):
    with living_as(name), closing(talk(tmp_path, research=research)) as pipe:
        assert (pipe.engine.mood_profile is None) is research
        assert pipe.engine.state.valence == pytest.approx(rests, abs=0.01)
        pipe.process("Good day.", "ann")
        assert (pipe.engine.mood_profile is None) is research
        assert pipe.engine.state.valence == pytest.approx(rests, abs=0.01)


@pytest.mark.asyncio
async def test_only_a_mood_nobody_has_kept_starts_at_rest(tmp_path):
    home = profile_of("melancholic").home
    with living_as("melancholic"):
        for kept in (None, 0.7):   # born, then switched on again
            manager = manager_in(tmp_path)
            try:
                mood = manager._life.mood
                pipe = (await manager.ensure_session("web", "ann", "c")).pipeline
                assert pipe.engine is mood.engine
                assert pipe.engine.state.valence == (home if kept is None else kept)
                with pipe.engine.lock:
                    pipe.engine.state.valence = 0.7
                mood.save()
            finally:
                await manager.shutdown()


@pytest.mark.asyncio
async def test_the_mood_an_older_install_kept_with_a_conversation_is_not_reset(tmp_path):
    with living_as("melancholic"):
        first = manager_in(tmp_path)
        try:
            await first.handle_message("web", "ann", "c", "Good day.")
            with first._life.mood.engine.lock:
                first._life.mood.engine.state.valence = LOW
        finally:
            await first.shutdown()
        # Before one mood was shared it was saved with each conversation only.
        store = LifeStore(own_life_path(first.config.data_dir))
        assert store.get("mood")["modulator_snapshot"]["valence"] == LOW
        store._run("DELETE FROM state WHERE key = 'mood'")
        second = manager_in(tmp_path)
        try:
            pipe = (await second.ensure_session("web", "ann", "c")).pipeline
            assert pipe.engine is second._life.mood.engine and pipe.engine.state.valence == LOW
            assert pipe.engine.mood_profile == profile_of("melancholic")
        finally:
            await second.shutdown()


# ---------------------------------------------------------------------------
# Time passes by the profile, on every path
# ---------------------------------------------------------------------------


def test_eight_hours_leave_a_melancholic_low_where_they_leave_a_steady_character_recovered():
    assert eased(profile_of("melancholic"), LOW, 8) == pytest.approx(0.18, abs=0.005)
    assert eased(profile_of("steady"), LOW, 8) == pytest.approx(0.41, abs=0.005)


@pytest.mark.parametrize("path", ["turn", "wake", "rest", "restored"])
def test_time_passes_for_a_conversation_on_its_own_by_the_characters_mood(tmp_path, time_at, path):
    with living_as("melancholic"), closing(talk(tmp_path)) as pipe:
        pipe.process("Good day.", "ann")
        pipe.engine.state.valence = LOW
        snapshot = pipe.engine.snapshot()
        pipe.engine.set_profile(profile_of("mentor"))   # an outdated one, replaced before the time passes
        time_at[0] += 8 * HOUR
        if path == "turn":
            pipe.process("Good day.", "ann")
        elif path == "wake":
            moment = pipe.begin_wake()
            assert moment.decision.state.valence == pytest.approx(eased(profile_of("melancholic"), LOW, 8))
            pipe.end_wake(moment)
        elif path == "rest":
            pipe.apply_rest(8)
        else:
            pipe.restore_state(snapshot, saved_at=NOW)
        assert pipe.engine.mood_profile == profile_of("melancholic")
        assert pipe.engine.state.valence == pytest.approx(eased(profile_of("melancholic"), LOW, 8))


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["turn", "wake", "reading", "reading offline"])
async def test_the_time_it_was_switched_off_passes_by_the_characters_mood(tmp_path, time_at, path):
    expected = pytest.approx(eased(profile_of("melancholic"), LOW, 8))
    with living_as("melancholic"):
        first = manager_in(tmp_path)
        try:
            await first.handle_message("web", "ann", "c", "Good day.")
            with first._life.mood.engine.lock:
                first._life.mood.engine.state.valence = LOW
        finally:
            await first.shutdown()
        config = first.config

        time_at[0] += 8 * HOUR
        if path == "reading offline":   # nothing is running: the mood is the one that was saved
            with LifeHistoryStore(config) as store:
                mood = read(store, ScriptedDigest([], tone=TONE))["reading_mood"]
            assert mood["before"]["valence"] == expected
            assert shared_in(config).engine.state.valence == mood["after"]["valence"] < mood["before"]["valence"]
            return
        second = manager_in(tmp_path)
        try:
            life = second._life
            assert life.mood.engine.state.valence == LOW   # restored as it was left
            life.mood.engine.set_profile(profile_of("mentor"))   # an outdated one, replaced before the time passes
            if path == "turn":
                await second.handle_message("web", "ann", "c", "Good day.")
                assert life.mood.engine.state.valence == expected
            elif path == "wake":
                assert "action" in await life.wake()
                wake = study(config, "own_activity")[0]["record"]
                assert wake["decision"]["state"]["valence"] == expected
            else:
                reach = ReachContext(engine=life.mood.engine, shared_mood=life.mood)
                with LifeHistoryStore(config, reach=reach) as store:
                    assert read(store, ScriptedDigest([], tone=TONE))["reading_mood"]["before"]["valence"] == expected
            assert life.mood.engine.mood_profile == profile_of("melancholic")
        finally:
            await second.shutdown()


def offered(config: RuntimeConfig) -> int:
    """A document the owner has put before the character."""
    with LifeHistoryStore(config) as store:
        return store.offer_document(title="Tide tables", text="High water at the pier was forty minutes late.")["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["on its own", "in the app"])
@pytest.mark.parametrize("name", ["steady", "operator", "melancholic"])
async def test_an_offer_is_decided_in_the_mood_the_time_since_has_left(tmp_path, time_at, name, path):
    """Nothing else moves the clock here: no wake has come in ten days, and nobody has written."""
    profile = profile_of(name)
    low, rested = profile.home - 0.35, pytest.approx(eased(profile, profile.home - 0.35, 240), abs=1e-12)
    with living_as(name):
        if path == "on its own":
            with closing(talk(tmp_path)) as pipe:
                pipe.process("Good day.", "ann")
                pipe.engine.state.valence = low
                pipe.engine.set_profile(profile_of("mentor"))   # an outdated one, replaced before the time passes
                time_at[0] += 240 * HOUR
                answer = pipe.consider_offer("ann", offered(pipe._runtime_config))
                entry, engine = pipe.study_log.latest(person="ann"), pipe.engine
        else:
            manager = manager_in(tmp_path)
            try:
                await manager.handle_message("web", "ann", "c", "Good day.")
                engine = manager._life.mood.engine
                with engine.lock:
                    engine.state.valence = low
                    engine.set_profile(profile_of("mentor"))
                time_at[0] += 240 * HOUR
                app = SimpleNamespace(_load_runtime_config=lambda: manager.config, get_session_manager=lambda: manager)
                answer = await consider(app, offered(manager.config), "ann")
                entry = study(manager.config, "own_activity")[0]
            finally:
                await manager.shutdown()
    record = entry["record"]
    assert entry["turn_id"] == answer["turn_id"] and answer["relationship"] == {"used": "existing", "user_id": "ann"}
    assert record["decision"]["state"]["valence"] == rested
    # The ten days are not the document's doing. It said nothing that moves a mood.
    assert record["mood"] == {"valence_before": rested, "valence_after": record["mood"]["valence_before"], **profile.to_dict()}
    assert engine.state.valence == rested and engine.mood_profile == profile


def test_the_time_an_offer_lets_pass_does_not_pass_again(tmp_path, time_at):
    profile = profile_of("melancholic")
    with living_as("melancholic"), closing(talk(tmp_path)) as pipe:
        pipe.process("Good day.", "ann")
        offer = offered(pipe._runtime_config)
        pipe.engine.state.valence = LOW
        for hours, moment in ((8, lambda: pipe.consider_offer("ann", offer)), (8, lambda: pipe.process("Good day.", "ann")),
                              (12, lambda: pipe.process("Good day.", "ann")), (12, lambda: pipe.consider_offer("ann", offer)),
                              (20, lambda: pipe.end_wake(pipe.begin_wake())), (20, lambda: pipe.consider_offer("ann", offer))):
            time_at[0] = NOW + hours * HOUR
            moment()
            assert pipe.engine.state.valence == pytest.approx(eased(profile, LOW, hours)), hours


# ---------------------------------------------------------------------------
# The character develops, and its mood with it
# ---------------------------------------------------------------------------


class Reflection:
    """A model that thinks over what was read and draws the same conclusion about its own calm."""

    def generate(self, _system: str, _user: str) -> str:
        return json.dumps({"thought": "The first report was believed too soon.", "confidence": 1.0, "self_updates": [
            core(record=record_id("traits", "calm"), touches_records=[record_tie()])]})


@pytest.mark.parametrize("by", ["reading", "reflection", "reading offline", "reading with a mood of its own"])
def test_what_changes_its_calm_changes_its_mood_from_then_on(tmp_path, time_at, by):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    with configuration_scope(keeper_of_records()):
        with LifeHistoryStore(config) as store:
            read(store, ScriptedDigest([]))   # what it will think over; nothing in it changes the character
            born = mood_profile_from_self(store.effective_self())
        shared = shared_in(config)
        engine = shared.adopt(EmotionalEngine(), born)
        assert engine.state.valence == born.home
        engine.state.valence = LOW
        shared.save()

        time_at[0] += 8 * HOUR
        reach = {"reading offline": None, "reading with a mood of its own": ReachContext(engine=engine)}.get(
            by, ReachContext(engine=engine, shared_mood=shared))
        with LifeHistoryStore(config, reach=reach) as store:
            if by == "reflection":
                result = store.reflect_on_subject(subject={"topic": "tide records"}, llm_client=Reflection())
                step, = result["development"]["steps"]
            else:
                step, = read(store, ScriptedDigest([core(touches_records=[record_tie()])]))["steps"]
            assert step["status"] == "accepted"
            developed = mood_profile_from_self(store.effective_self())
        assert developed.gain > born.gain and developed.home < born.home

        if by == "reading with a mood of its own":   # no clock of the character's: no time passes here
            assert (engine.mood_profile, engine.state.valence) == (developed, LOW)
            return
        if by == "reading offline":
            shared = shared_in(config)
        # The hours before it changed were lived with the calm it had then.
        changed = eased(born, LOW, 8)
        assert shared.engine.state.valence == pytest.approx(changed)
        assert shared.engine.mood_profile == (None if by == "reading offline" else developed)
        time_at[0] += 8 * HOUR
        with closing(CognitivePipeline(ReadingBackend(plain), db_path=str(tmp_path / "p.db"), runtime_config=config)) as pipe:
            assert pipe.current_mood_profile() == developed   # as it is now, not as it was born
            shared.advance(profile=pipe.current_mood_profile())
        assert shared.engine.state.valence == pytest.approx(eased(developed, changed, 8))


def test_a_character_that_did_not_change_keeps_its_mood_untouched(tmp_path, time_at):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"))
    with configuration_scope(keeper_of_records()), LifeHistoryStore(config) as store:
        shared = shared_in(config)
        engine = shared.adopt(EmotionalEngine(), mood_profile_from_self(store.effective_self()))
        store.reach = ReachContext(engine=engine, shared_mood=shared)
        engine.state.valence = LOW
        time_at[0] += 8 * HOUR
        step, = read(store, ScriptedDigest([core()]))["steps"]   # no tie: it waits for a second experience
        assert step["status"] == "waiting_for_a_second_experience"
        assert engine.state.valence == LOW and shared.updated_at == NOW


# ---------------------------------------------------------------------------
# What it lives through
# ---------------------------------------------------------------------------


INSULT = "You are useless and everyone knows it."


@pytest.mark.parametrize("name", ["melancholic", "steady"])
def test_a_hurt_moves_the_mood_by_the_injury_and_the_characters_swing(tmp_path, name):
    script = reading(conversation(INSULT), target="assistant", move="attack", perception=hostility(INSULT))
    with living_as(name), closing(talk(tmp_path, script)) as pipe:
        pipe.process(INSULT, "ann")
        injury, profile = pipe._dynamics.h, profile_of(name)
        assert injury > 0.05
        assert pipe.engine.state.valence == pytest.approx(
            profile.home - injury * (0.3 + 0.4 * soul(name).dispositions["pride"]) * profile.gain)


GREETING, APOLOGY = "Hello again.", "I was unfair to you. I am sorry."
SAID = {
    INSULT: reading(conversation(INSULT), target="assistant", move="attack", perception=hostility(INSULT, intensity=1.0)),
    APOLOGY: reading(conversation(APOLOGY), target="assistant", move="apology", intent="repair", perception={
        "target_probability": 0.9, "repair_attempt": 0.9, "repair_credibility": 0.9, "repair_relevance": 0.9,
        "uncertainty": 0.1, "evidence": [{"ref": "m1", "observation": APOLOGY, "confidence": 0.9, "source": "model"}]}),
}


def left_alone(pipe: CognitivePipeline, name: str, hours: float) -> dict[str, float]:
    """The mood this conversation leaves, after these hours in which nobody says a word."""
    alone = resting(name)
    alone.set_context_shift(pipe.person_profiles.get_baseline_shift("ann"))
    alone.restore(pipe.engine.snapshot())
    alone.decay(hours * HOUR)
    return alone.snapshot()


@pytest.mark.parametrize("name", PRESETS)
def test_a_hurt_that_faded_with_time_is_no_good_news_at_the_next_message(tmp_path, time_at, name):
    with living_as(name), closing(talk(tmp_path, lambda text: SAID.get(text) or plain(text))) as pipe:
        pipe.process(INSULT, "ann")
        hurt, insulted = pipe._dynamics, pipe.engine.state.valence
        rested = left_alone(pipe, name, 72)
        assert rested["valence"] > insulted + 0.04
        time_at[0] += 72 * HOUR
        pipe.process(GREETING, "ann")
        # Nearly all of the injury is gone, and much of the grievance. The mood has had those three days as well,
        # so a greeting that brings nothing leaves it where they left it: no lift, and no closeness out of nothing.
        assert pipe._dynamics.h < 0.01 * hurt.h and pipe._dynamics.r < 0.8 * hurt.r
        assert pipe.engine.snapshot() == pytest.approx(rested, abs=1e-12)
        mood = pipe.study_log.latest(person="ann")["record"]["mood"]
        assert mood["valence_after"] == mood["valence_before"] == pytest.approx(rested["valence"], abs=1e-12)


@pytest.mark.parametrize("dated", [True, False], ids=["dated", "without a date"])
@pytest.mark.parametrize(("text", "way"), [(GREETING, 0), (APOLOGY, -1), (INSULT, 1)], ids=["greeting", "apology", "insult"])
@pytest.mark.parametrize("name", ["steady", "operator", "melancholic"])
def test_a_message_moves_the_mood_by_what_it_changes_in_the_hurt_and_no_more(tmp_path, time_at, name, text, way, dated):
    with living_as(name), closing(talk(tmp_path, lambda said: SAID.get(said) or plain(said))) as pipe:
        who = pipe.process(INSULT, "ann").debug.turn_decision.personality
        held, rested = pipe._dynamics, left_alone(pipe, name, 1)
        left = settle(held, who, DecisionState(), NOW + HOUR)   # what the hour alone leaves of the hurt
        assert 0.1 * held.h < left.h < 0.9 * held.h and left.r < held.r
        if not dated:   # then the time since the last turn is what it fades by
            pipe._dynamics = replace(held, updated_at=0.0)
        time_at[0] += HOUR
        pipe.process(text, "ann")
        injury, grievance = changes = pipe._dynamics.h - left.h, pipe._dynamics.r - left.r
        assert all(change * way > 1e-3 if way else abs(change) < 1e-12 for change in changes)
        state = pipe.engine.state
        assert (state.valence, state.arousal, state.bonding) == pytest.approx((
            rested["valence"] - injury * (0.3 + 0.4 * who.pride) * profile_of(name).gain,
            rested["arousal"] + injury * (0.25 + 0.35 * who.pride),
            rested["bonding"] - grievance * (0.15 + 0.2 * who.pride)), abs=1e-12)


def test_the_movements_of_an_encounter_are_the_ones_the_mood_took_before():
    who, state = Personality.from_soul(soul("mentor")), DecisionState(arousal=0.4, valence=0.6, bonding=0.45)
    calm, hurt = RelationshipDynamics(h=0.1, r=0.2), RelationshipDynamics(h=0.35, r=0.4)
    for previous, dynamics in ((calm, hurt), (hurt, calm), (calm, calm)):
        moved = relationship_mood_deltas(who, previous, dynamics, bonding=state.bonding, connection=0.7)
        assert [getattr(state, name) + moved[name] for name in ("arousal", "valence", "bonding")] == pytest.approx(
            relationship_mood(who, previous, dynamics, state, connection=0.7))


def test_the_tone_of_a_message_reaches_the_mood_by_calm_alone(tmp_path):
    script = reading(conversation("Everything went wrong today."), tone=TONE)
    with living_as("melancholic"), closing(talk(tmp_path, script)) as pipe:
        home = pipe.engine.state.valence
        pipe.process("Everything went wrong today.", "ann")
        assert pipe.engine.state.valence == pytest.approx(home - home * tone_coupling(0.25, 0.5) * 0.3)


def test_what_its_own_step_in_a_chat_brings_moves_the_mood_by_its_swing(tmp_path):
    config, executor, executed = _make_tool_executor(tmp_path)
    proposer, _ = _scripted_proposer("web.search", {"query": "magnetars"})
    current = _interest_self(weight=0.95)
    current["traits"]["calm"] = 0.3
    backend = ReadingBackend(lambda text: reading(conversation(text, evidence_refs=["self:interests:magnetars"]),
                                                  topics=["magnetars"]))
    with closing(CognitivePipeline(
            backend, tool_executor=executor, autonomy_level="assisted", runtime_config=config,
            life_history_provider=lambda: {"developing_self": current}, expression_reviewer=ScriptedReviewer(passed()),
            thought_writer=False, action_proposer=proposer)) as pipe:
        before = pipe.engine.state.valence
        _under_way(pipe).process("Tell me about magnetars.", "ann")
        assert executed["web.search"]
        assert pipe.engine.mood_profile == mood_profile_from_self(current) and pipe.engine.mood_profile.gain == 1.5
        assert pipe.engine.state.valence == pytest.approx(before + 0.02 * 1.5)   # a result that came back is worth 0.02


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["more_hostile", "less_hostile"])
async def test_a_look_back_records_the_mood_as_it_leaves_it(tmp_path, direction):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), tools_enabled=False)
    model, character = Model(direction), authored()
    character.soul.initial_traits["calm"] = 0.3
    with configuration_scope(character):
        manager = SessionManager(config, backend_factory=lambda: model)
        try:
            await remember(manager)
            engine = wake_pipe(manager).engine
            learn(config, store_episodes(config))
            assert (await manager._life.wake())["action"] == LOOK_BACK
            result = study(config, LOOK_BACK)[0]["record"]["look_back"]
            before, after = result["mood"]["before"], result["mood"]["after"]
            injury = result["after"]["injury"] - result["before"]["injury"]
            assert injury and engine.mood_profile.gain == pytest.approx(1.5)
            pride = character.soul.dispositions["pride"]
            assert after["valence"] == pytest.approx(before["valence"] - injury * (0.3 + 0.4 * pride) * 1.5)
            assert after["arousal"] == pytest.approx(before["arousal"] + injury * (0.25 + 0.35 * pride))
            assert {name: engine.snapshot()[name] for name in ("arousal", "valence", "bonding")} == {
                name: after[name] for name in ("arousal", "valence", "bonding")}
        finally:
            await manager.shutdown()


# ---------------------------------------------------------------------------
# What the writer is given and what the owner sees
# ---------------------------------------------------------------------------


def test_the_writer_is_given_where_the_mood_rests_as_data_and_research_is_not(tmp_path):
    home = profile_of("melancholic").home
    for research in (False, True):
        with living_as("melancholic"), closing(talk(tmp_path / str(research), research=research)) as pipe:
            pipe.process("Good day.", "ann")
            prompt, = [system for system, _ in pipe._llm_backend.calls if CONTROLS_HEADER in system]
            controls, _ = json.JSONDecoder().raw_decode(prompt.split(CONTROLS_HEADER, 1)[1])
            state = controls["continuous_state"]
            assert state["valence"] == (0.5 if research else home)
            assert state.get("valence_at_rest") == (None if research else home)
    # The section a prompt without a decision is given says the same.
    current = birth_state(soul("melancholic"))
    snapshot = {"arousal": 0.5, "valence": 0.2}
    shown, research, unknown = (_build_modulator_section(PipelineContext(modulator_snapshot=snapshot, **more)) for more in (
        {"developing_self": current}, {"developing_self": current, "research_mode": True}, {}))
    assert shown == "## Current Emotional State\n- arousal: 0.50\n- valence: 0.20 (rests at 0.38)\n"
    assert research == unknown == "## Current Emotional State\n- arousal: 0.50\n- valence: 0.20\n"


def test_the_owner_sees_the_mood_it_was_born_with_and_the_one_it_has_now(tmp_path, monkeypatch):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN)
    path = tmp_path / "runtime_config.yaml"
    config.write_yaml(str(path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
    monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "identity"))
    monkeypatch.setattr(interface_api, "create_llm_backend", lambda _config: VaryingMockLLMBackend(response="I see."))
    reset_config()
    interface_api.set_pipeline(None)
    interface_api.set_session_manager(None)
    try:
        client = TestClient(interface_api.app, headers=owner_headers())
        body = {key: value for key, value in identity_preset("melancholic").items()
                if key not in {"schema_version", "character_seed"}}
        assert client.post("/admin/soul", json=body).status_code == 200
        born = profile_of("melancholic").to_dict()
        shown = client.get("/admin/character").json()
        assert shown["born_mood"] == born and shown["now"] is None and shown["now_mood"] is None

        assert client.post("/chat", json={"message": "Hello", "user_id": "ann", "chat_id": "c"}).status_code == 200
        with LifeHistoryStore(config) as store:
            developed = store.effective_self()
            developed["traits"]["calm"] = 0.65
            store.developing._save(developed)
            store._conn.commit()
        shown = client.get("/admin/character").json()
        assert shown["born_as"]["initial_traits"]["calm"] == 0.25 and shown["now"]["traits"]["calm"] == 0.65
        assert shown["born_mood"] == born
        assert shown["now_mood"] == mood_profile_from_self(developed).to_dict() != born
        assert "mood" not in shown["born_as"] and "mood" not in shown["now"]   # it follows from them; it is not one of them

        RuntimeConfig(data_dir=config.data_dir, owner_token=TEST_OWNER_TOKEN, research_mode=True).write_yaml(str(path))
        interface_api.set_session_manager(None)
        shown = client.get("/admin/character").json()
        assert shown["research_mode"] is True and shown["born_mood"] is None and shown["now_mood"] is None
    finally:
        interface_api.set_session_manager(None)
        interface_api.set_pipeline(None)
        reset_config()

    script = (ROOT / "interface/static/character.js").read_text(encoding="utf-8")
    assert "bornAs(data.born_as || {}, data.born_mood), nowCard(data.now, data.now_mood)" in script
    assert script.count("    mood(profile),\n") == 2 and 'lines("Mood", {' in script


# ---------------------------------------------------------------------------
# The fifth preset
# ---------------------------------------------------------------------------


def test_the_melancholic_preset_is_a_whole_personality_that_answers_to_nobody():
    assert PRESET_ORDER == ("steady", "operator", "researcher", "mentor", "melancholic", "custom")
    made = soul("melancholic")
    assert made.initial_traits == {"calm": 0.25, "warm": 0.30, "thoughtful": 0.85, "sensitive": 0.85, "curious": 0.70,
                                   "reserved": 0.65, "blunt": 0.45}
    assert made.dispositions == {"pride": 0.60, "patience": 0.40, "forgiveness": 0.30, "assertiveness": 0.55}
    assert made.drives == {"attachment": 0.40, "curiosity": 0.65, "competence": 0.55, "autonomy": 0.75,
                           "continuity": 0.60, "repair": 0.45, "caution": 0.65}
    assert made.core_values == {"honesty": 0.90, "autonomy": 0.80, "kindness": 0.65, "justice": 0.75, "loyalty": 0.60,
                                "depth": 0.85}
    assert (made.self_preservation, made.spontaneity) == (0.60, 0.45)
    assert len(made.interests) == len(made.opinions) == 3
    # The reading is given a line of meaning for each of its values and traits.
    assert all(meaning("values", name) for name in made.core_values)
    assert all(meaning("traits", name) for name in made.initial_traits)

    who = Personality.from_self(birth_state(made))
    demand = RequestComponent("c0", "obey", kind="role", standing="lower", whose_say="speaker", autonomy_cost=0.95,
                              user_value=1.0, user_urgency=1.0, character_value=1.0)
    question = RequestComponent("c1", "what it makes of the book", kind="conversation", user_value=0.6)
    for state in (DecisionState(), DecisionState(trust=0.95, bonding=0.95)):
        decision = decide(who, state, RelationshipDynamics(), Perception(affiliation=0.9), (demand, question),
                          character_seed=0, relationship_id="ann", turn_id="t1", noise=0)
        assert [component.granted for component in decision.components] == [False, True]


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------


def test_the_simulation_prints_each_presets_mood_and_fails_when_time_does_not_add_up(monkeypatch, capsys):
    mood_sim.main(["--mood"])
    printed = capsys.readouterr().out
    rows = {cells[0]: cells[1:] for cells in ([cell.strip() for cell in line.strip("|").split("|")]
                                              for line in printed.splitlines()) if cells[0] in PRESETS}
    assert set(rows) == set(PRESETS) == set(mood_sim.PRESETS)
    for name, (rests, swing, half_life, _, back) in rows.items():
        profile = profile_of(name)
        assert (rests, swing, half_life) == (f"{profile.home:.2f}", f"×{profile.gain:.2f}", f"{profile.half_life_hours:.1f} h")
        # Back within 0.05 of where it rests, after a hurt of 0.30 as far as it swings and as valence goes.
        hours = profile.half_life_hours * math.log2(min(profile.home, 0.30 * profile.gain) / 0.05)
        assert float(back.removesuffix(" h")) == pytest.approx(hours, abs=0.1)
    assert "How a hurt fades" not in printed and "(it has to stay below 1e-12)" in printed
    monkeypatch.setattr(mood_sim, "passing_error", lambda: mood_sim.EXACT)
    with pytest.raises(SystemExit, match="away from passing once"):
        mood_sim.main([])
