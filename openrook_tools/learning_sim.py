"""Report learning reach and the timing of offered study with local stores.

Run with python3 -m openrook_tools.learning_sim for G1, --offered for G2, or --look-back for G3.

The second table runs the real functions (``LifeHistoryStore.ingest_external_text``, digestion,
habituation, elasticity) on a clock the simulation controls, which is the one clock the developing
self reads. The last table runs real turns and wakes with scripted model answers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from config.loader import OpenRookConfig, SoulConfig, configuration_scope
from config.presets import presets_catalog
from core import spontaneity
from core.appraisal import READING_SYS_PROMPT
from core.clock import clock
from core.contagion import tone_coupling
from core.emotional_engine import EmotionalEngine
from core.mood_profile import MoodProfile, mood_profile_from_soul
from core.review import REVIEW_SYS_PROMPT
from core.self_intent import ACTION_PROPOSAL_SYS_PROMPT, PLAN_PROPOSAL_SYS_PROMPT
from core.study_record import decide_from_record
from core.willingness import DecisionState, Personality, promise_price
from openrook_tools.mood_sim import stored_hurt
from runtime.config import RuntimeConfig
from runtime.developing_self import SLOW_STEP, birth_state, record_id
from runtime.learning_reach import TIES_TO_PEOPLE, TIES_TO_RECORDS, move_mood, openness
from runtime.life_history import HISTORY_HEADING, OWN_PURSUIT, REFLECTION_PROMPT, LifeHistoryStore, compute_influence_weight
from runtime.look_back import LOOK_BACK_PROMPT
from runtime.sessions.manager import SessionManager
from runtime.tools import create_tool_executor

RESONANCES = (0.0, 0.25, 0.5, 0.75, 1.0)
READINGS = 30
START = 1_810_000_000.0
DAY = 86400.0
INTEREST = "archive prints"
TONE = {"arousal": 1.0, "valence": 0.0, "intensity": 1.0}


def _core_observation(text: str) -> dict:
    return {"domain": "traits", "record": record_id("traits", "calm"), "key": "calm",
            "delta": -1, "confidence": 1.0, "evidence": text, "evidence_kind": "observed_outcome",
            "reason": "The reading made an impression."}


def _one_encounter(store: LifeHistoryStore, resonance: float, open_mind: float) -> str:
    quote = "The record described a hurried response to an irreversible loss."
    influence = compute_influence_weight(
        source_recurrence=0.0, source_consistency_with_existing_themes=0.0, recency_decay_of_prior_similar=0.0,
        character_current_openness=store._drive_value("curiosity"), character_current_caution=store._drive_value("caution"))
    store.developing.consolidate(1, [_core_observation(quote)], text=quote, quality=1.0, influence=influence,
                                 reach=[{"resonance": resonance}], openness=open_mind)
    step = store.developing.last_steps[0]
    return f"{abs(step['size']):.3f} ({'passes' if step['status'] == 'accepted' else 'waits'})"


ORDINARY_SITTINGS = (30, 100)


def _ordinary_sittings(store: LifeHistoryStore) -> list[list[str]]:
    """Separate sittings, each carrying the same plain observation (no ties, resonance 0) that lowers
    calm, through the real digestion. Reports the state after thirty and after a hundred."""
    influence = compute_influence_weight(
        source_recurrence=0.0, source_consistency_with_existing_themes=0.0, recency_decay_of_prior_similar=0.0,
        character_current_openness=store._drive_value("curiosity"), character_current_caution=store._drive_value("caution"))
    birth = store.effective_self()["traits"]["calm"]
    largest = 0.0
    rows = []
    for sitting in range(1, max(ORDINARY_SITTINGS) + 1):
        quote = f"Sitting {sitting} described a hurried response to an irreversible loss."
        store.developing.consolidate(sitting, [_core_observation(quote)], text=quote, quality=1.0, influence=influence,
                                     sitting=f"sitting:{sitting}", reach=[{"resonance": 0.0}], openness=0.5)
        largest = max(largest, abs(store.developing.last_steps[0]["size"]))
        if sitting in ORDINARY_SITTINGS:
            final = store.effective_self()["traits"]["calm"]
            rows.append([str(sitting), f"{final:.3f}", f"{abs(birth - final):.3f}", f"{largest:.3f}"])
    return rows


class _Reading:
    def __init__(self, quote: str, tie: bool = True) -> None:
        self.quote = quote
        self.tie = tie

    def generate(self, _system: str, _user: str) -> str:
        interest = record_id("interests", INTEREST)
        observation = _core_observation(self.quote)
        tie = {TIES_TO_RECORDS: [{"record": interest, "evidence": self.quote}]} if self.tie else {}
        return json.dumps({"summary": "One more print examined.", "confidence": 1.0, "self_updates": [
            {**observation, **tie},
            {**observation, **tie, "domain": "interests", "record": interest, "key": INTEREST, "delta": 1},
        ]})


def _repeated_readings(store: LifeHistoryStore, spacing: float, tie: bool) -> dict:
    """Thirty readings, each touching one strongly held interest and proposing to lower calm, one
    ``spacing`` after the other on a clock the simulation moves."""
    now = START
    birth = store.effective_self()["traits"]["calm"]
    sizes, passed = [], 0
    clock.time = lambda: now
    try:
        for reading in range(1, READINGS + 1):
            quote = f"Print {reading} preserved a different step in the rescue effort."
            result = store.ingest_external_text(
                title=f"Print {reading}", text=json.dumps({"tool_outputs": [{"output": quote}]}),
                source_type=OWN_PURSUIT, source_ref=f"print:{reading}", llm_client=_Reading(quote, tie),
                metadata={"development_only": True})
            step = result["development"]["steps"][0]
            sizes.append(abs(step["size"]))
            passed += (step["reach"]["gate_sum"] or 0.0) > 1.0
            now += spacing
    finally:
        del clock.time
    final = store.effective_self()["traits"]["calm"]
    return {"final": final, "change": abs(birth - final), "largest": max(sizes), "passed": passed, "sizes": sizes}


def _spaced_runs(soul: SoulConfig, label: str, root: Path) -> list[list[str]]:
    rows = []
    wake = RuntimeConfig().life_wake_interval_seconds
    for name, spacing in ((f"{wake / 60:g} minutes", wake), ("a day", DAY)):
        runs = {}
        for tie in (True, False):
            with configuration_scope(OpenRookConfig(soul=soul)), \
                    LifeHistoryStore(RuntimeConfig(data_dir=str(root / f"{name}-{tie}"))) as store:
                runs[tie] = _repeated_readings(store, spacing, tie)
        run, control = runs[True], runs[False]
        # What resonance added, reading by reading: each step's excess over the same reading without
        # its ties. (Calm reaches its floor of 0 either way, so the totals alone would hide it.)
        added = sum(max(0.0, big - plain) for big, plain in zip(run["sizes"], control["sizes"]))
        rows.append([label, name, f"{run['final']:.3f}", f"{run['change']:.3f}", f"{control['change']:.3f}",
                     f"{added:.3f}", f"{run['largest']:.3f}",
                     f"{sum(size > SLOW_STEP + 1e-9 for size in run['sizes'])}", f"{run['passed']} of {READINGS}"])
    return rows


def _mood(personality: Personality, profile: MoodProfile) -> list[str]:
    changes = []
    for resonance in (0.0, 1.0, None):
        engine = EmotionalEngine()
        engine.set_profile(profile)
        before = engine.snapshot()
        if resonance is None:
            engine.apply_contagion(TONE["arousal"], TONE["valence"],
                                   tone_coupling(personality.calm, 0.5) * TONE["intensity"])
        else:
            move_mood(engine, TONE, resonance)
        after = engine.snapshot()
        changes.append(" / ".join(f"{after[key] - before[key]:+.5f}" for key in ("arousal", "valence")))
    return changes


def _table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(row) + " |" for row in [head, ["---"] * len(head), *rows])


class _OfferModel:
    """Supply the same reading of the offer and a valid digest in each run."""

    asking = "Study this tide record"
    text = ("The first observer logged a rising tide. The second kept the original report "
            "beside a corrected entry. The ledger records both the correction and its grounds.")

    def generate(self, system: str, user: str) -> str:
        if system.startswith(READING_SYS_PROMPT[:40]):
            return json.dumps({"language": "en", "perception": {}, "request_components": [{
                "kind": "task", "description": self.asking, "source_span": self.asking,
                "user_value": 0.9, "effort": 0.12, "tool": [{"name": "learning.intake", "arguments": [], "generate": []}],
            }]})
        if system.startswith(REVIEW_SYS_PROMPT[:25]):
            return json.dumps({"verdict": "pass", "findings": [], "confidence": 1, "reason": "Matches the decision."})
        if system.startswith((ACTION_PROPOSAL_SYS_PROMPT, PLAN_PROPOSAL_SYS_PROMPT)):
            return '{"action": null, "plan": null}'
        if system.startswith("Interpret the supplied"):
            return '{"summary": "The tide record keeps both reports.", "confidence": 1, "self_updates": []}'
        return "I have a moment to consider this."


class _SimulationSessions(SessionManager):
    async def _run_blocking(self, fn, *args, **kwargs):
        # Keep the offline wake on the simulation's clock and configuration scope.
        return fn(*args, **kwargs)


async def _offered_run(soul: SoulConfig, root: Path, *, close: bool) -> tuple[str, str, str]:
    config = RuntimeConfig(data_dir=str(root))
    now = START
    rng = random.Random(20261205)
    backend = _OfferModel()
    with configuration_scope(OpenRookConfig(soul=soul)), patch.object(clock, "time", lambda: now), \
            patch.object(spontaneity, "fresh_draw", lambda size: tuple(rng.uniform(-1, 1) for _ in range(size))), \
            patch.object(spontaneity, "SOURCE", "simulation-seed"):
        with LifeHistoryStore(config):
            pass
        manager = _SimulationSessions(config, backend_factory=lambda: backend,
                                      tool_executor_factory=lambda: create_tool_executor(config))
        try:
            session = await manager.ensure_session("web", "offerer", "chat")
            pipeline = session.pipeline
            profile = pipeline.person_profiles.get_or_create("offerer")
            profile.trust = 0.90 if close else 0.50
            pipeline.person_profiles.save(profile)
            with pipeline.engine.lock:
                pipeline.engine.state.bonding = 0.80 if close else 0.50
            await manager.handle_message("web", "offerer", "chat", backend.asking + ":\n" + backend.text)
            life = manager._life
            plans = life.store.open_plans()
            if not plans:
                return "Declined in turn", "0", "—"
            plan, = plans
            price = 0.0
            for count in range(1, int(DAY // config.life_wake_interval_seconds) + 1):
                now += config.life_wake_interval_seconds
                await life.wake()
                entry = life._life_pipeline().study_log.latest(kind="own_activity")
                decision = decide_from_record(entry["record"]["decision"])
                drop = next(option for option in decision.proposals if option.kind == "drop_plan" and option.plan_id == plan.id)
                price = promise_price(decision.personality, drop.plan_bond, drop.plan_progress,
                                      accepted=drop.plan_accepted, for_person=drop.plan_for_person)
                status = life.store.get_plan(plan.id).status
                if status in {"completed", "dropped"}:
                    return "Studied" if status == "completed" else "Dropped", str(count), f"{price:.4f}"
            return "Waiting after a day", str(count), f"{price:.4f}"
        finally:
            await manager.shutdown()


def tables() -> str:
    encounters, repeated, moods, ordinary = [], [], [], []
    with TemporaryDirectory(prefix="openrook-learning-sim-") as directory:
        for preset in presets_catalog():
            soul = SoulConfig(**preset["soul"])
            label, key = preset["label"], preset["key"]
            root = Path(directory) / key
            with configuration_scope(OpenRookConfig(soul=soul)):
                cells = []
                for resonance in RESONANCES:
                    config = RuntimeConfig(data_dir=str(root / str(resonance)))
                    with LifeHistoryStore(config) as store:
                        personality = Personality.from_self(store.effective_self())
                        open_mind = openness(personality)
                        cells.append(_one_encounter(store, resonance, open_mind))
                encounters.append([label, f"{open_mind:.4f}", *cells])
                moods.append([label, *_mood(personality, mood_profile_from_soul(soul))])

            with configuration_scope(OpenRookConfig(soul=soul)), \
                    LifeHistoryStore(RuntimeConfig(data_dir=str(root / "ordinary"))) as store:
                ordinary.extend([label, *row] for row in _ordinary_sittings(store))

            # Start the loop with the same strongly held interest in every preset.
            soul.interests = [*soul.interests, {"topic": INTEREST, "weight": 0.8, "why": "The prints hold details."}]
            repeated.extend(_spaced_runs(soul, label, root))

    return "\n\n".join([
        _table(["Preset", "Open-mindedness", *[f"{r:g}" for r in RESONANCES]], encounters),
        _table(["Preset", "Readings", "Final calm", "Change from birth", "Same readings without ties",
                "Added by resonance", "Largest step", "Steps over 0.03", "Passed the gate"], repeated),
        _table(["Preset", "Separate sittings", "Final calm", "Change from birth", "Largest step"], ordinary),
        _table(["Preset", "Text at 0", "Text at 1", "Live message"], moods),
    ])


def offered_table() -> str:
    rows = []
    with TemporaryDirectory(prefix="openrook-offered-learning-") as directory:
        for preset in presets_catalog():
            soul = SoulConfig(**preset["soul"])
            for close in (True, False):
                person = "Close person" if close else "Stranger"
                root = Path(directory) / preset["key"] / person
                outcome = asyncio.run(_offered_run(soul, root, close=close))
                rows.append([preset["label"], person, *outcome])
    return _table(["Preset", "Offered by", "Outcome", "Wakes", "Promise price"], rows)


LOOK_BACK_TOPIC = "first accounts"
LOOK_BACK_QUOTE = "The first account can leave out the perspective of someone who was there."
EARLIER_ACCOUNT = "You dismissed what the tide recorder wrote."
LOOK_BACK_PEOPLE = (("close", "Close", 0.15, 0.14, 0.90), ("grudge", "Grievance", 0.55, 0.65, 0.32))


class _LookBackModel(_OfferModel):
    """Ground the same change in both people's history, then vary the hindsight reading."""

    def __init__(self, direction: str) -> None:
        self.direction = direction

    def generate(self, system: str, user: str) -> str:
        if system == LOOK_BACK_PROMPT:
            data = json.loads(user)
            return json.dumps({"facts": [
                {"episode_id": episode["id"], "reading": self.direction, "quotation": EARLIER_ACCOUNT,
                 "target_probability": 1.0, "hostile_intent": 0.90 if self.direction == "more_hostile" else 0.05,
                 "intensity": 0.90, "personal_significance": 0.90, "expectation_violation": 0.90,
                 "confidence": 1.0}
                for episode in data["episodes"]
            ]})
        if HISTORY_HEADING in user and not system.startswith("Interpret the supplied interaction episode"):
            given = user.split(HISTORY_HEADING + "\n", 1)[1]
            history, _ = json.JSONDecoder().raw_decode(given)
            return json.dumps({"summary": LOOK_BACK_QUOTE, "confidence": 1, "self_updates": [{
                "domain": "opinions", "key": LOOK_BACK_TOPIC, "record": record_id("opinions", LOOK_BACK_TOPIC),
                "confidence": 1.0, "delta": 1, "evidence": LOOK_BACK_QUOTE, "evidence_kind": "interaction",
                "reason": "The account describes whose perspective the first entry can miss.",
                TIES_TO_PEOPLE: [{"person_id": person["person"], "evidence": EARLIER_ACCOUNT,
                                  "episode_ids": [episode["id"] for episode in person["episodes"]]}
                                 for person in history],
            }]})
        if system.startswith("Interpret the supplied interaction episode"):
            return '{"summary": "An earlier exchange.", "confidence": 1, "self_updates": []}'
        if system.startswith(REFLECTION_PROMPT):
            return '{"thought": "I considered what happened.", "confidence": 1, "self_updates": []}'
        return super().generate(system, user)


async def _look_back_run(soul: SoulConfig, root: Path, direction: str) -> list[list[str]]:
    config = RuntimeConfig(data_dir=str(root), tools_enabled=False)
    now = START
    rng = random.Random(20261205)
    backend = _LookBackModel(direction)
    with configuration_scope(OpenRookConfig(soul=soul)), patch.object(clock, "time", lambda: now), \
            patch.object(spontaneity, "fresh_draw", lambda size: tuple(rng.uniform(-1, 1) for _ in range(size))), \
            patch.object(spontaneity, "SOURCE", "simulation-seed"):
        manager = _SimulationSessions(config, backend_factory=lambda: backend)
        try:
            life = manager._life
            bonding, personality = 0.68, Personality.from_self(birth_state(soul))
            for name, _, injury, grievance, trust in LOOK_BACK_PEOPLE:
                session = await manager.ensure_session("console", name, "chat")
                pipeline = session.pipeline
                pipeline._ensure_bound_user(name)
                profile = pipeline.person_profiles.get_or_create(name)
                profile.trust = trust
                pipeline.person_profiles.save(profile)
                pipeline.relationship_memory.save_dynamics(name, stored_hurt(
                    personality, DecisionState(trust=trust, bonding=bonding), injury=injury, grievance=grievance, at=now), 0)
                pipeline._refresh_relationship_state(name)
                life.remember(session.session_key, session.rel_key, pipeline)
            engine = life._life_pipeline().engine
            with engine.lock:
                engine.state.bonding = bonding
            with LifeHistoryStore(config) as store:
                for name, *_ in LOOK_BACK_PEOPLE:
                    for episode in range(1, 4):
                        excerpt = f"{EARLIER_ACCOUNT} This was exchange {episode}."
                        store.ingest_external_text(
                            title=f"Exchange {episode}", text=json.dumps({"dialogue": [{"role": "user", "content": excerpt}]}),
                            source_type="conversation_learning_text", source_ref=f"{name}:{episode}", participants=[name],
                            llm_client=backend, metadata={"input_mode": "autobiographical", "source_person": f"console:{name}",
                                                          "development_only": True},
                        )
                store.ingest_pasted_text(title="An outside account", text=LOOK_BACK_QUOTE, llm_client=backend)
            wakes = int(DAY // config.life_wake_interval_seconds)
            chosen = 0
            for _ in range(wakes):
                now += config.life_wake_interval_seconds
                chosen += (await life.wake())["action"] == "look_back"
            study = life._life_pipeline().study_log
            last_day = {person.name: person for person in life.people(now)[0]}
            rows = []
            logged = 0
            for name, label, injury, grievance, trust in LOOK_BACK_PEOPLE:
                looks = study.entries(kind="look_back", person=name, limit=200, full=True)
                logged += len(looks)
                results = [entry["record"]["look_back"] for entry in looks if entry["record"]["look_back"]["status"] == "reviewed"]
                final = last_day[name]
                before = results[0]["before"] if results else {"injury": injury, "grievance": grievance, "trust": trust}
                after = results[0]["after"] if results else before
                moves = [f"{before[key]:.3f} → {after[key]:.3f}" for key in ("injury", "grievance", "trust")]
                damping = " / ".join(f"{fact['damping']:.3f}" for result in results for fact in result["facts"])
                end = " / ".join(f"{value:.3f}" for value in (final.dynamics.h, final.dynamics.r, final.trust))
                rows.append([label, direction.replace("_", " "), f"{len(looks)}/{wakes}", *moves, damping or "—", end])
            if logged != chosen:
                raise RuntimeError("A selected look-back did not reach the study log")
            return rows
        finally:
            await manager.shutdown()


def look_back_table() -> str:
    rows = []
    with TemporaryDirectory(prefix="openrook-look-back-") as directory:
        for preset in presets_catalog():
            soul = SoulConfig(**preset["soul"])
            soul.opinions = [*soul.opinions, {"topic": LOOK_BACK_TOPIC, "view": "The first account can miss a perspective.",
                                             "confidence": 0.36}]
            for direction in ("more_hostile", "less_hostile"):
                root = Path(directory) / preset["key"] / direction
                rows.extend([preset["label"], *row] for row in asyncio.run(_look_back_run(soul, root, direction)))
    return _table(["Preset", "Person", "Hindsight", "Look-backs/wakes", "Injury", "Grievance", "Trust",
                   "Damping by episode", "Day end (injury / grievance / trust)"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offered", action="store_true", help="Show the timing and promise prices of offered study.")
    mode.add_argument("--look-back", action="store_true", help="Show one day of looking back after a view changes.")
    args = parser.parse_args()
    print(look_back_table() if args.look_back else offered_table() if args.offered else tables())
