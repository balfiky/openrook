import json

import pytest

from config.loader import OpenRookConfig, SoulConfig, configuration_scope
from core.willingness import Personality
from runtime.config import RuntimeConfig
from runtime.developing_self import record_id
from runtime.life_history import LifeHistoryStore
from tests.support.digests import ScriptedDigest


def test_learning_reflection_decay_and_restart_preserve_both_drive_values(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    soul = SoulConfig(drives={"curiosity": 0.5})
    reflection_evidence = "The final survey found only routes already on the map."

    def proposal(evidence, delta):
        return {
            "domain": "drives",
            "key": "curiosity",
            "delta": delta,
            "confidence": 1.0,
            "reason": "The survey changed how worthwhile it felt to keep looking.",
            "evidence_kind": "experience",
            "evidence": evidence,
        }

    class Reflection:
        def generate(self, system_prompt, user_message):
            return json.dumps({
                "thought": "Another survey would add little.",
                "confidence": 1.0,
                "self_updates": [{
                    **proposal(reflection_evidence, -0.00075),
                    "record": record_id("drives", "curiosity"),
                }],
            })

    def check_drives(store, choice_value, table_value):
        state = store.effective_self()
        current = state["drives"]["curiosity"]
        expected = pytest.approx(choice_value, rel=0, abs=1e-12)
        assert Personality.from_self(state).value("self:drives:curiosity") == expected
        assert current["value"] == current["baseline"] == expected
        shown, = store.list_drives()
        assert shown["name"] == "curiosity"
        assert shown["value"] == pytest.approx(table_value, rel=0, abs=1e-12)
        assert shown["baseline"] == expected
        assert current["birth_baseline"] == shown["birth_baseline"] == 0.5

    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(config) as store:
        check_drives(store, 0.5, 0.5)
        for evidence in (
            "Scanning the coastal maps uncovered two hidden inlets.",
            "Tracing the old waterway revealed a forgotten landing.",
        ):
            result = store.ingest_pasted_text(
                title="New routes", text=evidence, llm_client=ScriptedDigest([proposal(evidence, 0.02)]),
            )
        assert result["evolution_events"][0]["after_state"] == "0.520"
        check_drives(store, 0.52, 0.52)

        for evidence in (
            "The third survey repeated findings that were already known.",
            "Comparing the last two surveys revealed no additional routes.",
        ):
            result = store.ingest_pasted_text(
                title="Known routes", text=evidence, llm_client=ScriptedDigest([proposal(evidence, -0.00075)]),
            )
        assert result["development"]["changes"] == 1
        assert result["evolution_events"] == []
        check_drives(store, 0.51925, 0.52)

        store.ingest_pasted_text(title="Final survey", text=reflection_evidence, llm_client=ScriptedDigest([]))
        reflection = store.reflect_on_subject(subject={"topic": "Surveys"}, llm_client=Reflection())
        assert reflection["changed"]
        assert reflection["evolution_events"] == []
        check_drives(store, 0.5185, 0.52)

        assert store.decay_step(elapsed_days=30) == {"drives": 1}
        check_drives(store, 0.5185, 0.51925)

    with LifeHistoryStore(config) as reopened:
        check_drives(reopened, 0.5185, 0.51925)
