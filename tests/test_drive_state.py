import json
import time

import pytest
from httpx import ASGITransport, AsyncClient

from config.loader import OpenRookConfig, SoulConfig, configuration_scope
from core.willingness import Personality
from interface import api
from runtime.character_archive import archive_current, archive_root
from runtime.config import RuntimeConfig
from runtime.developing_self import record_id
from runtime.life_history import LifeHistoryStore
from runtime.sessions.manager import SessionManager
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers
from tests.support.digests import ScriptedDigest
from tests.support.readings import ReadingBackend, conversation, reading


@pytest.mark.asyncio
async def test_learning_reflection_decay_and_restart_use_the_drive_value_choice_reads(tmp_path, monkeypatch):
    config = RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token=TEST_OWNER_TOKEN,
                           life_enabled=False, tools_enabled=False)
    config_file = tmp_path / "runtime.yaml"
    config.write_yaml(str(config_file))
    monkeypatch.setattr(api, "RUNTIME_CONFIG_PATH", str(config_file))
    soul = SoulConfig(drives={"curiosity": 0.5})
    reflection_evidence = "The final survey found only routes already on the map."
    drive_id = record_id("drives", "curiosity")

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
                    "record": drive_id,
                }],
            })

    def check_rows(rows, expected):
        shown, = rows
        assert shown["name"] == "curiosity"
        assert shown["value"] == shown["baseline"] == expected
        if "birth_baseline" in shown:
            assert shown["birth_baseline"] == 0.5

    def check_drives(store, expected):
        state = store.effective_self()
        current = state["drives"]["curiosity"]
        assert Personality.from_self(state).value("self:drives:curiosity") == expected
        assert current["value"] == current["baseline"] == expected
        assert current["birth_baseline"] == 0.5
        overview = store.overview()
        assert overview["counts"]["drives"] == 1
        context = store.prompt_context()
        assert context["developing_self"] == state
        for rows in (
            store.list_drives(), overview["drives"],
            overview["snapshot"]["drive_drift"], overview["snapshot"]["dominant_drives"],
            context["all_drives"], store.retrieve_relevant("surveys")["drives"],
        ):
            check_rows(rows, expected)
        record = next(item for item in store.development_view()["records"] if item["id"] == drive_id)
        assert record["now"] == expected and record["born"] == 0.5
        if record["changes"]:
            assert record["changes"][0]["after"] == current

    def check_change_log(store):
        rows = store._conn.execute(
            "SELECT drive_name, before_value, after_value, delta FROM drive_changes ORDER BY id",
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            ("curiosity", before, after, after - before)
            for before, after in ((0.5, 0.52), (0.52, 0.51925), (0.51925, 0.5185))
        ]

    with configuration_scope(OpenRookConfig(soul=soul)), LifeHistoryStore(config) as store:
        check_drives(store, 0.5)
        for evidence in (
            "Scanning the coastal maps uncovered two hidden inlets.",
            "Tracing the old waterway revealed a forgotten landing.",
        ):
            result = store.ingest_pasted_text(
                title="New routes", text=evidence, llm_client=ScriptedDigest([proposal(evidence, 0.02)]),
            )
        assert result["evolution_events"][0]["after_state"] == "0.520"
        check_rows(result["drives"], 0.52)
        check_drives(store, 0.52)

        for evidence in (
            "The third survey repeated findings that were already known.",
            "Comparing the last two surveys revealed no additional routes.",
        ):
            result = store.ingest_pasted_text(
                title="Known routes", text=evidence, llm_client=ScriptedDigest([proposal(evidence, -0.00075)]),
            )
        assert result["development"]["changes"] == 1
        assert result["evolution_events"] == []
        check_rows(result["drives"], 0.51925)
        check_drives(store, 0.51925)

        store.ingest_pasted_text(title="Final survey", text=reflection_evidence, llm_client=ScriptedDigest([]))
        reflection = store.reflect_on_subject(subject={"topic": "Surveys"}, llm_client=Reflection())
        assert reflection["changed"]
        assert reflection["evolution_events"] == []
        check_drives(store, 0.5185)
        check_change_log(store)

        assert store.decay_step(elapsed_days=30) == {"drives": 0}
        check_drives(store, 0.5185)
        # Simulate a database written by the old code, with stale table levels.
        store._conn.execute("UPDATE drive_states SET value = 0.52, baseline = 0.51925")
        store._conn.execute("UPDATE metabolism_state SET last_decay_at = ?", (time.time() - 30 * 86400,))
        store._conn.commit()

    with LifeHistoryStore(config, read_only=True) as reopened:
        check_drives(reopened, 0.5185)
        check_change_log(reopened)

    message = "How has your curiosity changed?"
    backend = ReadingBackend({message: reading(conversation(message), about_self=True)})
    manager = SessionManager(config, backend_factory=lambda: backend)
    monkeypatch.setattr(api, "_session_manager", manager)
    try:
        async with AsyncClient(transport=ASGITransport(app=api.app), base_url="http://test",
                               headers=owner_headers()) as client:
            tick = await client.post("/admin/testing/metabolism/tick")
            assert tick.status_code == 200
            assert tick.json()["decayed"] and tick.json()["result"] == {"drives": 0}
            character = await client.get("/admin/character")
            assert character.json()["now"]["drives"] == {"curiosity": 0.5185}
            drives = await client.get("/admin/life/drives")
            check_rows(drives.json()["drives"], 0.5185)
            development = await client.get("/study/development")
            records = development.json()["records"]
            assert next(item["now"] for item in records if item["id"] == drive_id) == 0.5185

            reply = await client.post("/v1/chat", json={"message": message, "user_id": "owner", "include_debug": True})
            assert reply.status_code == 200
            debug = reply.json()["debug"]
            context = debug["life_history_context"]
            check_rows(context["all_drives"], 0.5185)
            check_rows(context["identity_records"]["drives"], 0.5185)
            assert dict(debug["turn_decision"]["personality"]["self_weights"])["self:drives:curiosity"] == 0.5185

            exported = await client.get("/study/export")
            entries = exported.json()["entries"]
            testing = next(entry for entry in entries if entry["entry_id"] == tick.json()["recorded_entry_id"])
            assert testing["record"]["result"] == {"drives": 0}
            turn = next(entry for entry in entries if entry["kind"] == "chat_turn")
            personality = turn["record"]["decision"]["personality"]
            assert dict(personality["self_weights"])["self:drives:curiosity"] == 0.5185
    finally:
        await manager.shutdown()

    archive = archive_current(config.data_dir, soul_file=None, reason="test")
    archived_db = archive_root(config.data_dir) / archive["id"] / "data" / "shared" / "life_history.db"
    with LifeHistoryStore(config, str(archived_db), read_only=True) as archived:
        check_drives(archived, 0.5185)
        check_change_log(archived)
