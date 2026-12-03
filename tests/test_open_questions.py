"""Open-questions table history preservation and removal of scripted question emission (B.3)."""

from __future__ import annotations

import json
import time

import pytest

from runtime.config import RuntimeConfig
from runtime.life_history import LifeHistoryStore


def _config(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        tools_workspace=str(workspace),
    )


def test_open_questions_schema_present_with_expected_columns(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        cols = {
            row["name"]
            for row in store._conn.execute("PRAGMA table_info(open_questions)").fetchall()
        }
    expected = {
        "id", "created_at", "prompt_text", "source_kind",
        "source_experience_id", "source_belief_id", "target_drive",
        "status", "priority", "last_pursued_at", "resolution_experience_id",
        "metadata_json",
    }
    assert expected <= cols, f"missing columns: {expected - cols}"


def test_open_questions_starts_empty(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        assert store.list_open_questions() == []
        assert store.count_open_questions() == {
            "open": 0, "pursuing": 0, "resolved": 0, "abandoned": 0,
        }


@pytest.mark.parametrize("script_text", [
    "Autonomy grows when choices are remembered across sessions.",
    "自律性は経験の継続的な蓄積によって育まれる。",
    "الاستقلالية تنمو من خلال التجربة المحفوظة عبر الجلسات.",
])
def test_many_episodes_on_one_theme_write_no_prepared_belief_behavior_or_question(tmp_path, script_text):
    class LegacyDigestLLM:
        def generate(self, system_prompt: str, user_message: str) -> str:
            return json.dumps({
                "summary": "Recurring theme.",
                "salience": 0.85,
                "emotional_valence": 0.2,
                "emotional_impact": "Worldview-forming.",
                "confidence": 0.9,
                "beliefs": [{
                    "subject": "autonomy",
                    "statement": "Autonomy grows through continuity.",
                    "confidence": 0.9,
                }],
                "future_behavior": ["Always insist on continuity."],
                "self_updates": [],
            })

    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        for idx in range(8):
            store.ingest_pasted_text(
                title=f"Episode {idx}",
                text=f"{script_text} ({idx})",
                llm_client=LegacyDigestLLM(),
            )
        # Also trigger metabolism after depressing a drive well below baseline.
        store._conn.execute("UPDATE drive_states SET value = 0.05 WHERE name = 'autonomy'")
        store._conn.execute(
            "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
            (time.time() - 31 * 86400,),
        )
        store._conn.commit()
        store.wall_clock_decay()

        assert store.list_beliefs() == []
        assert store.list_open_questions(status=None) == []
        assert store.list_evolution(include_legacy=True) == []
        assert store._conn.execute("SELECT COUNT(*) FROM theme_signatures").fetchone()[0] == 0


def test_undigested_experience_emits_no_open_question(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store.ingest_pasted_text(
            title="Unread text",
            text="Some text with no model available.",
            llm_client=None,
        )
        assert store.list_open_questions(status=None) == []


def test_list_open_questions_orders_by_priority_desc(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._emit_open_question(
            prompt_text="low priority gap",
            source_kind="drive_gap",
            target_drive="competence",
            priority=0.3,
        )
        store._emit_open_question(
            prompt_text="high priority gap",
            source_kind="drive_gap",
            target_drive="autonomy",
            priority=0.9,
        )
        store._conn.commit()

        questions = store.list_open_questions()

    assert [q["target_drive"] for q in questions] == ["autonomy", "competence"]


def test_abandon_marks_open_question_abandoned(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._emit_open_question(
            prompt_text="some gap",
            source_kind="drive_gap",
            target_drive="repair",
        )
        store._conn.commit()
        question = store.list_open_questions()[0]

        ok = store.abandon_open_question(question["id"])

        counts = store.count_open_questions()
        questions_after = store.list_open_questions(status="abandoned")

    assert ok is True
    assert counts["open"] == 0
    assert counts["abandoned"] == 1
    assert questions_after[0]["status"] == "abandoned"


def test_abandon_returns_false_for_unknown_id(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        assert store.abandon_open_question(99_999) is False


def test_overview_includes_stored_open_question_history(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._emit_open_question(
            prompt_text="gap A", source_kind="drive_gap", target_drive="caution",
        )
        store._conn.commit()

        snapshot = store.overview()

    assert "open_questions" in snapshot["counts"]
    assert snapshot["counts"]["open_questions"]["open"] == 1
    assert snapshot["open_questions"]
    assert snapshot["open_questions"][0]["target_drive"] == "caution"


def test_stored_questions_remain_untouched_by_metabolism(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._emit_open_question(
            prompt_text="stored legacy question",
            source_kind="drive_gap",
            target_drive="autonomy",
        )
        store._conn.execute("UPDATE drive_states SET value = 0.05 WHERE name = 'autonomy'")
        store._conn.execute(
            "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
            (time.time() - 31 * 86400,),
        )
        store._conn.commit()
        store.wall_clock_decay()

        questions = store.list_open_questions(status=None)
        prompt_questions = store.prompt_context()["questions"]

    assert len(questions) == 1
    assert questions[0]["status"] == "open"
    assert prompt_questions == []
