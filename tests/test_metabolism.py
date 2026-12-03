"""Metabolism tests: drive decay continues while legacy beliefs and themes stay inert history (B.3)."""

from __future__ import annotations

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


def test_old_consolidation_and_belief_revision_methods_are_removed(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        assert not hasattr(store, "consolidate_themes")
        assert not hasattr(store, "revise_beliefs_against_evidence")
        assert not hasattr(store, "_detect_drive_gaps")
        assert not hasattr(store, "synthesize_dispositions")


def test_legacy_beliefs_and_theme_rows_remain_untouched_history_across_decay(tmp_path):
    """Stored legacy beliefs and theme_signatures stay in SQLite as history
    without being deleted, revoked, promoted, or fed into prompt_context()."""
    config = _config(tmp_path)
    now = time.time()
    with LifeHistoryStore(config) as store:
        store._conn.execute(
            """
            INSERT INTO beliefs
            (key, statement, confidence, status, created_at, updated_at,
             source_experience_id, evidence)
            VALUES ('autonomy', 'Autonomy is freedom.', 0.5, 'active', ?, ?, NULL, 'seed')
            """,
            (now, now),
        )
        store._conn.execute(
            """
            INSERT INTO theme_signatures
            (signature, first_seen, last_seen, reinforcement_count,
             accrued_weight, conflicting_count)
            VALUES ('learning:practice', ?, ?, 6, 0.9, 0)
            """,
            (now, now),
        )
        store._conn.commit()

        result = store.decay_step(elapsed_days=90.0)
        assert set(result) == {"drives"}

        belief = store._conn.execute(
            "SELECT confidence, status FROM beliefs WHERE key = 'autonomy'"
        ).fetchone()
        theme = store._conn.execute(
            "SELECT accrued_weight FROM theme_signatures WHERE signature = 'learning:practice'"
        ).fetchone()

        assert belief["status"] == "active"
        assert float(belief["confidence"]) == pytest.approx(0.5)
        assert float(theme["accrued_weight"]) == pytest.approx(0.9)
        assert store.prompt_context()["beliefs"] == []
        assert store.list_open_questions() == []


def test_thirty_days_elapsed_halves_drive_deltas(tmp_path):
    """decay_step with elapsed_days=30 should multiply each drive delta by 0.5."""
    config = _config(tmp_path)
    now = time.time()
    with LifeHistoryStore(config) as store:
        store._conn.execute(
            "UPDATE drive_states SET value = ?, updated_at = ? WHERE name = 'autonomy'",
            (0.8, now),
        )
        store._conn.commit()

        result = store.decay_step(elapsed_days=30.0)

        autonomy = store._conn.execute(
            "SELECT value FROM drive_states WHERE name = 'autonomy'"
        ).fetchone()

    assert result["drives"] >= 1
    assert float(autonomy["value"]) == pytest.approx(0.65, rel=1e-3)


def test_wall_clock_decay_skips_when_under_one_day_elapsed(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        first = store.wall_clock_decay()
        second = store.wall_clock_decay()

    assert first["decayed"] is False
    assert first["elapsed_days"] < 0.001
    assert second["decayed"] is False
    assert second["elapsed_days"] < 0.001


def test_wall_clock_decay_runs_after_one_day(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._conn.execute(
            "UPDATE drive_states SET value = 0.8 WHERE name = 'autonomy'"
        )
        thirty_one_days_ago = time.time() - (31 * 86400)
        store._conn.execute(
            "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
            (thirty_one_days_ago,),
        )
        store._conn.commit()

        outcome = store.wall_clock_decay()

        autonomy = store._conn.execute(
            "SELECT value FROM drive_states WHERE name = 'autonomy'"
        ).fetchone()

    assert outcome["decayed"] is True
    assert outcome["elapsed_days"] >= 31.0
    assert float(autonomy["value"]) == pytest.approx(0.646, abs=0.01)


def test_wall_clock_decay_self_corrects_future_timestamp(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        future = time.time() + (10 * 86400)
        store._conn.execute(
            "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
            (future,),
        )
        store._conn.commit()

        outcome = store.wall_clock_decay(min_elapsed_days=0.0)
        assert outcome["decayed"] is False
        anchored = store._conn.execute(
            "SELECT last_decay_at FROM metabolism_state WHERE id = 1"
        ).fetchone()["last_decay_at"]
        assert float(anchored) <= time.time() + 1.0

        store._conn.execute(
            "UPDATE drive_states SET value = 0.8 WHERE name = 'autonomy'"
        )
        store._conn.execute(
            "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
            (time.time() - 31 * 86400,),
        )
        store._conn.commit()
        assert store.wall_clock_decay()["decayed"] is True
