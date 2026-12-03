from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

from core.appraisal import appraise_message_llm
from core.types import DetectedEmotion
from runtime.config import RuntimeConfig
from runtime.life_history import LifeHistoryStore
from tests.test_autobiographical_learning import _pipeline, _salient
from tests.test_life_history import FakeDigestLLM, _drive_digest_payload


@pytest.mark.parametrize("error", [requests.Timeout(), requests.HTTPError(), RuntimeError()])
def test_appraisal_backend_failures_return_fallback(error):
    class Backend:
        def generate(self, system_prompt, user_message):
            raise error

    assert appraise_message_llm("Please help", DetectedEmotion(), Backend()) is None


def test_first_autobiography_initializes_identity(tmp_path):
    pipeline = _pipeline(tmp_path, enabled=True, digests=True)
    try:
        pipeline._maybe_ingest_autobiography(_salient(), "alice")
        with LifeHistoryStore(pipeline._runtime_config, read_only=True) as store:
            assert store.overview()["counts"]["experiences"] == 1
    finally:
        pipeline.close()


def test_digest_inference_does_not_lock_context_readers(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        class Backend:
            def generate(self, system_prompt, user_message):
                assert not store._conn.in_transaction

                def read():
                    with LifeHistoryStore(config) as reader:
                        return reader.prompt_context()

                with ThreadPoolExecutor(max_workers=1) as executor:
                    assert "drives" in executor.submit(read).result(timeout=2)
                return _drive_digest_payload(0.1)

        store.ingest_pasted_text(title="Autonomy", text="Autonomy develops.", llm_client=Backend())


def test_metabolism_rolls_back_clock_and_drive_state_together(tmp_path, monkeypatch):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        store._conn.execute("UPDATE drive_states SET value = 0.8 WHERE name = 'autonomy'")
        previous = time.time() - 30 * 86400
        store._conn.execute("UPDATE metabolism_state SET last_decay_at = ?", (previous,))
        store._conn.commit()
        original = store.decay_step

        def fail(*, elapsed_days=1.0, _commit=True):
            original(elapsed_days=elapsed_days, _commit=_commit)
            raise RuntimeError("decay failed")

        monkeypatch.setattr(store, "decay_step", fail)
        with pytest.raises(RuntimeError):
            store.wall_clock_decay()
        drive = next(d for d in store.list_drives() if d["name"] == "autonomy")
        assert drive["value"] == pytest.approx(0.8)

        monkeypatch.setattr(store, "decay_step", original)
        store.wall_clock_decay()
        drive = next(d for d in store.list_drives() if d["name"] == "autonomy")
        assert drive["value"] < 0.8
        assert store.wall_clock_decay()["decayed"] is False


def test_repeated_theme_ingest_writes_no_theme_signatures_or_beliefs(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        for idx in range(6):
            store.ingest_pasted_text(
                title=f"Recurring {idx}",
                text="Autonomy continuity",
                llm_client=FakeDigestLLM(_drive_digest_payload(0.1)),
            )
        assert store._conn.execute("SELECT COUNT(*) FROM theme_signatures").fetchone()[0] == 0
        assert store.list_beliefs() == []
        assert store.list_open_questions() == []
        assert not hasattr(store, "consolidate_themes")
        assert not hasattr(store, "revise_beliefs_against_evidence")


def test_occurrence_id_deduplicates_retry_but_not_separate_experiences(tmp_path):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        for occurrence in ("first", "first", "second"):
            store.ingest_external_text(
                title="Same",
                text="Repeated event",
                source_type="self_reflection",
                source_ref=occurrence,
                metadata={"occurrence_id": occurrence},
            )
        assert store.overview()["counts"]["experiences"] == 2


def test_concurrent_metabolism_ticks_apply_one_interval(tmp_path, monkeypatch):
    config = RuntimeConfig(data_dir=str(tmp_path))
    now = time.time()
    monkeypatch.setattr("runtime.life_history.time.time", lambda: now)
    with LifeHistoryStore(config) as store:
        store._conn.execute("UPDATE drive_states SET value = 0.8 WHERE name = 'autonomy'")
        store._conn.execute("UPDATE metabolism_state SET last_decay_at=?", (now - 30 * 86400,))
        store._conn.commit()

    def tick():
        with LifeHistoryStore(config) as store:
            return store.wall_clock_decay()["decayed"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: tick(), range(2)))
    assert sorted(results) == [False, True]
    with LifeHistoryStore(config, read_only=True) as store:
        drive = next(d for d in store.list_drives() if d["name"] == "autonomy")
        # 30 days with 30-day drive half-life moves 0.8 halfway to baseline 0.5 -> 0.65.
        assert drive["value"] == pytest.approx(0.65, abs=0.01)


def test_failure_rolls_back_experience_transaction(tmp_path, monkeypatch):
    config = RuntimeConfig(data_dir=str(tmp_path))
    with LifeHistoryStore(config) as store:
        def fail(*args, **kwargs):
            raise RuntimeError("mid-batch failure")

        monkeypatch.setattr(store.developing, "consolidate", fail)
        with pytest.raises(RuntimeError):
            store.ingest_pasted_text(
                title="Experience", text="Autonomy grows.", llm_client=FakeDigestLLM(_drive_digest_payload(0.1))
            )
        assert store.overview()["counts"]["experiences"] == 0
        assert not store.list_open_questions()
