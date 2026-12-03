"""Tests confirming removal of the scripted daily learning / question quota (B.3)."""

from __future__ import annotations

import importlib.util

from runtime.config import RuntimeConfig
from runtime.life_history import LifeHistoryStore


def test_learning_budget_module_is_removed():
    assert importlib.util.find_spec("runtime.learning_budget") is None


def test_runtime_config_has_no_question_quota_fields():
    config = RuntimeConfig()
    assert not hasattr(config, "learning_budget_kind")
    assert not hasattr(config, "learning_max_questions_per_day")
    assert not hasattr(config, "learning_max_seconds_per_day")
    assert not hasattr(config, "learning_budget")


def test_legacy_yaml_with_question_quota_keys_still_loads(tmp_path):
    path = tmp_path / "runtime_config.yaml"
    path.write_text(
        "llm_backend: mock\n"
        "learning_budget_kind: local\n"
        "learning_max_questions_per_day: 3\n"
        "learning_max_seconds_per_day: 600\n",
        encoding="utf-8",
    )
    loaded = RuntimeConfig.from_yaml(str(path))
    assert loaded.llm_backend == "mock"
    assert not hasattr(loaded, "learning_max_questions_per_day")


def test_life_history_store_has_no_budget_quota_methods(tmp_path):
    with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path))) as store:
        assert not hasattr(store, "read_learning_budget")
        assert not hasattr(store, "consume_learning_budget")
