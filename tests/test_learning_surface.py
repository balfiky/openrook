"""Tests for legacy open-question history preservation and removal of quota-gated surfacing (B.3)."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

import interface.api as interface_api
from core.own_life import own_matters
from core.self_intent import conversation_proposals, conversation_sources
from interface.api import app, set_pipeline, set_session_manager
from runtime.config import RuntimeConfig
from runtime.life_history import LifeHistoryStore
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers


def _config(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        tools_workspace=str(workspace),
    )


def _http_client(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        tools_workspace=str(workspace),
        llm_backend="mock",
        owner_token=TEST_OWNER_TOKEN,
    ).write_yaml(str(path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
    set_pipeline(None)
    set_session_manager(None)
    return TestClient(app, headers=owner_headers()), tmp_path / "data"


# ---------------------------------------------------------------------------
# Surfacing module removed; stored legacy questions never enter prompts/proposals
# ---------------------------------------------------------------------------

def test_learning_surface_module_is_removed():
    # A leftover compiled-cache folder from an older checkout must not count as the module.
    package = Path(__file__).resolve().parents[1] / "runtime" / "learning"
    assert not (package / "__init__.py").exists()
    assert not (package / "surface.py").exists()


def test_stored_open_questions_stay_history_and_never_enter_prompts_or_proposals(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._emit_open_question(
            prompt_text="What would help my curiosity?",
            source_kind="drive_gap",
            target_drive="curiosity",
            priority=0.7,
        )
        store._conn.commit()

        # Stored rows remain readable for history / Life History page.
        assert len(store.list_open_questions()) == 1

        # Normal-mode prompt context and retrieval carry none of them.
        assert store.prompt_context()["questions"] == []
        assert "open_questions" not in store.retrieve_relevant("curiosity")

        # Proposal and own-life builders ignore legacy questions even if passed.
        legacy_ctx = {"questions": store.list_open_questions()}
        sources = conversation_sources({}, legacy_ctx, 0.8)
        assert not any(ref.startswith("question:") for ref in sources)
        assert conversation_proposals({}, legacy_ctx, (), 0.8) == ()
        assert own_matters({}, legacy_ctx, 0.8) == ()


# ---------------------------------------------------------------------------
# Stored legacy question lifecycle (owner history page management)
# ---------------------------------------------------------------------------

def test_mark_question_pursuing_then_resolve(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._emit_open_question(
            prompt_text="x",
            source_kind="drive_gap",
            target_drive="competence",
        )
        store._conn.commit()
        q = store.list_open_questions()[0]

        assert store.mark_question_pursuing(q["id"]) is True
        assert store.mark_question_pursuing(q["id"]) is False

        assert store.resolve_open_question(q["id"], resolution_experience_id=42) is True
        row = store._conn.execute(
            "SELECT status, last_pursued_at, resolution_experience_id FROM open_questions WHERE id = ?",
            (q["id"],),
        ).fetchone()
        assert row["status"] == "resolved"
        assert row["last_pursued_at"]
        assert row["resolution_experience_id"] == 42


def test_resolve_unknown_question_returns_false(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        assert store.resolve_open_question(999) is False


def test_abandon_works_on_pursuing_questions(tmp_path):
    config = _config(tmp_path)
    with LifeHistoryStore(config) as store:
        store._emit_open_question(
            prompt_text="x", source_kind="drive_gap", target_drive="autonomy",
        )
        store._conn.commit()
        q = store.list_open_questions()[0]
        store.mark_question_pursuing(q["id"])

        assert store.abandon_open_question(q["id"]) is True


# ---------------------------------------------------------------------------
# Admin endpoints
# ---------------------------------------------------------------------------

def test_admin_resolve_endpoint(monkeypatch, tmp_path):
    client, _data = _http_client(monkeypatch, tmp_path)
    with client:
        with LifeHistoryStore(_load_api_config()) as store:
            store._emit_open_question(
                prompt_text="x",
                source_kind="drive_gap",
                target_drive="competence",
            )
            store._conn.commit()
            qid = store.list_open_questions()[0]["id"]

        # Old Life History mutation routes no longer answer.
        assert client.post(f"/admin/life/open-questions/{qid}/resolve").status_code == 404
        assert client.post(f"/admin/life/open-questions/{qid}/abandon").status_code == 404

        resp = client.post(f"/admin/testing/open-questions/{qid}/resolve")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True and body["id"] == qid and body["status"] == "resolved"
        assert body["recorded_entry_id"]

        # Recorded in the owner's Study log under kind="testing".
        entries = client.get("/study/entries", params={"kind": "testing"}).json()["entries"]
        assert any(e["entry_id"] == body["recorded_entry_id"] for e in entries)

        # Idempotent — second call 404s because no longer open/pursuing.
        resp2 = client.post(f"/admin/testing/open-questions/{qid}/resolve")
        assert resp2.status_code == 404
    set_pipeline(None)
    set_session_manager(None)


def test_admin_metabolism_tick_endpoint(monkeypatch, tmp_path):
    client, _data = _http_client(monkeypatch, tmp_path)
    with client:
        # Old Life History route no longer answers.
        assert client.post("/admin/life/metabolism/tick").status_code == 404

        # First call: just initialized, elapsed < 1 day, no-op.
        resp = client.post("/admin/testing/metabolism/tick")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["ok"] is True
        assert payload["decayed"] is False
        assert payload["recorded_entry_id"]

        with LifeHistoryStore(_load_api_config()) as store:
            store._conn.execute(
                "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
                (time.time() - 31 * 86400,),
            )
            store._conn.commit()

        resp2 = client.post("/admin/testing/metabolism/tick")
        assert resp2.status_code == 200
        payload2 = resp2.json()
        assert payload2["decayed"] is True
        assert payload2["recorded_entry_id"]

        entries = client.get("/study/entries", params={"kind": "testing"}).json()["entries"]
        ids = {e["entry_id"] for e in entries}
        assert {payload["recorded_entry_id"], payload2["recorded_entry_id"]} <= ids
    set_pipeline(None)
    set_session_manager(None)


def _load_api_config() -> RuntimeConfig:
    """Load whatever runtime config the API endpoint is using right now."""
    return interface_api._load_runtime_config()
