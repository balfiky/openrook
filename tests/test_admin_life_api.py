from __future__ import annotations

import io

from fastapi.testclient import TestClient

import interface.api as interface_api
from interface.api import app, set_pipeline, set_session_manager
from runtime.config import RuntimeConfig
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers


class FakeDigestLLM:
    """Deterministic digest backend for admin intake tests (the character's own reading of a document)."""

    PAYLOAD = """
    {
      "summary": "Autonomy and learning change identity through experience.",
      "salience": 0.8,
      "emotional_valence": 0.2,
      "emotional_impact": "Worldview-forming.",
      "confidence": 0.85,
      "beliefs": [{
        "subject": "autonomy",
        "statement": "Autonomy grows through retained experience.",
        "reason": "The material framed identity as shaped by experience.",
        "confidence": 0.8
      }],
      "drive_changes": [{
        "name": "autonomy",
        "delta": 0.08,
        "reason": "The material increased self-direction pressure.",
        "confidence": 0.7
      }],
      "self_trait_changes": [],
      "future_behavior": []
    }
    """

    def generate(self, system_prompt: str, user_message: str) -> str:
        return self.PAYLOAD


def _client(monkeypatch, tmp_path, *, with_digest_llm: bool = False):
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
    if with_digest_llm:
        monkeypatch.setattr(
            interface_api,
            "_optional_life_llm_backend",
            lambda _config: FakeDigestLLM(),
        )
    set_pipeline(None)
    set_session_manager(None)
    return TestClient(app, headers=owner_headers()), workspace


def test_admin_life_text_is_offered_not_digested_and_the_overview_shows_it_waiting(monkeypatch, tmp_path):
    client, _workspace = _client(monkeypatch, tmp_path, with_digest_llm=True)
    with client:
        resp = client.post(
            "/admin/life/experiences/text",
            params={"consider": "false"},
            json={
                "title": "Autonomy Fragment",
                "text": "Autonomy, learning, curiosity, and identity change through experience.",
                "participants": ["User", "OpenRook"],
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["ok"] is True and payload["decision"] is None
        assert payload["offer"]["status"] == "waiting" and payload["offer"]["title"] == "Autonomy Fragment"
        assert "experience" not in payload and "evolution_events" not in payload

        overview = client.get("/admin/life")
        assert overview.status_code == 200
        data = overview.json()
        assert data["counts"]["experiences"] == 0 and data["counts"]["beliefs"] == 0
        assert not data["recent_evolution"] and not data["beliefs"]
        offers = client.get("/admin/life/offers").json()["offers"]
        assert [(o["title"], o["status"], o["times_offered"]) for o in offers] == [("Autonomy Fragment", "waiting", 0)]
    set_pipeline(None)
    set_session_manager(None)


def test_admin_life_file_offer_uses_workspace(monkeypatch, tmp_path):
    client, workspace = _client(monkeypatch, tmp_path)
    source = workspace / "book.md"
    source.write_text(
        "A book about autonomy, learning, and continuity of self.",
        encoding="utf-8",
    )
    outside = tmp_path / "outside.md"
    outside.write_text("outside", encoding="utf-8")

    with client:
        rejected = client.post(
            "/admin/life/experiences/file",
            json={"file_path": str(outside)},
        )
        assert rejected.status_code == 400
        assert "tools workspace" in rejected.json()["detail"]

        accepted = client.post(
            "/admin/life/experiences/file",
            params={"consider": "false"},
            json={"file_path": str(source), "title": "Book"},
        )
        assert accepted.status_code == 200
        payload = accepted.json()
        assert payload["offer"]["source_ref"] == str(source.resolve())
        assert payload["offer"]["metadata"]["input_mode"] == "local_file"
    set_pipeline(None)
    set_session_manager(None)


def test_admin_life_upload_offer_does_not_require_workspace(monkeypatch, tmp_path):
    client, _workspace = _client(monkeypatch, tmp_path)
    with client:
        resp = client.post(
            "/admin/life/experiences/upload",
            params={"consider": "false"},
            data={"title": "Uploaded Book", "participants": "User, OpenRook"},
            files={
                "file": (
                    "outside-book.md",
                    io.BytesIO(b"Autonomy and learning should change future behavior."),
                    "text/markdown",
                )
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["offer"]["source_ref"] == "outside-book.md"
        assert payload["offer"]["title"] == "Uploaded Book"
        assert payload["offer"]["participants"] == ["User", "OpenRook"]

        rejected = client.post(
            "/admin/life/experiences/upload",
            files={"file": ("book.pdf", io.BytesIO(b"%PDF"), "application/pdf")},
        )
        assert rejected.status_code == 400
        assert "plain text" in rejected.json()["detail"]
    set_pipeline(None)
    set_session_manager(None)


def test_admin_life_rollback_removed(monkeypatch, tmp_path):
    client, _workspace = _client(monkeypatch, tmp_path, with_digest_llm=True)
    with client:
        rolled = client.post("/admin/life/rollback", json={"batch_id": "life-none"})
        assert rolled.status_code == 410
        assert "rollback was removed" in rolled.json()["detail"]
    set_pipeline(None)
    set_session_manager(None)
