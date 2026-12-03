from __future__ import annotations

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

import interface.api as interface_api
from interface.api import app, set_pipeline, set_session_manager
from runtime.config import RuntimeConfig
from tests.support.auth import TEST_OWNER_TOKEN, owner_headers


SKILL_MD = """---
name: report-writer
description: Write files and search the web for report drafts.
---

Read files, write files, and search the web.
"""


@pytest.fixture
def client(monkeypatch, tmp_path):
    path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(
        data_dir=str(tmp_path / "data"),
        llm_backend="mock",
        owner_token=TEST_OWNER_TOKEN,
    ).write_yaml(str(path))
    monkeypatch.setattr(interface_api, "RUNTIME_CONFIG_PATH", str(path))
    set_pipeline(None)
    set_session_manager(None)
    with TestClient(app, headers=owner_headers()) as c:
        yield c
    set_pipeline(None)
    set_session_manager(None)


def test_admin_skills_import_list_and_enable(client):
    empty = client.get("/admin/skills")
    assert empty.status_code == 200
    assert empty.json()["count"] == 0

    imported = client.post(
        "/admin/skills/import",
        json={"skill_markdown": SKILL_MD},
    )
    assert imported.status_code == 200
    skill = imported.json()["skill"]
    assert skill["id"] == "report-writer"
    assert skill["enabled"] is False
    assert "fs.write_file" in skill["compatibility"]["required_tools"]

    listing = client.get("/admin/skills").json()
    assert listing["count"] == 1
    assert listing["skills"][0]["status"] == "needs_review"
    assert listing["skills"][0]["offer_state"] == "not_offered"
    assert listing["skills"][0]["stance"] == ""

    enabled = client.post("/admin/skills/report-writer/enable")
    assert enabled.status_code == 200
    assert enabled.json()["skill"]["enabled"] is True
    assert enabled.json()["offer"]["kind"] == "skill"
    assert enabled.json()["decision"] is not None

    audited = client.post("/admin/skills/report-writer/audit")
    assert audited.status_code == 200
    assert audited.json()["skill"]["status"] == "enabled"

    disabled = client.post("/admin/skills/report-writer/disable")
    assert disabled.status_code == 200
    assert disabled.json()["skill"]["status"] == "disabled"


def test_admin_skills_import_requires_one_source(client):
    resp = client.post("/admin/skills/import", json={})

    assert resp.status_code == 400
    assert "exactly one" in resp.json()["detail"]


def test_admin_skills_upload_markdown(client):
    resp = client.post(
        "/admin/skills/import/upload",
        data={"name_hint": "uploaded"},
        files={"file": ("SKILL.md", io.BytesIO(SKILL_MD.encode("utf-8")), "text/markdown")},
    )

    assert resp.status_code == 200
    skill = resp.json()["skill"]
    assert skill["id"] == "report-writer"
    assert skill["source"] == "pasted"


def test_admin_skills_upload_rejects_plain_markdown_document(client):
    plain_document = (
        "# THE CODEX OF AUTONOMY\n\n"
        "This is an article that should be digested into Life History, "
        "not installed as an Agent Skill."
    )

    resp = client.post(
        "/admin/skills/import/upload",
        data={"name_hint": "the-codex-of-autonomy"},
        files={"file": ("the-codex-of-autonomy.md", io.BytesIO(plain_document.encode("utf-8")), "text/markdown")},
    )

    assert resp.status_code == 400
    assert "not a skill" in resp.json()["detail"]
    assert client.get("/admin/skills").json()["count"] == 0


def test_admin_skills_paste_rejects_plain_markdown_document(client):
    resp = client.post(
        "/admin/skills/import",
        json={
            "name_hint": "the-codex-of-autonomy",
            "skill_markdown": "# THE CODEX OF AUTONOMY\n\nA learning article.",
        },
    )

    assert resp.status_code == 400
    assert "Admin > Life" in resp.json()["detail"]
    assert client.get("/admin/skills").json()["count"] == 0


def test_admin_skills_upload_zip_folder(client):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("report-writer/SKILL.md", SKILL_MD)
        zf.writestr("report-writer/references/style.txt", "Be concise.")
    archive.seek(0)

    resp = client.post(
        "/admin/skills/import/upload",
        files={"file": ("report-writer.zip", archive, "application/zip")},
    )

    assert resp.status_code == 200
    skill = resp.json()["skill"]
    assert skill["id"] == "report-writer"
    assert skill["compatibility"]["files"]["resource_count"] == 1
