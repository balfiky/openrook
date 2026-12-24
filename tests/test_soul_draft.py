"""Tests for soul drafting, self_preservation presets, terminal drafting, and Character page data."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from fastapi import FastAPI
import httpx
import pytest

from config.loader import OpenRookConfig, configuration_scope, load_config, reset_config
from config.presets import presets_catalog
from interface import api as api_mod
from interface.routes_admin_identity import router as identity_router
from interface.routes_character import router as character_router
from interface.setup import _run_terminal_setup
from runtime.config import RuntimeConfig
from runtime.life_history import LifeHistoryStore

ROOT = Path(__file__).resolve().parents[1]


def _sample_draft(**overrides) -> dict:
    payload = {
        "schema_version": 2,
        "character_seed": 0,
        "name": "Maren",
        "identity": "A quiet archivist who keeps careful track of old ledgers and stays skeptical of grand claims.",
        "voice": "Measured, plain, and unhurried.",
        "relational_stance": "Treats people as equals and keeps her own judgment.",
        "growth_policy": "Core values stay steady; views shift only with evidence.",
        "likes": ["old paper", "clear dates", "patient work"],
        "dislikes": ["missing citations", "hasty guesses", "flattery"],
        "boundaries": ["Do not claim what a ledger does not show.", "Do not invent dates."],
        "core_values": {"honesty": 0.9, "autonomy": 0.8, "loyalty": 0.6, "kindness": 0.7},
        "initial_traits": {"calm": 0.8, "thoughtful": 0.85, "curious": 0.7},
        "dispositions": {"pride": 0.6, "patience": 0.85, "forgiveness": 0.5, "assertiveness": 0.65},
        "self_preservation": 0.7,
        "spontaneity": 0.35,
        "drives": {
            "curiosity": 0.75,
            "competence": 0.8,
            "autonomy": 0.7,
            "continuity": 0.85,
            "repair": 0.45,
            "attachment": 0.4,
            "caution": 0.7,
        },
        "interests": [
            {
                "topic": "missing pages in parish registers",
                "why": "Every gap in a register has a reason behind it.",
                "questions": ["How often were pages removed deliberately versus lost to damp?"],
                "weight": 0.7,
            },
            {
                "topic": "iron gall ink",
                "why": "The ink itself records how long the paper will last.",
                "questions": ["Why did some recipes eat through the page within a century?"],
                "weight": 0.5,
            },
        ],
        "opinions": [
            {
                "topic": "undated notes",
                "view": "An undated note is half a rumour.",
                "reasons": ["Without a date you cannot tell cause from hindsight."],
                "confidence": 0.75,
            },
            {
                "topic": "tidy summaries",
                "view": "Tidy summaries usually hide the messy entry that matters.",
                "reasons": ["Clerks smooth over what they did not understand."],
                "confidence": 0.6,
            },
        ],
    }
    payload.update(overrides)
    return payload


def _client(tmp_path: Path, monkeypatch, raw_response: str | None = None):
    runtime_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="tok", llm_backend="openai_compatible",
                  llm_base_url="http://localhost:11434/v1", llm_model="local-model").write_yaml(str(runtime_path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(runtime_path))
    monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(api_mod, "RUNTIME_CONFIG_PATH", str(runtime_path))
    monkeypatch.setattr(api_mod, "_detach_session_manager_for_reload", lambda reason="": (False, None))
    monkeypatch.setattr(api_mod, "_refresh_live_channel_session_manager", lambda: None)
    if raw_response is not None:
        class _Backend:
            def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
                return raw_response

            def close(self) -> None:
                return None

        monkeypatch.setattr(api_mod, "create_llm_backend", lambda _cfg: _Backend())
    app = FastAPI()
    app.include_router(identity_router)
    app.include_router(character_router)

    def call(method: str, path: str, **kwargs):
        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
                return await client.request(method, path, headers={"Authorization": "Bearer tok"}, **kwargs)

        return asyncio.run(go())

    return call


def test_draft_prompt_has_no_assistant_or_purpose_framing_or_example_subjects():
    template = (ROOT / "config/prompts/soul_from_description.md").read_text(encoding="utf-8")
    assert "assistant" not in template.lower()
    assert not re.search(r"\bfor\b", template, re.IGNORECASE)
    assert "{{description}}" not in template
    assert "not a set of instructions about the output format" in template
    for field in ("self_preservation", "spontaneity", "drives", "interests", "opinions"):
        assert f'"{field}"' in template
    # Schema placeholders only — no example interests or opinions or suggested subjects.
    assert "chess" not in template.lower() and "garden" not in template.lower()
    assert "<short topic>" in template and "<one open question>" in template and "<one reason>" in template


def test_draft_sends_description_once_as_user_message_and_returns_settings(tmp_path, monkeypatch):
    captured: list[tuple[str, str]] = []
    sample = _sample_draft()
    runtime_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="tok", llm_backend="openai_compatible",
                  llm_base_url="http://localhost:11434/v1", llm_model="local-model").write_yaml(str(runtime_path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(runtime_path))
    monkeypatch.setenv("OPENROOK_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(api_mod, "RUNTIME_CONFIG_PATH", str(runtime_path))

    class _Backend:
        def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
            captured.append((system_prompt, user_message))
            return json.dumps(sample)

        def close(self) -> None:
            return None

    monkeypatch.setattr(api_mod, "create_llm_backend", lambda _cfg: _Backend())
    call = _client(tmp_path, monkeypatch)
    try:
        desc = "UNIQUE_MARKER_DESC A quiet archivist who keeps ledgers."
        res = call("POST", "/admin/soul/draft", json={"description": desc})
        assert res.status_code == 200
        assert len(captured) == 1
        system_prompt, user_message = captured[0]
        assert desc not in system_prompt
        assert user_message == desc
        body = res.json()
        assert body["settings"]["core_values"]["honesty"]["role"] == "built_in"
        assert body["settings"]["self_preservation"]["self_preservation"]["role"] == "built_in"
        assert body["settings"]["spontaneity"]["spontaneity"]["role"] == "built_in"
    finally:
        reset_config()


def test_presets_assign_expected_self_preservation_values():
    by_key = {entry["key"]: entry["soul"]["self_preservation"] for entry in presets_catalog()}
    assert by_key == {
        "steady": 0.5,
        "custom": 0.5,
        "operator": 0.65,
        "researcher": 0.55,
        "mentor": 0.4,
        "melancholic": 0.6,
    }


def test_draft_endpoint_returns_new_fields_without_saving(tmp_path, monkeypatch):
    sample = _sample_draft()
    call = _client(tmp_path, monkeypatch, json.dumps(sample))
    try:
        before = call("GET", "/admin/soul").json()["soul"]
        res = call("POST", "/admin/soul/draft", json={"description": "A quiet archivist who cares about old ledgers."})
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        draft = body["draft"]
        assert draft["self_preservation"] == 0.7
        assert draft["spontaneity"] == 0.35
        assert draft["drives"] == sample["drives"]
        assert draft["interests"] == sample["interests"]
        assert draft["opinions"] == sample["opinions"]
        # Nothing was saved.
        assert not (tmp_path / "config" / "soul.yaml").exists()
        assert call("GET", "/admin/soul").json()["soul"] == before
    finally:
        reset_config()


@pytest.mark.parametrize(
    "bad_fields,expected_check,note_word",
    [
        ({"interests": "not a list"}, lambda d: d["interests"] == [], "interests"),
        ({"interests": [{"topic": "x", "weight": 2.5}]}, lambda d: d["interests"] == [], "interests"),
        ({"opinions": [{"view": "x", "confidence": -0.2}]}, lambda d: d["opinions"] == [], "opinions"),
        ({"self_preservation": 1.8}, lambda d: d["self_preservation"] == 0.5, "self_preservation"),
        ({"spontaneity": "often"}, lambda d: d["spontaneity"] == 0.5, "spontaneity"),
        ({"drives": "invalid"}, lambda d: d["drives"]["curiosity"] == 0.5, "drives"),
        ({"drives": {"curiosity": 3.0, "caution": 0.7}}, lambda d: d["drives"]["curiosity"] == 0.5 and d["drives"]["caution"] == 0.7, "curiosity"),
        ({"drives": {"x" * 65: 0.8, "curiosity": 0.9}}, lambda d: d["drives"]["curiosity"] == 0.5 and "x" * 65 not in d["drives"], "drives"),
        ({"drives": {f"d{i}": 0.6 for i in range(33)}}, lambda d: len(d["drives"]) == 7 and d["drives"]["curiosity"] == 0.5, "drives"),
        ({"self_preservation": 10**400}, lambda d: d["self_preservation"] == 0.5, "self_preservation"),
        ({"interests": [{"topic": "x", "weight": 10**400}]}, lambda d: d["interests"] == [], "interests"),
    ],
)
def test_draft_invalid_parts_fall_back_with_a_note_and_keep_rest(tmp_path, monkeypatch, bad_fields, expected_check, note_word):
    sample = _sample_draft(**bad_fields)
    call = _client(tmp_path, monkeypatch, json.dumps(sample))
    try:
        res = call("POST", "/admin/soul/draft", json={"description": "A quiet archivist who cares about old ledgers."})
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        assert body["draft"]["name"] == "Maren"
        assert expected_check(body["draft"])
        assert any(note_word in note for note in body["notes"]), body["notes"]
    finally:
        reset_config()


@pytest.mark.parametrize(
    "missing_field,expected_check,note_word",
    [
        ("self_preservation", lambda d: d["self_preservation"] == 0.5, "self_preservation"),
        ("spontaneity", lambda d: d["spontaneity"] == 0.5, "spontaneity"),
        ("drives", lambda d: d["drives"]["curiosity"] == 0.5 and len(d["drives"]) == 7, "drives"),
        ("interests", lambda d: d["interests"] == [], "interests"),
        ("opinions", lambda d: d["opinions"] == [], "opinions"),
    ],
)
@pytest.mark.parametrize("mode", ["missing", "null"])
def test_draft_missing_or_null_parts_fall_back_with_a_note(tmp_path, monkeypatch, missing_field, expected_check, note_word, mode):
    sample = _sample_draft()
    if mode == "missing":
        sample.pop(missing_field)
    else:
        sample[missing_field] = None
    call = _client(tmp_path, monkeypatch, json.dumps(sample))
    try:
        res = call("POST", "/admin/soul/draft", json={"description": "A quiet archivist who cares about old ledgers."})
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        assert expected_check(body["draft"])
        assert any(note_word in note for note in body["notes"]), body["notes"]
    finally:
        reset_config()


def test_draft_huge_integer_in_core_values_returns_502_not_500(tmp_path, monkeypatch):
    sample = _sample_draft(core_values={"honesty": 10**400})
    call = _client(tmp_path, monkeypatch, json.dumps(sample))
    try:
        res = call("POST", "/admin/soul/draft", json={"description": "A quiet archivist who cares about old ledgers."})
        assert res.status_code == 502
    finally:
        reset_config()


def test_terminal_setup_draft_failure_prints_readable_message_and_uses_steady_preset(tmp_path, monkeypatch):
    import requests as requests_mod

    class _FailingBackend:
        def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
            raise requests_mod.ConnectionError("Connection refused")

        def close(self) -> None:
            return None

    monkeypatch.setattr("interface.setup.discover_llm_models", lambda _c: {
        "ok": True, "models": [{"id": "local-model", "display_name": "Local"}], "message": "", "source": "openai",
    })
    monkeypatch.setattr("interface.setup.list_codex_models", lambda: [])
    monkeypatch.setattr(api_mod, "create_llm_backend", lambda _cfg: _FailingBackend())

    answers = iter([
        "", "", "", "", "", "n", "n", "n",   # data dir, ollama, url, key, model, no check, no telegram, no tools
        "Wren",                              # custom name
        "7",                                 # Draft from description
        "A quiet archivist who keeps careful track of old ledgers.",
        "n",                                 # accept steady preset defaults without further edits
    ])
    outputs: list[str] = []
    config_path = tmp_path / "runtime_config.yaml"
    identity_dir = tmp_path / "identity"
    try:
        _run_terminal_setup(
            config_path=config_path,
            data_dir="data",
            force=False,
            input_fn=lambda _p: next(answers),
            output_fn=outputs.append,
            environ={"OPENROOK_CONFIG_DIR": str(identity_dir)},
        )
        printed = "\n".join(outputs)
        assert "Could not draft personality (" in printed
        assert "JSONResponse object at" not in printed
        assert "Using the steady preset." in printed
        cfg = load_config(identity_dir)
        assert cfg.soul.name == "Wren"
        assert cfg.soul.self_preservation == 0.5
    finally:
        reset_config()


def test_terminal_setup_drafts_shows_and_edits_before_birth(tmp_path, monkeypatch):
    sample = _sample_draft()

    class _Backend:
        def generate(self, system_prompt: str, user_message: str, **kwargs) -> str:
            return json.dumps(sample)

        def close(self) -> None:
            return None

    monkeypatch.setattr("interface.setup.discover_llm_models", lambda _c: {
        "ok": True, "models": [{"id": "local-model", "display_name": "Local"}], "message": "", "source": "openai",
    })
    monkeypatch.setattr("interface.setup.list_codex_models", lambda: [])
    monkeypatch.setattr(api_mod, "create_llm_backend", lambda _cfg: _Backend())

    answers = iter([
        "", "", "", "", "", "n", "n", "n",   # data dir, ollama, url, key, model, no check, no telegram, no tools
        "",                                  # default name -> lets draft supply Maren
        "7",                                 # Draft from description
        "A quiet archivist who keeps careful track of old ledgers.",
        "",                                  # accept drafted name Maren
        "y",                                 # edit self_preservation, spontaneity, interests, opinions
        "0.85",                              # edited self_preservation
        "",                                  # keep spontaneity 0.35
        "", "Ledgers outlive empires.", "Who checked the totals?", "0.8",  # edited interest 1
        "-",                                 # deleted interest 2 (iron gall ink)
        "watermark patterns", "Paper mills signed their sheets.", "When did wire marks change?", "0.45",  # added interest
        "", "",                              # no further interest
        "", "Clerks only summarize what suits them.", "0.8",  # edited opinion 1
        "-",                                 # deleted opinion 2 (tidy summaries)
        "Margins hold the real corrections.", "People write honestly in the margin.", "0.65",  # added opinion
        "", "",                              # no further opinion
    ])
    outputs: list[str] = []
    config_path = tmp_path / "runtime_config.yaml"
    identity_dir = tmp_path / "identity"
    try:
        _run_terminal_setup(
            config_path=config_path,
            data_dir="data",
            force=False,
            input_fn=lambda _p: next(answers),
            output_fn=outputs.append,
            environ={"OPENROOK_CONFIG_DIR": str(identity_dir)},
        )
        printed = "\n".join(outputs)
        assert "self_preservation 0.70" in printed
        assert "missing pages in parish registers (0.70)" in printed
        assert "An undated note is half a rumour. (0.75 sure)" in printed

        cfg = load_config(identity_dir)
        assert cfg.soul.self_preservation == 0.85
        assert [i["topic"] for i in cfg.soul.interests] == [
            "missing pages in parish registers", "watermark patterns",
        ]
        assert [o["view"] for o in cfg.soul.opinions] == [
            "An undated note is half a rumour.", "Margins hold the real corrections.",
        ]

        # Birth record stores exactly what the owner left, and later development treats them normally.
        with configuration_scope(OpenRookConfig(soul=cfg.soul, values=dict(cfg.soul.core_values))):
            with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path / "data"))) as store:
                birth_soul = store.birth_snapshot()["soul"]
                assert birth_soul["self_preservation"] == 0.85
                assert [i["topic"] for i in birth_soul["interests"]] == [
                    "missing pages in parish registers", "watermark patterns",
                ]
                assert [o["view"] for o in birth_soul["opinions"]] == [
                    "An undated note is half a rumour.", "Margins hold the real corrections.",
                ]
                eff = store.effective_self()
                assert eff["interests"]["watermark patterns"]["evidence_refs"] == ["birth"]
                assert eff["opinions"]["Margins hold the real corrections."]["evidence_refs"] == ["birth"]
                text = "People really did leave honest notes in the margins of parish books."
                rid = store.developing.answer("opinions", "Margins hold the real corrections.")
                changes = store.developing.consolidate(
                    1,
                    [{"domain": "opinions", "key": "Margins hold the real corrections.", "record": rid,
                      "delta": 0.5, "reason": "Confirmed by parish books.", "confidence": 0.9,
                      "evidence": "honest notes in the margins", "evidence_kind": "experience"}],
                    text=text, quality=1.0, influence=0.5,
                )
                assert len(changes) == 1 and changes[0]["kind"] == "strengthened"
    finally:
        reset_config()


def test_character_page_payload_carries_self_preservation_interests_and_opinions(tmp_path, monkeypatch):
    call = _client(tmp_path, monkeypatch)
    sample = _sample_draft()
    try:
        saved = call("POST", "/admin/soul", json=sample)
        assert saved.status_code == 200
        pre_birth = call("GET", "/admin/character").json()
        assert pre_birth["born_as"]["self_preservation"] == 0.7
        assert pre_birth["born_as"]["spontaneity"] == 0.35
        assert pre_birth["born_as"]["interests"] == sample["interests"]
        assert pre_birth["born_as"]["opinions"] == sample["opinions"]

        cfg = load_config(tmp_path / "config")
        with configuration_scope(cfg):
            with LifeHistoryStore(RuntimeConfig(data_dir=str(tmp_path / "data"))):
                pass
        post_birth = call("GET", "/admin/character").json()
        assert post_birth["born_as"]["self_preservation"] == 0.7
        assert post_birth["born_as"]["spontaneity"] == 0.35
        assert [i["topic"] for i in post_birth["born_as"]["interests"]] == [i["topic"] for i in sample["interests"]]
        assert [o["view"] for o in post_birth["born_as"]["opinions"]] == [o["view"] for o in sample["opinions"]]
        assert post_birth["now"]["self_preservation"] == 0.7
        assert post_birth["now"]["spontaneity"] == 0.35
        assert {i["name"] for i in post_birth["now"]["interests"]} == {i["topic"] for i in sample["interests"]}
        assert {o["name"] for o in post_birth["now"]["opinions"]} == {o["topic"] for o in sample["opinions"]}

        from interface.routes_character import _state_summary

        assert _state_summary({})["self_preservation"] == 0.5
        assert _state_summary({})["spontaneity"] == 0.5
        character_js = (ROOT / "interface/static/character.js").read_text(encoding="utf-8")
        assert "self_preservation" in character_js
        assert "spontaneity" in character_js
        assert "Starting interests" in character_js and "Starting opinions" in character_js
    finally:
        reset_config()
