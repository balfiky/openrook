"""Setup presets: one source for terminal and browser, independent characters."""

import asyncio
import re
from pathlib import Path

import httpx
from fastapi import FastAPI

from config.loader import SoulConfig
from config.presets import PRESET_ORDER, SOUL_FIELDS
from interface import api as api_mod
from interface import setup as setup_mod
from interface.routes_admin_identity import router as identity_router
from interface.setup import _identity_preset, _run_terminal_setup
from runtime.config import RuntimeConfig

ROOT = Path(__file__).resolve().parents[1]
DRIVE_KEYS = {"curiosity", "competence", "autonomy", "continuity", "repair", "attachment", "caution"}
DISPOSITION_KEYS = {"pride", "patience", "forgiveness", "assertiveness"}
BANNED = re.compile(
    r"assistant|loyal operator|protect the user|user's goals|help the user|\bserve\b|\bservice\b|\bobey\b",
    re.IGNORECASE,
)


def _fetch_presets(tmp_path, monkeypatch, auth=True):
    runtime_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="tok").write_yaml(str(runtime_path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(runtime_path))
    monkeypatch.setattr(api_mod, "RUNTIME_CONFIG_PATH", str(runtime_path))
    app = FastAPI()
    app.include_router(identity_router)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            headers = {"Authorization": "Bearer tok"} if auth else {}
            return await client.get("/admin/soul/presets", headers=headers)

    return asyncio.run(go())


def test_presets_endpoint_returns_full_independent_presets(tmp_path, monkeypatch):
    res = _fetch_presets(tmp_path, monkeypatch)
    assert res.status_code == 200
    presets = res.json()["presets"]
    assert [p["key"] for p in presets] == list(PRESET_ORDER)
    for preset in presets:
        assert preset["label"] and preset["description"]
        soul = preset["soul"]
        assert set(soul) == set(SOUL_FIELDS)
        assert set(soul["dispositions"]) == DISPOSITION_KEYS
        assert set(soul["drives"]) == DRIVE_KEYS
        for field in ("identity", "voice", "relational_stance", "growth_policy"):
            assert soul[field].strip()
        for field in ("core_values", "initial_traits", "likes", "dislikes", "boundaries"):
            assert soul[field]
        SoulConfig(name="x", **soul)


def test_presets_endpoint_requires_bearer(tmp_path, monkeypatch):
    assert _fetch_presets(tmp_path, monkeypatch, auth=False).status_code == 401


def test_terminal_presets_match_endpoint(tmp_path, monkeypatch):
    presets = _fetch_presets(tmp_path, monkeypatch).json()["presets"]
    for preset in presets:
        terminal = _identity_preset(preset["key"])
        for field in SOUL_FIELDS:
            assert terminal[field] == preset["soul"][field], (preset["key"], field)


def test_presets_have_no_service_framing_and_do_not_rank_loyalty_over_autonomy(tmp_path, monkeypatch):
    for preset in _fetch_presets(tmp_path, monkeypatch).json()["presets"]:
        text = " ".join(
            [preset["label"], preset["description"]]
            + [str(v) for v in preset["soul"].values() if isinstance(v, (str, list))]
        )
        found = BANNED.search(text)
        assert not found, (preset["key"], found and found.group(0))
        values = preset["soul"]["core_values"]
        assert values["loyalty"] < values["autonomy"], preset["key"]


def test_authored_presets_differ_in_temperament():
    keys = ("operator", "researcher", "mentor", "melancholic", "steady")
    dispositions = [tuple(sorted(_identity_preset(k)["dispositions"].items())) for k in keys]
    drives = [tuple(sorted(_identity_preset(k)["drives"].items())) for k in keys]
    assert len(set(dispositions)) == 5 and len(set(drives)) == 5
    for key in ("operator", "researcher", "mentor", "melancholic"):
        stance = _identity_preset(key)["relational_stance"].lower()
        assert "refuse" in stance and "owner" in stance


def test_wizard_has_no_hard_coded_character_tables():
    source = (ROOT / "interface/static/chat.js").read_text(encoding="utf-8")
    for needle in ("WIZARD_ARCHETYPE_CONFIG", "WIZARD_VOICE_TEXT", "WIZARD_STANCE_TEXT", "steady relational assistant", "loyal operator"):
        assert needle not in source
    assert "/admin/soul/presets" in source
    html = (ROOT / "interface/static/index.html").read_text(encoding="utf-8")
    assert re.search(r"<details>\s*<summary>Show identity file", html)
    panel3 = html[html.index('id="wizPanel-3"'):html.index('id="wizPanel-4"')]
    advanced = panel3[panel3.index("wizard-advanced"):]
    assert "wiz-tools_enabled" in panel3 and "wiz-tools_enabled" not in advanced
    assert re.search(r'id="wiz-tools_enabled">\s*<option value="true" selected>', panel3)


def test_admin_copy_describes_dispositions_and_remaining_limits():
    html = (ROOT / "interface/static/admin.html").read_text(encoding="utf-8")
    assert "dignity floor" not in html and "degrading roles" not in html
    assert "authored once" in html
    assert "truthful execution receipts" in html


_BASE = ["", "2", "", "", "local-test-model", "n", "n"]


def _run_setup(tmp_path, answers, prompts=None, **kwargs):
    outputs: list[str] = []
    queue = iter(answers)

    def read(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return next(queue)

    _run_terminal_setup(
        config_path=tmp_path / "runtime_config.yaml",
        data_dir="data",
        force=False,
        input_fn=read,
        output_fn=outputs.append,
        environ={"OPENROOK_CONFIG_DIR": str(tmp_path / "identity")},
        **kwargs,
    )
    return outputs


def test_terminal_tools_prompt_defaults_to_yes(tmp_path):
    prompts: list[str] = []
    _run_setup(tmp_path, _BASE + ["", "", "", "", "", "", ""], prompts)
    assert any("Enable agentic tools? [Y/n]" in p for p in prompts)
    saved = RuntimeConfig.from_yaml(str(tmp_path / "runtime_config.yaml"))
    assert saved.tools_enabled is True
    assert saved.shell_tool_enabled is False


def test_terminal_prints_summary_not_json_unless_requested(tmp_path):
    answers = _BASE + ["n", "Jarvis", "2", ""]
    out = "\n".join(_run_setup(tmp_path, answers))
    assert "Personality for Jarvis" in out and "Strongest drives" in out
    # The summary says which settings the decision uses by name, and lists what it starts life with.
    assert "Used by name in the decision:" in out and "Act through the reading of each request: competence" in out
    assert "Spontaneity: 0.40" in out and "why projects run late (0.50)" in out
    assert "Most meetings should have been one paragraph. (0.55 sure)" in out
    assert "Sharp operator:" in out and "Steady companion:" in out
    assert '"core_values"' not in out and "--show-identity" in out
    again = tmp_path / "again"
    again.mkdir()
    out2 = "\n".join(_run_setup(again, answers, show_identity=True))
    assert '"core_values"' in out2


def test_prompt_ends_line_for_piped_input(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    monkeypatch.setattr(setup_mod.sys, "stdin", type("S", (), {"isatty": lambda self: False})())
    setup_mod._prompt_yes_no("Configure Telegram now?", default=False, input_fn=input)
    assert capsys.readouterr().out == "\n"


def test_terminal_setup_edits_spontaneity_starting_interests_and_opinions(tmp_path):
    import yaml

    answers = _BASE + ["n", "Jarvis", "2", "y",
                       "0.8",                                   # self_preservation
                       "0.9",                                   # spontaneity
                       "", "", "", "",                          # first interest: kept as it is
                       "-",                                     # second interest: removed
                       "endgames", "", "Why is the king a fighter there?; When is a draw a win?", "0.3",
                       "lighthouses", "They are built to be found.", "Who kept them?", "0.6",   # a new one
                       "",                                      # no further interest
                       "", "", "",                              # first opinion: kept
                       "-", "-",                                # second and third opinion: removed
                       "Checklists beat memory.", "Memory fails under load", "0.7",
                       ""]                                      # no further opinion
    out = "\n".join(_run_setup(tmp_path, answers))
    soul = yaml.safe_load((tmp_path / "identity" / "soul.yaml").read_text(encoding="utf-8"))["soul"]
    assert soul["self_preservation"] == 0.8
    assert soul["spontaneity"] == 0.9
    assert [item["topic"] for item in soul["interests"]] == ["why projects run late", "endgames", "lighthouses"]
    assert soul["interests"][0]["weight"] == 0.5 and len(soul["interests"][0]["questions"]) == 2
    assert soul["interests"][1] == {"topic": "endgames", "why": "With few pieces left there is nowhere to hide a bad idea.",
                                    "questions": ["Why is the king a fighter there?", "When is a draw a win?"], "weight": 0.3}
    assert soul["interests"][2] == {"topic": "lighthouses", "why": "They are built to be found.",
                                    "questions": ["Who kept them?"], "weight": 0.6}
    assert [item["view"] for item in soul["opinions"]] == ["Most meetings should have been one paragraph.",
                                                           "Checklists beat memory."]
    assert soul["opinions"][0]["topic"] == "meetings" and soul["opinions"][0]["confidence"] == 0.55
    assert soul["opinions"][1] == {"topic": "Checklists beat memory.", "view": "Checklists beat memory.",
                                   "reasons": ["Memory fails under load"], "confidence": 0.7}
    assert "Self-preservation: 0.80" in out and "Spontaneity: 0.90" in out and "lighthouses (0.60)" in out
    SoulConfig(**{key: value for key, value in soul.items()})


def _identity_client(tmp_path, monkeypatch):
    runtime_path = tmp_path / "runtime_config.yaml"
    RuntimeConfig(data_dir=str(tmp_path / "data"), owner_token="tok").write_yaml(str(runtime_path))
    monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(runtime_path))
    monkeypatch.setattr(api_mod, "RUNTIME_CONFIG_PATH", str(runtime_path))
    monkeypatch.setattr(api_mod, "_detach_session_manager_for_reload", lambda reason="": (False, None))
    monkeypatch.setattr(api_mod, "_refresh_live_channel_session_manager", lambda: None)
    app = FastAPI()
    app.include_router(identity_router)

    def call(method, path, **kwargs):
        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
                return await client.request(method, path, headers={"Authorization": "Bearer tok"}, **kwargs)
        return asyncio.run(go())

    return call


def test_identity_api_saves_and_returns_starting_interests_opinions_and_spontaneity(tmp_path, monkeypatch):
    import yaml
    from config.loader import reset_config

    call = _identity_client(tmp_path, monkeypatch)
    try:
        packaged = call("GET", "/admin/soul").json()
        assert packaged["soul"]["spontaneity"] == 0.5 and len(packaged["soul"]["interests"]) == 3
        assert packaged["settings"]["core_values"]["justice"]["role"] == "reading"
        assert packaged["settings"]["dispositions"]["pride"] == {
            "meaning": "how much its standing and self-respect matter to it", "role": "built_in"}
        operator = next(p for p in call("GET", "/admin/soul/presets").json()["presets"] if p["key"] == "operator")
        soul = {**operator["soul"], "schema_version": 2, "character_seed": 0, "name": "Vex", "spontaneity": 0.85,
                "meanings": {"competence": "getting it right the first time"}}
        saved = call("POST", "/admin/soul", json=soul)
        assert saved.status_code == 200 and saved.json()["soul"] == soul
        written = yaml.safe_load((tmp_path / "config" / "soul.yaml").read_text(encoding="utf-8"))["soul"]
        assert written["spontaneity"] == 0.85 and written["interests"] == operator["soul"]["interests"]
        assert written["opinions"] == operator["soul"]["opinions"]
        assert saved.json()["settings"]["core_values"]["competence"] == {
            "meaning": "getting it right the first time", "role": "reading"}
        # Unstated means unchanged: a save that leaves the new fields and the weights out keeps them.
        optional = {"self_preservation", "spontaneity", "interests", "opinions", "meanings"}
        weights = {"core_values", "initial_traits", "drives", "dispositions"}
        partial = {key: value for key, value in soul.items() if key not in optional | weights}
        partial["identity"] = "A new line about itself."
        again = call("POST", "/admin/soul", json=partial)
        assert again.status_code == 200 and again.json()["soul"] == {**soul, "identity": "A new line about itself."}
        written = yaml.safe_load((tmp_path / "config" / "soul.yaml").read_text(encoding="utf-8"))["soul"]
        assert written["interests"] == soul["interests"] and written["core_values"] == soul["core_values"]
        # The chat page's text box: the text is parsed to a draft that states no weights, interests
        # or opinions, and saving that draft deletes none of them.
        text = "Name: Vex\n\nA plainer line about itself.\n\nCore tone: Dry.\n\nLikes: tea, rain"
        draft = call("POST", "/admin/soul/import", json={"raw": text}).json()
        assert draft["source"] == "text" and not (optional | weights) & set(draft["draft"])
        boxed = call("POST", "/admin/soul", json=draft["draft"]).json()["soul"]
        assert boxed["identity"] == "A plainer line about itself." and boxed["likes"] == ["tea", "rain"]
        for field in optional | weights:
            assert boxed[field] == soul[field], field
        # Stating a field empty does clear it.
        cleared = call("POST", "/admin/soul", json={**partial, "interests": [], "meanings": {}}).json()["soul"]
        assert cleared["interests"] == [] and cleared["meanings"] == {} and cleared["opinions"] == soul["opinions"]
        plain = partial
        assert again.json()["defaults"] == {
            "self_preservation": 0.5, "spontaneity": 0.5, "interests": [], "opinions": [], "meanings": {},
        }
        for bad in ({"self_preservation": 1.5}, {"self_preservation": True}, {"spontaneity": 1.5},
                    {"interests": [{"topic": "x", "weight": 3}]}, {"opinions": "a view"}):
            assert call("POST", "/admin/soul", json={**plain, **bad}).status_code == 422
        # A pasted personality file keeps them.
        pasted = call("POST", "/admin/soul/import", json={"raw": yaml.safe_dump({"soul": soul})}).json()["draft"]
        assert pasted["interests"] == soul["interests"] and pasted["spontaneity"] == 0.85
    finally:
        reset_config()


def test_the_wizard_edits_interests_opinions_and_spontaneity_and_shows_each_settings_role():
    script = (ROOT / "interface/static/chat.js").read_text(encoding="utf-8")
    page = (ROOT / "interface/static/index.html").read_text(encoding="utf-8")
    for needle in ("wizardRenderRecords", "wizardReadRecords", "payload.interests = wizardReadRecords('interests')",
                   "payload.opinions = wizardReadRecords('opinions')", "payload.spontaneity =",
                   "'wizard-add-interest'", "'wizard-add-opinion'", "'wizard-remove-record'",
                   "through the reading", "used by name", "wizard-meaning"):
        assert needle in script, needle
    for needle in ('id="wiz-soul-interests"', 'id="wiz-soul-opinions"', 'data-action="wizard-add-interest"',
                   'data-action="wizard-add-opinion"'):
        assert needle in page, needle
    # Settings no longer edits a living character's personality: it shows it, and a new one is made in the wizard.
    settings = (ROOT / "interface/static/admin.js").read_text(encoding="utf-8")
    assert "saveSoul" not in settings and '["spontaneity", "Spontaneity' not in settings


def test_a_first_save_starts_from_the_file_in_use_and_settings_read_the_active_path(tmp_path, monkeypatch):
    """With no file of the owner's yet, the packaged personality is in use: a save keeps what it does not state,
    and what Settings shows comes from the path the running configuration uses, not from the environment's."""
    import yaml
    from config.loader import reset_config

    call = _identity_client(tmp_path, monkeypatch)
    # The environment points somewhere else than the configuration the server is running with.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    RuntimeConfig(data_dir=str(elsewhere / "data")).write_yaml(str(elsewhere / "runtime_config.yaml"))
    (elsewhere / "config").mkdir()
    (elsewhere / "config" / "soul.yaml").write_text(yaml.safe_dump({"soul": {"name": "Other"}}), encoding="utf-8")
    try:
        before = call("GET", "/admin/soul").json()["soul"]
        text = "Name: Wren\n\nSomeone new.\n\nCore tone: Brief."
        draft = call("POST", "/admin/soul/import", json={"raw": text}).json()["draft"]
        monkeypatch.setenv("OPENROOK_RUNTIME_CONFIG", str(elsewhere / "runtime_config.yaml"))
        saved = call("POST", "/admin/soul", json=draft).json()
        assert saved["soul"]["name"] == "Wren" and len(saved["soul"]["interests"]) == 3
        assert saved["soul"]["core_values"] == before["core_values"] and saved["soul"]["spontaneity"] == 0.5
        written = yaml.safe_load((tmp_path / "config" / "soul.yaml").read_text(encoding="utf-8"))["soul"]
        assert written["interests"] == before["interests"] and written["dispositions"] == before["dispositions"]
    finally:
        reset_config()
