"""Admin console identity (soul) endpoints: read, draft, import, save.

Split out of ``interface/routes_admin.py``, which aggregates this router and
re-exports the handlers. Handlers resolve shared helpers and mutable globals
late through the ``interface.api`` module object (``api_mod``) so test
monkeypatching on ``interface.api`` keeps working.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from interface import api as api_mod
from interface.errors import llm_error_payload
from runtime.config import RuntimeConfig

router = APIRouter(dependencies=[Depends(api_mod._require_owner)])


@router.get("/admin/soul")
async def admin_get_soul() -> dict:
    """Return current seed identity for the admin Identity section."""

    payload = _admin_soul_payload(_soul_in_use(), saved=True)
    # Exact source bytes belong only in authenticated reads/private recovery,
    # never in the shareable role-play artifacts or a YAML round trip.
    payload["file"] = _soul_file_snapshot()
    return payload


@router.get("/admin/soul/presets")
async def admin_soul_presets() -> dict:
    """Return the birth-personality presets used by terminal and browser setup."""
    from config.presets import presets_catalog

    return {"presets": presets_catalog(), "default": "steady"}


@router.post("/admin/soul/draft")
async def admin_draft_soul(req: api_mod.AdminSoulDraftRequest) -> dict:
    """Draft a soul.yaml from a natural-language description via the LLM.

    Returns a validated draft; does NOT persist. The UI populates the
    Identity form from the draft so the operator can review and edit
    before saving.
    """
    config = api_mod._load_runtime_config()
    try:
        return draft_soul_from_description(config, req.description)
    except JSONResponseError as exc:
        return exc.response


class JSONResponseError(Exception):
    def __init__(self, response: JSONResponse, message: str = "") -> None:
        if not message:
            try:
                body = json.loads(response.body.decode("utf-8"))
                if isinstance(body, dict):
                    llm_err = body.get("llm_error")
                    message = (
                        (llm_err.get("message") if isinstance(llm_err, dict) else "")
                        or str(body.get("detail") or "")
                    ).strip()
            except Exception:
                message = ""
        super().__init__(message or f"HTTP {response.status_code}")
        self.response = response


_DRAFT_DRIVE_KEYS = (
    "curiosity", "competence", "autonomy", "continuity", "repair", "attachment", "caution",
)


def _is_valid_unit(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        num = float(value)
    except OverflowError:
        return False
    return math.isfinite(num) and 0.0 <= num <= 1.0


def _sanitize_soul_draft(payload: dict) -> tuple[dict, list[str]]:
    from config.loader import (
        DEFAULT_SELF_PRESERVATION,
        DEFAULT_SPONTANEITY,
        canonical_interests,
        canonical_opinions,
    )

    cleaned = dict(payload)
    notes: list[str] = []

    for field, default in (
        ("self_preservation", DEFAULT_SELF_PRESERVATION),
        ("spontaneity", DEFAULT_SPONTANEITY),
    ):
        if field not in cleaned or cleaned[field] is None:
            cleaned[field] = default
            notes.append(f"Drafted {field} was missing and fell back to {default:.1f}.")
        elif not _is_valid_unit(cleaned[field]):
            cleaned[field] = default
            notes.append(f"Drafted {field} was invalid and fell back to {default:.1f}.")
        else:
            cleaned[field] = float(cleaned[field])

    if "drives" not in cleaned or cleaned.get("drives") is None:
        cleaned["drives"] = {key: 0.5 for key in _DRAFT_DRIVE_KEYS}
        notes.append("Drafted drives were missing and fell back to 0.5.")
    elif not isinstance(cleaned.get("drives"), dict):
        cleaned["drives"] = {key: 0.5 for key in _DRAFT_DRIVE_KEYS}
        notes.append("Drafted drives were invalid and fell back to 0.5.")
    else:
        raw_drives = cleaned["drives"]
        if len(raw_drives) > 32 or any(len(str(key).strip()) > 64 for key in raw_drives):
            cleaned["drives"] = {key: 0.5 for key in _DRAFT_DRIVE_KEYS}
            notes.append("Drafted drives exceeded allowed limits and fell back to 0.5.")
        else:
            drives: dict[str, float] = {}
            invalid_drives: list[str] = []
            for key, value in raw_drives.items():
                name = str(key).strip()
                if not name:
                    continue
                if _is_valid_unit(value):
                    drives[name] = float(value)
                else:
                    drives[name] = 0.5
                    invalid_drives.append(name)
            for key in _DRAFT_DRIVE_KEYS:
                drives.setdefault(key, 0.5)
            if len(drives) > 32:
                cleaned["drives"] = {key: 0.5 for key in _DRAFT_DRIVE_KEYS}
                notes.append("Drafted drives exceeded allowed limits and fell back to 0.5.")
            else:
                if invalid_drives:
                    notes.append(
                        f"Drafted drive value(s) ({', '.join(invalid_drives)}) were invalid and fell back to 0.5."
                    )
                cleaned["drives"] = drives

    for field, validator, label in (
        ("interests", canonical_interests, "starting interests"),
        ("opinions", canonical_opinions, "starting opinions"),
    ):
        if field not in cleaned or cleaned[field] is None:
            cleaned[field] = []
            notes.append(f"Drafted {label} were missing and left empty.")
            continue
        raw_items = cleaned[field]
        try:
            parsed = validator(raw_items)
        except (ValueError, TypeError, OverflowError):
            cleaned[field] = []
            notes.append(f"Drafted {label} failed validation and were left empty.")
            continue
        if isinstance(raw_items, (list, tuple)) and len(raw_items) > 0 and not parsed:
            cleaned[field] = []
            notes.append(f"Drafted {label} failed validation and were left empty.")
        else:
            cleaned[field] = parsed

    return cleaned, notes


def draft_soul_from_description(config: RuntimeConfig, description: str) -> dict:
    """Ask the configured model to draft a starting personality without saving it."""
    from config.glossary import setting_roles

    prompt_template = _load_soul_draft_prompt()
    if not prompt_template:
        raise HTTPException(
            status_code=500,
            detail="Soul draft prompt template not found in config/prompts/.",
        )
    backend = None
    try:
        backend = api_mod.create_llm_backend(config)
        raw = backend.generate(prompt_template, description)
    except Exception as exc:  # pragma: no cover - depends on provider
        payload = llm_error_payload(exc, config)
        if payload is not None:
            message = str(payload.get("detail") or (payload.get("llm_error") or {}).get("message") or "")
            raise JSONResponseError(JSONResponse(status_code=503, content=payload), message) from exc
        raise HTTPException(
            status_code=502,
            detail=api_mod._redact_error(
                f"LLM call failed: {exc.__class__.__name__}: {exc}", config,
            ),
        )
    finally:
        close = getattr(backend, "close", None)
        if close:
            close()
    payload = _parse_soul_draft_json(raw)
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502,
            detail="LLM did not return a JSON object for the soul draft.",
        )
    try:
        cleaned, validation_notes = _sanitize_soul_draft(payload)
        draft = api_mod.AdminSoulUpdateRequest.model_validate(cleaned)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=api_mod._redact_error(
                f"LLM draft did not match the soul schema: {exc}", config,
            ),
        )
    draft_data = draft.model_dump()
    return {
        "ok": True,
        "draft": draft_data,
        "settings": setting_roles({
            "core_values": draft_data.get("core_values", {}),
            "initial_traits": draft_data.get("initial_traits", {}),
            "dispositions": draft_data.get("dispositions", {}),
            "meanings": draft_data.get("meanings", {}),
        }),
        "backend": config.llm_backend,
        "notes": [
            "This is a draft, not a save. Review the fields and create the character to commit.",
            "LLM-authored drafts may drift from the description on second reading; edit anything that feels off.",
            *validation_notes,
        ],
    }


@router.post("/admin/soul/import")
async def admin_import_soul(req: api_mod.AdminSoulImportRequest) -> dict:
    """Parse pasted soul.yaml or a plain identity document without an LLM call."""
    payload, source = _parse_raw_soul_document(req.raw)
    try:
        draft = api_mod.AdminSoulUpdateRequest.model_validate(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Pasted identity did not match the soul schema: {exc}",
        )
    return {
        "ok": True,
        # Plain text states no weights, interests or opinions. Its draft leaves them out, so
        # saving it leaves them as they are in the file.
        "draft": draft.model_dump(exclude=set(_CARRIED_SOUL_FIELDS) if source == "text" else None),
        "source": source,
        "notes": [
            "Parsed locally. Review the fields and press Save Identity to commit.",
        ],
    }


@router.post("/admin/soul")
async def admin_update_soul(req: api_mod.AdminSoulUpdateRequest) -> dict:
    """Save the setup personality of a character that has not been born yet.

    A living character's personality is authored once. Saving a different one is a new
    character, made through ``POST /admin/character/replace`` so the old one is archived.
    """
    from interface import character_state
    from runtime import character_archive

    config = api_mod._load_runtime_config()
    data_dir = config.data_dir
    workspace = config.resolved_tools_workspace
    if character_state.has_lived(data_dir, workspace=workspace):
        raise HTTPException(
            status_code=409,
            detail=(
                "A character already lives here, and its personality is authored once. "
                "Use Create a new character in Settings to replace it; the current one is archived first."
            ),
        )
    if character_archive.is_living(data_dir, workspace=workspace):
        # Born (Settings alone does that) but never lived: its frozen birth would ignore this save, so it is
        # archived first, with the gate held until the new personality file is in place.
        from interface.routes_character import exclusive_window

        in_use = Path(_soul_path_in_use(api_mod._soul_yaml_path()))
        async with exclusive_window(own_requests=1):
            try:
                archived = await asyncio.to_thread(
                    character_archive.archive_current, data_dir, soul_file=in_use if in_use.is_file() else None,
                    reason="born but never lived, replaced by saving a personality", workspace=workspace,
                )
            except character_archive.ArchiveError as exc:
                raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
            try:
                return await _save_soul(req)
            except Exception:
                if archived is not None:
                    await asyncio.to_thread(character_archive.undo_archive, data_dir, archived, workspace=workspace)
                raise
    return await _save_soul(req)


async def _save_soul(req: api_mod.AdminSoulUpdateRequest) -> dict:
    from config.loader import reset_config

    path = api_mod._soul_yaml_path()
    current = _stated_soul(_soul_path_in_use(path))
    payload = {
        "soul": {
            "schema_version": req.schema_version,
            "character_seed": req.character_seed,
            "dispositions": req.dispositions,
            "name": req.name,
            "identity": req.identity,
            "voice": req.voice,
            "relational_stance": req.relational_stance,
            "likes": req.likes,
            "dislikes": req.dislikes,
            "boundaries": req.boundaries,
            "growth_policy": req.growth_policy,
            "core_values": req.core_values,
            "initial_traits": req.initial_traits,
            "drives": req.drives,
        }
    }
    # Unstated means unchanged. A field the request does not state keeps what the file in use
    # says: the weights, and the optional fields, which are written only when stated somewhere.
    for field in _CARRIED_SOUL_FIELDS:
        if field in req.model_fields_set:
            payload["soul"][field] = getattr(req, field)
        elif field in current:
            payload["soul"][field] = current[field]
    _write_soul_yaml(payload, path)
    reset_config()
    reloaded_manager, _ = api_mod._detach_session_manager_for_reload(
        reason="identity save",
    )
    api_mod._refresh_live_channel_session_manager()
    return _admin_soul_payload(
        _soul_in_use(path),
        saved=True,
        path=path,
        reloaded_session_manager=reloaded_manager,
    )


# ---------------------------------------------------------------------------
# Soul (identity) helpers
# ---------------------------------------------------------------------------


def _write_soul_yaml(data: dict, path: str) -> None:
    """Atomic YAML write: temp file in the same dir, then os.replace."""
    import yaml as _yaml

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        _yaml.safe_dump(
            data,
            handle,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
    os.replace(tmp_path, path)


def _soul_file_snapshot() -> dict:
    from config.loader import _resolve_yaml_path

    path = _resolve_yaml_path("soul.yaml", None).resolve()
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return {"path": str(path), "exists": False, "content_base64": None, "sha256": None}
    return {
        "path": str(path), "exists": True,
        "content_base64": base64.b64encode(content).decode("ascii"),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _llm_configured_for_draft(config: RuntimeConfig) -> bool:
    """True when the configured LLM is callable for draft generation."""
    backend = config.llm_backend
    if backend in {"provider", "openai_compatible"}:
        return bool(config.llm_base_url.strip() and config.llm_model.strip())
    if backend == "codex":
        return api_mod.codex_cli_available()
    if backend == "minimax":
        return bool(
            config.llm_model.strip()
            and (config.llm_api_key or os.environ.get("LLM_API_KEY"))
        )
    if backend == "auto":
        has_generic = bool(
            config.llm_base_url.strip()
            and config.llm_model.strip()
        )
        return has_generic
    return False


def _load_soul_draft_prompt() -> str:
    """Load the soul-from-description prompt template.

    Honors the same OPENROOK_CONFIG_DIR override as every other prompt.
    """
    from config.loader import _load_prompt

    return _load_prompt("soul_from_description.md")


def _parse_soul_draft_json(raw: str) -> dict:
    """Extract a JSON object from an LLM reply.

    Permissive about leading/trailing prose or code fences the LLM may
    emit despite the 'output only JSON' instruction — grabs the first
    top-level {...} block. Raises 502 if no JSON object can be found.
    """
    text = (raw or "").strip()
    if not text:
        raise HTTPException(
            status_code=502,
            detail="LLM returned an empty response for the soul draft.",
        )
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise HTTPException(
            status_code=502,
            detail="LLM did not return a JSON object for the soul draft.",
        )
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM draft was not valid JSON: {exc}",
        )


# Fields a personality file may leave out. The identity routes write and return them only when
# they are stated, so a file without them is never given values its owner did not write.
_OPTIONAL_SOUL_FIELDS = ("self_preservation", "spontaneity", "interests", "opinions", "meanings")

# What a save carries over from the file in use when the request does not state it.
_CARRIED_SOUL_FIELDS = (*_OPTIONAL_SOUL_FIELDS, "core_values", "initial_traits", "drives", "dispositions")


def _soul_path_in_use(target: str) -> str:
    """The personality file a save changes: the write target, or the file read in its place.

    Before the owner's own file exists, the packaged one is in use and a first
    save starts from it. A run that names its own ``soul_path`` is separate: it
    starts from nothing but what it is sent.
    """
    from config.loader import resolve_soul_path

    if Path(target).exists() or api_mod._load_runtime_config().soul_path.strip():
        return target
    return str(resolve_soul_path(api_mod.RUNTIME_CONFIG_PATH))


def _soul_in_use(target: str | None = None):
    """The personality the running configuration uses, read from its own path."""
    from config.loader import get_config, load_config

    in_use = Path(_soul_path_in_use(target or api_mod._soul_yaml_path()))
    if in_use.name == "soul.yaml" and in_use.exists():
        return load_config(in_use.parent).soul
    return get_config().soul


def _stated_soul(path: str) -> dict:
    """The fields the personality file at ``path`` states itself; empty when there is none to read."""
    import yaml as _yaml

    try:
        loaded = _yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, _yaml.YAMLError):
        return {}
    soul = loaded.get("soul", loaded) if isinstance(loaded, dict) else {}
    return dict(soul) if isinstance(soul, dict) else {}


_SOUL_FIELDS = {
    "schema_version", "character_seed", "dispositions",
    "name",
    "identity",
    "voice",
    "relational_stance",
    "growth_policy",
    "likes",
    "dislikes",
    "boundaries",
    "core_values",
    "initial_traits", "drives",
    "self_preservation", "spontaneity", "interests", "opinions", "meanings",
}


def _parse_raw_soul_document(raw: str) -> tuple[dict, str]:
    """Parse pasted identity text into the admin soul schema.

    Accepts either real ``soul.yaml`` (with or without a top-level ``soul`` key)
    or a plain text document beginning with ``Name: ...``. The latter keeps the
    wizard's raw-paste path deterministic instead of depending on an LLM.
    """
    text = raw.strip()
    yaml_payload = _parse_soul_yaml_payload(text)
    if yaml_payload is not None:
        return yaml_payload, "yaml"
    return _parse_plain_soul_document(text), "text"


def _parse_soul_yaml_payload(text: str) -> dict | None:
    import yaml as _yaml

    try:
        loaded = _yaml.safe_load(text)
    except _yaml.YAMLError:
        return None
    if not isinstance(loaded, dict):
        return None

    source = loaded.get("soul") if isinstance(loaded.get("soul"), dict) else loaded
    normalized = {
        str(key).strip().lower().replace("-", "_"): value
        for key, value in source.items()
    }
    if not any(field in normalized for field in _SOUL_FIELDS):
        return None

    return _coerce_soul_payload(normalized)


def _parse_plain_soul_document(text: str) -> dict:
    lines = text.splitlines()
    first_idx = next((i for i, line in enumerate(lines) if line.strip()), -1)
    if first_idx < 0:
        raise HTTPException(status_code=400, detail="Pasted identity document is empty.")

    name = ""
    first = lines[first_idx].strip()
    if first.lower().startswith("name:"):
        name = first.split(":", 1)[1].strip()
        body = "\n".join(lines[first_idx + 1 :]).strip()
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Paste a soul.yaml document or start the identity document with "
                "'Name: <agent name>'."
            ),
        )
    if not name:
        raise HTTPException(status_code=400, detail="Identity document name is empty.")
    if not body:
        raise HTTPException(status_code=400, detail="Identity document body is empty.")

    sections = _split_plain_identity_sections(body)
    identity = sections.get("identity") or body
    return _coerce_soul_payload(
        {
            "name": name,
            "identity": _trim_text(identity, 2000),
            "voice": _trim_text(sections.get("voice", ""), 2000),
            "relational_stance": _trim_text(sections.get("relational_stance", ""), 2000),
            "growth_policy": _trim_text(sections.get("growth_policy", ""), 2000),
            "likes": _plain_list(sections.get("likes", "")),
            "dislikes": _plain_list(sections.get("dislikes", "")),
            "boundaries": _plain_boundaries(sections.get("boundaries", "")),
            "core_values": {},
            "initial_traits": {},
        }
    )


def _split_plain_identity_sections(body: str) -> dict[str, str]:
    markers = {
        "core tone:": "voice",
        "voice:": "voice",
        "relational stance:": "relational_stance",
        "growth policy:": "growth_policy",
        "likes:": "likes",
        "dislikes:": "dislikes",
        "boundaries:": "boundaries",
    }
    sections: dict[str, list[str]] = {"identity": []}
    current = "identity"
    for line in body.splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        for prefix, marker in markers.items():
            if lowered.startswith(prefix):
                current = marker
                sections.setdefault(current, [])
                remainder = stripped.split(":", 1)[1].strip()
                if remainder:
                    sections[current].append(remainder)
                break
        else:
            sections.setdefault(current, []).append(line)
            continue
    return {key: "\n".join(value).strip() for key, value in sections.items()}


def _plain_boundaries(text: str) -> list[str]:
    if not text.strip():
        return []
    items: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("never "):
            parts = [part.strip(" .") for part in stripped.split(".") if part.strip()]
            items.extend(parts)
        else:
            items.append(stripped)
    return [_trim_text(item, 200) for item in items[:32] if item]


def _plain_list(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        for part in line.split(","):
            value = part.strip(" -\t")
            if value:
                items.append(_trim_text(value, 200))
    return items[:32]


def _coerce_soul_payload(data: dict) -> dict:
    return {
        "schema_version": data.get("schema_version", 2),
        "character_seed": data.get("character_seed", 0),
        "dispositions": data.get("dispositions", {}),
        "name": _trim_text(str(data.get("name") or ""), 64),
        "identity": _trim_text(str(data.get("identity") or ""), 2000),
        "voice": _trim_text(str(data.get("voice") or ""), 2000),
        "relational_stance": _trim_text(str(data.get("relational_stance") or ""), 2000),
        "growth_policy": _trim_text(str(data.get("growth_policy") or ""), 2000),
        "likes": _coerce_string_list(data.get("likes")),
        "dislikes": _coerce_string_list(data.get("dislikes")),
        "boundaries": _coerce_string_list(data.get("boundaries")),
        "core_values": _coerce_weight_dict(data.get("core_values")),
        "initial_traits": _coerce_weight_dict(data.get("initial_traits")),
        "drives": _coerce_weight_dict(data.get("drives")),
        # Left out when the document does not state them, so the request model's defaults apply.
        **{field: data[field] for field in _OPTIONAL_SOUL_FIELDS if data.get(field) is not None},
    }


def _coerce_string_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        candidates = value.splitlines()
    elif isinstance(value, list):
        candidates = value
    else:
        candidates = [value]
    return [_trim_text(str(item).strip(), 200) for item in candidates if str(item).strip()]


def _coerce_weight_dict(value) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, float] = {}
    for key, raw in value.items():
        name = str(key).strip()
        if not name:
            continue
        try:
            out[name] = float(raw)
        except (TypeError, ValueError):
            out[name] = 0.5
    return out


def _trim_text(value: str, limit: int) -> str:
    value = value.strip()
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _admin_soul_payload(
    soul,
    *,
    saved: bool = True,
    path: str | None = None,
    reloaded_session_manager: bool = False,
) -> dict:
    notes: list[str] = []
    if saved:
        notes.append(
            "Setup personality saved. A new subject materializes these fields at birth; "
            "an existing subject retains its birth and developed self."
        )
        if reloaded_session_manager:
            notes.append(
                "Active chat sessions were rebuilt; their stored developed self is retained."
            )
    from config.glossary import setting_roles
    from config.loader import DEFAULT_SELF_PRESERVATION, DEFAULT_SPONTANEITY, _DEFAULT_CONFIG_DIR

    # The file in use (the active runtime configuration's), not the environment's default.
    stated = set(_stated_soul(_soul_path_in_use(path or api_mod._soul_yaml_path())))
    if Path(path or api_mod._soul_yaml_path()).resolve().parent == _DEFAULT_CONFIG_DIR.resolve():
        notes.append(
            "To make this identity survive `pip install --upgrade`, set "
            "OPENROOK_CONFIG_DIR to a writable directory outside site-packages "
            "and save again — future writes and reads will use that dir."
        )
    return {
        "soul": {
            "schema_version": soul.schema_version,
            "character_seed": soul.character_seed,
            "dispositions": dict(soul.dispositions),
            "name": soul.name,
            "identity": soul.identity,
            "voice": soul.voice,
            "relational_stance": soul.relational_stance,
            "likes": list(soul.likes),
            "dislikes": list(soul.dislikes),
            "boundaries": list(soul.boundaries),
            "growth_policy": soul.growth_policy,
            "core_values": dict(soul.core_values),
            "initial_traits": dict(soul.initial_traits),
            "drives": dict(soul.drives),
            **{field: copy.deepcopy(getattr(soul, field)) for field in _OPTIONAL_SOUL_FIELDS if field in stated},
        },
        # What a file that leaves the optional fields out is taken to say.
        "defaults": {
            "self_preservation": DEFAULT_SELF_PRESERVATION,
            "spontaneity": DEFAULT_SPONTANEITY,
            "interests": [],
            "opinions": [],
            "meanings": {},
        },
        # Each setting's one-line meaning, and whether the decision uses it by name or through the reading.
        "settings": setting_roles({"core_values": soul.core_values, "initial_traits": soul.initial_traits,
                                   "dispositions": soul.dispositions, "meanings": soul.meanings}),
        "is_default_name": soul.name.strip() == api_mod._DEFAULT_SOUL_NAME,
        "saved": saved,
        "path": path or api_mod._soul_yaml_path(),
        "reloaded_session_manager": reloaded_session_manager,
        "notes": notes,
    }
