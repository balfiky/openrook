"""Admin Life History endpoints (``/admin/life/*`` and constitution).

Split out of ``interface/api.py``, which mounts this router at import time
and re-exports the handlers. Handlers resolve shared helpers late through
the ``interface.api`` module object (``api_mod``) so test monkeypatching
on ``interface.api`` keeps working.
"""

from __future__ import annotations

import copy
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from interface import api as api_mod
from runtime.security import generate_owner_token

router = APIRouter(dependencies=[Depends(api_mod._require_owner)])

_MAX_LIFE_UPLOAD_BYTES = 10_000_000
_LIFE_UPLOAD_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".text"}


class AdminLifeTextRequest(BaseModel):
    title: str = Field(default="", max_length=180)
    text: str = Field(..., min_length=1, max_length=250000)
    # Ignored: an offered document is always read as an offered document. Kept so older callers still work.
    source_type: str = Field("pasted_text", min_length=1, max_length=80)
    participants: list[str] = Field(default_factory=list, max_length=20)


class AdminLifeFileRequest(BaseModel):
    file_path: str = Field(..., min_length=1, max_length=4096)
    title: str = Field(default="", max_length=180)
    participants: list[str] = Field(default_factory=list, max_length=20)


class AdminLifeRollbackRequest(BaseModel):
    batch_id: str = Field(..., min_length=1, max_length=80)


class AdminConstitutionRequest(BaseModel):
    """The owner's letter to the character. It is read as an experience; it is not a rule."""

    constitution: str = Field(..., max_length=2000)
    user_id: str = Field(default="", max_length=200)   # the browser's own chat id, to find its relationship


@router.get("/admin/life")
async def admin_life_overview() -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            return store.overview()
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


async def _consider(offer_id: int, user_id: str = "") -> dict:
    """Ask the character whether it will read an offered document, as its own decision."""
    from runtime import offers

    return await offers.consider(api_mod, offer_id, user_id)


@router.post("/admin/life/experiences/text")
async def admin_life_ingest_text(req: AdminLifeTextRequest, consider: bool = True, user_id: str = "") -> dict:
    """Offer pasted text to the character. Nothing is digested unless it decides to read it."""
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            offer = store.offer_document(title=req.title, text=req.text, source_ref="pasted",
                                         participants=req.participants, metadata={"input_mode": "pasted_text"})
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)
    return await _offered(offer, consider, user_id)


async def _offered(offer: dict, consider: bool, user_id: str = "") -> dict:
    decision = await _consider(offer["id"], user_id) if consider else None
    from runtime.life_history import LifeHistoryStore

    config = api_mod._load_runtime_config()
    with LifeHistoryStore(config) as store:
        offer = store.get_offer(offer["id"], with_text=False)
    payload: dict = {"ok": True, "offer": offer, "decision": decision}
    # Offering the first document during setup creates character state (closing the
    # setup window), so generate and save the owner token now so step 6 can finish.
    if not (config.owner_token or "").strip():
        resolved_path = str(Path(api_mod.RUNTIME_CONFIG_PATH).expanduser().resolve())
        candidate = generate_owner_token()
        staged = copy.copy(config)
        staged.owner_token = candidate
        try:
            staged.write_yaml(resolved_path)
        except OSError as exc:
            safe_err = str(exc).replace(candidate, "[redacted]")
            api_mod._log.error(
                "Could not save generated owner_token to %s: %s",
                resolved_path,
                safe_err,
            )
            api_mod._owner_token_save_failed.add(resolved_path)
        else:
            config.owner_token = candidate
            api_mod._owner_token_save_failed.discard(resolved_path)
            api_mod._sync_owner_token_secrets(config)
            payload["generated_owner_token"] = candidate
    return payload


@router.post("/admin/life/experiences/file")
async def admin_life_ingest_file(req: AdminLifeFileRequest, consider: bool = True, user_id: str = "") -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            offer = store.offer_local_file(file_path=req.file_path, title=req.title, participants=req.participants)
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)
    return await _offered(offer, consider, user_id)


@router.post("/admin/life/experiences/upload")
async def admin_life_ingest_upload(
    file: UploadFile = File(...),
    title: str = Form(""),
    participants: str = Form(""),
    consider: bool = True,
    user_id: str = "",
) -> dict:
    """Offer a browser-uploaded text or Markdown file to the character."""
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    filename = api_mod._upload_filename(file, fallback="uploaded-experience.txt")
    suffix = Path(filename).suffix.lower()
    if suffix not in _LIFE_UPLOAD_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="Life History uploads support plain text, Markdown, reStructuredText, or .text files.",
        )
    payload = await api_mod._read_upload_bytes(
        file,
        max_bytes=_MAX_LIFE_UPLOAD_BYTES,
        label="Life History file",
    )
    text = payload.decode("utf-8", errors="replace")
    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            offer = store.offer_uploaded_text(filename=filename, text=text, title=title,
                                              participants=_split_form_list(participants))
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)
    return await _offered(offer, consider, user_id)


@router.get("/admin/life/offers")
async def admin_life_offers() -> dict:
    """Documents offered to the character, with what it decided each time. Nothing here is deleted."""
    from runtime.life_history import LifeHistoryStore

    with LifeHistoryStore(api_mod._load_runtime_config()) as store:
        return {"offers": store.list_offers()}


@router.post("/admin/life/offers/{offer_id}/offer")
async def admin_life_offer_again(offer_id: int, user_id: str = "") -> dict:
    """Offer a document again (one that was declined, or not yet read). Each offer is a new decision."""
    from interface.routes_skills import check_skill_offer
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    config = api_mod._load_runtime_config()
    try:
        with LifeHistoryStore(config) as store:
            offer = store.get_offer(offer_id, with_text=False)
            latest_skill_offer = (
                store._latest_skill_offer_row(str((offer.get("metadata") or {}).get("skill_id") or ""))
                if offer.get("kind") == "skill"
                else None
            )
    except LifeHistoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if offer.get("kind") == "skill":
        meta = offer.get("metadata") or {}
        skill_id = str(meta.get("skill_id") or "")
        expected_hash = str(offer.get("text_hash") or meta.get("skill_hash") or "")
        checked = check_skill_offer(config, skill_id, expected_hash=expected_hash)
        if not checked["available"]:
            return {
                "ok": True,
                "skill": checked["skill"],
                "offer": offer,
                "decision": {
                    "offer_id": offer["id"],
                    "decided": "unavailable",
                    "reason": checked["reason"],
                },
            }
        if (
            offer["status"] in ("cancelled", "superseded")
            or latest_skill_offer is None
            or int(latest_skill_offer["id"]) != int(offer["id"])
        ):
            raise HTTPException(
                status_code=409,
                detail="This skill offer is no longer active.",
            )
    if offer["status"] == "read":
        raise HTTPException(status_code=409, detail="The character has already read this document.")
    return await _offered(offer, True, user_id)


@router.get("/admin/life/experiences")
async def admin_life_experiences(limit: int = 50) -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            return {"experiences": store.list_experiences(limit=limit)}
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


@router.get("/admin/life/evolution")
async def admin_life_evolution(limit: int = 100) -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            return {"evolution_events": store.list_evolution(limit=limit)}
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


@router.get("/admin/life/beliefs")
async def admin_life_beliefs(limit: int = 100) -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            return {"beliefs": store.list_beliefs(limit=limit)}
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


@router.get("/admin/life/drives")
async def admin_life_drives() -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            return {"drives": store.list_drives()}
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


@router.post("/admin/life/rollback")
async def admin_life_rollback(req: AdminLifeRollbackRequest) -> dict:
    raise HTTPException(
        status_code=410,
        detail="Life History rollback was removed; use an explicit genesis reset for a full reset.",
    )


@router.get("/admin/identity/constitution")
async def admin_get_constitution() -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            return store.get_constitution()
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


@router.put("/admin/identity/constitution")
async def admin_set_constitution(req: AdminConstitutionRequest) -> dict:
    """Save the owner's letter and offer it to the character, which decides whether to read it."""
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    config = api_mod._load_runtime_config()
    try:
        with LifeHistoryStore(config) as store:
            saved = store.set_constitution(req.constitution)
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)
    decision = None
    if saved["offer"] is not None and not saved["read"]:
        decision = await _consider(saved["offer"]["id"], req.user_id)
        with LifeHistoryStore(config) as store:
            saved = store.get_constitution()
    return {"ok": True, **saved, "decision": decision}


@router.get("/admin/life/open-questions")
async def admin_life_open_questions(
    status: str | None = "open",
    limit: int = 50,
) -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    normalized_status: str | None
    if status in ("", "all"):
        normalized_status = None
    elif status in ("open", "pursuing", "resolved", "abandoned"):
        normalized_status = status
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status filter: {status}",
        )
    bounded_limit = max(1, min(int(limit), 200))
    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            return {
                "questions": store.list_open_questions(
                    status=normalized_status, limit=bounded_limit,
                ),
                "counts": store.count_open_questions(),
            }
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


@router.post("/admin/life/open-questions/{question_id}/abandon")
async def admin_life_abandon_open_question(question_id: int) -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            updated = store.abandon_open_question(question_id)
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)
    if not updated:
        raise HTTPException(
            status_code=404,
            detail=f"Open question {question_id} not found or already closed.",
        )
    return {"ok": True, "id": question_id, "status": "abandoned"}


@router.post("/admin/life/open-questions/{question_id}/resolve")
async def admin_life_resolve_open_question(question_id: int) -> dict:
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    try:
        with LifeHistoryStore(api_mod._load_runtime_config()) as store:
            updated = store.resolve_open_question(question_id)
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)
    if not updated:
        raise HTTPException(
            status_code=404,
            detail=f"Open question {question_id} not found or already closed.",
        )
    return {"ok": True, "id": question_id, "status": "resolved"}


@router.post("/admin/life/metabolism/tick")
async def admin_life_metabolism_tick() -> dict:
    """Manually trigger the wall-clock metabolism tick.

    Idempotent under the configured rate limit (``metabolism_min_elapsed_days``,
    default 1 day). Useful for operator-driven reflection and as a stand-in
    for an external scheduler.
    """
    from runtime.life_history import LifeHistoryError, LifeHistoryStore

    config = api_mod._load_runtime_config()
    try:
        with LifeHistoryStore(config) as store:
            return {
                "ok": True,
                **store.wall_clock_decay(
                    min_elapsed_days=float(config.metabolism_min_elapsed_days),
                ),
            }
    except LifeHistoryError as exc:
        _raise_life_http_error(exc)


def _raise_life_http_error(exc: Exception) -> None:
    detail = str(exc)
    code = 404 if "not found" in detail.lower() else 400
    raise HTTPException(status_code=code, detail=detail)


def _close_optional_backend(backend) -> None:
    close = getattr(backend, "close", None)
    if callable(close):
        close()


def _split_form_list(raw: str) -> list[str]:
    values = []
    for item in str(raw or "").replace("\n", ",").split(","):
        stripped = item.strip()
        if stripped:
            values.append(stripped)
    return values[:20]
