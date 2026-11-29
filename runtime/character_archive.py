"""Archive, list and restore a whole character.

A character is its personality file plus what it has lived: everything in the
data directory except the owner's own folders (the archives themselves, backups,
the tools workspace, imported skills and the setup state file). Replacing a
character moves that state into ``<data_dir>/archives/<id>/data`` and copies
its personality file next to it. Nothing here deletes character data: archiving
moves, restoring copies, so an archive stays whole after it has been restored.

The functions do no waiting on running work. A caller that has open database
handles or live sessions closes them first (``interface/routes_character.py``
does, and so does terminal setup, which holds none).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Owner-side folders that are not part of a character and stay where they are.
KEPT_IN_PLACE = frozenset({"archives", "backups", "workspace", "skills", "admin_state.json"})

MANIFEST = "manifest.json"
SOUL_COPY = "soul.yaml"
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_lock = threading.RLock()


NEW_CHARACTER_WARNING = (
    "This replaces the current character. Its memory, life history, study log and sessions are "
    "archived first and can be restored, but the new character starts with none of them and "
    "does not remember anyone. Stop any other OpenRook process that uses this data folder "
    "(a terminal chat, a separate Telegram bot) before you continue."
)


class ArchiveError(Exception):
    """An archive could not be made or restored; ``status`` is an HTTP-style code."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def archive_root(data_dir: str) -> Path:
    return Path(data_dir).expanduser() / "archives"


def _is_character_entry(item: Path) -> bool:
    """True for what the app itself creates in the data directory: ``shared`` and a person's folder.

    A person's folder is recognised by what the app puts in it (engine state, sessions or a database), so
    stray items (``.DS_Store``, ``lost+found``, a folder the owner added) are neither counted nor moved.
    """
    if not item.is_dir() or item.name in KEPT_IN_PLACE or item.name.startswith("."):
        return False
    if item.name == "shared":
        return True
    try:
        return (item / "engine_state.json").exists() or (item / "sessions").is_dir() \
            or any(child.suffix == ".db" for child in item.iterdir() if child.is_file())
    except OSError:
        return False


def character_entries(data_dir: str) -> list[Path]:
    """The top-level items of the data directory that belong to the character."""
    root = Path(data_dir).expanduser()
    if not root.is_dir():
        return []
    return sorted((item for item in root.iterdir() if _is_character_entry(item)), key=lambda item: item.name)


def is_living(data_dir: str) -> bool:
    """True when a character has been born or has lived here (it has state to lose)."""
    return bool(character_entries(data_dir))


def soul_name(path: str | Path | None) -> str:
    """The name in a personality file, or an empty string when it cannot be read."""
    if not path:
        return ""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        soul = data.get("soul", data) if isinstance(data, dict) else {}
        return str(soul.get("name") or "") if isinstance(soul, dict) else ""
    except (OSError, yaml.YAMLError):
        return ""


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", text.strip()).strip("-").lower()
    return cleaned[:40] or "character"


def _new_id(root: Path, name: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{stamp}-{_slug(name)}"
    candidate, count = base, 1
    while (root / candidate).exists():
        count += 1
        candidate = f"{base}-{count}"
    return candidate


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_manifest(folder: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _checked_id(archive_id: str) -> str:
    if not isinstance(archive_id, str) or not _ID_PATTERN.match(archive_id) or ".." in archive_id:
        raise ArchiveError("Not a valid archive id.", 400)
    return archive_id


def archive_current(
    data_dir: str,
    *,
    soul_file: str | Path | None,
    reason: str,
) -> dict[str, Any] | None:
    """Move the living character into a new archive. Returns its manifest, or None if nothing lives.

    ``soul_file`` is the personality file the character was running on; it is
    copied, not moved, so the caller can write the next one over it. If a move
    fails, what was already moved is put back and the error is raised.
    """
    with _lock:
        entries = character_entries(data_dir)
        if not entries:
            return None
        root = archive_root(data_dir)
        root.mkdir(parents=True, exist_ok=True)
        name = soul_name(soul_file)
        archive_id = _new_id(root, name)
        folder = root / archive_id
        folder.mkdir()
        payload = folder / "data"
        payload.mkdir()
        soul_copied = False
        if soul_file and Path(soul_file).is_file():
            shutil.copy2(soul_file, folder / SOUL_COPY)
            soul_copied = True
        manifest: dict[str, Any] = {
            "id": archive_id,
            "name": name,
            "reason": reason,
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "entries": [item.name for item in entries],
            "soul_file": SOUL_COPY if soul_copied else None,
            "complete": False,
            "restored_at": [],
        }
        _write_json(folder / MANIFEST, manifest)
        moved: list[Path] = []
        try:
            for item in entries:
                shutil.move(str(item), str(payload / item.name))
                moved.append(item)
        except Exception:
            for item in reversed(moved):
                shutil.move(str(payload / item.name), str(item))
            shutil.rmtree(folder, ignore_errors=True)  # only the folder this call made, now empty
            raise
        manifest["complete"] = True
        _write_json(folder / MANIFEST, manifest)
        return manifest


def list_archives(data_dir: str) -> list[dict[str, Any]]:
    """Every archive that has a manifest, newest first."""
    root = archive_root(data_dir)
    if not root.is_dir():
        return []
    found = []
    for folder in root.iterdir():
        manifest = _read_manifest(folder) if folder.is_dir() else None
        if manifest is not None:
            found.append(manifest)
    return sorted(found, key=lambda item: str(item.get("created_at", "")), reverse=True)


def _copy_entry(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def _rename(source: Path, target: Path) -> None:
    os.rename(source, target)


def undo_archive(data_dir: str, manifest: dict[str, Any]) -> None:
    """Put an archive made a moment ago back where it came from and remove the then-empty archive folder.

    Used when what followed the archive failed, so the live folder ends exactly as it was. The archive
    is never left half-marked: it is either complete and holding its data, or gone because it holds nothing.
    """
    folder = archive_root(data_dir) / manifest["id"]
    root = Path(data_dir).expanduser()
    for name in manifest.get("entries", []):
        source = folder / "data" / name
        if source.exists():
            shutil.move(str(source), str(root / name))
    leftovers = [item for item in (folder / "data").iterdir()] if (folder / "data").is_dir() else []
    if not leftovers:
        shutil.rmtree(folder, ignore_errors=True)  # a folder this call's caller made, now holding nothing


def restore_archive(
    data_dir: str,
    archive_id: str,
    *,
    soul_file_in_use: str | Path | None,
    soul_write_path: str | Path,
) -> dict[str, Any]:
    """Make an archived character the living one. The one living now is archived first.

    The archive is copied into a staging folder beside the live data first; the live folder is only touched
    once that copy is whole, and then by renames. If anything fails the live folder is exactly what it was.
    The archive is copied, so it stays whole and can be restored again.
    Returns ``{"restored": manifest, "archived_previous": manifest or None}``.
    """
    with _lock:
        folder = archive_root(data_dir) / _checked_id(archive_id)
        manifest = _read_manifest(folder) if folder.is_dir() else None
        if manifest is None:
            raise ArchiveError("No such archive.", 404)
        if not manifest.get("complete"):
            raise ArchiveError("This archive was never finished and cannot be restored.", 409)
        payload = folder / "data"
        root = Path(data_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        staging = root / f".restore-{archive_id}.tmp"
        soul_target = Path(soul_write_path)
        soul_staged = soul_target.with_name(soul_target.name + ".restore.tmp")
        soul_copy = folder / SOUL_COPY if manifest.get("soul_file") else None
        shutil.rmtree(staging, ignore_errors=True)
        try:
            staging.mkdir()
            names = sorted(item.name for item in payload.iterdir())
            for name in names:
                _copy_entry(payload / name, staging / name)
            if soul_copy is not None and soul_copy.is_file():
                soul_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(soul_copy, soul_staged)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            soul_staged.unlink(missing_ok=True)
            raise
        previous = None
        placed: list[str] = []
        try:
            previous = archive_current(data_dir, soul_file=soul_file_in_use,
                                       reason=f"replaced by restoring {archive_id}")
            for name in names:
                _rename(staging / name, root / name)
                placed.append(name)
            if soul_staged.exists():
                os.replace(soul_staged, soul_target)
        except Exception:
            for name in reversed(placed):
                _rename(root / name, staging / name)
            if previous is not None:
                undo_archive(data_dir, previous)
            shutil.rmtree(staging, ignore_errors=True)
            soul_staged.unlink(missing_ok=True)
            raise
        shutil.rmtree(staging, ignore_errors=True)  # empty: every entry was renamed out of it
        manifest.setdefault("restored_at", []).append(
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        )
        try:
            _write_json(folder / MANIFEST, manifest)
        except OSError:
            pass  # the restore is done; only its note in the archive is missing
        return {"restored": manifest, "archived_previous": previous}
