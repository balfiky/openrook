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

from runtime import atomic_files

# Owner-side folders that are not part of a character and stay where they are.
# The rest of ``workspace`` belongs to the owner; only ``<workspace>/own``
# (the character's own folder) moves with the character.
KEPT_IN_PLACE = frozenset({"archives", "backups", "workspace", "skills", "admin_state.json"})

OWN_WORKSPACE_FOLDER = "own"
WORKSPACE_OWN_COPY = "workspace_own"
MANIFEST = "manifest.json"
SOUL_COPY = "soul.yaml"
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_lock = threading.RLock()


NEW_CHARACTER_WARNING = (
    "This replaces the current character. Its memory, life history, study log, own notes, "
    "own workspace folder and sessions are archived first and can be restored, but the new "
    "character starts with none of them and does not remember anyone. Stop any other OpenRook "
    "process that uses this data folder (a terminal chat, a separate Telegram bot) before you continue."
)


class ArchiveError(Exception):
    """An archive could not be made or restored; ``status`` is an HTTP-style code."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def archive_root(data_dir: str) -> Path:
    return Path(data_dir).expanduser() / "archives"


def own_workspace_dir(data_dir: str, workspace: str | Path | None = None) -> Path:
    """The character's own folder inside the tools workspace (``<workspace>/own``)."""
    base = Path(workspace).expanduser() if workspace else Path(data_dir).expanduser() / "workspace"
    return base / OWN_WORKSPACE_FOLDER


def _is_real_dir(path: Path) -> bool:
    """True when ``path`` is a directory itself, never crossing a symbolic link."""
    return not path.is_symlink() and path.is_dir()


def _is_obstacle(path: Path) -> bool:
    """True when ``path`` exists as a symbolic link (even broken) or non-directory."""
    return os.path.lexists(path) and (path.is_symlink() or not path.is_dir())


def _own_workspace_has_content(own_dir: Path) -> bool:
    if not _is_real_dir(own_dir):
        return False
    try:
        return any(own_dir.iterdir())
    except OSError:
        return False


def _is_character_entry(item: Path) -> bool:
    """True for what the app itself creates in the data directory: ``shared``, ``self`` and a person's folder.

    A person's folder is recognised by what the app puts in it (engine state, sessions or a database), so
    stray items (``.DS_Store``, ``lost+found``, a folder the owner added) are neither counted nor moved.
    Symbolic links at the top level are never crossed.
    """
    if not _is_real_dir(item) or item.name in KEPT_IN_PLACE or item.name.startswith("."):
        return False
    if item.name in {"shared", "self"}:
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


def is_living(data_dir: str, *, workspace: str | Path | None = None) -> bool:
    """True when a character has been born or has lived here (it has state to lose)."""
    return bool(character_entries(data_dir)) or _own_workspace_has_content(own_workspace_dir(data_dir, workspace))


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
    atomic_files.write_json(path, data, follow_links=False, indent=2, sort_keys=True, ensure_ascii=False)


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


def _checked_own_workspace_key(manifest: dict[str, Any]) -> str | None:
    """Accept only ``None`` or the single expected ``workspace_own`` name from a manifest."""
    own_key = manifest.get("own_workspace")
    if own_key is None:
        return None
    if not isinstance(own_key, str) or own_key != WORKSPACE_OWN_COPY:
        raise ArchiveError("Archive manifest names an invalid own workspace folder.", 400)
    return WORKSPACE_OWN_COPY


def _checked_entry_name(name: Any) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or name in KEPT_IN_PLACE
        or name.startswith(".")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise ArchiveError("Archive manifest names an invalid entry.", 400)
    return name


def _move_entry(source: Path, target: Path) -> None:
    """Move ``source`` to ``target`` without dereferencing symlinks or leaving partial state."""
    shutil.move(str(source), str(target))


def archive_current(
    data_dir: str,
    *,
    soul_file: str | Path | None,
    reason: str,
    workspace: str | Path | None = None,
) -> dict[str, Any] | None:
    """Move the living character into a new archive. Returns its manifest, or None if nothing lives.

    ``soul_file`` is the personality file the character was running on; it is
    copied, not moved, so the caller can write the next one over it. The
    character's own workspace folder (``<workspace>/own``) moves into the
    archive alongside ``data/``; the rest of the workspace belongs to the owner
    and stays in place. If a move fails, what was already moved is put back and
    the error is raised.
    """
    with _lock:
        root_dir = Path(data_dir).expanduser()
        own_dir = own_workspace_dir(data_dir, workspace)
        if _is_obstacle(own_dir):
            raise ArchiveError(
                f"Cannot archive while {own_dir} exists and is not a directory.",
                409,
            )
        for special in ("shared", "self"):
            special_path = root_dir / special
            if _is_obstacle(special_path):
                raise ArchiveError(
                    f"Cannot archive while {special_path} exists and is not a directory.",
                    409,
                )
        entries = character_entries(data_dir)
        has_own = _own_workspace_has_content(own_dir)
        if not entries and not has_own:
            return None
        move_own = _is_real_dir(own_dir)
        root = archive_root(data_dir)
        root.mkdir(parents=True, exist_ok=True)
        name = soul_name(soul_file)
        archive_id = _new_id(root, name)
        folder = root / archive_id
        folder.mkdir()
        try:
            payload = folder / "data"
            payload.mkdir()
            soul_copied = False
            if soul_file and Path(soul_file).is_file():
                shutil.copy2(soul_file, folder / SOUL_COPY)
                atomic_files.fsync_file(folder / SOUL_COPY)
                soul_copied = True
            manifest: dict[str, Any] = {
                "id": archive_id,
                "name": name,
                "reason": reason,
                "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "entries": [item.name for item in entries],
                "own_workspace": WORKSPACE_OWN_COPY if move_own else None,
                "soul_file": SOUL_COPY if soul_copied else None,
                "complete": False,
                "restored_at": [],
            }
            _write_json(folder / MANIFEST, manifest)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)  # only the folder this call made; nothing was moved yet
            raise
        moved: list[Path] = []
        moved_own = False
        try:
            for item in entries:
                _move_entry(item, payload / item.name)
                moved.append(item)
            if move_own:
                _move_entry(own_dir, folder / WORKSPACE_OWN_COPY)
                moved_own = True
            manifest["complete"] = True
            _write_json(folder / MANIFEST, manifest)
        except Exception:
            if moved_own:
                own_dir.parent.mkdir(parents=True, exist_ok=True)
                _move_entry(folder / WORKSPACE_OWN_COPY, own_dir)
            for item in reversed(moved):
                _move_entry(payload / item.name, item)
            shutil.rmtree(folder, ignore_errors=True)  # only the folder this call made, now empty
            raise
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
    if source.is_symlink():
        os.symlink(os.readlink(source), target)
    elif source.is_dir():
        shutil.copytree(source, target, symlinks=True)
    else:
        shutil.copy2(source, target)


def _rename(source: Path, target: Path) -> None:
    os.rename(source, target)


def undo_archive(
    data_dir: str,
    manifest: dict[str, Any],
    *,
    workspace: str | Path | None = None,
) -> None:
    """Put an archive made a moment ago back where it came from and remove the then-empty archive folder.

    Used when what followed the archive failed, so the live folder ends exactly as it was. The archive
    is never left half-marked: it is either complete and holding its data, or gone because it holds nothing.
    """
    with _lock:
        archive_id = _checked_id(manifest.get("id", ""))
        own_key = _checked_own_workspace_key(manifest)
        entry_names = [_checked_entry_name(name) for name in (manifest.get("entries") or ())]
        folder = archive_root(data_dir) / archive_id
        root = Path(data_dir).expanduser()
        own_target = own_workspace_dir(data_dir, workspace)

        # Check obstacles and symlink boundaries before moving anything back.
        for name in entry_names:
            source = folder / "data" / name
            if source.is_symlink():
                raise ArchiveError(f"Archived entry {name!r} is a symbolic link.", 409)
            if os.path.lexists(source) and os.path.lexists(root / name):
                raise ArchiveError(f"Cannot undo archive while {root / name} is in the way.", 409)
        own_source = (folder / own_key) if own_key is not None else None
        if own_source is not None:
            if own_source.is_symlink():
                raise ArchiveError("Archived own workspace folder is a symbolic link.", 409)
            if os.path.lexists(own_source) and os.path.lexists(own_target):
                raise ArchiveError(f"Cannot undo archive while {own_target} is in the way.", 409)

        restored_entries: list[str] = []
        restored_own = False
        try:
            for name in entry_names:
                source = folder / "data" / name
                if os.path.lexists(source):
                    _move_entry(source, root / name)
                    restored_entries.append(name)
            if own_source is not None and os.path.lexists(own_source):
                own_target.parent.mkdir(parents=True, exist_ok=True)
                _move_entry(own_source, own_target)
                restored_own = True
        except Exception:
            if restored_own and own_source is not None:
                _move_entry(own_target, own_source)
            for name in reversed(restored_entries):
                _move_entry(root / name, folder / "data" / name)
            raise

        own_leftover = bool(own_source is not None and os.path.lexists(own_source))
        leftovers = [item for item in (folder / "data").iterdir()] if _is_real_dir(folder / "data") else []
        if not leftovers and not own_leftover:
            shutil.rmtree(folder, ignore_errors=True)  # a folder this call's caller made, now holding nothing


def restore_archive(
    data_dir: str,
    archive_id: str,
    *,
    soul_file_in_use: str | Path | None,
    soul_write_path: str | Path,
    workspace: str | Path | None = None,
) -> dict[str, Any]:
    """Make an archived character the living one. The one living now is archived first.

    The archive is copied into a staging folder beside the live data first; the live folder is only touched
    once that copy is whole, and then by renames. If anything fails the live folder is exactly what it was.
    The archive is copied, so it stays whole and can be restored again. Older archives that predate
    ``workspace_own`` still restore without error.
    Returns ``{"restored": manifest, "archived_previous": manifest or None}``.
    """
    with _lock:
        folder = archive_root(data_dir) / _checked_id(archive_id)
        manifest = _read_manifest(folder) if _is_real_dir(folder) else None
        if manifest is None:
            raise ArchiveError("No such archive.", 404)
        if not manifest.get("complete"):
            raise ArchiveError("This archive was never finished and cannot be restored.", 409)
        own_key = _checked_own_workspace_key(manifest)
        soul_key = manifest.get("soul_file")
        if soul_key is not None and soul_key != SOUL_COPY:
            raise ArchiveError("Archive manifest names an invalid personality file.", 400)
        payload = folder / "data"
        if payload.is_symlink():
            raise ArchiveError("Archived data directory is a symbolic link.", 409)
        names = sorted(item.name for item in payload.iterdir()) if _is_real_dir(payload) else []
        for name in names:
            _checked_entry_name(name)
            entry_path = payload / name
            if entry_path.is_symlink() or not entry_path.is_dir():
                raise ArchiveError(f"Archived entry {name!r} is not a valid directory.", 409)
        own_copy = (folder / own_key) if own_key is not None else None
        if own_copy is not None and not _is_real_dir(own_copy):
            raise ArchiveError("Archived own workspace folder is missing or invalid.", 409)
        soul_copy = (folder / SOUL_COPY) if soul_key is not None else None
        if soul_copy is not None and (soul_copy.is_symlink() or not soul_copy.is_file()):
            raise ArchiveError("Archived personality file is missing or invalid.", 409)

        root = Path(data_dir).expanduser()
        own_target = own_workspace_dir(data_dir, workspace)
        soul_target = Path(soul_write_path)

        # Pre-flight obstacle checks before staging or moving anything.
        live_entries = {item.name for item in character_entries(data_dir)}
        if _is_obstacle(own_target):
            raise ArchiveError(
                f"Cannot restore while {own_target} exists and is not a directory.",
                409,
            )
        for special in ("shared", "self"):
            special_path = root / special
            if _is_obstacle(special_path):
                raise ArchiveError(
                    f"Cannot restore while {special_path} exists and is not a directory.",
                    409,
                )
        for name in names:
            target_path = root / name
            if os.path.lexists(target_path) and name not in live_entries:
                raise ArchiveError(
                    f"Cannot restore while {target_path} is in the way.",
                    409,
                )
        if soul_copy is not None and soul_target.is_dir() and not soul_target.is_symlink():
            raise ArchiveError(
                f"Cannot restore personality file onto directory {soul_target}.",
                409,
            )

        root.mkdir(parents=True, exist_ok=True)
        staging = root / f".restore-{archive_id}.tmp"
        soul_staged = soul_target.with_name(soul_target.name + ".restore.tmp")
        own_staged = own_target.parent / f".restore-own-{archive_id}.tmp" if own_copy is not None else None
        # A staging path is this restore's own; a symbolic link there would take the copy
        # somewhere else (out of the data folder), so it is refused, never followed.
        for staged_path in (staging, own_staged, soul_staged if soul_copy is not None else None):
            if staged_path is not None and staged_path.is_symlink():
                raise ArchiveError(
                    f"Cannot restore while {staged_path} is a symbolic link; remove it and try again.",
                    409,
                )
        shutil.rmtree(staging, ignore_errors=True)
        if own_staged is not None:
            shutil.rmtree(own_staged, ignore_errors=True)
        try:
            staging.mkdir()
            for name in names:
                _copy_entry(payload / name, staging / name)
            # The copies are forced to disk before anything live is moved.
            atomic_files.fsync_tree(staging)
            if own_copy is not None and own_staged is not None:
                own_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(own_copy, own_staged, symlinks=True)
                atomic_files.fsync_tree(own_staged)
            if soul_copy is not None:
                soul_target.parent.mkdir(parents=True, exist_ok=True)
                soul_staged.unlink(missing_ok=True)
                shutil.copy2(soul_copy, soul_staged)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            if own_staged is not None:
                shutil.rmtree(own_staged, ignore_errors=True)
            soul_staged.unlink(missing_ok=True)
            raise
        previous = None
        placed: list[str] = []
        placed_own = False
        removed_empty_own = False
        try:
            previous = archive_current(
                data_dir,
                soul_file=soul_file_in_use,
                reason=f"replaced by restoring {archive_id}",
                workspace=workspace,
            )
            for name in names:
                _rename(staging / name, root / name)
                placed.append(name)
            if own_staged is not None and own_staged.exists():
                if _is_real_dir(own_target) and not _own_workspace_has_content(own_target):
                    own_target.rmdir()
                    removed_empty_own = True
                _rename(own_staged, own_target)
                placed_own = True
            if soul_staged.exists():
                atomic_files.replace_file(soul_staged, soul_target)
            # The renames into the live folders are forced to disk too.
            atomic_files.fsync_directory(root)
            if placed_own:
                atomic_files.fsync_directory(own_target.parent)
        except Exception:
            if placed_own and own_staged is not None:
                _rename(own_target, own_staged)
            elif removed_empty_own:
                own_target.mkdir(parents=True, exist_ok=True)
            for name in reversed(placed):
                _rename(root / name, staging / name)
            if previous is not None:
                undo_archive(data_dir, previous, workspace=workspace)
            shutil.rmtree(staging, ignore_errors=True)
            if own_staged is not None:
                shutil.rmtree(own_staged, ignore_errors=True)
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
