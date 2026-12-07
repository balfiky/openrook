"""Crash-safe writing and reading of the state files the app reads back (Round H2).

A write goes to a new temporary file in the target's own folder, is flushed and
forced to disk (``os.fsync``), replaces the target in one step (``os.replace``),
and the folder is forced to disk as well, so after a crash the file is either the
old one or the new one, never empty or half written. On any failure before the
replace, the temporary file is removed and the old file is left as it was.

Permission bits: an existing target keeps its own; a new file is created with the
usual mode (the process umask applies). A file that holds secrets (``secret=True``)
is always owner-only (0600), also when an earlier file there was more open.
``mode=`` sets the bits exactly.

A target that is a symbolic link is written through (the file it points at is
replaced, as ``open(path, "w")`` did) unless ``follow_links=False``, which
replaces the link itself, as the earlier temp-and-rename writers did, and never
looks at what the link points to. ``inside=`` names the folder the written file
must stay in: a link that leads out of it is refused (:class:`LeavesFolder`)
instead of followed. A target that exists but may not be written (a read-only
file) is refused with ``PermissionError``, as opening it for writing would be;
the folder must accept a new file.

A damaged file found while loading is never deleted: :func:`set_aside` renames it
to ``<name>.corrupt-<unix time>-<random>`` in the same folder and logs both paths,
and the caller carries on from defaults or from what is still intact. The rename
and a writer's replace of the same file take the same lock, so a file another
writer has just put in place is never moved aside.

This module imports only the standard library (and ``yaml`` when YAML is written),
so every layer may use it without an import cycle.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import secrets
import stat
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")
PathLike = str | os.PathLike

SECRET_MODE = 0o600
NEW_FILE_MODE = 0o666  # narrowed by the process umask, as open(path, "w") would be
TEMP_SUFFIX = ".tmp"
CORRUPT_MARK = ".corrupt-"


class DamagedFile(ValueError):
    """A file's content cannot be what was written there (empty, cut off or not parseable)."""


class LeavesFolder(PermissionError):
    """A write would follow a symbolic link out of the folder the file belongs in."""


# Replacing a file and setting it aside take the same lock (one of a fixed set,
# chosen by the file's path), so the decision to set a file aside and the rename
# happen while no writer of this process can replace it.
_PATH_LOCKS = tuple(threading.Lock() for _ in range(64))


def _path_lock(path: str) -> threading.Lock:
    return _PATH_LOCKS[hash(os.path.abspath(path)) % len(_PATH_LOCKS)]


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write_bytes(
    path: PathLike,
    data: bytes,
    *,
    secret: bool = False,
    mode: int | None = None,
    follow_links: bool = True,
    inside: PathLike | None = None,
) -> None:
    """Write ``data`` to ``path`` so a crash leaves the old file or the new one, whole.

    ``inside``: the folder the file belongs in; a symbolic link (the file or a folder
    on the way) that would take the write out of it is refused with :class:`LeavesFolder`.
    """
    target = _write_target(path) if follow_links else os.fspath(path)
    folder = os.path.dirname(target) or "."
    if inside is not None:
        _refuse_leaving(os.fspath(path), target, os.fspath(inside))
    existing = _existing_mode(target, follow_links=follow_links)
    if existing is not None and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), target)
    if mode is not None:
        create_mode, final_mode = mode, mode
    elif secret:
        create_mode, final_mode = SECRET_MODE, SECRET_MODE
    elif existing is not None:
        create_mode, final_mode = existing, existing
    else:
        create_mode, final_mode = NEW_FILE_MODE, None
    descriptor, temporary = _create_temporary(folder, os.path.basename(target), create_mode)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            if final_mode is not None:
                # Exact bits regardless of the umask applied at creation.
                os.chmod(temporary, final_mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        with _path_lock(target):
            os.replace(temporary, target)
    except BaseException:
        _remove_quietly(temporary)
        raise
    fsync_directory(folder)


def write_text(
    path: PathLike,
    text: str,
    *,
    encoding: str = "utf-8",
    secret: bool = False,
    mode: int | None = None,
    follow_links: bool = True,
    inside: PathLike | None = None,
) -> None:
    """Write ``text`` crash-safely (see :func:`write_bytes`)."""
    write_bytes(
        path, text.encode(encoding), secret=secret, mode=mode, follow_links=follow_links, inside=inside,
    )


def write_json(
    path: PathLike,
    value: Any,
    *,
    secret: bool = False,
    mode: int | None = None,
    follow_links: bool = True,
    inside: PathLike | None = None,
    trailing_newline: bool = False,
    **dumps_options: Any,
) -> None:
    """Serialise ``value`` with ``json.dumps(**dumps_options)`` and write it crash-safely.

    The value is serialised before anything is written, so a value that cannot be
    serialised leaves the old file untouched.
    """
    text = json.dumps(value, **dumps_options)
    if trailing_newline:
        text += "\n"
    write_text(path, text, secret=secret, mode=mode, follow_links=follow_links, inside=inside)


def write_yaml(
    path: PathLike,
    value: Any,
    *,
    secret: bool = False,
    mode: int | None = None,
    follow_links: bool = True,
    inside: PathLike | None = None,
    **dump_options: Any,
) -> None:
    """Serialise ``value`` with ``yaml.safe_dump(**dump_options)`` and write it crash-safely.

    The value is serialised before anything is written.
    """
    import yaml

    text = yaml.safe_dump(value, **dump_options)
    write_text(path, text, secret=secret, mode=mode, follow_links=follow_links, inside=inside)


def replace_file(staged: PathLike, target: PathLike) -> None:
    """Move an already written ``staged`` file over ``target`` crash-safely.

    For a writer that prepares its file ahead of time (a restore stages the
    personality file before anything is moved): the staged file is forced to disk,
    renamed over the target (a link at ``target`` is replaced, not followed), and
    the folder is forced to disk. On any failure before the rename the staged file
    is removed and the target is left as it was.
    """
    staged_path = os.fspath(staged)
    final = os.fspath(target)
    try:
        fsync_file(staged_path)
        with _path_lock(final):
            os.replace(staged_path, final)
    except BaseException:
        _remove_quietly(staged_path)
        raise
    fsync_directory(os.path.dirname(final) or ".")


def fsync_file(path: PathLike) -> None:
    """Force a file's content to disk."""
    descriptor = os.open(os.fspath(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


# The folder's entries may not have reached the disk: a write must not look successful.
_FOLDER_SYNC_LOST = frozenset({errno.EIO, errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)})
# Too many open files: the folder could not be opened this time; worth a warning, not a failed write.
_OUT_OF_DESCRIPTORS = frozenset({errno.EMFILE, errno.ENFILE})


def fsync_directory(folder: PathLike) -> None:
    """Force a folder's entries (a rename into it, a removal) to disk.

    An I/O error (or a full disk) is logged as an error and raised: the change may not
    survive a crash. Running out of file descriptors to open the folder is logged as a
    warning. Anything else means the platform or file system cannot open or sync a
    folder; it is skipped (the file itself has already been forced to disk by then).
    """
    path = os.fspath(folder)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        _folder_sync_failed(path, exc, "open")
        return
    try:
        os.fsync(descriptor)
    except OSError as exc:
        _folder_sync_failed(path, exc, "sync")
    finally:
        os.close(descriptor)


def _folder_sync_failed(path: str, exc: OSError, step: str) -> None:
    if exc.errno in _FOLDER_SYNC_LOST:
        log.error("Could not %s the folder %s to force it to disk: %s", step, path, exc)
        raise exc
    if exc.errno in _OUT_OF_DESCRIPTORS:
        log.warning("Could not %s the folder %s to force it to disk: %s", step, path, exc)
    else:
        log.debug("Could not %s the folder %s to force it to disk: %s", step, path, exc)


def fsync_tree(root: PathLike) -> None:
    """Force every file and folder under ``root`` (and ``root``) to disk.

    For a whole folder copied in one go (an archive restore, a skill folder import),
    before it is moved into place. Symbolic links are not followed; the folder that
    holds a link is synced, which records the link.
    """
    top = os.fspath(root)
    if os.path.islink(top):
        return
    if not os.path.isdir(top):
        fsync_file(top)
        return
    for folder, _folders, files in os.walk(top, topdown=False, followlinks=False):
        for name in files:
            path = os.path.join(folder, name)
            if not os.path.islink(path) and os.path.isfile(path):
                fsync_file(path)
        fsync_directory(folder)


def is_temporary_name(name: str) -> bool:
    """True for a temporary file this module creates (``.<name>.<random>.tmp``)."""
    return name.startswith(".") and name.endswith(TEMP_SUFFIX)


def is_set_aside_name(name: str) -> bool:
    """True for a damaged file set aside by :func:`set_aside`."""
    return CORRUPT_MARK in name


def _write_target(path: PathLike) -> str:
    target = os.fspath(path)
    # Writing through a link updates the file it points at, as open(path, "w") did,
    # instead of replacing the link itself.
    if os.path.islink(target):
        return os.path.realpath(target)
    return target


def _existing_mode(target: str, *, follow_links: bool = True) -> int | None:
    """The permission bits of the file there, or None for none.

    Without following links a link there is not a file being written: it is replaced
    by a new file, and what it points at is never looked at.
    """
    try:
        info = os.stat(target) if follow_links else os.lstat(target)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        return None
    return stat.S_IMODE(info.st_mode)


def _refuse_leaving(path: str, target: str, inside: str) -> None:
    """Refuse a write whose file, after its links, is not inside ``inside``."""
    folder = os.path.realpath(inside)
    landing = os.path.join(os.path.realpath(os.path.dirname(target) or "."), os.path.basename(target))
    if os.path.commonpath([folder, landing]) != folder:
        raise LeavesFolder(
            f"Refusing to write {path}: a symbolic link takes it to {landing}, outside the data folder "
            f"{folder}. Replace the link with the file itself, or remove it."
        )


def _remove_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        log.warning("Could not remove the temporary file %s", path)


def _create_temporary(folder: str, name: str, create_mode: int) -> tuple[int, str]:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    for _attempt in range(100):
        temporary = os.path.join(folder, f".{name}.{secrets.token_hex(6)}{TEMP_SUFFIX}")
        try:
            return os.open(temporary, flags, create_mode), temporary
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create a temporary file beside {os.path.join(folder, name)}")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def set_aside(path: PathLike, reason: str = "", *, expected: os.stat_result | None = None) -> str | None:
    """Rename a damaged file to ``<name>.corrupt-<unix time>-<random>`` in its folder; never delete it.

    The rename takes the lock a writer of this process takes to replace the file;
    with ``expected`` (the file as it was read) it moves the file only if it is still
    that one, so a file another writer has just put in place is never moved. Each
    copy gets a name of its own and none is ever written over. Returns the new
    path, or None when the file is already gone, has been replaced, or cannot be
    moved (logged). A warning names both paths.
    """
    source = os.fspath(path)
    with _path_lock(source):
        try:
            current = os.stat(source)
        except FileNotFoundError:
            return None
        except OSError as exc:
            log.error("Could not set aside the damaged file %s: %s", source, exc)
            return None
        if expected is not None and _identity(current) != _identity(expected):
            return None
        candidate = _set_aside_name(source)
        try:
            os.rename(source, candidate)
        except FileNotFoundError:
            return None
        except OSError as exc:
            log.error("Could not set aside the damaged file %s as %s: %s", source, candidate, exc)
            return None
    try:
        fsync_directory(os.path.dirname(candidate) or ".")
    except OSError:
        pass  # logged; the file is aside and loading goes on either way
    log.warning(
        "Set aside the damaged file %s as %s%s; carrying on without it",
        source,
        candidate,
        f" ({reason})" if reason else "",
    )
    return candidate


def _set_aside_name(source: str) -> str:
    stamp = int(time.time())
    while True:
        candidate = f"{source}{CORRUPT_MARK}{stamp}-{secrets.token_hex(3)}"
        if not os.path.lexists(candidate):
            return candidate


def _identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class Loaded(Generic[T]):
    """What :func:`load_checked` found: the parsed value, or that the file was damaged."""

    value: T | None
    damaged: bool = False


def load_checked(path: PathLike, parse: Callable[[bytes], T]) -> Loaded[T]:
    """Read ``path`` and ``parse`` its bytes; a damaged file is set aside.

    ``parse`` signals damage by raising ``ValueError`` (``json.JSONDecodeError``,
    ``UnicodeDecodeError`` and :class:`DamagedFile` are all ``ValueError``). A missing
    file gives no value and no damage. Other read errors propagate unchanged. The
    file is set aside only while it is still the one that was read (:func:`set_aside`
    with ``expected``).
    """
    source = os.fspath(path)
    try:
        handle = open(source, "rb")
    except FileNotFoundError:
        return Loaded(None)
    with handle:
        identity = os.fstat(handle.fileno())
        raw = handle.read()
    try:
        return Loaded(parse(raw))
    except ValueError as exc:
        set_aside(source, _damage_reason(raw, exc), expected=identity)
        return Loaded(None, damaged=True)


def load_or_set_aside(path: PathLike, parse: Callable[[bytes], T]) -> T | None:
    """Read ``path`` and ``parse`` its bytes; a damaged file is set aside and None returned.

    See :func:`load_checked`.
    """
    return load_checked(path, parse).value


def _damage_reason(raw: bytes, exc: ValueError) -> str:
    if not raw.strip():
        return "empty"
    return f"{type(exc).__name__}: {exc}"[:200]


def parse_json_object(raw: bytes) -> dict[str, Any]:
    """Parse bytes as one JSON object; anything else is damage."""
    if not raw.strip():
        raise DamagedFile("empty")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise DamagedFile("not a JSON object")
    return data


__all__ = [
    "CORRUPT_MARK",
    "DamagedFile",
    "LeavesFolder",
    "Loaded",
    "SECRET_MODE",
    "TEMP_SUFFIX",
    "fsync_directory",
    "fsync_file",
    "fsync_tree",
    "is_set_aside_name",
    "is_temporary_name",
    "load_checked",
    "load_or_set_aside",
    "parse_json_object",
    "replace_file",
    "set_aside",
    "write_bytes",
    "write_json",
    "write_text",
    "write_yaml",
]
