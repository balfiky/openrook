"""Crash-safe writing and reading of the state files the app reads back (Round H2).

A write goes to a new temporary file in the target's own folder, is flushed and
forced to disk (``os.fsync``), replaces the target in one step (``os.replace``),
and the folder is forced to disk as well, so after a crash the file is either the
old one or the new one, never empty or half written. On any failure before the
replace, the temporary file is removed and the old file is left as it was.

Permission bits: an existing target keeps its own; a new file is created with the
usual mode (the process umask applies) or, for a file that holds secrets
(``secret=True``), owner-only (0600). ``mode=`` sets the bits exactly.

A target that is a symbolic link is written through (the file it points at is
replaced, as ``open(path, "w")`` did) unless ``follow_links=False``, which
replaces the link itself, as the earlier temp-and-rename writers did. A target
that exists but may not be written (a read-only file) is refused with
``PermissionError``, as opening it for writing would be; the folder must accept
a new file.

A damaged file found while loading is never deleted: :func:`set_aside` renames it
to ``<name>.corrupt-<unix time>`` in the same folder and logs both paths, and the
caller carries on from defaults or from what is still intact.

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
import time
from typing import Any, Callable, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")
PathLike = str | os.PathLike

SECRET_MODE = 0o600
NEW_FILE_MODE = 0o666  # narrowed by the process umask, as open(path, "w") would be
TEMP_SUFFIX = ".tmp"
CORRUPT_MARK = ".corrupt-"


class DamagedFile(ValueError):
    """A file's content cannot be what was written there (empty, cut off or not parseable)."""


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
) -> None:
    """Write ``data`` to ``path`` so a crash leaves the old file or the new one, whole."""
    target = _write_target(path) if follow_links else os.fspath(path)
    folder = os.path.dirname(target) or "."
    existing = _existing_mode(target)
    if existing is not None and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), target)
    if mode is not None:
        create_mode, final_mode = mode, mode
    elif existing is not None:
        create_mode, final_mode = existing, existing
    else:
        create_mode, final_mode = (SECRET_MODE if secret else NEW_FILE_MODE), None
    descriptor, temporary = _create_temporary(folder, os.path.basename(target), create_mode)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            if final_mode is not None:
                # Exact bits regardless of the umask applied at creation.
                os.chmod(temporary, final_mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        except OSError:
            log.warning("Could not remove the temporary file %s", temporary)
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
) -> None:
    """Write ``text`` crash-safely (see :func:`write_bytes`)."""
    write_bytes(path, text.encode(encoding), secret=secret, mode=mode, follow_links=follow_links)


def write_json(
    path: PathLike,
    value: Any,
    *,
    secret: bool = False,
    mode: int | None = None,
    follow_links: bool = True,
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
    write_text(path, text, secret=secret, mode=mode, follow_links=follow_links)


def write_yaml(
    path: PathLike,
    value: Any,
    *,
    secret: bool = False,
    mode: int | None = None,
    follow_links: bool = True,
    **dump_options: Any,
) -> None:
    """Serialise ``value`` with ``yaml.safe_dump(**dump_options)`` and write it crash-safely.

    The value is serialised before anything is written.
    """
    import yaml

    text = yaml.safe_dump(value, **dump_options)
    write_text(path, text, secret=secret, mode=mode, follow_links=follow_links)


def replace_file(staged: PathLike, target: PathLike) -> None:
    """Move an already written ``staged`` file over ``target`` crash-safely.

    For a writer that prepares its file ahead of time (a restore stages the
    personality file before anything is moved): the staged file is forced to disk,
    renamed over the target (a link at ``target`` is replaced, not followed), and
    the folder is forced to disk.
    """
    staged_path = os.fspath(staged)
    final = os.fspath(target)
    fsync_file(staged_path)
    os.replace(staged_path, final)
    fsync_directory(os.path.dirname(final) or ".")


def fsync_file(path: PathLike) -> None:
    """Force a file's content to disk."""
    descriptor = os.open(os.fspath(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_directory(folder: PathLike) -> None:
    """Force a folder's entries (a rename into it) to disk.

    Skipped where the platform cannot open a directory or cannot sync one; the
    file itself has already been forced to disk by then.
    """
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(os.fspath(folder), flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        log.debug("Could not sync the folder %s", folder)
    finally:
        os.close(descriptor)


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


def _existing_mode(target: str) -> int | None:
    try:
        return stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        return None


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


def set_aside(path: PathLike, reason: str = "") -> str | None:
    """Rename a damaged file to ``<name>.corrupt-<unix time>`` in its folder; never delete it.

    Returns the new path, or None when the file is already gone or cannot be moved
    (logged). A warning names both paths.
    """
    source = os.fspath(path)
    stamp = int(time.time())
    candidate = f"{source}{CORRUPT_MARK}{stamp}"
    count = 1
    while os.path.lexists(candidate):
        candidate = f"{source}{CORRUPT_MARK}{stamp}-{count}"
        count += 1
    try:
        os.rename(source, candidate)
    except FileNotFoundError:
        return None
    except OSError as exc:
        log.error("Could not set aside the damaged file %s as %s: %s", source, candidate, exc)
        return None
    fsync_directory(os.path.dirname(candidate) or ".")
    log.warning(
        "Set aside the damaged file %s as %s%s; carrying on without it",
        source,
        candidate,
        f" ({reason})" if reason else "",
    )
    return candidate


def load_or_set_aside(path: PathLike, parse: Callable[[bytes], T]) -> T | None:
    """Read ``path`` and ``parse`` its bytes; a damaged file is set aside and None returned.

    ``parse`` signals damage by raising ``ValueError`` (``json.JSONDecodeError``,
    ``UnicodeDecodeError`` and :class:`DamagedFile` are all ``ValueError``). A missing
    file returns None. Other read errors propagate unchanged. The file is set aside
    only while it is still the one that was read, so a file another writer has just
    replaced in the meantime is never moved.
    """
    source = os.fspath(path)
    try:
        handle = open(source, "rb")
    except FileNotFoundError:
        return None
    with handle:
        identity = os.fstat(handle.fileno())
        raw = handle.read()
    try:
        return parse(raw)
    except ValueError as exc:
        try:
            current = os.stat(source)
        except FileNotFoundError:
            return None
        if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
            set_aside(source, _damage_reason(raw, exc))
        return None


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
    "SECRET_MODE",
    "TEMP_SUFFIX",
    "fsync_directory",
    "fsync_file",
    "is_set_aside_name",
    "is_temporary_name",
    "load_or_set_aside",
    "parse_json_object",
    "replace_file",
    "set_aside",
    "write_bytes",
    "write_json",
    "write_text",
    "write_yaml",
]
