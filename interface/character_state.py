"""Whether a character has lived, as opposed to merely been born (Settings alone can give birth)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from runtime.security import is_setup_completed
from runtime.character_archive import (
    _own_workspace_has_content,
    character_entries,
    is_living,
    own_workspace_dir,
)

# The session Settings opens to list tools (web, user "admin"). It is the owner looking, not a person talked with.
OWNER_PAGE_USER_DIR = "web_admin"


def _count(db_path: Path, table: str) -> int | None:
    """Rows in a table of a database, read without writing. None when it cannot be read."""
    if not db_path.is_file():
        return 0
    try:
        connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
        try:
            return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        finally:
            connection.close()
    except sqlite3.OperationalError as exc:
        return 0 if "no such table" in str(exc) else None  # a database the app made but has not written to yet
    except sqlite3.Error:
        return None


def has_lived(data_dir: str, *, workspace: str | Path | None = None) -> bool:
    """True when the character has done more than be born: a turn is on record or an experience was taken in.

    Opening Settings is enough to give a character its birth, so being born alone is not living. A database
    that cannot be read counts as lived, because losing a life is the worse mistake.
    """
    root = Path(data_dir).expanduser()
    if not is_living(data_dir, workspace=workspace):
        return False
    if _own_workspace_has_content(own_workspace_dir(data_dir, workspace)):
        return True
    counts = (_count(root / "shared" / "study_log.db", "entries"),
              _count(root / "shared" / "life_history.db", "experience_events"))
    if any(count is None or count > 0 for count in counts):
        return True
    # State that is neither of those databases, such as self notes or another person's memory, is a life too.
    known = {"shared", OWNER_PAGE_USER_DIR}
    return any(item.name not in known and not item.name.endswith("-journal") for item in character_entries(data_dir))


def life_may_start(config) -> bool:
    """Whether the character's own life may run: once setup is finished, or for a character that has lived.

    A character born while the owner is still in the setup wizard does not wake, write or
    take anything in until setup is marked complete (Round H4). An install whose character has
    already lived goes on as before, whatever its setup record says. The web server and the
    console runtime both ask this before starting it.
    """
    return is_setup_completed(config.data_dir) or has_lived(
        config.data_dir, workspace=config.resolved_tools_workspace)
