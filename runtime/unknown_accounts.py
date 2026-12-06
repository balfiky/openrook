"""Store for unknown accounts that wrote while Owner only is active (Round H1).

Lives in ``<data_dir>/shared/unknown_accounts.db`` so it moves with the
character archive like the other ``shared/`` stores. Nothing in a conversation
turn (perception, decision, expression, review, memory or Study log) ever reads
this store; it exists solely so Settings can list unknown private Telegram
senders and offer "This is me".
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Any

UNKNOWN_ACCOUNTS_DB = "unknown_accounts.db"
MAX_UNKNOWN_ACCOUNTS = 20


def unknown_accounts_path(data_dir: str) -> str:
    return os.path.join(data_dir, "shared", UNKNOWN_ACCOUNTS_DB)


class UnknownAccountsStore:
    """Bounded table of at most 20 most recent unknown private-chat accounts."""

    def __init__(self, data_dir: str) -> None:
        self.path = unknown_accounts_path(data_dir)
        self._lock = threading.Lock()
        self._ready = False

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    def _open(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        if not self._ready:
            conn.executescript(
                "PRAGMA journal_mode=WAL;"
                "CREATE TABLE IF NOT EXISTS unknown_accounts ("
                " account TEXT PRIMARY KEY,"
                " platform TEXT NOT NULL,"
                " account_id TEXT NOT NULL,"
                " display_name TEXT NOT NULL DEFAULT '',"
                " first_seen_at REAL NOT NULL,"
                " last_seen_at REAL NOT NULL"
                ");"
                "CREATE INDEX IF NOT EXISTS idx_unknown_accounts_last_seen"
                " ON unknown_accounts(last_seen_at DESC);"
            )
            self._ready = True
        return conn

    def record(
        self,
        platform: str,
        account_id: str,
        display_name: str = "",
        *,
        now: float | None = None,
    ) -> None:
        """Record or refresh an unknown account and trim to at most 20 most recent."""
        plat = str(platform or "").strip().lower()
        acct_id = str(account_id or "").strip()
        if not plat or not acct_id:
            return
        account = f"{plat}:{acct_id}"
        name = str(display_name or "").strip()
        seen_at = float(time.time() if now is None else now)
        with self._lock:
            conn = self._open()
            try:
                conn.execute(
                    "INSERT INTO unknown_accounts"
                    " (account, platform, account_id, display_name, first_seen_at, last_seen_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(account) DO UPDATE SET"
                    "  display_name = CASE WHEN excluded.display_name != '' THEN excluded.display_name ELSE unknown_accounts.display_name END,"
                    "  last_seen_at = MAX(unknown_accounts.last_seen_at, excluded.last_seen_at)",
                    (account, plat, acct_id, name, seen_at, seen_at),
                )
                conn.execute(
                    "DELETE FROM unknown_accounts WHERE account NOT IN ("
                    " SELECT account FROM unknown_accounts"
                    " ORDER BY last_seen_at DESC, first_seen_at DESC, account ASC"
                    " LIMIT ?)",
                    (MAX_UNKNOWN_ACCOUNTS,),
                )
                conn.commit()
            finally:
                conn.close()

    def list(self) -> list[dict[str, Any]]:
        """List recorded unknown accounts, most recent first. Never creates the DB."""
        if not self.exists():
            return []
        with self._lock:
            conn = self._open()
            try:
                rows = conn.execute(
                    "SELECT account, platform, account_id, display_name, first_seen_at, last_seen_at"
                    " FROM unknown_accounts"
                    " ORDER BY last_seen_at DESC, first_seen_at DESC, account ASC"
                    " LIMIT ?",
                    (MAX_UNKNOWN_ACCOUNTS,),
                ).fetchall()
                return [
                    {
                        "account": row["account"],
                        "platform": row["platform"],
                        "account_id": row["account_id"],
                        "display_name": row["display_name"],
                        "first_seen_at": float(row["first_seen_at"]),
                        "last_seen_at": float(row["last_seen_at"]),
                    }
                    for row in rows
                ]
            finally:
                conn.close()

    def remove(self, account: str) -> bool:
        """Delete one unknown account (e.g. after pairing). Never creates the DB."""
        if not self.exists():
            return False
        acct = str(account or "").strip()
        if not acct:
            return False
        with self._lock:
            conn = self._open()
            try:
                cur = conn.execute(
                    "DELETE FROM unknown_accounts WHERE account = ?",
                    (acct,),
                )
                conn.commit()
                return int(cur.rowcount or 0) > 0
            finally:
                conn.close()

    def clear(self) -> int:
        """Delete all recorded unknown accounts. Never creates the DB."""
        if not self.exists():
            return 0
        with self._lock:
            conn = self._open()
            try:
                cur = conn.execute("DELETE FROM unknown_accounts")
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()
