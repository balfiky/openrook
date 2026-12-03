"""Shared test helpers for owner-token authentication."""

from __future__ import annotations

import json
import time
from pathlib import Path

TEST_OWNER_TOKEN = "test-owner-token"


def owner_headers(token: str = TEST_OWNER_TOKEN) -> dict[str, str]:
    """Authorization header carrying the owner bearer token."""
    return {"Authorization": f"Bearer {token}"}


def mark_setup_complete(data_dir: str | Path) -> None:
    """Write ``<data_dir>/admin_state.json`` marking first-run setup complete."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    now = time.time()
    (root / "admin_state.json").write_text(
        json.dumps(
            {
                "setup_completed": True,
                "completed_at": now,
                "last_config_save_at": now,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
