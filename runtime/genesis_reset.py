"""Archive the living character so the next start begins a fresh one.

The personality is authored once and no character record is deleted without
archiving first. ``openrook-genesis-reset`` warns, asks for confirmation, and
archives the whole character through ``runtime.character_archive`` (identical to
the new-character flow in Settings and terminal setup).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from config import loader as config_loader
from config.environment import project_env
from runtime import character_archive
from runtime.config import ConfigFileDamaged, load_config_for_start


CONFIRMATION = "REPLACE"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openrook-genesis-reset")
    parser.add_argument("--config", default=project_env("RUNTIME_CONFIG", "runtime_config.yaml"))
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation.")
    args = parser.parse_args(argv)

    config_path = Path(args.config).expanduser().resolve()
    try:
        config = load_config_for_start(str(config_path))
    except ConfigFileDamaged as exc:
        print(str(exc))
        return 1
    if config.research_mode:
        print("Cannot reset a character while research_mode is enabled.")
        return 1

    workspace = config.resolved_tools_workspace
    if not character_archive.is_living(config.data_dir, workspace=workspace):
        print("No living character state found; nothing to archive.")
        return 0

    print(character_archive.NEW_CHARACTER_WARNING)
    if not args.yes:
        typed = input(f"Type '{CONFIRMATION}' to archive the current character and start fresh: ")
        if typed.strip() != CONFIRMATION:
            print("Confirmation did not match; aborting.")
            return 1

    soul_path = config_loader.resolve_soul_path(config_path)
    manifest = character_archive.archive_current(
        config.data_dir,
        soul_file=soul_path if soul_path.is_file() else None,
        reason="archived via openrook-genesis-reset",
        workspace=workspace,
    )
    if manifest is None:
        print("No living character state found; nothing to archive.")
        return 0
    archive_dir = character_archive.archive_root(config.data_dir) / manifest["id"]
    print(f"Archived character state as {manifest['id']} at {archive_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
