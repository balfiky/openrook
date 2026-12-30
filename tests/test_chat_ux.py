"""Exercise browser chat state and feedback without a live model or browser."""

from pathlib import Path
import shutil
import subprocess

import pytest


pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not available")


@pytest.mark.parametrize("scenario", [
    "history_restore",
    "history_restore_failure",
    "history_auth_restore",
    "history_settings_race",
    "chat_pending",
    "slow_reply",
    "fast_reply",
    "backend_failure",
    "network_failure",
    "plaintext_failure",
    "connection_result",
    "connection_summary",
    "wizard_model_choice",
    "wizard_preserves_independence_setting",
    "wizard_keeps_thinking_level",
    "thinking_level",
    "wizard_presets_no_model",
    "boot_calls_chat_status_not_admin",
    "wizard_finish_stores_and_shows_owner_token",
    "owner_route_never_falls_back_to_chat_token",
    "drawer_open_wizard_on_lived_character_enters_replace_flow",
    "wizard_draft_edits_self_preservation_interests_and_opinions",
    "empty_reply_chosen_silence",
    "empty_reply_expression_failure",
    "empty_reply_backend_failure",
])
def test_chat_feedback_and_actions(scenario):
    harness = Path(__file__).with_name("chat_ux.mjs")
    result = subprocess.run(
        ["node", str(harness), scenario],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
