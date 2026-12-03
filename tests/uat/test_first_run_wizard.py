from __future__ import annotations

import pytest

from tests.uat.conftest import assert_no_browser_errors, expect, expect_json

pytestmark = pytest.mark.uat


def test_first_run_wizard_configures_identity_life_and_allows_chat(uat_server_first_run, page):
    page.goto(uat_server_first_run.base_url + "/")
    expect(page.locator("#wizardOverlay")).to_have_class("wizard-overlay open", timeout=15_000)

    # Get Started stays disabled until the privacy consent box is ticked
    # (added 2026-05-11); the wizard cannot proceed without it.
    page.check("#wiz-consent-checkbox")
    page.click("text=Get Started")
    page.click(".wizard-preset[data-preset='codex']")
    page.click("#wizPanel-2 button.primary")
    expect(page.locator("#wizPanel-3")).to_be_visible(timeout=15_000)

    page.click("#wizPanel-3 button.primary")
    expect(page.locator("#wizPanel-4")).to_be_visible(timeout=15_000)

    page.fill("#wiz-soul-name", "UAT OpenRook")
    page.select_option("#wiz-soul-archetype", "researcher")
    page.fill("#wiz-soul-notes", "Keep UAT answers concise and inspectable.")
    page.click("#wizPanel-4 button.primary")
    expect(page.locator("#wizPanel-5")).to_be_visible(timeout=15_000)

    page.fill("#wiz-life-title", "First UAT experience")
    page.fill("#wiz-life-participants", "operator, UAT OpenRook")
    page.fill(
        "#wiz-life-text",
        "Learning, curiosity, autonomy, and relationship repair are formative for this setup.",
    )
    page.click("#wizPanel-5 button.primary")
    # Life ingest calls the LLM — allow extra time for live backends
    expect(page.locator("#wizPanel-6")).to_be_visible(timeout=120_000)
    expect(page.locator("#wiz-summary")).to_contain_text("First experience")

    page.click("#wizPanel-6 button.primary")
    # Completing first-run setup generates and reveals the owner token once;
    # a second click closes the wizard after the operator has seen it.
    expect(page.locator("#wiz-owner-token-box")).to_be_visible(timeout=15_000)
    shown_token = (page.locator("#wiz-owner-token").text_content() or "").strip()
    assert shown_token
    page.click("#wizPanel-6 button.primary")
    expect(page.locator("#wizardOverlay")).not_to_have_class("wizard-overlay open", timeout=15_000)

    assert uat_server_first_run.sync_owner_token() == shown_token
    setup = expect_json(uat_server_first_run.get("/admin/config"))["setup"]
    assert setup["completed"] is True
    life = expect_json(uat_server_first_run.get("/admin/life"))
    assert life["counts"]["experiences"] >= 1

    page.fill("#msgInput", "hello after setup")
    page.click("#sendBtn")
    expect(page.locator(".message-row.assistant .msg-body")).to_have_count(1, timeout=90_000)

    assert_no_browser_errors(page)
