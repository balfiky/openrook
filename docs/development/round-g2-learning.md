# Round G2 learning

A granted `learning.intake` checks the written address or pasted text using the intake's
usual minimum. The turn writes one accepted F2 plan under the person's canonical key
and links it to the committed decision. The same transaction saves the unread address
or up to 200,000 characters of pasted text, the participant and the original sitting
in `learning_payloads` in `own_life.db`. The plan adds to unfinished-plan load. The
writer and reviewer receive the `taken_up` receipt, which records that study is still
pending. An empty or short offer keeps the usual intake failure. Conversation digestion
uses the chat around a pasted offer so the offered text reaches development at study.

At a wake `continue_plan` competes at the ordinary F2 price. An address uses the
registered `web.fetch` with both F2 permission gates and the committed operand. The
wake extracts the readable text from that response. The intake still takes up to
200,000 characters, and G1 uses its existing 60,000-character digest window. The
offering person is the participant and canonical source. The wake passes its live
relationship and mood to G1, and the Study entry shows the cycle and its effects.
Contact remains a separate choice.

A permission refusal blocks the step and keeps the payload. A call cap or unusable
digest leaves the offer waiting on its plan. A fetch failure or insufficient readable
text closes the plan as `unreadable`, recording the reason and a promise price of zero.
Completion and a chosen drop also remove the payload, and a drop pays the normal F2
promise price. Restart and archive restore keep unread payloads. Wipe memory deletes
the person's plans and payloads together. The policy is `willingness-1.11`. Stored
earlier policies replay under their own versions. Research mode keeps the in-turn
intake and `willingness-1.6`.

## Simulation

Run `python3 -m openrook_tools.learning_sim --offered`. Each fresh run uses a shipped
preset, one pasted offer, the real turn and wake pipeline, and scripted model answers.
The close person's trust is 0.90 and the character's bonding is 0.80. The stranger run
starts both at 0.50. The clock moves by the default `life_wake_interval_seconds`
(15 minutes) until the plan closes or 24 hours pass. The draw uses seed `20261205`.
The promise price is the price of dropping the plan at the reported wake.

| Preset | Offered by | Outcome | Wakes | Promise price |
| --- | --- | --- | --- | --- |
| Steady companion | Close person | Studied | 1 | 0.6480 |
| Steady companion | Stranger | Studied | 1 | 0.4850 |
| Sharp operator | Close person | Studied | 1 | 0.5975 |
| Sharp operator | Stranger | Studied | 1 | 0.4472 |
| Research partner | Close person | Studied | 1 | 0.6560 |
| Research partner | Stranger | Studied | 1 | 0.4910 |
| Warm mentor | Close person | Studied | 1 | 0.6289 |
| Warm mentor | Stranger | Studied | 1 | 0.4708 |
| Sensitive realist | Close person | Studied | 1 | 0.6000 |
| Sensitive realist | Stranger | Studied | 1 | 0.4491 |
| Custom | Close person | Studied | 1 | 0.6480 |
| Custom | Stranger | Studied | 1 | 0.4850 |

## Changed tests

- `test_round_g1_learning.py::test_granted_learning_uses_live_store_and_rejects_backend_truncation`
  checks the cut-off answer and successful retry at wakes.
- `test_learning_intake.py::test_learning_material_receives_a_fresh_grant_before_being_taken_up`
  checks the short offer's failure and the fresh grant's unread payload.
- `test_request_routing.py::test_a_learning_request_in_another_language_is_taken_from_the_reading_and_a_role_beside_it_survives`
  checks the unread Spanish text and the independent role decision.
- `test_request_routing.py::test_learning_material_at_an_address_keeps_the_address_the_person_wrote`
  checks the exact address and absence of a turn fetch.
- `test_request_routing.py::test_a_learning_request_without_material_fails_truthfully_and_the_material_can_follow`
  checks the failure and the later offer's plan.
- `test_request_routing.py::test_learning_material_is_the_message_without_the_asking_span_and_is_never_copied_into_the_reading`
  checks the payload after removing the asking span.
- `test_request_routing.py::test_learning_named_without_a_tool_entry_is_taken_up_and_a_skipped_operation_is_not_a_failure`
  checks that a named learning grant produces `taken_up` and that skipped and failed receipts stay distinct.
- `test_runtime.py::test_explicit_learning_request_receipts_an_unread_plan`,
  `test_learning_intake_preempts_skill_creation_tools` and
  `test_life_history_offer_preempts_tools_and_remains_unread` check the unread receipt
  and payload while keeping the existing location and skill claims subject to review.
- `test_social_tools.py::test_taking_up_learning_has_a_grant_and_receipt_before_expression`
  checks that the grant commits before the plan write and that the writer sees the receipt.
- `test_perception_guards.py::test_the_trace_covers_routing_tool_selection_plans_and_learning`
  and its shared scenario follow the offer into the real unread store. The perception and
  reply fixtures pin the machine labels now reached by those guards.

The suites for calibration, debug API, emotional quality, openness and thought, own life,
the Phase 11 report, E1, E2, F1, F2 and whole personality each updated one current-version
assertion to `willingness-1.11`. The research case in `test_round_g2_learning.py` pins
the prompts, receipt, record shapes and database tables captured from `git show HEAD:`.
