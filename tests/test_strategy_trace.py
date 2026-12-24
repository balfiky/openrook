"""Explanations cite the frozen decision, not post-execution mood or rule names."""
from dataclasses import replace
from core.strategy import decision_trace
from pipeline import DebugState
from runtime.debug.explain import explain_turn
from tests.policy_fakes import frozen


def test_trace_contains_actual_contributions_and_competing_allocations():
    d = frozen()
    trace = decision_trace(d)
    stored = trace.evidence["turn_decision"]
    assert stored == d.to_dict()
    assert not trace.matched_rule and not trace.rejected_rules
    assert stored["alternatives"] and stored["components"][0]["contributions"]


def test_explanation_uses_decision_time_state_after_live_state_changes():
    d = frozen()
    debug = DebugState(turn_decision=d, modulator_snapshot={"valence": 0.0}, delivery_outcome="backend_failure")
    explanation = explain_turn(debug)
    assert d.state.valence > 0 and f"tone is {d.state.valence:.2f}" in explanation["state"]
    assert "energy" not in explanation["state"] + explanation["strategy"]
    assert str(d.seed) in explanation["strategy"]
    assert "whose_say" in explanation["strategy"]
    assert explanation["delivery"] == "backend_failure"

    # A decision from before willingness-1.14, and one of research mode, had energy to tell of.
    earlier = explain_turn(replace(debug, turn_decision=replace(d, policy_version="willingness-1.13")))
    assert "energy is 1.00" in earlier["state"] and "energy 1.000" in earlier["strategy"]
