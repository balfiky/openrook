"""The counterfactual half of a study entry: the same decision without its random element.

``core.willingness.decide`` is pure. Running it again on the decision's own
recorded inputs with the noise bound at zero shows what would have been chosen
if nothing random had entered, and so whether the random element changed the
outcome. Nothing here changes how a decision is made or calls a model.
"""

from __future__ import annotations

from dataclasses import asdict

from core.willingness import TurnDecision, decide

LEADING_TERMS = 3
_NOISE = "seeded_noise"


def _leading(terms) -> list[dict]:
    ranked = sorted(((name, float(value)) for name, value in terms if name != _NOISE),
                    key=lambda item: abs(item[1]), reverse=True)
    return [{"term": name, "value": round(value, 4)} for name, value in ranked[:LEADING_TERMS]]


def _outcome(decision: TurnDecision) -> dict:
    return {
        "grants": list(decision.grants), "declined": list(decision.declined),
        "chosen_silence": decision.chosen_silence,
        "selected_intention": decision.selected_intention.id if decision.selected_intention else None,
        "utility": round(decision.utility, 4),
        "stance": {name: round(value, 4) for name, value in asdict(decision.stance).items()},
    }


def counterfactual(decision: TurnDecision) -> dict:
    """What the decision would have been with no random element, and what weighed most."""
    try:
        plain = decide(
            decision.personality, decision.state, decision.relationship, decision.perception,
            tuple(item.component for item in decision.components),
            character_seed=0, relationship_id="", turn_id=decision.turn_id,
            soul_version=decision.soul_version, noise=0.0, scope=decision.scope,
            proposals=decision.proposals)
    except ValueError as error:
        return {"available": False, "reason": str(error)}
    actual, alternative = _outcome(decision), _outcome(plain)
    changes = [{"what": "grant", "component": item.component.id, "with_noise": item.granted,
                "without_noise": other.granted}
               for item, other in zip(decision.components, plain.components) if item.granted != other.granted]
    if actual["chosen_silence"] != alternative["chosen_silence"]:
        changes.append({"what": "silence", "with_noise": actual["chosen_silence"],
                        "without_noise": alternative["chosen_silence"]})
    if actual["selected_intention"] != alternative["selected_intention"]:
        changes.append({"what": "intention", "with_noise": actual["selected_intention"],
                        "without_noise": alternative["selected_intention"]})
    shift = {name: round(actual["stance"][name] - alternative["stance"][name], 4) for name in actual["stance"]}
    return {
        "available": True,
        "noise_bound": decision.noise_bound,
        "noise_changed_outcome": bool(changes),
        "changes": changes,
        "with_noise": actual,
        "without_noise": alternative,
        "stance_shift": shift,
        "noise_changed_stance": max(abs(v) for v in shift.values()) > 1e-9,
        "stance_shift_max": max(abs(v) for v in shift.values()),
        "components": [
            {"id": item.component.id, "granted": item.granted, "willingness": round(item.willingness, 4),
             "margin": round(item.margin, 4),
             "margin_without_noise": round(other.margin, 4),
             "noise": round(dict(item.contributions).get(_NOISE, 0.0), 4),
             "leading_terms": _leading(item.contributions)}
            for item, other in zip(decision.components, plain.components)],
        # Taken from the noise-free run, so the random amounts are not among what "weighed most".
        "relational_leading_terms": _leading(plain.relational_contributions),
        "intention_leading_terms": _leading(plain.intention_contributions),
    }
