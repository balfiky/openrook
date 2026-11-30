"""The counterfactual half of a study entry: the same decision without its random element.

``core.willingness.decide`` is pure. A decision keeps the draw that was its
random element, so running it again on its own recorded inputs with that draw
gives the same decision (:func:`replay`), and running it with the noise bound
at zero shows what would have been chosen if nothing random had entered, and
so whether the random element changed the outcome. Nothing here changes how a
decision is made or calls a model.
"""

from __future__ import annotations

from dataclasses import asdict, replace

from core.willingness import (
    NOISE_TERM, OPENNESS_DRAWS, DecisionState, Evidence, Perception, Personality, RelationshipDynamics,
    RequestComponent, SelfProposal, TurnDecision, decide, draw_size,
)

LEADING_TERMS = 3
_NOISE = NOISE_TERM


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
        # None for a decision made before openness existed.
        "openness": decision.openness if decision.openness_utilities else None,
        "stance": {name: round(value, 4) for name, value in asdict(decision.stance).items()},
    }


def decide_from_record(stored: dict, **random_element) -> TurnDecision:
    """Decide again from a stored decision record alone (``TurnDecision.to_dict()``, as the study log keeps it).

    Every input is rebuilt from the record: personality, state, relationship,
    perception, components, proposals. Without ``random_element`` the stored
    bound and draw are used, which gives the stored decision again; a record
    that kept no draw raises ``ValueError``. ``noise=0.0`` gives the decision
    with no random element.
    """
    components = tuple(RequestComponent(**item["component"]) for item in stored.get("components", ()))
    proposals = tuple(SelfProposal(**item) for item in stored.get("proposals") or ())
    if not random_element:
        draw = tuple(stored.get("draw") or ())
        size = draw_size(len(components), len(proposals))
        # A draw kept before openness was chosen has no numbers for it.
        if len(draw) not in (size, size - OPENNESS_DRAWS):
            raise ValueError("This decision kept no draw to replay")
        random_element = dict(noise=stored["noise_bound"], draw=draw, draw_source=stored.get("draw_source", ""))
    if "openness" not in stored and "openness_utilities" not in stored:
        # A record from before openness existed is run again without it.
        random_element = {**random_element, "with_openness": False}
    seen = dict(stored.get("perception") or {})
    seen["evidence"] = tuple(Evidence(**item) for item in seen.get("evidence", ()))
    again = decide(
        Personality(**stored["personality"]), DecisionState(**stored["state"]),
        RelationshipDynamics.from_dict(stored["relationship"]), Perception(**seen), components,
        character_seed=0, relationship_id="", turn_id=stored["turn_id"],
        soul_version=stored.get("soul_version", 2), scope=stored.get("scope", "user"),
        proposals=proposals, **random_element)
    # The seed names the turn; it is not an input once the draw is given. A record of the
    # policy just before this one was decided by the same arithmetic, without openness, and
    # keeps its own label, so that it is reproduced field for field.
    # A record of 1.5 holds nothing that 1.6 decides differently, and keeps its label too.
    kept = {"policy_version": stored["policy_version"]} if (
        (not again.openness_utilities and stored.get("policy_version") == "willingness-1.4")
        or stored.get("policy_version") == "willingness-1.5") else {}
    return replace(again, seed=stored.get("seed", again.seed), **kept)


def replay(decision: TurnDecision) -> TurnDecision:
    """The decision run again from its own stored record, with its stored draw.

    Raises ``ValueError`` for a decision that kept no draw (one recorded before
    draws were stored): its random element cannot be reproduced.
    """
    return decide_from_record(decision.to_dict())


def counterfactual(decision: TurnDecision) -> dict:
    """What the decision would have been with no random element, and what weighed most.

    Both runs are made from the stored form of the decision, so what the study
    log keeps is shown to be enough to reproduce the turn.
    """
    stored = decision.to_dict()
    try:
        plain = decide_from_record(stored, noise=0.0)
    except (ValueError, TypeError, KeyError) as error:
        return {"available": False, "reason": str(error)}
    try:
        # The stored record reproduces the turn: the same decision, field for field.
        replayed = decide_from_record(stored).to_dict() == stored
    except (ValueError, TypeError, KeyError):
        replayed = None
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
    if None not in (actual["openness"], alternative["openness"]) and actual["openness"] != alternative["openness"]:
        changes.append({"what": "openness", "with_noise": actual["openness"],
                        "without_noise": alternative["openness"]})
    shift = {name: round(actual["stance"][name] - alternative["stance"][name], 4) for name in actual["stance"]}
    return {
        "available": True,
        "noise_bound": decision.noise_bound,
        # The random element itself and where it came from, so the turn can be run again exactly.
        # replay_matches is null when the decision kept no draw.
        "draw": list(decision.draw),
        "draw_source": decision.draw_source,
        "replay_matches": replayed,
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
        # What holding back and misleading were each worth against being open, and what weighed most.
        "openness": [
            {"option": option, "worth": round(dict(decision.openness_utilities).get(option, 0.0), 4),
             "worth_without_noise": round(dict(plain.openness_utilities).get(option, 0.0), 4),
             "leading_terms": _leading(option_terms)}
            for option, option_terms in decision.openness_contributions],
    }
