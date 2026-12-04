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
    NOISE_TERM, OPENNESS_DRAWS, OPENNESS_REASON_NAMES, POLICY_VERSION, STANCE_ACTS, _PER_PART_OPENNESS,
    DecisionState, Evidence, Perception, Personality, RelationshipDynamics,
    RequestComponent, SelfProposal, TurnDecision, _gain_want, _loyalty_bond, decide, draw_size,
    needs_intention_openness,
)

LEADING_TERMS = 3
_NOISE = NOISE_TERM
_PER_PART_POLICIES = _PER_PART_OPENNESS
_REASON_FACTS = {
    "fear_of_consequences": "consequence_threat",
    "self_image": "self_image_cost",
    "kindness": "other_hurt_cost",
    "gain": "deception_gain",
    "loyalty": "loyalty_harm",
    "survival": "survival_threat",
    "stake": "stake",
}


def _leading(terms) -> list[dict]:
    ranked = sorted(((name, float(value)) for name, value in terms if name != _NOISE),
                    key=lambda item: abs(item[1]), reverse=True)
    return [{"term": name, "value": round(value, 4)} for name, value in ranked[:LEADING_TERMS]]


def _outcome(decision: TurnDecision) -> dict:
    outcome = {
        "grants": list(decision.grants), "declined": list(decision.declined),
        "chosen_silence": decision.chosen_silence,
        "selected_intention": decision.selected_intention.id if decision.selected_intention else None,
        "utility": round(decision.utility, 4),
        # None for a decision made before openness existed.
        "openness": decision.openness if decision.openness_utilities else None,
        "stance": {name: round(value, 4) for name, value in asdict(decision.stance).items()},
    }
    if decision.openness_by_part:
        outcome["openness_by_part"] = {part.component_id: part.openness for part in decision.openness_by_part}
    return outcome


def _openness_parts(decision: TurnDecision, plain: TurnDecision) -> list[dict]:
    """Per-part openness breakdown from the recorded decision and its no-draw counterfactual."""
    if not decision.openness_by_part:
        return []
    plain_by_id = {part.component_id: part for part in plain.openness_by_part}
    comp_by_id = {item.component.id: item.component for item in decision.components}
    prop_by_id = {prop.id: prop for prop in decision.proposals}
    rows = []
    for part in decision.openness_by_part:
        comp = comp_by_id.get(part.component_id)
        prop = prop_by_id.get(part.component_id) if comp is None else None
        plain_part = plain_by_id.get(part.component_id)
        facts = dict(part.facts)
        if comp is not None:
            if _gain_want(comp, decision.personality) <= 0.0:
                facts["deception_gain"] = 0.0
                facts["gain_source"] = ""
            if _loyalty_bond(comp, decision.state) <= 0.0:
                facts["loyalty_harm"] = 0.0
                facts["loyalty_person"] = ""
        plain_utils = dict(plain_part.utilities) if plain_part is not None else {}
        options = []
        for option, option_terms in part.contributions:
            term_map = {name: float(val) for name, val in option_terms}
            reasons = []
            for reason_name in (*OPENNESS_REASON_NAMES, "stake", "resentment"):
                if reason_name not in term_map:
                    continue
                fact_key = _REASON_FACTS.get(reason_name)
                fact_val = facts.get(fact_key) if fact_key else None
                contrib = round(term_map[reason_name], 4)
                if contrib == 0.0 and not fact_val:
                    continue
                entry = {"reason": reason_name, "contribution": contrib}
                if fact_key is not None:
                    entry["fact_name"] = fact_key
                    entry["fact"] = round(float(fact_val or 0.0), 4)
                if reason_name == "gain" and facts.get("gain_source"):
                    entry["tie"] = str(facts["gain_source"])
                if reason_name == "loyalty" and facts.get("loyalty_person"):
                    entry["person"] = str(facts["loyalty_person"])
                reasons.append(entry)
            opt_entry = {
                "option": option,
                "worth": round(dict(part.utilities).get(option, 0.0), 4),
                "worth_without_draw": round(plain_utils.get(option, 0.0), 4),
                "honesty_price": round(term_map.get("honesty", 0.0), 4),
                "checkability_price": round(term_map.get("checkability", 0.0), 4),
                "scrutiny_price": round(term_map.get("scrutiny", 0.0), 4),
                "closeness_price": round(term_map.get("closeness", 0.0), 4),
                "fixed_price": round(term_map.get("concealment", 0.0), 4),
                "spontaneity": round(term_map.get(_NOISE, 0.0), 4),
                "reasons": reasons,
                "terms": {name: round(val, 4) for name, val in term_map.items()},
                "leading_terms": _leading(option_terms),
            }
            if "coming_clean" in term_map:
                opt_entry["coming_clean_price"] = round(term_map["coming_clean"], 4)
            if "keeping_up_lie" in term_map:
                opt_entry["keeping_up_lie_discount"] = round(term_map["keeping_up_lie"], 4)
            options.append(opt_entry)
        without_draw = plain_part.openness if plain_part is not None else "open"
        rows.append({
            "component": part.component_id,
            "kind": comp.kind if comp is not None else (prop.kind if prop is not None else ""),
            "description": comp.description if comp is not None else (prop.content if prop is not None else ""),
            "execution_part": part.execution_part,
            "chosen": part.openness,
            "without_draw": without_draw,
            "noise_changed": part.openness != without_draw,
            "draw": [round(float(u), 4) for u in part.draw],
            "facts": {key: (round(float(val), 4) if isinstance(val, (int, float)) and not isinstance(val, bool) else val)
                      for key, val in facts.items()},
            "options": options,
        })
    return rows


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
    stored_version = str(stored.get("policy_version") or POLICY_VERSION)
    has_openness = "openness" in stored or "openness_utilities" in stored
    if not has_openness:
        random_element = {**random_element, "with_openness": False}
    if "noise" not in random_element and "draw" not in random_element:
        draw = tuple(stored.get("draw") or ())
        base_size = STANCE_ACTS + len(components) + len(proposals)
        has_action = needs_intention_openness(proposals, stored_version)
        size = draw_size(len(components), len(proposals), policy_version=stored_version, has_action=has_action)
        allowed = {size, base_size}
        if stored_version in _PER_PART_POLICIES:
            allowed.add(base_size + OPENNESS_DRAWS)
            allowed.add(base_size + OPENNESS_DRAWS * max(1, len(components)))
        if len(draw) not in allowed:
            raise ValueError("This decision kept no draw to replay")
        random_element = {**random_element, "noise": stored["noise_bound"], "draw": draw,
                          "draw_source": stored.get("draw_source", "")}
    seen = dict(stored.get("perception") or {})
    seen["evidence"] = tuple(Evidence(**item) for item in seen.get("evidence", ()))
    keep_version = stored_version not in _PER_PART_POLICIES
    again = decide(
        Personality(**stored["personality"]), DecisionState(**stored["state"]),
        RelationshipDynamics.from_dict(stored["relationship"], keep_version=keep_version),
        Perception(**seen), components,
        character_seed=0, relationship_id="", turn_id=stored["turn_id"],
        soul_version=stored.get("soul_version", 2), scope=stored.get("scope", "user"),
        proposals=proposals, policy_version=stored_version, **random_element)
    # The seed names the turn; it is not an input once the draw is given. Every earlier
    # policy replays under its own version label and pricing, field for field.
    return replace(again, seed=stored.get("seed", again.seed), policy_version=stored_version)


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
    if decision.openness_by_part:
        if len(decision.openness_by_part) == 1:
            if actual["openness"] != alternative["openness"]:
                changes.append({"what": "openness", "with_noise": actual["openness"],
                                "without_noise": alternative["openness"]})
        else:
            for part in decision.openness_by_part:
                without = plain.openness_of(part.component_id)
                if part.openness != without:
                    changes.append({"what": "openness", "component": part.component_id,
                                    "with_noise": part.openness, "without_noise": without})
    elif None not in (actual["openness"], alternative["openness"]) and actual["openness"] != alternative["openness"]:
        changes.append({"what": "openness", "with_noise": actual["openness"],
                        "without_noise": alternative["openness"]})
    shift = {name: round(actual["stance"][name] - alternative["stance"][name], 4) for name in actual["stance"]}
    openness_parts = _openness_parts(decision, plain)
    report = {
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
    if openness_parts:
        report["openness_parts"] = openness_parts
    return report
