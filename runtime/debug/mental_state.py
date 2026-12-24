"""Shared mental-state presentation helpers.

These functions are read-only. Telegram, web admin, and debug surfaces should
derive mental-health labels from the same snapshot math.

Energy is shown only for a moment that had any (:func:`has_energy`): research mode, and decisions
from before ``willingness-1.14``. Where the mood has a place of its own to rest, valence is shown as
it is, with that place beside it, and is judged by how far it is from there.
"""

from __future__ import annotations

from typing import Any

from core.mood_profile import relative_valence
from core.policy_versions import PolicyFeature, has_policy_feature

_ENERGY = "energy"
_DEFAULTS = {"arousal": 0.5, "valence": 0.5, "certainty": 0.5, "bonding": 0.5, _ENERGY: 1.0, "resolution": 0.0}


def has_energy(debug: Any | None = None, *, research_mode: bool = False) -> bool:
    """Whether the moment shown had a reserve of energy: its decision's policy says so, or without one its mode."""
    version = str(getattr(getattr(debug, "turn_decision", None), "policy_version", "") or "")
    if version:
        return not has_policy_feature(version, PolicyFeature.NO_ENERGY)
    return bool(research_mode or getattr(debug, "_research_mode", False) or getattr(debug, "research_mode", False))


def modulator_names(energy: bool) -> tuple[str, ...]:
    """What a view of the mood lists, in its order."""
    return tuple(name for name in _DEFAULTS if energy or name != _ENERGY)


def default_value(name: str) -> float:
    return _DEFAULTS[name]


def resting_valence(debug: Any | None = None, engine: Any | None = None) -> float | None:
    """Where the mood shown rests: as its turn kept it, else as the engine has it now. None in research mode."""
    home = (getattr(debug, "mood_profile", None) or {}).get("home")
    if home is None:
        home = getattr(getattr(engine, "mood_profile", None), "home", None)
    return None if home is None else float(home)


def rests_at(home: float | None) -> str:
    """What a view says after the valence; nothing where the mood has no place of its own to rest."""
    return "" if home is None else f" (rests at {home:.2f})"


def mood_facts(engine: Any) -> dict[str, Any]:
    """What an owner's view gives beside the numbers of the mood: its profile, or in research mode the energy left."""
    if engine.uses_energy:
        return {_ENERGY: engine.state.energy}
    return {"mood_profile": engine.mood_profile.to_dict()}


def normalize_snapshot(snapshot: dict[str, Any] | None, *, home: float | None = None) -> dict[str, float]:
    """The mood as its labels judge it: each number in range, and valence against where the mood rests."""
    raw = snapshot or {}
    mood = {name: _safe_float(raw.get(name), _DEFAULTS[name]) for name in modulator_names(_ENERGY in raw)}
    mood["valence"] = relative_valence(mood["valence"], home)
    return mood


def stability_score(snapshot: dict[str, Any] | None, *, home: float | None = None) -> int:
    s = normalize_snapshot(snapshot, home=home)
    strain = (
        abs(s["arousal"] - 0.5) * 0.7
        + abs(s["valence"] - 0.5) * 0.9
        + (1.0 - s["certainty"]) * 0.5
        + (1.0 - s.get(_ENERGY, 1.0)) * 0.8
        + s["resolution"] * 0.9
    )
    return max(0, min(100, round(100 * (1.0 - min(1.0, strain / 2.2)))))


def health_label(score: int) -> str:
    if score >= 80:
        return "stable"
    if score >= 60:
        return "strained"
    if score >= 40:
        return "distressed"
    return "critical"


def mental_health(snapshot: dict[str, Any] | None, *, home: float | None = None) -> dict[str, Any]:
    score = stability_score(snapshot, home=home)
    return {
        "score": score,
        "label": health_label(score),
    }


def bar(value: float, width: int = 10) -> str:
    filled = max(0, min(width, int(value * width)))
    return "█" * filled + "░" * (width - filled)


def _safe_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, number))
