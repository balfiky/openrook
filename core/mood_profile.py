"""The personal mood profile: where a character's mood rests, how far it swings, how fast it returns.

After the DynAffect account of mood (a home base, its variability, and the pull back to it). All
three come from the character's own settings and follow them as it develops; nothing is stored, and
the owner has no setting for it. Pure arithmetic: no clock, no model, no language.

``home`` is the valence the mood rests at, ``gain`` multiplies what a felt event does to valence,
and ``half_life_hours`` is how long half of the way back takes. ``core/emotional_engine.py`` applies
them. Only ordinary mode has a profile (``PolicyFeature.MOOD_PROFILE``); a research engine never gets one.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

# What stands in for a setting a character does not hold, so that a missing one is neutral and is
# never read as a zero. They are the shipped default character's own numbers. It holds no warmth,
# and the decision, too, counts an absent warmth as none (``core/willingness.py::_company``). Together
# they give the neutral profile: home 0.50, gain 1.00, half-life 3.6 h.
DEFAULT_CALM = 0.80
DEFAULT_WARM = 0.0
DEFAULT_ATTACHMENT = 0.50
DEFAULT_FORGIVENESS = 0.55

NEUTRAL_VALENCE = 0.50
NEUTRAL_SOCIABLE = 0.25          # half of warmth and attachment together, at the numbers above
HOME_RANGE = (0.30, 0.70)
GAIN_RANGE = (0.75, 1.80)
SHORTEST_HALF_LIFE_HOURS = 0.5   # with the strongest pull home
HALF_LIFE_SPAN = 144.0           # the weakest pull takes this many times longer: 72 h


@dataclass(frozen=True)
class MoodProfile:
    """Resting valence, how much a felt event moves it, and the half-life of the way back."""

    home: float
    gain: float
    half_life_hours: float

    @property
    def half_life_seconds(self) -> float:
        return self.half_life_hours * 3600.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class MoodPassage:
    """What one turn or wake did to the mood, beside the profile it was lived by. For the owner's study log."""

    valence_before: float
    valence_after: float
    home: float
    gain: float
    half_life_hours: float


def relative_valence(valence: float, home: float | None) -> float:
    """Valence read against where this character's mood rests, so that each one at rest is neutral.

    Without a resting mood (research mode) it is read as it is.
    """
    return valence if home is None else _clamp(valence - home + NEUTRAL_VALENCE, 0.0, 1.0)


def mood_profile_from_self(current_self: Mapping[str, Any] | None) -> MoodProfile:
    """The profile of the developing self as it stands (``runtime/developing_self.py``)."""
    return _from_settings(current_self, traits="traits")


def mood_profile_from_soul(soul: Any) -> MoodProfile:
    """The profile of an authored personality: a loaded soul, or its stored birth record."""
    return _from_settings(soul, traits="initial_traits")


def mood_profile(*, calm: float, warm: float, attachment: float, forgiveness: float) -> MoodProfile:
    """The three numbers from the four settings they rest on, each in [0, 1]."""
    sociable = 0.5 * (attachment + warm)
    home = NEUTRAL_VALENCE + 0.25 * (calm - DEFAULT_CALM) + 0.20 * (sociable - NEUTRAL_SOCIABLE)
    gain = 1.0 + (DEFAULT_CALM - calm)
    attractor = 0.45 * calm + 0.35 * forgiveness + 0.20 * sociable
    return MoodProfile(home=_clamp(home, *HOME_RANGE), gain=_clamp(gain, *GAIN_RANGE),
                       half_life_hours=SHORTEST_HALF_LIFE_HOURS * HALF_LIFE_SPAN ** (1.0 - attractor))


def _from_settings(source: Any, *, traits: str) -> MoodProfile:
    held = _part(source, traits)
    drives = _part(source, "drives")
    dispositions = _part(source, "dispositions")
    return mood_profile(
        calm=_setting(held, "calm", DEFAULT_CALM), warm=_setting(held, "warm", DEFAULT_WARM),
        attachment=_setting(drives, "attachment", DEFAULT_ATTACHMENT),
        forgiveness=_setting(dispositions, "forgiveness", DEFAULT_FORGIVENESS))


def _part(source: Any, name: str) -> Mapping[str, Any]:
    part = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
    return part if isinstance(part, Mapping) else {}


def _setting(held: Mapping[str, Any], name: str, default: float) -> float:
    """What the character holds under this name, an explicit zero included; else the neutral number."""
    value = held.get(name)
    if isinstance(value, Mapping):
        value = value.get("value")   # a drive of the developing self keeps its level and its baselines
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return _clamp(float(value), 0.0, 1.0)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
