"""One-line meanings for authored values and traits, and which settings have a built-in role.

A meaning is given to the reading beside the setting's name, so that the
reading can estimate how a request touches it. The owner's own line
(``soul.meanings``) comes first, then the neutral glossary
(``config/glossary.yaml``); a name with neither has no meaning line, and none
is invented for it. Nothing here is matched against what a person writes.
"""

from __future__ import annotations

from functools import lru_cache

from config.loader import _DEFAULT_CONFIG_DIR, _load_yaml
from core.willingness import BUILT_IN

TRAIT_KEY = "trait:"   # how a reading names a trait (core/appraisal.py reads the same key)
GROUPS = ("values", "traits", "dispositions", "settings")


@lru_cache(maxsize=1)
def glossary() -> dict[str, dict[str, str]]:
    data = _load_yaml("glossary.yaml", _DEFAULT_CONFIG_DIR)
    return {group: {str(name): str(line) for name, line in (data.get(group) or {}).items()} for group in GROUPS}


def meaning(group: str, name: str, authored: dict | None = None) -> str:
    """The owner's line for this name, else the glossary's, else nothing."""
    own = (authored or {}).get(name)
    if isinstance(own, str) and own.strip():
        return own.strip()
    return glossary().get(group, {}).get(name, "")


def meanings_for(values: dict | None, traits: dict | None, authored: dict | None = None) -> dict[str, str]:
    """Meaning lines for a reading, keyed the way a reading names each setting."""
    lines = {name: meaning("values", name, authored) for name in (values or {})}
    lines.update({TRAIT_KEY + name: meaning("traits", name, authored) for name in (traits or {})})
    return {name: line for name, line in lines.items() if line}


def setting_roles(soul: dict) -> dict[str, dict[str, dict[str, str]]]:
    """For setup: each value, trait and temperament setting, its meaning, and how it acts.

    ``built_in`` settings are used by name in the decision's own arithmetic
    (``core.willingness.BUILT_IN``); what a reading says a request does to one
    of the four built-in values counts only beyond what that already prices.
    Every other value or trait acts ``through the reading``: the reading
    estimates how each request touches it and the decision weighs that by the
    setting's strength. Each setting is priced once
    (``core.willingness.priced_effects``).
    """
    authored = soul.get("meanings") or {}
    result: dict[str, dict[str, dict[str, str]]] = {}
    for group, field in (("values", "core_values"), ("traits", "initial_traits"), ("dispositions", "dispositions")):
        result[field] = {
            name: {"meaning": meaning(group, name, authored),
                   "role": "built_in" if name in BUILT_IN[group] else "reading"}
            for name in (soul.get(field) or {})}
    result["self_preservation"] = {"self_preservation": {"meaning": meaning("settings", "self_preservation", authored), "role": "built_in"}}
    result["spontaneity"] = {"spontaneity": {"meaning": meaning("settings", "spontaneity", authored), "role": "built_in"}}
    return result
