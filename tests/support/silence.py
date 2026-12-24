"""A character that says nothing by its own choice, for tests of what a chosen silence leads to.

Since willingness-1.14 nothing runs out, so no turn is silent for lack of energy. What is left is
what the character holds against the person: one that neither argues nor walks out keeps silent.
Nothing here selects the silence; the ordinary decision does, and the tests assert it.
"""
from __future__ import annotations

from copy import deepcopy

from config.loader import OpenRookConfig, configuration_scope, get_config
from core.willingness import RelationshipDynamics
from runtime.life_history import LifeHistoryStore


def quiet_character() -> OpenRookConfig:
    """The configured character with little pride and little assertiveness."""
    config = deepcopy(get_config())
    config.soul.dispositions.update({"pride": 0.15, "assertiveness": 0.1, "patience": 0.3})
    return config


def born_quiet(runtime_config) -> None:
    """Commit that character's birth to the data folder, where the sessions of an app find it."""
    with configuration_scope(quiet_character()), LifeHistoryStore(runtime_config) as store:
        store.effective_self()


def holds_much_against(pipeline) -> None:
    """All the injury and grievance there can be toward the person of this pipeline, and no chance in the choice."""
    pipeline._dynamics = RelationshipDynamics(h=1.0, r=1.0)
    pipeline._draw_source = lambda size: (0.0,) * size
