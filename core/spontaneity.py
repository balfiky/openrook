"""Where a turn's random element comes from.

``core.willingness.decide`` is pure: it takes the draw as an input and never
makes one. A live turn asks this module for a fresh draw, and the decision
keeps it, so the turn can be run again exactly. Tests replace
:func:`fresh_draw` (see ``tests/conftest.py``) or pass a draw source to the
pipeline.

The randomness is the operating system's, taken as one random identifier per
draw (122 random bits) and spread over the numbers asked for. It is taken
through ``core.clock.identifiers`` so that a recorded research transition
keeps it with its other captured identifiers and replays the same draw; outside
a recording that is a plain ``uuid4``.
"""

from __future__ import annotations

import random

from core.clock import identifiers

SOURCE = "system"   # recorded with a decision whose draw came from here


def fresh_draw(size: int) -> tuple[float, ...]:
    """``size`` independent numbers in [-1, 1], from real randomness."""
    spread = random.Random(identifiers.uuid4().int)
    return tuple(spread.uniform(-1.0, 1.0) for _ in range(size))
