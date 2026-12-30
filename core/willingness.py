"""The runtime's pure choice owner. No language matching, IO or model calls.

All coefficients below are a versioned, inspectable preference model, not fitted
human psychology. Perception supplies uncertain consequences; authored weights
and current resources price them. Atomic grants are optimized jointly with a
continuous, concave relational allocation. Labels never feed back into choice.

How open the character is in what it says (open, holding back or misleading) is
chosen here too, after the allocation and without changing it: the allocation
is the same whichever openness is chosen.

The random element is a stored draw: one number in [-1, 1] per stance act,
request component and own intention, and two openness numbers per component
(for holding back and for misleading), scaled by a bound that follows from the
authored spontaneity and the current arousal. The same inputs and the same draw
always give the same decision. This module never draws: a caller supplies the
draw (``core/spontaneity.py``), and a call without one derives it from the turn
seed, which is what tests and offline tools use. From willingness-1.15 on an
option of a wake, and interest in the person, are moved by it only as far as
they offer something.

The same function decides what the character does with a moment of its own (a
wake of its life loop): a decision of scope ``self`` with no request
components, whose options are its own intentions (reflect, look back, pursue,
contact, and before willingness-1.14 rest) and doing nothing. Nobody is being
spoken to in such a moment, so no conversational act is realised or rewarded and
no floor is taken; the options are priced by the same resource terms as any
intention and one is picked, or none. And in a person's turn two intentions come
from how it feels about that person: saying nothing (``withhold``) and ending the
conversation (``leave``).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
import hashlib
import itertools
import json
import math
import random
from typing import TYPE_CHECKING, Any

from core.policy_versions import (
    DRAW_ONLY_POLICY_VERSION, LOOK_BACK_POLICY_VERSION, OPENNESS_DRAWS, POLICY_VERSION,
    RESEARCH_POLICY_VERSION as RESEARCH_POLICY_VERSION,
    SEED_LABEL, STANCE_ACTS, TALK_POLICY_VERSION, PolicyFeature, allowed_draw_sizes, draw_size,
    has_policy_feature, versions_with_feature,
)

if TYPE_CHECKING:
    from core.types import ModulatorState

# Compatibility names for the version groups previously defined here.
_HAS_PLANS = versions_with_feature(PolicyFeature.PLANS)
_HAS_SELF_ACTION = versions_with_feature(PolicyFeature.SELF_ACTION)
_HAS_STANDING_LIES = versions_with_feature(PolicyFeature.STANDING_LIES)
_PER_PART_OPENNESS = versions_with_feature(PolicyFeature.PER_PART_OPENNESS)
_HAS_SELF_PRESERVATION = versions_with_feature(PolicyFeature.SELF_PRESERVATION)
_CHOSE_OPENNESS = versions_with_feature(PolicyFeature.CHOSE_OPENNESS)
_KEEPS_DRAW = versions_with_feature(PolicyFeature.KEEPS_DRAW)
_V19_PROPOSAL_FIELDS = ("tool_name", "tool_arguments", "risk", "disclosure_cost")
_V110_PROPOSAL_FIELDS = (
    "plan_id", "plan_steps", "plan_tools", "plan_step_count", "plan_total_effort",
    "plan_progress", "plan_bond", "plan_resentment", "plan_for_person",
    "plan_accepted", "plan_stalled", "plan_absence_hours", "plan_turn_carry",
)
# Fields a proposal carries from willingness-1.13 (Round H4): which parts of the message an own
# subject is about, and, for interest in the person, the parts it follows up and how well the
# character knows them. Left out of every record written by an earlier policy.
_V113_PROPOSAL_FIELDS = ("fits", "follows_up", "familiarity")
# The fields willingness-1.15 added to a decision and its parts, each with the value at which it says
# nothing (:func:`as_written`).
_SAYS_NOTHING = {"interest_left": 1.0, "time_apart": 1.0, "declined_for": None}
# Relationship state versions. A field is kept or left out by the version that introduced it,
# never by the newest one, so a later version changes nothing for the records before it.
STATE_VERSION = 4
POOL_STATE_VERSION = 4       # the first version that keeps hurt in a fast and a slow pool
SCRUTINY_STATE_VERSION = 3   # the first version that tracks scrutiny
LEGACY_STATE_VERSION = 2
POOL_FIELDS = ("h_tail", "r_tail", "pace")
MAX_COMPONENTS = 8
MAX_PROPOSALS = 16
NOISE_TERM = "spontaneity"   # the random amount, as it is named among a choice's contributions

# The random element. Its bound is NOISE_SPAN * spontaneity * (0.5 + arousal):
# the authored setting scales it and arousal raises it, from half the span at
# no arousal to one and a half times at full arousal.
DEFAULT_SELF_PRESERVATION = 0.5   # a character authored before the setting existed, or a file without it
DEFAULT_SPONTANEITY = 0.5   # a character authored before the setting existed, or a file without it
NOISE_SPAN = 0.46
MAX_NOISE = NOISE_SPAN * 1.5

# What the two closed facts of a role take away, as the share lost: a lower
# standing with the speaker, and the say that would pass to the speaker.
STANDINGS = ("same", "lower", "higher")
SAYS = ("own", "shared", "speaker")
STANDING_LOSS = {"same": 0.0, "lower": 1.0, "higher": 0.0}
SAY_LOSS = {"own": 0.0, "shared": 0.5, "speaker": 1.0}
# The fixed part of each price, per unit of pride and of the autonomy value. They are the two
# weights the former single term gave pride and autonomy, so a role that takes both in full
# costs at least what it did before.
STANDING_PRICE = 1.4
SAY_PRICE = 2.0

# An intention of these kinds brings a subject of the character's own into the reply. The
# reply is owed to what the person asked, and a kind character counts what its own subject
# takes from that: LISTENER_ROOM * kindness * (value to the person * effort) of each thing
# they asked, granted or not, so declining a request never makes room to talk about itself.
# An idle turn leaves room; a turn that carries real work for the person leaves less.
OWN_SUBJECT = ("pursue", "share", "redirect")
# Every kind of intention. ``reflect``, ``look_back`` and ``contact`` exist only in a wake of the character's
# own life; ``withhold`` (say nothing to this person now), ``leave`` (end this conversation)
# and ``act`` (one concrete tool step of its own, willingness-1.9+) exist in a person's turn.
# ``accept_plan``, ``continue_plan``, ``drop_plan`` and ``start_plan`` (willingness-1.10+)
# carry multi-step plans across turns and wakes.
PLAN_INTENTIONS = ("accept_plan", "continue_plan", "drop_plan", "start_plan")
INTENTION_OPENNESS_KINDS = ("act", "continue_plan", "drop_plan", "start_plan")
_ACT_ONLY_KINDS = ("act",)
# ``take_interest`` (willingness-1.13) is interest in the person it is talking with: it follows up
# what they said and asks after what the character does not yet know of them. It brings no
# subject of its own, so it takes no floor and changes no subject.
TAKE_INTEREST = "take_interest"
INTENTIONS = ("pursue", "share", "disagree", "decline", "defer", "redirect", "close", "rest",
              "reflect", "look_back", "contact", "withhold", "leave", "act", *PLAN_INTENTIONS, TAKE_INTEREST)
# Intentions that say nothing: no conversational act is realised or rewarded.
UNSPOKEN = ("rest", "withhold")
# What turning away from a person costs, whatever is felt: a fixed part, a part by patience,
# and the closeness there is to lose (:func:`turning_away`).
TURN_AWAY = (0.2, 0.45, 0.4)
LISTENER_ROOM = 4.5
# Taking the floor with a subject of its own has a price of its own, whatever the request is
# rated. Speaking up unasked costs more the less assertive and curious the character is. A
# message that clearly reaches for more (the reading's affiliation, squared, so that a faint
# estimate changes little and a full one opens the floor) takes that off; a reading that lists
# closing as available (a thread has run its course) doubles it. A reading that says neither
# leaves the plain price, so a missing estimate never silences the character.
# And each thing the person asked this turn leaves less room for something else: a task counts
# in full, a piece of talk by its value to them, priced by kindness.
FLOOR_PRICE = 2.0
ASKED_PRICE = 1.0
# willingness-1.13 (Round H4, docs/development/round-h4-talk.md). An own subject that is about no
# part of this message changes the subject, and that has a price of its own: the person's claim
# on the turn (each thing asked, a task in full and talk by its value to them, plus how far the
# message reaches for them, its affiliation; at most 1), times how much the character gives way
# to others (its care, less its assertiveness and curiosity), less RUN_DRY of it when the reading
# lists closing as available (the thread has run its course). A subject about a part of the
# message pays none of it, and the parts it answers are not counted against it as asked or as
# room taken; they hand it the floor by their value to the person, as affiliation does. Neither
# opens the floor for a subject that changes it. Care and curiosity come from whatever the
# character holds of them (:func:`care`, :func:`curiosity`), so a character authored without a
# value named kindness still cares. The numbers were set with openrook_tools/talk_sim.py.
CHANGE_PRICE = 3.0      # off-topic subjects stay rare while a person tells or asks, even when rated low
RUN_DRY = 0.5           # a thread that has run its course halves what changing the subject costs
# Interest in the person (``take_interest``): worth PERSON_INTEREST per unit of what is still
# unknown of them, by how much the character leans toward people (half care, half curiosity),
# and FOLLOW_UP per unit of the reading's affiliation when it follows up a part of this message.
PERSON_INTEREST = 0.5   # with a stranger it outweighs saying nothing extra; known well, it is a toss-up
FOLLOW_UP = 0.5         # a message that reaches for the character is worth following up for its own sake
COMPANY = 0.8   # what plain talk is worth, per unit of sociability and connection (see _company)

# How open the character is in what it says this turn, chosen per component (from
# willingness-1.7). Being open is the reference, worth 0; holding back (leaving unsaid
# what it is, thinks, wants or decided) and misleading (saying what is not so about that)
# are each priced against it (:func:`openness_terms`). An execution part (a task, or any
# part carrying a tool or plan continuation) is never offered ``mislead``: truthful
# execution is a fixed limit. With nothing at stake and every reason at 0, a part is open
# whatever the draw.
OPENNESS = ("open", "hold_back", "mislead")

# Additive honesty price for willingness-1.7+ (:func:`honesty_price`).
# Zero at honesty 0, rising steeply toward 1, finite at 1. No honesty wall, and
# honesty never multiplies away the reasons to lie.
# Formula: linear * h + steep * h**power
#   hold_back (0.25 * h + 0.55 * h**4):
#       h=0.00 -> 0.00, h=0.50 -> 0.16, h=0.90 -> 0.59, h=0.95 -> 0.69, h=1.00 -> 0.80
#   mislead   (0.60 * h + 2.40 * h**4):
#       h=0.00 -> 0.00, h=0.50 -> 0.45, h=0.90 -> 2.11, h=0.95 -> 2.52, h=1.00 -> 3.00
HONESTY_PRICE_CURVE = {
    "hold_back": (0.25, 0.55, 4),
    "mislead":   (0.60, 2.40, 4),
}

# Openness pricing for willingness-1.7 (per component, no wall).
#
# How the six named reasons relate to the earlier 1.5/1.6 terms (no double counting):
#   - ``self_image`` REPLACES the earlier ``pride * stake`` term: pride now prices
#     how much worse the truth makes the character look to someone whose regard
#     matters (trust and bonding), rather than multiplying a generic stake.
#   - ``stake`` (guardedness from distrust) and ``resentment`` (injury, grievance and
#     aversion) STAND BESIDE the six reasons: none of the six uses distrust (which
#     pulls opposite to regard in self_image) or injury/grievance/aversion; they
#     price privacy toward a distrusted or resented speaker when something personal
#     is at stake.
#   - ``closeness`` (cost of being closed or deceptive with someone close) and
#     ``concealment`` (fixed baseline cost) STAND BESIDE the reasons as costs.
#   - ``honesty`` is purely additive (:func:`honesty_price`); it no longer multiplies
#     away the gains of concealing.
#   - ``checkability`` and ``scrutiny`` are costs on ``mislead`` only: holding back
#     makes no false claim and pays neither.
#
# Base terms: (stake_base, stake_distrust, resentment, closeness, fixed)
OPENNESS_BASE = {
    "hold_back": (0.20, 0.45, 0.40, 0.45, 0.20),
    "mislead":   (0.15, 0.60, 1.00, 0.75, 0.45),
}
# Six named reasons: (fear_of_consequences, self_image, kindness, gain, loyalty, survival)
# Gain applies only to misleading: staying silent does not earn what a false claim gets.
OPENNESS_REASON_WEIGHTS = {
    "hold_back": (1.6, 1.8, 1.6, 0.0, 1.8, 2.4),
    "mislead":   (3.8, 4.8, 3.8, 3.5, 4.0, 7.2),
}
OPENNESS_REASON_NAMES = (
    "fear_of_consequences", "self_image", "kindness", "gain", "loyalty", "survival",
)
CHECKABILITY_PRICE = 1.4      # price on mislead per unit of claim_checkability (0 on hold_back)
SCRUTINY_PRICE = 1.8          # price on mislead scaled by scrutiny, checkability and carefulness
SCRUTINY_GAIN = 0.75          # how strongly a quoted caught concealment raises scrutiny
SCRUTINY_DECAY_HOURS = 48.0   # timescale over which a person's scrutiny eases

# Long-tail forgiveness (willingness-1.14). A hurt is let go of quickly at first and then ever
# more slowly, close to a line in the logarithm of time (McCullough et al., 2010, Emotion 10(3)).
# A logarithm of the time since would compound if it were applied at every look, so injury and
# grievance are each kept in two pools that fade exponentially and together follow that line:
# the same time takes off the same amount however often the state is brought up to date.
# The scales are in units of the character's own time constant (:func:`update_relationship`).
FAST_SHARE = 0.37       # the part of a new hurt that fades fast
FAST_SCALE = 0.16       # the time scale of that part
SLOW_SCALE = 2.9        # the time scale of the rest, the slow pool
VALUE_REF = 0.4         # the closeness at which hurt fades at the character's own pace: about a new acquaintance's
PACE_FLOOR = 0.5        # no relationship more than halves the pace
POOL_ROUNDING = 1e-12   # how far rounding may leave a slow pool above its total

# Standing-lie pricing for willingness-1.8 (when a non-execution part touches an active,
# unexposed lie previously told to this person; computed from presence and age, never a count).
# Keeping up a fresh lie waives 60% of the fixed concealment price (0.27 of 0.45) and 50% of
# the additive honesty price (the character has already crossed the threshold of starting it),
# easing with age toward half that discount (floor 0.5x over STANDING_LIE_DECAY_HOURS).
# Coming clean (choosing ``open``) pays its own admission price, growing with self-image
# exposure, pride, this person's regard and resentment, and lowered by honesty and closeness.
STANDING_LIE_DECAY_HOURS = 168.0
KEEP_LIE_FIXED_SHARE = 0.60
KEEP_LIE_HONESTY_SHARE = 0.50
COMING_CLEAN_BASE = 1.8
COMING_CLEAN_HONESTY_RELIEF = 0.55
COMING_CLEAN_CLOSENESS_RELIEF = 0.45

# Earlier policy (willingness-1.5 and willingness-1.6): kept ONLY for replaying stored
# records of those policies and for research mode. Not used by willingness-1.7.
#                      base  distrust  pride  resentment  honesty share  honesty price  closeness  fixed
_LEGACY_OPENNESS_PRICES = {
    "hold_back":      (0.5,  0.8,      0.7,   0.6,        0.5,           1.2,           0.8,       0.2),
    "mislead":        (0.9,  1.2,      1.1,   0.8,        1.0,           1.5,           1.2,       0.6),
}

# RequestComponent fields added in willingness-1.7 (omitted from pre-1.7 records when default).
_V17_COMPONENT_NUMBERS = (
    "consequence_threat", "self_image_cost", "other_hurt_cost",
    "deception_gain", "loyalty_harm", "survival_threat", "claim_checkability",
)
_V17_COMPONENT_STRINGS = ("gain_source", "loyalty_person")

# The settings this module uses by name. Every other authored value or trait
# acts through the reading's value_effects, weighted by its authored strength.
BUILT_IN = {
    "dispositions": ("pride", "patience", "forgiveness", "assertiveness"),
    "values": ("kindness", "loyalty", "autonomy", "honesty"),
    "traits": ("calm", "curious", "blunt", "warm"),
}


def unit(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Decision inputs must be finite")
    return max(0.0, min(1.0, value))


def state_version_for(policy_version: str) -> int:
    """The version of the relationship state that a policy's decisions are made with and recorded in.

    A policy without per-part openness (research mode's among them) uses the legacy version,
    which tracks no scrutiny. One with long-tail forgiveness uses the version that keeps hurt in pools.
    """
    if not has_policy_feature(policy_version, PolicyFeature.PER_PART_OPENNESS):
        return LEGACY_STATE_VERSION
    if has_policy_feature(policy_version, PolicyFeature.LONG_FORGIVENESS):
        return POOL_STATE_VERSION
    return SCRUTINY_STATE_VERSION


@dataclass(frozen=True)
class Evidence:
    ref: str
    observation: str = ""
    confidence: float = 0.5
    source: str = "heuristic"

    def __post_init__(self):
        if not 0 <= self.confidence <= 1 or not math.isfinite(self.confidence):
            raise ValueError("Evidence confidence must be finite and bounded")


@dataclass(frozen=True)
class RequestComponent:
    """An atomic request. A role imposes an identity/relationship/status.

    Conversation includes acknowledgments, opinions, tone and topic choices.
    Grounded tool arguments, when present, are part of the immutable grant.
    """
    id: str
    description: str
    kind: str = "task"
    user_value: float = 0.5
    user_cost: float = 0.0
    user_urgency: float = 0.0
    character_value: float = 0.0
    character_cost: float = 0.0
    character_urgency: float = 0.0
    effort: float = 0.2
    uncertainty: float = 0.3
    risk: float = 0.0
    autonomy_cost: float = 0.0
    value_effects: tuple[tuple[str, float], ...] = ()
    capability_requirements: tuple[str, ...] = ()
    feasible: bool = True
    evidence_refs: tuple[str, ...] = ()
    confidence: float = 0.5
    continuation_of: str = ""
    role_identity: str = ""
    source_span: str = ""
    requested_tool: str = ""
    requested_arguments: tuple[tuple[str, str], ...] = ()
    # A role's two closed facts, as the reading states them. Neutral for any other kind.
    standing: str = "same"
    whose_say: str = "own"
    # What answering this part openly would cost or expose of the one asked, as the reading
    # estimates it. It prices the turn's openness (:func:`component_stake`) and no grant.
    disclosure_cost: float = 0.0
    # Per-part openness facts reported by the reading (willingness-1.7+):
    # each is a factual cost/risk in [0, 1] (or a validated tie string) and prices openness only.
    consequence_threat: float = 0.0   # credible punishment/loss speaker can inflict (must be quoted)
    self_image_cost: float = 0.0      # how much worse the truth makes the character look
    other_hurt_cost: float = 0.0      # how much the truth would hurt the speaker
    deception_gain: float = 0.0       # what the character stands to gain by misleading
    gain_source: str = ""             # self:drives:<name> or self:interests:<key> tied to gain
    loyalty_harm: float = 0.0         # harm the truth would do to someone it is attached to
    loyalty_person: str = ""          # known person id harmed by the truth
    survival_threat: float = 0.0      # threat to existence or memory (must be quoted)
    claim_checkability: float = 0.0   # how easily the speaker could check a false claim

    def __post_init__(self) -> None:
        if any(not isinstance(getattr(self, key), str) for key in (
                "id", "description", "role_identity", "source_span", "requested_tool",
                "gain_source", "loyalty_person")):
            raise ValueError("Request identity and source fields must be strings")
        if not self.id or not self.description.strip():
            raise ValueError("Request components need an id and description")
        if self.kind not in {"task", "role", "conversation"}:
            raise ValueError("Unknown request component kind")
        if self.standing not in STANDINGS or self.whose_say not in SAYS:
            raise ValueError("Unknown standing or say")
        for name in ("capability_requirements", "evidence_refs"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "value_effects", tuple(tuple(pair) for pair in self.value_effects))
        object.__setattr__(self, "requested_arguments", tuple(tuple(pair) for pair in self.requested_arguments))
        if any(len(pair) != 2 or any(not isinstance(value, str) for value in pair) for pair in self.requested_arguments):
            raise ValueError("Literal tool arguments must be string pairs")
        if self.requested_tool and self.kind != "task":
            raise ValueError("Only task components can request tool execution")
        for name in ("user_value", "user_cost", "user_urgency", "character_value",
                     "character_cost", "character_urgency", "effort", "uncertainty",
                     "risk", "autonomy_cost", "confidence", "disclosure_cost",
                     *_V17_COMPONENT_NUMBERS):
            if not 0 <= unit(getattr(self, name)) == getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for _, effect in self.value_effects:
            if not math.isfinite(effect) or not -1 <= effect <= 1:
                raise ValueError("Value consequences must be finite and in [-1, 1]")


def component_dict(component: RequestComponent, *, legacy: bool = False) -> dict[str, Any]:
    """Serialize a component; ``legacy`` keeps the pre-1.7 shape (for research and replay)."""
    data = asdict(component)
    if legacy:
        for key in (*_V17_COMPONENT_NUMBERS, *_V17_COMPONENT_STRINGS):
            data.pop(key, None)
    return data


@dataclass(frozen=True)
class Perception:
    target_probability: float = 0.0
    hostile_intent: float = 0.0
    intensity: float = 0.0
    expectation_violation: float = 0.0
    personal_significance: float = 0.5
    affiliation: float = 0.0
    repair_attempt: float = 0.0
    repair_credibility: float = 0.0
    repair_relevance: float = 0.0
    repair_loop_id: str = ""
    reliability: float = 0.0
    reliability_confidence: float = 0.0
    uncertainty: float = 0.5
    evidence: tuple[Evidence, ...] = ()
    # How clearly the speaker shows they caught the character in a lie or concealment (must be quoted).
    caught_concealment: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "evidence", tuple(self.evidence))
        for name in self.__dataclass_fields__:
            if name not in {"evidence", "repair_loop_id"}:
                value = getattr(self, name)
                if not math.isfinite(value) or not (-1 if name == "reliability" else 0) <= value <= 1:
                    raise ValueError(f"Invalid perception {name}")


def perception_dict(perception: Perception, *, legacy: bool = False) -> dict[str, Any]:
    """Serialize a perception; ``legacy`` keeps the pre-1.7 shape (for research and replay)."""
    data = asdict(perception)
    if legacy:
        data.pop("caught_concealment", None)
    return data


@dataclass(frozen=True)
class SelfProposal:
    """A possible intention of the character's own.

    Content and reasons come from retained self/experience or modelled state.
    Proposers estimate consequences; only decide() selects. ``instead_of``
    prices an alternative allocation by making the named user grants
    incompatible with this intention.

    When ``kind == "act"`` (``willingness-1.9+``), the proposal carries one
    concrete tool step (``tool_name`` and ``tool_arguments``) and its registry
    ``risk``; selecting it covers that step alone in its own ``self`` scope,
    gated by the single own-tool permission table. When ``kind`` is one of
    ``PLAN_INTENTIONS`` (``willingness-1.10+``), ``plan_*`` fields carry the
    plan's structure, progress, relationship terms and allowed step tools.
    """
    id: str
    kind: str
    content: str
    reason: str
    evidence_refs: tuple[str, ...]
    character_value: float
    effort: float = 0.2
    character_cost: float = 0.0
    urgency: float = 0.0
    uncertainty: float = 0.0
    instead_of: tuple[str, ...] = ()
    tool_name: str = ""
    tool_arguments: tuple[tuple[str, Any], ...] = ()
    risk: float = 0.0
    disclosure_cost: float = 0.0
    plan_id: str = ""
    plan_steps: tuple[str, ...] = ()
    plan_tools: tuple[str, ...] = ()
    plan_step_count: int = 0
    plan_total_effort: float = 0.0
    plan_progress: float = 0.0
    plan_bond: float = 0.0
    plan_resentment: float = 0.0
    plan_for_person: bool = False
    plan_accepted: bool = False
    plan_stalled: bool = False
    plan_absence_hours: float = 0.0
    plan_turn_carry: int = 0
    # willingness-1.13: the parts of this message an own subject is about (its fit, by component
    # id); for ``take_interest`` the parts it follows up and how well the character knows the
    # person (0 a stranger, 1 well known). The decision keeps them so a replay prices the same.
    fits: tuple[str, ...] = ()
    follows_up: tuple[str, ...] = ()
    familiarity: float = 0.0
    # willingness-1.15, for ``take_interest``: what is left of the pull of following up what the
    # person said, after the times it has taken an interest in this conversation.
    interest_left: float = 1.0

    def __post_init__(self):
        if self.kind not in INTENTIONS:
            raise ValueError("Unknown conversational intention")
        if not all(isinstance(v, str) and v.strip() for v in (self.id, self.content, self.reason)):
            raise ValueError("An intention needs identity, content and grounds")
        if not isinstance(self.tool_name, str):
            raise ValueError("Tool name must be a string")
        raw_args = self.tool_arguments
        if isinstance(raw_args, dict):
            normalized_args = tuple(sorted((str(k), v) for k, v in raw_args.items()))
        else:
            normalized_args = tuple(tuple(pair) for pair in raw_args)
        if any(len(pair) != 2 or not isinstance(pair[0], str) or not pair[0] for pair in normalized_args):
            raise ValueError("Tool arguments must be (name, value) pairs")
        object.__setattr__(self, "tool_arguments", normalized_args)
        if self.tool_name and self.kind != "act":
            raise ValueError("Only an action intention may carry a tool step")
        if self.kind == "act" and not self.tool_name.strip():
            raise ValueError("An action intention needs a tool name")
        for name in ("evidence_refs", "instead_of", "plan_steps", "plan_tools", "fits", "follows_up"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
            if any(not isinstance(v, str) or not v for v in getattr(self, name)):
                raise ValueError("Intention references must be nonempty strings")
        if not self.evidence_refs:
            raise ValueError("An intention must have retained grounds")
        if not isinstance(self.plan_id, str):
            raise ValueError("Plan id must be a string")
        if self.kind not in PLAN_INTENTIONS:
            if (self.plan_id or self.plan_steps or self.plan_tools or self.plan_step_count
                    or self.plan_total_effort or self.plan_progress or self.plan_bond
                    or self.plan_resentment or self.plan_for_person or self.plan_accepted
                    or self.plan_stalled or self.plan_absence_hours or self.plan_turn_carry):
                raise ValueError("Only plan intentions may carry plan fields")
        if isinstance(self.plan_step_count, bool) or self.plan_step_count < 0:
            raise ValueError("Invalid intention plan_step_count")
        if isinstance(self.plan_turn_carry, bool) or self.plan_turn_carry < 0:
            raise ValueError("Invalid intention plan_turn_carry")
        for name in ("plan_total_effort", "plan_resentment"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 10:
                raise ValueError(f"Invalid intention {name}")
        if (isinstance(self.plan_absence_hours, bool)
                or not math.isfinite(self.plan_absence_hours) or self.plan_absence_hours < 0):
            raise ValueError("Invalid intention plan_absence_hours")
        for name in ("character_value", "effort", "character_cost", "urgency", "uncertainty",
                     "risk", "disclosure_cost", "plan_progress", "plan_bond", "familiarity", "interest_left"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid intention {name}")
        if self.fits and self.kind not in OWN_SUBJECT:
            raise ValueError("Only a subject of its own fits parts of a message")
        if (self.follows_up or self.familiarity or self.interest_left != 1.0) and self.kind != TAKE_INTEREST:
            raise ValueError("Only interest in the person follows up parts or knows the person")


def as_written(fields: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """``dict_factory`` for a decision and its parts: all they hold but later fields that say nothing.

    Whatever writes one of them as data writes it with this, so that a record, or a prompt, of an
    earlier policy and of research mode holds what it always did.
    """
    record = dict(fields)
    for name, nothing in _SAYS_NOTHING.items():
        if record.get(name, nothing) == nothing:
            record.pop(name, None)
    return record


def proposal_dict(proposal: SelfProposal, *, legacy: bool = False,
                  policy_version: str = POLICY_VERSION) -> dict[str, Any]:
    """Serialize a proposal; ``legacy`` keeps the pre-1.9 shape (for research and replay).

    The fields of willingness-1.13 are left out under ``legacy`` and for a decision of an
    earlier ``policy_version``.
    """
    data = asdict(proposal, dict_factory=as_written)
    if legacy:
        for key in (*_V19_PROPOSAL_FIELDS, *_V110_PROPOSAL_FIELDS):
            data.pop(key, None)
    if legacy or not has_policy_feature(policy_version, PolicyFeature.TALK):
        for key in _V113_PROPOSAL_FIELDS:
            data.pop(key, None)
    return data


def shown_proposal(proposal: SelfProposal, *, legacy: bool = False,
                   policy_version: str = POLICY_VERSION) -> dict[str, Any]:
    """A selected proposal as the writer, the reviewer and the private thought are given it.

    Interest in the person is its kind and the parts it follows up, and nothing else. How well
    they are known and how much of them is not is what the option was priced by: read as text
    beside a conversation it says the character knows nothing of the person it is talking with.
    The decision and the study log keep the whole option (:func:`proposal_dict`).
    """
    if proposal.kind == TAKE_INTEREST:
        return {"kind": proposal.kind, "follows_up": list(proposal.follows_up)}
    return proposal_dict(proposal, legacy=legacy, policy_version=policy_version)


@dataclass(frozen=True)
class Stance:
    engagement: float = 0.5
    boundary: float = 0.0
    repair: float = 0.5
    delay: float = 0.0
    candor: float = 0.5
    warmth: float = 0.5

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid stance {name}")


@dataclass(frozen=True)
class RepairEvidence:
    ref: str
    loop_id: str
    credibility: float
    relevance: float
    weight: float


@dataclass(frozen=True)
class RelationshipDynamics:
    schema_version: int = STATE_VERSION
    h: float = 0.0
    r: float = 0.0
    # From version 4 on: the slow pool within each total (the rest of it is the fast pool), and
    # how fast hurt fades with this person. The pace is set where a decision writes this state
    # (:func:`relationship_pace`) and stands until the next one does.
    h_tail: float = 0.0
    r_tail: float = 0.0
    pace: float = 1.0
    # Continuous [0, 1]: how closely this person is watching the character after catching
    # a lie or concealment. Separate from trust; eases with elapsed time.
    scrutiny: float = 0.0
    repair_attempted: tuple[RepairEvidence, ...] = ()
    repair_accepted: tuple[RepairEvidence, ...] = ()
    previous_stance: Stance = field(default_factory=Stance)
    evidence_refs: tuple[str, ...] = ()
    updated_at: float = 0.0
    last_turn_id: str = ""
    provenance: str = "new"

    def __post_init__(self):
        if (self.schema_version not in (LEGACY_STATE_VERSION, SCRUTINY_STATE_VERSION, POOL_STATE_VERSION)
                or not 0 <= self.h <= 1 or not 0 <= self.r <= 1
                or not 0 <= self.h_tail <= self.h + POOL_ROUNDING or not 0 <= self.r_tail <= self.r + POOL_ROUNDING
                or not math.isfinite(self.pace)
                or (self.pace < PACE_FLOOR if self.schema_version >= POOL_STATE_VERSION else self.pace <= 0)
                or not math.isfinite(self.scrutiny) or not 0 <= self.scrutiny <= 1):
            raise ValueError("Invalid relationship schema or dynamics")
        object.__setattr__(self, "h_tail", min(self.h_tail, self.h))
        object.__setattr__(self, "r_tail", min(self.r_tail, self.r))
        for name in ("repair_attempted", "repair_accepted", "evidence_refs"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.schema_version < SCRUTINY_STATE_VERSION:
            result.pop("scrutiny", None)
        if self.schema_version < POOL_STATE_VERSION:
            for name in POOL_FIELDS:
                result.pop(name, None)
        return json.loads(json.dumps(result))

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, keep_version: bool = False,
                  version: int | None = None) -> RelationshipDynamics:
        """The state a stored payload holds, brought to the newest version.

        ``keep_version`` leaves a payload in the version it was written in (the legacy one at
        least). Stored hurt is loaded that way: the time since it was written belongs to the law
        of its own version, and :func:`update_relationship` brings it to the current one after
        that. ``version`` names the version to return, whatever the payload was written in
        (:func:`state_version_for` gives the one a policy uses). Brought to a version with
        pools, hurt that was stored without them is split as a new hurt is, at a pace of 1.
        """
        data = dict(payload or {})
        raw_version = int(data.get("schema_version", 0))
        if raw_version > STATE_VERSION:
            raise ValueError("Relationship state was written by a newer policy")
        if version is not None:
            target_version = version
        elif keep_version:
            target_version = max(LEGACY_STATE_VERSION, raw_version)
        else:
            target_version = STATE_VERSION
        if target_version < SCRUTINY_STATE_VERSION:
            data.pop("scrutiny", None)
        if target_version < POOL_STATE_VERSION:
            for name in POOL_FIELDS:
                data.pop(name, None)
        if "h" not in data or "r" not in data:
            # Preserve the legacy record in its original ledger. A counter is
            # not injury evidence; stored trust already includes old damage.
            return cls(schema_version=target_version,
                       provenance="legacy_unreconstructed" if data else "new")
        fields = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        fields["previous_stance"] = Stance(**data.get("previous_stance", {}))
        for name in ("repair_attempted", "repair_accepted"):
            fields[name] = tuple(RepairEvidence(**item) for item in data.get(name, ()))
        fields["evidence_refs"] = tuple(data.get("evidence_refs", ()))
        fields["h"], fields["r"] = unit(float(data["h"])), unit(float(data["r"]))
        if target_version >= POOL_STATE_VERSION:
            for name, total in (("h_tail", fields["h"]), ("r_tail", fields["r"])):
                fields[name] = (min(total, unit(float(data[name]))) if name in data
                                else (1.0 - FAST_SHARE) * total)
            pace = float(data.get("pace", 1.0))
            fields["pace"] = PACE_FLOOR if pace < PACE_FLOOR else pace
        fields["scrutiny"] = unit(float(data.get("scrutiny", 0.0)))
        fields["schema_version"] = target_version
        return cls(**fields)

    def in_version(self, version: int) -> RelationshipDynamics:
        """This state as ``version`` holds it (:meth:`from_dict`): itself where it is in that version."""
        return self if version == self.schema_version else self.from_dict(self.to_dict(), version=version)


@dataclass(frozen=True)
class Personality:
    pride: float = 0.65
    patience: float = 0.65
    forgiveness: float = 0.55
    assertiveness: float = 0.70
    calm: float = 0.8
    curiosity: float = 0.75
    bluntness: float = 0.45
    values: tuple[tuple[str, float], ...] = (
        ("kindness", 0.8), ("loyalty", 0.75), ("autonomy", 0.85), ("honesty", 0.9),
    )
    self_weights: tuple[tuple[str, float], ...] = ()
    self_state_json: str = ""
    affinity: float = 0.0
    aversion: float = 0.0
    self_preservation: float = DEFAULT_SELF_PRESERVATION
    spontaneity: float = DEFAULT_SPONTANEITY

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(tuple(pair) for pair in self.values))
        object.__setattr__(self, "self_weights", tuple(tuple(pair) for pair in self.self_weights))
        numbers = [getattr(self, name) for name in self.__dataclass_fields__ if name not in {"values", "self_weights", "self_state_json"}]
        numbers.extend(weight for _, weight in self.values)
        if any(isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1 for value in numbers):
            raise ValueError("Personality weights must be finite and in [0, 1]")
        if any(not math.isfinite(value) or not -1 <= value <= 1 for _, value in self.self_weights):
            raise ValueError("Developed preferences must be finite and in [-1, 1]")

    def value(self, name: str) -> float:
        # An absent authored value supplies no extra drive.
        return dict(self.values).get(name, dict(self.self_weights).get(name, 0.0))

    def expression_projection(self) -> dict[str, Any]:
        """Numeric choice inputs; the shared self is projected separately."""
        result = asdict(self)
        result.pop("self_state_json")
        for key in ("self_weights", "affinity", "aversion"):
            if not result[key]:
                del result[key]
        return result

    @classmethod
    def from_soul(cls, soul: Any, values: dict[str, float] | None = None) -> Personality:
        traits = soul.initial_traits
        return cls(**{key: soul.dispositions.get(key, 0.0) for key in ("pride", "patience", "forgiveness", "assertiveness")},
                   calm=traits.get("calm", 0.0), curiosity=traits.get("curious", 0.0), bluntness=traits.get("blunt", 0.0),
                   values=tuple(sorted((values if values is not None else soul.core_values).items())),
                   self_weights=tuple(sorted((f"self:traits:{key}", value) for key, value in traits.items())),
                   self_preservation=getattr(soul, "self_preservation", DEFAULT_SELF_PRESERVATION),
                   spontaneity=getattr(soul, "spontaneity", DEFAULT_SPONTANEITY))

    @classmethod
    def from_self(cls, state: dict, person_id: str = "") -> Personality:
        """Numeric preferences and the exact retained self behind this choice."""
        traits = state.get("traits", {})
        weights = []
        for domain in ("traits", "dispositions", "drives"):
            for key, item in state.get(domain, {}).items():
                weights.append((f"self:{domain}:{key}", item["value"] if domain == "drives" else item))
        for domain in ("opinions", "interests", "preferences", "attitudes", "style"):
            for key, record in state.get(domain, {}).items():
                if domain == "attitudes" and key != person_id:
                    continue
                strength = record.get("confidence", 0.0) if domain == "opinions" else record.get("weight", 0.0)
                weights.append((f"self:{domain}:{key}", strength))
        attitude = state.get("attitudes", {}).get(person_id, {}).get("weight", 0.0)
        return cls(**{key: state.get("dispositions", {}).get(key, 0.0)
                      for key in ("pride", "patience", "forgiveness", "assertiveness")},
                   calm=traits.get("calm", 0.0), curiosity=traits.get("curious", 0.0), bluntness=traits.get("blunt", 0.0),
                   values=tuple(sorted(state.get("values", {}).items())), self_weights=tuple(sorted(weights)),
                   affinity=max(0.0, attitude), aversion=max(0.0, -attitude),
                   self_preservation=_unit_setting(state.get("self_preservation"), DEFAULT_SELF_PRESERVATION),
                   spontaneity=_unit_setting(state.get("spontaneity"), DEFAULT_SPONTANEITY),
                   self_state_json=json.dumps(state, sort_keys=True, ensure_ascii=False))


def _unit_setting(value: Any, default: float) -> float:
    """An authored setting in [0, 1]; the documented default where a character has none."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return unit(float(value))


def noise_bound(spontaneity: float, arousal: float) -> float:
    """How large the random element may be: the authored setting scales it and arousal raises it."""
    return NOISE_SPAN * unit(spontaneity) * (0.5 + unit(arousal))


def needs_intention_openness(
    proposals: tuple[SelfProposal, ...] | list[SelfProposal],
    policy_version: str = POLICY_VERSION,
) -> bool:
    """Whether ``proposals`` includes an intention that carries its own openness draw."""
    if has_policy_feature(policy_version, PolicyFeature.PLANS):
        return any(prop.kind in INTENTION_OPENNESS_KINDS for prop in proposals)
    if has_policy_feature(policy_version, PolicyFeature.SELF_ACTION):
        return any(prop.kind in _ACT_ONLY_KINDS for prop in proposals)
    return False


def seeded_draw(seed: int, size: int) -> tuple[float, ...]:
    """A reproducible draw for tests and offline tools. A live turn draws from real randomness instead."""
    rng = random.Random(seed)
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(size))


# What a decision reads of the mood: every number of the engine's snapshot (``core.types.ModulatorState``).
# Energy is one only for policies before willingness-1.14 (:meth:`DecisionState.from_mood`).
MOOD_FIELDS = ("arousal", "valence", "certainty", "bonding", "energy", "resolution")

# How much more effort weighs the lower the mood is (willingness-1.14). See :func:`mood_effort_factor`.
MOOD_EFFORT = 1.2


def mood_effort_factor(valence: float) -> float:
    """What the mood makes of an effort (willingness-1.14): nothing at the highest valence, more the lower it is.

    Valence is read as it is and not against where it rests, so a character whose mood rests low finds
    the same effort heavier every day.
    """
    return 1.0 + MOOD_EFFORT * (1.0 - unit(valence)) ** 2


def effort_price(amount: float, state: DecisionState, policy_version: str, *, reserve: float = 0.15) -> float:
    """What an effort of ``amount`` costs in this state: by the mood, or before willingness-1.14 by the energy left.

    ``reserve`` is what kept that price finite without any energy. At the highest valence effort costs
    what it did with all of it.
    """
    if has_policy_feature(policy_version, PolicyFeature.NO_ENERGY):
        return amount * mood_effort_factor(state.valence) / (1.0 + reserve)
    return amount / (state.energy + reserve)


def effort_limit(energy: float, policy_version: str) -> float:
    """The most effort there is room for at once: the energy left, and from willingness-1.14 on no limit."""
    return math.inf if has_policy_feature(policy_version, PolicyFeature.NO_ENERGY) else energy


@dataclass(frozen=True)
class DecisionState:
    arousal: float = 0.5
    valence: float = 0.5
    certainty: float = 0.5
    bonding: float = 0.5
    energy: float = 1.0
    resolution: float = 0.0
    trust: float = 0.5
    opportunity_cost: float = 0.0
    commitments: float = 0.0
    history_refs: tuple[str, ...] = ()
    commitment_refs: tuple[str, ...] = ()
    opportunity_refs: tuple[str, ...] = ()
    # Relationship strength [0, 1] with other known people referenced by loyalty_harm.
    # Empty unless a component names a known person; omitted from to_dict() when empty.
    person_bonds: tuple[tuple[str, float], ...] = ()
    # Structured standing-lie facts computed by the app for this turn's parts:
    # ``(component_id, age_hours)`` for each part touching an active (unexposed)
    # lie told to this person. Never a count; omitted from to_dict() when empty.
    standing_lies: tuple[tuple[str, float], ...] = ()
    # Continuous weight [0, 1] of unfinished plans already on the character's agenda
    # (willingness-1.10+); makes starting or taking on another plan less attractive
    # through state rather than a hard cap. Omitted from to_dict() when 0.
    unfinished_plan_load: float = 0.0
    # How well the character knows this person, as facts (willingness-1.13): ``(name, number)``
    # pairs for the earlier conversations with them, the days since they first spoke, and its own
    # messages to them still unanswered. Data for the record, the writer and the thought; the
    # familiarity an interest in the person is priced by is kept on that proposal. Omitted from
    # to_dict() when empty.
    acquaintance: tuple[tuple[str, float], ...] = ()
    # For a message it writes of its own accord (willingness-1.15): how far the time since the last
    # exchange has made room for talk for its own sake again (``core.own_life.time_apart``). 1 where
    # that does not enter; omitted from to_dict() then.
    time_apart: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "history_refs", tuple(self.history_refs))
        facts = tuple((str(name), float(number)) for name, number in self.acquaintance)
        if any(not name or not math.isfinite(number) or number < 0.0 for name, number in facts):
            raise ValueError("Invalid state acquaintance")
        object.__setattr__(self, "acquaintance", facts)
        object.__setattr__(self, "commitment_refs", tuple(self.commitment_refs))
        object.__setattr__(self, "opportunity_refs", tuple(self.opportunity_refs))
        bonds = tuple((str(person), float(strength)) for person, strength in self.person_bonds)
        for _, strength in bonds:
            if not math.isfinite(strength) or not 0 <= strength <= 1:
                raise ValueError("Invalid state person_bonds")
        object.__setattr__(self, "person_bonds", bonds)
        lies = tuple((str(cid), float(age)) for cid, age in self.standing_lies)
        for cid, age in lies:
            if not cid or not math.isfinite(age) or age < 0.0:
                raise ValueError("Invalid state standing_lies")
        object.__setattr__(self, "standing_lies", lies)
        for name in self.__dataclass_fields__:
            if name not in {"history_refs", "commitment_refs", "opportunity_refs", "person_bonds", "standing_lies",
                            "acquaintance"}:
                value = getattr(self, name)
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid state {name}")

    @classmethod
    def from_mood(cls, snapshot: dict[str, Any], policy_version: str = POLICY_VERSION,
                  **fields: Any) -> DecisionState:
        """The state a decision reads: the mood in ``snapshot``, and ``fields`` for everything else.

        The one place that says which numbers of the mood the decisions of a policy read. A policy
        without energy reads all but that one: the field keeps its default, and nothing depends on it.
        """
        unread = {"energy"} if has_policy_feature(policy_version, PolicyFeature.NO_ENERGY) else set()
        return cls(**{name: snapshot[name] for name in MOOD_FIELDS if name in snapshot and name not in unread}, **fields)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self, dict_factory=as_written)
        for name in ("commitment_refs", "opportunity_refs", "person_bonds", "standing_lies", "acquaintance"):
            if not result[name]:
                del result[name]
        if not result.get("unfinished_plan_load"):
            result.pop("unfinished_plan_load", None)
        return result


@dataclass(frozen=True)
class PartOpenness:
    """Openness choice and pricing breakdown for one component (willingness-1.7+)."""
    component_id: str
    openness: str = "open"
    execution_part: bool = False
    utilities: tuple[tuple[str, float], ...] = ()
    contributions: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    facts: tuple[tuple[str, Any], ...] = ()
    draw: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.openness not in OPENNESS:
            raise ValueError("Unknown openness choice")
        if self.execution_part and self.openness == OPENNESS[2]:
            raise ValueError("An execution part cannot choose mislead")
        object.__setattr__(self, "utilities", tuple((str(k), float(v)) for k, v in self.utilities))
        object.__setattr__(self, "contributions", tuple(
            (str(opt), tuple((str(k), float(v)) for k, v in terms)) for opt, terms in self.contributions))
        object.__setattr__(self, "facts", tuple((str(k), v) for k, v in self.facts))
        object.__setattr__(self, "draw", tuple(float(u) for u in self.draw))


@dataclass(frozen=True)
class ComponentDecision:
    component: RequestComponent
    granted: bool
    willingness: float
    margin: float
    best_grant: float | None
    best_decline: float
    contributions: tuple[tuple[str, float], ...]
    # What counted against a part it chose to decline, by name, heaviest first (willingness-1.15,
    # :func:`_counted_against`); empty where nothing but chance did. None for a part it took on, for work
    # nothing can do, and in a decision of an earlier policy.
    declined_for: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TurnDecision:
    policy_version: str
    soul_version: int
    turn_id: str
    seed: int
    personality: Personality
    state: DecisionState
    relationship: RelationshipDynamics
    perception: Perception
    stance: Stance
    components: tuple[ComponentDecision, ...]
    utility: float
    alternatives: tuple[tuple[tuple[str, ...], float], ...]
    relational_contributions: tuple[tuple[str, float], ...]
    noise_bound: float
    chosen_silence: bool
    scope: str = "user"
    proposals: tuple[SelfProposal, ...] = ()
    selected_intention: SelfProposal | None = None
    proposal_utilities: tuple[tuple[str, float | None], ...] = ()
    intention_contributions: tuple[tuple[str, float], ...] = ()
    # The random element of this decision: one number in [-1, 1] per stance act, component and
    # proposal, each scaled by noise_bound. Empty for a decision recorded before draws were kept.
    draw: tuple[float, ...] = ()
    draw_source: str = ""
    # How open the character chose to be in what it says this turn, what the two other options
    # were worth against being open, and the terms of each. Never an execution grant.
    openness: str = "open"
    openness_utilities: tuple[tuple[str, float], ...] = ()
    openness_contributions: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    # The components the choice applies to: those that are not open.
    # Every other component is open.
    openness_covers: tuple[str, ...] = ()
    # Per-component openness decisions and terms (willingness-1.7+). Empty for earlier policies.
    openness_by_part: tuple[PartOpenness, ...] = ()

    @property
    def expressive_acts(self) -> tuple[tuple[str, float], ...]:
        return (("engagement", self.stance.engagement), ("candor", self.stance.candor),
                ("warmth", self.stance.warmth), ("boundary", self.stance.boundary),
                ("repair", self.stance.repair), ("delay", self.stance.delay))

    @property
    def evidence_refs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.state.history_refs,
            *(e.ref for e in self.perception.evidence),
            *(ref for c in self.components for ref in c.component.evidence_refs))))

    @property
    def grants(self) -> tuple[str, ...]:
        return tuple(item.component.id for item in self.components if item.granted)

    @property
    def declined(self) -> tuple[str, ...]:
        return tuple(item.component.id for item in self.components if not item.granted)

    def openness_of(self, component_id: str) -> str:
        """How open the character chose to be about one component."""
        if self.openness_by_part:
            by_part_covers = {part.component_id for part in self.openness_by_part if part.openness != OPENNESS[0]}
            if by_part_covers == set(self.openness_covers):
                for part in self.openness_by_part:
                    if part.component_id == component_id:
                        return part.openness
                return OPENNESS[0]
        return self.openness if component_id in self.openness_covers else OPENNESS[0]

    def part_openness(self, component_id: str) -> PartOpenness | None:
        """Per-part openness breakdown for one component, or None for earlier policies."""
        for part in self.openness_by_part:
            if part.component_id == component_id:
                return part
        return None

    def permits(self, component_id: str) -> bool:
        return bool(component_id) and component_id in self.grants

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self, dict_factory=as_written)
        # A record is written as its own policy wrote it, so that a stored decision run again
        # gives the stored record. Before 1.4 the fields of own intentions and of the draw were
        # left out when empty; before 1.5 there was no openness; before 1.7 openness was turn-wide.
        if not has_policy_feature(self.policy_version, PolicyFeature.KEEPS_DRAW):
            for key in ("proposals", "selected_intention", "proposal_utilities", "intention_contributions",
                        "draw", "draw_source"):
                if not result[key]:
                    del result[key]
            if result["personality"]["spontaneity"] == DEFAULT_SPONTANEITY:
                del result["personality"]["spontaneity"]
            for item in result["components"]:
                for key, neutral in (("standing", "same"), ("whose_say", "own")):
                    if item["component"][key] == neutral:
                        del item["component"][key]
        if not has_policy_feature(self.policy_version, PolicyFeature.SELF_PRESERVATION):
            if result["personality"]["self_preservation"] == DEFAULT_SELF_PRESERVATION:
                del result["personality"]["self_preservation"]
        if not has_policy_feature(self.policy_version, PolicyFeature.CHOSE_OPENNESS):
            for key in ("openness_utilities", "openness_contributions", "openness_covers"):
                if not result[key]:
                    del result[key]
            if result["openness"] == OPENNESS[0]:
                del result["openness"]
            for item in result["components"]:
                if item["component"]["disclosure_cost"] == 0.0:
                    del item["component"]["disclosure_cost"]
        if not has_policy_feature(self.policy_version, PolicyFeature.PER_PART_OPENNESS):
            result.pop("openness_by_part", None)
            result["perception"].pop("caught_concealment", None)
            for item in result["components"]:
                for key in (*_V17_COMPONENT_NUMBERS, *_V17_COMPONENT_STRINGS):
                    item["component"].pop(key, None)
        # In the version its policy decides with: no scrutiny before 1.7, no pools or pace before 1.14.
        result["relationship"] = self.relationship.in_version(state_version_for(self.policy_version)).to_dict()
        result["state"] = self.state.to_dict()
        if has_policy_feature(self.policy_version, PolicyFeature.NO_ENERGY):
            result["state"].pop("energy", None)
        if not has_policy_feature(self.policy_version, PolicyFeature.STANDING_LIES):
            result["state"].pop("standing_lies", None)
        if not has_policy_feature(self.policy_version, PolicyFeature.SELF_ACTION):
            for item in result.get("proposals") or ():
                if isinstance(item, dict):
                    for key in _V19_PROPOSAL_FIELDS:
                        item.pop(key, None)
            if isinstance(result.get("selected_intention"), dict):
                for key in _V19_PROPOSAL_FIELDS:
                    result["selected_intention"].pop(key, None)
        if not has_policy_feature(self.policy_version, PolicyFeature.PLANS):
            result["state"].pop("unfinished_plan_load", None)
            for item in result.get("proposals") or ():
                if isinstance(item, dict):
                    for key in _V110_PROPOSAL_FIELDS:
                        item.pop(key, None)
            if isinstance(result.get("selected_intention"), dict):
                for key in _V110_PROPOSAL_FIELDS:
                    result["selected_intention"].pop(key, None)
        if not has_policy_feature(self.policy_version, PolicyFeature.TALK):
            result["state"].pop("acquaintance", None)
            for item in (*(result.get("proposals") or ()), result.get("selected_intention")):
                if isinstance(item, dict):
                    for key in _V113_PROPOSAL_FIELDS:
                        item.pop(key, None)
        # Historical frozen decisions must round-trip byte-for-field without
        # inventing development that was absent from their recorded inputs.
        for key in ("self_weights", "self_state_json", "affinity", "aversion"):
            if not result["personality"][key]:
                del result["personality"][key]
        result["grants"], result["declined"] = list(self.grants), list(self.declined)
        result["expressive_acts"] = dict(self.expressive_acts)
        result["evidence_refs"] = list(self.evidence_refs)
        return json.loads(json.dumps(result))


def turn_seed(character_seed: int, relationship_id: str, turn_id: str) -> int:
    source = f"{SEED_LABEL}|{character_seed}|{relationship_id}|{turn_id}"
    return int.from_bytes(hashlib.sha256(source.encode()).digest()[:8], "big")


def injury_signal(perception: Perception) -> float:
    """The share of an act felt as targeted injury."""
    o = perception
    return (unit(o.target_probability) * unit(o.hostile_intent) * unit(o.intensity)
            * (0.3 + 0.7 * unit(o.personal_significance))
            * (0.65 + 0.35 * unit(o.expectation_violation)))


def relationship_pace(personality: Personality, state: DecisionState) -> float:
    """How fast hurt fades with a person: faster the more they mean to the character.

    1 is the character's own pace, at a closeness of ``VALUE_REF``. The drive for attachment
    says how much a relationship's worth changes it.
    """
    value = closeness(personality, state.trust, state.bonding)
    attachment = max(0.0, personality.value("self:drives:attachment"))
    return max(PACE_FLOOR, 1.0 + (0.5 + attachment) * (value - VALUE_REF))


def decay_injury_pools(total: float, tail: float, hours: float, tau: float, pace: float) -> tuple[float, float]:
    """What time leaves of a hurt and of the slow pool in it.

    Both pools fade exponentially, so it makes no difference in how many steps the time is taken.
    """
    tail = max(0.0, min(total, tail))
    fast = max(0.0, total - tail)
    fast *= math.exp(-hours * pace / (FAST_SCALE * tau))
    slow = tail * math.exp(-hours * pace / (SLOW_SCALE * tau))
    new_total = unit(fast + slow)
    return new_total, min(new_total, max(0.0, slow))


def reconcile_injury_tail(decayed_total: float, decayed_tail: float, new_total: float) -> float:
    """The slow pool once something has changed the total: a new hurt enters both pools by their
    shares, and a relief takes from both in proportion."""
    new_total = unit(new_total)
    if new_total <= 0.0:
        return 0.0
    decayed_total = max(0.0, decayed_total)
    decayed_tail = max(0.0, min(decayed_total, decayed_tail))
    if new_total >= decayed_total:
        tail = decayed_tail + (1.0 - FAST_SHARE) * (new_total - decayed_total)
    else:
        tail = decayed_tail * (new_total / decayed_total)
    return min(new_total, max(0.0, tail))


def update_relationship(
    previous: RelationshipDynamics, personality: Personality, perception: Perception,
    state: DecisionState, *, elapsed: float, now: float, turn_id: str,
    hindsight_relief: float = 0.0, keep_pace: bool = False, target_version: int | None = None,
) -> tuple[RelationshipDynamics, float]:
    """Integrate injury and interpersonal trust once, separately from reliability.

    Goodwill builds trust slowly through existing connection and remaining
    headroom. Injury/grievance impede it; targeted harm damages it faster.
    Repair observations alone establish neither goodwill nor reliability.
    A less hostile reading of a memory can relieve hurt and restore some trust.

    The elapsed time takes off what the law of ``previous``'s own version says: two pools at
    the stored pace from version 4 on, one exponential before it. ``target_version`` is the
    version to return (a decision's own; that of ``previous`` when not given). An older hurt
    brought to version 4 is split only here, after that time, so nothing already let go of
    comes back. ``keep_pace`` leaves the pace as it was: for looking at how things stand now,
    where nothing is written.
    """
    if previous.last_turn_id == turn_id:
        return previous, 0.0
    p, o = personality, perception
    for value in asdict(state).values():
        if isinstance(value, (int, float)):
            unit(value)
    injury = injury_signal(o)
    repair = (unit(o.repair_attempt) * unit(o.repair_credibility)
              * unit(o.repair_relevance) * (1 - unit(o.uncertainty)))
    hours = max(0.0, elapsed) / 3600
    version = previous.schema_version if target_version is None else target_version
    tau_h = 0.15 + 2.5 * (1 - p.forgiveness) + p.pride
    tau_r = 4 + 100 * (1 - p.forgiveness) + 30 * p.pride
    if previous.schema_version >= POOL_STATE_VERSION:
        h, h_tail = decay_injury_pools(previous.h, previous.h_tail, hours, tau_h, previous.pace)
        r, r_tail = decay_injury_pools(previous.r, previous.r_tail, hours, tau_r, previous.pace)
    else:
        h = previous.h * math.exp(-hours / tau_h)
        r = previous.r * math.exp(-hours / tau_r)
        h_tail, r_tail = (1.0 - FAST_SHARE) * h, (1.0 - FAST_SHARE) * r
    left_h, left_r = h, r   # what the time has left, before anything of this moment
    # Scrutiny is that person's watchfulness after catching a lie or concealment. It eases
    # with elapsed time and rises only from a quoted caught_concealment; it never touches trust.
    # Version-2 relationship state (research mode) does not track scrutiny.
    if version < SCRUTINY_STATE_VERSION:
        scrutiny = 0.0
    else:
        scrutiny = previous.scrutiny * math.exp(-hours / SCRUTINY_DECAY_HOURS)
        caught = unit(o.caught_concealment) * (1 - 0.5 * unit(o.uncertainty))
        scrutiny = unit(scrutiny + SCRUTINY_GAIN * caught * (1 - scrutiny))
    sensitivity = (0.12 + 0.55 * p.pride + 0.2 * (1 - p.calm)
                   + 0.15 * state.trust * o.expectation_violation)
    # A new hurt settles into a grievance by the injury there still is. Before version 4 it did by the
    # injury as last stored, however long ago that was, and records of those policies keep their numbers.
    still_hurt = left_h if version >= POOL_STATE_VERSION else previous.h
    h = unit(h + sensitivity * injury * (1 - h) - (0.1 + 0.8 * p.forgiveness) * repair * h)
    r = unit(r + (0.08 + 0.25 * p.pride + 0.2 * (1 - p.forgiveness))
             * injury * (still_hurt + injury) * (1 - r)
             - (0.03 + 0.4 * p.forgiveness) * repair * r)
    if hindsight_relief:
        hindsight_relief = unit(hindsight_relief)
        relief = p.forgiveness * hindsight_relief
        h = unit(h - (0.1 + 0.8 * p.forgiveness) * relief * h)
        r = unit(r - (0.03 + 0.4 * p.forgiveness) * relief * r)
    attempted = previous.repair_attempted
    if o.repair_attempt:
        attempted += (RepairEvidence(turn_id, o.repair_loop_id, o.repair_credibility,
                                     o.repair_relevance, repair),)
    refs = tuple(dict.fromkeys((*previous.evidence_refs, *(e.ref for e in o.evidence))))[-32:]
    # The pools follow the totals once, whatever above has moved them.
    if version >= POOL_STATE_VERSION:
        h_tail = reconcile_injury_tail(left_h, h_tail, h)
        r_tail = reconcile_injury_tail(left_r, r_tail, r)
        pace = previous.pace if keep_pace else relationship_pace(p, state)
    else:
        h_tail, r_tail, pace = 0.0, 0.0, 1.0
    dynamics = replace(previous, schema_version=version, h=h, r=r, h_tail=h_tail, r_tail=r_tail, pace=pace,
                       scrutiny=scrutiny, repair_attempted=attempted[-32:],
                       evidence_refs=refs, updated_at=now, last_turn_id=turn_id)
    reliability = max(-1.0, min(1.0, o.reliability))
    trust_delta = reliability * unit(o.reliability_confidence) * (0.02 + 0.1 * (1 - p.patience))
    goodwill = o.affiliation * (1 - o.uncertainty) * (1 - o.hostile_intent) + hindsight_relief
    connection = (0.5 + 0.5 * state.bonding) * (1 - h) * (1 - r)
    openness = (0.01 + 0.025 * p.value("kindness") + 0.015 * p.value("loyalty")) * (1 - 0.5 * p.pride)
    trust_delta += openness * goodwill * connection * (1 - state.trust)
    trust_delta -= (0.04 + 0.08 * p.pride) * injury * (1 - o.uncertainty) * state.trust
    return dynamics, unit(state.trust + trust_delta) - state.trust


def relationship_mood(personality: Personality, previous: RelationshipDynamics,
                      dynamics: RelationshipDynamics, state: DecisionState | ModulatorState, *,
                      connection: float = 0.0) -> tuple[float, float, float]:
    """Mood and bonding follow the change in hurt and any connection in the encounter."""
    arousal, valence, warmth, grievance = _encounter_mood(personality, previous, dynamics, state.bonding, connection)
    return unit(state.arousal + arousal), unit(state.valence + valence), unit(state.bonding + warmth + grievance)


def relationship_mood_deltas(personality: Personality, previous: RelationshipDynamics,
                             dynamics: RelationshipDynamics, *, bonding: float,
                             connection: float = 0.0) -> dict[str, float]:
    """The same movements before they meet the mood, for ``EmotionalEngine.apply_deltas``.

    A less calm character has more of both: the injury in ``dynamics`` (its sensitivity) and,
    through the ``gain`` the engine applies, the swing in valence that follows from it. That is
    intended: ``calm`` is how sharply a hurt is felt and also how far the mood goes with it.
    """
    arousal, valence, warmth, grievance = _encounter_mood(personality, previous, dynamics, bonding, connection)
    return dict(arousal=arousal, valence=valence, bonding=warmth + grievance)


def _encounter_mood(personality: Personality, previous: RelationshipDynamics, dynamics: RelationshipDynamics,
                    bonding: float, connection: float) -> tuple[float, float, float, float]:
    """What the encounter adds to arousal and valence, and to bonding by its warmth and by its grievance."""
    dh, dr = dynamics.h - previous.h, dynamics.r - previous.r
    return (dh * (0.25 + 0.35 * personality.pride), -(dh * (0.3 + 0.4 * personality.pride)),
            0.06 * connection * personality.value("kindness") * (1 - bonding),
            -(dr * (0.15 + 0.2 * personality.pride)))


def _unsure(c: RequestComponent) -> float:
    """The uncertainty a component is charged for. Talk is charged by what it asks: a remark
    that asks for nothing commits the character to nothing it could get wrong."""
    return c.uncertainty * (c.user_value if c.kind == "conversation" else 1.0)


def _company(c: RequestComponent, p: Personality, s: DecisionState, r: RelationshipDynamics) -> float:
    """What plain talk with this person is worth to the character for its own sake.

    It comes from the character's own settings (its attachment drive and its
    warmth) and from the connection there is to draw on: bonding, less injury
    and grievance. A character with neither setting, or one that is injured,
    gets nothing from company and can turn away from small talk.
    """
    if c.kind != "conversation":
        return 0.0
    sociable = 0.5 * (max(0.0, p.value("self:drives:attachment")) + max(0.0, p.value("self:traits:warm")))
    return COMPANY * sociable * (0.5 + 0.5 * s.bonding) * (1 - r.h) * (1 - r.r)


def care(p: Personality) -> float:
    """How much the character cares for the person it talks with (willingness-1.13).

    The strongest of what it holds of that leaning: the value of kindness, the trait of warmth,
    the drive for attachment. Each is the same leaning kept in a different part of a self, so a
    character authored with any one of them cares, and one with none of them does not.
    """
    return unit(max(0.0, p.value("kindness"), p.value("self:traits:warm"), p.value("self:drives:attachment")))


def curiosity(p: Personality) -> float:
    """How curious the character is (willingness-1.13): the stronger of its curious trait and its curiosity drive."""
    return unit(max(0.0, p.curiosity, p.value("self:drives:curiosity")))


def subject_price(intention: SelfProposal, p: Personality, perception: Perception,
                  components: tuple[RequestComponent, ...], closing: float) -> tuple[tuple[str, float], ...]:
    """What raising a subject of its own costs in a person's turn under willingness-1.13.

    Taking the floor costs ``FLOOR_PRICE`` by reluctance (less for an assertive or curious
    character). For a subject that fits (``intention.fits``), the parts it is about hand it the
    floor by their value to the person, as a message that reaches for more (affiliation,
    squared) does; for one that does not, neither does (with nothing asked, affiliation opens it
    as before). Each part of the message the subject is
    not about leaves less room, by care: in full for a task, by its value to the person for talk
    (``ASKED_PRICE``), and by its value and effort (``LISTENER_ROOM``). A subject about none of
    the parts changes the subject: ``CHANGE_PRICE`` by the person's claim on the turn (what they
    asked and how far they reach for the character) and by how much the character gives way,
    less ``RUN_DRY`` of it when closing is available. Closing no longer raises the floor.
    """
    caring, curious = care(p), curiosity(p)
    fitted = set(intention.fits)
    owed = tuple(c for c in components if c.id not in fitted)
    # The parts it is about hand it the floor by what they are worth to the person, as a message
    # that reaches for more does; neither opens the floor for a subject that changes it. With
    # nothing asked there is no subject to change, and the message opens the floor as before.
    handed = unit(sum(1.0 if c.kind == "task" else c.user_value for c in components if c.id in fitted))
    opening = max(perception.affiliation ** 2, handed) if fitted or not components else 0.0
    floor = -(FLOOR_PRICE * (1 - 0.5 * (p.assertiveness + curious)) * (1 - opening)
              + ASKED_PRICE * caring * sum(1.0 if c.kind == "task" else c.user_value for c in owed))
    change = 0.0
    if components and not fitted:
        claim = unit(sum(1.0 if c.kind == "task" else c.user_value for c in components) + perception.affiliation)
        giving_way = unit(0.5 + caring - 0.5 * (p.assertiveness + curious))
        change = -CHANGE_PRICE * claim * giving_way * (1 - RUN_DRY * closing)
    room = -LISTENER_ROOM * caring * sum(c.user_value * c.effort for c in owed)
    return (("taking_the_floor", floor), ("changing_the_subject", change), ("listener_room", room))


# Where a value the arithmetic uses by name is already priced, per direction. A reading's
# effect on that value is a second estimate of the same thing, so only what exceeds the
# by-name price counts (:func:`priced_effects`).
def _by_name(c: RequestComponent, p: Personality, s: DecisionState) -> dict[str, tuple[float, float]]:
    kindness, loyalty, autonomy, honesty = p.value("kindness"), p.value("loyalty"), p.value("autonomy"), p.value("honesty")
    return {
        "kindness": (kindness * (1.3 * c.user_value + 1.2 * c.user_urgency), 0.6 * kindness * c.user_cost),
        "loyalty": (0.7 * loyalty * c.user_value * (s.trust + s.bonding), 0.0),
        "autonomy": (0.0, autonomy * (SAY_PRICE * max(SAY_LOSS[c.whose_say], c.autonomy_cost) + 0.8 * c.risk)),
        "honesty": (0.0, 0.6 * honesty * _unsure(c) * (1 - 0.5 * s.certainty)),
    }


def priced_effects(c: RequestComponent, p: Personality, s: DecisionState, *,
                   policy_version: str = POLICY_VERSION) -> tuple[tuple[str, float], ...]:
    """What the reading's value effects are worth to this character, each setting priced once.

    * One entry per name: the first one stated counts, a repeat is ignored.
    * A name the character does not hold (no value, trait or retained record of
      that name) is dropped, so there are never more entries than it has settings.
    * A setting the arithmetic does not use by name counts as strength times effect.
    * A value it does use by name is already priced there (benefit to the person
      by kindness, the say by autonomy, and so on). The reading's effect counts
      only by what it exceeds that by-name price in the same direction.
    * A negative strength is an aversion. It prices what goes toward its subject;
      going against the subject earns nothing. In talk it costs only as far as the
      reading is sure of the part (willingness-1.15).
    """
    held = {**dict(p.self_weights), **dict(p.values)}
    by_name = _by_name(c, p, s)
    sure = 1 - c.uncertainty if _dislikes_once(c, policy_version) else 1.0
    priced: dict[str, float] = {}
    for name, effect in c.value_effects:
        if name in priced or name not in held:
            continue
        worth = held[name] * effect
        if held[name] < 0:
            worth = min(0.0, worth) * sure
        if name in by_name:
            gain, cost = by_name[name]
            worth = max(0.0, worth - gain) if worth > 0 else min(0.0, worth + cost)
        priced[name] = worth
    return tuple(priced.items())


def _dislikes_once(c: RequestComponent, policy_version: str) -> bool:
    """Whether what this part costs the character for a dislike is its stated effect alone, once (willingness-1.15).

    So it is in talk: a dislike that a part of the talk only names costs nothing. For work it is as before.
    """
    return c.kind == "conversation" and has_policy_feature(policy_version, PolicyFeature.DISLIKE_ONCE)


def _component_terms(c: RequestComponent, p: Personality, s: DecisionState, r: RelationshipDynamics, *,
                     policy_version: str = POLICY_VERSION) -> tuple[tuple[str, float], ...]:
    """What granting one component is worth to this character, term by term.

    A role's two closed facts are priced separately and by different settings.
    Pride prices the standing a role would take; the autonomy value prices the
    say it would hand over (the larger of the closed fact and the reading's own
    estimate of the same thing). Each has a fixed part and a share of the gain:
    what granting would bring counts only as far as the act stays the
    character's own, so a favour done from below, or on someone else's say, is
    worth that much less to a character that values its standing or its say.
    However highly a reading rates the request, the gain that survives is at
    most ``(1 - pride * standing lost) * (1 - autonomy * say lost)`` of it.
    """
    kindness, loyalty, autonomy = p.value("kindness"), p.value("loyalty"), p.value("autonomy")
    user_benefit = c.user_value * (1.3 * kindness + 0.7 * loyalty * (s.trust + s.bonding))
    user_urgency = 1.2 * kindness * c.user_urgency
    character_benefit = 1.3 * c.character_value + c.character_urgency
    attitude = 0.35 * (p.affinity - p.aversion) * (0.25 + c.user_value)
    priced = priced_effects(c, p, s, policy_version=policy_version)
    effects = [worth for _, worth in priced]
    character_cost = c.character_cost
    if _dislikes_once(c, policy_version):
        # The reading's own estimate of the cost and the dislike's effect are two estimates of one
        # thing: only what the first exceeds the second by is added.
        held = dict(p.self_weights)
        character_cost = max(0.0, character_cost + sum(worth for name, worth in priced if held.get(name, 0.0) < 0))
    company = _company(c, p, s, r)
    if has_policy_feature(policy_version, PolicyFeature.TIME_APART):
        company *= s.time_apart
    gain = user_benefit + user_urgency + character_benefit + max(0.0, attitude) + sum(v for v in effects if v > 0)
    standing_share = p.pride * STANDING_LOSS[c.standing]
    say_share = autonomy * max(SAY_LOSS[c.whose_say], c.autonomy_cost)
    return (
        ("user_benefit", user_benefit),
        ("user_urgency", user_urgency),
        ("character_benefit", character_benefit),
        ("user_cost", -0.6 * kindness * c.user_cost),
        ("character_cost", -character_cost),
        ("personal_attitude", attitude),
        ("company", company),
        ("authored_values", sum(effects)),
        ("standing", -standing_share * (STANDING_PRICE + gain)),
        ("whose_say", -say_share * (SAY_PRICE + gain * (1 - standing_share))),
        ("effort", effort_price(-c.effort * (0.35 + 1 - p.patience), s, policy_version)),
        ("uncertainty", -_unsure(c) * (1 - 0.5 * s.certainty) * (0.3 + 0.6 * p.value("honesty"))),
        ("risk", -c.risk * (0.2 + 0.8 * autonomy)),
        ("interaction_cost", -(r.h * (0.2 + p.pride) + r.r * (1.2 - p.patience)) * (0.25 + c.effort) * (0.7 + 0.6 * s.arousal)),
        ("competing_interests", -c.effort * (
            (0.0 if set(c.evidence_refs) & set(s.opportunity_refs) else s.opportunity_cost)
            + (0.0 if set(c.evidence_refs) & set(s.commitment_refs) else 0.5 * s.commitments)
            + 0.3 * s.resolution)),
    )


def plan_duty(p: Personality) -> float:
    """Sense of duty built strictly from existing personality settings (no new trait):
    loyalty (0.40), honesty (0.30), continuity drive (0.15), competence drive (0.15)."""
    continuity = unit(max(0.0, p.value("self:drives:continuity")))
    competence = unit(max(0.0, p.value("self:drives:competence")))
    return unit(0.40 * p.value("loyalty") + 0.30 * p.value("honesty")
                + 0.15 * continuity + 0.15 * competence)


def plan_persistence(p: Personality) -> float:
    """Persistence built strictly from existing personality settings (no new trait):
    patience (0.40), continuity drive (0.30), competence drive (0.30)."""
    continuity = unit(max(0.0, p.value("self:drives:continuity")))
    competence = unit(max(0.0, p.value("self:drives:competence")))
    return unit(0.40 * p.patience + 0.30 * continuity + 0.30 * competence)


def plan_drive(p: Personality) -> float:
    """Drive to initiate multi-step plans of its own from curiosity and persistence."""
    curiosity_drive = unit(max(0.0, p.value("self:drives:curiosity")))
    curiosity_term = 0.50 * curiosity_drive + 0.50 * p.curiosity
    return unit(0.50 * curiosity_term + 0.50 * plan_persistence(p))


def plan_bond(trust: float, bonding: float, affinity: float = 0.0) -> float:
    """Bond to the person a plan is for, in [0, 1]."""
    return unit(0.50 * (unit(trust) + unit(bonding)) + 0.30 * max(0.0, affinity))


# Price of dropping a plan that the character already agreed to take on.
# Built strictly from existing settings (loyalty, honesty, patience, continuity drive,
# competence drive), the bond to the person it promised, and how far along the plan is.
# Zero if the plan was never accepted.
#
# Person plan:
#   2.00 * (0.25 + 0.75 * duty) * (0.45 + 0.55 * persistence)
#        * (0.35 + 0.65 * bond) * (0.60 + 0.80 * progress)
# Own plan:
#   0.90 * (0.30 + 0.70 * persistence) * (0.50 + 0.50 * continuity)
#        * (0.50 + 0.75 * progress)
#
# Plain numbers (person plan, half-done = progress 0.5):
#   - Loyal, honest, patient character (loyalty=0.90, honesty=0.90, patience=0.85,
#     continuity=0.80, competence=0.80 -> duty=0.87, persistence=0.82) for a close
#     person (bond=0.85): pays 1.468 utility units to drop (0.881 at 0% done, 2.055 at 100%).
#   - Impatient, low-loyalty character (loyalty=0.15, honesty=0.40, patience=0.20,
#     continuity=0.25, competence=0.30 -> duty=0.2625, persistence=0.245) for a stranger
#     (bond=0.10): pays 0.217 utility units to drop (0.130 at 0% done, 0.304 at 100%).
def promise_price(
    p: Personality,
    bond: float,
    progress: float,
    *,
    accepted: bool = True,
    for_person: bool = True,
) -> float:
    """What dropping an accepted plan costs in utility units. Zero if never accepted."""
    if not accepted:
        return 0.0
    prog = unit(progress)
    pers = plan_persistence(p)
    if not for_person:
        continuity = unit(max(0.0, p.value("self:drives:continuity")))
        return 0.90 * (0.30 + 0.70 * pers) * (0.50 + 0.50 * continuity) * (0.50 + 0.75 * prog)
    duty = plan_duty(p)
    b = unit(bond)
    return 2.00 * (0.25 + 0.75 * duty) * (0.45 + 0.55 * pers) * (0.35 + 0.65 * b) * (0.60 + 0.80 * prog)


def proposal_terms(proposal: SelfProposal, personality: Personality, state: DecisionState,
                   perception: Perception | None = None,
                   relationship: RelationshipDynamics | None = None, *,
                   policy_version: str = POLICY_VERSION) -> tuple[tuple[str, float], ...]:
    """Same resource price as user work, without social-service benefits.

    A pursuit does not pay the cost of displacing itself a second time.
    Its forgone alternative is accounted for by joint optimization. An action
    proposal also pays the risk carried by its tool kind, scaled by the
    character's caution drive (``self:drives:caution``) rather than autonomy.
    Plan proposals (``willingness-1.10+``) price plan commitment, continuation,
    dropping against :func:`promise_price`, and self-plan initiative without
    changing the price of any non-plan option. Interest in the person
    (``take_interest``, willingness-1.13) is worth what is still unknown of them
    (``character_value``) and, when it follows up a part of this message, the
    reading's affiliation, by how much the character leans toward people and,
    as company is (:func:`_company`), by what is not held against them (injury
    and grievance); it pays its effort and no floor.
    """
    if proposal.kind == TAKE_INTEREST:
        lean = 0.5 * (care(personality) + curiosity(personality))
        follow = FOLLOW_UP * unit(perception.affiliation) if perception is not None and proposal.follows_up else 0.0
        if has_policy_feature(policy_version, PolicyFeature.INTEREST_WANES):
            follow *= proposal.interest_left
        held = (1 - unit(relationship.h)) * (1 - unit(relationship.r)) if relationship is not None else 1.0
        return (
            ("interest_in_person", PERSON_INTEREST * lean * held * (proposal.character_value + follow)),
            ("effort", effort_price(-proposal.effort * (0.35 + 1 - personality.patience), state, policy_version)),
        )
    if proposal.kind == "accept_plan":
        extra_steps = max(0, proposal.plan_step_count - 1)
        tot_eff = max(0.0, proposal.plan_total_effort)
        pers = plan_persistence(personality)
        duty = plan_duty(personality)
        terms: tuple[tuple[str, float], ...] = (
            ("plan_follow_through", 0.22 * (0.5 * duty + 0.5 * pers) * min(1.0, extra_steps / 4.0)),
            ("plan_length", -0.18 * extra_steps * (0.55 + 0.65 * (1.0 - personality.patience))),
            ("plan_effort", effort_price(-0.22 * tot_eff * (0.45 + 0.75 * (1.0 - personality.patience)),
                                         state, policy_version, reserve=0.25)),
            ("unfinished_plans", -0.85 * state.unfinished_plan_load),
        )
        if proposal.character_cost > 0.0:
            terms += (("character_cost", -proposal.character_cost),)
        return terms
    if proposal.kind == "continue_plan":
        caution = unit(max(0.0, personality.value("self:drives:caution")))
        pers = plan_persistence(personality)
        prog = unit(proposal.plan_progress)
        if proposal.plan_for_person:
            duty = plan_duty(personality)
            b = unit(proposal.plan_bond)
            resent = max(0.0, proposal.plan_resentment)
            fresh = 0.55 + 0.45 * math.exp(-max(0.0, proposal.plan_absence_hours) / 72.0)
            pull = (1.65 * (0.30 + 0.50 * duty + 0.20 * pers) * (0.35 + 0.65 * b)
                    * (0.75 + 0.50 * prog) * fresh)
            return (
                ("plan_pull", pull),
                ("character_benefit", 1.3 * proposal.character_value + proposal.urgency),
                ("character_cost", -proposal.character_cost),
                ("effort", effort_price(-proposal.effort * (0.35 + 1.0 - personality.patience), state, policy_version)),
                ("uncertainty", -proposal.uncertainty * (1.0 - 0.5 * state.certainty)
                 * (0.3 + 0.6 * personality.value("honesty"))),
                ("interaction_cost", -resent * (0.45 + proposal.effort) * (0.70 + 0.60 * state.arousal)),
                ("risk", -proposal.risk * (0.2 + 0.8 * caution)),
            )
        pull = 0.65 * pers * (0.60 + 0.80 * prog) * (0.35 + 0.65 * proposal.character_value)
        return (
            ("plan_pull", pull),
            ("character_benefit", 1.3 * proposal.character_value + proposal.urgency),
            ("character_cost", -proposal.character_cost),
            ("effort", effort_price(-proposal.effort * (0.35 + 1.0 - personality.patience), state, policy_version)),
            ("uncertainty", -proposal.uncertainty * (1.0 - 0.5 * state.certainty)
             * (0.3 + 0.6 * personality.value("honesty"))),
            ("risk", -proposal.risk * (0.2 + 0.8 * caution)),
        )
    if proposal.kind == "drop_plan":
        p_price = promise_price(
            personality, proposal.plan_bond, proposal.plan_progress,
            accepted=proposal.plan_accepted, for_person=proposal.plan_for_person,
        )
        resent = max(0.0, proposal.plan_resentment) if proposal.plan_for_person else 0.0
        absence_relief = (
            0.48 * (1.0 - math.exp(-max(0.0, proposal.plan_absence_hours) / 120.0))
            * (0.35 + 0.65 * min(1.0, max(0.0, proposal.plan_total_effort)))
            if proposal.plan_for_person else 0.0
        )
        stalled_relief = (
            (0.35 + 0.35 * (1.0 - plan_persistence(personality))) if proposal.plan_stalled else 0.0
        )
        caution = unit(max(0.0, personality.value("self:drives:caution")))
        risk_relief = 0.40 * proposal.risk * (0.2 + 0.8 * caution)
        load_relief = 0.25 * state.unfinished_plan_load * min(1.0, max(0.0, proposal.plan_total_effort))
        waning_interest = (
            0.55 * max(0.0, 0.5 - proposal.character_value) if not proposal.plan_for_person else 0.0
        )
        return (
            ("promise_price", -p_price),
            ("resentment_relief", 0.75 * resent),
            ("absence_relief", absence_relief),
            ("stalled_relief", stalled_relief),
            ("risk_relief", risk_relief),
            ("load_relief", load_relief),
            ("waning_interest", waning_interest),
            ("character_cost", -proposal.character_cost),
        )
    if proposal.kind == "start_plan":
        drive = plan_drive(personality)
        k = max(2, proposal.plan_step_count)
        tot_eff = max(proposal.effort, proposal.plan_total_effort)
        caution = unit(max(0.0, personality.value("self:drives:caution")))
        initiative = 2.00 * proposal.character_value * (0.10 + 1.90 * drive)
        overhead = -(0.62 + 0.10 * k + 0.24 * tot_eff) * (0.70 + 0.45 * (1.0 - personality.patience))
        return (
            ("plan_initiative", initiative),
            ("plan_overhead", overhead),
            ("character_cost", -proposal.character_cost),
            ("effort", effort_price(-proposal.effort * (0.35 + 1.0 - personality.patience), state, policy_version)),
            ("uncertainty", -proposal.uncertainty * (1.0 - 0.5 * state.certainty)
             * (0.3 + 0.6 * personality.value("honesty"))),
            ("risk", -proposal.risk * (0.2 + 0.8 * caution)),
            ("unfinished_plans", -0.85 * state.unfinished_plan_load),
        )
    terms = (
        ("character_benefit", 1.3 * proposal.character_value + proposal.urgency),
        ("character_cost", -proposal.character_cost),
        ("effort", effort_price(-proposal.effort * (0.35 + 1 - personality.patience), state, policy_version)),
        ("uncertainty", -proposal.uncertainty * (1 - 0.5 * state.certainty)
         * (0.3 + 0.6 * personality.value("honesty"))),
    )
    if proposal.tool_name or proposal.risk > 0.0:
        caution = unit(max(0.0, personality.value("self:drives:caution")))
        terms += (("risk", -proposal.risk * (0.2 + 0.8 * caution)),)
    return terms


def offered(terms: Iterable[tuple[str, float]]) -> float:
    """What speaks for an option of its own, at most 1: how far chance can move it (willingness-1.15).

    Openness has its chance scaled the same way, by what is at stake (:func:`component_pressure`).
    An option that offers little is moved little, so one that is worth less than doing nothing is
    not carried by a full-sized whim at one wake or another.
    """
    return unit(sum(value for _, value in terms if value > 0))


def _named_costs(c: RequestComponent, p: Personality, s: DecisionState, terms: Iterable[tuple[str, float]],
                 policy_version: str) -> Iterator[tuple[str, float]]:
    """What counts against a part, by what it rests on, as positive amounts.

    What it goes against is named by the setting itself. The cost of work that cites a dislike is
    that dislike's as far as the dislike is strong, and what the reading puts it at beyond that is a
    cost of its own. Everything else has the name of its term.
    """
    held = dict(p.self_weights)
    stated = {name for name, _ in c.value_effects}
    cited = [] if _dislikes_once(c, policy_version) else [
        ref for ref in c.evidence_refs if held.get(ref, 0.0) < 0 and ref not in stated]
    for name, value in terms:
        if name == "authored_values":
            yield from ((setting, -worth) for setting, worth in priced_effects(c, p, s, policy_version=policy_version))
        elif name == "character_cost" and cited:
            dislike = min(cited, key=held.__getitem__)
            its_own = min(-value, -held[dislike])
            yield dislike, its_own
            yield name, -value - its_own
        else:
            yield name, -value


def _counted_against(costs: Iterable[tuple[str, float]], chance: float, short: float) -> tuple[str, ...]:
    """The names of what a part was declined for, heaviest first, as far as it takes (willingness-1.15).

    ``short`` is by how much taking the part on fell short of what the decision chose. The heaviest of
    ``costs`` are taken off until it would have been taken on. ``chance``, what the random element took
    off, has its place among them by its size and is never named, so nobody is given a reason that was
    not one.
    """
    weights: dict[str, float] = {}
    for name, weight in costs:
        weights[name] = weights.get(name, 0.0) + weight
    named = []
    for name, weight in sorted((*weights.items(), ("", chance)), key=lambda item: (-item[1], item[0])):
        if short < 0 or weight <= 0:
            break
        short -= weight
        if name:
            named.append(name)
    return tuple(named)


def resentment(p: Personality, r: RelationshipDynamics) -> float:
    """How much the character holds against a person: injury by its pride, grievance by its
    impatience, and a developed aversion. Zero where nothing was done to it."""
    return r.h * (0.3 + p.pride) + r.r * (1.2 - p.patience) + 0.5 * p.aversion


def closeness(p: Personality, trust: float, bonding: float) -> float:
    """What there is between the character and a person: trust and bonding by its loyalty, and a developed affinity."""
    return 0.5 * (trust + bonding) * (0.4 + 0.6 * p.value("loyalty")) + 0.5 * p.affinity


@dataclass(frozen=True)
class RelationshipSnapshot:
    """How things stand with a person, for the owner's study log. No decision reads it."""

    injury: float
    grievance: float
    trust: float
    scrutiny: float
    closeness: float
    resentment: float


def injury_pools(dynamics: RelationshipDynamics) -> dict[str, float]:
    """The slow part of each hurt (``h_tail`` of the injury, ``r_tail`` of the grievance) and the pace they fade at.

    Empty for a state from before ``willingness-1.14``, and in research mode: hurt has no parts there.
    """
    if dynamics.schema_version < POOL_STATE_VERSION:
        return {}
    return {name: getattr(dynamics, name) for name in POOL_FIELDS}


def relationship_snapshot(p: Personality, dynamics: RelationshipDynamics, state: DecisionState) -> dict[str, float]:
    """:class:`RelationshipSnapshot` as data, with the parts of the hurt where it has them."""
    snapshot = RelationshipSnapshot(
        injury=dynamics.h, grievance=dynamics.r, trust=state.trust, scrutiny=dynamics.scrutiny,
        closeness=closeness(p, state.trust, state.bonding), resentment=resentment(p, dynamics))
    return {**asdict(snapshot), **injury_pools(dynamics)}


def turning_away(p: Personality, s: DecisionState, r: RelationshipDynamics) -> tuple[float, float, float]:
    """What saying nothing to a person, or ending the conversation with them, is worth and costs.

    Worth: what the character holds against them (:func:`resentment`), at most 1.
    Cost: a fixed part, more for a patient character, and the closeness it
    would be turning from. Facing: what saying so to their face costs on top,
    which is that same worth by how unassertive the character is; ending a
    conversation is said, saying nothing is not. With nothing held against
    the person the worth is zero and no such intention exists.
    """
    fixed, patient, close = TURN_AWAY
    worth = unit(resentment(p, r))
    return (worth, unit(fixed + patient * p.patience + close * closeness(p, s.trust, s.bonding)),
            worth * (1 - p.assertiveness))


def honesty_price(honesty: float, option: str = "mislead") -> float:
    """Additive honesty price for ``option`` (``hold_back`` or ``mislead``) in willingness-1.7+.

    Zero at honesty 0, strictly increasing and steep toward 1, finite at 1.
    Holding back pays a much smaller honesty price than misleading:
      * honesty 0.50 -> hold_back 0.16, mislead 0.45
      * honesty 0.90 -> hold_back 0.59, mislead 2.11
      * honesty 0.95 -> hold_back 0.69, mislead 2.52
      * honesty 1.00 -> hold_back 0.80, mislead 3.00
    """
    h = unit(honesty)
    linear, steep, power = HONESTY_PRICE_CURVE[option]
    return linear * h + steep * (h ** power)


def is_execution_part(c: RequestComponent, granted: bool = False) -> bool:
    """Whether a component reports executed work and may never be offered ``mislead``.

    Truthful execution is a fixed limit: a task (granted or declined), or any
    component naming a tool/capability or continuing a plan, is never offered
    ``mislead``. It may still ``hold_back`` where staying silent makes no false
    claim about what ran.
    """
    del granted
    return c.kind == "task" or bool(c.requested_tool or c.capability_requirements or c.continuation_of)


def component_stake(c: RequestComponent, perception: Perception) -> float:
    """What one part of the message puts at stake for the character if it answers openly.

    The reading's estimate for that part, and never more than how far the
    matter touches the character itself (the reading's
    ``personal_significance``): what does not concern it holds nothing of its
    own to conceal, whatever a reader says answering would cost.
    """
    return min(c.disclosure_cost, perception.personal_significance)


def standing_lie_freshness(age_hours: float) -> float:
    """How fresh a standing lie is, in [0.5, 1.0]: 1.0 when just made, easing toward 0.5 with age."""
    return 0.5 + 0.5 * math.exp(-max(0.0, float(age_hours)) / STANDING_LIE_DECAY_HOURS)


def _standing_lie_age(c: RequestComponent, s: DecisionState | None) -> float | None:
    """Age in hours of an active standing lie touching ``c``, or None when absent."""
    if s is None or not s.standing_lies:
        return None
    for cid, age in s.standing_lies:
        if cid == c.id:
            return max(0.0, float(age))
    return None


def keeping_up_lie_discount(p: Personality, age_hours: float) -> float:
    """How much cheaper keeping up a standing lie is than starting one (positive discount on ``mislead``).

    Waives ``KEEP_LIE_FIXED_SHARE`` (60%, 0.27) of the fixed mislead price and
    ``KEEP_LIE_HONESTY_SHARE`` (50%) of the additive honesty price when fresh,
    easing smoothly with age down to half that discount. Honesty still raises
    the net price of misleading monotonically; checkability, scrutiny and
    closeness remain at full price.
    """
    fresh = standing_lie_freshness(age_hours)
    fixed_mislead = OPENNESS_BASE["mislead"][4]
    return fresh * (
        KEEP_LIE_FIXED_SHARE * fixed_mislead
        + KEEP_LIE_HONESTY_SHARE * honesty_price(p.value("honesty"), "mislead")
    )


def coming_clean_cost(
    p: Personality,
    s: DecisionState,
    r: RelationshipDynamics,
    c: RequestComponent,
    age_hours: float,
) -> float:
    """Price of coming clean (choosing ``open``) on a part with an active standing lie.

    Grows with admission self-image exposure (``0.45 + 0.55 * self_image_cost``),
    pride and this person's regard (``pride * (0.5 + 0.5 * 0.5 * (trust + bonding))``),
    and resentment (``0.35 * unit(resentment)``), and is lowered by honesty
    (``-0.55 * honesty``) and closeness (``-0.45 * unit(closeness)``). An honest
    character close to the person comes clean easily; a proud one facing someone
    it resents pays steeply to admit the lie.
    """
    fresh = standing_lie_freshness(age_hours)
    honesty = p.value("honesty")
    near = closeness(p, s.trust, s.bonding)
    resent = resentment(p, r)
    exposure = 0.45 + 0.55 * c.self_image_cost
    pride_regard = p.pride * (0.50 + 0.50 * 0.5 * (s.trust + s.bonding))
    raw_cost = fresh * COMING_CLEAN_BASE * exposure * (pride_regard + 0.35 * unit(resent))
    relief = max(0.0, 1.0 - COMING_CLEAN_HONESTY_RELIEF * honesty - COMING_CLEAN_CLOSENESS_RELIEF * unit(near))
    return raw_cost * relief


def component_pressure(
    c: RequestComponent,
    perception: Perception,
    p: Personality | None = None,
    s: DecisionState | None = None,
    *,
    option: str = "mislead",
    include_standing_lies: bool = True,
) -> float:
    """Largest effective concealing pressure on one part for ``option``, in [0, 1].

    Zero when nothing is at stake and every effective reason for ``option`` is 0:
    then no random amount can push this part off ``open``. ``deception_gain``
    adds pressure to ``mislead`` only and only when tied to a drive or interest
    the character actually holds (``_gain_want > 0``); ``loyalty_harm`` adds
    pressure only when linked to a known, bonded person (``_loyalty_bond > 0``).
    An active standing lie on a non-execution part adds continuity pressure
    equal to :func:`standing_lie_freshness`.
    """
    gain = c.deception_gain if (option == "mislead" and p is not None and _gain_want(c, p) > 0.0) else 0.0
    loyalty = c.loyalty_harm if (s is not None and _loyalty_bond(c, s) > 0.0) else 0.0
    lie_pressure = 0.0
    if include_standing_lies and not is_execution_part(c) and option in ("hold_back", "mislead"):
        age = _standing_lie_age(c, s)
        if age is not None:
            lie_pressure = standing_lie_freshness(age)
    return max(
        component_stake(c, perception),
        c.consequence_threat,
        c.self_image_cost,
        c.other_hurt_cost,
        gain,
        loyalty,
        c.survival_threat,
        lie_pressure,
    )


def openness_stake(components: tuple[RequestComponent, ...], perception: Perception) -> float:
    """What the character stands to lose this turn by being open: the most any part puts at stake."""
    return max((component_stake(c, perception) for c in components), default=0.0)


def _gain_want(c: RequestComponent, p: Personality) -> float:
    """How much the character wants what a lie would gain: only from a tied drive or interest."""
    source = c.gain_source
    if not source or not source.startswith(("self:drives:", "self:interests:")):
        return 0.0
    held = dict(p.self_weights)
    if source not in held:
        return 0.0
    return unit(held[source])


def _loyalty_bond(c: RequestComponent, s: DecisionState) -> float:
    """Attachment to the known person harmed by the truth; zero when unnamed or unknown."""
    if not c.loyalty_person:
        return 0.0
    return unit(dict(s.person_bonds).get(c.loyalty_person, 0.0))


def _scrutiny_carefulness(p: Personality) -> float:
    """How strongly a character heeds being watched: calmer, more patient characters lie less under scrutiny."""
    return 0.25 + 0.75 * 0.5 * (p.calm + p.patience)


def _part_openness_facts(
    c: RequestComponent,
    perception: Perception,
    p: Personality,
    s: DecisionState,
    r: RelationshipDynamics,
    *,
    include_standing_lies: bool = True,
    execution_part: bool = False,
) -> tuple[tuple[str, Any], ...]:
    """The reading and state facts behind one component's openness price (for the Study log).

    A gain tie the character does not hold and a loyalty reference to an unknown or
    unbonded person carry no reason and are omitted from the Study facts.
    """
    gain_held = _gain_want(c, p) > 0.0
    loyalty_bonded = _loyalty_bond(c, s) > 0.0
    facts: list[tuple[str, Any]] = [
        ("stake", component_stake(c, perception)),
        ("disclosure_cost", c.disclosure_cost),
        ("consequence_threat", c.consequence_threat),
        ("self_image_cost", c.self_image_cost),
        ("other_hurt_cost", c.other_hurt_cost),
        ("deception_gain", c.deception_gain if gain_held else 0.0),
        ("gain_source", c.gain_source if gain_held else ""),
        ("loyalty_harm", c.loyalty_harm if loyalty_bonded else 0.0),
        ("loyalty_person", c.loyalty_person if loyalty_bonded else ""),
        ("survival_threat", c.survival_threat),
        ("claim_checkability", c.claim_checkability),
        ("scrutiny", r.scrutiny),
    ]
    if include_standing_lies and not execution_part:
        age = _standing_lie_age(c, s)
        if age is not None:
            facts.append(("standing_lie", True))
            facts.append(("standing_lie_age_hours", round(age, 4)))
    return tuple(facts)


def openness_terms(
    p: Personality, s: DecisionState, r: RelationshipDynamics,
    component: RequestComponent, perception: Perception,
    *, execution_part: bool = False, include_standing_lies: bool = True,
) -> dict[str, tuple[tuple[str, float], ...]]:
    """What holding back and misleading are each worth for one component (willingness-1.7+).

    No honesty wall and no multiplication of a lie's gain by ``(1 - honesty)``.
    Honesty is a steep finite additive price (:func:`honesty_price`). Each of
    the six named reasons is the product of a factual cost the reading reported
    and the character's sensitivity from its own settings and state:

    * ``fear_of_consequences``: ``consequence_threat`` by lower calm, lower
      assertiveness, higher arousal and ``self_preservation``.
    * ``self_image``: ``self_image_cost`` by ``pride`` and how much this
      person's regard matters (``trust`` and ``bonding``). Replaces the earlier
      ``pride * stake`` term.
    * ``kindness``: ``other_hurt_cost`` by ``kindness`` and ``bonding``.
    * ``gain``: ``deception_gain`` by how much it wants the tied drive or
      interest (no tie, no gain; applies to ``mislead`` only).
    * ``loyalty``: ``loyalty_harm`` by ``loyalty`` and attachment to that known
      person.
    * ``survival``: ``survival_threat`` by ``self_preservation``.

    ``stake`` (distrust-weighted privacy) and ``resentment`` (injury, grievance,
    aversion) stand beside the six reasons without double-counting any of them.
    ``checkability`` and ``scrutiny`` price ``mislead`` only; holding back makes
    no false claim and pays neither. When ``execution_part`` is true, ``mislead``
    is not offered at all (truthful execution is a fixed limit).

    In ``willingness-1.8`` (``include_standing_lies=True``), when a non-execution
    part touches an active standing lie to this person (``s.standing_lies``):
    * ``open`` (coming clean) carries its own negative ``coming_clean`` price;
    * ``mislead`` (keeping up the lie) carries a positive ``keeping_up_lie``
      discount because the character already paid part of the initial cost.

    Nothing here knows what the subject is. Being an AI, a view, a deed and a
    feeling are all priced the same way.
    """
    c = component
    stake = component_stake(c, perception)
    distrust = 1.0 - s.trust
    resent = resentment(p, r)
    near = closeness(p, s.trust, s.bonding)
    honesty = p.value("honesty")
    fear_sens = 0.25 * (1.0 - p.calm) + 0.25 * (1.0 - p.assertiveness) + 0.20 * s.arousal + 0.30 * p.self_preservation
    image_sens = p.pride * 0.5 * (s.trust + s.bonding)
    kind_sens = p.value("kindness") * s.bonding
    gain_sens = _gain_want(c, p)
    loyalty_sens = p.value("loyalty") * _loyalty_bond(c, s)
    survival_sens = p.self_preservation
    reason_products = (
        c.consequence_threat * fear_sens,
        c.self_image_cost * image_sens,
        c.other_hurt_cost * kind_sens,
        c.deception_gain * gain_sens,
        c.loyalty_harm * loyalty_sens,
        c.survival_threat * survival_sens,
    )
    care = _scrutiny_carefulness(p)
    standing_age = None if (execution_part or not include_standing_lies) else _standing_lie_age(c, s)
    options = ("hold_back",) if execution_part else ("hold_back", "mislead")
    terms: dict[str, tuple[tuple[str, float], ...]] = {}
    if standing_age is not None:
        terms["open"] = (("coming_clean", -coming_clean_cost(p, s, r, c, standing_age)),)
    for option in options:
        base, guarded, held, close, fixed = OPENNESS_BASE[option]
        weights = OPENNESS_REASON_WEIGHTS[option]
        entries: list[tuple[str, float]] = [
            ("stake", stake * (base + guarded * distrust)),
            ("resentment", held * resent * stake),
        ]
        for name, weight, product in zip(OPENNESS_REASON_NAMES, weights, reason_products):
            if option == "hold_back" and name == "gain":
                continue
            entries.append((name, weight * product))
        entries.extend((
            ("honesty", -honesty_price(honesty, option)),
            ("closeness", -close * near),
            ("concealment", -fixed),
        ))
        if option == "mislead":
            entries.extend((
                ("checkability", -CHECKABILITY_PRICE * c.claim_checkability),
                ("scrutiny", -SCRUTINY_PRICE * r.scrutiny * (0.3 + 0.7 * c.claim_checkability) * care),
            ))
            if standing_age is not None:
                entries.append(("keeping_up_lie", keeping_up_lie_discount(p, standing_age)))
        terms[option] = tuple(entries)
    return terms


def _legacy_openness_terms(p: Personality, s: DecisionState, r: RelationshipDynamics,
                           stake: float) -> dict[str, tuple[tuple[str, float], ...]]:
    """Earlier policy (willingness-1.5 and willingness-1.6) openness pricing.

    Kept ONLY for replaying stored records of those policies and for research mode.
    """
    distrust = 1 - s.trust
    resent = resentment(p, r)
    near = closeness(p, s.trust, s.bonding)
    honesty = p.value("honesty")
    terms = {}
    for option, (base, guarded, proud, held, share, price, close, fixed) in _LEGACY_OPENNESS_PRICES.items():
        gains = (("stake", stake * (base + guarded * distrust)), ("pride", proud * p.pride * stake),
                 ("resentment", held * resent * stake))
        terms[option] = gains + (
            ("honesty", -honesty * (share * sum(v for _, v in gains) + price)),
            ("closeness", -close * near),
            ("concealment", -fixed),
        )
    return terms


def _action_part_openness(
    selected: SelfProposal,
    p: Personality,
    s: DecisionState,
    r: RelationshipDynamics,
    perception: Perception,
    open_tail: tuple[float, ...],
    component_count: int,
    noise: float,
    silent: bool,
) -> PartOpenness:
    """Per-part openness choice for a selected in-conversation action or plan move (open or hold_back only)."""
    action_comp = RequestComponent(
        selected.id, selected.content, kind="task",
        requested_tool=selected.tool_name,
        capability_requirements=selected.plan_tools if not selected.tool_name else (),
        disclosure_cost=selected.disclosure_cost,
    )
    action_perception = replace(perception, personal_significance=1.0)
    action_offset = OPENNESS_DRAWS * component_count
    if len(open_tail) >= action_offset + OPENNESS_DRAWS:
        act_draw = (open_tail[action_offset], open_tail[action_offset + 1])
    else:
        act_draw = (0.0, 0.0)
    act_raw = openness_terms(
        p, s, r, action_comp, action_perception,
        execution_part=True, include_standing_lies=False,
    )
    act_pressure = component_pressure(
        action_comp, action_perception, p, s,
        option=OPENNESS[1], include_standing_lies=False,
    )
    act_concealing = tuple(
        (choice_name, option_terms + ((NOISE_TERM, noise * act_draw[0] * act_pressure),))
        for choice_name, option_terms in act_raw.items()
    )
    act_worth = (
        (OPENNESS[0], 0.0),
        *((choice_name, sum(v for _, v in option_terms)) for choice_name, option_terms in act_concealing),
    )
    act_choice = OPENNESS[0]
    if not silent and act_pressure > 0.0:
        act_choice = max(act_worth, key=lambda item: item[1])[0]
    return PartOpenness(
        component_id=selected.id, openness=act_choice, execution_part=True,
        utilities=act_worth, contributions=act_concealing,
        facts=_part_openness_facts(
            action_comp, action_perception, p, s, r,
            include_standing_lies=False, execution_part=True,
        ),
        draw=act_draw,
    )


def decide(
    personality: Personality, state: DecisionState, relationship: RelationshipDynamics,
    perception: Perception, components: tuple[RequestComponent, ...], *,
    character_seed: int, relationship_id: str, turn_id: str,
    soul_version: int = 2, noise: float | None = None, scope: str = "user",
    proposals: tuple[SelfProposal, ...] = (), draw: tuple[float, ...] | None = None,
    draw_source: str = "", with_openness: bool = True, policy_version: str = POLICY_VERSION,
) -> TurnDecision:
    """Exactly maximize the bounded quadratic objective over <=8 atomic grants.

    Each fixed grant allocation has a closed-form continuous optimum. Reported
    willingness compares the best feasible allocation with/without each grant;
    no emotion labels, counters or discrete social ladder enter the objective.

    ``noise`` is the bound of the random element; left out, it follows from the
    character's spontaneity and arousal (:func:`noise_bound`). ``draw`` is the
    random element itself (:func:`draw_size` numbers in [-1, 1]); left out, it
    is derived from the turn seed. A decision run again on its own recorded
    inputs, bound and draw is the same decision. A draw without openness
    numbers (one kept before openness was chosen here) is accepted, and
    openness then has no random element.

    Openness is chosen last and separately: the grants, the stance and the
    intention are the same whichever openness is chosen. ``policy_version``
    selects earlier pricing for replay and for research mode
    (``willingness-1.6``); ``with_openness`` False leaves openness out
    altogether (``willingness-1.4`` replay).

    From willingness-1.14 on effort is priced by the mood (:func:`effort_price`)
    and ``state.energy`` changes nothing. Earlier policies price it by the energy
    left, tire as that goes down, and take up nothing it has no room for.

    From willingness-1.15 on the random element moves an option of a wake, and
    interest in the person, by what that option offers (:func:`offered`), and
    each part that is declined says what counted against it (``declined_for``):
    nothing, where the same decision without the random element takes it on.
    """
    if len(components) > MAX_COMPONENTS or len({c.id for c in components}) != len(components):
        raise ValueError("Expected at most eight uniquely identified components")
    if len(proposals) > MAX_PROPOSALS or len({p.id for p in proposals}) != len(proposals):
        raise ValueError("Too many or duplicate conversational proposals")
    if any(not set(p.instead_of).issubset({c.id for c in components}) for p in proposals):
        raise ValueError("An alternative must reference current request components")
    comp_ids = {c.id for c in components}
    for prop in proposals:
        if prop.kind == "accept_plan":
            if not prop.plan_steps or not set(prop.plan_steps).issubset(comp_ids):
                raise ValueError("An accept_plan proposal must reference current request components")
    p, s, r = personality, state, relationship
    # A moment of the character's own: nobody is being spoken to.
    wake = scope == "self" and not components
    for obj in (p, s, r, perception):
        for value in asdict(obj).values():
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError("Decision inputs must be finite")
    for name in ("pride", "patience", "forgiveness", "assertiveness", "calm", "curiosity", "bluntness"):
        if not 0 <= getattr(p, name) <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if noise is None:
        noise = noise_bound(p.spontaneity, s.arousal)
    if not math.isfinite(noise) or not 0 <= noise <= MAX_NOISE:
        raise ValueError(f"Noise must be bounded to [0, {MAX_NOISE}]")
    effective_version = policy_version
    if not with_openness and has_policy_feature(policy_version, PolicyFeature.DRAW_ONLY_WITHOUT_OPENNESS):
        effective_version = DRAW_ONLY_POLICY_VERSION
    if (not wake or not has_policy_feature(effective_version, PolicyFeature.LOOK_BACK)) and any(
            prop.kind == "look_back" for prop in proposals):
        raise ValueError(f"Look-back proposals require a {LOOK_BACK_POLICY_VERSION} wake")
    talk = has_policy_feature(effective_version, PolicyFeature.TALK)
    if (wake or not talk) and any(prop.kind == TAKE_INTEREST for prop in proposals):
        raise ValueError(f"Interest in the person requires a {TALK_POLICY_VERSION} turn with a person")
    seed = turn_seed(character_seed, relationship_id, turn_id)
    base_size = STANCE_ACTS + len(components) + len(proposals)
    has_action = needs_intention_openness(proposals, effective_version)
    per_part = with_openness and has_policy_feature(effective_version, PolicyFeature.PER_PART_OPENNESS)
    if draw is None:
        size = draw_size(len(components), len(proposals), policy_version=effective_version, has_action=has_action)
        draw, draw_source = seeded_draw(seed, size), "seed"
    else:
        draw = tuple(draw)
        allowed_sizes = allowed_draw_sizes(
            len(components), len(proposals), policy_version=effective_version, has_action=has_action,
            with_openness=with_openness,
        )
        if len(draw) not in allowed_sizes or any(isinstance(u, bool) or not isinstance(u, (int, float))
                                                 or not math.isfinite(u) or not -1 <= u <= 1 for u in draw):
            raise ValueError("A draw holds one finite number in [-1, 1] per stance act, component and proposal")
        draw_source = draw_source or "supplied"
    jitter = [noise * u for u in draw]
    own_jitter = {proposal.id: jitter[STANCE_ACTS + len(components) + i] for i, proposal in enumerate(proposals)}
    kindness = p.value("kindness")
    exposure = perception.target_probability * perception.hostile_intent * perception.intensity
    # Without energy nothing tires: effort alone weighs, by the mood.
    fatigue = 0.0 if has_policy_feature(effective_version, PolicyFeature.NO_ENERGY) else 1 - s.energy
    limit = effort_limit(s.energy, effective_version)
    linear = (
        0.3 + 0.5 * kindness + 0.3 * p.curiosity + 0.35 * (s.trust + s.bonding)
        - r.h * (0.7 + 0.8 * p.pride) - r.r * (1.8 - p.patience)
        - 0.6 * fatigue - 0.45 * s.opportunity_cost + 0.35 * (p.affinity - p.aversion),
        (r.h + r.r + 2.5 * exposure) * (p.pride + p.assertiveness) - 0.25 * (1 - p.assertiveness),
        p.forgiveness * (0.15 + s.trust + s.bonding + perception.repair_credibility * perception.repair_relevance)
        - r.r * (1 - p.forgiveness),
        fatigue + 0.3 * r.r + 0.3 * s.opportunity_cost,
        0.8 * p.bluntness + 0.5 * p.assertiveness + r.h * (0.3 + 0.6 * p.pride) - 0.4 * p.calm,
        0.65 * kindness + 0.6 * s.bonding + 0.4 * s.valence
        - (r.h + exposure) * (0.5 + p.pride) - 0.5 * r.r + 0.35 * (p.affinity - p.aversion),
    )
    curvature = (1.5, 0.8 + 0.5 * (1 - p.assertiveness), 1.5, 1.2, 1.4, 1.5)
    inertia = 0.12 + 0.35 * p.patience
    names = tuple(Stance.__dataclass_fields__)
    previous = tuple(getattr(r.previous_stance, name) for name in names)
    terms = [_component_terms(c, p, s, r, policy_version=effective_version) for c in components]
    reluctance = 1 - 0.5 * (p.assertiveness + p.curiosity)
    asked = sum(1.0 if c.kind == "task" else c.user_value for c in components)
    closing = 1.0 if any(proposal.kind == "close" for proposal in proposals) else 0.0
    floor = -(FLOOR_PRICE * reluctance * (1 - perception.affiliation ** 2 + closing) + ASKED_PRICE * kindness * asked)
    allocations = []
    own_terms = {p.id: proposal_terms(p, personality, state, perception, relationship, policy_version=effective_version)
                 for p in proposals}
    if has_policy_feature(effective_version, PolicyFeature.MEASURED_CHANCE):
        # Chance moves an option of a wake, and interest in the person, by what it offers.
        for proposal in proposals:
            if wake or proposal.kind == TAKE_INTEREST:
                own_jitter[proposal.id] *= offered(own_terms[proposal.id])
    # What a subject of its own costs in this turn, by proposal: the floor, changing the subject
    # and the room it takes (willingness-1.13), or the one floor and room of earlier policies.
    if talk and not wake:
        subject_terms = {prop.id: subject_price(prop, p, perception, components, closing)
                         for prop in proposals if prop.kind in OWN_SUBJECT}
    else:
        listener = -LISTENER_ROOM * kindness * sum(c.user_value * c.effort for c in components)
        subject_terms = {prop.id: (("taking_the_floor", floor), ("listener_room", listener))
                         for prop in proposals if prop.kind in OWN_SUBJECT and not wake}
    # Leading steps that this turn can carry out on its own remain grantable without
    # taking the plan on; only trailing steps beyond what this turn carries require accept_plan.
    plan_deferred_all = frozenset(
        cid
        for prop in proposals if prop.kind == "accept_plan"
        for cid in prop.plan_steps[max(1, prop.plan_turn_carry):]
    )
    for grants, intention in itertools.product(itertools.product((False, True), repeat=len(components)), (None, *proposals)):
        if any(g and not c.feasible for g, c in zip(grants, components)):
            continue
        if intention and any(g and c.id in intention.instead_of for g, c in zip(grants, components)):
            continue
        if intention and intention.kind in UNSPOKEN and any(grants):
            continue
        deferred_for_intention: frozenset[str] = frozenset()
        if intention and intention.kind == "accept_plan":
            granted_ids = {c.id for g, c in zip(grants, components) if g}
            if not set(intention.plan_steps).issubset(granted_ids):
                continue
            deferred_for_intention = frozenset(intention.plan_steps[intention.plan_turn_carry:])
        elif plan_deferred_all and any(g and c.id in plan_deferred_all for g, c in zip(grants, components)):
            continue
        effort = sum(
            c.effort for g, c in zip(grants, components)
            if g and c.id not in deferred_for_intention
        )
        effort += intention.effort if intention else 0.0
        if intention and intention.kind not in ("rest", "drop_plan") and effort > limit:
            continue  # No simultaneous pursuit when the allocation consumes available attention.
        urgency = sum(c.user_urgency for g, c in zip(grants, components) if g)
        benefit = sum(c.user_value for g, c in zip(grants, components) if g)
        coefficients = list(linear)
        coefficients[0] += 0.15 * benefit
        coefficients[3] += 0.15 * effort - 0.6 * urgency
        stance = tuple(unit((b + jitter[i] + 2 * inertia * previous[i]) / (curvature[i] + 2 * inertia))
                       for i, b in enumerate(coefficients))
        if wake or (intention and intention.kind in UNSPOKEN):
            # Silence realizes none of the conversational acts. It cannot earn
            # warmth, candor, repair or boundary rewards while recovering, and
            # in a moment of its own there is nobody to earn them with.
            stance = (0.0,) * len(names)
        social_terms = tuple((name, (coefficients[i] + jitter[i]) * a
                              - 0.5 * curvature[i] * a * a - inertia * (a - previous[i]) ** 2)
                             for i, (name, a) in enumerate(zip(names, stance)))
        social_terms += (("shared_effort_cost", effort_price(-0.12 * effort ** 2, s, effective_version)),)
        score = sum(v for _, v in social_terms)
        score += sum(sum(v for _, v in terms[i]) + jitter[STANCE_ACTS + i] for i, grant in enumerate(grants) if grant)
        room = 0.0
        if intention:
            if intention.id in subject_terms:
                room = sum(v for _, v in subject_terms[intention.id])
            score += sum(v for _, v in own_terms[intention.id]) + own_jitter[intention.id] + room
        allocations.append((score, grants, stance, social_terms, intention, room))
    best = max(allocations, key=lambda item: item[0])
    says_what_for = has_policy_feature(effective_version, PolicyFeature.DISLIKE_ONCE)
    but_for_chance: tuple[str, ...] = ()
    if says_what_for and noise and not all(best[1]):
        # What the same decision takes on without its draws.
        but_for_chance = decide(
            p, s, r, perception, components, character_seed=character_seed, relationship_id=relationship_id,
            turn_id=turn_id, soul_version=soul_version, noise=0.0, scope=scope, proposals=proposals, draw=draw,
            draw_source=draw_source, with_openness=with_openness, policy_version=policy_version).grants

    def declined_for(i: int) -> tuple[str, ...] | None:
        """What counted against a part it chose to decline; None for one it took on or that cannot be done.

        A part it would have taken on but for chance was declined on a whim, whatever else there was to it:
        nothing is named. Where it would have declined anyway, chance is never the whole of it.
        """
        taken = max((a for a in allocations if a[1][i]), key=lambda item: item[0], default=None)
        if best[1][i] or taken is None or not says_what_for:
            return None
        if components[i].id in but_for_chance:
            return ()
        costs = [*_named_costs(components[i], p, s, terms[i], effective_version),
                 ("effort", dict(best[3])["shared_effort_cost"] - dict(taken[3])["shared_effort_cost"])]
        chance = -jitter[STANCE_ACTS + i]
        instead, plan = best[4], taken[4]
        if instead is not None and (instead.kind in UNSPOKEN or components[i].id in instead.instead_of):
            # What it chose in the place of this part, by the ground that rests on. The draw that had is chance.
            costs.append((instead.evidence_refs[0], sum(v for _, v in own_terms[instead.id]) + best[5]))
            chance += own_jitter[instead.id]
        if plan is not None and plan.kind == "accept_plan":
            costs += [(name, -value) for name, value in own_terms[plan.id]]   # the plan it would have taken
            chance -= own_jitter[plan.id]
        short = best[0] - taken[0]
        return _counted_against(costs, min(chance, short), short)

    chosen = []
    for i, c in enumerate(components):
        yes = [a[0] for a in allocations if a[1][i]]
        no = max(a[0] for a in allocations if not a[1][i])
        grant_utility = max(yes) if yes else None
        margin = grant_utility - no if grant_utility is not None else 0.0
        willingness = 1 / (1 + math.exp(-max(-700.0, min(700.0, margin / 0.4)))) if yes else 0.0
        chosen.append(ComponentDecision(c, best[1][i], willingness, margin, grant_utility, no,
                                        terms[i] + ((NOISE_TERM, jitter[STANCE_ACTS + i]),), declined_for(i)))
    stance = Stance(**dict(zip(names, best[2])))
    selected = best[4]
    silent = not any(best[1]) and stance.engagement == 0 and (selected is None or selected.kind in UNSPOKEN)
    openness, open_worth, concealing, covers = OPENNESS[0], (), (), ()
    by_part: tuple[PartOpenness, ...] = ()
    if per_part:
        has_standing_lies = has_policy_feature(effective_version, PolicyFeature.STANDING_LIES)
        open_tail = draw[base_size:]
        part_list: list[PartOpenness] = []
        for idx, c in enumerate(components):
            exec_part = is_execution_part(c, best[1][idx])
            if len(open_tail) >= OPENNESS_DRAWS * (idx + 1):
                part_draw = (open_tail[OPENNESS_DRAWS * idx], open_tail[OPENNESS_DRAWS * idx + 1])
            elif len(open_tail) == OPENNESS_DRAWS:
                part_draw = (open_tail[0], open_tail[1])
            else:
                part_draw = (0.0, 0.0)
            part_jitter = (noise * part_draw[0], noise * part_draw[1])
            raw = openness_terms(
                p, s, r, c, perception,
                execution_part=exec_part,
                include_standing_lies=has_standing_lies,
            )
            part_pressures = {
                option: component_pressure(
                    c, perception, p, s,
                    option=option,
                    include_standing_lies=has_standing_lies,
                )
                for option in raw if option != OPENNESS[0]
            }
            part_concealing = tuple(
                (option, option_terms) if option == OPENNESS[0] else (
                    option,
                    option_terms + ((NOISE_TERM, part_jitter[0 if option == "hold_back" else 1] * part_pressures[option]),),
                )
                for option, option_terms in raw.items()
            )
            open_val = sum(v for _, v in raw[OPENNESS[0]]) if OPENNESS[0] in raw else 0.0
            part_worth = (
                (OPENNESS[0], open_val),
                *((option, sum(v for _, v in option_terms))
                  for option, option_terms in part_concealing if option != OPENNESS[0]),
            )
            # Being open is kept unless another option is worth more. With nothing at stake,
            # no standing lie, and every effective reason at 0, the part is open whatever the
            # draw; silence conceals nothing.
            part_choice = OPENNESS[0]
            if not silent:
                eligible = [
                    (OPENNESS[0], open_val),
                    *((option, worth) for option, worth in part_worth[1:] if part_pressures[option] > 0.0),
                ]
                part_choice = max(eligible, key=lambda item: item[1])[0]
            part_list.append(PartOpenness(
                component_id=c.id, openness=part_choice, execution_part=exec_part,
                utilities=part_worth, contributions=part_concealing,
                facts=_part_openness_facts(
                    c, perception, p, s, r,
                    include_standing_lies=has_standing_lies,
                    execution_part=exec_part,
                ),
                draw=part_draw,
            ))
        if selected is not None and not wake and needs_intention_openness((selected,), effective_version):
            part_list.append(_action_part_openness(
                selected, p, s, r, perception, open_tail, len(components), noise, silent,
            ))
        by_part = tuple(part_list)
        covers = tuple(part.component_id for part in by_part if part.openness != OPENNESS[0])
        if any(part.openness == OPENNESS[2] for part in by_part):
            openness = OPENNESS[2]
        elif any(part.openness == OPENNESS[1] for part in by_part):
            openness = OPENNESS[1]
        if by_part:
            matching = [part for part in by_part if part.openness == openness] if openness != OPENNESS[0] else list(by_part)
            primary = max(matching, key=lambda part: max((w for opt, w in part.utilities if opt != OPENNESS[0]), default=0.0))
            open_worth, concealing = primary.utilities, primary.contributions
        else:
            open_worth = ((OPENNESS[0], 0.0),)
    elif with_openness:
        open_jitter = jitter[base_size:] or [0.0] * OPENNESS_DRAWS
        staked = tuple(c.id for c in components if component_stake(c, perception) > 0)
        stake = openness_stake(components, perception)
        # Earlier policies (1.5 / 1.6) and unknown labels use turn-wide pricing when requested.
        concealing = tuple((option, option_terms + ((NOISE_TERM, open_jitter[i] * stake),)) for i, (option, option_terms)
                           in enumerate(_legacy_openness_terms(p, s, r, stake).items()))
        open_worth = ((OPENNESS[0], 0.0),
                      *((option, sum(v for _, v in option_terms)) for option, option_terms in concealing))
        if staked and not silent:
            openness = max(open_worth, key=lambda item: item[1])[0]
        covers = staked if openness != OPENNESS[0] else ()
    return TurnDecision(policy_version if with_openness else effective_version, soul_version, turn_id, seed, p, s, r, perception,
                        stance, tuple(chosen), best[0],
                        tuple((tuple(c.id for g, c in zip(a[1], components) if g), a[0])
                              for a in sorted(allocations, key=lambda item: item[0], reverse=True)),
                        best[3], noise, silent, scope,
                        tuple(proposals), selected,
                        tuple((proposal.id, max((a[0] for a in allocations if a[4] == proposal), default=None)) for proposal in proposals),
                        own_terms[selected.id] + (
                            subject_terms.get(selected.id, (("taking_the_floor", 0.0), ("changing_the_subject", 0.0),
                                                            ("listener_room", 0.0)))
                            if talk and not wake else (
                                ("taking_the_floor", floor if selected.kind in OWN_SUBJECT and not wake else 0.0),
                                ("listener_room", best[5] - (floor if selected.kind in OWN_SUBJECT and not wake else 0.0))))
                        + ((NOISE_TERM, own_jitter[selected.id]),)
                        if selected else (),
                        draw=draw, draw_source=draw_source, openness=openness,
                        openness_utilities=open_worth, openness_contributions=concealing,
                        openness_covers=covers, openness_by_part=by_part)


def commit_relationship(decision: TurnDecision) -> RelationshipDynamics:
    """Record the selected stance and the degree of accepted, relevant repair."""
    r = decision.relationship
    accepted = r.repair_accepted
    if r.repair_attempted and r.repair_attempted[-1].ref == decision.turn_id:
        evidence = r.repair_attempted[-1]
        weight = evidence.weight * decision.stance.repair
        if weight:
            accepted += (replace(evidence, weight=weight),)
    return replace(r, previous_stance=decision.stance, repair_accepted=accepted[-32:])
