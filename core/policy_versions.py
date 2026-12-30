"""Features and draw layouts of the conversational policies, including replay."""

from enum import Enum, auto


class PolicyFeature(Enum):
    KEEPS_DRAW = auto()
    CHOSE_OPENNESS = auto()
    PER_PART_OPENNESS = auto()
    SELF_PRESERVATION = auto()
    STANDING_LIES = auto()
    SELF_ACTION = auto()
    PLANS = auto()
    LOOK_BACK = auto()
    RESEARCH = auto()
    DRAW_ONLY_REPLAY = auto()               # The historical target for replay without openness.
    DRAW_ONLY_WITHOUT_OPENNESS = auto()     # Use the draw-only policy when openness is disabled.
    TALK = auto()                           # Subject fit, the price of changing the subject, interest in the person.
    LONG_FORGIVENESS = auto()               # Hurt fades from a fast and a slow pool, at the relationship's pace.
    MOOD_PROFILE = auto()                   # The mood rests, moves and returns by the character's own profile.
    NO_ENERGY = auto()                      # No reserve of energy: effort weighs by the mood, and nothing runs out.
    DISLIKE_ONCE = auto()                   # A dislike is a cost, paid once, and no ground of an intention.
    MEASURED_CHANCE = auto()                # Chance moves an option of its own by what that option offers.
    TIME_APART = auto()                     # Talk for its own sake waits on the time since the last exchange.
    INTEREST_WANES = auto()                 # Following up what they said fades with each interest taken.


_TURN_OPENNESS = frozenset({PolicyFeature.KEEPS_DRAW, PolicyFeature.CHOSE_OPENNESS})
_PART_OPENNESS = _TURN_OPENNESS | {PolicyFeature.PER_PART_OPENNESS, PolicyFeature.SELF_PRESERVATION}
_PLANS = _PART_OPENNESS | {PolicyFeature.STANDING_LIES, PolicyFeature.SELF_ACTION, PolicyFeature.PLANS}
_MOODS = _PLANS | {PolicyFeature.DRAW_ONLY_WITHOUT_OPENNESS, PolicyFeature.LOOK_BACK, PolicyFeature.TALK,
                   PolicyFeature.LONG_FORGIVENESS, PolicyFeature.MOOD_PROFILE, PolicyFeature.NO_ENERGY}

# Append new policies at the end. Earlier rows describe the records they already wrote.
POLICY_VERSIONS = {
    "willingness-1.3": frozenset(),
    "willingness-1.4": frozenset({PolicyFeature.KEEPS_DRAW, PolicyFeature.DRAW_ONLY_REPLAY}),
    "willingness-1.5": _TURN_OPENNESS,
    "willingness-1.6": _TURN_OPENNESS | {PolicyFeature.RESEARCH},
    "willingness-1.7": _PART_OPENNESS,
    "willingness-1.8": _PART_OPENNESS | {PolicyFeature.STANDING_LIES},
    "willingness-1.9": _PART_OPENNESS | {PolicyFeature.STANDING_LIES, PolicyFeature.SELF_ACTION},
    "willingness-1.10": _PLANS,
    "willingness-1.11": _PLANS | {PolicyFeature.DRAW_ONLY_WITHOUT_OPENNESS},
    "willingness-1.12": _PLANS | {PolicyFeature.DRAW_ONLY_WITHOUT_OPENNESS, PolicyFeature.LOOK_BACK},
    "willingness-1.13": _PLANS | {PolicyFeature.DRAW_ONLY_WITHOUT_OPENNESS, PolicyFeature.LOOK_BACK, PolicyFeature.TALK},
    "willingness-1.14": _MOODS,
    "willingness-1.15": _MOODS | {PolicyFeature.DISLIKE_ONCE, PolicyFeature.MEASURED_CHANCE, PolicyFeature.TIME_APART,
                                  PolicyFeature.INTEREST_WANES},
}


def has_policy_feature(version: object, feature: PolicyFeature) -> bool:
    """Whether the policy declares this feature. Unknown labels have no declared features."""
    return isinstance(version, str) and feature in POLICY_VERSIONS.get(version, ())


def versions_with_feature(feature: PolicyFeature) -> tuple[str, ...]:
    return tuple(version for version in POLICY_VERSIONS if has_policy_feature(version, feature))


POLICY_VERSION = next(reversed(POLICY_VERSIONS))
RESEARCH_POLICY_VERSION = versions_with_feature(PolicyFeature.RESEARCH)[0]
LOOK_BACK_POLICY_VERSION = versions_with_feature(PolicyFeature.LOOK_BACK)[0]
TALK_POLICY_VERSION = versions_with_feature(PolicyFeature.TALK)[0]
DRAW_ONLY_POLICY_VERSION = versions_with_feature(PolicyFeature.DRAW_ONLY_REPLAY)[0]
# Seeds keep the original draw-only label across all policy versions.
SEED_LABEL = DRAW_ONLY_POLICY_VERSION


def active_policy_version(*, research: bool) -> str:
    return RESEARCH_POLICY_VERSION if research else POLICY_VERSION


STANCE_ACTS = 6
OPENNESS_DRAWS = 2


def draw_size(components: int, proposals: int = 0, *, policy_version: str = POLICY_VERSION,
              has_action: bool = False) -> int:
    """The draw starts with the stance acts, then one slot per component and per proposal.

    CHOSE_OPENNESS adds a turn-wide pair (hold back, then mislead). PER_PART_OPENNESS
    repeats that pair in component order, with one pair kept even without components.
    SELF_ACTION adds a final pair when there are components and a proposal whose
    intention carries openness (``has_action``). With zero components, a selected
    chat intention can use the existing pair, and a wake leaves it unused.
    """
    base = STANCE_ACTS + components + proposals
    if not has_policy_feature(policy_version, PolicyFeature.CHOSE_OPENNESS):
        return base
    if has_policy_feature(policy_version, PolicyFeature.PER_PART_OPENNESS):
        action_slots = (
            OPENNESS_DRAWS
            if has_policy_feature(policy_version, PolicyFeature.SELF_ACTION) and components > 0 and has_action
            else 0
        )
        return base + OPENNESS_DRAWS * max(1, components) + action_slots
    return base + OPENNESS_DRAWS


def allowed_draw_sizes(components: int, proposals: int, *, policy_version: str,
                       has_action: bool, with_openness: bool = True) -> set[int]:
    """Accept older draws without openness slots, and earlier openness layouts."""
    base = STANCE_ACTS + components + proposals
    allowed = {base, draw_size(components, proposals, policy_version=policy_version, has_action=has_action)}
    if with_openness and has_policy_feature(policy_version, PolicyFeature.PER_PART_OPENNESS):
        allowed.add(base + OPENNESS_DRAWS)
        allowed.add(base + OPENNESS_DRAWS * max(1, components))
    return allowed
