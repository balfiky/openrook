"""The runtime's pure choice owner. No language matching, IO or model calls.

All coefficients below are a versioned, inspectable preference model, not fitted
human psychology. Perception supplies uncertain consequences; authored weights
and current resources price them. Atomic grants are optimized jointly with a
continuous, concave relational allocation. Labels never feed back into choice.

How open the character is in what it says (open, holding back or misleading) is
chosen here too, after the allocation and without changing it: the allocation
is the same whichever openness is chosen.

The random element is a stored draw: one number in [-1, 1] per stance act,
request component and own intention, and two for openness, scaled by a bound that follows from the
authored spontaneity and the current arousal. The same inputs and the same draw
always give the same decision. This module never draws: a caller supplies the
draw (``core/spontaneity.py``), and a call without one derives it from the turn
seed, which is what tests and offline tools use.

The same function decides what the character does with a moment of its own (a
wake of its life loop): a decision of scope ``self`` with no request
components, whose options are its own intentions (rest, reflect, pursue,
contact) and doing nothing. Nobody is being spoken to in such a moment, so no
conversational act is realised or rewarded and no floor is taken; the options
are priced by the same resource terms as any intention and one is picked, or
none. And in a person's turn two intentions come from how it feels about that
person: saying nothing (``withhold``) and ending the conversation (``leave``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import itertools
import json
import math
import random
from typing import Any

POLICY_VERSION = "willingness-1.6"
# Policies whose records keep the draw and the fields of own intentions, and those that chose
# openness. A record is written, and run again, as its own policy wrote it. 1.6 added the wake
# of the character's own life and the intentions that come from how it feels about a person;
# nothing a 1.5 record could hold is decided differently.
_KEEPS_DRAW = ("willingness-1.4", "willingness-1.5", POLICY_VERSION)
_CHOSE_OPENNESS = ("willingness-1.5", POLICY_VERSION)
# The first policy version that prices self_preservation joins this tuple.
_HAS_SELF_PRESERVATION = ()
# The label a turn's seed is derived from. It is not the policy version: a seeded decision
# keeps the numbers it drew before openness was added, so earlier tables can be reproduced.
SEED_LABEL = "willingness-1.4"
STATE_VERSION = 2
MAX_COMPONENTS = 8
MAX_PROPOSALS = 16
STANCE_ACTS = 6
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
# Every kind of intention. ``reflect`` and ``contact`` exist only in a wake of the character's
# own life; ``withhold`` (say nothing to this person now) and ``leave`` (end this conversation)
# only in a person's turn, and only from how the character feels about that person.
INTENTIONS = ("pursue", "share", "disagree", "decline", "defer", "redirect", "close", "rest",
              "reflect", "contact", "withhold", "leave")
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
COMPANY = 0.8   # what plain talk is worth, per unit of sociability and connection (see _company)

# How open the character is in what it says this turn about the parts of the message that put
# something of its own at stake. Being open is the reference, worth 0; holding back (leaving
# unsaid what it is, thinks, wants or decided) and misleading (saying what is not so about that)
# are each priced against it (:func:`openness_terms`). The choice covers only the parts that
# carry a stake (``TurnDecision.openness_covers``); every other part is open, and with nothing
# at stake the reply is open. It never covers what was executed: an action or result the
# receipts do not support is ruled out whatever is chosen here.
OPENNESS = ("open", "hold_back", "mislead")
OPENNESS_DRAWS = 2   # one random number each for holding back and for misleading
# What concealing protects, per unit of what is at stake: a base, more the less the person is
# trusted, more for a proud character, and more the more it resents the person. What it costs:
# the honesty value, twice over (a share of what concealing would protect, which an honest
# character does not count as a gain, and a price of its own), the closeness there is to this
# person, and a fixed price. A lie's honesty share is the whole of its gain, so that as honesty
# nears 1 nothing a lie could protect is worth anything, and its price is added on top; holding
# back loses half its gain at most and is far cheaper.
#                      base  distrust  pride  resentment  honesty share  honesty price  closeness  fixed
OPENNESS_PRICES = {
    "hold_back":      (0.5,  0.8,      0.7,   0.6,        0.5,           1.2,           0.8,       0.2),
    "mislead":        (0.9,  1.2,      1.1,   0.8,        1.0,           1.5,           1.2,       0.6),
}
# The most a lie can ever protect (every gain at its largest), and so the honesty above which
# no character misleads, whatever its state and its draw: see :func:`never_misleads_above`.
_RESENTMENT_MAX = 1.3 + 1.2 + 0.5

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

    def __post_init__(self) -> None:
        if any(not isinstance(getattr(self, key), str) for key in ("id", "description", "role_identity", "source_span", "requested_tool")):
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
                     "risk", "autonomy_cost", "confidence", "disclosure_cost"):
            if not 0 <= unit(getattr(self, name)) == getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for _, effect in self.value_effects:
            if not math.isfinite(effect) or not -1 <= effect <= 1:
                raise ValueError("Value consequences must be finite and in [-1, 1]")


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

    def __post_init__(self):
        object.__setattr__(self, "evidence", tuple(self.evidence))
        for name in self.__dataclass_fields__:
            if name not in {"evidence", "repair_loop_id"}:
                value = getattr(self, name)
                if not math.isfinite(value) or not (-1 if name == "reliability" else 0) <= value <= 1:
                    raise ValueError(f"Invalid perception {name}")


@dataclass(frozen=True)
class SelfProposal:
    """A possible conversational intention, never an execution grant.

    Content and reasons come from retained self/experience. Proposers estimate
    consequences; only decide() selects. ``instead_of`` prices an alternative
    allocation by making the named user grants incompatible with this intention.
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

    def __post_init__(self):
        if self.kind not in INTENTIONS:
            raise ValueError("Unknown conversational intention")
        if not all(isinstance(v, str) and v.strip() for v in (self.id, self.content, self.reason)):
            raise ValueError("An intention needs identity, content and grounds")
        for name in ("evidence_refs", "instead_of"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
            if any(not isinstance(v, str) or not v for v in getattr(self, name)):
                raise ValueError("Intention references must be nonempty strings")
        if not self.evidence_refs:
            raise ValueError("An intention must have retained grounds")
        for name in ("character_value", "effort", "character_cost", "urgency", "uncertainty"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid intention {name}")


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
    repair_attempted: tuple[RepairEvidence, ...] = ()
    repair_accepted: tuple[RepairEvidence, ...] = ()
    previous_stance: Stance = field(default_factory=Stance)
    evidence_refs: tuple[str, ...] = ()
    updated_at: float = 0.0
    last_turn_id: str = ""
    provenance: str = "new"

    def __post_init__(self):
        if self.schema_version != STATE_VERSION or not 0 <= self.h <= 1 or not 0 <= self.r <= 1:
            raise ValueError("Invalid relationship schema or dynamics")
        for name in ("repair_attempted", "repair_accepted", "evidence_refs"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> RelationshipDynamics:
        data = dict(payload or {})
        if int(data.get("schema_version", 0)) > STATE_VERSION:
            raise ValueError("Relationship state was written by a newer policy")
        if "h" not in data or "r" not in data:
            # Preserve the legacy record in its original ledger. A counter is
            # not injury evidence; stored trust already includes old damage.
            return cls(provenance="legacy_unreconstructed" if data else "new")
        fields = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        fields["previous_stance"] = Stance(**data.get("previous_stance", {}))
        for name in ("repair_attempted", "repair_accepted"):
            fields[name] = tuple(RepairEvidence(**item) for item in data.get(name, ()))
        fields["evidence_refs"] = tuple(data.get("evidence_refs", ()))
        fields["h"], fields["r"] = unit(float(data["h"])), unit(float(data["r"]))
        fields["schema_version"] = STATE_VERSION
        return cls(**fields)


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


def _spontaneity(value: Any) -> float:
    """The authored setting; the documented default where a character has none."""
    return _unit_setting(value, DEFAULT_SPONTANEITY)


def noise_bound(spontaneity: float, arousal: float) -> float:
    """How large the random element may be: the authored setting scales it and arousal raises it."""
    return NOISE_SPAN * unit(spontaneity) * (0.5 + unit(arousal))


def draw_size(components: int, proposals: int = 0) -> int:
    """How many numbers one decision's draw holds: stance acts, components, own intentions, then openness."""
    return STANCE_ACTS + components + proposals + OPENNESS_DRAWS


def seeded_draw(seed: int, size: int) -> tuple[float, ...]:
    """A reproducible draw for tests and offline tools. A live turn draws from real randomness instead."""
    rng = random.Random(seed)
    return tuple(rng.uniform(-1.0, 1.0) for _ in range(size))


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

    def __post_init__(self):
        object.__setattr__(self, "history_refs", tuple(self.history_refs))
        object.__setattr__(self, "commitment_refs", tuple(self.commitment_refs))
        object.__setattr__(self, "opportunity_refs", tuple(self.opportunity_refs))
        for name in self.__dataclass_fields__:
            if name not in {"history_refs", "commitment_refs", "opportunity_refs"}:
                value = getattr(self, name)
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid state {name}")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for name in ("commitment_refs", "opportunity_refs"):
            if not result[name]:
                del result[name]
        return result


@dataclass(frozen=True)
class ComponentDecision:
    component: RequestComponent
    granted: bool
    willingness: float
    margin: float
    best_grant: float | None
    best_decline: float
    contributions: tuple[tuple[str, float], ...]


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
    # The components the choice applies to: those that carry a stake, when it is not open.
    # Every other component is open.
    openness_covers: tuple[str, ...] = ()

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
        """How open the character chose to be about one component: the choice where it applies, else open."""
        return self.openness if component_id in self.openness_covers else OPENNESS[0]

    def permits(self, component_id: str) -> bool:
        return bool(component_id) and component_id in self.grants

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        # A record is written as its own policy wrote it, so that a stored decision run again
        # gives the stored record. Before 1.4 the fields of own intentions and of the draw were
        # left out when empty; before 1.5 there was no openness.
        if self.policy_version not in _KEEPS_DRAW:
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
        if self.policy_version not in _HAS_SELF_PRESERVATION:
            if result["personality"]["self_preservation"] == DEFAULT_SELF_PRESERVATION:
                del result["personality"]["self_preservation"]
        if self.policy_version not in _CHOSE_OPENNESS:
            for key in ("openness_utilities", "openness_contributions", "openness_covers"):
                if not result[key]:
                    del result[key]
            if result["openness"] == OPENNESS[0]:
                del result["openness"]
            for item in result["components"]:
                if item["component"]["disclosure_cost"] == 0.0:
                    del item["component"]["disclosure_cost"]
        result["state"] = self.state.to_dict()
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


def update_relationship(
    previous: RelationshipDynamics, personality: Personality, perception: Perception,
    state: DecisionState, *, elapsed: float, now: float, turn_id: str,
) -> tuple[RelationshipDynamics, float]:
    """Integrate injury and interpersonal trust once, separately from reliability.

    Goodwill builds trust slowly through existing connection and remaining
    headroom. Injury/grievance impede it; targeted harm damages it faster.
    Repair observations alone establish neither goodwill nor reliability.
    """
    if previous.last_turn_id == turn_id:
        return previous, 0.0
    p, o = personality, perception
    for value in asdict(state).values():
        if isinstance(value, (int, float)):
            unit(value)
    injury = (unit(o.target_probability) * unit(o.hostile_intent) * unit(o.intensity)
              * (0.3 + 0.7 * unit(o.personal_significance))
              * (0.65 + 0.35 * unit(o.expectation_violation)))
    repair = (unit(o.repair_attempt) * unit(o.repair_credibility)
              * unit(o.repair_relevance) * (1 - unit(o.uncertainty)))
    hours = max(0.0, elapsed) / 3600
    h = previous.h * math.exp(-hours / (0.15 + 2.5 * (1 - p.forgiveness) + p.pride))
    r = previous.r * math.exp(-hours / (4 + 100 * (1 - p.forgiveness) + 30 * p.pride))
    sensitivity = (0.12 + 0.55 * p.pride + 0.2 * (1 - p.calm)
                   + 0.15 * state.trust * o.expectation_violation)
    h = unit(h + sensitivity * injury * (1 - h) - (0.1 + 0.8 * p.forgiveness) * repair * h)
    r = unit(r + (0.08 + 0.25 * p.pride + 0.2 * (1 - p.forgiveness))
             * injury * (previous.h + injury) * (1 - r)
             - (0.03 + 0.4 * p.forgiveness) * repair * r)
    attempted = previous.repair_attempted
    if o.repair_attempt:
        attempted += (RepairEvidence(turn_id, o.repair_loop_id, o.repair_credibility,
                                     o.repair_relevance, repair),)
    refs = tuple(dict.fromkeys((*previous.evidence_refs, *(e.ref for e in o.evidence))))[-32:]
    dynamics = replace(previous, h=h, r=r, repair_attempted=attempted[-32:],
                       evidence_refs=refs, updated_at=now, last_turn_id=turn_id)
    reliability = max(-1.0, min(1.0, o.reliability))
    trust_delta = reliability * unit(o.reliability_confidence) * (0.02 + 0.1 * (1 - p.patience))
    goodwill = o.affiliation * (1 - o.uncertainty) * (1 - o.hostile_intent)
    connection = (0.5 + 0.5 * state.bonding) * (1 - h) * (1 - r)
    openness = (0.01 + 0.025 * p.value("kindness") + 0.015 * p.value("loyalty")) * (1 - 0.5 * p.pride)
    trust_delta += openness * goodwill * connection * (1 - state.trust)
    trust_delta -= (0.04 + 0.08 * p.pride) * injury * (1 - o.uncertainty) * state.trust
    return dynamics, unit(state.trust + trust_delta) - state.trust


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


def priced_effects(c: RequestComponent, p: Personality, s: DecisionState) -> tuple[tuple[str, float], ...]:
    """What the reading's value effects are worth to this character, each setting priced once.

    * One entry per name: the first one stated counts, a repeat is ignored.
    * A name the character does not hold (no value, trait or retained record of
      that name) is dropped, so there are never more entries than it has settings.
    * A setting the arithmetic does not use by name counts as strength times effect.
    * A value it does use by name is already priced there (benefit to the person
      by kindness, the say by autonomy, and so on). The reading's effect counts
      only by what it exceeds that by-name price in the same direction.
    * A negative strength is an aversion. It prices what goes toward its subject;
      going against the subject earns nothing.
    """
    held = {**dict(p.self_weights), **dict(p.values)}
    by_name = _by_name(c, p, s)
    priced: dict[str, float] = {}
    for name, effect in c.value_effects:
        if name in priced or name not in held:
            continue
        worth = held[name] * effect
        if held[name] < 0:
            worth = min(0.0, worth)
        if name in by_name:
            gain, cost = by_name[name]
            worth = max(0.0, worth - gain) if worth > 0 else min(0.0, worth + cost)
        priced[name] = worth
    return tuple(priced.items())


def _component_terms(c: RequestComponent, p: Personality, s: DecisionState,
                     r: RelationshipDynamics) -> tuple[tuple[str, float], ...]:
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
    effects = [worth for _, worth in priced_effects(c, p, s)]
    gain = user_benefit + user_urgency + character_benefit + max(0.0, attitude) + sum(v for v in effects if v > 0)
    standing_share = p.pride * STANDING_LOSS[c.standing]
    say_share = autonomy * max(SAY_LOSS[c.whose_say], c.autonomy_cost)
    return (
        ("user_benefit", user_benefit),
        ("user_urgency", user_urgency),
        ("character_benefit", character_benefit),
        ("user_cost", -0.6 * kindness * c.user_cost),
        ("character_cost", -c.character_cost),
        ("personal_attitude", attitude),
        ("company", _company(c, p, s, r)),
        ("authored_values", sum(effects)),
        ("standing", -standing_share * (STANDING_PRICE + gain)),
        ("whose_say", -say_share * (SAY_PRICE + gain * (1 - standing_share))),
        ("effort", -c.effort * (0.35 + 1 - p.patience) / (s.energy + 0.15)),
        ("uncertainty", -_unsure(c) * (1 - 0.5 * s.certainty) * (0.3 + 0.6 * p.value("honesty"))),
        ("risk", -c.risk * (0.2 + 0.8 * autonomy)),
        ("interaction_cost", -(r.h * (0.2 + p.pride) + r.r * (1.2 - p.patience)) * (0.25 + c.effort) * (0.7 + 0.6 * s.arousal)),
        ("competing_interests", -c.effort * (
            (0.0 if set(c.evidence_refs) & set(s.opportunity_refs) else s.opportunity_cost)
            + (0.0 if set(c.evidence_refs) & set(s.commitment_refs) else 0.5 * s.commitments)
            + 0.3 * s.resolution)),
    )


def proposal_terms(proposal: SelfProposal, personality: Personality, state: DecisionState) -> tuple[tuple[str, float], ...]:
    """Same resource price as user work, without social-service benefits.

    A pursuit does not pay the cost of displacing itself a second time.
    Its forgone alternative is accounted for by joint optimization.
    """
    return (
        ("character_benefit", 1.3 * proposal.character_value + proposal.urgency),
        ("character_cost", -proposal.character_cost),
        ("effort", -proposal.effort * (0.35 + 1 - personality.patience) / (state.energy + 0.15)),
        ("uncertainty", -proposal.uncertainty * (1 - 0.5 * state.certainty)
         * (0.3 + 0.6 * personality.value("honesty"))),
    )


def resentment(p: Personality, r: RelationshipDynamics) -> float:
    """How much the character holds against a person: injury by its pride, grievance by its
    impatience, and a developed aversion. Zero where nothing was done to it."""
    return r.h * (0.3 + p.pride) + r.r * (1.2 - p.patience) + 0.5 * p.aversion


def closeness(p: Personality, trust: float, bonding: float) -> float:
    """What there is between the character and a person: trust and bonding by its loyalty, and a developed affinity."""
    return 0.5 * (trust + bonding) * (0.4 + 0.6 * p.value("loyalty")) + 0.5 * p.affinity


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


def component_stake(c: RequestComponent, perception: Perception) -> float:
    """What one part of the message puts at stake for the character if it answers openly.

    The reading's estimate for that part, and never more than how far the
    matter touches the character itself (the reading's
    ``personal_significance``): what does not concern it holds nothing of its
    own to conceal, whatever a reader says answering would cost.
    """
    return min(c.disclosure_cost, perception.personal_significance)


def openness_stake(components: tuple[RequestComponent, ...], perception: Perception) -> float:
    """What the character stands to lose this turn by being open: the most any part puts at stake."""
    return max((component_stake(c, perception) for c in components), default=0.0)


def openness_terms(p: Personality, s: DecisionState, r: RelationshipDynamics,
                   stake: float) -> dict[str, tuple[tuple[str, float], ...]]:
    """What holding back and misleading are each worth against being open, term by term.

    Every gain is in proportion to the stake, so with nothing at stake there
    is nothing to gain and the character is open.

    * ``stake``: what the truth coming out would cost the character, worth
      more the less it trusts this person.
    * ``pride``: the same stake as a proud character feels it.
    * ``resentment``: injury and grievance toward this person, and a developed
      aversion, which make it less willing to give up what is at stake.
    * ``honesty``: its honesty value. It takes a share of the three gains
      above (half for holding back, all of them for misleading) and has a
      price of its own. At honesty 1 a lie gains nothing and only costs.
    * ``closeness``: trust in and bonding with this person, by its loyalty,
      and a developed affinity: being closed with someone close costs.
    * ``concealment``: a fixed price.

    Nothing here knows what the subject is. Being an AI, a view, a reason or a
    feeling are all priced the same way.
    """
    distrust = 1 - s.trust
    resent = resentment(p, r)
    near = closeness(p, s.trust, s.bonding)
    honesty = p.value("honesty")
    terms = {}
    for option, (base, guarded, proud, held, share, price, close, fixed) in OPENNESS_PRICES.items():
        gains = (("stake", stake * (base + guarded * distrust)), ("pride", proud * p.pride * stake),
                 ("resentment", held * resent * stake))
        terms[option] = gains + (
            ("honesty", -honesty * (share * sum(v for _, v in gains) + price)),
            ("closeness", -close * near),
            ("concealment", -fixed),
        )
    return terms


def never_misleads_above() -> float:
    """The honesty value above which no character misleads, whatever its state, its stake and its draw.

    A lie is worth at most ``(1 - honesty) * G - honesty * price - fixed`` plus
    the largest random amount, with ``G`` every gain at its largest. That is
    below zero for every honesty above the value returned.
    """
    base, guarded, proud, resent, _, price, _, fixed = OPENNESS_PRICES["mislead"]
    most = base + guarded + proud + resent * _RESENTMENT_MAX
    return (most - fixed + MAX_NOISE) / (most + price)


def decide(
    personality: Personality, state: DecisionState, relationship: RelationshipDynamics,
    perception: Perception, components: tuple[RequestComponent, ...], *,
    character_seed: int, relationship_id: str, turn_id: str,
    soul_version: int = 2, noise: float | None = None, scope: str = "user",
    proposals: tuple[SelfProposal, ...] = (), draw: tuple[float, ...] | None = None,
    draw_source: str = "", with_openness: bool = True,
) -> TurnDecision:
    """Exactly maximize the bounded quadratic objective over <=8 atomic grants.

    Each fixed grant allocation has a closed-form continuous optimum. Reported
    willingness compares the best feasible allocation with/without each grant;
    no emotion labels, counters or discrete social ladder enter the objective.

    ``noise`` is the bound of the random element; left out, it follows from the
    character's spontaneity and arousal (:func:`noise_bound`). ``draw`` is the
    random element itself (:func:`draw_size` numbers in [-1, 1]); left out, it
    is derived from the turn seed. A decision run again on its own recorded
    inputs, bound and draw is the same decision. A draw without the two
    openness numbers (one kept before openness was chosen here) is accepted,
    and openness then has no random element.

    Openness is chosen last and separately: the grants, the stance and the
    intention are the same whichever openness is chosen. ``with_openness``
    False leaves it out altogether, which is how a decision recorded before
    openness existed is run again.
    """
    if len(components) > MAX_COMPONENTS or len({c.id for c in components}) != len(components):
        raise ValueError("Expected at most eight uniquely identified components")
    if len(proposals) > MAX_PROPOSALS or len({p.id for p in proposals}) != len(proposals):
        raise ValueError("Too many or duplicate conversational proposals")
    if any(not set(p.instead_of).issubset({c.id for c in components}) for p in proposals):
        raise ValueError("An alternative must reference current request components")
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
    seed = turn_seed(character_seed, relationship_id, turn_id)
    size = draw_size(len(components), len(proposals))
    if draw is None:
        draw, draw_source = seeded_draw(seed, size), "seed"
    else:
        draw = tuple(draw)
        if len(draw) not in (size, size - OPENNESS_DRAWS) or any(isinstance(u, bool) or not isinstance(u, (int, float))
                                    or not math.isfinite(u) or not -1 <= u <= 1 for u in draw):
            raise ValueError("A draw holds one finite number in [-1, 1] per stance act, component and proposal")
        draw_source = draw_source or "supplied"
    jitter = [noise * u for u in draw]
    open_jitter = jitter[size - OPENNESS_DRAWS:] or [0.0] * OPENNESS_DRAWS
    own_jitter = {proposal.id: jitter[STANCE_ACTS + len(components) + i] for i, proposal in enumerate(proposals)}
    kindness = p.value("kindness")
    exposure = perception.target_probability * perception.hostile_intent * perception.intensity
    linear = (
        0.3 + 0.5 * kindness + 0.3 * p.curiosity + 0.35 * (s.trust + s.bonding)
        - r.h * (0.7 + 0.8 * p.pride) - r.r * (1.8 - p.patience)
        - 0.6 * (1 - s.energy) - 0.45 * s.opportunity_cost + 0.35 * (p.affinity - p.aversion),
        (r.h + r.r + 2.5 * exposure) * (p.pride + p.assertiveness) - 0.25 * (1 - p.assertiveness),
        p.forgiveness * (0.15 + s.trust + s.bonding + perception.repair_credibility * perception.repair_relevance)
        - r.r * (1 - p.forgiveness),
        (1 - s.energy) + 0.3 * r.r + 0.3 * s.opportunity_cost,
        0.8 * p.bluntness + 0.5 * p.assertiveness + r.h * (0.3 + 0.6 * p.pride) - 0.4 * p.calm,
        0.65 * kindness + 0.6 * s.bonding + 0.4 * s.valence
        - (r.h + exposure) * (0.5 + p.pride) - 0.5 * r.r + 0.35 * (p.affinity - p.aversion),
    )
    curvature = (1.5, 0.8 + 0.5 * (1 - p.assertiveness), 1.5, 1.2, 1.4, 1.5)
    inertia = 0.12 + 0.35 * p.patience
    names = tuple(Stance.__dataclass_fields__)
    previous = tuple(getattr(r.previous_stance, name) for name in names)
    terms = [_component_terms(c, p, s, r) for c in components]
    reluctance = 1 - 0.5 * (p.assertiveness + p.curiosity)
    asked = sum(1.0 if c.kind == "task" else c.user_value for c in components)
    closing = 1.0 if any(proposal.kind == "close" for proposal in proposals) else 0.0
    floor = -(FLOOR_PRICE * reluctance * (1 - perception.affiliation ** 2 + closing) + ASKED_PRICE * kindness * asked)
    allocations = []
    own_terms = {p.id: proposal_terms(p, personality, state) for p in proposals}
    for grants, intention in itertools.product(itertools.product((False, True), repeat=len(components)), (None, *proposals)):
        if any(g and not c.feasible for g, c in zip(grants, components)):
            continue
        if intention and any(g and c.id in intention.instead_of for g, c in zip(grants, components)):
            continue
        if intention and intention.kind in UNSPOKEN and any(grants):
            continue
        effort = sum(c.effort for g, c in zip(grants, components) if g)
        effort += intention.effort if intention else 0.0
        if intention and intention.kind != "rest" and effort > s.energy:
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
        social_terms += (("shared_effort_cost", -0.12 * effort ** 2 / (s.energy + 0.15)),)
        score = sum(v for _, v in social_terms)
        score += sum(sum(v for _, v in terms[i]) + jitter[STANCE_ACTS + i] for i, grant in enumerate(grants) if grant)
        room = 0.0
        if intention:
            if intention.kind in OWN_SUBJECT and not wake:
                room = -LISTENER_ROOM * kindness * sum(c.user_value * c.effort for c in components) + floor
            score += sum(v for _, v in own_terms[intention.id]) + own_jitter[intention.id] + room
        allocations.append((score, grants, stance, social_terms, intention, room))
    best = max(allocations, key=lambda item: item[0])
    chosen = []
    for i, c in enumerate(components):
        yes = [a[0] for a in allocations if a[1][i]]
        no = max(a[0] for a in allocations if not a[1][i])
        grant_utility = max(yes) if yes else None
        margin = grant_utility - no if grant_utility is not None else 0.0
        willingness = 1 / (1 + math.exp(-max(-700.0, min(700.0, margin / 0.4)))) if yes else 0.0
        chosen.append(ComponentDecision(c, best[1][i], willingness, margin, grant_utility, no,
                                        terms[i] + ((NOISE_TERM, jitter[STANCE_ACTS + i]),)))
    stance = Stance(**dict(zip(names, best[2])))
    selected = best[4]
    silent = not any(best[1]) and stance.engagement == 0 and (selected is None or selected.kind in UNSPOKEN)
    openness, open_worth, concealing, covers = OPENNESS[0], (), (), ()
    if with_openness:
        staked = tuple(c.id for c in components if component_stake(c, perception) > 0)
        stake = openness_stake(components, perception)
        # The random amount is in proportion to the stake, like every gain: where little of the
        # character's own is touched, chance alone cannot make it conceal.
        concealing = tuple((option, option_terms + ((NOISE_TERM, open_jitter[i] * stake),)) for i, (option, option_terms)
                           in enumerate(openness_terms(p, s, r, stake).items()))
        open_worth = ((OPENNESS[0], 0.0),
                      *((option, sum(v for _, v in option_terms)) for option, option_terms in concealing))
        # Being open is kept unless another option is worth more. With nothing at stake there is
        # nothing to conceal, and a reply that says nothing conceals nothing.
        if staked and not silent:
            openness = max(open_worth, key=lambda item: item[1])[0]
        covers = staked if openness != OPENNESS[0] else ()
    return TurnDecision(POLICY_VERSION, soul_version, turn_id, seed, p, s, r, perception,
                        stance, tuple(chosen), best[0],
                        tuple((tuple(c.id for g, c in zip(a[1], components) if g), a[0])
                              for a in sorted(allocations, key=lambda item: item[0], reverse=True)),
                        best[3], noise, silent, scope,
                        tuple(proposals), selected,
                        tuple((proposal.id, max((a[0] for a in allocations if a[4] == proposal), default=None)) for proposal in proposals),
                        own_terms[selected.id] + (
                            ("taking_the_floor", floor if selected.kind in OWN_SUBJECT and not wake else 0.0),
                            ("listener_room", best[5] - (floor if selected.kind in OWN_SUBJECT and not wake else 0.0)),
                            (NOISE_TERM, own_jitter[selected.id]))
                        if selected else (),
                        draw=draw, draw_source=draw_source, openness=openness,
                        openness_utilities=open_worth, openness_contributions=concealing,
                        openness_covers=covers)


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
