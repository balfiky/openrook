"""A document, letter, or skill the owner offers: the character decides whether to read it.

Nothing is digested when something is offered. This is the character's own decision, in its
own scope, made by ``core.willingness.decide`` like any other: the offer is one request
component priced from the character's state, its standing with the owner, and what reading
would cost it. There is no option kind for it in the willingness module; an offer is an
ordinary component, as the character's independent activity is. The decision is committed, and
its entry (kind ``own_activity``) is written to the study log, before anything is read.

- Granted: it is read through the same digestion as any document
  (``LifeHistoryStore.read_offer``): it is data, the digest may form views from it, and only
  grounded ``self_updates`` through the fast and slow lanes can change the character. Nothing is
  written straight from the text. A reading no model could do is tried again later, a bounded
  number of times, like other undigested material.
- Declined: nothing is digested. The text stays, and can be offered again.

The price. Nothing here reads the words of what is offered. What stands behind each number:

- ``user_value`` 0.3: the owner offers and asks nothing, so it is worth some to the owner but
  well below a request.
- ``character_value`` 0.35: what it would be worth to the character is not known before it reads
  it, so this is a modest prior, not a judgement of the text. ``decide`` adds the character's own
  curiosity, energy, trust, injury and pride around it.
- ``uncertainty`` 0.6 and ``confidence`` 0.4: the content is unseen.
- ``effort`` 0.1 to 0.6, by length alone: the length in characters over 100000, so a long text
  costs more of its energy and attention than a short one.

Which relationship. The character's standing with the owner enters only when that relationship
exists: the caller names the person (the browser's own chat id, or the owner's Telegram id) and
the relationship must already have a ledger. Otherwise ``relationship=False`` and the decision
is made with no relationship at all (the neutral one, no person profile, and nothing written to
any ledger); the record says which was used.

Stable draw. The same offer made again to the same self (same revision), mood and relationship
state gets the same answer: the random element comes from the turn seed, which names the offer
and that state. A changed self, mood or relationship gives another seed, and may give another
answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
from types import SimpleNamespace
from typing import Any

from core.clock import clock as time
from core.inference import generate, inference_turn
from core.memory.relationship import NullRelationshipMemory
from core.types import AppraisalFrame
from core.willingness import (
    LEGACY_STATE_VERSION, STATE_VERSION, RelationshipDynamics, RequestComponent, commit_relationship,
)
from pipeline.types import DebugState, _TurnState
from runtime.life_history import LifeHistoryStore

READ = "read_document"
OFFER_PRICE = {"user_value": 0.3, "character_value": 0.35, "uncertainty": 0.6, "confidence": 0.4}
LENGTH_SCALE = 100_000
log = logging.getLogger(__name__)


def offer_component(offer: dict[str, Any]) -> RequestComponent:
    effort = round(0.1 + 0.5 * min(1.0, float(offer.get("char_count") or 0) / LENGTH_SCALE), 3)
    kind = offer.get("kind")
    if kind == "letter":
        what = "the letter the owner wrote to it"
    elif kind == "skill":
        what = f"the skill offered by the owner: {offer['title']}"
    else:
        what = f"the document offered by the owner: {offer['title']}"
    return RequestComponent(READ, f"Read {what}", effort=effort, evidence_refs=(f"offer:{offer['id']}",), **OFFER_PRICE)


def state_key(st: Any, developing_self: dict[str, Any], mood: dict[str, Any]) -> str:
    """What the self, its mood and its relationship are, rounded, as one short key."""
    dynamics = st.dynamics
    state = {"revision": developing_self.get("revision"),
             "mood": {name: round(float(value), 2) for name, value in sorted(mood.items())
                      if isinstance(value, (int, float)) and not isinstance(value, bool)},
             "injury": [round(dynamics.h, 2), round(dynamics.r, 2)],
             "trust": round(st.person.trust, 2) if st.person else None}
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:12]


def consider_offer(pipeline: Any, user_id: str, offer_id: int, *, relationship: bool = True) -> dict[str, Any]:
    """One decision about one offer, and the reading when it is granted."""
    config = pipeline._runtime_config
    if config is None or getattr(config, "research_mode", False):
        return {"offer_id": offer_id, "decided": "unavailable", "reason": "research" if config else "no_config"}
    pipeline.complete_pending_thought()
    pipeline.complete_pending_lie_capture()
    pipeline.complete_pending_development()
    pipeline._ensure_bound_user(user_id)
    with LifeHistoryStore(config) as store:
        offer = store.get_offer(offer_id, with_text=False)
    calls: list = []
    with inference_turn(calls, research=False, max_calls=3,
                        request_timeout_seconds=getattr(config, "llm_request_timeout_seconds", None),
                        auxiliary_timeout_seconds=getattr(config, "llm_auxiliary_timeout_seconds", None),
                        auxiliary_cooldown_seconds=getattr(config, "llm_auxiliary_cooldown_seconds", 30.0),
                        thought_output_tokens=getattr(config, "llm_thought_max_output_tokens", None)):
        if relationship:
            return _decide_and_read(pipeline, user_id, offer, config, known=True)
        kept = pipeline.relationship_memory
        pipeline.relationship_memory = NullRelationshipMemory()    # nothing is written to any ledger
        try:
            return _decide_and_read(pipeline, user_id, offer, config, known=False)
        finally:
            pipeline.relationship_memory = kept


def _decide_and_read(pipeline: Any, user_id: str, offer: dict[str, Any], config: Any, *, known: bool) -> dict[str, Any]:
    kind = offer.get("kind")
    label = "A letter" if kind == "letter" else ("A skill" if kind == "skill" else "A document")
    debug = DebugState(user_message="[offered skill]" if kind == "skill" else "[offered document]", user_id=user_id)
    if getattr(pipeline, "_research_mode", False):
        debug._research_mode = True
    st = _TurnState(user_message=f"{label} offered by the owner: {offer['title']}",
                    user_id=user_id, debug=debug)
    st.self_prof = pipeline.self_profile.get_profile()
    st.appraisal = AppraisalFrame()
    # A ledger with no turn in it is not a relationship.
    known = known and pipeline.relationship_memory.load_dynamics(user_id)[1] > 0
    if known:
        st.person = pipeline.person_profiles.get_or_create(user_id)
        pipeline._refresh_relationship_state(user_id)
        st.dynamics = pipeline._dynamics
    else:
        rel_ver = LEGACY_STATE_VERSION if getattr(pipeline, "_research_mode", False) else STATE_VERSION
        st.person, st.dynamics = None, RelationshipDynamics(schema_version=rel_ver)
    pipeline._turn_index += 1
    st.appraisal.request_components = (offer_component(offer),)
    st.life_history_context = pipeline._load_life_history_context()
    pipeline._capture_developing_self(st)
    st.turn_id = f"offer:{offer['id']}:{state_key(st, st.developing_self, pipeline.engine.snapshot())}"
    pipeline._commit_turn_decision(st, scope="self", seeded=True)
    decision = st.turn_decision
    pipeline._last_decision = decision
    pipeline._dynamics = commit_relationship(decision)
    pipeline.relationship_memory.save_dynamics(user_id, pipeline._dynamics, pipeline._turn_index)
    chosen = next(item for item in decision.components if item.component.id == READ)
    which = {"used": "existing" if known else "none", "user_id": user_id if known else ""}
    summary = {"turn_id": decision.turn_id, "willingness": round(chosen.willingness, 4),
               "margin": round(chosen.margin, 4), "granted": chosen.granted, "study_entry": st.study_entry,
               "relationship": which}
    skill_id = str((offer.get("metadata") or {}).get("skill_id") or "")
    record: dict[str, Any] = {"offer": {"id": offer["id"], "kind": offer["kind"], "title": offer["title"],
                                        "char_count": offer["char_count"], "times_offered_before": offer["times_offered"],
                                        **({"skill_id": skill_id} if skill_id else {})},
                              "relationship": which}
    result: dict[str, Any] = {"offer_id": offer["id"], **summary}
    reach = pipeline._learning_context(include_relationship=known)
    with LifeHistoryStore(config, reach=reach) as store:
        if not chosen.granted:
            store.record_offer_decision(offer["id"], {**summary, "decided": "declined", "at": time.time()})
            debug.delivery_outcome = "declined"
            result["decided"] = "declined"
        else:
            backend = SimpleNamespace(backend=pipeline._llm_backend, generate=lambda system, user: generate(
                pipeline._llm_backend, "document_reading", system, user, optional=True))
            read = store.read_offer(offer["id"], llm_client=backend, source_person=reach.source_person)
            development = read.get("development") or {}
            store.record_offer_decision(offer["id"], {**summary, "decided": "read", "at": time.time(), "read": read["read"],
                                                      "status": read["status"],
                                                      "experience_id": (read.get("experience") or {}).get("id")})
            if read["status"] == "read_pending":
                pipeline._development_backlog = True      # tried again with the other undigested material
            record["document_reading"] = {"read": read["read"], "status": read["status"], "development": development}
            debug.delivery_outcome = "read" if read["read"] else "read_unavailable"
            result.update(decided="read", read=read["read"], status=read["status"], development=development)
    debug.modulator_snapshot = pipeline.engine.snapshot()
    pipeline._study_complete(st, {**pipeline._own_activity_record(st, "", debug.delivery_outcome), **record})
    return result
