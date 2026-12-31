"""Consolidated personality, with an immutable birth and auditable evidence.

This module proposes no actions and generates no dialogue. The Life History
transaction owns its writes; willingness remains the only choice owner.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable

from config.loader import DEFAULT_SELF_PRESERVATION, SoulConfig
from core.clock import clock as time
from core.perception import backs_claim, quoted_run
from runtime.learning_reach import TIE_FIELDS, combine


NUMERIC_DOMAINS = {"traits", "dispositions", "values", "drives"}
RECORD_DOMAINS = {"opinions", "interests", "preferences", "attitudes", "style"}
# Two speeds. What the character is at its core moves slowly; what it thinks,
# cares about, likes and how it talks can form from one experience.
SLOW_DOMAINS, FAST_DOMAINS = NUMERIC_DOMAINS, RECORD_DOMAINS
NEW = "new"            # a digest's answer for something that is none of the shown records
SLOW_STEP = 0.03       # the most a slow number moves on one experience that touches nothing the character holds
# One experience that hits a nerve (round G1): how much further it can reach, by its resonance and
# the character's open-mindedness (runtime/learning_reach.py). Resonance 0 leaves the slow lane as before.
SLOW_REACH = 0.12      # what full resonance adds to the ceiling of one step, scaled by 0.35 + 0.65 * openness
GATE_REACH = 0.9       # what full resonance adds toward passing the wait for a second experience, by 0.5 + 0.5 * openness
# Structural bound: one text cannot invert an authored temperament. No experience moves a core
# number by more than this, whatever it touched and however open the character is.
SLOW_CEILING = 0.15
# Two dampers on what resonance adds, both from state (round G1 follow-up). Getting used to it: a
# source (a record's id, or a person) that has already enlarged a step on a core number is felt less
# on that number until it fades. A full 0.15 step makes the level 1.0, so the same source adds nothing
# more to that number; the level halves every three days of wall time (0.5 after 3 days, 0.25 after 6).
# Pull back to its authored self: what resonance adds is scaled by ``1 - displacement / PULL_RANGE``
# for a step away from birth. Plain numbers: the first nerve hit (displacement 0) adds in full, up to
# 0.12 above the ordinary 0.03; after 0.15 of displacement it adds half (at most 0.06); at 0.30 nothing.
# A step back toward birth is not resisted.
# The same pull acts on ordinary development (resonance 0): an ordinary step away from birth is
# multiplied by ``exp(-displacement / PULL_RANGE)``, so each step gets harder the further the number
# already is, with no hard stop. Plain numbers (``calm`` authored at 0.8, one separate sitting per
# step, same side, full certainty; the first sitting waits for a second): with an ordinary step of the
# full 0.03 (influence 0.5 or more) thirty sittings end near 0.39 and a hundred near 0.08 (before this,
# 0.0 after thirty); with the step of 0.025 that the live influence rule gives a preset in
# ``python3 -m openrook_tools.learning_sim``, thirty end near 0.43 and a hundred near 0.13.
HABITUATION_HALF_LIFE_SECONDS = 3 * 24 * 3600.0
PULL_RANGE = 0.30
FAST_FIRST = 0.25      # confidence of a record one fully certain experience creates
FAST_REPEAT = 0.35     # share of what is left to full confidence that one more experience closes
FAST_COUNTER = 0.30    # confidence one fully certain experience against a record takes away
FAST_REMOVE = 0.05     # a record weakened to this is removed
SLOW_COUNTS_AS = 0.25  # what one slow step adds to the change gathered since the last self-description
DESCRIPTION_AFTER = 2.0   # gathered change after which the character describes itself again
SITTING_SHARE = 1.0       # the most one sitting adds to that gathered change
AUTHORED_SITTINGS = 4     # an authored record stands as if this many sittings were behind it
BOUNDARY_SHARE = 1 / 3    # share of its boundaries one self-description may change, at full gathered change
DESCRIPTION_CHARS, BOUNDARY_CHARS, BOUNDARY_COUNT = 2000, 400, 16
OBSERVATIONS = {"experience", "observed_outcome", "interaction"}
LEANING_DOMAINS = {"preferences", "attitudes", "style"}   # records whose weight points one way or the other
# The field that says what a record holds, per domain. It can be reworded by evidence.
CONTENT_FIELD = {"opinions": "proposition", "interests": "description", "preferences": "description",
                 "attitudes": "description", "style": "description"}


def standing(strength: float, sittings: float) -> float:
    """How established a record is, in [0, 1): how strong it is, and how many separate
    sittings stand behind it. An experience against the record takes this share less."""
    sittings = max(0.0, sittings)
    return bound(strength) * sittings / (sittings + 1)


def slow_gate(weight: float, resonance: float, openness: float, elasticity: float = 1.0) -> float:
    """What a slow-lane observation brings to the wait for a second experience: its same-side
    evidence weight, and what its resonance adds for a character this open (less the further the
    number already is from its authored value, ``elasticity``). Passed above 1.0."""
    return weight + GATE_REACH * resonance * (0.5 + 0.5 * openness) * elasticity


def slow_cap(resonance: float, openness: float, elasticity: float = 1.0) -> float:
    """The ceiling of one slow step: ``SLOW_STEP`` when nothing held was touched, up to
    ``SLOW_CEILING`` for an open character struck on a raw nerve. ``elasticity`` scales only the
    part above ``SLOW_STEP``."""
    return min(SLOW_CEILING, SLOW_STEP + SLOW_REACH * resonance * (0.35 + 0.65 * openness) * elasticity)


def pull_back(current: float, birth: float, side: int) -> tuple[float, float]:
    """``(displacement, elasticity)`` for a step on a core number: how far it is from its authored
    value, and how much of what resonance adds it lets through. 1 at birth, 0 at ``PULL_RANGE``; a
    step toward birth (``side`` is +1 to raise, -1 to lower) is not resisted."""
    displacement = abs(current - birth)
    if side * (current - birth) < 0:
        return displacement, 1.0
    return displacement, max(0.0, 1.0 - displacement / PULL_RANGE)


def ordinary_pull(current: float, birth: float, side: int) -> float:
    """What the ordinary step (the one resonance 0 would take) keeps of its size: ``exp(-d / PULL_RANGE)``
    for a step that moves the number further from birth, 1 at birth and for a step toward it."""
    displacement = abs(current - birth)
    if side * (current - birth) < 0:
        return 1.0
    return math.exp(-displacement / PULL_RANGE)


def slow_rate(cap: float, certainty: float, influence: float) -> float:
    """How far one slow step may go at this certainty and influence, within its ceiling."""
    return min(cap, 0.04 * (cap / SLOW_STEP) * certainty * (0.5 + 0.5 * bound(influence)))


def record_id(domain: str, key: str) -> str:
    """A short stable id for one record, to show to digestion and take back."""
    return f"{domain}-" + hashlib.sha256((domain + "\x00" + key).encode()).hexdigest()[:8]


def _direction(proposal: dict) -> int:
    return 1 if number(proposal.get("delta", 0.1)) >= 0 else -1


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def bound(value: float, lower: float = 0.0) -> float:
    return max(lower, min(1.0, value))


def birth_state(soul: SoulConfig | dict) -> dict:
    """No implicit trait, value, drive, taste, opinion or style is supplied."""
    payload = asdict(soul) if is_dataclass(soul) else copy.deepcopy(soul)
    if (
        not isinstance(payload.get("self_preservation"), bool)
        and payload.get("self_preservation") == DEFAULT_SELF_PRESERVATION
    ):
        payload.pop("self_preservation", None)
    preferences = {}
    for field, sign in (("likes", 1.0), ("dislikes", -1.0)):
        for subject in payload.get(field, []):
            preferences[subject] = {"subject": subject, "weight": sign, "confidence": 1.0,
                                    "context": "", "reasons": [], "evidence_refs": ["birth"]}
    style = {key: {"description": payload[key], "weight": 1.0, "confidence": 1.0,
                   "reasons": [], "evidence_refs": ["birth"]}
             for key in ("voice", "relational_stance") if payload.get(key)}
    # Authored starting interests and opinions become the first records of the same
    # structures later development writes. Nothing is added to what was authored.
    interests = {}
    for item in payload.get("interests") or []:
        why = item.get("why", "")
        interests[item["topic"]] = {
            "subject": item["topic"], "description": why, "weight": item["weight"], "confidence": 1.0,
            "questions": list(item.get("questions", [])), "reasons": [why] if why else [],
            "evidence_refs": ["birth"]}
    opinions = {}
    for item in payload.get("opinions") or []:
        opinions[item["topic"]] = {
            "proposition": item["view"], "confidence": item["confidence"],
            "reasons": list(item.get("reasons", [])), "evidence_refs": ["birth"]}
    extra = {}
    if "spontaneity" in payload:
        extra["spontaneity"] = payload["spontaneity"]
    if "self_preservation" in payload:
        extra["self_preservation"] = payload["self_preservation"]
    if payload.get("meanings"):
        extra["meanings"] = dict(payload["meanings"])
    return {
        **extra,
        "schema_version": 1, "revision": 0, "birth_hash": fingerprint(payload),
        "name": payload.get("name", ""), "identity": payload.get("identity", ""),
        "character_seed": payload.get("character_seed", 0),
        "boundaries": payload.get("boundaries", []), "growth_policy": payload.get("growth_policy", ""),
        "traits": dict(payload.get("initial_traits", {})),
        "dispositions": dict(payload.get("dispositions", {})),
        "values": dict(payload.get("core_values", {})),
        "drives": {name: {"value": value, "baseline": value, "birth_baseline": value}
                   for name, value in payload.get("drives", {}).items()},
        "opinions": opinions, "interests": interests, "preferences": preferences, "attitudes": {}, "style": style,
    }


def newest(items: Iterable[str], size: int, born: Iterable[str] = ()) -> list[str]:
    """The newest ``size`` of a record's items, each once and oldest first.

    What the record was born with (``born``) is never among those dropped, wherever
    it stands: what came later gives way to it, all but the newest.
    """
    items, born = list(dict.fromkeys(items)), frozenset(born)
    room = max(1, size - sum(item in born for item in items))
    kept = [item for item in items if item not in born][-room:]
    return [item for item in items if item in born or item in kept]


def project_self(state: dict, person_id: str = "") -> dict:
    """A detached per-turn snapshot. Other people's attitudes stay private."""
    result = copy.deepcopy(state)
    attitudes = result["attitudes"]
    result["attitudes"] = {person_id: attitudes[person_id]} if person_id in attitudes else {}
    return result


def project_changes(rows: list[dict], person_id: str = "") -> list[dict]:
    """The changes of the self as a turn with this person is given them (``change_for_prompt``). What a record
    ``was`` before it was given up is told where the record itself would be (:func:`project_self`): an attitude
    toward somebody else stays private."""
    def told(domain: str, subject: str) -> bool:
        return subject in project_self({"attitudes": {}, domain: {subject: None}}, person_id)[domain]
    return [row if told(row.get("domain", ""), row.get("subject", "")) else _without_what_it_was(**row) for row in rows]


def _without_what_it_was(*, was: Any = None, **kept: Any) -> dict:
    del was
    return kept


def soul_from_self(state: dict) -> SoulConfig:
    """Compatibility for consumers of the old soul shape; never reload YAML."""
    style = state.get("style", {})
    preferences = state.get("preferences", {})
    return SoulConfig(
        name=state.get("name", ""), identity=state.get("identity", ""),
        character_seed=state.get("character_seed", 0),
        voice=style.get("voice", {}).get("description", ""),
        relational_stance=style.get("relational_stance", {}).get("description", ""),
        boundaries=list(state.get("boundaries", [])), growth_policy=state.get("growth_policy", ""),
        core_values=dict(state.get("values", {})), initial_traits=dict(state.get("traits", {})),
        dispositions=dict(state.get("dispositions", {})),
        drives={k: v["value"] for k, v in state.get("drives", {}).items()},
        likes=[k for k, v in preferences.items() if v.get("weight", 0) > 0],
        dislikes=[k for k, v in preferences.items() if v.get("weight", 0) < 0],
        **({"self_preservation": state["self_preservation"]} if "self_preservation" in state else {}),
        **({"spontaneity": state["spontaneity"]} if "spontaneity" in state else {}),
        meanings=dict(state.get("meanings", {})),
    )


class DevelopingSelf:
    """A small materialized view and its evidence, in the Life History DB."""

    def __init__(self, connection: sqlite3.Connection, *, preserve_legacy_drive_priors: bool = False):
        self.conn = connection
        self.preserve_legacy_drive_priors = preserve_legacy_drive_priors
        self.last_steps: list[dict] = []

    def initialize(self, soul: SoulConfig | dict, *, legacy: bool = False) -> None:
        self.conn.execute("""CREATE TABLE IF NOT EXISTS developing_self (
            id INTEGER PRIMARY KEY CHECK (id = 1), birth_json TEXT NOT NULL,
            state_json TEXT NOT NULL, provenance_json TEXT NOT NULL)""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS self_evidence (
            id INTEGER PRIMARY KEY, experience_id INTEGER NOT NULL,
            domain TEXT NOT NULL, subject TEXT NOT NULL, fingerprint TEXT NOT NULL,
            material_hash TEXT NOT NULL, proposal_json TEXT NOT NULL, weight REAL NOT NULL,
            UNIQUE(domain, subject, fingerprint), UNIQUE(domain, subject, material_hash))""")
        if self.conn.execute("SELECT 1 FROM developing_self WHERE id = 1").fetchone():
            return
        payload = asdict(soul) if is_dataclass(soul) else copy.deepcopy(soul)
        source = "setup_soul"
        genesis = self.conn.execute("SELECT id, created_at, source_hash, payload_json FROM genesis_provenance WHERE source_kind = 'soul_yaml' ORDER BY id LIMIT 1").fetchone()
        if legacy:
            if genesis and json.loads(genesis["payload_json"]):
                payload = json.loads(genesis["payload_json"])
                source = "legacy_genesis"
            else:
                source = "migration_configuration_birth_unavailable"
        if (
            not isinstance(payload.get("self_preservation"), bool)
            and payload.get("self_preservation") == DEFAULT_SELF_PRESERVATION
        ):
            payload.pop("self_preservation", None)
        state = self._legacy_state(payload) if legacy else birth_state(payload)
        self.conn.execute("INSERT INTO developing_self VALUES (1, ?, ?, ?)", (
            json.dumps(payload, sort_keys=True), json.dumps(state, sort_keys=True),
            json.dumps({"source": source, "birth_hash": fingerprint(payload),
                        "genesis_record_id": genesis["id"] if genesis else None,
                        "genesis_recorded_at": genesis["created_at"] if genesis else None,
                        "genesis_source_hash": genesis["source_hash"] if genesis else None,
                        "legacy_drive_states": [dict(row) for row in self.conn.execute("SELECT * FROM drive_states")] if legacy else [],
                        "legacy_traits": "replayed with evidence bounds" if legacy else ""}),
        ))
        if legacy:
            self._migrate_traits()

    def read(self) -> dict:
        if not self._has_table("developing_self"):
            payload, _ = self._legacy_birth()
            return self._legacy_state(payload)
        row = self.conn.execute("SELECT state_json FROM developing_self WHERE id = 1").fetchone()
        return json.loads(row[0])

    def birth(self) -> dict:
        if not self._has_table("developing_self"):
            payload, provenance = self._legacy_birth()
            return {"soul": payload, "provenance": provenance}
        row = self.conn.execute("SELECT birth_json, provenance_json FROM developing_self WHERE id = 1").fetchone()
        return {"soul": json.loads(row[0]), "provenance": json.loads(row[1])}

    def _has_table(self, name: str) -> bool:
        return self.conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None

    def _legacy_birth(self) -> tuple[dict, dict]:
        row = self.conn.execute("SELECT id, source_hash, payload_json FROM genesis_provenance WHERE source_kind = 'soul_yaml' ORDER BY id LIMIT 1").fetchone() if self._has_table("genesis_provenance") else None
        payload = json.loads(row["payload_json"]) if row else {}
        return payload, {"source": "legacy_genesis_read_only" if row else "birth_unavailable_read_only",
                         "birth_hash": fingerprint(payload), "legacy_record_id": row["id"] if row else None}

    def _legacy_state(self, payload: dict) -> dict:
        """Safe view before a writable open performs migration; no invented traits."""
        state = birth_state(payload)
        if self._has_table("drive_states"):
            for row in self.conn.execute("SELECT * FROM drive_states"):
                name = row["name"]
                changes = self.conn.execute("SELECT id, delta FROM drive_changes WHERE drive_name = ? AND experience_id IS NOT NULL", (name,)).fetchall() if self._has_table("drive_changes") else []
                authored = name in state["drives"]
                if not authored and not changes and not self.preserve_legacy_drive_priors:
                    continue
                # An old hidden 0.50 is not an authored birth. Retain learned
                # deltas and their sources, without importing that extra prior.
                value = bound(number(row["value"]) if authored or self.preserve_legacy_drive_priors else sum(number(change["delta"]) for change in changes))
                state["drives"][name] = {"value": value, "baseline": value,
                    "birth_baseline": payload.get("drives", {}).get(name),
                    "evidence_refs": [f"legacy_drive_change:{change['id']}" for change in changes] or ["legacy_drive_state"]}
        if self._has_table("beliefs"):
            for row in self.conn.execute("SELECT * FROM beliefs WHERE status = 'active'"):
                state["opinions"][row["key"]] = {"proposition": row["statement"],
                    "confidence": bound(number(row["confidence"])), "reasons": [row["evidence"]] if row["evidence"] else [],
                    "evidence_refs": [f"legacy_belief:{row['id']}"]}
        return state

    def _save(self, state: dict) -> None:
        self.conn.execute("UPDATE developing_self SET state_json = ? WHERE id = 1", (json.dumps(state, sort_keys=True),))

    def shown_records(self, state: dict | None = None, person_ids: list[str] | None = None) -> list[dict]:
        """What digestion is shown, each with the id it answers with.

        Effective records of both lanes, and the slow lane's observations that
        are not effective yet (``pending``), so a second experience can say it
        is the same thing. Attitudes are shown for the people present only.
        """
        state = self.read() if state is None else state
        shown = []
        for domain in sorted(SLOW_DOMAINS):
            for key, value in state.get(domain, {}).items():
                shown.append({"id": record_id(domain, key), "domain": domain, "key": key,
                              "value": value.get("baseline") if isinstance(value, dict) else value})
            if (
                domain == "dispositions"
                and not self.preserve_legacy_drive_priors
                and "self_preservation" not in state.get(domain, {})
            ):
                shown.append({"id": record_id("dispositions", "self_preservation"),
                              "domain": "dispositions", "key": "self_preservation",
                              "value": number(state.get("self_preservation"), DEFAULT_SELF_PRESERVATION)})
        for domain in sorted(FAST_DOMAINS):
            for key, record in state.get(domain, {}).items():
                if domain == "attitudes" and person_ids is not None and key not in person_ids:
                    continue
                item = {"id": record_id(domain, key), "domain": domain, "key": key,
                        "confidence": record.get("confidence")}
                for field in ("proposition", "subject", "description", "context", "questions", "weight"):
                    if record.get(field) not in (None, "", []):
                        item[field] = record[field]
                shown.append(item)
        known = {item["id"] for item in shown}
        if self._has_table("self_evidence"):
            for row in self.conn.execute("SELECT domain, subject, proposal_json FROM self_evidence ORDER BY id DESC LIMIT 96"):
                identifier = record_id(row["domain"], row["subject"])
                if identifier in known or row["domain"] not in SLOW_DOMAINS:
                    continue
                known.add(identifier)
                proposal = json.loads(row["proposal_json"])
                shown.append({"id": identifier, "domain": row["domain"], "key": row["subject"], "pending": True,
                              "direction": _direction(proposal), "reason": proposal.get("reason", "")})
        return shown

    def answer(self, domain: str, key: str) -> str:
        """The answer a caller that already knows the exact record gives: its id, or ``new``."""
        identifier = record_id(domain, key)
        return identifier if any(item["id"] == identifier for item in self.shown_records()) else NEW

    def held(self, state: dict, domain: str, key: str) -> dict | None:
        """How a record is held now: how strong it is and how established (:func:`standing`).

        A fast record counts the separate sittings behind it as consolidation does
        (an authored one as ``AUTHORED_SITTINGS`` more). A core number has no
        sittings of its own: it stands like an authored record of its own value.
        None when nothing is held under that name (a slow observation still waiting).
        """
        if domain in SLOW_DOMAINS:
            if (domain == "dispositions" and key == "self_preservation" and key not in state.get(domain, {})
                    and not self.preserve_legacy_drive_priors):
                value = number(state.get("self_preservation"), DEFAULT_SELF_PRESERVATION)
            elif key in state.get(domain, {}):
                item = state[domain][key]
                value = number(item.get("baseline") if isinstance(item, dict) else item)
            else:
                return None
            return {"strength": bound(value), "standing": standing(value, AUTHORED_SITTINGS)}
        record = state.get(domain, {}).get(key)
        if not isinstance(record, dict):
            return None
        confidence = bound(number(record.get("confidence")))
        strength = confidence if domain == "opinions" else min(abs(number(record.get("weight"))), confidence)
        behind = 0
        if self._has_table("self_evidence"):
            columns = {row[1] for row in self.conn.execute("PRAGMA table_info(self_evidence)")}
            rows = self.conn.execute("SELECT proposal_json, experience_id, "
                                     + ("sitting" if "sitting" in columns else "NULL")
                                     + " FROM self_evidence WHERE domain = ? AND subject = ?", (domain, key)).fetchall()
            behind = len({row[2] or f"experience:{row[1]}" for row in rows if _direction(json.loads(row[0])) > 0})
        behind += AUTHORED_SITTINGS if "birth" in record.get("evidence_refs", []) else 0
        return {"strength": strength, "standing": standing(strength, behind)}

    def _migrate_traits(self) -> None:
        rows = self.conn.execute("""SELECT e.*, x.raw_excerpt FROM evolution_events e
            JOIN experience_events x ON x.id = e.experience_id
            WHERE e.domain = 'self_trait' ORDER BY e.id""").fetchall()
        for row in rows:
            metadata = json.loads(row["metadata_json"] or "{}")
            # Text without a numeric delta or an experience remains a ledger
            # observation. Do not infer numerical personality from prose.
            if "delta" not in metadata or not row["reason"] or not row["raw_excerpt"]:
                continue
            self.consolidate(row["experience_id"], [{"domain": "traits", "key": row["subject"],
                "record": self.answer("traits", row["subject"]),
                "delta": metadata["delta"], "reason": row["reason"], "confidence": row["confidence"],
                "evidence": row["raw_excerpt"], "evidence_kind": "experience"}],
                text=row["raw_excerpt"], quality=1.0, influence=0.5)

    def consolidate(self, experience_id: int, proposals: list, *, text: str,
                    quality: float, influence: float, person_ids: list[str] | None = None,
                    sources: list[str] | None = None, shown: list[dict] | None = None,
                    sitting: str | None = None, replies: list[str] | None = None,
                    reply_subjects: list[list] | None = None,
                    source_sittings: dict[int, str] | None = None,
                    allow_question_refinement: bool = False,
                    reach: list | None = None, openness: float | None = None) -> list[dict]:
        """Take grounded observations into the self, at two speeds.

        Every item says which shown record it is about (``record``: an id, or
        ``new``). An id that was not shown is rejected, never guessed, and
        nothing here compares wording. ``delta`` means one thing: positive
        supports the named record, negative counts against it. Which way a new
        taste, attitude or style tendency points is its own field (``leaning``).

        Grounding. The quote must be a run of whole words, long enough to say
        something, of one of ``sources``: what the other person said, the
        document that was read, or what a tool returned. For the fast lane it
        may instead come from ``replies``: what the character itself said, and
        delivered, in answer to something said to it in the same episode. That
        is how it responded to a real experience, which is what shows a view
        formed or an interest taken. The slow lane takes no such quote.
        Serialized state, a summary, its own description and anything it said
        with nothing before it are never quoted. A passage counts once per
        record however it is quoted again.

        No echo. ``reply_subjects`` holds, for each reply, the records
        (``self:domain:key``) its turn had chosen to speak about. Such a reply
        is no evidence for those records: it came from them. It may still count
        against one, and what somebody else said, or what it said in a turn
        that was not about the record, counts as before.

        Sittings. A sitting (one conversation from start to end, or one
        document) counts once for a record and once against it. So one sitting
        can create a tentative record or dent an established one, and no more.

        Slow lane (traits, dispositions, values, drives): more than 1.0
        evidence mass, which takes at least two sittings, and at most
        ``SLOW_STEP`` a step, when the experience touched nothing the character
        holds. ``reach`` (one entry per proposal, computed by the caller from
        live state: ``runtime/learning_reach.py``) carries each proposal's
        resonance from its own verified ties; ``openness`` is the character's
        open-mindedness. Resonance helps one experience pass the wait
        (:func:`slow_gate`) and raises the ceiling of its step
        (:func:`slow_cap`), never past ``SLOW_CEILING``. Nothing here reads
        relationship state or asks a model. Without ``reach`` (research mode)
        everything is as before, and so it is with resonance 0.

        Fast lane (opinions, interests, preferences, attitudes, style): one
        sitting creates a tentative record; each further sitting closes part
        of what is left to full confidence; a sitting against a record takes
        less the better established it is (:func:`standing`), and removes it
        only when little is left. Resonance does not touch it.

        What happened to each item is in ``last_steps``.
        """
        state = self.read()
        self._ensure_changes_table()
        now: float | None = None   # read once, and only when a slow step in ordinary mode needs it
        birth_soul: dict | None = None
        birth_records: dict | None = None   # the records that soul started, for the reasons they came with
        if reach is not None:
            self._ensure_reach_column()
            self._ensure_habituation_table()
        open_mind = bound(number(openness, 0.5))
        shown = self.shown_records(state) if shown is None else shown
        by_id = {item["id"]: (item["domain"], item["key"]) for item in shown}
        taken = set(by_id)   # ids that are already something: shown records, and what this digest creates
        raw_sources = [text] if sources is None else list(sources)
        indexed_sources = [
            (idx, source)
            for idx, source in enumerate(raw_sources)
            if isinstance(source, str) and source.strip()
        ]
        own_replies = list(zip(replies or (), reply_subjects or [()] * len(replies or ())))
        sitting = sitting or f"experience:{experience_id}"
        default_material = fingerprint(" ".join(text.casefold().split()))
        changes, steps, seen = [], [], set()
        self.last_steps = steps
        for index, raw in enumerate(proposals):
            if not isinstance(raw, dict):
                if reach is not None:
                    steps.append({"status": "rejected", "reason": "malformed_proposal", "sitting": sitting})
                continue
            domain = str(raw.get("domain", ""))
            named = str(raw.get("key", "")).strip()[:160]
            step = {"domain": domain, "key": named, "record": raw.get("record"),
                    "matched": None, "lane": "fast" if domain in FAST_DOMAINS else "slow", "status": "rejected",
                    "size": 0.0, "experience_id": experience_id, "sitting": sitting,
                    # What the digest actually gave, so a rejection can be understood later.
                    "given": sorted(str(name) for name in raw)}
            steps.append(step)
            given_reach = reach[index] if reach is not None and index < len(reach) else None
            resonance = bound(number(given_reach.get("resonance"))) if isinstance(given_reach, dict) else 0.0
            if reach is not None:
                # What this proposal's own ties came to (each with its quote and whether it stood),
                # and the open-mindedness it met. The slow lane adds its gate sum and cap below.
                step["reach"] = {"resonance": round(resonance, 6), "openness": round(open_mind, 6),
                                 "terms": list(given_reach.get("terms", [])) if isinstance(given_reach, dict) else [],
                                 "ties": list(given_reach.get("ties", [])) if isinstance(given_reach, dict) else [],
                                 "gate_sum": None,
                                 "cap": round(slow_cap(resonance, open_mind), 6) if domain in SLOW_DOMAINS else None}
                step.update(evidence=str(raw.get("evidence") or "")[:2000],
                            proposal_reason=str(raw.get("reason") or "")[:900],
                            evidence_kind=raw.get("evidence_kind"), delta=number(raw.get("delta")),
                            confidence=bound(number(raw.get("confidence"))))
            if domain not in SLOW_DOMAINS | FAST_DOMAINS:
                step["reason"] = "unknown_domain"
                continue
            answer = raw.get("record")
            if answer == NEW:
                key = named
                if not key:
                    step["reason"] = "no_key"
                    continue
                if key in state[domain] or record_id(domain, key) in by_id:
                    # It called it new and gave it the exact name of a record of the same kind:
                    # it plainly names that record. No wording is compared; the name is the same.
                    step["matched"], step["matched_by"] = record_id(domain, key), "key"
                elif record_id(domain, key) in taken:
                    step["reason"] = "key_in_use"
                    continue
                elif domain == "dispositions":
                    # Temperament is authored. Experience moves it; it does not add to it.
                    step["reason"] = "not_a_record_of_the_self"
                    continue
            elif isinstance(answer, str) and answer in by_id:
                if by_id[answer][0] != domain:
                    step["reason"] = "record_of_another_domain"
                    continue
                key = by_id[answer][1]
                step["key"], step["matched"] = key, answer
            elif answer is None:
                step["reason"] = "no_record_answer"
                continue
            else:
                step["reason"] = "unknown_record"
                continue
            side = _direction(raw)
            step["side"] = "for" if side > 0 else "against"
            if domain in SLOW_DOMAINS and not number(raw.get("delta")):
                step["reason"] = "no_change_stated"
                continue
            if domain == "attitudes" and key not in (person_ids or []):
                step["reason"] = "person_not_present"
                continue
            evidence = str(raw.get("evidence") or "").strip()
            reason = str(raw.get("reason") or "").strip()[:900]
            if not isinstance(raw.get("evidence_kind"), str) or raw["evidence_kind"] not in OBSERVATIONS:
                step["reason"] = "not_an_observation"
                continue
            matched_source: int | None = None
            matched_material_text: str | None = None
            run = None
            for idx, source in indexed_sources:
                if backs_claim(evidence, source):
                    run = quoted_run(evidence, source)
                    matched_source = idx
                    matched_material_text = source
                    break
            step["quoted"] = "what_was_said_to_it"
            echo = False
            if not run and domain in FAST_DOMAINS:
                for reply, spoke_of in own_replies:
                    if backs_claim(evidence, reply):
                        if side > 0 and f"self:{domain}:{key}" in spoke_of:
                            echo = True
                            continue
                        run = quoted_run(evidence, reply)
                        matched_material_text = reply
                        break
                step["quoted"] = "its_own_reply"
            if not run:
                step["reason"] = "it_raised_this_itself" if echo else "evidence_not_in_material"
                del step["quoted"]
                continue
            item_sitting = (
                source_sittings.get(matched_source, sitting)
                if source_sittings and matched_source is not None
                else sitting
            )
            step["sitting"] = item_sitting
            item_material = (
                fingerprint(" ".join(matched_material_text.casefold().split()))
                if matched_material_text is not None
                else default_material
            )
            if not reason:
                step["reason"] = "no_reason"
                continue
            top_disposition = (
                not self.preserve_legacy_drive_priors
                and domain == "dispositions"
                and key == "self_preservation"
                and key not in state.get(domain, {})
            )
            existing = (
                number(state.get("self_preservation"), DEFAULT_SELF_PRESERVATION)
                if top_disposition
                else state[domain].get(key)
            )
            leaning = 1
            if domain in FAST_DOMAINS and existing is None:
                if side < 0:
                    step["reason"] = "nothing_to_weaken"
                    continue
                if domain == "opinions" and not str(raw.get("proposition") or "").strip():
                    step["reason"] = "no_proposition"
                    continue
                if domain == "interests" and (not isinstance(raw.get("questions"), list)
                        or not any(q.strip() for q in raw["questions"] if isinstance(q, str))):
                    step["reason"] = "no_questions"
                    continue
                if domain in LEANING_DOMAINS:
                    leaning = number(raw.get("leaning"))
                    if leaning not in (1, -1):
                        step["reason"] = "no_leaning"
                        continue
            confidence = bound(number(raw.get("confidence")))
            certainty = confidence * bound(quality)
            weight = min(0.6, certainty)
            if weight <= 0:
                step["reason"] = "no_confidence"
                continue
            if domain in FAST_DOMAINS and existing is None and FAST_FIRST * certainty <= FAST_REMOVE:
                step["reason"] = "too_uncertain_to_keep"
                continue
            if (domain, key) in seen:
                # One digest speaks once about a record; its first usable item is the one taken.
                step["reason"] = "repeated_in_digest"
                continue
            seen.add((domain, key))
            rows = self.conn.execute(
                "SELECT proposal_json, weight, experience_id, sitting FROM self_evidence WHERE domain = ? AND subject = ?",
                (domain, key)).fetchall()
            earlier = [(_direction(json.loads(r[0])), r[1], r[2], r[3] or f"experience:{r[2]}") for r in rows]
            if any(row[0] == side and row[3] == item_sitting for row in earlier):
                # The same sitting saying it again is not a second experience.
                if not (allow_question_refinement and domain == "interests" and existing is not None
                        and self._has_question_changes(existing, raw)):
                    step["reason"] = "sitting_already_counted"
                    continue
                before = copy.deepcopy(existing)
                if not self._apply_question_changes(existing, raw):
                    step["reason"] = "sitting_already_counted"
                    continue
                after = state[domain].get(key)
                refs = [f"experience:{row[2]}" for row in earlier]
                step.update(status="accepted", size=0.0, kind="questions_updated")
                self._insert_change(experience_id, domain, key, step, "questions_updated", 0.0, before, after,
                                    reason, evidence, reach)
                changes.append({"domain": domain, "key": key, "before": before, "after": copy.deepcopy(after),
                                "reason": reason, "confidence": confidence, "evidence": evidence,
                                "lane": step["lane"], "kind": "questions_updated", "size": 0.0,
                                "record_id": record_id(domain, key), "evidence_refs": refs,
                                **({"reach": copy.deepcopy(step["reach"])} if reach is not None else {})})
                continue
            # A passage counts once per record, however it is quoted, retitled or re-sent.
            proposal = {
                # What it is tied to is kept with the cycle and the person ties, not with the evidence.
                **({name: value for name, value in raw.items() if name not in TIE_FIELDS} if reach is not None else raw),
                "key": key,
                "reason": reason,
                "evidence": evidence[:2000],
                "quoted": step["quoted"],
            }
            inserted = self.conn.execute("""INSERT OR IGNORE INTO self_evidence
                (experience_id, domain, subject, fingerprint, material_hash, proposal_json, weight, sitting)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", (experience_id, domain, key, fingerprint(" ".join(run)),
                                                  item_material, json.dumps(proposal), weight, item_sitting)).rowcount
            if not inserted:
                if allow_question_refinement and domain == "interests" and existing is not None:
                    before = copy.deepcopy(existing)
                    if self._apply_question_changes(existing, raw):
                        after = state[domain].get(key)
                        refs = [f"experience:{row[2]}" for row in earlier]
                        step.update(status="accepted", size=0.0, kind="questions_updated")
                        self._insert_change(experience_id, domain, key, step, "questions_updated", 0.0, before,
                                            after, reason, evidence, reach)
                        changes.append({"domain": domain, "key": key, "before": before, "after": copy.deepcopy(after),
                                        "reason": reason, "confidence": confidence, "evidence": evidence,
                                        "lane": step["lane"], "kind": "questions_updated", "size": 0.0,
                                        "record_id": record_id(domain, key), "evidence_refs": refs,
                                        **({"reach": copy.deepcopy(step["reach"])} if reach is not None else {})})
                        continue
                step["reason"] = "material_already_counted"
                continue
            taken.add(record_id(domain, key))
            same_side = [*(row for row in earlier if row[0] == side), (side, weight, experience_id, item_sitting)]
            before = copy.deepcopy(existing)
            enlarged: list[dict] = []
            if domain in SLOW_DOMAINS:
                # The wait for a second experience, and the ceiling of one step, follow from what this
                # proposal's own ties touched (resonance) and how open the character is. Resonance 0:
                # more than 1.0 same-side weight and at most SLOW_STEP, as before.
                plain_weight = sum(row[1] for row in same_side)
                elasticity = ordinary = 1.0
                if reach is not None:
                    if now is None:
                        now = time.time()
                    # Two dampers on what resonance adds, both from state: each source's term is felt
                    # less the more it has already enlarged a step on this number (habituation), and
                    # the further the number is from its authored value the less resonance adds
                    # (elasticity). Neither touches resonance 0.
                    terms, felt = self._felt_terms(step["reach"]["terms"], domain, key, now)
                    raw_resonance = resonance
                    if any(item["habituation"] > 0 for item in terms):
                        resonance = combine(felt)
                    if birth_soul is None:
                        birth_soul = self.birth()["soul"]
                    current = self._core_number(state, domain, key, top_disposition)
                    authored = self._core_birth(birth_soul, domain, key, top_disposition)
                    displacement, elasticity = pull_back(current, authored, side)
                    ordinary = ordinary_pull(current, authored, side)
                    enlarged = terms
                gate = slow_gate(plain_weight, resonance, open_mind, elasticity)
                cap = slow_cap(resonance, open_mind, elasticity)
                if reach is not None:
                    step["reach"].update(resonance=round(resonance, 6), raw_resonance=round(raw_resonance, 6),
                                         terms=terms, displacement=round(displacement, 6),
                                         elasticity=round(elasticity, 6), ordinary_pull=round(ordinary, 6),
                                         gate_sum=round(gate, 6), cap=round(cap, 6))
                    if not (cap > SLOW_STEP or (gate > 1.0 and plain_weight <= 1.0)):
                        enlarged = []
                if gate <= 1.0:
                    step["status"] = "waiting_for_a_second_experience"
                    continue
                rate = slow_rate(cap, certainty, influence)
                delta = max(-rate, min(rate, number(raw.get("delta")) * certainty))
                if reach is not None and ordinary < 1.0:
                    # The ordinary step (what resonance 0 would take of this digest's delta) is pulled
                    # back; what resonance adds on top of it carries its own elasticity, already in ``cap``.
                    plain = slow_rate(SLOW_STEP, certainty, influence)
                    delta -= max(-plain, min(plain, number(raw.get("delta")) * certainty)) * (1.0 - ordinary)
                if domain == "drives":
                    drive = state[domain].setdefault(key, {"value": 0.0, "baseline": 0.0, "birth_baseline": None})
                    old = drive["value"]
                    drive["value"] = bound(drive["value"] + delta)
                    drive["baseline"] = bound(drive["baseline"] + delta)
                    size = drive["value"] - old
                elif top_disposition:
                    old = number(state.get("self_preservation"), DEFAULT_SELF_PRESERVATION)
                    state["self_preservation"] = bound(old + delta)
                    size = state["self_preservation"] - old
                else:
                    old = number(state[domain].get(key))
                    state[domain][key] = bound(old + delta)
                    size = state[domain][key] - old
                # A larger step counts proportionally more toward the next self-description.
                kind = "moved"
                gathered = SLOW_COUNTS_AS * max(1.0, abs(size) / SLOW_STEP) if resonance else SLOW_COUNTS_AS
            else:
                supporting = len({row[3] for row in earlier if row[0] > 0})
                authored = None
                if not self.preserve_legacy_drive_priors:
                    if birth_records is None:
                        birth_soul = birth_soul or self.birth()["soul"]
                        birth_records = birth_state(birth_soul)
                    authored = birth_records[domain].get(key, {}).get("reasons", [])
                kind, size = self._fast_step(state, domain, key, raw, certainty, side, leaning, experience_id,
                                             reason, supporting, authored)
                gathered = abs(size)
            after = state.get("self_preservation") if top_disposition else state[domain].get(key)
            if after == before:
                step["status"], step["reason"] = "no_change", "already_at_its_limit"
                continue
            refs = [f"experience:{row[2]}" for row in same_side]
            step.update(status="accepted", size=round(size, 6), kind=kind)
            if enlarged:
                # A step that resonance enlarged: every source that stirred it is felt less next time.
                self._use_up(enlarged, domain, key, abs(size) / SLOW_CEILING, now)
            self._gather(state, item_sitting, gathered, learning=reach is not None,
                         larger=domain in SLOW_DOMAINS and gathered > SLOW_COUNTS_AS)
            self._insert_change(experience_id, domain, key, step, kind, size, before, after, reason, evidence, reach)
            changes.append({"domain": domain, "key": key, "before": before, "after": copy.deepcopy(after),
                            "reason": reason, "confidence": confidence, "evidence": evidence,
                            "lane": step["lane"], "kind": kind, "size": size, "record_id": record_id(domain, key),
                            "evidence_refs": refs})
            if reach is not None:
                changes[-1]["reach"] = copy.deepcopy(step["reach"])
        if changes:
            state["revision"] += 1
            self._save(state)
        return changes

    # ------------------------------------------------------------------
    # Getting used to it: how much each source has already enlarged a step on each core number
    # ------------------------------------------------------------------

    def _ensure_habituation_table(self) -> None:
        # Kept beside the self, in its database, and not in the state the writer is shown: the sources
        # are people. Created only outside research mode.
        self.conn.execute("""CREATE TABLE IF NOT EXISTS self_habituation (
            source TEXT NOT NULL, number TEXT NOT NULL, level REAL NOT NULL, at REAL NOT NULL,
            PRIMARY KEY (source, number))""")

    @staticmethod
    def _tie_source(term: dict) -> str:
        found = term.get("record") if term.get("kind") == "record" else term.get("person")
        return found if isinstance(found, str) else ""

    def _felt_terms(self, given: list, domain: str, key: str, now: float) -> tuple[list[dict], list[float]]:
        """Copies of a proposal's resonance terms, each with the level it met and the term as felt
        (``term * (1 - level)``), and the felt terms."""
        terms = [dict(entry) for entry in given if isinstance(entry, dict)]
        felt = []
        for entry in terms:
            origin = self._tie_source(entry)
            entry["habituation"] = round(self._habituation(origin, domain, key, now), 6) if origin else 0.0
            felt.append(bound(number(entry.get("term"))) * (1.0 - entry["habituation"]))
            entry["felt"] = round(felt[-1], 6)
        return terms, felt

    def _use_up(self, terms: list[dict], domain: str, key: str, amount: float, now: float) -> None:
        """A step that resonance enlarged: every source that stirred it is felt less next time."""
        for entry in terms:
            origin = self._tie_source(entry)
            if origin and entry["felt"] > 0:
                entry["habituation_after"] = round(self._raise_habituation(origin, domain, key, amount, now), 6)

    def _habituation(self, source: str, domain: str, key: str, now: float) -> float:
        """How used to this source the core number is: the level last stored, halved every
        ``HABITUATION_HALF_LIFE_SECONDS`` of wall time since it was stored."""
        if not self._has_table("self_habituation"):
            return 0.0
        row = self.conn.execute("SELECT level, at FROM self_habituation WHERE source = ? AND number = ?",
                                (source, f"{domain}:{key}")).fetchone()
        if row is None:
            return 0.0
        return bound(row[0] * math.pow(0.5, max(0.0, now - row[1]) / HABITUATION_HALF_LIFE_SECONDS))

    def _raise_habituation(self, source: str, domain: str, key: str, amount: float, now: float) -> float:
        level = min(1.0, self._habituation(source, domain, key, now) + max(0.0, amount))
        self.conn.execute("INSERT OR REPLACE INTO self_habituation (source, number, level, at) VALUES (?, ?, ?, ?)",
                          (source, f"{domain}:{key}", level, now))
        for row in self.conn.execute("SELECT source, number, level, at FROM self_habituation").fetchall():
            if row[2] * math.pow(0.5, max(0.0, now - row[3]) / HABITUATION_HALF_LIFE_SECONDS) < 0.001:
                self.conn.execute("DELETE FROM self_habituation WHERE source = ? AND number = ?", (row[0], row[1]))
        return level

    def forget_habituation(self, source: str) -> int:
        """Remove what is kept about one person (a wipe): every level for that source or its sessions."""
        if not self._has_table("self_habituation"):
            return 0
        return self.conn.execute(
            "DELETE FROM self_habituation WHERE source = ? OR substr(source, 1, ?) = ?",
            (source, len(source) + 1, source + ":")).rowcount

    @staticmethod
    def _core_number(state: dict, domain: str, key: str, top_disposition: bool) -> float:
        if top_disposition:
            return number(state.get("self_preservation"), DEFAULT_SELF_PRESERVATION)
        item = state[domain].get(key)
        return number(item.get("baseline") if isinstance(item, dict) else item)

    @staticmethod
    def _core_birth(soul: dict, domain: str, key: str, top_disposition: bool) -> float:
        """The number as it was authored: its birth value (a drive's ``birth_baseline``); 0 for
        something the birth never named."""
        if top_disposition:
            return number(soul.get("self_preservation"), DEFAULT_SELF_PRESERVATION)
        authored = birth_state(soul)[domain].get(key)
        return number(authored.get("birth_baseline") if isinstance(authored, dict) else authored)

    def _insert_change(self, experience_id: int, domain: str, key: str, step: dict, kind: str, size: float,
                       before: Any, after: Any, reason: str, evidence: str, reach: list | None) -> None:
        """One change row. With ``reach`` (outside research mode) it also carries what the
        proposal's ties came to: resonance, its terms, the openness, the gate sum and the cap."""
        values = (time.time(), experience_id, domain, key, record_id(domain, key), step["lane"], kind, size,
                  json.dumps(before), json.dumps(after), reason, evidence[:2000])
        if reach is None:
            self.conn.execute("""INSERT INTO self_changes
                (at, experience_id, domain, subject, record_id, lane, kind, size, before_json, after_json, reason, evidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", values)
            return
        self.conn.execute("""INSERT INTO self_changes
            (at, experience_id, domain, subject, record_id, lane, kind, size, before_json, after_json, reason, evidence,
             reach_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (*values, json.dumps(step.get("reach") or {}, ensure_ascii=False)))

    def _ensure_reach_column(self) -> None:
        if "reach_json" not in {row[1] for row in self.conn.execute("PRAGMA table_info(self_changes)")}:
            self.conn.execute("ALTER TABLE self_changes ADD COLUMN reach_json TEXT")

    @staticmethod
    def _gather(state: dict, sitting: str, amount: float, *, learning: bool = False, larger: bool = False) -> None:
        """Add to the change gathered since the last self-description. One sitting adds at
        most ``SITTING_SHARE``, so no single sitting brings a rewrite about."""
        held = state.get("unwritten_sitting") or {}
        added = number(held.get("added")) if held.get("id") == sitting else 0.0
        shares = None
        if learning:
            # A larger step must honor this sitting's whole share even when
            # another conversation or a wake took place between its steps.
            shares = held.get("shares")
            if shares is None:
                shares = {held["id"]: [number(held.get("added")), False]} if held else {}
            total, scaled = shares.get(sitting, (0.0, False))
            scaled = scaled or larger
            if scaled:
                added = total
        share = max(0.0, min(amount, SITTING_SHARE - added))
        state["unwritten_sitting"] = {"id": sitting, "added": round(added + share, 6)}
        if shares is not None:
            shares[sitting] = [round(total + share, 6), scaled]
            state["unwritten_sitting"]["shares"] = shares
        state["unwritten_change"] = round(number(state.get("unwritten_change")) + share, 6)

    @staticmethod
    def _fast_step(state: dict, domain: str, key: str, proposal: dict, certainty: float, side: int,
                   leaning: float, experience_id: int, reason: str, supporting: int,
                   authored: list[str] | None = None) -> tuple[str, float]:
        """One sitting on a fast record. Returns what happened and its signed size.

        ``side`` is +1 for the record and -1 against it, whichever way the
        record's own weight points. ``supporting`` is how many separate sittings
        stood behind the record before this one. ``authored`` are the reasons
        the birth record gives for it. While the record holds the mark of its
        birth, neither that mark nor those reasons are dropped for later ones;
        a record that was removed and formed again is not an authored one.
        None (research) leaves both lists to their size alone.
        """
        record = state[domain].get(key)
        ref = f"experience:{experience_id}"
        weighted = domain != "opinions"
        field = CONTENT_FIELD[domain]
        said = proposal.get(field)
        said = said.strip()[:1200] if isinstance(said, str) else ""
        if record is None:
            size = FAST_FIRST * certainty
            record = {"confidence": bound(size), "reasons": [], "evidence_refs": []}
            if weighted:
                record["weight"] = bound(leaning * size, -1.0)
            for name in (field, "context", "subject"):
                if isinstance(proposal.get(name), str) and proposal[name].strip():
                    record[name] = proposal[name].strip()[:1200 if name == field else 900]
            state[domain][key] = record
            kind = "created"
        else:
            held = number(record.get("weight")) if weighted else 1.0
            way = -1 if held < 0 else 1
            confidence = bound(number(record.get("confidence")))
            behind = supporting + (AUTHORED_SITTINGS if "birth" in record.get("evidence_refs", []) else 0)
            if side < 0:
                strength = min(abs(held), confidence)
                cut = FAST_COUNTER * certainty * (1 - standing(strength, behind))
                record["confidence"] = bound(confidence - cut)
                if weighted:
                    record["weight"] = way * max(0.0, abs(held) - cut)
                taken = (abs(held) - abs(record["weight"])) if weighted else confidence - record["confidence"]
                record["counterevidence_refs"] = list(dict.fromkeys([*record.get("counterevidence_refs", []), ref]))[-12:]
                record["counterevidence_reasons"] = list(dict.fromkeys([*record.get("counterevidence_reasons", []), reason]))[-8:]
                if record["confidence"] <= FAST_REMOVE or (weighted and abs(record["weight"]) <= FAST_REMOVE):
                    del state[domain][key]
                    return "removed", -taken
                if domain == "interests":
                    DevelopingSelf._apply_question_changes(record, proposal)
                return "weakened", -taken
            record["confidence"] = bound(confidence + FAST_REPEAT * certainty * (1 - confidence))
            if weighted:
                record["weight"] = way * bound(abs(held) + FAST_REPEAT * certainty * (1 - abs(held)))
            size = (abs(record["weight"]) - abs(held)) if weighted else record["confidence"] - confidence
            kind = "strengthened"
            # The same record put in other words. Each wording carries the sittings that used
            # it; the record says what most of its support says, and keeps the rest.
            current = record.get(field, "")
            if record.get("wordings") or (said and said != current):
                wordings = record.setdefault("wordings", [{"text": current, "support": float(behind)}])
                chosen = said or current
                entry = next((item for item in wordings if item["text"] == chosen), None)
                if entry is None:
                    entry = {"text": chosen, "support": 0.0}
                    wordings.append(entry)
                entry["support"] = round(entry["support"] + certainty, 6)
                leading = max(wordings, key=lambda item: item["support"])
                held_now = next((item for item in wordings if item["text"] == current), leading)
                if leading["support"] > held_now["support"]:
                    record[field] = leading["text"]
                    kind = "reworded"
                # A handful is kept: the one in use first, then by support.
                wordings.sort(key=lambda item: (item is not (leading if kind == "reworded" else held_now), -item["support"]))
                del wordings[6:]
        if domain == "interests":
            changed_questions = DevelopingSelf._apply_question_changes(record, proposal)
            if changed_questions and size == 0.0 and kind == "strengthened":
                kind = "questions_updated"
        born = authored is not None and "birth" in record.get("evidence_refs", [])
        record["reasons"] = newest([*record.get("reasons", []), reason], 8, authored if born else ())
        record["evidence_refs"] = newest([*record.get("evidence_refs", []), ref], 12, ("birth",) if born else ())
        return kind, size

    @staticmethod
    def _has_question_changes(record: dict, proposal: dict) -> bool:
        current = list(record.get("questions", []))
        resolved = {q.strip() for q in (proposal.get("resolved_questions") or []) if isinstance(q, str) and q.strip()}
        added = [q.strip()[:500] for q in (proposal.get("questions") or []) if isinstance(q, str) and q.strip()]
        updated = list(dict.fromkeys([*(q for q in current if q.strip() not in resolved), *added]))[-8:]
        return updated != current

    @staticmethod
    def _apply_question_changes(record: dict, proposal: dict) -> bool:
        current = list(record.get("questions", []))
        resolved = {q.strip() for q in (proposal.get("resolved_questions") or []) if isinstance(q, str) and q.strip()}
        added = [q.strip()[:500] for q in (proposal.get("questions") or []) if isinstance(q, str) and q.strip()]
        updated = list(dict.fromkeys([*(q for q in current if q.strip() not in resolved), *added]))[-8:]
        if updated != current:
            record["questions"] = updated
            return True
        return False

    # ------------------------------------------------------------------
    # Its own description
    # ------------------------------------------------------------------

    def description_due(self, state: dict | None = None) -> bool:
        """Enough accepted development has gathered since it last described itself."""
        state = self.read() if state is None else state
        return number(state.get("unwritten_change")) >= DESCRIPTION_AFTER

    @staticmethod
    def description_open(state: dict) -> bool:
        """Due, and not already tried at this revision of the self (by any session)."""
        return (number(state.get("unwritten_change")) >= DESCRIPTION_AFTER
                and state.get("description_tried_at") != state.get("revision"))

    def claim_description(self) -> bool:
        """Take the one attempt this revision of the self allows. The mark lives in the shared
        store, so two sessions cannot both rewrite the description of one revision."""
        state = self.read()
        if not self.description_open(state):
            return False
        state["description_tried_at"] = state["revision"]
        self._save(state)
        return True

    def release_description(self) -> None:
        """Give the attempt back: the model was never asked (a cap on its own model calls stopped it first)."""
        state = self.read()
        if state.get("description_tried_at") == state.get("revision"):
            state["description_tried_at"] = None
            self._save(state)

    @staticmethod
    def boundaries_allowed(state: dict) -> int:
        """How many boundaries one rewrite may change now: a share of them in proportion to
        the accepted change gathered since the last rewrite, and never fewer than one."""
        gathered = min(1.0, number(state.get("unwritten_change")) / DESCRIPTION_AFTER)
        return max(1, round(len(state.get("boundaries", [])) * BOUNDARY_SHARE * gathered))

    def write_description(self, identity: Any, boundaries: Any, *, experience_id: int | None = None) -> dict:
        """Take the character's own description and boundaries, within what may change at once.

        The birth text is another row and is never written here; the name is
        not a field of this call. Boundaries shift slowly: one rewrite may
        change (drop, add or reword) at most a share of them, in proportion to
        the accepted change gathered behind it, and never fewer than one. A
        list that drops every boundary, or changes more than that, is refused
        whole and recorded; the previous text stays.
        """
        self._ensure_changes_table()
        state = self.read()
        before = {"identity": state.get("identity", ""), "boundaries": list(state.get("boundaries", []))}
        gathered = number(state.get("unwritten_change"))
        refused = ""
        if not isinstance(identity, str) or not identity.strip() or len(identity) > DESCRIPTION_CHARS:
            refused = "unusable_identity"
        elif (not isinstance(boundaries, list) or len(boundaries) > BOUNDARY_COUNT
                or any(not isinstance(item, str) or not item.strip() or len(item) > BOUNDARY_CHARS for item in boundaries)):
            refused = "unusable_boundaries"
        if refused:
            return {"status": "unusable_answer", "reason": refused, "changed": False, "before": before,
                    "gathered": gathered, "revision": state["revision"]}
        after = {"identity": identity.strip(), "boundaries": list(dict.fromkeys(item.strip() for item in boundaries))}
        held, offered = before["boundaries"], after["boundaries"]
        # A boundary is the same one only when it is the same text. A reworded one is one dropped and one added.
        moved = max(sum(item not in offered for item in held), sum(item not in held for item in offered))
        allowed = self.boundaries_allowed(state)
        if held and not offered:
            refused = "boundaries_emptied"
        elif moved > allowed:
            refused = "too_much_of_the_boundaries_changed"
        if refused:
            self.conn.execute("""INSERT INTO self_changes
                (at, experience_id, domain, subject, record_id, lane, kind, size, before_json, after_json, reason, evidence)
                VALUES (?, ?, 'description', 'description', 'description', 'description', 'refused', 0, ?, ?, ?, '')""",
                (time.time(), experience_id, json.dumps(before), json.dumps(after), refused))
            return {"status": "refused", "reason": refused, "changed": False, "before": before, "offered": after,
                    "boundaries_changed": moved, "boundaries_allowed": allowed, "gathered": gathered,
                    "revision": state["revision"]}
        state["unwritten_change"] = 0.0
        state.pop("unwritten_sitting", None)
        if after != before:
            state.update(after)
            state["description_writes"] = int(number(state.get("description_writes"))) + 1
            state["revision"] += 1
            self.conn.execute("""INSERT INTO self_changes
                (at, experience_id, domain, subject, record_id, lane, kind, size, before_json, after_json, reason, evidence)
                VALUES (?, ?, 'description', 'description', 'description', 'description', 'rewritten', ?, ?, ?, '', '')""",
                (time.time(), experience_id, gathered, json.dumps(before), json.dumps(after)))
        self._save(state)
        return {"status": "written" if after != before else "kept", "before": before, "after": after,
                "changed": after != before, "boundaries_changed": moved, "boundaries_allowed": allowed,
                "gathered": gathered, "revision": state["revision"]}

    def changes(self, limit: int = 2000) -> list[dict]:
        if not self._has_table("self_changes"):
            return []
        experiences = self._has_table("experience_events")
        rows = self.conn.execute(
            "SELECT c.*" + (", x.source_title AS experience_title, x.source_type AS experience_source,"
                            " x.timestamp AS experience_at FROM self_changes c"
                            " LEFT JOIN experience_events x ON x.id = c.experience_id" if experiences else " FROM self_changes c")
            + " ORDER BY c.id DESC LIMIT ?", (limit,)).fetchall()
        result = []
        for row in rows:
            item = {key: row[key] for key in row.keys() if not key.endswith("_json")}
            item["before"], item["after"] = json.loads(row["before_json"]), json.loads(row["after_json"])
            if not self.preserve_legacy_drive_priors and "reach_json" in row.keys() and row["reach_json"]:
                item["reach"] = json.loads(row["reach_json"])
            result.append(item)
        return result

    def _ensure_changes_table(self) -> None:
        if "sitting" not in {row[1] for row in self.conn.execute("PRAGMA table_info(self_evidence)")}:
            self.conn.execute("ALTER TABLE self_evidence ADD COLUMN sitting TEXT")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS self_changes (
            id INTEGER PRIMARY KEY, at REAL NOT NULL, experience_id INTEGER,
            domain TEXT NOT NULL, subject TEXT NOT NULL, record_id TEXT NOT NULL, lane TEXT NOT NULL,
            kind TEXT NOT NULL, size REAL NOT NULL, before_json TEXT NOT NULL, after_json TEXT NOT NULL,
            reason TEXT NOT NULL, evidence TEXT NOT NULL)""")
