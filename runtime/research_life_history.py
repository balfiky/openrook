"""Research-only Life History behavior preserved verbatim for ``research_mode=True``.

The normal app develops solely through grounded ``DevelopingSelf`` records and
never imports or executes this module. Research mode has unfinished work that
depends on the pre-B1 Life History behavior (theme signatures, theme
consolidation, belief revision against evidence, belief/theme decay,
synthesized dispositions, open-question emission, and legacy evolution rows).
Keeping all of it here isolates it cleanly from the normal app.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from typing import TYPE_CHECKING, Any

from core.clock import clock as time
from core.inference_errors import ResearchBudgetExceeded, ResearchStudyLimit
from core.perception import retrieval_words, telling

if TYPE_CHECKING:
    from core.dual_process.generator import LLMBackend
    from runtime.life_history import LifeHistoryStore

_WORD_RE = re.compile(r"[a-z0-9]+")
_MAX_REVISION_CANDIDATES = 10


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return _clamp(float(value))
    except (TypeError, ValueError):
        return _clamp(fallback)


def _safe_number(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _trim(text: str, limit: int) -> str:
    clean = " ".join(str(text).strip().split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def _safe_label(value: str, fallback: str = "item") -> str:
    value = value.strip().lower().replace(" ", "_")
    value = re.sub(r"[^a-z0-9._-]+", "_", value).strip("_")
    return value[:80] or fallback


def _slug(value: str) -> str:
    words = _WORD_RE.findall(value.lower())
    return "-".join(words[:10]) or "belief"


def _token_set(text: str) -> set[str]:
    return retrieval_words(text or "")


def _weighted_belief(
    belief: dict[str, Any],
    influence_weight: float,
    digest_confidence: float,
) -> dict[str, Any]:
    subject = _safe_label(str(belief.get("subject") or "worldview"))
    statement = _trim(str(belief.get("statement") or ""), 600)
    raw_conf = _safe_float(belief.get("confidence", digest_confidence), digest_confidence)
    return {
        "subject": subject,
        "statement": statement,
        "reason": _trim(str(belief.get("reason") or "Experience shifted worldview."), 900),
        "confidence": _clamp(raw_conf * influence_weight),
        "evidence": _trim(str(belief.get("evidence") or statement), 900),
        "influence_weight": influence_weight,
    }


# ---------------------------------------------------------------------------
# Prompt context, lexical retrieval, and disposition synthesis
# ---------------------------------------------------------------------------


def synthesize_dispositions(store: LifeHistoryStore) -> list[str]:
    """Synthesize durable first-person dispositions from the ledger."""
    dispositions: list[str] = []
    for belief in store.list_beliefs(limit=10):
        if belief.get("status") != "active" or float(belief.get("confidence", 0.0)) < 0.18:
            continue
        statement = _trim(str(belief.get("statement") or ""), 180)
        if statement:
            dispositions.append(f"I tend to interpret things through this belief: {statement}")
        if len(dispositions) >= 3:
            break
    for drive in store.list_drives():
        name = str(drive.get("name") or "")
        baseline = float(
            drive["birth_baseline"]
            if drive.get("birth_baseline") is not None
            else drive["baseline"]
        )
        value = float(drive.get("value", baseline))
        delta = value - baseline
        if abs(delta) < 0.08:
            continue
        direction = "drawn toward" if delta > 0 else "less driven by"
        dispositions.append(f"I am {direction} {name} than I was at genesis.")
        if len(dispositions) >= 7:
            break
    for event in store.list_evolution(limit=50, include_legacy=True):
        if event.get("domain") != "self_trait":
            continue
        if float(event.get("confidence", 0.0)) < 0.5:
            continue
        dispositions.append(f"I notice this self-pattern: {event.get('after_state')}")
        if len(dispositions) >= 7:
            break
    return dispositions[:7]


def research_prompt_context(
    store: LifeHistoryStore,
    *,
    belief_limit: int = 5,
    evolution_limit: int = 5,
    drive_limit: int = 5,
) -> dict[str, Any]:
    """Return the pre-B1 research prompt context slice."""
    beliefs = [
        {
            "key": item["key"],
            "statement": item["statement"],
            "confidence": item["confidence"],
            "evidence": item["evidence"],
        }
        for item in store.list_beliefs(limit=belief_limit * 3)
        if item.get("status") == "active" and float(item.get("confidence", 0.0)) >= 0.02
    ][:belief_limit]

    changed_drives: list[dict[str, Any]] = []
    for drive in store.list_drives():
        name = str(drive.get("name") or "")
        baseline = float(drive["baseline"])
        description = str(drive.get("description") or "")
        value = float(drive.get("value", baseline))
        delta = value - baseline
        if abs(delta) < 0.02:
            continue
        changed_drives.append({
            "name": name,
            "value": value,
            "baseline": baseline,
            "delta": delta,
            "description": drive.get("description") or description,
        })
    changed_drives.sort(key=lambda item: abs(float(item["delta"])), reverse=True)

    evolution = [
        {
            "domain": item["domain"],
            "subject": item["subject"],
            "after_state": item["after_state"],
            "reason": item["reason"],
            "confidence": item["confidence"],
        }
        for item in store.list_evolution(limit=evolution_limit * 3, include_legacy=True)
        if float(item.get("confidence", 0.0)) >= 0.02
    ][:evolution_limit]

    letter = store.read_letter() or {}
    return {
        "counts": {
            "experiences": store._count("experience_events"),
            "evolution_events": store._count("evolution_events"),
            "beliefs": store._count("beliefs"),
        },
        "constitution": letter.get("text", ""),
        "letter_stance": letter.get("stance", ""),
        "letter_read": bool(letter),
        "beliefs": beliefs,
        "drives": changed_drives[:drive_limit],
        "all_drives": store.list_drives(),
        "recent_evolution": evolution,
        "dispositions": synthesize_dispositions(store),
        "developing_self": store.effective_self(),
        "questions": (
            store.list_open_questions(status="open", limit=10)
            + store.list_open_questions(status="pursuing", limit=10)
        ),
    }


def research_retrieve_relevant(
    store: LifeHistoryStore,
    query_text: str,
    *,
    limit: int = 5,
) -> dict[str, Any]:
    """Return the pre-B1 topic-relevant Life History slice for research mode."""
    beliefs = [
        item for item in store.list_beliefs(limit=250)
        if item.get("status") == "active"
    ]
    query_tokens = telling(_token_set(query_text), (
        _token_set(" ".join(str(item.get(key) or "") for key in ("key", "statement", "evidence")))
        for item in beliefs))

    def score_text(*parts: object) -> float:
        tokens = _token_set(" ".join(str(part or "") for part in parts))
        if not query_tokens:
            return 0.0
        return len(query_tokens & tokens) / max(1.0, len(query_tokens))

    scored_beliefs = sorted(
        beliefs,
        key=lambda item: (
            score_text(item.get("key"), item.get("statement"), item.get("evidence")),
            float(item.get("confidence", 0.0)),
        ),
        reverse=True,
    )[:limit]
    evolution = store.list_evolution(limit=250, include_legacy=True)
    scored_evolution = sorted(
        evolution,
        key=lambda item: score_text(
            item.get("domain"),
            item.get("subject"),
            item.get("after_state"),
            item.get("reason"),
        ),
        reverse=True,
    )[:limit]
    return {
        "beliefs": scored_beliefs,
        "recent_evolution": scored_evolution,
        "drives": store.list_drives(),
        "self_traits": [
            item for item in scored_evolution if item.get("domain") == "self_trait"
        ][:limit],
    }


# ---------------------------------------------------------------------------
# Metabolism: belief/drive/theme decay, theme consolidation, drive-gap questions
# ---------------------------------------------------------------------------


def research_decay_step(
    store: LifeHistoryStore,
    *,
    elapsed_days: float = 1.0,
    _commit: bool = True,
) -> dict[str, int]:
    """Pre-B1 metabolic decay for beliefs, drives, and theme signatures."""
    elapsed_days = max(0.0, float(elapsed_days))
    decayed_beliefs = 0
    revoked_beliefs = 0
    now = time.time()
    for row in store._conn.execute("SELECT * FROM beliefs WHERE status = 'active'").fetchall():
        confidence = float(row["confidence"])
        if confidence <= 0:
            continue
        new_confidence = _clamp(confidence * pow(0.5, elapsed_days / 30.0))
        new_status = "revoked" if new_confidence < 0.2 else "active"
        store._conn.execute(
            "UPDATE beliefs SET confidence = ?, status = ?, last_decayed_at = ? WHERE id = ?",
            (new_confidence, new_status, now, row["id"]),
        )
        decayed_beliefs += 1
        if new_status == "revoked":
            revoked_beliefs += 1
    decayed_drives = 0
    for row in store._conn.execute("SELECT * FROM drive_states").fetchall():
        name = str(row["name"])
        baseline = float(row["baseline"] if row["baseline"] is not None else row["value"])
        value = float(row["value"])
        delta = value - baseline
        if abs(delta) < 0.001:
            continue
        new_value = baseline + delta * pow(0.5, elapsed_days / 30.0)
        store._conn.execute(
            "UPDATE drive_states SET value = ?, updated_at = ? WHERE name = ?",
            (_clamp(new_value), now, name),
        )
        decayed_drives += 1
    decayed_themes = 0
    for row in store._conn.execute(
        "SELECT id, accrued_weight FROM theme_signatures WHERE accrued_weight > 0"
    ).fetchall():
        weight = float(row["accrued_weight"])
        new_weight = weight * pow(0.5, elapsed_days / 30.0)
        if new_weight < 0.001:
            new_weight = 0.0
        store._conn.execute(
            "UPDATE theme_signatures SET accrued_weight = ? WHERE id = ?",
            (new_weight, row["id"]),
        )
        decayed_themes += 1
    if _commit:
        store._conn.commit()
    return {
        "beliefs": decayed_beliefs,
        "drives": decayed_drives,
        "revoked_beliefs": revoked_beliefs,
        "themes": decayed_themes,
    }


def research_wall_clock_decay(
    store: LifeHistoryStore,
    *,
    min_elapsed_days: float = 1.0,
) -> dict[str, Any]:
    """Pre-B1 wall-clock decay + theme consolidation + open-question emission."""
    try:
        store._conn.execute("BEGIN IMMEDIATE")
        result = _research_wall_clock_decay_locked(store, min_elapsed_days=min_elapsed_days)
        store._conn.commit()
        return result
    except Exception:
        store._conn.rollback()
        raise


def _research_wall_clock_decay_locked(
    store: LifeHistoryStore,
    *,
    min_elapsed_days: float,
) -> dict[str, Any]:
    now = time.time()
    row = store._conn.execute(
        "SELECT last_decay_at FROM metabolism_state WHERE id = 1"
    ).fetchone()
    if row is None:
        store._conn.execute(
            "INSERT INTO metabolism_state (id, last_decay_at) VALUES (1, ?)",
            (now,),
        )
        return {"decayed": False, "elapsed_days": 0.0, "result": {}}
    last_at = float(row["last_decay_at"])
    if last_at > now:
        store._conn.execute(
            "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
            (now,),
        )
        return {"decayed": False, "elapsed_days": 0.0, "result": {}}
    elapsed_days = max(0.0, (now - last_at) / 86400.0)
    if elapsed_days < min_elapsed_days:
        return {"decayed": False, "elapsed_days": elapsed_days, "result": {}}
    decay_result = research_decay_step(store, elapsed_days=elapsed_days, _commit=False)
    consolidation_result = consolidate_themes(store, _commit=False)
    store._conn.execute(
        "UPDATE metabolism_state SET last_decay_at = ? WHERE id = 1",
        (now,),
    )
    return {
        "decayed": True,
        "elapsed_days": elapsed_days,
        "result": decay_result,
        "consolidation": consolidation_result,
    }


def consolidate_themes(store: LifeHistoryStore, *, _commit: bool = True) -> dict[str, int]:
    """Promote strong recurring theme signatures to consolidated belief events."""
    promoted = 0
    emitted_questions = 0
    for row in store._conn.execute(
        """
        SELECT * FROM theme_signatures
        WHERE reinforcement_count >= 5 AND accrued_weight >= 0.7
        """
    ).fetchall():
        key = _safe_label(str(row["signature"]).split(":", 1)[0], fallback="theme")
        if store._conn.execute("SELECT 1 FROM beliefs WHERE key = ?", (key,)).fetchone():
            continue
        now = time.time()
        statement = f"A recurring theme around {key} has consolidated through repeated experience."
        cursor = store._conn.execute(
            """
            INSERT INTO beliefs
            (key, statement, confidence, status, created_at, updated_at, source_experience_id, evidence)
            VALUES (?, ?, ?, 'active', ?, ?, NULL, ?)
            """,
            (key, statement, _clamp(float(row["accrued_weight"])), now, now, row["signature"]),
        )
        store._insert_evolution_event(
            experience_id=None,
            domain="belief",
            subject=key,
            before_state="",
            after_state=statement,
            reason="Recurring theme consolidation",
            confidence=_clamp(float(row["accrued_weight"])),
            emotional_valence=0.0,
            evidence=row["signature"],
            metadata={
                "belief_id": cursor.lastrowid,
                "theme_signature": row["signature"],
                "reinforcement_count": row["reinforcement_count"],
            },
            batch_id="theme-consolidation",
        )
        promoted += 1

    for row in store._conn.execute(
        """
        SELECT * FROM theme_signatures
        WHERE reinforcement_count >= 3
          AND accrued_weight >= 0.3
          AND accrued_weight < 0.7
        """
    ).fetchall():
        signature = str(row["signature"])
        key = _safe_label(signature.split(":", 1)[0], fallback="theme")
        prompt = (
            f"The theme '{signature}' keeps coming up but I'm not yet "
            f"confident in it (weight={float(row['accrued_weight']):.2f} "
            f"after {int(row['reinforcement_count'])} encounters). "
            "What's actually true here?"
        )
        priority = _clamp(0.4 + min(0.4, int(row["reinforcement_count"]) * 0.05))
        if emit_open_question(
            store,
            prompt_text=prompt,
            source_kind="low_confidence",
            priority=priority,
            metadata={"signature": signature, "theme_key": key},
            dedupe_signature=signature,
        ):
            emitted_questions += 1

    emitted_questions += _detect_drive_gaps(store)

    if _commit:
        store._conn.commit()
    return {"promoted": promoted, "open_questions_emitted": emitted_questions}


def _detect_drive_gaps(store: LifeHistoryStore, *, gap_threshold: float = 0.2) -> int:
    emitted = 0
    for row in store._conn.execute("SELECT * FROM drive_states").fetchall():
        name = str(row["name"])
        baseline = float(row["baseline"] if row["baseline"] is not None else row["value"])
        value = float(row["value"])
        gap = baseline - value
        if gap < gap_threshold:
            continue
        prompt = (
            f"My {name} drive has been running below baseline "
            f"(value={value:.2f}, baseline={baseline:.2f}). "
            "What experience or learning would help close this gap?"
        )
        priority = _clamp(0.3 + min(0.5, gap))
        if emit_open_question(
            store,
            prompt_text=prompt,
            source_kind="drive_gap",
            target_drive=name,
            priority=priority,
            metadata={"baseline": baseline, "value": value, "gap": gap},
        ):
            emitted += 1
    return emitted


# ---------------------------------------------------------------------------
# Belief revision against evidence
# ---------------------------------------------------------------------------


def revise_beliefs_against_evidence(
    store: LifeHistoryStore,
    new_experience: dict[str, Any],
    *,
    llm_client: LLMBackend | None = None,
) -> dict[str, int]:
    """Revise existing beliefs against new evidence (research mode)."""
    try:
        prepared = prepare_belief_revisions(store, new_experience, llm_client=llm_client)
        store._conn.execute("BEGIN IMMEDIATE")
        result = revise_beliefs_locked(store, new_experience, prepared=prepared)
        store._conn.commit()
        return result
    except Exception:
        store._conn.rollback()
        raise


def prepare_belief_revisions(
    store: LifeHistoryStore,
    new_experience: dict[str, Any],
    *,
    llm_client: LLMBackend | None = None,
) -> list[dict[str, Any]]:
    text = json.dumps(new_experience, sort_keys=True, default=str).lower()
    rows = store._conn.execute("SELECT * FROM beliefs WHERE status = 'active'").fetchall()
    candidates = _related_belief_candidates(rows, text)
    if not candidates:
        return []
    verdicts: list[dict[str, Any]] | None = None
    if llm_client is not None:
        verdicts = _llm_revision_verdicts(llm_client, candidates, text)
    if verdicts is None:
        return []
    verdict_source = "model"

    rows_by_key = {str(row["key"]).lower(): row for row in candidates}
    prepared = []
    for verdict in verdicts:
        row = rows_by_key.pop(str(verdict.get("key") or "").lower(), None)
        if row is None:
            continue
        prepared.append({
            **verdict,
            "belief_id": int(row["id"]),
            "statement": str(row["statement"]),
            "verdict_source": verdict_source,
        })
    return prepared


def revise_beliefs_locked(
    store: LifeHistoryStore,
    new_experience: dict[str, Any],
    *,
    prepared: list[dict[str, Any]],
    batch_id: str = "",
) -> dict[str, int]:
    revised = reinforced = emitted_questions = skipped = 0
    now = time.time()
    source_experience_id = new_experience.get("source_experience_id")
    for verdict in prepared:
        row = store._conn.execute(
            "SELECT * FROM beliefs WHERE id = ? AND status = 'active'",
            (verdict["belief_id"],),
        ).fetchone()
        if (
            row is None
            or row["statement"] != verdict["statement"]
            or row["key"].lower() != verdict["key"].lower()
        ):
            skipped += 1
            continue
        relation = str(verdict.get("relation") or "unrelated")
        verdict_confidence = _safe_float(verdict.get("confidence", 0.0), 0.0)
        confidence = float(row["confidence"])
        next_confidence = confidence
        status = str(row["status"])
        if relation == "contradicts" and verdict_confidence >= 0.6:
            next_confidence = _clamp(confidence * 0.7)
            status = "revoked" if next_confidence < 0.2 else "active"
            store._conn.execute(
                "UPDATE beliefs SET confidence = ?, status = ?, updated_at = ? WHERE id = ?",
                (next_confidence, status, now, row["id"]),
            )
            revised += 1
            statement = str(row["statement"])
            prompt = (
                f"I believed '{statement}' but encountered evidence that "
                "contradicts it. How do I reconcile this?"
            )
            priority = _clamp(0.5 + (confidence - next_confidence))
            if emit_open_question(
                store,
                prompt_text=prompt,
                source_kind="contradiction",
                source_belief_id=int(row["id"]),
                source_experience_id=source_experience_id,
                priority=priority,
            ):
                emitted_questions += 1
        elif relation == "supports" and verdict_confidence > 0.0:
            next_confidence = _clamp(confidence + min(0.05, 0.05 * verdict_confidence))
            if next_confidence > confidence:
                store._conn.execute(
                    "UPDATE beliefs SET confidence = ?, updated_at = ? WHERE id = ?",
                    (next_confidence, now, row["id"]),
                )
                reinforced += 1
        if next_confidence != confidence:
            reason = f"{verdict['verdict_source']} evidence verdict: {relation}"
            store._conn.execute(
                """INSERT INTO belief_revisions
                (belief_id, experience_id, before_statement, after_statement,
                 before_confidence, after_confidence, reason, confidence, created_at, batch_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    row["id"], source_experience_id, row["statement"], row["statement"],
                    confidence, next_confidence, reason, verdict_confidence, now, batch_id,
                ),
            )
            store._insert_evolution_event(
                experience_id=source_experience_id,
                domain="belief",
                subject=row["key"],
                before_state=row["statement"],
                after_state=row["statement"],
                reason=reason,
                confidence=verdict_confidence,
                emotional_valence=0.0,
                evidence=str(new_experience.get("summary") or new_experience),
                metadata={
                    "before_confidence": confidence,
                    "after_confidence": next_confidence,
                    "before_status": row["status"],
                    "after_status": status,
                    "verdict_source": verdict["verdict_source"],
                },
                batch_id=batch_id,
            )
    return {
        "revised": revised,
        "reinforced": reinforced,
        "open_questions_emitted": emitted_questions,
        **({"skipped_stale": skipped} if skipped else {}),
    }


def _related_belief_candidates(
    rows: list[sqlite3.Row],
    experience_text: str,
) -> list[sqlite3.Row]:
    beliefs = [_token_set(f"{row['key']} {row['statement']}") for row in rows]
    experience_tokens = telling(_token_set(experience_text), beliefs)
    if not experience_tokens:
        return []
    scored: list[tuple[float, sqlite3.Row]] = []
    for row, belief_tokens in zip(rows, beliefs):
        overlap = len(belief_tokens & experience_tokens)
        if overlap > 0:
            scored.append((overlap / max(1.0, len(belief_tokens)), row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _score, row in scored[:_MAX_REVISION_CANDIDATES]]


def _llm_revision_verdicts(
    llm_client: LLMBackend,
    candidates: list[sqlite3.Row],
    experience_text: str,
) -> list[dict[str, Any]] | None:
    from runtime.life_history import _extract_json

    system_prompt = (
        "You audit whether new evidence contradicts existing beliefs held by "
        "an evolving synthetic character. For EACH belief listed, judge the "
        "relation of the new experience to that belief. Return only strict "
        'JSON of the form {"verdicts": [{"key": "<belief key>", '
        '"relation": "contradicts"|"supports"|"unrelated", '
        '"confidence": 0..1}]} with exactly one entry per belief key. '
        "Use 'contradicts' only when the experience genuinely undermines the "
        "belief, 'supports' when it reinforces it, otherwise 'unrelated'."
    )
    beliefs_block = "\n".join(
        f"- key: {row['key']}\n  statement: {_trim(str(row['statement']), 300)}"
        for row in candidates
    )
    user_message = (
        f"Beliefs:\n{beliefs_block}\n\n"
        f"New experience:\n{_trim(experience_text, 6000)}"
    )
    try:
        raw = llm_client.generate(system_prompt, user_message)
    except (ResearchBudgetExceeded, ResearchStudyLimit):
        raise
    except Exception:
        return None
    data = _extract_json(raw)
    if not isinstance(data, dict):
        return None
    verdicts = data.get("verdicts")
    if not isinstance(verdicts, list):
        return None
    cleaned: list[dict[str, Any]] = []
    for item in verdicts:
        if not isinstance(item, dict):
            continue
        relation = str(item.get("relation") or "").strip().lower()
        if relation not in {"contradicts", "supports", "unrelated"}:
            continue
        cleaned.append({
            "key": str(item.get("key") or ""),
            "relation": relation,
            "confidence": _safe_float(item.get("confidence", 0.0), 0.0),
        })
    return cleaned if cleaned else None


# ---------------------------------------------------------------------------
# Open-question emission with theme-alias deduplication
# ---------------------------------------------------------------------------


def emit_open_question(
    store: LifeHistoryStore,
    *,
    prompt_text: str,
    source_kind: str,
    source_experience_id: int | None = None,
    source_belief_id: int | None = None,
    target_drive: str | None = None,
    priority: float = 0.5,
    metadata: dict[str, Any] | None = None,
    dedupe_signature: str | None = None,
) -> bool:
    if not prompt_text:
        return False
    prompt_text = _trim(str(prompt_text), 600)
    priority = _clamp(float(priority))
    if dedupe_signature is None:
        dedupe_signature = f"{source_belief_id or ''}|{target_drive or ''}"
    dedupe_signature = resolve_theme_signature(store, dedupe_signature)
    aliases = [
        dedupe_signature,
        *[
            row["alias"]
            for row in store._conn.execute(
                "SELECT alias FROM theme_aliases WHERE canonical = ?",
                (dedupe_signature,),
            ).fetchall()
        ],
    ]
    existing = store._conn.execute(
        f"""
        SELECT id FROM open_questions
        WHERE source_kind = ? AND status IN ('open','pursuing')
          AND COALESCE(json_extract(metadata_json, '$._dedupe'), '') IN ({','.join('?' for _ in aliases)})
        LIMIT 1
        """,
        (source_kind, *aliases),
    ).fetchone()
    if existing:
        return False
    merged_metadata = dict(metadata or {})
    merged_metadata["_dedupe"] = dedupe_signature
    metadata_json = json.dumps(merged_metadata, sort_keys=True, default=str)
    store._conn.execute(
        """
        INSERT INTO open_questions
        (created_at, prompt_text, source_kind, source_experience_id,
         source_belief_id, target_drive, status, priority,
         last_pursued_at, resolution_experience_id, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, 'open', ?, NULL, NULL, ?)
        """,
        (
            time.time(),
            prompt_text,
            source_kind,
            source_experience_id,
            source_belief_id,
            target_drive,
            priority,
            metadata_json,
        ),
    )
    return True


# ---------------------------------------------------------------------------
# Theme signatures
# ---------------------------------------------------------------------------


def derive_theme_signatures(
    digest: dict[str, Any],
    *,
    legacy: bool = False,
    opposite: bool = False,
) -> list[str]:
    signatures: list[str] = []
    for belief in _as_list(digest.get("beliefs")):
        if not isinstance(belief, dict):
            continue
        subject = _safe_label(str(belief.get("subject") or "worldview"))
        statement = str(belief.get("statement") or "")
        signatures.append(theme_signature(subject, statement, -1.0 if opposite else 1.0, legacy=legacy))
    for change in _as_list(digest.get("drive_changes")):
        if not isinstance(change, dict):
            continue
        name = _safe_label(str(change.get("name") or "drive"))
        delta = _safe_number(change.get("delta", 0.0), 0.0)
        sign_source = (-1.0 if delta >= 0 else 1.0) if opposite else delta
        signatures.append(
            theme_signature(f"drive:{name}", str(change.get("reason") or ""), sign_source, legacy=legacy)
        )
    for item in _as_list(digest.get("future_behavior")):
        text = str(item or "")
        if text.strip():
            signatures.append(
                theme_signature("future_behavior", text, -1.0 if opposite else 1.0, legacy=legacy)
            )
    seen: set[str] = set()
    unique: list[str] = []
    for signature in signatures:
        if signature and signature not in seen:
            seen.add(signature)
            unique.append(signature)
    return unique[:25]


def theme_signature(
    subject: str,
    text: str,
    sign_source: float,
    *,
    legacy: bool = False,
) -> str:
    tokens = [
        token
        for token in _WORD_RE.findall(f"{subject} {text}".lower())
        if len(token) > 2
        and token not in {
            "the", "and", "that", "this", "with", "from", "into", "when", "then",
            "should", "would", "could", "because", "experience",
        }
    ]
    keyword_set = sorted(set(tokens))[:8]
    sign = "pos" if sign_source >= 0 else "neg"
    prefix = (
        f"{_safe_label(subject, fallback='theme')}:{sign}:"
        if legacy
        else f"{_safe_label(subject, fallback='theme')}:"
    )
    raw = prefix + "|".join(keyword_set)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"{_safe_label(subject, fallback='theme')}:{sign}:{digest}"


def opposite_theme_signature(signature: str) -> str | None:
    parts = signature.split(":")
    if len(parts) != 3:
        return None
    subject, sign, digest = parts
    if sign == "pos":
        return f"{subject}:neg:{digest}"
    if sign == "neg":
        return f"{subject}:pos:{digest}"
    return None


def resolve_theme_signature(store: LifeHistoryStore, signature: str) -> str:
    row = store._conn.execute(
        "SELECT canonical FROM theme_aliases WHERE alias = ?",
        (signature,),
    ).fetchone()
    return str(row["canonical"]) if row else signature


def reconcile_theme_signatures(store: LifeHistoryStore, digest: dict[str, Any]) -> None:
    for opposite in (False, True):
        modern = derive_theme_signatures(digest, opposite=opposite)
        legacy = derive_theme_signatures(digest, legacy=True, opposite=opposite)
        for canonical, alias in zip(modern, legacy):
            old = store._conn.execute(
                "SELECT * FROM theme_signatures WHERE signature = ?", (alias,),
            ).fetchone()
            current = store._conn.execute(
                "SELECT * FROM theme_signatures WHERE signature = ?", (canonical,),
            ).fetchone()
            if old is not None and current is not None:
                store._conn.execute(
                    """UPDATE theme_signatures SET first_seen = ?, last_seen = ?,
                    reinforcement_count = ?, accrued_weight = ?, conflicting_count = ?
                    WHERE signature = ?""",
                    (
                        min(old["first_seen"], current["first_seen"]),
                        max(old["last_seen"], current["last_seen"]),
                        old["reinforcement_count"] + current["reinforcement_count"],
                        _clamp(old["accrued_weight"] + current["accrued_weight"]),
                        old["conflicting_count"] + current["conflicting_count"],
                        canonical,
                    ),
                )
                store._conn.execute("DELETE FROM theme_signatures WHERE signature = ?", (alias,))
            elif old is not None:
                store._conn.execute(
                    "UPDATE theme_signatures SET signature = ? WHERE signature = ?",
                    (canonical, alias),
                )
            store._conn.execute(
                "INSERT OR IGNORE INTO theme_aliases (alias, canonical) VALUES (?, ?)",
                (alias, canonical),
            )
    retained = {}
    for row in store._conn.execute(
        "SELECT * FROM open_questions WHERE source_kind='low_confidence' AND status IN ('open','pursuing') ORDER BY (status='pursuing') DESC, id"
    ).fetchall():
        metadata = json.loads(row["metadata_json"])
        signature = resolve_theme_signature(store, str(metadata.get("_dedupe") or ""))
        if signature in retained:
            metadata["superseded_by"] = retained[signature]
            store._conn.execute(
                "UPDATE open_questions SET status='superseded', metadata_json=? WHERE id=?",
                (json.dumps(metadata, sort_keys=True), row["id"]),
            )
        else:
            retained[signature] = row["id"]


def theme_state(store: LifeHistoryStore, signatures: list[str]) -> dict[str, float]:
    resolved = list({resolve_theme_signature(store, sig) for sig in signatures})
    if not resolved:
        return {
            "source_recurrence": 0.0,
            "consistency": 0.0,
            "recency_decay": 0.0,
        }
    now = time.time()
    rows = store._conn.execute(
        f"""
        SELECT * FROM theme_signatures
        WHERE signature IN ({','.join('?' for _ in resolved)})
        """,
        tuple(resolved),
    ).fetchall()
    if not rows:
        return {
            "source_recurrence": 0.0,
            "consistency": 0.0,
            "recency_decay": 0.0,
        }
    recurrence = sum(float(row["reinforcement_count"]) for row in rows)
    conflicts = sum(float(row["conflicting_count"]) for row in rows)
    consistency = (recurrence - conflicts) / max(1.0, recurrence + conflicts)
    latest_seen = max(float(row["last_seen"]) for row in rows)
    age_days = max(0.0, (now - latest_seen) / 86400.0)
    recency_decay = pow(0.5, age_days / 7.0)
    return {
        "source_recurrence": recurrence,
        "consistency": consistency,
        "recency_decay": recency_decay,
    }


def update_theme_signatures(store: LifeHistoryStore, signatures: list[str], weight: float) -> None:
    now = time.time()
    for signature in dict.fromkeys(resolve_theme_signature(store, item) for item in signatures):
        sibling = opposite_theme_signature(signature)
        conflicted = False
        if sibling is not None:
            conflicted = (
                store._conn.execute(
                    "UPDATE theme_signatures SET conflicting_count = conflicting_count + 1 "
                    "WHERE signature = ?",
                    (sibling,),
                ).rowcount
                > 0
            )
        row = store._conn.execute(
            "SELECT * FROM theme_signatures WHERE signature = ?",
            (signature,),
        ).fetchone()
        if row is None:
            store._conn.execute(
                """
                INSERT INTO theme_signatures
                (signature, first_seen, last_seen, reinforcement_count, accrued_weight, conflicting_count)
                VALUES (?, ?, ?, 1, ?, ?)
                """,
                (signature, now, now, weight, 1 if conflicted else 0),
            )
        else:
            store._conn.execute(
                """
                UPDATE theme_signatures
                SET last_seen = ?,
                    reinforcement_count = reinforcement_count + 1,
                    accrued_weight = ?,
                    conflicting_count = conflicting_count + ?
                WHERE signature = ?
                """,
                (
                    now,
                    _clamp(float(row["accrued_weight"]) + weight),
                    1 if conflicted else 0,
                    signature,
                ),
            )


# ---------------------------------------------------------------------------
# Ingest hooks for research mode
# ---------------------------------------------------------------------------


def prepare_research_ingest(
    store: LifeHistoryStore,
    *,
    digest: dict[str, Any],
    prepared_text: str,
    metadata: dict[str, Any],
    owner_material: bool,
    llm_client: LLMBackend | None,
) -> dict[str, Any]:
    """Prepare research-only theme signatures and belief revisions before transaction."""
    signatures = derive_theme_signatures(digest)
    metadata["theme_signatures"] = signatures
    revision_input = {
        "summary": digest["summary"],
        "emotional_impact": digest["emotional_impact"],
        "text_excerpt": prepared_text[:4000],
    }
    prepared_revisions = (
        []
        if metadata.get("development_only") or owner_material
        else prepare_belief_revisions(store, revision_input, llm_client=llm_client)
    )
    return {
        "signatures": signatures,
        "revision_input": revision_input,
        "prepared_revisions": prepared_revisions,
    }


def apply_research_ingest_revisions(
    store: LifeHistoryStore,
    *,
    experience_id: int,
    prepared_state: dict[str, Any],
    batch_id: str,
) -> dict[str, int]:
    return revise_beliefs_locked(
        store,
        {**prepared_state["revision_input"], "source_experience_id": experience_id},
        prepared=prepared_state["prepared_revisions"],
        batch_id=batch_id,
    )


def apply_research_ingest_mutations(
    store: LifeHistoryStore,
    *,
    experience_id: int,
    digest: dict[str, Any],
    title: str,
    source_type: str,
    influence_weight: float,
    owner_material: bool,
    self_inference: bool,
    undigested: bool,
    apply_mutations: bool,
    prepared_state: dict[str, Any],
    batch_id: str,
) -> list[dict[str, Any]]:
    """Apply research-only belief writes, future_behavior rows, theme updates, and undigested question."""
    evolution_events: list[dict[str, Any]] = []
    if apply_mutations:
        for belief in ([] if owner_material else digest["beliefs"]):
            if not isinstance(belief, dict):
                continue
            weighted = _weighted_belief(belief, influence_weight, digest["confidence"])
            event = store._apply_belief(experience_id, weighted, batch_id=batch_id)
            if event:
                evolution_events.append(event)
        for item in ([] if owner_material else digest["future_behavior"]):
            if not str(item).strip():
                continue
            event = store._insert_evolution_event(
                experience_id=experience_id,
                domain="worldview",
                subject="future_behavior",
                before_state="",
                after_state=str(item).strip(),
                reason="Experience suggested a future behavioral tendency.",
                confidence=_clamp(float(digest["confidence"]) * influence_weight),
                emotional_valence=digest["emotional_valence"],
                evidence=title,
                metadata={"influence_weight": influence_weight},
                batch_id=batch_id,
            )
            evolution_events.append(event)
        if not self_inference:
            update_theme_signatures(store, prepared_state["signatures"], influence_weight)

    if undigested:
        emit_open_question(
            store,
            prompt_text=(
                f"Experience '{_trim(title, 120)}' was recorded but could not "
                "be digested into identity changes (no usable language model). "
                "Re-ingest it when a model is available."
            ),
            source_kind="undigested_experience",
            source_experience_id=experience_id,
            priority=0.45,
            metadata={"batch_id": batch_id, "source_type": source_type},
            dedupe_signature=f"undigested|{source_type}|{_slug(title)}",
        )
    return evolution_events
