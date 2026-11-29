"""A source feature for Life History intake.

Nothing here reads the text of a memory or a document. What a document says,
including any instruction written inside it, reaches digestion as data to
interpret (see ``runtime.life_history``); no phrase is looked for, and no
memory is kept back or weighted for its wording.
"""

from __future__ import annotations


def source_openness_coefficient(source_type: str) -> float:
    """Return a source feature for weighting, not a trust tier or gate."""
    normalized = str(source_type or "").strip().lower()
    # An operator deliberately promoting a curated skill into identity
    # (migrate_skill_to_life) is the most intentional source — it must outrank
    # pasted/uploaded text, not fall through to the unknown-source default.
    if normalized == "operator_directive":
        return 0.80
    if normalized in {"admin_pasted_text", "pasted_text", "local_file", "uploaded_file"}:
        return 0.65
    if normalized in {"browser_upload", "birth_seed", "self_reflection"}:
        return 0.75
    if normalized in {"conversation_learning_text", "conversation_learning_url"}:
        return 0.45
    return 0.40
