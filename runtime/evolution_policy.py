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
    # The owner's letter, skills, and documents the owner offers are read like any other
    # document: no source gets a larger share because the owner is behind it.
    if normalized in {"admin_pasted_text", "pasted_text", "local_file", "uploaded_file",
                      "owner_letter", "offered_document", "offered_skill"}:
        return 0.65
    if normalized in {"browser_upload", "birth_seed", "self_reflection"}:
        return 0.75
    if normalized in {"conversation_learning_text", "conversation_learning_url"}:
        return 0.45
    return 0.40
