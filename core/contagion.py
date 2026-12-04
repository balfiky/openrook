"""Emotional contagion input: the speaker's expressed tone.

Tone is part of the model's reading of a message (``core/appraisal.py``). There
is no vocabulary or punctuation table here: without a reading the tone is
neutral and unknown. Mirroring into modulators is bounded and personality
weighted by the emotional engine.
"""

from __future__ import annotations

from typing import Protocol

from core.types import DetectedEmotion


class _LLMBackend(Protocol):
    def generate(self, system_prompt: str, user_message: str) -> str: ...


def tone_coupling(calm: float, trust: float) -> float:
    """How strongly a live speaker's tone pulls the character's mood per unit of intensity."""
    return (1 - calm) * trust


def neutral_tone() -> DetectedEmotion:
    """Unknown tone: mid arousal and valence, no intensity, no confidence in a reading."""
    return DetectedEmotion(arousal=0.5, valence=0.5, certainty=0.5, intensity=0.0)


def detect_emotion(text: str, llm_client: _LLMBackend | None = None) -> DetectedEmotion:
    """The tone of a message outside a reading: always unknown.

    The conversational turn does not call this: its tone arrives with the
    reading. Nothing here infers emotion from particular words or punctuation,
    and no model is asked; ``llm_client`` is accepted and unused.
    """
    return neutral_tone()
