"""Tone without a vocabulary: a model reads it, or it is unknown."""

import pytest

from core.contagion import detect_emotion, neutral_tone
from core.types import DetectedEmotion


class TestToneWithoutAModel:
    """No words, capitals or punctuation carry a tone on their own."""

    @pytest.mark.parametrize("text", [
        "Let's look at the code.", "", "   ",
        "I am furious and I hate every part of this",
        "THIS IS THE WORST THING EVER!!!",
        "thank you so much, that was wonderful",
        "okay...", "أنا غاضب جدا من هذا", "これは本当に素晴らしい",
    ])
    def test_tone_is_neutral_and_unknown(self, text):
        assert detect_emotion(text) == neutral_tone() == DetectedEmotion(
            arousal=0.5, valence=0.5, certainty=0.5, intensity=0.0)

    def test_returns_detected_emotion_type(self):
        assert isinstance(detect_emotion("hello"), DetectedEmotion)
