"""
Hostility detection from facial emotion labels.
Maps emotion classes to hostile vs non-hostile for security / threat awareness.
"""

from __future__ import annotations

# Emotions classified as hostile (aggression, threat, contempt)
HOSTILE_EMOTIONS = frozenset({"angry", "disgust"})

# Optional: include fear as hostile in high-alert settings
HOSTILE_IF_FEAR = False


def is_hostile(emotion_key: str | None, emotion_scores: dict | None = None) -> bool:
    """
    Return True if the dominant emotion or scores indicate hostility.
    emotion_key: dominant emotion from analyzer (e.g. 'angry', 'happy').
    emotion_scores: optional dict of emotion -> score for threshold-based decision.
    """
    if emotion_key is None:
        return False
    if emotion_key in HOSTILE_EMOTIONS:
        return True
    if HOSTILE_IF_FEAR and emotion_key == "fear":
        return True
    return False


def get_hostility_label(emotion_key: str | None, emotion_scores: dict | None = None) -> str:
    """Return 'Hostile' or 'Non-hostile' for display."""
    return "Hostile" if is_hostile(emotion_key, emotion_scores) else "Non-hostile"
