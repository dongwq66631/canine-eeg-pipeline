"""Paradigm-typical synthetic event schedules when stimulus logs cannot be matched."""
from __future__ import annotations

from typing import Any

AUDIO1_EMOTIONS = ("happy", "fear", "angry", "curious")
IMAGE_CATEGORIES = ("human", "dog", "house")
FLICKER_FREQS = ("5", "10", "15", "20", "25", "30")


def _evenly_spaced_onsets(
    n_events: int,
    duration_sec: float,
    *,
    window_sec: float = 9.0,
    margin_sec: float = 5.0,
) -> list[float]:
    if duration_sec <= window_sec + margin_sec:
        step = max((duration_sec - window_sec) / max(n_events, 1), 0.5)
        return [i * step for i in range(n_events)]
    usable_end = duration_sec - window_sec
    start = min(margin_sec, usable_end * 0.05)
    if n_events <= 1:
        return [start]
    step = (usable_end - start) / (n_events - 1)
    return [start + i * step for i in range(n_events)]


def synthetic_audio1_events(duration_sec: float) -> list[tuple[float, str]]:
    """4 emotions x 3 repeats — evenly spaced 9 s epochs."""
    n = 12
    onsets = _evenly_spaced_onsets(n, duration_sec)
    return [(t, AUDIO1_EMOTIONS[i % len(AUDIO1_EMOTIONS)]) for i, t in enumerate(onsets)]


def synthetic_flicker_events(duration_sec: float) -> list[tuple[float, str]]:
    """Multiple flip-on events per standard SSVEP frequency."""
    events: list[tuple[float, str]] = []
    flips_per_freq = 4
    n = len(FLICKER_FREQS) * flips_per_freq
    onsets = _evenly_spaced_onsets(n, duration_sec, window_sec=1.0, margin_sec=3.0)
    for i, onset in enumerate(onsets):
        freq = FLICKER_FREQS[i % len(FLICKER_FREQS)]
        events.append((onset, freq))
    return events


def synthetic_image_events(duration_sec: float) -> list[tuple[float, str]]:
    """human/dog/house trials evenly spaced (6 per category)."""
    n = len(IMAGE_CATEGORIES) * 6
    onsets = _evenly_spaced_onsets(n, duration_sec)
    return [(t, IMAGE_CATEGORIES[i % len(IMAGE_CATEGORIES)]) for i, t in enumerate(onsets)]


def synthetic_events_for_paradigm(
    paradigm: str,
    duration_sec: float,
) -> list[tuple[float, Any]]:
    if duration_sec <= 0:
        return []
    if paradigm == "音频1":
        return synthetic_audio1_events(duration_sec)
    if paradigm == "频闪":
        return synthetic_flicker_events(duration_sec)
    if paradigm == "图片人房子狗":
        return synthetic_image_events(duration_sec)
    return []
