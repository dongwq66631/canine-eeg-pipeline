"""Per-device empty acquisition channel profiles (V13 §1, §5.4)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from canine_eeg.config import ROOT

DEVICE_PROFILES_PATH = ROOT / "config" / "device_profiles.json"


def _load_profiles() -> dict[str, dict[str, Any]]:
    if not DEVICE_PROFILES_PATH.exists():
        return {}
    try:
        return json.loads(DEVICE_PROFILES_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_profiles(profiles: dict[str, dict[str, Any]]) -> None:
    DEVICE_PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEVICE_PROFILES_PATH.write_text(
        json.dumps(profiles, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def detect_empty_acquisition_channels(
    eeg: np.ndarray,
    channel_names: list[str],
    *,
    var_ratio_thresh: float = 0.001,
    abs_floor_uv: float = 1.0,
) -> list[str]:
    """
    Find channels that carry no real acquisition signal (flat / near-zero).
    Used once per device; result is stored in device_profiles.json.
    """
    if eeg.size == 0 or not channel_names:
        return []
    variances = np.var(eeg, axis=1)
    mean_abs = np.mean(np.abs(eeg), axis=1)
    active = variances[variances > 0]
    med_var = float(np.median(active)) if len(active) else 1.0
    flat_thresh = max(med_var * var_ratio_thresh, 1e-12)

    empty: list[str] = []
    for i, ch in enumerate(channel_names):
        if variances[i] <= 0:
            empty.append(ch)
        elif variances[i] < flat_thresh and mean_abs[i] < abs_floor_uv:
            empty.append(ch)
    return empty


def infer_active_channel_count(
    eeg: np.ndarray,
    channel_names: list[str],
    empty_channels: list[str],
) -> int:
    """Count contiguous active channels from the start when trailing slots are empty."""
    empty_set = set(empty_channels)
    active = [c for c in channel_names if c not in empty_set]
    if not active:
        return len(channel_names)
    if empty_channels and channel_names.index(active[-1]) == len(active) - 1:
        return len(active)
    return len(channel_names) - len(empty_channels)


def get_device_profile(device_label: str) -> dict[str, Any] | None:
    if not device_label:
        return None
    return _load_profiles().get(device_label)


def ensure_device_empty_channels(
    device_label: str,
    eeg: np.ndarray,
    channel_names: list[str],
    *,
    force_redetect: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """
    Return empty acquisition channels for this device.
    Detect once from raw data, then reuse stored profile on later files.
    """
    meta: dict[str, Any] = {"device_profile_source": "none"}
    if not device_label:
        detected = detect_empty_acquisition_channels(eeg, channel_names)
        meta["device_profile_source"] = "inline_detect_no_device_label"
        return detected, meta

    profiles = _load_profiles()
    existing = profiles.get(device_label)
    if existing and not force_redetect:
        empty = list(existing.get("empty_channels") or [])
        meta["device_profile_source"] = "stored_profile"
        meta["active_channel_count"] = existing.get("active_channel_count")
        return empty, meta

    empty = detect_empty_acquisition_channels(eeg, channel_names)
    active_count = infer_active_channel_count(eeg, channel_names, empty)
    profile = {
        "empty_channels": empty,
        "active_channel_count": active_count,
        "total_channels_seen": len(channel_names),
        "detection": "auto_from_sample",
    }
    profiles[device_label] = profile
    _save_profiles(profiles)
    meta["device_profile_source"] = "newly_detected"
    meta["active_channel_count"] = active_count
    return empty, meta
