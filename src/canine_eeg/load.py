"""V13 data import: multi-format load, unit standardization, EEG/IMU separation."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from canine_eeg.config import SKILL_SCRIPTS

if SKILL_SCRIPTS.exists():
    sys.path.insert(0, str(SKILL_SCRIPTS))

IMU_PREFIXES = ("Acc", "Gyro", "Quat")


@dataclass
class EEGData:
    eeg_signal: np.ndarray  # ch x samples, uV
    fs: float
    channel_names: list[str]
    has_imu: bool = False
    imu_signal: np.ndarray | None = None
    imu_channel_names: list[str] = field(default_factory=list)
    unit: str = "uV"
    events: list[tuple[float, Any]] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    source_path: str = ""


def fallback_detect_imu(channel_names: list[str]) -> tuple[bool, list[str], list[str]]:
    imu = [c for c in channel_names if c.upper().startswith(tuple(p.upper() for p in IMU_PREFIXES))]
    eeg = [c for c in channel_names if c not in imu]
    return bool(imu), eeg, imu


def separate_eeg_imu(signal: np.ndarray, channel_names: list[str], registry_channel_count: int | None):
    has_imu_by_name, eeg_by_name, imu_by_name = fallback_detect_imu(channel_names)
    warning = None
    if registry_channel_count is not None:
        eeg_by_pos = channel_names[:registry_channel_count]
        imu_by_pos = channel_names[registry_channel_count:]
        if set(eeg_by_pos) != set(eeg_by_name):
            warning = "name_and_position_mismatch"
        eeg_channels, imu_channels = eeg_by_pos, imu_by_pos
    else:
        eeg_channels, imu_channels = eeg_by_name, imu_by_name
        warning = "no_registry_channel_count_fallback_to_name_only"
    eeg_idx = [channel_names.index(c) for c in eeg_channels]
    imu_idx = [channel_names.index(c) for c in imu_channels]
    eeg_signal = signal[eeg_idx, :]
    imu_signal = signal[imu_idx, :] if imu_idx else None
    return eeg_signal, imu_signal, eeg_channels, imu_channels, warning


def standardize_unit_to_uv(eeg_signal: np.ndarray, source_format: str) -> tuple[np.ndarray, str]:
    fmt = source_format.lower()
    if fmt in ("edf", "bdf", "brainvision", "eeglab", "cnt", "gdf"):
        eeg_signal = eeg_signal * 1e6
    p95 = float(np.percentile(np.abs(eeg_signal), 95))
    if p95 < 0.01:
        eeg_signal = eeg_signal * 1e6
        return eeg_signal, "auto_corrected_from_V"
    if p95 > 5000:
        eeg_signal = eeg_signal / 1e3
        return eeg_signal, "auto_corrected_from_nV_or_gain_mismatch"
    return eeg_signal, "verified_uV"


def infer_symmetric_pairs(channel_names: list[str]) -> list[list[str]]:
    pairs: list[list[str]] = []
    parsed: dict[str, dict[int, str]] = {}
    for ch in channel_names:
        m = re.match(r"([A-Za-z]+)(\d+)$", ch)
        if m:
            parsed.setdefault(m.group(1), {})[int(m.group(2))] = ch
    for nums in parsed.values():
        for odd in [n for n in nums if n % 2 == 1]:
            even = odd + 1
            if even in nums:
                pairs.append([nums[odd], nums[even]])
    return pairs


def load_eeg_file(filepath: str | Path, device: dict | None = None) -> EEGData | None:
    from preprocessing import load_file  # type: ignore

    path = Path(filepath)
    if not path.exists():
        return None
    ext = path.suffix.lower().lstrip(".")
    raw = load_file(str(path))
    if raw is None:
        return None

    data_v = raw.get_data()
    ch_names = list(raw.ch_names)
    fs = float(raw.info["sfreq"])
    data_uv, unit_note = standardize_unit_to_uv(data_v, ext)

    reg_count = device.get("channel_count") if device else None
    eeg, imu, eeg_ch, imu_ch, split_warn = separate_eeg_imu(data_uv, ch_names, reg_count)

    events: list[tuple[float, Any]] = []
    if hasattr(raw, "annotations") and len(raw.annotations) > 0:
        for i in range(len(raw.annotations)):
            events.append((float(raw.annotations.onset[i]), str(raw.annotations.description[i])))

    return EEGData(
        eeg_signal=eeg,
        fs=fs,
        channel_names=eeg_ch,
        has_imu=imu is not None and imu.size > 0,
        imu_signal=imu,
        imu_channel_names=imu_ch,
        events=events,
        metadata={
            "source_format": ext,
            "unit_note": unit_note,
            "channel_split_warning": split_warn,
            "symmetric_pairs": infer_symmetric_pairs(eeg_ch),
        },
        source_path=str(path),
    )
