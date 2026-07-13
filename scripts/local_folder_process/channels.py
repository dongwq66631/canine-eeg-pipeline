"""Canonical channel order and reorder helpers for local folder pipeline."""
from __future__ import annotations

import numpy as np

from canine_eeg.montage_remap import normalize_electrode

# 保存顺序：缺失电极跳过，后续前移；名称用此大小写
CANONICAL_CHANNEL_ORDER: list[str] = [
    "Fp1", "F3", "P3", "O1", "Fp2", "F4", "O2", "P4", "Cz", "Oz", "T3", "T4",
]


def _name_to_index(channel_names: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for i, ch in enumerate(channel_names):
        norm = normalize_electrode(str(ch))
        if norm and norm not in mapping:
            mapping[norm] = i
    return mapping


def pick_channel_order(channel_names: list[str]) -> tuple[list[int], list[str]]:
    """Return indices into source data and canonical names in required order."""
    src = _name_to_index(channel_names)
    indices: list[int] = []
    names: list[str] = []
    for target in CANONICAL_CHANNEL_ORDER:
        if target in src:
            indices.append(src[target])
            names.append(target)
    if not indices:
        return list(range(len(channel_names))), list(channel_names)
    return indices, names


def reorder_2d(eeg: np.ndarray, channel_names: list[str]) -> tuple[np.ndarray, list[str]]:
    idx, names = pick_channel_order(channel_names)
    return eeg[np.array(idx, dtype=int), :].copy(), names


def reorder_3d(seg: np.ndarray, channel_names: list[str]) -> tuple[np.ndarray, list[str]]:
    idx, names = pick_channel_order(channel_names)
    return seg[np.array(idx, dtype=int), :, :].copy(), names


def remap_channel_list(channels: list[str], available: list[str]) -> list[str]:
    """Keep bad-channel names that exist in reordered montage."""
    avail = set(available)
    out: list[str] = []
    for ch in channels:
        norm = normalize_electrode(str(ch))
        if norm in avail:
            out.append(norm)
    return out


def apply_to_eegdata(eeg_data) -> list[str]:
    """Reorder EEGData.eeg_signal in place; return new channel_names."""
    eeg, names = reorder_2d(eeg_data.eeg_signal, eeg_data.channel_names)
    eeg_data.eeg_signal = eeg
    eeg_data.channel_names = names
    return names
