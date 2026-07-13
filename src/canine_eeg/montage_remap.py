"""Remap EEG channels to standard montage order using electrode placement txt."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

STANDARD_MONTAGE: list[str] = [
    "Fp1", "F3", "P3", "O1", "Fp2", "F4", "O2", "P4", "Cz", "Oz", "T3", "T4",
]

_ELECTRODE_ALIASES = {
    "FP1": "Fp1",
    "FP2": "Fp2",
    "FPZ": "Fpz",
    "FZ": "Fz",
    "CZ": "Cz",
    "PZ": "Pz",
    "OZ": "Oz",
    "O1": "O1",
    "O2": "O2",
    "T3": "T3",
    "T4": "T4",
    "T5": "T5",
    "T6": "T6",
    "P3": "P3",
    "P4": "P4",
    "F3": "F3",
    "F4": "F4",
    "F7": "F7",
    "F8": "F8",
    "CP1": "CP1",
    "CP2": "CP2",
    "CP5": "CP5",
    "CP6": "CP6",
}


@dataclass(frozen=True)
class MontageMapping:
    recorded: tuple[str, ...]
    real: tuple[str, ...]

    def source_indices_and_names(self, data_channel_names: list[str]) -> tuple[list[int], list[str]]:
        rec_to_real: dict[str, str] = {}
        for rec, real in zip(self.recorded, self.real):
            rec_to_real[_channel_key(rec)] = normalize_electrode(real)

        idx_to_real: dict[int, str] = {}
        for i, ch in enumerate(data_channel_names):
            key = _channel_key(ch)
            if key in rec_to_real:
                idx_to_real[i] = rec_to_real[key]
            else:
                norm = normalize_electrode(str(ch))
                if norm:
                    idx_to_real[i] = norm

        real_to_idx: dict[str, int] = {}
        for i, name in idx_to_real.items():
            real_to_idx.setdefault(name, i)

        out_idx: list[int] = []
        out_names: list[str] = []
        for target in STANDARD_MONTAGE:
            if target in real_to_idx:
                out_idx.append(real_to_idx[target])
                out_names.append(target)
        return out_idx, out_names


DEFAULT_GTECH_EEG8 = MontageMapping(
    tuple(f"EEG{i}" for i in range(1, 9)),
    ("Fp1", "F3", "P3", "O1", "Fp2", "F4", "Cz", "O2"),
)


def fallback_mapping_for_channels(channel_names: list[str]) -> MontageMapping | None:
    names = [_channel_key(str(c)) for c in channel_names]
    if len(names) >= 8 and all(re.fullmatch(r"EEG\d+", n) for n in names[:8]):
        return DEFAULT_GTECH_EEG8
    return None


def normalize_electrode(name: str) -> str:
    raw = (name or "").strip()
    if not raw:
        return ""
    compact = re.sub(r"\s+", "", raw)
    upper = compact.upper()
    if upper in _ELECTRODE_ALIASES:
        return _ELECTRODE_ALIASES[upper]
    if len(compact) >= 2 and compact[0].isalpha():
        prefix = compact[:1].upper() + compact[1:2].lower()
        suffix = compact[2:]
        if suffix.isdigit():
            return prefix + suffix
        if len(compact) >= 3 and compact[1].islower() and compact[2:].isdigit():
            return compact[0].upper() + compact[1].lower() + compact[2:]
    return compact


def _channel_key(name: str) -> str:
    s = re.sub(r"\s+", "", (name or "").strip()).upper()
    m = re.fullmatch(r"EEG(\d+)", s)
    if m:
        return f"EEG{m.group(1)}"
    return s


def parse_montage_txt(text: str) -> MontageMapping:
    recorded: list[str] = []
    real: list[str] = []
    section: str | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line in ("记录", "真实"):
            section = line
            continue
        if line.startswith("数字") or line.startswith("物理"):
            section = None
            continue
        if section == "记录":
            recorded = [str(x) for x in ast.literal_eval(line)]
        elif section == "真实":
            real = [str(x) for x in ast.literal_eval(line)]
    if not recorded or not real:
        raise ValueError("montage txt missing 记录/真实 sections")
    n = min(len(recorded), len(real))
    if len(recorded) != len(real):
        recorded = recorded[:n]
        real = real[:n]
    return MontageMapping(tuple(recorded), tuple(normalize_electrode(x) for x in real))


def remap_signal_2d(signal: np.ndarray, indices: list[int]) -> np.ndarray:
    if signal.ndim != 2:
        raise ValueError(f"expected 2D signal, got {signal.ndim}D")
    if not indices:
        return signal.copy()
    return signal[np.array(indices, dtype=int), :].copy()


def remap_signal_3d(signal: np.ndarray, indices: list[int]) -> np.ndarray:
    if signal.ndim != 3:
        raise ValueError(f"expected 3D signal, got {signal.ndim}D")
    if not indices:
        return signal.copy()
    return signal[np.array(indices, dtype=int), :, :].copy()


def remap_bad_channels(
    bad_channels: list[str],
    data_channel_names: list[str],
    mapping: MontageMapping,
) -> list[str]:
    if not bad_channels:
        return []
    rec_to_real = {
        _channel_key(rec): normalize_electrode(real)
        for rec, real in zip(mapping.recorded, mapping.real)
    }
    idx_to_real = {}
    for i, ch in enumerate(data_channel_names):
        key = _channel_key(ch)
        if key in rec_to_real:
            idx_to_real[i] = rec_to_real[key]
        else:
            idx_to_real[i] = normalize_electrode(str(ch))

    out: list[str] = []
    for bad in bad_channels:
        key = _channel_key(str(bad))
        if key in rec_to_real:
            name = rec_to_real[key]
            if name in STANDARD_MONTAGE:
                out.append(name)
            continue
        norm = normalize_electrode(str(bad))
        if norm in STANDARD_MONTAGE:
            out.append(norm)
    return sorted(set(out))


def needs_remap(channel_names: Any) -> bool:
    if channel_names is None:
        return True
    names = [normalize_electrode(str(x)) for x in np.atleast_1d(channel_names).tolist()]
    if not names:
        return True
    if any(re.fullmatch(r"EEG\d+", _channel_key(n)) for n in names):
        return True
    target = [n for n in STANDARD_MONTAGE if n in names]
    return names != target


def mapping_from_channel_names(channel_names: list[str]) -> MontageMapping | None:
    recorded = [str(c) for c in channel_names]
    real = [normalize_electrode(str(c)) for c in channel_names]
    if not any(real):
        return None
    return MontageMapping(tuple(recorded), tuple(real))


def _as_str_list(arr: Any) -> list[str]:
    if arr is None:
        return []
    flat = np.atleast_1d(arr)
    return [str(x) for x in flat.tolist()]


def apply_remap_to_mat_dict(data: dict[str, Any], mapping: MontageMapping) -> dict[str, Any]:
    """Return updated variables for a loaded .mat dict (does not save)."""
    ch_key = "channel_names" if "channel_names" in data else "ch_names"
    old_names = _as_str_list(data.get(ch_key))
    if not old_names:
        raise ValueError("mat file has no channel_names")
    if not needs_remap(old_names):
        target = [n for n in STANDARD_MONTAGE if n in old_names]
        if target and target == old_names:
            return data
    indices, new_names = mapping.source_indices_and_names(old_names)
    if not indices:
        raise ValueError(f"no channels matched standard montage for {old_names}")

    out = dict(data)
    name_arr = np.array(new_names, dtype=object)

    if "clean_data" in out:
        out["clean_data"] = remap_signal_2d(np.asarray(out["clean_data"]), indices)
    if "eeg_data" in out:
        out["eeg_data"] = remap_signal_2d(np.asarray(out["eeg_data"]), indices)
    if "signal" in out:
        sig = np.asarray(out["signal"])
        out["signal"] = remap_signal_3d(sig, indices) if sig.ndim == 3 else remap_signal_2d(sig, indices)

    if "features_per_channel" in out:
        fc = np.asarray(out["features_per_channel"])
        if fc.ndim == 3:
            out["features_per_channel"] = fc[np.array(indices, dtype=int), :, :].copy()

    out[ch_key] = name_arr
    out["channel_names"] = name_arr
    out["n_channels"] = len(new_names)

    if "bad_channels" in out:
        bad_raw = out["bad_channels"]
        if isinstance(bad_raw, str) and bad_raw.strip():
            import json

            try:
                bad_list = json.loads(bad_raw)
            except json.JSONDecodeError:
                bad_list = [bad_raw]
        elif isinstance(bad_raw, (list, tuple, np.ndarray)):
            bad_list = _as_str_list(bad_raw)
        else:
            bad_list = []
        remapped = remap_bad_channels(bad_list, old_names, mapping)
        out["bad_channels"] = np.array(remapped, dtype=object) if remapped else np.array([], dtype=object)

    out["montage_remap_applied"] = True
    out["montage_order"] = np.array(STANDARD_MONTAGE, dtype=object)
    return out
