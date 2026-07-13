"""Summarize clean / segment / feature output files for Feishu result-table columns."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, np.ndarray):
        return [str(x) for x in val.flatten().tolist()]
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    return [str(val)]


def _meta_field_names(data: dict, exclude: set[str]) -> list[str]:
    return sorted(k for k in data if not k.startswith("__") and k not in exclude)


def _json_compact(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def describe_clean_mat(path: Path) -> str:
    if not path.exists():
        return ""
    data = sio.loadmat(str(path), simplify_cells=True)
    clean = data.get("clean_data")
    ch_names = _as_str_list(data.get("channel_names"))
    summary = {
        "file": path.name,
        "main_array": "clean_data",
        "shape": list(clean.shape) if clean is not None else None,
        "layout": "channels×samples",
        "dtype": str(clean.dtype) if clean is not None else None,
        "unit": str(data.get("unit", "")),
        "fs_hz": float(data["fs"]) if "fs" in data else None,
        "n_channels": int(data["n_channels"]) if "n_channels" in data else (
            int(clean.shape[0]) if clean is not None else None
        ),
        "n_samples": int(clean.shape[1]) if clean is not None and clean.ndim == 2 else None,
        "duration_sec": (
            round(float(clean.shape[1]) / float(data["fs"]), 2)
            if clean is not None and "fs" in data and data["fs"]
            else None
        ),
        "channel_names": ch_names,
        "meta_fields": _meta_field_names(data, {"clean_data"}),
    }
    return _json_compact(summary)


def describe_segment_mat(path: Path) -> str:
    if not path.exists():
        return ""
    data = sio.loadmat(str(path), simplify_cells=True)
    signal = data.get("signal")
    ch_names = _as_str_list(data.get("channel_names"))
    summary = {
        "file": path.name,
        "main_array": "signal",
        "shape": list(signal.shape) if signal is not None else None,
        "layout": "channels×trials×samples",
        "dtype": str(signal.dtype) if signal is not None else None,
        "unit": str(data.get("unit", "")),
        "fs_hz": float(data["fs"]) if "fs" in data else None,
        "n_channels": int(data["n_channels"]) if "n_channels" in data else (
            int(signal.shape[0]) if signal is not None else None
        ),
        "n_trials": int(signal.shape[1]) if signal is not None and signal.ndim == 3 else None,
        "n_samples_per_trial": int(signal.shape[2]) if signal is not None and signal.ndim == 3 else None,
        "trial_duration_sec": (
            round(float(signal.shape[2]) / float(data["fs"]), 3)
            if signal is not None and signal.ndim == 3 and "fs" in data and data["fs"]
            else None
        ),
        "channel_names": ch_names,
        "meta_fields": _meta_field_names(data, {"signal"}),
    }
    return _json_compact(summary)


def describe_feature_mat(path: Path) -> str:
    if not path.exists():
        return ""
    data = sio.loadmat(str(path), simplify_cells=True)
    feat_mean = data.get("features_mean")
    summary: dict[str, Any] = {
        "file": path.name,
        "format": "mat",
        "n_trials": int(data["n_trials"]) if "n_trials" in data else None,
        "unit": str(data.get("unit", "")),
    }
    if feat_mean is not None:
        summary["features_mean_shape"] = list(feat_mean.shape)
        summary["layout"] = "trials×features"
    feat_names = _as_str_list(data.get("feature_names"))
    if feat_names:
        summary["feature_names"] = feat_names
    per_ch = data.get("features_per_channel")
    if per_ch is not None:
        summary["features_per_channel_shape"] = list(per_ch.shape)
        summary["per_channel_layout"] = "channels×trials×features"
    summary["meta_fields"] = _meta_field_names(
        data, {"features_mean", "features_per_channel", "feature_names", "trial_labels"},
    )
    return _json_compact(summary)


def describe_feature_json(path: Path) -> str:
    if not path.exists():
        return ""
    raw = json.loads(path.read_text(encoding="utf-8"))
    fields: dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, bool):
            fields[key] = val
        elif isinstance(val, (int, float)):
            fields[key] = round(float(val), 4) if isinstance(val, float) else val
        elif isinstance(val, dict):
            fields[key] = {"type": "object", "keys": sorted(val.keys())[:20]}
        elif isinstance(val, list):
            fields[key] = {"type": "list", "len": len(val)}
        else:
            fields[key] = str(val)
    summary = {
        "file": path.name,
        "format": "json",
        "field_count": len(fields),
        "fields": fields,
    }
    return _json_compact(summary)


def describe_feature_file(path: Path) -> str:
    """Describe feature output; supports .features.mat (preferred) and legacy .json."""
    if not path.exists():
        return ""
    if path.suffix == ".json" or path.name.endswith(".features.json"):
        return describe_feature_json(path)
    return describe_feature_mat(path)


def describe_output_triplet(
    clean_path: Path | str | None,
    segment_path: Path | str | None,
    feature_path: Path | str | None,
) -> dict[str, str]:
    clean_p = Path(clean_path) if clean_path else None
    seg_p = Path(segment_path) if segment_path else None
    feat_p = Path(feature_path) if feature_path else None
    return {
        "clean_schema": describe_clean_mat(clean_p) if clean_p else "",
        "segment_schema": describe_segment_mat(seg_p) if seg_p else "",
        "feature_schema": describe_feature_file(feat_p) if feat_p else "",
    }
