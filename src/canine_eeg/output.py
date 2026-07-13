"""Segmentation, feature extraction, MAT output, batch validation (V13 §6.7, §15.1)."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
from scipy.signal import welch

DEFAULT_PARADIGMS: dict[str, dict] = {
    "静息": {
        "paradigm_id": "resting",
        "segmentation_strategy": "trial_direct",
        "window_sec": 9.0,
        "grouping_key": None,
        "output_naming_pattern": "{subject}_{paradigm}_segment.mat",
        "needs_averaging": False,
    },
    "音频1": {
        "paradigm_id": "audio_emotion",
        "segmentation_strategy": "trial_direct",
        "window_sec": 9.0,
        "grouping_key": "emotion",
        "output_naming_pattern": "{subject}_{paradigm}_{emotion}_segment.mat",
        "needs_averaging": False,
    },
    "频闪": {
        "paradigm_id": "flicker",
        "segmentation_strategy": "trial_direct",
        "window_sec": 9.0,
        "grouping_key": "flicker_freq",
        "output_naming_pattern": "{subject}_{paradigm}_{freq}Hz_segment.mat",
        "needs_averaging": True,
        "erp_analysis": {
            "enabled": True,
            "strategy": "flicker_window_average",
            "epoch_pre_sec": 0.0,
            "epoch_post_sec": 1.0,
            "grouping_key": "flicker_freq",
            "peaks": ["N100"],
            "n100_window_ms": (80, 150),
        },
    },
    "图片人房子狗": {
        "paradigm_id": "image_n100",
        "segmentation_strategy": "trial_direct",
        "window_sec": 9.0,
        "grouping_key": "category",
        "output_naming_pattern": "{subject}_{paradigm}_{category}_segment.mat",
        "needs_averaging": False,
        "erp_analysis": {
            "enabled": True,
            "strategy": "erp_locked",
            "epoch_pre_sec": 0.1,
            "epoch_post_sec": 1.0,
            "baseline": (-0.1, 0.0),
            "grouping_key": "category",
            "categories": ["human", "dog", "house"],
            "peaks": ["P100", "N100"],
            "p100_window_ms": (60, 120),
            "n100_window_ms": (80, 150),
        },
    },
}


def route_by_paradigm(paradigm_labels: list[str], registry: dict[str, dict]) -> dict:
    label = paradigm_labels[0] if paradigm_labels else "unknown"
    if label in registry:
        return registry[label]
    return {
        "paradigm_id": label,
        "segmentation_strategy": "trial_direct",
        "window_sec": 9.0,
        "grouping_key": None,
        "output_naming_pattern": "{subject}_{paradigm}_segment.mat",
        "needs_averaging": False,
        "paradigm_config": "default_fallback",
    }


def segment_sliding_window(eeg: np.ndarray, fs: float, win_sec: float = 2.0, overlap: float = 0.5) -> np.ndarray:
    n_ch = eeg.shape[0]
    win = int(win_sec * fs)
    step = max(1, int(win * (1 - overlap)))
    trials = [eeg[:, s : s + win] for s in range(0, eeg.shape[1] - win, step)]
    if not trials:
        return np.empty((n_ch, 0, win))
    return np.stack(trials, axis=1)


def _normalize_events(events: list) -> list[dict[str, Any]]:
    """Convert EEGData.events tuples or dicts to {onset, label} records."""
    out: list[dict[str, Any]] = []
    for item in events or []:
        if isinstance(item, dict):
            onset = float(item.get("onset", item.get("timestamp", 0)))
            label = item.get("label", item.get("condition", item.get("emotion", "")))
            out.append({"onset": onset, "label": label})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append({"onset": float(item[0]), "label": item[1]})
    return out


def process_flicker_paradigm(
    eeg: np.ndarray,
    events: list,
    fs: float,
    win_sec: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """V13 §11.2 — per-frequency 0-1000ms epoch stack/average."""
    win_samples = int(win_sec * fs)
    norm = _normalize_events(events)
    by_freq: dict[str, list[np.ndarray]] = {}
    for ev in norm:
        freq = str(ev["label"])
        start = int(ev["onset"] * fs)
        end = start + win_samples
        if end <= eeg.shape[1]:
            by_freq.setdefault(freq, []).append(eeg[:, start:end])
    out: dict[str, dict[str, Any]] = {}
    for freq, trials in by_freq.items():
        if not trials:
            continue
        arr = np.stack(trials, axis=1)
        out[freq] = {
            "single_trials": arr,
            "averaged_waveform": arr.mean(axis=1),
            "n_trials_averaged": arr.shape[1],
        }
    return out


def segment_trials(
    eeg: np.ndarray,
    fs: float,
    paradigm_cfg: dict,
    events: list | None = None,
    *,
    overlap: float | None = None,
) -> tuple[np.ndarray, list[Any], str]:
    """
    V13 §11.1 — paradigm-driven segmentation.
    Returns (segments ch×trial×sample, trial_labels, strategy_used).
    """
    n_ch = eeg.shape[0]
    win_sec = float(paradigm_cfg.get("window_sec", 9.0))
    win_samples = max(1, int(win_sec * fs))
    strategy = paradigm_cfg.get("segmentation_strategy", "sliding_window")
    norm_events = _normalize_events(events or [])

    if strategy == "trial_direct" and norm_events:
        trials, labels = [], []
        for ev in norm_events:
            start = int(ev["onset"] * fs)
            end = start + win_samples
            if end <= eeg.shape[1]:
                trials.append(eeg[:, start:end])
                labels.append(ev.get("label") or len(labels))
        seg = np.stack(trials, axis=1) if trials else np.empty((n_ch, 0, win_samples))
        return seg, labels, "trial_direct"

    if strategy == "erp_locked" and norm_events:
        pre, post = int(0.2 * fs), int(0.8 * fs)
        win_len = pre + post
        trials, labels = [], []
        for ev in norm_events:
            center = int(ev["onset"] * fs)
            start, end = center - pre, center + post
            if start >= 0 and end <= eeg.shape[1]:
                trials.append(eeg[:, start:end])
                labels.append(ev.get("label") or len(labels))
        seg = np.stack(trials, axis=1) if trials else np.empty((n_ch, 0, win_len))
        return seg, labels, "erp_locked"

    if strategy == "trial_direct":
        ov = 0.0 if overlap is None else overlap
        seg = segment_sliding_window(eeg, fs, win_sec=win_sec, overlap=ov)
        labels = list(range(seg.shape[1]))
        return seg, labels, "trial_direct_fixed_window"

    ov = 0.5 if overlap is None else overlap
    seg = segment_sliding_window(eeg, fs, win_sec=win_sec, overlap=ov)
    labels = list(range(seg.shape[1]))
    return seg, labels, strategy if strategy != "trial_direct" else "sliding_window"


def format_segment_filename(
    pattern: str,
    *,
    subject: str,
    paradigm: str,
    group_value: str | None = None,
    freq: str | None = None,
    category: str | None = None,
    emotion: str | None = None,
) -> str:
    safe = lambda s: str(s).replace("/", "_").replace("\\", "_")
    ctx = {
        "subject": safe(subject),
        "paradigm": safe(paradigm),
        "emotion": safe(emotion or group_value or "all"),
        "freq": safe(freq or group_value or ""),
        "category": safe(category or group_value or ""),
    }
    try:
        return pattern.format(**ctx)
    except KeyError:
        return f"{ctx['subject']}_{ctx['paradigm']}_segment.mat"


def group_segments_by_key(
    segmented: np.ndarray,
    trial_labels: list[Any],
    grouping_key: str | None,
) -> dict[str, tuple[np.ndarray, list[Any]]]:
    """Split ch×trial×sample array by grouping_key label (e.g. emotion)."""
    if segmented.shape[1] == 0:
        return {"all": (segmented, trial_labels)}
    if not grouping_key or not trial_labels:
        return {"all": (segmented, trial_labels)}

    groups: dict[str, list[int]] = {}
    for idx, label in enumerate(trial_labels):
        key = str(label) if label not in (None, "") else "unknown"
        groups.setdefault(key, []).append(idx)

    if len(groups) <= 1 and "all" not in groups:
        only_key = next(iter(groups))
        if only_key.isdigit():
            return {"all": (segmented, trial_labels)}

    out: dict[str, tuple[np.ndarray, list[Any]]] = {}
    for key, indices in groups.items():
        out[key] = (segmented[:, indices, :], [trial_labels[i] for i in indices])
    return out


def extract_features_per_trial(
    segmented: np.ndarray,
    fs: float,
    trial_labels: list[Any] | None = None,
) -> dict[str, Any]:
    """Per-segment feature vectors (V13 §13 / §14.2)."""
    n_trials = segmented.shape[1]
    trials_out: list[dict[str, Any]] = []
    for i in range(n_trials):
        feats = extract_features(segmented[:, i, :], fs)
        summary = {k: float(np.mean(v)) for k, v in feats.items()}
        per_ch = {k: [round(float(x), 4) for x in v] for k, v in feats.items()}
        entry: dict[str, Any] = {
            "trial_id": i,
            "label": trial_labels[i] if trial_labels and i < len(trial_labels) else i,
            "features_mean": summary,
            "features_per_channel": per_ch,
        }
        trials_out.append(entry)
    return {"n_trials": n_trials, "trials": trials_out}


def legacy_json_to_feature_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Convert flat legacy .features.json (single vector) to per-trial payload."""
    if "trials" in data and "n_trials" in data:
        return data
    band_keys = sorted(
        k for k in data
        if k.endswith("_power")
        or k.endswith("_relative")
        or k.endswith("_frequency")
        or k in ("spectral_entropy", "spectral_centroid", "spectral_bandwidth")
    )
    if not band_keys:
        return {"n_trials": 0, "trials": []}
    summary = {k: float(data[k]) for k in band_keys}
    trial = {
        "trial_id": 0,
        "label": 0,
        "features_mean": summary,
        "features_per_channel": {},
    }
    payload: dict[str, Any] = {"n_trials": 1, "trials": [trial]}
    for key in (
        "group_key", "group_value",
        "processed_mean_abs_uv", "processed_median_abs_uv",
        "processed_delta_ratio", "processed_delta_ratio_pct", "health",
    ):
        if key in data:
            payload[key] = data[key]
    return payload


def convert_features_json_file(json_path: Path, *, segment_mat_path: Path | None = None) -> Path:
    """Write .features.mat next to legacy JSON; recompute from segment MAT when available."""
    mat_path = feature_mat_path(json_path.parent / json_path.name.replace(".features.json", "_segment.mat"))
    if json_path.name.endswith("_segment.features.json"):
        mat_path = json_path.with_suffix(".mat")  # .features.json -> .features.mat wrong
        mat_path = Path(str(json_path).replace(".features.json", ".features.mat"))

    seg_path = segment_mat_path
    if seg_path is None:
        candidate = Path(str(json_path).replace(".features.json", ".mat"))
        seg_path = candidate if candidate.exists() else None

    if seg_path and seg_path.exists():
        import scipy.io as sio

        seg = sio.loadmat(str(seg_path), simplify_cells=True)
        signal = seg.get("signal")
        fs = float(seg.get("fs", 250))
        labels = list(seg.get("trial_labels") or [])
        if signal is not None:
            if signal.ndim == 2:
                signal = signal[:, np.newaxis, :]
            payload = extract_features_per_trial(signal, fs, labels or None)
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            for key in (
                "health", "group_key", "group_value",
                "processed_mean_abs_uv", "processed_median_abs_uv",
                "processed_delta_ratio", "processed_delta_ratio_pct",
            ):
                if key in raw:
                    payload[key] = raw[key]
            save_features_mat(mat_path, payload)
            return mat_path

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    save_features_mat(mat_path, legacy_json_to_feature_payload(raw))
    return mat_path


def save_features_json(path: Path, feature_payload: dict[str, Any]) -> None:
    """Deprecated — use save_features_mat. Kept for backward compatibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(feature_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def feature_payload_to_mat_vars(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert nested feature payload to MATLAB-friendly variables."""
    mat: dict[str, Any] = {"unit": "uV"}
    mat["n_trials"] = int(payload.get("n_trials", 0))
    trials = payload.get("trials") or []
    if trials:
        feature_keys = sorted(trials[0].get("features_mean", {}).keys())
        mat["feature_names"] = np.array(feature_keys, dtype=object)
        mat["features_mean"] = np.array(
            [[t["features_mean"].get(k, np.nan) for k in feature_keys] for t in trials],
            dtype=np.float64,
        )
        mat["trial_labels"] = np.array(
            [t.get("label", i) for i, t in enumerate(trials)], dtype=object,
        )
        first_fc = trials[0].get("features_per_channel") or {}
        if first_fc and feature_keys:
            n_ch = len(first_fc.get(feature_keys[0], []))
            n_trials = len(trials)
            per_ch = np.zeros((n_ch, n_trials, len(feature_keys)), dtype=np.float64)
            for ti, t in enumerate(trials):
                fc = t.get("features_per_channel") or {}
                for fi, k in enumerate(feature_keys):
                    vals = fc.get(k, [0.0] * n_ch)
                    per_ch[:, ti, fi] = vals[:n_ch]
            mat["features_per_channel"] = per_ch
    for key in (
        "group_key", "group_value",
        "processed_mean_abs_uv", "processed_median_abs_uv",
        "processed_delta_ratio", "processed_delta_ratio_pct",
    ):
        if key in payload and payload[key] not in (None, ""):
            mat[key] = payload[key]
    if payload.get("health"):
        mat["health_json"] = json.dumps(payload["health"], ensure_ascii=False)
    return mat


_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # numpy 1.x / 2.x


def _spectral_metrics(freqs: np.ndarray, psd: np.ndarray) -> dict[str, np.ndarray]:
    """Global spectral descriptors on 0.5–45 Hz (Welch PSD, per channel)."""
    spec_idx = (freqs >= 0.5) & (freqs <= 45.0)
    f = freqs[spec_idx]
    p = psd[:, spec_idx]
    p_sum = np.maximum(_trapz(p, f, axis=-1), 1e-12)

    peak_idx = np.argmax(p, axis=-1)
    centroid = _trapz(f * p, f, axis=-1) / p_sum

    cumsum = np.cumsum(p, axis=-1)
    half = 0.5 * p_sum[:, np.newaxis]
    median_idx = np.argmax(cumsum >= half, axis=-1)

    p_norm = np.maximum(p / p_sum[:, np.newaxis], 1e-12)
    entropy = -np.sum(p_norm * np.log(p_norm), axis=-1)
    n_bins = p.shape[-1]
    entropy /= np.log(n_bins) if n_bins > 1 else 1.0

    diff = f - centroid[:, np.newaxis]
    bandwidth = np.sqrt(_trapz((diff ** 2) * p, f, axis=-1) / p_sum)

    return {
        "total_power": p_sum,
        "peak_frequency": f[peak_idx],
        "mean_frequency": centroid,
        "median_frequency": f[median_idx],
        "spectral_entropy": entropy,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
    }


def extract_features(eeg_trial: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    freqs, psd = welch(eeg_trial, fs=fs, axis=-1)
    bands = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 50)}
    features: dict[str, np.ndarray] = {}
    total = np.maximum(psd.sum(axis=-1), 1e-12)
    for name, (lo, hi) in bands.items():
        idx = (freqs >= lo) & (freqs <= hi)
        power = psd[:, idx].sum(axis=-1)
        features[f"{name}_power"] = power
        features[f"{name}_relative"] = power / total
    features.update(_spectral_metrics(freqs, psd))
    return features


def _matlab_safe_meta(meta: dict) -> dict:
    """scipy.io.savemat rejects None; coerce to empty string or skip nested None."""
    safe: dict = {}
    for key, val in meta.items():
        if val is None:
            safe[key] = ""
        elif isinstance(val, dict):
            safe[key] = _matlab_safe_meta(val)
        elif isinstance(val, (list, tuple)):
            if val and all(isinstance(x, str) for x in val):
                safe[key] = np.array([str(x) for x in val], dtype=object)
            else:
                safe[key] = ["" if x is None else x for x in val]
        else:
            safe[key] = val
    return safe


def save_segment_mat(path: Path, signal: np.ndarray, meta: dict) -> None:
    assert signal.ndim == 3
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(str(path), {"signal": signal, "unit": "uV", **_matlab_safe_meta(meta)})


def save_loaded_mat(path: Path, signal: np.ndarray, meta: dict) -> None:
    """Raw EEG after load + channel rename (channels × samples), before preprocessing."""
    assert signal.ndim == 2
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(str(path), {"eeg_data": signal, "unit": "uV", **_matlab_safe_meta(meta)})


def save_clean_mat(path: Path, signal: np.ndarray, meta: dict) -> None:
    """Continuous cleaned EEG (channels × samples) for clean_data attachment."""
    assert signal.ndim == 2
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(str(path), {"clean_data": signal, "unit": "uV", **_matlab_safe_meta(meta)})


def feature_mat_path(segment_mat_path: Path) -> Path:
    """Derive feature MAT path from segment MAT: *_segment.mat -> *_segment.features.mat."""
    return segment_mat_path.with_name(segment_mat_path.stem + ".features.mat")


def resolve_feature_path(segment_mat_path: Path) -> Path | None:
    """Prefer .features.mat; fall back to legacy .features.json."""
    mat_p = feature_mat_path(segment_mat_path)
    if mat_p.exists():
        return mat_p
    json_p = segment_mat_path.with_suffix(".features.json")
    if json_p.exists():
        return json_p
    return mat_p


def save_features_mat(path: Path, feature_payload: dict[str, Any], meta: dict | None = None) -> None:
    """Save per-segment spectral features as MATLAB .mat."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = feature_payload_to_mat_vars(feature_payload)
    if meta:
        for k, v in meta.items():
            if isinstance(v, (list, tuple)):
                payload[k] = np.array(v, dtype=object)
            elif v is not None:
                payload[k] = v
    sio.savemat(str(path), payload)


def cross_trial_artifact_consistency_check(
    flagged_segments_per_trial: list[list[tuple[float, float]]],
    condition_labels: list[str],
    time_tolerance_sec: float = 0.1,
    recurrence_ratio_thresh: float = 0.5,
) -> list[dict]:
    groups: dict[str, list] = defaultdict(list)
    for segs, cond in zip(flagged_segments_per_trial, condition_labels):
        groups[cond].append(segs)
    review_flags: list[dict] = []
    for cond, trials_segs in groups.items():
        n_trials = len(trials_segs)
        all_onsets = sorted(onset for segs in trials_segs for onset, _ in segs)
        if not all_onsets:
            continue
        clusters, current = [], [all_onsets[0]]
        for t in all_onsets[1:]:
            if t - current[-1] <= time_tolerance_sec:
                current.append(t)
            else:
                clusters.append(current)
                current = [t]
        clusters.append(current)
        for cluster in clusters:
            ratio = len(cluster) / n_trials
            if ratio > recurrence_ratio_thresh:
                review_flags.append({
                    "condition": cond,
                    "approx_onset_sec": float(np.mean(cluster)),
                    "recurrence_ratio": ratio,
                    "n_trials_involved": len(cluster),
                    "n_total_trials": n_trials,
                })
    return review_flags


def normalize_bad_channels(record: dict) -> list[str]:
    """Return channel-name list from row (never iterate a JSON string by character)."""
    raw = record.get("bad_channels_list")
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    stored = record.get("bad_channels", [])
    if isinstance(stored, list):
        return [str(x) for x in stored if x]
    if isinstance(stored, str) and stored.strip():
        try:
            parsed = json.loads(stored)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if x]
        except json.JSONDecodeError:
            pass
    return []


def validate_channel_counts(records: list[dict]) -> list[dict]:
    """Flag rows where stored channel count disagrees with channel name list."""
    anomalies: list[dict] = []
    for r in records:
        if r.get("correction_status") == "skipped":
            continue
        n = r.get("n_channels")
        names = r.get("channel_names") or []
        if n is None:
            continue
        if isinstance(names, list) and len(names) != n:
            anomalies.append({
                "type": "channel_count_mismatch",
                "task_record_id": r.get("task_record_id", ""),
                "n_channels": n,
                "channel_names_len": len(names),
            })
    return anomalies


def validate_batch_statistics(
    current_batch_records: list[dict],
    historical_baseline: dict | None = None,
    deviation_threshold: float = 0.20,
) -> dict:
    report: dict[str, Any] = {"anomalies": [], "summary": {}}
    stats_records = [r for r in current_batch_records if r.get("correction_status") != "skipped"]
    total = len(stats_records)
    if total == 0:
        report["is_anomalous_batch"] = len(report["anomalies"]) > 0
        report["summary"]["skipped_count"] = sum(
            1 for r in current_batch_records if r.get("correction_status") == "skipped"
        )
        return report
    status_counts: dict[str, int] = defaultdict(int)
    for r in stats_records:
        status_counts[r.get("correction_status", "unknown")] += 1
    status_ratio = {k: v / total for k, v in status_counts.items()}
    report["summary"]["status_ratio"] = status_ratio
    report["summary"]["skipped_count"] = sum(
        1 for r in current_batch_records if r.get("correction_status") == "skipped"
    )
    if historical_baseline:
        for status, ratio in status_ratio.items():
            baseline_ratio = historical_baseline.get("status_ratio", {}).get(status, 0)
            if abs(ratio - baseline_ratio) > deviation_threshold:
                report["anomalies"].append({
                    "type": "status_ratio_deviation",
                    "status": status,
                    "current_ratio": ratio,
                    "baseline_ratio": baseline_ratio,
                })
    bad_counter: dict[tuple[str, str], int] = defaultdict(int)
    for r in stats_records:
        for ch in normalize_bad_channels(r):
            bad_counter[(r.get("montage_id", ""), ch)] += 1
    for (montage, ch), count in bad_counter.items():
        montage_files = sum(1 for r in stats_records if r.get("montage_id") == montage)
        if montage_files and count / montage_files > 0.5:
            report["anomalies"].append({
                "type": "persistent_bad_channel",
                "montage_id": montage,
                "channel": ch,
                "occurrence_ratio": count / montage_files,
            })
    report["anomalies"].extend(validate_channel_counts(current_batch_records))
    report["is_anomalous_batch"] = len(report["anomalies"]) > 0
    return report


def make_run_id() -> str:
    return "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")
