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
        "segmentation_strategy": "sliding_window",
        "window_sec": 2.0,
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
        "segmentation_strategy": "flicker_window_average",
        "window_sec": 1.0,
        "grouping_key": "flicker_freq",
        "output_naming_pattern": "{subject}_{paradigm}_{freq}Hz_segment.mat",
        "needs_averaging": True,
    },
    "图片人房子狗": {
        "paradigm_id": "image_n100",
        "segmentation_strategy": "erp_locked",
        "window_sec": 1.0,
        "grouping_key": "category",
        "output_naming_pattern": "{subject}_{paradigm}_{category}_segment.mat",
        "needs_averaging": False,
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
    return features


def save_segment_mat(path: Path, signal: np.ndarray, meta: dict) -> None:
    assert signal.ndim == 3
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(str(path), {"signal": signal, "unit": "uV", **meta})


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


def validate_batch_statistics(
    current_batch_records: list[dict],
    historical_baseline: dict | None = None,
    deviation_threshold: float = 0.20,
) -> dict:
    report: dict[str, Any] = {"anomalies": [], "summary": {}}
    total = len(current_batch_records)
    if total == 0:
        report["is_anomalous_batch"] = False
        return report
    status_counts: dict[str, int] = defaultdict(int)
    for r in current_batch_records:
        status_counts[r.get("correction_status", "unknown")] += 1
    status_ratio = {k: v / total for k, v in status_counts.items()}
    report["summary"]["status_ratio"] = status_ratio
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
    for r in current_batch_records:
        for ch in r.get("bad_channels", []):
            bad_counter[(r.get("montage_id", ""), ch)] += 1
    for (montage, ch), count in bad_counter.items():
        montage_files = sum(1 for r in current_batch_records if r.get("montage_id") == montage)
        if montage_files and count / montage_files > 0.5:
            report["anomalies"].append({
                "type": "persistent_bad_channel",
                "montage_id": montage,
                "channel": ch,
                "occurrence_ratio": count / montage_files,
            })
    report["is_anomalous_batch"] = len(report["anomalies"]) > 0
    return report


def make_run_id() -> str:
    return "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")
