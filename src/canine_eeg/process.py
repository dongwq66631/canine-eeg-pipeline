"""V13 preprocessing + artifact correction + QC (simplified ASR fallback)."""
from __future__ import annotations

import sys
from typing import Any

import mne
import numpy as np
from scipy.signal import butter, detrend, filtfilt, iirnotch, welch

from canine_eeg.config import SKILL_SCRIPTS
from canine_eeg.load import EEGData

if SKILL_SCRIPTS.exists():
    sys.path.insert(0, str(SKILL_SCRIPTS))


def detect_bad_channels(
    eeg: np.ndarray,
    fs: float,
    channel_names: list[str] | None = None,
    absolute_amplitude_floor_uv: float = 5.0,
) -> tuple[np.ndarray, list[list[str]]]:
    if channel_names is not None:
        leaked = [c for c in channel_names if c.upper().startswith(("ACC", "GYRO", "QUAT"))]
        if leaked:
            raise AssertionError(f"IMU channels in bad-channel input: {leaked}")

    n_ch = eeg.shape[0]
    bad = np.zeros(n_ch, dtype=bool)
    reasons: list[list[str]] = [[] for _ in range(n_ch)]

    variances = np.var(eeg, axis=1)
    flat_thresh = np.median(variances) * 0.01
    for ch in range(n_ch):
        if variances[ch] < flat_thresh:
            bad[ch] = True
            reasons[ch].append("flatline")

    rms = np.sqrt(np.mean(eeg**2, axis=1))
    rms_med = np.median(rms)
    mean_abs = np.mean(np.abs(eeg), axis=1)
    for ch in range(n_ch):
        if rms[ch] > rms_med * 5 or rms[ch] < rms_med * 0.05:
            bad[ch] = True
            reasons[ch].append("amplitude_out_of_range_relative")
        if mean_abs[ch] < absolute_amplitude_floor_uv:
            bad[ch] = True
            reasons[ch].append("amplitude_below_absolute_floor")

    freqs, psd = welch(eeg, fs=fs, axis=-1)
    high_ratio = psd[:, freqs > 40].sum(axis=-1) / np.maximum(psd.sum(axis=-1), 1e-12)
    for ch in range(n_ch):
        if high_ratio[ch] > 0.6:
            bad[ch] = True
            reasons[ch].append("persistent_high_freq_noise")

    if n_ch >= 3:
        corr = np.corrcoef(eeg)
        for ch in range(n_ch):
            others = np.delete(corr[ch], ch)
            if float(np.max(others)) < 0.1:
                bad[ch] = True
                reasons[ch].append("low_correlation_with_all_other_channels")

    return bad, reasons


def bandpass_filter(eeg: np.ndarray, fs: float, low: float = 0.5, high: float = 50.0) -> np.ndarray:
    nyq = fs / 2
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, eeg, axis=-1)


def notch_filter(eeg: np.ndarray, fs: float, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    b, a = iirnotch(freq / (fs / 2), q)
    return filtfilt(b, a, eeg, axis=-1)


def apply_reference(eeg: np.ndarray, n_ch: int, bad_mask: np.ndarray | None) -> np.ndarray:
    if n_ch >= 8:
        return eeg - eeg.mean(axis=0, keepdims=True)
    if n_ch >= 4:
        good = eeg[~bad_mask] if bad_mask is not None and bad_mask.any() else eeg
        ref = good.mean(axis=0, keepdims=True)
        return eeg - ref
    return eeg


def mark_bad_segments_amplitude_only(eeg: np.ndarray, fs: float, win: float = 0.5) -> np.ndarray:
    win_samples = int(win * fs)
    step = win_samples // 2
    bad = np.zeros(eeg.shape[1], dtype=bool)
    for start in range(0, eeg.shape[1] - win_samples, step):
        seg = eeg[:, start : start + win_samples]
        ptp = np.ptp(seg, axis=1)
        grad = np.mean(np.abs(np.diff(seg, axis=1)), axis=1)
        if np.any(ptp > 400) or float(np.mean(grad > 20)) > 0.5:
            bad[start : start + win_samples] = True
    return bad


def verify_correction_quality(eeg_before: np.ndarray, eeg_after: np.ndarray, fs: float) -> dict[str, Any]:
    freqs, psd_before = welch(eeg_before, fs=fs, axis=-1)
    _, psd_after = welch(eeg_after, fs=fs, axis=-1)
    low_idx = (freqs >= 0.5) & (freqs <= 8)
    gamma_idx = (freqs >= 30) & (freqs <= 50)
    low_ret = float(psd_after[:, low_idx].sum() / max(psd_before[:, low_idx].sum(), 1e-12))
    high_red = float(1 - psd_after[:, gamma_idx].sum() / max(psd_before[:, gamma_idx].sum(), 1e-12))
    if low_ret > 0.7 and high_red > 0.3:
        status = "pass"
    elif low_ret > 0.5 and high_red > 0.15:
        status = "partial"
    else:
        status = "degraded_raw_fallback"
    return {
        "correction_status": status,
        "low_freq_retention": low_ret,
        "high_freq_reduction": high_red,
    }


def run_ica_if_possible(eeg: np.ndarray, fs: float, ch_names: list[str], bad_mask_time: np.ndarray) -> tuple[np.ndarray, list[int]]:
    n_ch = eeg.shape[0]
    if n_ch < 4:
        return eeg, []
    n_comp = min(n_ch - 2, 8) if n_ch >= 8 else min(n_ch - 1, 4)
    if n_comp < 2:
        return eeg, []
    info = mne.create_info(ch_names, fs, "eeg")
    raw = mne.io.RawArray(eeg * 1e-6, info, verbose=False)
    ica = mne.preprocessing.ICA(n_components=n_comp, method="infomax", random_state=42, max_iter=400)
    try:
        ica.fit(raw)
    except Exception:
        return eeg, []
    sources = ica.get_sources(raw).get_data()
    bad_components: list[int] = []
    for idx, comp in enumerate(sources):
        f, psd = welch(comp, fs=fs)
        if psd[f > 20].sum() / max(psd.sum(), 1e-12) > 0.5:
            bad_components.append(idx)
    bad_components = bad_components[: max(1, n_comp // 3)]
    ica.exclude = bad_components
    cleaned = ica.apply(raw.copy())
    return cleaned.get_data() * 1e6, bad_components


def simple_asr_fallback(eeg: np.ndarray, bad_mask: np.ndarray) -> np.ndarray:
    """PCA projection cleanup when asrpy unavailable."""
    clean_idx = np.where(~bad_mask)[0]
    if len(clean_idx) < eeg.shape[1] * 0.1:
        calib = eeg
    else:
        calib = eeg[:, clean_idx]
    mean = calib.mean(axis=1, keepdims=True)
    centered = eeg - mean
    u, s, _ = np.linalg.svd(calib - calib.mean(axis=1, keepdims=True), full_matrices=False)
    threshold = np.median(s) * 5 if len(s) else 0
    proj = np.zeros_like(centered)
    for i, sv in enumerate(s):
        if sv > threshold:
            v = u[:, i : i + 1]
            coeff = v.T @ centered
            proj += v @ coeff
    return eeg - proj


def process_eeg(data: EEGData) -> dict[str, Any]:
    eeg = detrend(data.eeg_signal.astype(np.float64), axis=-1, type="linear")
    eeg_f = notch_filter(bandpass_filter(eeg, data.fs), data.fs)
    bad_ch, bad_reasons = detect_bad_channels(eeg_f, data.fs, data.channel_names)
    eeg_ref = apply_reference(eeg_f, eeg_f.shape[0], bad_ch)
    bad_time = mark_bad_segments_amplitude_only(eeg_ref, data.fs)
    eeg_ica, removed = run_ica_if_possible(eeg_ref, data.fs, data.channel_names, bad_time)
    eeg_clean = simple_asr_fallback(eeg_ica, bad_time)
    verify = verify_correction_quality(eeg_ref, eeg_clean, data.fs)
    if verify["correction_status"] == "degraded_raw_fallback":
        eeg_clean = eeg_ref

    motion_ratio = float(bad_time.mean())
    bad_ratio = float(bad_ch.mean())
    snr = float(10 * np.log10(np.var(eeg_clean) / max(np.var(eeg_clean - eeg_ref), 1e-12)))
    qc = compute_qc_score(motion_ratio, 0.0, snr, bad_ratio, verify["correction_status"])

    return {
        "eeg_clean": eeg_clean,
        "bad_channels": [data.channel_names[i] for i, b in enumerate(bad_ch) if b],
        "bad_channel_reasons": bad_reasons,
        "bad_time_mask": bad_time,
        "ica_removed": removed,
        "correction": verify,
        "qc_score": qc,
        "motion_ratio": motion_ratio,
        "bad_channel_ratio": bad_ratio,
    }


def compute_qc_score(
    motion_ratio: float,
    relative_delta_dev: float,
    snr: float,
    bad_channel_ratio: float,
    correction_status: str,
) -> float:
    score = 100.0
    score -= motion_ratio * 40
    score -= relative_delta_dev * 20
    score -= max(0.0, 10 - snr) * 3
    score -= bad_channel_ratio * 20
    score = max(0.0, min(100.0, score))
    if correction_status == "degraded_raw_fallback":
        score = min(score, 40.0)
    return round(score, 1)
