"""V13 preprocessing + artifact correction + QC (simplified ASR fallback)."""
from __future__ import annotations

import sys
from typing import Any

import mne
import numpy as np
from scipy.signal import butter, detrend, filtfilt, iirnotch, welch

from canine_eeg.config import SKILL_SCRIPTS
from canine_eeg.load import EEGData

if SKILL_SCRIPTS is not None and SKILL_SCRIPTS.exists():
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


BAD_CHANNEL_CRITERIA = {
    "flatline": "variance < median(variance) × 0.01",
    "amplitude_out_of_range_relative": "RMS > median(RMS)×5 or RMS < median(RMS)×0.05",
    "amplitude_below_absolute_floor": "mean |amplitude| < 5 µV",
    "persistent_high_freq_noise": ">40 Hz power / total power > 60%",
    "low_correlation_with_all_other_channels": "max correlation with any other channel < 0.1",
    "empty_acquisition_slot": "device profile preset empty slot",
}


def build_bad_channel_diagnosis(
    eeg: np.ndarray,
    fs: float,
    channel_names: list[str],
    bad_mask: np.ndarray,
    bad_reasons: list[list[str]],
    *,
    absolute_amplitude_floor_uv: float = 5.0,
) -> dict[str, Any]:
    """Per-channel metrics aligned with detect_bad_channels rules."""
    n_ch = eeg.shape[0]
    variances = np.var(eeg, axis=1)
    flat_thresh = float(np.median(variances) * 0.01)
    rms = np.sqrt(np.mean(eeg**2, axis=1))
    rms_med = float(np.median(rms))
    mean_abs = np.mean(np.abs(eeg), axis=1)
    freqs, psd = welch(eeg, fs=fs, axis=-1)
    high_ratio = psd[:, freqs > 40].sum(axis=-1) / np.maximum(psd.sum(axis=-1), 1e-12)
    corr = np.corrcoef(eeg) if n_ch >= 3 else np.eye(n_ch)

    channels: list[dict[str, Any]] = []
    for i, name in enumerate(channel_names):
        others = np.delete(corr[i], i) if n_ch >= 3 else np.array([1.0])
        max_corr = float(np.max(others)) if len(others) else 1.0
        rms_i = float(rms[i])
        mean_abs_i = float(mean_abs[i])
        channels.append({
            "name": name,
            "bad": bool(bad_mask[i]),
            "reasons": list(bad_reasons[i]),
            "mean_abs_uv": round(mean_abs_i, 2),
            "rms_uv": round(rms_i, 2),
            "rms_ratio_vs_median": round(rms_i / rms_med, 3) if rms_med else None,
            "variance": float(variances[i]),
            "flatline": bool(variances[i] < flat_thresh),
            "flatline_threshold": flat_thresh,
            "amplitude_below_floor": bool(mean_abs_i < absolute_amplitude_floor_uv),
            "amplitude_floor_uv": absolute_amplitude_floor_uv,
            "amplitude_relative_outlier": bool(rms_i > rms_med * 5 or rms_i < rms_med * 0.05),
            "high_freq_ratio": round(float(high_ratio[i]), 4),
            "high_freq_exceeds_60pct": bool(high_ratio[i] > 0.6),
            "max_corr_other": round(max_corr, 4),
            "low_correlation": bool(max_corr < 0.1) if n_ch >= 3 else False,
        })

    bad_names = [channel_names[i] for i, b in enumerate(bad_mask) if b]
    return {
        "criteria": BAD_CHANNEL_CRITERIA,
        "n_channels": n_ch,
        "bad_channels": bad_names,
        "n_bad_channels": len(bad_names),
        "bad_channel_ratio": round(float(bad_mask.mean()), 4),
        "channels": channels,
    }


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
        if good.shape[0] == 0:
            good = eeg
        ref = good.mean(axis=0, keepdims=True)
        return eeg - ref
    return eeg


def interpolate_bad_channels_weighted(
    eeg: np.ndarray,
    bad_mask: np.ndarray,
    channel_names: list[str],
) -> tuple[np.ndarray, list[str], bool]:
    """Replace bad channels with correlation-weighted blend of good channels."""
    if not bad_mask.any():
        return eeg.copy(), [], False
    good_idx = np.where(~bad_mask)[0]
    bad_idx = np.where(bad_mask)[0]
    if len(good_idx) == 0:
        return eeg.copy(), [], False

    out = eeg.copy()
    corr = np.corrcoef(eeg) if eeg.shape[0] >= 2 else np.ones((1, 1))
    interpolated: list[str] = []
    for bi in bad_idx:
        if len(good_idx) == 1:
            out[bi] = eeg[good_idx[0]]
        else:
            weights = np.maximum(corr[bi, good_idx], 0.0)
            if float(weights.sum()) < 1e-12:
                weights = np.ones(len(good_idx)) / len(good_idx)
            else:
                weights = weights / weights.sum()
            blended = np.zeros(eeg.shape[1], dtype=np.float64)
            for w, gi in zip(weights, good_idx):
                blended += w * eeg[gi]
            out[bi] = blended
        interpolated.append(channel_names[bi])
    return out, interpolated, True


def mark_bad_time_amplitude_threshold(
    eeg: np.ndarray,
    fs: float,
    *,
    ptp_threshold_uv: float = 150.0,
    win_sec: float = 0.5,
) -> np.ndarray:
    """
    Mark windows where any channel peak-to-peak exceeds ptp_threshold_uv (±150µV rule).
    Per-sample |x|>150µV would flag almost all neural data; window ptp is the operable criterion.
    """
    win_samples = max(1, int(win_sec * fs))
    step = max(1, win_samples // 2)
    bad = np.zeros(eeg.shape[1], dtype=bool)
    for start in range(0, eeg.shape[1] - win_samples, step):
        seg = eeg[:, start : start + win_samples]
        if np.any(np.ptp(seg, axis=1) > ptp_threshold_uv):
            bad[start : start + win_samples] = True
    return bad


def repair_bad_time_linear(eeg: np.ndarray, bad_mask: np.ndarray, fs: float) -> tuple[np.ndarray, float]:
    """Fill bad time samples via per-channel linear interpolation (preferred over zero-fill)."""
    if not bad_mask.any():
        return eeg.copy(), 0.0
    out = eeg.copy()
    n = eeg.shape[1]
    times = np.arange(n, dtype=np.float64) / fs
    good_t = times[~bad_mask]
    if len(good_t) < 2:
        return out, float(bad_mask.mean())
    good_idx = np.where(~bad_mask)[0]
    for ch in range(eeg.shape[0]):
        out[ch] = np.interp(times, times[good_idx], eeg[ch, good_idx])
    return out, float(bad_mask.mean())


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


def _mask_to_annotations(mask: np.ndarray, fs: float) -> tuple[list[float], list[float]]:
    """Convert a per-sample boolean mask into (onsets, durations) in seconds for MNE annotations."""
    if mask is None or mask.size == 0:
        return [], []
    m = np.asarray(mask, dtype=bool)
    edges = np.diff(m.astype(int))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if m[0]:
        starts = [0] + starts
    if m[-1]:
        ends = ends + [m.size]
    onsets = [s / fs for s in starts]
    durations = [(e - s) / fs for s, e in zip(starts, ends)]
    return onsets, durations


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
    # 修复：之前 bad_mask_time 参数被接收却从未使用 —— ICA 在含坏段的整段上 fit，
    # 坏段会污染 ICA 基。现在把坏段时间标为 annotation，fit 时剔除，apply 时仍作用于全段。
    fit_kwargs: dict[str, Any] = {}
    if bad_mask_time is not None and bool(np.any(bad_mask_time)):
        onsets, durations = _mask_to_annotations(bad_mask_time, fs)
        if onsets:
            raw.set_annotations(mne.Annotations(onsets, durations, ["bad_motion"] * len(onsets), orig_time=None))
            fit_kwargs["reject_by_annotation"] = "omit"
    try:
        ica.fit(raw, **fit_kwargs)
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
    try:
        u, s, _ = np.linalg.svd(calib - calib.mean(axis=1, keepdims=True), full_matrices=False)
    except np.linalg.LinAlgError:
        return eeg
    threshold = np.median(s) * 5 if len(s) else 0
    proj = np.zeros_like(centered)
    for i, sv in enumerate(s):
        if sv > threshold:
            v = u[:, i : i + 1]
            coeff = v.T @ centered
            proj += v @ coeff
    return eeg - proj


EEG_BAND_DEFS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 50),
}

# 基于本批 6 个文件实测频段分布定的阈值：
# 5 个正常文件 delta 59.6–69.9%，beta+gamma 合计 12.1–23.8%；
# 1 个异常文件(bonnie_testest) delta 22.7%，beta+gamma 合计 67.1%。
# 高频阈值取正常上限(23.8%)与异常值(67.1%)之间，留出安全边际。
HIGH_FREQ_RATIO_ABNORMAL_THRESHOLD = 0.35
HIGH_FREQ_RATIO_PENALTY_CAP = 30.0

# delta 占比上限：正常样本最高 69.9%，仍留出一定余量；超过 80% 视为
# 低频漂移/伪迹未清除干净（或采集异常），而非正常脑电 1/f 谱型。
DELTA_RATIO_ABNORMAL_THRESHOLD = 0.80
DELTA_RATIO_PENALTY_CAP = 30.0

# clean 评分：时域幅值下限（用各通道 |x| 的中位数，再取通道间中位数；不用均值）
AMPLITUDE_MEDIAN_FLOOR_UV = 5.0
AMPLITUDE_MEDIAN_PENALTY_CAP = 30.0
# 正常犬/人 EEG 中位幅值约 10–50 µV；超过 100 µV 疑似饱和/非 EEG（如陀螺仪）
AMPLITUDE_MEDIAN_CEILING_UV = 100.0
AMPLITUDE_MEDIAN_HIGH_PENALTY_CAP = 50.0

# delta 占比下限：正常静息 EEG delta 通常 >30%；接近 0 多为非 EEG 或饱和
DELTA_RATIO_FLOOR = 0.10
DELTA_RATIO_LOW_PENALTY_CAP = 30.0


def _excess_penalty(value: float, threshold: float, cap: float) -> float:
    """超出阈值每 1 个百分点扣 1 分，最高扣 cap 分。"""
    excess_pct = max(0.0, value - threshold) * 100
    return round(min(cap, excess_pct), 2)


def _deficit_penalty(value: float, floor: float, cap: float) -> float:
    """低于下限每 0.1 µV 扣 1 分，最高扣 cap 分。"""
    deficit_uv = max(0.0, floor - value)
    return round(min(cap, deficit_uv * 10), 2)


def _deficit_ratio_penalty(value: float, floor: float, cap: float) -> float:
    """低于占比下限每 1 个百分点扣 1 分，最高扣 cap 分。"""
    deficit_pct = max(0.0, floor - value) * 100
    return round(min(cap, deficit_pct), 2)


def _excess_uv_penalty(value: float, ceiling: float, cap: float, *, scale_per_uv: float = 0.1) -> float:
    """超出上限每 scale_per_uv×10 µV 扣 1 分（默认每超 10 µV 扣 1 分），最高扣 cap 分。"""
    excess_uv = max(0.0, value - ceiling)
    return round(min(cap, excess_uv * scale_per_uv), 2)


def evaluate_amplitude_median(
    eeg: np.ndarray,
    channel_names: list[str],
    *,
    floor_uv: float = AMPLITUDE_MEDIAN_FLOOR_UV,
    ceiling_uv: float = AMPLITUDE_MEDIAN_CEILING_UV,
    penalty_cap: float = AMPLITUDE_MEDIAN_PENALTY_CAP,
    high_penalty_cap: float = AMPLITUDE_MEDIAN_HIGH_PENALTY_CAP,
) -> dict[str, float | bool | list[str] | dict[str, float]]:
    """
    时域幅值 QC：各通道 |x| 的时间中位数，再取通道间中位数作为整体指标。
    连续浮点 EEG 不用众数（需分箱且不稳定）；中位数对尖峰伪迹更稳健。
    同时检查过低（< floor）与过高（> ceiling，疑似饱和/陀螺仪等非 EEG）。
    """
    per_ch_median = np.median(np.abs(eeg), axis=1)
    median_abs_uv = float(np.median(per_ch_median))
    min_ch_median = float(np.min(per_ch_median))
    below_floor = median_abs_uv < floor_uv
    above_ceiling = median_abs_uv > ceiling_uv
    low_penalty = _deficit_penalty(median_abs_uv, floor_uv, penalty_cap)
    high_penalty = _excess_uv_penalty(median_abs_uv, ceiling_uv, high_penalty_cap)
    low_channels = [
        channel_names[i]
        for i, v in enumerate(per_ch_median)
        if v < floor_uv
    ]
    high_channels = [
        channel_names[i]
        for i, v in enumerate(per_ch_median)
        if v > ceiling_uv
    ]
    if below_floor and above_ceiling:
        amplitude_status = "abnormal_low_and_high_amplitude"
    elif below_floor:
        amplitude_status = "abnormal_low_amplitude"
    elif above_ceiling:
        amplitude_status = "abnormal_high_amplitude"
    else:
        amplitude_status = "normal"
    return {
        "median_abs_uv": round(median_abs_uv, 2),
        "min_channel_median_abs_uv": round(min_ch_median, 2),
        "amplitude_median_floor_uv": floor_uv,
        "amplitude_median_ceiling_uv": ceiling_uv,
        "amplitude_median_bad": below_floor or above_ceiling,
        "amplitude_median_low_bad": below_floor,
        "amplitude_median_high_bad": above_ceiling,
        "amplitude_median_penalty": low_penalty,
        "amplitude_median_high_penalty": high_penalty,
        "amplitude_median_total_penalty": round(low_penalty + high_penalty, 2),
        "amplitude_status": amplitude_status,
        "low_amplitude_channels_by_median": low_channels,
        "high_amplitude_channels_by_median": high_channels,
        "per_channel_median_abs_uv": {
            channel_names[i]: round(float(v), 2) for i, v in enumerate(per_ch_median)
        },
    }


def compute_band_ratios(eeg: np.ndarray, fs: float) -> dict[str, float]:
    """全频段占比（delta/theta/alpha/beta/gamma）+ 高频/delta 占比合理性判断。"""
    from scipy.signal import welch

    freqs, psd = welch(eeg, fs=fs, axis=-1)
    total = np.maximum(psd.sum(axis=-1), 1e-12)
    ratios: dict[str, float] = {}
    for name, (lo, hi) in EEG_BAND_DEFS.items():
        idx = (freqs >= lo) & (freqs <= hi)
        ratios[name] = float(np.mean(psd[:, idx].sum(axis=-1) / total))

    high_freq_ratio = ratios["beta"] + ratios["gamma"]
    delta_ratio = ratios["delta"]

    high_freq_bad = high_freq_ratio > HIGH_FREQ_RATIO_ABNORMAL_THRESHOLD
    delta_bad = delta_ratio > DELTA_RATIO_ABNORMAL_THRESHOLD
    delta_low_bad = delta_ratio < DELTA_RATIO_FLOOR

    flags = []
    if high_freq_bad:
        flags.append("abnormal_high_freq_dominant")
    if delta_bad:
        flags.append("abnormal_delta_dominant")
    if delta_low_bad:
        flags.append("abnormal_low_delta")
    status = "+".join(flags) if flags else "normal"

    high_freq_penalty = _excess_penalty(
        high_freq_ratio, HIGH_FREQ_RATIO_ABNORMAL_THRESHOLD, HIGH_FREQ_RATIO_PENALTY_CAP,
    )
    delta_penalty = _excess_penalty(
        delta_ratio, DELTA_RATIO_ABNORMAL_THRESHOLD, DELTA_RATIO_PENALTY_CAP,
    )
    delta_low_penalty = _deficit_ratio_penalty(
        delta_ratio, DELTA_RATIO_FLOOR, DELTA_RATIO_LOW_PENALTY_CAP,
    )
    total_penalty = round(high_freq_penalty + delta_penalty + delta_low_penalty, 2)

    out = {f"{name}_ratio": round(r, 4) for name, r in ratios.items()}
    out.update({f"{name}_ratio_pct": round(r * 100, 2) for name, r in ratios.items()})
    out["high_freq_ratio"] = round(high_freq_ratio, 4)
    out["high_freq_ratio_pct"] = round(high_freq_ratio * 100, 2)
    out["high_freq_ratio_bad"] = high_freq_bad
    out["high_freq_penalty"] = high_freq_penalty
    out["high_freq_abnormal_threshold_pct"] = round(HIGH_FREQ_RATIO_ABNORMAL_THRESHOLD * 100, 2)
    out["delta_ratio_bad"] = delta_bad
    out["delta_penalty"] = delta_penalty
    out["delta_abnormal_threshold_pct"] = round(DELTA_RATIO_ABNORMAL_THRESHOLD * 100, 2)
    out["delta_ratio_low_bad"] = delta_low_bad
    out["delta_low_penalty"] = delta_low_penalty
    out["delta_ratio_floor_pct"] = round(DELTA_RATIO_FLOOR * 100, 2)
    out["band_ratio_status"] = status
    out["band_ratio_penalty"] = total_penalty
    # 兼容旧字段名（曾只有高频检查时使用）
    out["band_ratio_abnormal_threshold_pct"] = round(HIGH_FREQ_RATIO_ABNORMAL_THRESHOLD * 100, 2)
    return out


def compute_processed_stats(eeg: np.ndarray, fs: float) -> dict[str, float]:
    """Post-correction amplitude + full band ratios for result table."""
    mean_abs = float(np.mean(np.abs(eeg)))
    median_abs = float(np.median(np.abs(eeg)))
    band_ratios = compute_band_ratios(eeg, fs)
    delta_ratio = band_ratios["delta_ratio"]
    return {
        "processed_mean_abs_uv": round(mean_abs, 2),
        "processed_median_abs_uv": round(median_abs, 2),
        "processed_delta_ratio": delta_ratio,
        "processed_delta_ratio_pct": round(delta_ratio * 100, 2),
        "processed_band_ratios": band_ratios,
    }


def _accel_motion_mask(accel: np.ndarray | None, fs: float, *, hp_hz: float = 1.0, thr_mg: float = 80.0) -> np.ndarray:
    """从加速度计 (n_axes × n_samples, mg) 估计运动掩码。

    对每轴做 1Hz 高通（去掉重力加速度 DC），再取三轴 RMS 作为运动功率，
    超过阈值 thr_mg 即判定为运动。无加速度计时返回全 False。
    """
    if accel is None or getattr(accel, "size", 0) == 0:
        return np.zeros(0, dtype=bool)
    accel = np.asarray(accel, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] == 0:
        return np.zeros(0, dtype=bool)
    n = accel.shape[1]
    try:
        from scipy.ndimage import binary_dilation

        nyq = fs / 2.0
        if 0 < hp_hz < nyq:
            b, a = butter(2, hp_hz / nyq, btype="high")
            hp_acc = np.array([filtfilt(b, a, ax) for ax in accel])
        else:
            hp_acc = accel
        motion_power = np.sqrt(np.sum(hp_acc**2, axis=0))
        mask = motion_power > thr_mg
        if bool(mask.any()):
            mask = binary_dilation(mask, iterations=max(1, int(fs * 0.1)))
        return mask
    except Exception:
        return np.zeros(n, dtype=bool)


def process_eeg(
    data: EEGData,
    *,
    amplitude_threshold_uv: float = 150.0,
    preset_empty_channels: list[str] | None = None,
) -> dict[str, Any]:
    eeg = detrend(data.eeg_signal.astype(np.float64), axis=-1, type="linear")
    eeg_f = notch_filter(bandpass_filter(eeg, data.fs), data.fs)
    bad_ch, bad_reasons = detect_bad_channels(eeg_f, data.fs, data.channel_names)

    if preset_empty_channels:
        empty_set = set(preset_empty_channels)
        for i, ch in enumerate(data.channel_names):
            if ch in empty_set and not bad_ch[i]:
                bad_ch[i] = True
                bad_reasons[i].append("empty_acquisition_slot")
    eeg_ref = apply_reference(eeg_f, eeg_f.shape[0], bad_ch)

    eeg_interp, interpolated_names, did_interp = interpolate_bad_channels_weighted(
        eeg_ref, bad_ch, data.channel_names,
    )

    # 加速度计门控（fix #2）：用 x_dir/y_dir/z_dir 等 IMU 通道估计真实运动，
    # 并入坏时间掩码，使运动段参与 repair / ICA / ASR。无 IMU 时跳过。
    accel = getattr(data, "imu_signal", None)
    accel_mask = _accel_motion_mask(accel, data.fs) if (accel is not None and getattr(accel, "size", 0) > 0) else None
    if accel_mask is None or accel_mask.size == 0:
        accel_mask = np.zeros(eeg_interp.shape[1], dtype=bool)
    accel_motion_ratio = float(accel_mask.mean())

    bad_time_150 = mark_bad_time_amplitude_threshold(
        eeg_interp, data.fs, ptp_threshold_uv=amplitude_threshold_uv,
    )
    # 修复步骤使用「幅值坏段 ∪ 加速度计运动段」的并集，避免运动段被当成脑电保留
    repair_mask = bad_time_150 | accel_mask
    eeg_repaired, bad_time_ratio_150 = repair_bad_time_linear(eeg_interp, repair_mask, data.fs)

    bad_time_win = mark_bad_segments_amplitude_only(eeg_repaired, data.fs)
    bad_time = bad_time_150 | bad_time_win | accel_mask

    eeg_ica, removed = run_ica_if_possible(
        eeg_repaired, data.fs, data.channel_names, bad_time,
    )
    eeg_clean = simple_asr_fallback(eeg_ica, bad_time)
    verify = verify_correction_quality(eeg_repaired, eeg_clean, data.fs)
    if verify["correction_status"] == "degraded_raw_fallback":
        eeg_clean = eeg_repaired

    # 残差运动（fix #3）：在 clean 数据上用同样准则重算，反映「洗完还剩多少」
    resid_150 = mark_bad_time_amplitude_threshold(eeg_clean, data.fs, ptp_threshold_uv=amplitude_threshold_uv)
    resid_win = mark_bad_segments_amplitude_only(eeg_clean, data.fs)
    resid_bad_time = resid_150 | resid_win

    raw_motion_ratio = float(bad_time.mean())
    residual_motion_ratio = float(resid_bad_time.mean())
    interpolated_ratio = float(repair_mask.mean())

    # 评分与 qc 改用 clean 残差（用户要求：分数反映清洗后残留，而非原始污染度）
    motion_ratio = residual_motion_ratio
    bad_ratio = float(bad_ch.mean())
    snr = float(10 * np.log10(np.var(eeg_clean) / max(np.var(eeg_clean - eeg_repaired), 1e-12)))
    qc = compute_qc_score(motion_ratio, 0.0, snr, bad_ratio, verify["correction_status"])
    proc_stats = compute_processed_stats(eeg_clean, data.fs)
    bad_channel_diagnosis = build_bad_channel_diagnosis(
        eeg_f, data.fs, data.channel_names, bad_ch, bad_reasons,
    )

    return {
        "eeg_clean": eeg_clean,
        "bad_channels": [data.channel_names[i] for i, b in enumerate(bad_ch) if b],
        "bad_channel_reasons": bad_reasons,
        "bad_channel_diagnosis": bad_channel_diagnosis,
        "bad_time_mask": bad_time,
        "bad_time_mask_150uv": bad_time_150,
        "bad_time_ratio_150uv": bad_time_ratio_150,
        "amplitude_threshold_uv": amplitude_threshold_uv,
        "amplitude_repair_method": "linear_interp",
        "interpolated_bad_channels": did_interp,
        "interpolated_channel_names": interpolated_names,
        "ica_removed": removed,
        "correction": verify,
        "qc_score": qc,
        "motion_ratio": motion_ratio,
        "raw_motion_ratio": raw_motion_ratio,
        "residual_motion_ratio": residual_motion_ratio,
        "accel_motion_ratio": accel_motion_ratio,
        "interpolated_ratio": interpolated_ratio,
        "bad_channel_ratio": bad_ratio,
        "snr_db": snr,
        **proc_stats,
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
