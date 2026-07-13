"""ECG processing pipeline for EEG artifact regression (Beika CSV and generic 1-D ECG)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from scipy import io as sio
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

SATURATION_MV = -19.9
BEAT_PRE_SEC = 0.2
BEAT_POST_SEC = 0.6


@dataclass
class ECGPipelineConfig:
    native_fs: float = 1000.0
    target_fs: float = 500.0
    highpass_hz: float = 0.5
    notch_hz: float = 50.0
    notch_q: float = 30.0
    rec_start: datetime | None = None
    min_valid_segment_sec: float = 30.0
    rpeak_method_primary: str = "pantompkins1985"
    rpeak_method_fallback: str = "neurokit"


@dataclass
class ECGQC:
    qi_score: float
    grade: str
    n_peaks: int
    false_peak_rate: float
    rr_outlier_rate: float
    baseline_drift: float
    noise_level: float
    detection_method: str
    lead_used: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class ECGPipelineResult:
    r_peak_times_sec: np.ndarray
    r_peak_sample_idx: np.ndarray
    rr_intervals_sec: np.ndarray
    rr_times_sec: np.ndarray
    hr_bpm: np.ndarray
    hr_times_sec: np.ndarray
    rmssd_ms: float
    sdnn_ms: float
    template: np.ndarray
    template_fs: float
    template_t_sec: np.ndarray
    beats: np.ndarray
    ecg_reference_signal: np.ndarray
    reference_fs: float
    reference_t_sec: np.ndarray
    filtered_ecg: np.ndarray
    filtered_fs: float
    qc: ECGQC
    metadata: dict[str, Any] = field(default_factory=dict)


def is_saturated(ch1: np.ndarray, ch2: np.ndarray | None = None) -> np.ndarray:
    if ch2 is None:
        return ch1 <= SATURATION_MV
    return (ch1 <= SATURATION_MV) & (ch2 <= SATURATION_MV)


def _fill_short_gaps(signal: np.ndarray, valid: np.ndarray, max_gap: int) -> np.ndarray:
    out = signal.astype(np.float64).copy()
    out[~valid] = np.nan
    n = len(out)
    i = 0
    while i < n:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < n and not valid[j]:
            j += 1
        gap = j - i
        if gap <= max_gap and i > 0 and j < n:
            out[i:j] = np.linspace(out[i - 1], out[j], gap + 2)[1:-1]
        i = j
    mask = ~np.isnan(out)
    if mask.sum() < 2:
        return out
    x = np.arange(n)
    out[~mask] = np.interp(x[~mask], x[mask], out[mask])
    return out


def resample_signal(signal: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if fs_in == fs_out:
        return signal.astype(np.float64)
    from math import gcd

    up, down = int(fs_out), int(fs_in)
    g = gcd(up, down)
    return resample_poly(signal, up // g, down // g).astype(np.float64)


def light_preprocess(
    signal: np.ndarray,
    fs_in: float,
    fs_out: float,
    *,
    highpass_hz: float = 0.5,
    notch_hz: float = 50.0,
    notch_q: float = 30.0,
) -> np.ndarray:
    sig = resample_signal(signal, fs_in, fs_out)
    fs = fs_out
    b, a = butter(2, max(highpass_hz, 0.01) / (fs / 2), btype="high")
    sig = filtfilt(b, a, sig)
    if fs > 2 * notch_hz:
        b, a = iirnotch(notch_hz / (fs / 2), notch_q)
        sig = filtfilt(b, a, sig)
    return sig


def select_lead(ch1: np.ndarray, ch2: np.ndarray, valid: np.ndarray, fs: float) -> tuple[str, np.ndarray]:
    scores: dict[str, float] = {}
    for name, raw in (("ch1", ch1), ("ch2", ch2)):
        sig = _fill_short_gaps(raw, valid, max_gap=int(fs * 0.05))
        proc = light_preprocess(sig, fs, fs)
        qrs_power = float(np.var(np.diff(proc)))
        noise_power = float(np.var(proc - np.median(proc)))
        scores[name] = qrs_power / max(noise_power, 1e-9)
    lead = max(scores, key=scores.get)
    chosen = ch2 if lead == "ch2" else ch1
    return lead, _fill_short_gaps(chosen, valid, max_gap=int(fs * 0.05))


def detect_r_peaks(
    signal: np.ndarray,
    fs: float,
    *,
    method_primary: str = "pantompkins1985",
    method_fallback: str = "neurokit",
) -> tuple[np.ndarray, str]:
    import neurokit2 as nk

    best_peaks: np.ndarray | None = None
    best_method = method_primary
    best_score = -1.0

    for method in (method_primary, method_fallback):
        try:
            _, info = nk.ecg_peaks(signal, sampling_rate=fs, method=method)
        except Exception:
            continue
        peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
        peaks = peaks[peaks > 0]
        if len(peaks) < 3:
            continue
        rr = np.diff(peaks) / fs
        hr = 60.0 / np.median(rr)
        if hr < 30 or hr > 260:
            score = 0.1
        else:
            rr_cv = float(np.std(rr) / max(np.mean(rr), 1e-6))
            score = len(peaks) * (1.0 - min(rr_cv, 1.0))
        if score > best_score:
            best_score = score
            best_peaks = peaks
            best_method = method

    if best_peaks is None:
        return np.array([], dtype=int), method_primary
    return best_peaks, best_method


def _rr_quality(peaks: np.ndarray, fs: float) -> tuple[np.ndarray, float, float]:
    if len(peaks) < 2:
        return np.array([]), 0.0, 0.0
    rr = np.diff(peaks) / fs
    med = float(np.median(rr))
    if med <= 0:
        return rr, 1.0, 1.0
    outlier = (rr < 0.5 * med) | (rr > 1.5 * med)
    duplicate_rate = float(np.mean(rr < 0.25))
    return rr, float(np.mean(outlier)), duplicate_rate


def build_hrv(peaks: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    if len(peaks) < 2:
        z = np.array([])
        return z, z, z, z, 0.0, 0.0
    rr = np.diff(peaks) / fs
    rr_times = peaks[1:] / fs
    hr = 60.0 / rr
    hr_times = rr_times.copy()
    rmssd = float(np.sqrt(np.mean(np.diff(rr * 1000.0) ** 2))) if len(rr) > 1 else 0.0
    sdnn = float(np.std(rr * 1000.0))
    return rr, rr_times, hr, hr_times, rmssd, sdnn


def extract_beats(signal: np.ndarray, fs: float, peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pre = int(BEAT_PRE_SEC * fs)
    post = int(BEAT_POST_SEC * fs)
    win_len = pre + post
    t = (np.arange(win_len) - pre) / fs
    beats = []
    for p in peaks:
        start = p - pre
        end = p + post
        if start < 0 or end > len(signal):
            continue
        beats.append(signal[start:end])
    if not beats:
        return np.zeros((0, win_len)), t
    return np.vstack(beats), t


def build_template(beats: np.ndarray) -> np.ndarray:
    if beats.ndim < 2 or beats.shape[0] == 0:
        return np.array([])
    return np.mean(beats, axis=0)


def build_reference_from_peaks(
    template: np.ndarray,
    template_fs: float,
    peak_times_sec: np.ndarray,
    hr_bpm: np.ndarray,
    hr_times_sec: np.ndarray,
    duration_sec: float,
    output_fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_out = int(duration_sec * output_fs)
    t_out = np.arange(n_out) / output_fs
    if template.size == 0 or len(peak_times_sec) == 0:
        return np.zeros(n_out), t_out

    hr_norm_ts = hr_bpm / max(float(np.median(hr_bpm)), 1e-6)

    pre = int(BEAT_PRE_SEC * output_fs)
    scaled_base = resample_signal(template, template_fs, output_fs)
    win_len = len(scaled_base)
    ref = np.zeros(n_out + win_len)
    for pt in peak_times_sec:
        amp = float(np.interp(pt, hr_times_sec, hr_norm_ts, left=hr_norm_ts[0], right=hr_norm_ts[-1]))
        center = int(pt * output_fs)
        start = center - pre
        end = start + win_len
        if start < 0:
            continue
        ref[start:end] += scaled_base * amp
    return ref[:n_out], t_out


def compute_qc(
    signal: np.ndarray,
    fs: float,
    peaks: np.ndarray,
    method: str,
    lead: str,
    rr_outlier_rate: float,
    duplicate_rate: float,
) -> ECGQC:
    warnings: list[str] = []
    duration_min = len(signal) / fs / 60.0
    n_peaks = len(peaks)
    expected_hr = 80.0
    expected = max(duration_min * expected_hr, 1.0)
    false_peak_rate = max(0.0, abs(n_peaks - expected) / max(n_peaks, 1))

    b, a = butter(1, 0.1 / (fs / 2), btype="low")
    baseline = float(np.std(signal - filtfilt(b, a, signal)))
    noise = float(np.median(np.abs(signal - np.median(signal))))

    score = 100.0
    if n_peaks < 5:
        score -= 40
        warnings.append("too_few_r_peaks")
    if rr_outlier_rate > 0.15:
        score -= 25
        warnings.append("rr_outlier_rate_high")
    if duplicate_rate > 0.1:
        score -= 20
        warnings.append("possible_duplicate_peaks")
    if baseline > 2.0:
        score -= 15
        warnings.append("baseline_drift_high")
    if noise > 5.0:
        score -= 10
        warnings.append("noise_level_high")

    score = float(np.clip(score, 0, 100))
    grade = "good" if score >= 70 else ("medium" if score >= 40 else "bad")
    return ECGQC(
        qi_score=score,
        grade=grade,
        n_peaks=n_peaks,
        false_peak_rate=float(false_peak_rate),
        rr_outlier_rate=float(rr_outlier_rate),
        baseline_drift=baseline,
        noise_level=noise,
        detection_method=method,
        lead_used=lead,
        warnings=warnings,
    )


def process_ecg_segment(
    ch1: np.ndarray,
    ch2: np.ndarray | None,
    valid: np.ndarray,
    *,
    cfg: ECGPipelineConfig | None = None,
    segment_start_idx: int = 0,
) -> ECGPipelineResult | None:
    cfg = cfg or ECGPipelineConfig()
    min_samples = int(cfg.min_valid_segment_sec * cfg.native_fs)
    if valid.sum() < min_samples:
        return None

    if ch2 is None:
        lead, signal = "ch1", _fill_short_gaps(ch1, valid, max_gap=int(cfg.native_fs * 0.05))
    else:
        lead, signal = select_lead(ch1, ch2, valid, cfg.native_fs)

    if valid.sum() < min_samples:
        return None

    proc = light_preprocess(
        signal,
        cfg.native_fs,
        cfg.target_fs,
        highpass_hz=cfg.highpass_hz,
        notch_hz=cfg.notch_hz,
        notch_q=cfg.notch_q,
    )
    fs = cfg.target_fs
    abs_start = segment_start_idx / cfg.native_fs

    peaks, method = detect_r_peaks(
        proc,
        fs,
        method_primary=cfg.rpeak_method_primary,
        method_fallback=cfg.rpeak_method_fallback,
    )
    if len(peaks) < 5:
        return None

    _, rr_outlier, dup_rate = _rr_quality(peaks, fs)
    rr_s, rr_times, hr, hr_times, rmssd, sdnn = build_hrv(peaks, fs)
    beats, template_t = extract_beats(proc, fs, peaks)
    template = build_template(beats)
    if len(beats) == 0 or template.size == 0:
        return None

    peak_times_sec = abs_start + peaks / fs
    rr_times_abs = abs_start + rr_times
    hr_times_abs = abs_start + hr_times
    ref, ref_t = build_reference_from_peaks(template, fs, peaks / fs, hr, hr_times, len(proc) / fs, fs)
    ref_t_abs = abs_start + ref_t

    qc = compute_qc(proc, fs, peaks, method, lead, rr_outlier, dup_rate)

    meta: dict[str, Any] = {
        "native_fs": cfg.native_fs,
        "target_fs": cfg.target_fs,
        "segment_start_idx": segment_start_idx,
        "segment_start_sec": abs_start,
        "duration_sec": len(proc) / fs,
        "valid_fraction": float(valid.mean()),
        "lead": lead,
    }
    if cfg.rec_start is not None:
        meta["rec_start_iso"] = cfg.rec_start.isoformat()
        meta["segment_real_start"] = (cfg.rec_start + timedelta(seconds=abs_start)).isoformat()

    return ECGPipelineResult(
        r_peak_times_sec=peak_times_sec,
        r_peak_sample_idx=peaks,
        rr_intervals_sec=rr_s,
        rr_times_sec=rr_times_abs,
        hr_bpm=hr,
        hr_times_sec=hr_times_abs,
        rmssd_ms=rmssd,
        sdnn_ms=sdnn,
        template=template,
        template_fs=fs,
        template_t_sec=template_t,
        beats=beats,
        ecg_reference_signal=ref,
        reference_fs=fs,
        reference_t_sec=ref_t_abs,
        filtered_ecg=proc,
        filtered_fs=fs,
        qc=qc,
        metadata=meta,
    )


def save_ecg_result(result: ECGPipelineResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mat = {
        "r_peak_times_sec": result.r_peak_times_sec,
        "rr_intervals_sec": result.rr_intervals_sec,
        "rr_times_sec": result.rr_times_sec,
        "hr_bpm": result.hr_bpm,
        "hr_times_sec": result.hr_times_sec,
        "rmssd_ms": result.rmssd_ms,
        "sdnn_ms": result.sdnn_ms,
        "ecg_template": result.template,
        "template_fs": result.template_fs,
        "template_t_sec": result.template_t_sec,
        "ecg_beats": result.beats,
        "ecg_reference_signal": result.ecg_reference_signal,
        "reference_fs": result.reference_fs,
        "reference_t_sec": result.reference_t_sec,
        "filtered_ecg": result.filtered_ecg,
        "filtered_fs": result.filtered_fs,
        "qc_score": result.qc.qi_score,
        "qc_grade": result.qc.grade,
    }
    sio.savemat(str(out_path), mat, do_compression=True)

    summary = {
        "qc": asdict(result.qc),
        "metadata": result.metadata,
        "n_r_peaks": int(len(result.r_peak_times_sec)),
        "mean_hr_bpm": float(np.mean(result.hr_bpm)) if len(result.hr_bpm) else None,
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def iter_beika_valid_segments(
    csv_path: Path,
    *,
    chunk_rows: int = 2_000_000,
    cfg: ECGPipelineConfig | None = None,
    max_segment_sec: float = 0.0,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (start_index, ch1, ch2, valid_mask) for each contiguous valid region."""
    import pandas as pd

    cfg = cfg or ECGPipelineConfig()
    min_len = int(cfg.min_valid_segment_sec * cfg.native_fs)
    max_len = int(max_segment_sec * cfg.native_fs) if max_segment_sec > 0 else 0

    carry_ch1: list[float] = []
    carry_ch2: list[float] = []
    carry_valid: list[bool] = []
    carry_start: int | None = None

    def emit_pieces(
        start: int, c1: np.ndarray, c2: np.ndarray, v: np.ndarray
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        if len(c1) < min_len:
            return
        if max_len <= 0 or len(c1) <= max_len:
            yield start, c1, c2, v
            return
        offset = 0
        while offset + min_len <= len(c1):
            end = min(offset + max_len, len(c1))
            piece = slice(offset, end)
            if (end - offset) >= min_len:
                yield start + offset, c1[piece], c2[piece], v[piece]
            if end >= len(c1):
                break
            offset = end

    def flush() -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        nonlocal carry_ch1, carry_ch2, carry_valid, carry_start
        if carry_start is None or len(carry_ch1) < min_len:
            carry_ch1, carry_ch2, carry_valid, carry_start = [], [], [], None
            return
        yield from emit_pieces(
            carry_start,
            np.asarray(carry_ch1, dtype=np.float64),
            np.asarray(carry_ch2, dtype=np.float64),
            np.asarray(carry_valid, dtype=bool),
        )
        carry_ch1, carry_ch2, carry_valid, carry_start = [], [], [], None

    for chunk in pd.read_csv(csv_path, chunksize=chunk_rows):
        ch1 = chunk["ch1_voltage"].to_numpy(dtype=np.float64)
        ch2 = chunk["ch2_voltage"].to_numpy(dtype=np.float64)
        idx = chunk["index"].to_numpy(dtype=np.int64)
        valid = ~is_saturated(ch1, ch2)

        i = 0
        while i < len(valid):
            if valid[i]:
                if carry_start is None:
                    carry_start = int(idx[i])
                j = i
                while j < len(valid) and valid[j]:
                    carry_ch1.append(ch1[j])
                    carry_ch2.append(ch2[j])
                    carry_valid.append(True)
                    j += 1
                i = j
            else:
                if carry_start is not None:
                    yield from flush()
                i += 1

    yield from flush()


def merge_short_gaps_in_segment(
    ch1: np.ndarray,
    ch2: np.ndarray,
    valid: np.ndarray,
    *,
    max_gap_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split long segment on large saturation gaps; return list would be heavy — mark internal gaps invalid."""
    out_valid = valid.copy()
    n = len(out_valid)
    i = 0
    while i < n:
        if out_valid[i]:
            i += 1
            continue
        j = i
        while j < n and not out_valid[j]:
            j += 1
        if (j - i) > max_gap_samples:
            i = j
            continue
        if i > 0 and j < n:
            out_valid[i:j] = True
        i = j
    return ch1, ch2, out_valid
