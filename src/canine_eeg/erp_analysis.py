"""V13 ERP extraction: 1s locked epochs, grand average, N100/P100 peaks, waveform plots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_ROI = ["O1", "O2", "Oz", "Pz"]
CATEGORY_COLORS = {
    "human": "#e74c3c",
    "dog": "#3498db",
    "house": "#2ecc71",
    "grating": "#9b59b6",
    "blank": "#95a5a6",
}
CATEGORY_LABELS = {
    "human": "人脸",
    "dog": "狗脸",
    "house": "房屋",
    "grating": "光栅",
    "blank": "空白",
}
FLICKER_FREQ_COLORS = {
    "0.5": "#e74c3c",
    "1": "#3498db",
    "1.5": "#2ecc71",
    "2": "#9b59b6",
}
ARTIFACT_THRESH_UV = 100.0


def _erp_condition_color(cond: str) -> str:
    if cond in CATEGORY_COLORS:
        return CATEGORY_COLORS[cond]
    key = cond.strip()
    if key in FLICKER_FREQ_COLORS:
        return FLICKER_FREQ_COLORS[key]
    try:
        norm = f"{float(key):g}"
        return FLICKER_FREQ_COLORS.get(norm, "#555555")
    except ValueError:
        return "#555555"


def _erp_condition_label(cond: str) -> str:
    if cond in CATEGORY_LABELS:
        return CATEGORY_LABELS[cond]
    try:
        float(cond)
        return f"{cond} Hz"
    except ValueError:
        return cond


def _bandpass_erp(eeg: np.ndarray, fs: float, low: float = 0.1, high: float = 40.0) -> np.ndarray:
    nyq = fs / 2.0
    if high >= nyq:
        high = nyq * 0.95
    b, a = butter(4, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, eeg, axis=-1)


def process_flicker_paradigm(
    eeg: np.ndarray,
    events: list[tuple[float, Any]],
    fs: float,
    win_sec: float = 1.0,
) -> dict[str, Any]:
    """V13 §11.2 — 0-1000ms windows stacked per frequency condition."""
    win_samples = int(win_sec * fs)
    n_ch = eeg.shape[0]
    by_freq: dict[str, list[np.ndarray]] = {}

    for onset, label in events:
        freq = str(label)
        start = int(float(onset) * fs)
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


def _normalize_events(events: list) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for item in events or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((float(item[0]), str(item[1])))
        elif isinstance(item, dict):
            out.append((float(item.get("onset", 0)), str(item.get("label", item.get("category", "")))))
    return out


def extract_erp_epochs(
    eeg: np.ndarray,
    fs: float,
    events: list,
    *,
    t_pre: float = 0.1,
    t_post: float = 1.0,
    grouping_key: str | None = None,
    categories: tuple[str, ...] | None = None,
    artifact_uv: float = ARTIFACT_THRESH_UV,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int]]:
    """
    Extract baseline-corrected epochs grouped by condition label.
    Returns (epochs_by_condition ch×trial×sample, times_sec, n_rejected).
    """
    n_pre = int(t_pre * fs)
    n_post = int(t_post * fs)
    win_len = n_pre + n_post
    times = (np.arange(win_len) - n_pre) / fs
    norm = _normalize_events(events)
    groups: dict[str, list[np.ndarray]] = {}
    rejected: dict[str, int] = {}

    for onset, label in norm:
        key = str(label)
        if categories and key not in categories:
            continue
        start = int(float(onset) * fs) - n_pre
        end = start + win_len
        if start < 0 or end > eeg.shape[1]:
            rejected[key] = rejected.get(key, 0) + 1
            continue
        seg = eeg[:, start:end].astype(np.float64)
        if np.ptp(seg) > artifact_uv:
            rejected[key] = rejected.get(key, 0) + 1
            continue
        seg = seg - seg[:, :n_pre].mean(axis=1, keepdims=True)
        groups.setdefault(key, []).append(seg)

    epochs: dict[str, np.ndarray] = {}
    for key, trials in groups.items():
        if trials:
            epochs[key] = np.stack(trials, axis=1)
    return epochs, times, rejected


def grand_average_epochs(epochs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.mean(axis=1) for k, v in epochs.items() if v.size > 0}


def find_peak(
    wave: np.ndarray,
    times: np.ndarray,
    t_window: tuple[float, float],
    *,
    polarity: str = "negative",
) -> tuple[float | None, float | None]:
    """Return (amplitude_uV, latency_sec) for ROI-averaged or single-channel wave."""
    mask = (times >= t_window[0]) & (times <= t_window[1])
    if not mask.any():
        return None, None
    segment = wave[mask]
    seg_times = times[mask]
    idx = int(np.argmin(segment) if polarity == "negative" else np.argmax(segment))
    return float(segment[idx]), float(seg_times[idx])


def _pick_roi_indices(channel_names: list[str], roi: list[str] | None = None) -> list[int]:
    names = roi or DEFAULT_ROI
    idx = [channel_names.index(ch) for ch in names if ch in channel_names]
    if not idx:
        idx = list(range(min(3, len(channel_names))))
    return idx


def measure_erp_peaks(
    erp_avg: dict[str, np.ndarray],
    times: np.ndarray,
    channel_names: list[str],
    peak_specs: dict[str, tuple[float, float]],
    *,
    roi: list[str] | None = None,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """peak_specs e.g. {'N100': (0.08, 0.15), 'P100': (0.06, 0.12)} — windows in seconds."""
    roi_idx = _pick_roi_indices(channel_names, roi)
    results: dict[str, dict[str, dict[str, float | None]]] = {}

    for cond, wave in erp_avg.items():
        results[cond] = {}
        roi_wave = wave[roi_idx, :].mean(axis=0)
        for peak_name, window in peak_specs.items():
            pol = "negative" if peak_name.upper().startswith("N") else "positive"
            amp, lat = find_peak(roi_wave, times, window, polarity=pol)
            results[cond][peak_name] = {
                "amplitude_uv": round(amp, 3) if amp is not None else None,
                "latency_ms": round(lat * 1000, 1) if lat is not None else None,
            }
    return results


def plot_erp_waveforms(
    erp_avg: dict[str, np.ndarray],
    times: np.ndarray,
    channel_names: list[str],
    output_path: Path,
    *,
    paradigm: str,
    subject: str,
    peaks: dict[str, dict[str, dict[str, float | None]]] | None = None,
    peak_windows: dict[str, tuple[float, float]] | None = None,
    title_suffix: str = "",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    roi_idx = _pick_roi_indices(channel_names)
    n_plots = min(len(channel_names), 9)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    fig.suptitle(f"{subject} — {paradigm} ERP{title_suffix}", fontsize=13, fontweight="bold")

    for i in range(n_plots):
        ax = axes[i // n_cols][i % n_cols]
        ch_idx = i
        for cond, wave in erp_avg.items():
            color = _erp_condition_color(cond)
            label = _erp_condition_label(cond)
            ax.plot(times * 1000, wave[ch_idx, :], color=color, linewidth=1.5, label=label)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
        if peak_windows:
            for pname, window in peak_windows.items():
                ax.axvspan(window[0] * 1000, window[1] * 1000, alpha=0.08, color="#f39c12")
        ax.set_title(channel_names[ch_idx])
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("uV")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ROI overlay plot
    roi_path = output_path.with_name(output_path.stem + "_roi.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    for cond, wave in erp_avg.items():
        color = _erp_condition_color(cond)
        label = _erp_condition_label(cond)
        roi_wave = wave[roi_idx, :].mean(axis=0)
        ax.plot(times * 1000, roi_wave, color=color, linewidth=2, label=label)
        if peaks and cond in peaks:
            for pname, vals in peaks[cond].items():
                if vals.get("latency_ms") is not None and vals.get("amplitude_uv") is not None:
                    ax.plot(
                        vals["latency_ms"],
                        vals["amplitude_uv"],
                        "o",
                        color=color,
                        markersize=8,
                        markeredgecolor="black",
                    )
    if peak_windows:
        for window in peak_windows.values():
            ax.axvspan(window[0] * 1000, window[1] * 1000, alpha=0.12, color="#f39c12")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_title(f"{subject} — {paradigm} ROI average")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("uV")
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(roi_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_flicker_per_frequency(
    erp_avg: dict[str, np.ndarray],
    times: np.ndarray,
    channel_names: list[str],
    output_dir: Path,
    *,
    subject: str,
    paradigm: str,
    peaks: dict[str, dict[str, dict[str, float | None]]] | None = None,
    peak_windows: dict[str, tuple[float, float]] | None = None,
    title_suffix: str = "",
) -> list[str]:
    """频闪：每个频率单独一张 ERP 图（全通道叠加平均波形）。

    满足"根据不同频率分别叠加"的需求——每个频率一张图，而非全部频率叠在同一张图里。
    返回各频率 PNG 路径列表。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_subj = subject.replace("/", "_")
    safe_para = paradigm.replace("/", "_")
    paths: list[str] = []
    roi_idx = _pick_roi_indices(channel_names)
    n_plots = min(len(channel_names), 9)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols

    for freq in sorted(erp_avg.keys(), key=lambda f: float(f)):
        wave = erp_avg[freq]
        plot_path = output_dir / f"{safe_subj}_{safe_para}_{freq}Hz_erp.png"
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
        fig.suptitle(
            f"{subject} — {paradigm} {freq}Hz ERP{title_suffix}",
            fontsize=13,
            fontweight="bold",
        )
        for i in range(n_plots):
            ax = axes[i // n_cols][i % n_cols]
            color = _erp_condition_color(freq)
            ax.plot(times * 1000, wave[i, :], color=color, linewidth=1.5)
            ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
            ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
            if peak_windows:
                for window in peak_windows.values():
                    ax.axvspan(window[0] * 1000, window[1] * 1000, alpha=0.08, color="#f39c12")
            ax.set_title(channel_names[i])
            ax.set_xlabel("Time (ms)")
            ax.set_ylabel("uV")
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(plot_path))
    return paths


def save_flicker_erp_mat(path: Path, flicker_result: dict[str, dict[str, Any]], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mat: dict[str, Any] = {"unit": "uV", **meta}
    for freq, payload in flicker_result.items():
        safe = freq.replace(".", "p")
        mat[f"freq_{safe}_single_trials"] = payload["single_trials"]
        mat[f"freq_{safe}_averaged"] = payload["averaged_waveform"]
        mat[f"freq_{safe}_n_trials"] = payload["n_trials_averaged"]
    sio.savemat(str(path), mat)


def run_paradigm_erp(
    eeg_clean: np.ndarray,
    fs: float,
    channel_names: list[str],
    events: list,
    paradigm_cfg: dict,
    *,
    subject: str,
    paradigm: str,
    output_dir: Path,
) -> dict[str, Any]:
    """
    Run ERP analysis per paradigm erp_analysis config block.
    Saves PNG plots and optional MAT; returns metrics dict for result row notes.
    """
    erp_cfg = paradigm_cfg.get("erp_analysis") or {}
    if not erp_cfg.get("enabled"):
        return {"status": "disabled"}

    if not events:
        return {"status": "no_events", "erp_locking": False}

    t_pre = float(erp_cfg.get("epoch_pre_sec", 0.1))
    t_post = float(erp_cfg.get("epoch_post_sec", 1.0))
    plot_suffix = str(erp_cfg.get("plot_title_suffix", "") or "")
    if not plot_suffix and abs(t_pre - 0.2) < 1e-6 and abs(t_post - 0.8) < 1e-6:
        plot_suffix = " (-200~+800ms)"
    categories = tuple(erp_cfg.get("categories") or ())
    strategy = erp_cfg.get("strategy", "erp_locked")

    eeg_erp = _bandpass_erp(eeg_clean, fs)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_subj = subject.replace("/", "_")
    safe_para = paradigm.replace("/", "_")
    result: dict[str, Any] = {"status": "ok", "erp_locking": True, "plot_paths": [], "conditions": {}}

    peak_specs: dict[str, tuple[float, float]] = {}
    if "N100" in erp_cfg.get("peaks", ["N100"]):
        w = erp_cfg.get("n100_window_ms", (80, 150))
        peak_specs["N100"] = (w[0] / 1000.0, w[1] / 1000.0)
    if "P100" in erp_cfg.get("peaks", []):
        w = erp_cfg.get("p100_window_ms", (60, 120))
        peak_specs["P100"] = (w[0] / 1000.0, w[1] / 1000.0)

    if strategy == "flicker_window_average":
        flicker = process_flicker_paradigm(eeg_erp, events, fs, win_sec=t_post)
        if not flicker:
            return {"status": "no_epochs", "erp_locking": False}
        # Times for 0..1s post-stimulus (no pre baseline in averaged flicker windows per V13 §11.2)
        win_samples = int(t_post * fs)
        times = np.arange(win_samples) / fs
        erp_avg = {freq: payload["averaged_waveform"] for freq, payload in flicker.items()}
        peaks = measure_erp_peaks(erp_avg, times, channel_names, peak_specs)
        plot_path = output_dir / f"{safe_subj}_{safe_para}_erp.png"
        plot_erp_waveforms(
            erp_avg, times, channel_names, plot_path,
            paradigm=paradigm, subject=subject,
            peaks=peaks, peak_windows=peak_specs,
            title_suffix=plot_suffix or " (SSVEP 1s avg)",
        )
        result["plot_paths"] = [str(plot_path), str(plot_path.with_name(plot_path.stem + "_roi.png"))]
        # 按频率分别叠加出图：每个频率一张独立 ERP 图
        per_freq_paths = plot_flicker_per_frequency(
            erp_avg, times, channel_names, output_dir,
            subject=subject, paradigm=paradigm,
            peaks=peaks, peak_windows=peak_specs,
            title_suffix=plot_suffix or " (SSVEP 1s avg)",
        )
        result["plot_paths"].extend(per_freq_paths)
        result["per_frequency_plots"] = per_freq_paths
        mat_path = output_dir / f"{safe_subj}_{safe_para}_flicker_erp.mat"
        save_flicker_erp_mat(
            mat_path,
            flicker,
            {"fs": fs, "channel_names": channel_names, "paradigm": paradigm, "subject_id": subject},
        )
        result["erp_mat"] = str(mat_path)
        for freq, payload in flicker.items():
            result["conditions"][freq] = {
                "n_trials": payload["n_trials_averaged"],
                "peaks": peaks.get(freq, {}),
            }
        return result

    epochs, times, rejected = extract_erp_epochs(
        eeg_erp,
        fs,
        events,
        t_pre=t_pre,
        t_post=t_post,
        categories=categories or None,
    )
    if not epochs:
        return {"status": "no_epochs", "erp_locking": False, "rejected": rejected}

    erp_avg = grand_average_epochs(epochs)
    peaks = measure_erp_peaks(erp_avg, times, channel_names, peak_specs)
    plot_path = output_dir / f"{safe_subj}_{safe_para}_erp.png"
    plot_erp_waveforms(
        erp_avg, times, channel_names, plot_path,
        paradigm=paradigm, subject=subject,
        peaks=peaks, peak_windows=peak_specs,
        title_suffix=plot_suffix,
    )
    result["plot_paths"] = [str(plot_path), str(plot_path.with_name(plot_path.stem + "_roi.png"))]
    metrics_path = output_dir / f"{safe_subj}_{safe_para}_erp_metrics.json"
    for cond, arr in epochs.items():
        result["conditions"][cond] = {
            "n_trials": int(arr.shape[1]),
            "n_rejected": rejected.get(cond, 0),
            "peaks": peaks.get(cond, {}),
        }
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["metrics_json"] = str(metrics_path)
    return result


def format_erp_notes(erp_result: dict[str, Any]) -> str:
    if erp_result.get("status") != "ok":
        return f"ERP:{erp_result.get('status', 'skip')}"
    parts = ["ERP分析完成"]
    for cond, info in (erp_result.get("conditions") or {}).items():
        peak_bits = []
        for pname, vals in (info.get("peaks") or {}).items():
            if vals.get("amplitude_uv") is not None:
                peak_bits.append(f"{pname}={vals['amplitude_uv']:.1f}uV@{vals.get('latency_ms', '?')}ms")
        label = CATEGORY_LABELS.get(cond, f"{cond}Hz")
        peak_str = ",".join(peak_bits) if peak_bits else "无峰"
        parts.append(f"{label}(n={info.get('n_trials', 0)},{peak_str})")
    n_plots = len(erp_result.get("plot_paths") or [])
    if n_plots:
        parts.append(f"波形图×{n_plots}")
    return "; ".join(parts)
