#!/usr/bin/env python3
"""原始/滤波后 EEG 信号质量分析：幅值中位数、Delta占比、时域波形、频域柱状图。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.process import bandpass_filter, notch_filter  # noqa: E402

# 非 EEG 通道（接地、坏道等）
SKIP_CHANNELS = {"no", "jiedi", "gnd", "ref", "status", "trigger"}

BANDS = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 50),
}


def load_brainvision(vhdr_path: Path) -> tuple[np.ndarray, float, list[str]]:
    """加载 BrainVision 数据，返回 (ch x samples, µV)。"""
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_brainvision(str(vhdr_path), preload=True, verbose=False)
    picks = [
        i for i, ch in enumerate(raw.ch_names)
        if ch.lower().strip() not in SKIP_CHANNELS
    ]
    raw = raw.pick(picks)
    data_v = raw.get_data()
    # MNE 以 V 为单位；BrainVision 头文件标注 µV，需换算
    p95 = float(np.percentile(np.abs(data_v), 95))
    if p95 < 0.01:
        data_uv = data_v * 1e6
    else:
        data_uv = data_v * 1e6 if p95 < 1.0 else data_v
    return data_uv.astype(np.float64), float(raw.info["sfreq"]), list(raw.ch_names)


def compute_quality(eeg: np.ndarray, fs: float, channel_names: list[str]) -> dict:
    """幅值中位数 + Delta(0.5–4Hz) 频段功率占比。"""
    median_abs = float(np.median(np.abs(eeg)))
    median_per_ch = {
        ch: round(float(np.median(np.abs(eeg[i]))), 2)
        for i, ch in enumerate(channel_names)
    }
    freqs, psd = welch(eeg, fs=fs, axis=-1)
    delta_idx = (freqs >= 0.5) & (freqs <= 4)
    total = np.maximum(psd.sum(axis=-1), 1e-12)
    delta_ratio_per_ch = psd[:, delta_idx].sum(axis=-1) / total
    delta_ratio = float(np.mean(delta_ratio_per_ch))
    return {
        "median_abs_uv": round(median_abs, 2),
        "median_abs_per_channel_uv": median_per_ch,
        "delta_ratio": round(delta_ratio, 4),
        "delta_ratio_pct": round(delta_ratio * 100, 2),
        "delta_ratio_per_channel": {
            ch: round(float(v), 4) for ch, v in zip(channel_names, delta_ratio_per_ch)
        },
    }


def band_powers(eeg: np.ndarray, fs: float) -> dict[str, float]:
    """各频段绝对功率（用于柱状图）。"""
    freqs, psd = welch(eeg, fs=fs, axis=-1)
    psd_mean = psd.mean(axis=0)
    out: dict[str, float] = {}
    for name, (lo, hi) in BANDS.items():
        idx = (freqs >= lo) & (freqs < hi)
        out[name] = float(psd_mean[idx].sum())
    return out


def find_most_stable_segment(
    eeg: np.ndarray,
    fs: float,
    window_sec: float = 4.0,
    step_sec: float = 0.5,
) -> tuple[int, int]:
    """滑动窗口找方差最小的最平稳片段。"""
    n_samples = eeg.shape[1]
    win = max(int(window_sec * fs), 1)
    step = max(int(step_sec * fs), 1)
    if n_samples <= win:
        return 0, n_samples

    best_start = 0
    best_score = np.inf
    for start in range(0, n_samples - win + 1, step):
        seg = eeg[:, start : start + win]
        score = float(np.var(seg))
        if score < best_score:
            best_score = score
            best_start = start
    return best_start, best_start + win


def plot_time_domain(
    eeg: np.ndarray,
    fs: float,
    channel_names: list[str],
    start: int,
    end: int,
    title: str,
    out_path: Path,
) -> None:
    seg = eeg[:, start:end]
    t = np.arange(seg.shape[1]) / fs + start / fs
    n_ch = seg.shape[0]
    fig, axes = plt.subplots(n_ch, 1, figsize=(12, max(2.0, 1.2 * n_ch)), sharex=True)
    if n_ch == 1:
        axes = [axes]
    for ax, ch_name, trace in zip(axes, channel_names, seg):
        ax.plot(t, trace, linewidth=0.6, color="#2563eb")
        ax.set_ylabel(f"{ch_name}\n(µV)", fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_freq_bars(band_power: dict[str, float], title: str, out_path: Path) -> None:
    names = list(band_power.keys())
    values = [band_power[k] for k in names]
    total = sum(values) or 1.0
    rel = [v / total * 100 for v in values]
    colors = ["#1e40af", "#3b82f6", "#60a5fa", "#93c5fd", "#bfdbfe"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, rel, color=colors[: len(names)], edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Relative power (%)")
    ax.set_xlabel("Frequency band")
    ax.set_title(title, fontweight="bold")
    for bar, pct in zip(bars, rel):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(rel) * 1.2 + 1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze_stage(
    eeg: np.ndarray,
    fs: float,
    channel_names: list[str],
    stage_label: str,
    out_dir: Path,
    prefix: str,
    file_tag: str,
) -> dict:
    quality = compute_quality(eeg, fs, channel_names)
    start, end = find_most_stable_segment(eeg, fs)
    stable_dur = (end - start) / fs
    band_pwr = band_powers(eeg, fs)

    time_png = out_dir / f"{prefix}_time_{file_tag}.png"
    freq_png = out_dir / f"{prefix}_freq_{file_tag}.png"
    plot_time_domain(
        eeg,
        fs,
        channel_names,
        start,
        end,
        f"{stage_label} — most stable segment ({stable_dur:.1f}s, t={start/fs:.1f}–{end/fs:.1f}s)",
        time_png,
    )
    plot_freq_bars(band_pwr, f"{stage_label} — band power distribution", freq_png)

    return {
        "stage": stage_label,
        "duration_sec": round(eeg.shape[1] / fs, 2),
        "stable_segment_sec": round(stable_dur, 2),
        "stable_segment_start_sec": round(start / fs, 2),
        "stable_segment_end_sec": round(end / fs, 2),
        "quality": quality,
        "band_powers": {k: round(v, 4) for k, v in band_pwr.items()},
        "plots": {"time_domain": str(time_png), "frequency": str(freq_png)},
    }


def run(vhdr_path: Path, out_dir: Path | None = None) -> dict:
    vhdr_path = vhdr_path.resolve()
    stem = vhdr_path.stem.replace(" ", "_")
    out_dir = out_dir or (ROOT / "output" / "quality_reports" / stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_raw, fs, ch_names = load_brainvision(vhdr_path)
    print(f"Loaded: {vhdr_path.name}")
    print(f"  Channels ({len(ch_names)}): {', '.join(ch_names)}")
    print(f"  Fs={fs} Hz, duration={eeg_raw.shape[1]/fs:.1f}s")

    report: dict = {
        "source": str(vhdr_path),
        "fs_hz": fs,
        "channel_names": ch_names,
        "raw": analyze_stage(eeg_raw, fs, ch_names, "Raw signal", out_dir, stem, "raw"),
    }

    eeg_filt = notch_filter(bandpass_filter(eeg_raw, fs, low=0.5, high=50.0), fs, freq=50.0)
    report["filtered"] = analyze_stage(
        eeg_filt, fs, ch_names, "Filtered (0.5-50 Hz + 50 Hz notch)", out_dir, stem, "filtered"
    )

    json_path = out_dir / f"{stem}_quality_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for stage_key, label in [("raw", "原始信号"), ("filtered", "滤波后")]:
        q = report[stage_key]["quality"]
        print(f"\n=== {label} ===")
        print(f"  幅值中位数: {q['median_abs_uv']} uV")
        print(f"  Delta频段占比: {q['delta_ratio_pct']}%")
        print(f"  时域图: {report[stage_key]['plots']['time_domain']}")
        print(f"  频域图: {report[stage_key]['plots']['frequency']}")

    print(f"\nReport JSON: {json_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="EEG raw/filtered signal quality analysis")
    parser.add_argument(
        "vhdr",
        nargs="?",
        default=r"d:\下载\wechat\xwechat_files\wxid_x89nys6m3jgz22_2caf\msg\file\2026-07\becca jingxi.vhdr",
        help="BrainVision .vhdr file path",
    )
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory")
    args = parser.parse_args()
    run(Path(args.vhdr), args.out_dir)


if __name__ == "__main__":
    main()
