#!/usr/bin/env python3
"""Pick best-quality epoch from clean EEG and plot waveform + full-duration spectrum."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from scipy.signal import welch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "output" / "mat" / "run_20260709_092546"
DEFAULT_FILES = [
    "BONNIE_jingxi2026.07.08_15.20.48_clean.mat",
    "BONNIE_angry2026.07.08_15.29.55_clean.mat",
]
BAND_DEFS = {
    "Delta": (0.5, 4, "#7f8c8d"),
    "Theta": (4, 8, "#3498db"),
    "Alpha": (8, 13, "#2ecc71"),
    "Beta": (13, 30, "#f1c40f"),
    "Gamma": (30, 45, "#e74c3c"),
}


def compute_band_powers(eeg: np.ndarray, fs: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return band names, absolute power (n_ch, n_bands), relative power % (n_ch, n_bands)."""
    nperseg = min(int(4 * fs), eeg.shape[1])
    freqs, psd = welch(eeg, fs=fs, axis=-1, nperseg=nperseg, noverlap=nperseg // 2)
    names = list(BAND_DEFS.keys())
    abs_powers = np.zeros((eeg.shape[0], len(names)), dtype=np.float64)
    for j, (_, (lo, hi, _)) in enumerate(BAND_DEFS.items()):
        idx = (freqs >= lo) & (freqs <= hi)
        if not np.any(idx):
            continue
        abs_powers[:, j] = np.trapezoid(psd[:, idx], freqs[idx], axis=-1)
    total = np.maximum(abs_powers.sum(axis=1, keepdims=True), 1e-12)
    rel_powers = 100.0 * abs_powers / total
    return names, abs_powers, rel_powers


GTECH_MONTAGE = ["Fp1", "F3", "P3", "O1", "Fp2", "F4", "O2", "P4"]


def load_clean_mat(path: Path) -> tuple[np.ndarray, float, list[str], dict]:
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    data = np.asarray(mat["clean_data"], dtype=np.float64)
    fs = float(mat.get("fs", 256.0))
    ch_raw = mat.get("channel_names", GTECH_MONTAGE)
    if isinstance(ch_raw, np.ndarray):
        ch_names = [str(x) for x in ch_raw.tolist()]
    elif isinstance(ch_raw, (list, tuple)):
        ch_names = [str(x) for x in ch_raw]
    else:
        ch_names = list(GTECH_MONTAGE)
    meta = {
        "raw_file": str(getattr(mat, "raw_file", path.stem)),
        "paradigm": str(getattr(mat, "paradigm", "")),
        "subject_id": str(getattr(mat, "subject_id", "")),
        "bad_time_ratio": float(getattr(mat, "bad_time_ratio_150uv", np.nan)),
    }
    return data, fs, ch_names, meta


def find_best_epoch(
    eeg: np.ndarray,
    fs: float,
    *,
    window_sec: float = 9.0,
    step_sec: float = 1.0,
    amp_thresh_uv: float = 150.0,
) -> dict:
    """Pick window with lowest artifact score (pipeline-aligned peak-to-peak heuristic)."""
    n_ch, n_samp = eeg.shape
    win = max(int(window_sec * fs), 1)
    step = max(int(step_sec * fs), 1)
    if n_samp < win:
        return {
            "start_idx": 0,
            "end_idx": n_samp,
            "start_sec": 0.0,
            "end_sec": n_samp / fs,
            "score": float("inf"),
            "max_p2p_uv": float("nan"),
            "bad_fraction": 1.0,
        }

    best: dict | None = None
    for start in range(0, n_samp - win + 1, step):
        chunk = eeg[:, start : start + win]
        p2p = np.ptp(chunk, axis=1)
        max_p2p = float(np.max(p2p))
        mean_abs = float(np.mean(np.abs(chunk)))
        ch_std = np.std(chunk, axis=1)
        median_std = float(np.median(ch_std))
        flat_fraction = float(np.mean(ch_std < 2.0))
        bad_fraction = float(np.mean(np.max(np.abs(chunk), axis=0) > amp_thresh_uv))
        jump = float(np.max(np.abs(np.diff(chunk, axis=1))))

        bin_samp = max(int(fs), 1)
        good_bins = 0
        total_bins = 0
        for i in range(0, chunk.shape[1] - bin_samp + 1, bin_samp):
            sub = chunk[:, i : i + bin_samp]
            total_bins += 1
            if float(np.max(np.ptp(sub, axis=1))) < 80.0 and float(np.median(np.std(sub, axis=1))) > 3.0:
                good_bins += 1
        good_fraction = good_bins / max(total_bins, 1)

        flat_penalty = 80.0 if mean_abs < 5.0 else 0.0
        flat_penalty += 120.0 * flat_fraction
        jump_penalty = max(0.0, jump - 40.0) * 2.0
        score = max_p2p + 400.0 * bad_fraction + flat_penalty + jump_penalty - 80.0 * good_fraction
        cand = {
            "start_idx": start,
            "end_idx": start + win,
            "start_sec": start / fs,
            "end_sec": (start + win) / fs,
            "score": score,
            "max_p2p_uv": max_p2p,
            "bad_fraction": bad_fraction,
            "mean_abs_uv": mean_abs,
            "median_std_uv": median_std,
            "max_jump_uv": jump,
            "flat_fraction": flat_fraction,
            "good_fraction": good_fraction,
        }
        if best is None or cand["score"] < best["score"]:
            best = cand
    assert best is not None
    return best


def plot_waveform(
    eeg: np.ndarray,
    fs: float,
    ch_names: list[str],
    epoch: dict,
    meta: dict,
    out_path: Path,
) -> None:
    chunk = eeg[:, epoch["start_idx"] : epoch["end_idx"]]
    n_ch = chunk.shape[0]
    t = np.arange(chunk.shape[1]) / fs + epoch["start_sec"]
    fig, axes = plt.subplots(n_ch, 1, figsize=(12, 1.6 * n_ch), sharex=True)
    if n_ch == 1:
        axes = [axes]
    offsets = np.std(chunk, axis=1)
    offsets = np.where(offsets > 1e-6, offsets, 1.0)
    for i, ax in enumerate(axes):
        ax.plot(t, chunk[i], color="#1f77b4", linewidth=0.8)
        ax.set_ylabel(f"{ch_names[i]}\n(uV)", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.text(
            0.01, 0.92,
            f"std={offsets[i]:.1f}",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
        )
    axes[-1].set_xlabel("Time (s)")
    title = (
        f"Best epoch waveform | {meta.get('subject_id', '')} / {meta.get('paradigm', '')}\n"
        f"{epoch['start_sec']:.1f}-{epoch['end_sec']:.1f}s | "
        f"score={epoch['score']:.1f}, max_p2p={epoch['max_p2p_uv']:.1f} uV, "
        f"bad_frac={epoch['bad_fraction']:.1%}, good_frac={epoch.get('good_fraction', 0):.1%}"
    )
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_full_bandpower_bars(
    eeg: np.ndarray,
    fs: float,
    ch_names: list[str],
    meta: dict,
    out_path: Path,
) -> None:
    band_names, abs_powers, rel_powers = compute_band_powers(eeg, fs)
    n_ch = eeg.shape[0]
    colors = [BAND_DEFS[b][2] for b in band_names]
    x = np.arange(len(band_names))

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes_flat = axes.ravel()
    for i, ax in enumerate(axes_flat):
        if i >= n_ch:
            ax.axis("off")
            continue
        bars = ax.bar(x, rel_powers[i], color=colors, edgecolor="#333333", linewidth=0.6)
        ax.set_title(ch_names[i], fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(band_names, fontsize=8)
        ax.set_ylim(0, max(60.0, float(np.max(rel_powers[i]) * 1.15)))
        ax.set_ylabel("相对功率 (%)")
        ax.grid(True, axis="y", alpha=0.25)
        for bar, pct, absp in zip(bars, rel_powers[i], abs_powers[i]):
            if pct >= 8:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.8,
                    f"{pct:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    duration_sec = eeg.shape[1] / fs
    fig.suptitle(
        f"全时频段功率柱状图 (Welch) | {meta.get('subject_id', '')} / {meta.get('paradigm', '')}\n"
        f"duration={duration_sec:.1f}s, fs={fs:.0f}Hz, 相对功率=各频段/全频段之和",
        fontsize=11,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_full_bandpower_summary(
    eeg: np.ndarray,
    fs: float,
    ch_names: list[str],
    meta: dict,
    out_path: Path,
) -> None:
    """All channels grouped by band — overview bar chart."""
    band_names, abs_powers, rel_powers = compute_band_powers(eeg, fs)
    n_bands = len(band_names)
    n_ch = eeg.shape[0]
    x = np.arange(n_bands)
    width = 0.8 / max(n_ch, 1)
    palette = plt.cm.tab10(np.linspace(0, 1, n_ch))

    fig, ax = plt.subplots(figsize=(12, 5))
    for i in range(n_ch):
        offset = (i - (n_ch - 1) / 2) * width
        ax.bar(x + offset, rel_powers[i], width=width, label=ch_names[i], color=palette[i], edgecolor="#333", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(band_names)
    ax.set_ylabel("相对功率 (%)")
    ax.set_xlabel("频段")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)
    duration_sec = eeg.shape[1] / fs
    ax.set_title(
        f"全时频段功率对比 | {meta.get('subject_id', '')} / {meta.get('paradigm', '')} "
        f"({duration_sec:.1f}s)",
        fontsize=11,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def process_file(clean_path: Path, out_dir: Path, *, window_sec: float) -> dict:
    eeg, fs, ch_names, meta = load_clean_mat(clean_path)
    epoch = find_best_epoch(eeg, fs, window_sec=window_sec)
    stem = clean_path.stem.replace("_clean", "")
    wave_out = out_dir / f"{stem}_best_epoch_waveform.png"
    band_out = out_dir / f"{stem}_full_bandpower_bars.png"
    band_summary_out = out_dir / f"{stem}_full_bandpower_summary.png"
    plot_waveform(eeg, fs, ch_names, epoch, meta, wave_out)
    plot_full_bandpower_bars(eeg, fs, ch_names, meta, band_out)
    plot_full_bandpower_summary(eeg, fs, ch_names, meta, band_summary_out)
    return {
        "clean_mat": str(clean_path),
        "waveform_png": str(wave_out),
        "bandpower_bars_png": str(band_out),
        "bandpower_summary_png": str(band_summary_out),
        "epoch": epoch,
        "meta": meta,
        "duration_sec": eeg.shape[1] / fs,
        "n_channels": eeg.shape[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    parser.add_argument("--window-sec", type=float, default=9.0)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "output" / "plots" / "review" / "run_20260709_092546",
    )
    args = parser.parse_args()

    summaries: list[dict] = []
    for name in args.files:
        clean_path = args.run_dir / name
        if not clean_path.exists():
            print(f"missing: {clean_path}")
            continue
        summary = process_file(clean_path, args.out_dir, window_sec=args.window_sec)
        summaries.append(summary)
        ep = summary["epoch"]
        print(f"OK {name}")
        print(
            f"  best epoch: {ep['start_sec']:.1f}-{ep['end_sec']:.1f}s "
            f"(max_p2p={ep['max_p2p_uv']:.1f} uV, bad_frac={ep['bad_fraction']:.1%})"
        )
        print(f"  waveform: {summary['waveform_png']}")
        print(f"  bandpower bars: {summary['bandpower_bars_png']}")
        print(f"  bandpower summary: {summary['bandpower_summary_png']}")

    summary_path = args.out_dir / "best_epoch_summary.json"
    summary_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary: {summary_path}")
    return 0 if summaries else 1


if __name__ == "__main__":
    raise SystemExit(main())
