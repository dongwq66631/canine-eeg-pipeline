#!/usr/bin/env python3
"""Run Beika ECG CSV through the full ECG pipeline (chunked streaming)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.ecg_pipeline import (  # noqa: E402
    ECGPipelineConfig,
    iter_beika_valid_segments,
    merge_short_gaps_in_segment,
    process_ecg_segment,
    save_ecg_result,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Process Beika decoded ECG CSV")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(r"D:\BaiduNetdiskDownload\beika_decoded.csv"),
        help="Path to beika_decoded.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "ecg" / "beika_decoded",
        help="Output directory for MAT/JSON per segment",
    )
    parser.add_argument("--max-segments", type=int, default=0, help="Limit segments (0=all)")
    parser.add_argument("--min-segment-sec", type=float, default=30.0)
    parser.add_argument("--chunk-rows", type=int, default=2_000_000)
    parser.add_argument("--max-segment-sec", type=float, default=600.0, help="Split long valid runs (0=disable)")
    parser.add_argument("--target-fs", type=float, default=500.0)
    parser.add_argument("--rec-start", type=str, default="2026-06-26T11:11:06")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 1

    cfg = ECGPipelineConfig(
        native_fs=1000.0,
        target_fs=args.target_fs,
        rec_start=datetime.fromisoformat(args.rec_start),
        min_valid_segment_sec=args.min_segment_sec,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    t0 = time.time()
    n_ok = 0
    n_skip = 0

    print(f"Input: {args.input}")
    print(f"Output: {args.output_dir}")
    print(f"Min segment: {args.min_segment_sec}s, target fs: {args.target_fs} Hz")

    for seg_i, (start_idx, ch1, ch2, valid) in enumerate(
        iter_beika_valid_segments(
            args.input,
            chunk_rows=args.chunk_rows,
            cfg=cfg,
            max_segment_sec=args.max_segment_sec,
        )
    ):
        if args.max_segments and seg_i >= args.max_segments:
            break

        ch1, ch2, valid = merge_short_gaps_in_segment(
            ch1, ch2, valid, max_gap_samples=int(cfg.native_fs * 0.05)
        )

        result = process_ecg_segment(
            ch1, ch2, valid, cfg=cfg, segment_start_idx=start_idx
        )
        if result is None:
            n_skip += 1
            print(f"  seg {seg_i:04d} start={start_idx} SKIP (QC or too short)")
            continue

        stem = f"seg_{seg_i:04d}_idx{start_idx}"
        out_mat = args.output_dir / f"{stem}.ecg.mat"
        save_ecg_result(result, out_mat)
        n_ok += 1

        entry = {
            "segment_id": seg_i,
            "start_idx": start_idx,
            "mat_file": out_mat.name,
            "qc_grade": result.qc.grade,
            "qc_score": result.qc.qi_score,
            "n_peaks": result.qc.n_peaks,
            "mean_hr_bpm": float(result.hr_bpm.mean()) if len(result.hr_bpm) else None,
            "lead": result.qc.lead_used,
            "duration_sec": result.metadata.get("duration_sec"),
        }
        manifest.append(entry)
        print(
            f"  seg {seg_i:04d} start={start_idx} "
            f"dur={entry['duration_sec']:.1f}s HR={entry['mean_hr_bpm']:.1f} "
            f"QI={result.qc.qi_score:.0f} ({result.qc.grade}) lead={result.qc.lead_used}"
        )

    summary = {
        "input": str(args.input),
        "processed_segments": n_ok,
        "skipped_segments": n_skip,
        "elapsed_sec": time.time() - t0,
        "segments": manifest,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone: {n_ok} segments saved, {n_skip} skipped -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
