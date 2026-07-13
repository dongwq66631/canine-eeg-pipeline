#!/usr/bin/env python3
"""Align Feishu task sessions to Beika ECG windows and run ecg_pipeline."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import DOWNLOAD_ROOT, ensure_dirs, load_config  # noqa: E402
from canine_eeg.ecg_pipeline import (  # noqa: E402
    ECGPipelineConfig,
    iter_beika_valid_segments,
    merge_short_gaps_in_segment,
    process_ecg_segment,
    save_ecg_result,
)
from canine_eeg.feishu_client import download_attachment, list_records  # noqa: E402

BEIKA_REC_START = datetime(2026, 6, 26, 11, 11, 6)
FILENAME_TS = re.compile(r"(\d{4}\.\d{2}\.\d{2}_\d{2}\.\d{2}\.\d{2})")


def parse_filename_time(name: str) -> datetime | None:
    m = FILENAME_TS.search(name)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y.%m.%d_%H.%M.%S")


def normalize_date(text: str) -> str:
    return text.strip().replace("/", "-")[:10]


def fetch_tasks_for_date(cfg: dict, date_str: str, *, view_id: str | None) -> list[dict]:
    field_names = ["日期", "实验范式", "实验对象", "实验采集设备", "原始数据连接"]
    tasks: list[dict] = []
    page = None
    while True:
        cmd_kwargs = dict(
            base_token=cfg["task_base_token"],
            table_id=cfg["task_table_id"],
            field_names=field_names,
            limit=200,
        )
        if page:
            cmd_kwargs["page_token"] = page
        payload = list_records(**cmd_kwargs)
        data = payload.get("data", {})
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            row_map = {name: row[i] if i < len(row) else None for i, name in enumerate(field_names)}
            if normalize_date(str(row_map.get("日期") or "")) != date_str:
                continue
            attachments = row_map.get("原始数据连接") or []
            if not isinstance(attachments, list):
                attachments = [attachments]
            if not attachments:
                continue
            tasks.append(
                {
                    "record_id": rid,
                    "date": row_map.get("日期"),
                    "paradigm": row_map.get("实验范式"),
                    "subject": row_map.get("实验对象"),
                    "device": row_map.get("实验采集设备"),
                    "attachments": attachments,
                }
            )
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    if view_id:
        # View filter is best handled by record-search; keep date filter as safety net.
        pass
    return tasks


def beika_tail_end(csv_path: Path, rec_start: datetime) -> tuple[int, datetime]:
    with csv_path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 4096))
        tail = f.read().decode("utf-8", errors="ignore")
    last = [ln for ln in tail.splitlines() if ln.strip()][-1].split(",")
    end_idx = int(float(last[0]))
    return end_idx, rec_start + timedelta(seconds=end_idx / 1000.0)


def session_windows(tasks: list[dict], *, default_dur_sec: float, pad_sec: float) -> list[dict]:
    windows: list[dict] = []
    for task in tasks:
        for att in task["attachments"]:
            name = att.get("name", "")
            start = parse_filename_time(name)
            if start is None:
                continue
            end = start + timedelta(seconds=default_dur_sec)
            win = {
                "task_record_id": task["record_id"],
                "subject": task.get("subject"),
                "paradigm": task.get("paradigm"),
                "raw_file": name,
                "session_start": start.isoformat(),
                "session_end": end.isoformat(),
                "pad_sec": pad_sec,
                "beika_start_idx": int((start - BEIKA_REC_START).total_seconds() * 1000),
                "beika_end_idx": int((end - BEIKA_REC_START).total_seconds() * 1000),
            }
            windows.append(win)
    return windows


def segment_overlaps(start_idx: int, n_samples: int, windows: list[dict], pad_sec: float, native_fs: float) -> list[dict]:
    seg_start_sec = start_idx / native_fs
    seg_end_sec = (start_idx + n_samples) / native_fs
    hits: list[dict] = []
    for win in windows:
        w0 = (datetime.fromisoformat(win["session_start"]) - BEIKA_REC_START).total_seconds() - pad_sec
        w1 = (datetime.fromisoformat(win["session_end"]) - BEIKA_REC_START).total_seconds() + pad_sec
        if seg_end_sec >= w0 and seg_start_sec <= w1:
            hits.append(win)
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Beika ECG pipeline for a Feishu task date")
    parser.add_argument("--date", required=True, help="Task date, e.g. 2026-07-07")
    parser.add_argument("--beika-csv", type=Path, default=Path(r"D:\BaiduNetdiskDownload\beika_decoded.csv"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "ecg")
    parser.add_argument("--default-session-sec", type=float, default=900.0, help="Fallback EEG duration")
    parser.add_argument("--pad-sec", type=float, default=120.0, help="Pad before/after each session")
    parser.add_argument("--download", action="store_true", help="Download task attachments locally")
    args = parser.parse_args()

    date_str = normalize_date(args.date)
    cfg = load_config()
    ensure_dirs()
    tasks = fetch_tasks_for_date(cfg, date_str, view_id=None)
    if not tasks:
        print(f"No task rows with attachments for {date_str}", file=sys.stderr)
        return 1

    if not args.beika_csv.exists():
        print(f"Beika CSV not found: {args.beika_csv}", file=sys.stderr)
        return 1

    end_idx, beika_end_time = beika_tail_end(args.beika_csv, BEIKA_REC_START)
    windows = session_windows(tasks, default_dur_sec=args.default_session_sec, pad_sec=args.pad_sec)

    out_dir = args.output_dir / date_str.replace("-", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "date": date_str,
        "beika_csv": str(args.beika_csv),
        "beika_rec_start": BEIKA_REC_START.isoformat(),
        "beika_end_idx": end_idx,
        "beika_end_time": beika_end_time.isoformat(),
        "tasks": tasks,
        "windows": windows,
        "processed_segments": [],
        "skipped_reasons": [],
    }

    uncovered = [w for w in windows if w["beika_start_idx"] > end_idx]
    if uncovered:
        for w in uncovered:
            manifest["skipped_reasons"].append(
                {
                    "raw_file": w["raw_file"],
                    "reason": "beika_csv_ends_before_session",
                    "session_start": w["session_start"],
                    "need_beika_idx": w["beika_start_idx"],
                    "beika_end_idx": end_idx,
                }
            )
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Beika CSV ends at {beika_end_time.isoformat()} (idx={end_idx}).")
        print(f"{len(uncovered)} session(s) on {date_str} are not covered yet.")
        print(f"Wrote alignment manifest -> {manifest_path}")
        return 2

    if args.download:
        for task in tasks:
            dest = DOWNLOAD_ROOT / task["record_id"]
            for att in task["attachments"]:
                download_attachment(
                    cfg["task_base_token"],
                    cfg["task_table_id"],
                    task["record_id"],
                    att["file_token"],
                    dest,
                )

    ecg_cfg = ECGPipelineConfig(rec_start=BEIKA_REC_START)
    t0 = time.time()
    seg_i = 0
    for start_idx, ch1, ch2, valid in iter_beika_valid_segments(args.beika_csv, cfg=ecg_cfg):
        hits = segment_overlaps(start_idx, len(ch1), windows, args.pad_sec, ecg_cfg.native_fs)
        if not hits:
            continue
        ch1, ch2, valid = merge_short_gaps_in_segment(
            ch1, ch2, valid, max_gap_samples=int(ecg_cfg.native_fs * 0.05)
        )
        result = process_ecg_segment(ch1, ch2, valid, cfg=ecg_cfg, segment_start_idx=start_idx)
        if result is None:
            manifest["skipped_reasons"].append({"start_idx": start_idx, "reason": "qc_or_too_short"})
            continue
        stem = f"seg_{seg_i:04d}_idx{start_idx}"
        save_ecg_result(result, out_dir / f"{stem}.ecg.mat")
        manifest["processed_segments"].append(
            {
                "segment_id": seg_i,
                "start_idx": start_idx,
                "mat_file": f"{stem}.ecg.mat",
                "matched_sessions": [h["raw_file"] for h in hits],
                "qc_grade": result.qc.grade,
                "qc_score": result.qc.qi_score,
                "mean_hr_bpm": float(result.hr_bpm.mean()) if len(result.hr_bpm) else None,
            }
        )
        seg_i += 1

    manifest["elapsed_sec"] = time.time() - t0
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done: {len(manifest['processed_segments'])} ECG segments -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
