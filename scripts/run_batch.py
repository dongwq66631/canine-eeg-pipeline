#!/usr/bin/env python3
"""
V13 batch runner: read experiment records (原始数据连接), process, append to processing_results.

Usage:
  python scripts/run_batch.py --limit 10
  python scripts/run_batch.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import BASELINE_PATH, DOWNLOAD_ROOT, MAT_ROOT, ensure_dirs, load_config
from canine_eeg.feishu_client import LarkCliError, create_record, download_attachment, list_records
from canine_eeg.load import load_eeg_file
from canine_eeg.output import (
    DEFAULT_PARADIGMS,
    cross_trial_artifact_consistency_check,
    extract_features,
    make_run_id,
    route_by_paradigm,
    save_segment_mat,
    segment_sliding_window,
    validate_batch_statistics,
)
from canine_eeg.process import process_eeg

PIPELINE_VERSION = "V13.0"


def _field_value(row_fields: list, idx: int):
    if idx >= len(row_fields):
        return None
    return row_fields[idx]


def _load_field_index(field_list_payload: dict, names: list[str]) -> dict[str, int]:
    # record-list returns rows as value arrays; we map by field order from --field-id list
    return {name: i for i, name in enumerate(names)}


def fetch_pending_tasks(cfg: dict, limit: int) -> list[dict]:
    tf = cfg["task_fields"]
    field_names = [tf["raw_file"], tf["paradigm"], tf["subject"], tf["device"], tf["date"]]
    payload = list_records(cfg["base_token"], cfg["task_table_id"], field_names=field_names, limit=limit)
    data = payload.get("data", {})
    record_ids = data.get("record_id_list") or []
    rows = data.get("data") or []
    tasks = []
    for rid, row in zip(record_ids, rows):
        attachments = _field_value(row, 0) or []
        if not attachments:
            continue
        paradigm = _field_value(row, 1) or []
        subject = _field_value(row, 2) or ""
        device = _field_value(row, 3) or ""
        tasks.append({
            "record_id": rid,
            "attachments": attachments,
            "paradigm": paradigm if isinstance(paradigm, list) else [paradigm],
            "subject": subject,
            "device": device,
        })
    return tasks


def already_processed_task_ids(cfg: dict) -> set[str]:
    result_table = cfg.get("table_ids", {}).get("processing_results")
    if not result_table:
        return set()
    try:
        payload = list_records(
            cfg["base_token"], result_table,
            field_names=["task_record_id"], limit=500,
        )
    except LarkCliError:
        return set()
    rows = payload.get("data", {}).get("data") or []
    return {str(r[0]) for r in rows if r and r[0]}


def process_one_task(cfg: dict, task: dict, run_id: str) -> dict | None:
    att = task["attachments"][0]
    file_token = att.get("file_token")
    fname = att.get("name", "raw")
    dl_dir = DOWNLOAD_ROOT / task["record_id"]
    local_path = download_attachment(
        cfg["base_token"], cfg["task_table_id"], task["record_id"], file_token, dl_dir,
    )

    eeg_data = load_eeg_file(local_path)
    if eeg_data is None:
        return {
            "task_record_id": task["record_id"],
            "raw_file": fname,
            "correction_status": "skipped",
            "notes": "hard_fail: unsupported or empty EEG",
        }

    result = process_eeg(eeg_data)
    paradigm_cfg = route_by_paradigm(task["paradigm"], DEFAULT_PARADIGMS)
    segmented = segment_sliding_window(
        result["eeg_clean"], eeg_data.fs, win_sec=paradigm_cfg.get("window_sec", 2.0),
    )

    subject = task["subject"] or "unknown"
    paradigm = task["paradigm"][0] if task["paradigm"] else "unknown"
    mat_name = f"{subject}_{paradigm}_segment.mat".replace("/", "_")
    mat_path = MAT_ROOT / run_id / mat_name
    meta = {
        "fs": eeg_data.fs,
        "channel_names": eeg_data.channel_names,
        "montage_id": task.get("device") or "unknown",
        "bad_channels": result["bad_channels"],
        "correction": result["correction"],
        "qc": {"qc_score": result["qc_score"], "motion_ratio": result["motion_ratio"]},
        "paradigm": paradigm,
        "subject_id": subject,
    }
    save_segment_mat(mat_path, segmented, meta)

    review = cross_trial_artifact_consistency_check(
        [[(0.0, 1.0)] for _ in range(max(1, segmented.shape[1]))],
        [paradigm] * max(1, segmented.shape[1]),
    )

    return {
        "task_record_id": task["record_id"],
        "raw_file": fname,
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "processed_at": None,  # filled by Feishu datetime on create if needed
        "correction_status": result["correction"]["correction_status"],
        "qc_score": result["qc_score"],
        "paradigm": paradigm,
        "subject_id": subject,
        "montage_id": task.get("device") or "",
        "bad_channels": json.dumps(result["bad_channels"], ensure_ascii=False),
        "segment_file": str(mat_path),
        "feature_file": "",
        "review_recommended": json.dumps(review, ensure_ascii=False),
        "notes": "",
        "bad_channels_list": result["bad_channels"],
    }


def write_result(cfg: dict, row: dict) -> None:
    table_id = cfg.get("table_ids", {}).get("processing_results")
    if not table_id:
        raise LarkCliError("processing_results table_id missing; run setup_feishu_tables.py")
    fields = {k: v for k, v in row.items() if k not in ("bad_channels_list",) and v is not None}
    create_record(cfg["base_token"], table_id, fields)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()
    run_id = make_run_id()
    limit = 500 if args.all else args.limit

    done_ids = already_processed_task_ids(cfg)
    tasks = [t for t in fetch_pending_tasks(cfg, limit) if t["record_id"] not in done_ids]

    batch_records: list[dict] = []
    skipped_hard: list[tuple[str, str]] = []

    for task in tasks:
        try:
            row = process_one_task(cfg, task, run_id)
        except Exception as exc:
            skipped_hard.append((task["record_id"], str(exc)))
            continue
        if row is None:
            continue
        if row.get("correction_status") == "skipped":
            skipped_hard.append((row["task_record_id"], row.get("notes", "")))
            continue
        write_result(cfg, row)
        batch_records.append(row)

    baseline = None
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    batch_report = validate_batch_statistics(batch_records, baseline)
    review_count = sum(len(json.loads(r.get("review_recommended", "[]"))) for r in batch_records)

    print("\n=== BATCH SUMMARY ===")
    print(f"processed: {len(batch_records)}")
    status_dist = {}
    for r in batch_records:
        s = r.get("correction_status", "unknown")
        status_dist[s] = status_dist.get(s, 0) + 1
    print(f"correction_status: {status_dist}")
    print(f"batch_anomaly: {batch_report.get('is_anomalous_batch')}")
    if batch_report.get("anomalies"):
        print(f"anomalies: {batch_report['anomalies']}")
    print(f"review_items: {review_count}")
    print(f"hard_skipped: {len(skipped_hard)}")
    for name, reason in skipped_hard:
        print(f"  - {name}: {reason}")

    if not baseline and batch_records:
        baseline_out = {
            "status_ratio": batch_report["summary"].get("status_ratio", {}),
            "created_from_run": run_id,
        }
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(json.dumps(baseline_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"historical_baseline written: {BASELINE_PATH}")

    if batch_report.get("is_anomalous_batch"):
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
