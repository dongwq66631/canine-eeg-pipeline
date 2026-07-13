#!/usr/bin/env python3
"""
gtech wired research (Smarting HDF5) batch runner.

Loads HDF5 → rename channels → save *_loaded.mat → preprocess → *_clean.mat → segments/features.
Output filenames are ASCII-only and derived from the raw attachment stem.

Usage:
  python scripts/run_gtech_batch.py --limit 20
  python scripts/run_gtech_batch.py --refill-all --ids recvoc5RYsL3jp
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import BASELINE_PATH, ensure_dirs, load_config  # noqa: E402
from canine_eeg.feishu_client import LarkCliError  # noqa: E402
from canine_eeg.output import make_run_id, validate_batch_statistics  # noqa: E402
from canine_eeg.pipelines.registry import match_pipeline  # noqa: E402
from canine_eeg.pipelines.gtech_wired import PIPELINE_VERSION, process_gtech_task  # noqa: E402
from backfill_skipped import fetch_tasks_by_ids  # noqa: E402
from run_batch import (  # noqa: E402
    already_processed_task_ids,
    build_result_record_index,
    fetch_all_tasks,
    fetch_pending_tasks,
    make_skipped_row,
    write_result,
)


def is_gtech_device(device_label: str) -> bool:
    return match_pipeline(device_label) == "gtech_wired"


def filter_gtech_tasks(tasks: list[dict]) -> list[dict]:
    return [t for t in tasks if is_gtech_device(t.get("device") or "")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--all", action="store_true", help="process all pending gtech tasks")
    parser.add_argument("--refill-all", action="store_true", help="update existing result rows in place")
    parser.add_argument("--ids", nargs="+", help="specific task record IDs")
    parser.add_argument("--allow-synthetic-events", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    ensure_dirs()
    cfg = load_config()
    run_id = make_run_id()
    result_index = build_result_record_index(cfg) if args.refill_all else {}

    if args.ids:
        tasks = filter_gtech_tasks(fetch_tasks_by_ids(cfg, args.ids))
        print(f"Mode: explicit IDs ({len(tasks)} gtech tasks)")
    elif args.refill_all:
        tasks = filter_gtech_tasks(fetch_all_tasks(cfg, max(args.limit, 5000)))
        print(f"Mode: refill-all gtech ({len(tasks)} tasks, {len(result_index)} result rows)")
    else:
        done_ids = already_processed_task_ids(cfg)
        candidates = [
            t for t in fetch_pending_tasks(cfg, args.limit)
            if t["record_id"] not in done_ids and is_gtech_device(t.get("device") or "")
        ]
        tasks = candidates if args.all else candidates
        print(f"Mode: pending gtech ({len(tasks)} tasks)")

    batch_records: list[dict] = []
    skipped_hard: list[tuple[str, str]] = []

    for task in tasks:
        fname = (task["attachments"][0].get("name") or "raw") if task.get("attachments") else "raw"
        try:
            row = process_gtech_task(
                cfg, task, run_id, allow_synthetic_events=args.allow_synthetic_events,
            )
        except Exception as exc:
            row = make_skipped_row(task, fname, str(exc), run_id)
            row["pipeline_version"] = PIPELINE_VERSION
            skipped_hard.append((task["record_id"], str(exc)))
        if row is None:
            continue
        if row.get("correction_status") == "skipped":
            skipped_hard.append((row["task_record_id"], row.get("notes", "")))
        existing_rid = result_index.get(task["record_id"]) if args.refill_all or args.ids else None
        write_result(cfg, row, existing_record_id=existing_rid)
        batch_records.append(row)
        print(
            f"  {task['record_id']} clean={Path(row.get('clean_path', '')).name} "
            f"loaded={Path(row.get('loaded_path', '')).name}",
            flush=True,
        )

    baseline = None
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    batch_report = validate_batch_statistics(batch_records, baseline)

    print("\n=== GTECH BATCH SUMMARY ===")
    print(f"pipeline: {PIPELINE_VERSION}")
    print(f"run_id: {run_id}")
    print(f"processed: {len(batch_records)}")
    print(f"batch_anomaly: {batch_report.get('is_anomalous_batch')}")
    print(f"hard_skipped: {len(skipped_hard)}")
    for name, reason in skipped_hard:
        print(f"  - {name}: {reason}")

    if batch_report.get("is_anomalous_batch"):
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
