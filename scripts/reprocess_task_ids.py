#!/usr/bin/env python3
"""Reprocess specific task record IDs and update existing Feishu result rows."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import ensure_dirs, load_config  # noqa: E402
from canine_eeg.output import make_run_id  # noqa: E402
from canine_eeg.pipelines.registry import match_pipeline, process_task_for_pipeline  # noqa: E402
from backfill_skipped import fetch_tasks_by_ids  # noqa: E402
from run_batch import (  # noqa: E402
    build_result_record_index,
    make_skipped_row,
    process_one_task,
    write_result,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--pipeline",
        default=None,
        help="device pipeline id (e.g. gtech_wired); auto-detect from 实验采集设备 when omitted",
    )
    args = parser.parse_args()

    os.chdir(ROOT)
    ensure_dirs()
    cfg = load_config()
    run_id = args.run_id or make_run_id()
    index = build_result_record_index(cfg)
    tasks = fetch_tasks_by_ids(cfg, args.ids)
    print(f"run_id={run_id} tasks={len(tasks)}")

    for task in tasks:
        fname = task["attachments"][0].get("name", "raw") if task.get("attachments") else "raw"
        rid = index.get(task["record_id"])
        pipeline_id = args.pipeline or match_pipeline(task.get("device") or "")
        try:
            if pipeline_id:
                row = process_task_for_pipeline(
                    pipeline_id, cfg, task, run_id,
                )
            else:
                row = process_one_task(cfg, task, run_id)
        except Exception as exc:
            row = make_skipped_row(task, fname, str(exc), run_id)
        write_result(cfg, row, existing_record_id=rid)
        nseg = len(row.get("segment_paths") or [])
        nfeat = len(row.get("feature_paths") or [])
        notes = (row.get("notes") or "")[:120].encode("ascii", "replace").decode("ascii")
        print(
            f"OK {task['record_id']} {row.get('paradigm')} "
            f"status={row.get('correction_status')} seg={nseg} feat={nfeat}"
        )
        print(f"   notes: {notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
