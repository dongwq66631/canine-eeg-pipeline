#!/usr/bin/env python3
"""Backfill 处理结果 rows for hard-skipped task records (append only)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import load_config
from canine_eeg.feishu_client import LarkCliError, list_records
from canine_eeg.output import make_run_id
from run_batch import (
    STATUS_ZH_TO_EN,
    _parse_task_row,
    already_processed_task_ids,
    make_skipped_row,
    process_one_task,
    write_result,
)

DEFAULT_SKIPPED_IDS = [
    "recvjtORwe1ofZ",
    "recvmjc9yXcqko",
    "recvmjeYX1LYAY",
    "recvnlSWvLg4mU",
    "recvnD7ONFRzmS",
    "recvnDbBxDtS6t",
    "recvnDcUof6lF4",
]


def fetch_tasks_by_ids(cfg: dict, task_ids: list[str]) -> list[dict]:
    want = set(task_ids)
    found: dict[str, dict] = {}
    page = None
    field_names = cfg.get("task_copy_fields") or list(cfg["task_fields"].values())
    while len(found) < len(want):
        kw = dict(
            base_token=cfg["task_base_token"], table_id=cfg["task_table_id"],
            field_names=field_names, limit=200,
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload.get("data", {})
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            if rid in want:
                task = _parse_task_row(rid, row, field_names)
                if task:
                    found[rid] = task
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return [found[i] for i in task_ids if i in found]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", default=DEFAULT_SKIPPED_IDS)
    parser.add_argument("--retry", action="store_true", help="retry processing (e.g. fixed EDF) before skip row")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    run_id = args.run_id or make_run_id()
    done = already_processed_task_ids(cfg)
    tasks = fetch_tasks_by_ids(cfg, args.ids)
    written = 0

    for task in tasks:
        if task["record_id"] in done:
            print(f"skip existing: {task['record_id']}")
            continue
        fname = task["attachments"][0].get("name", "raw")
        row = None
        if args.retry:
            try:
                row = process_one_task(cfg, task, run_id)
                if row and row.get("correction_status") != "skipped":
                    write_result(cfg, row)
                    written += 1
                    print(f"processed: {fname}")
                    continue
            except Exception as exc:
                row = make_skipped_row(task, fname, str(exc), run_id)
        if row is None:
            row = make_skipped_row(task, fname, "hard_fail: previously skipped in batch", run_id)
        write_result(cfg, row)
        written += 1
        print(f"backfill skipped: {fname} -> {row.get('notes', '')[:80]}")

    print(f"written: {written}, run_id={run_id}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
