#!/usr/bin/env python3
"""Re-process 跳过 rows with empty attachments and update existing result records."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import load_config
from canine_eeg.feishu_client import LarkCliError, list_records
from backfill_skipped import fetch_tasks_by_ids
from run_batch import make_skipped_row, process_one_task, write_result
from upload_result_attachments import _cell_scalar, _has_attachment


def fetch_skipped_empty(cfg: dict, run_id: str) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    fid_task = "任务记录ID"
    names = ["批次ID", "校正状态", "备注", "分段文件", fid_task, "实验对象", "实验范式"]
    rows: list[dict] = []
    page = None
    while True:
        kw = dict(
            base_token=cfg["results_base_token"],
            table_id=table_id,
            field_names=names,
            limit=200,
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload.get("data", {})
        idx = {names[i]: i for i in range(len(names))}
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            if _cell_scalar(row[idx["批次ID"]]) != run_id:
                continue
            if _cell_scalar(row[idx["校正状态"]]) != "跳过":
                continue
            if _has_attachment(row[idx["分段文件"]]):
                continue
            rows.append({
                "result_record_id": rid,
                "task_record_id": _cell_scalar(row[idx[fid_task]]),
                "subject": _cell_scalar(row[idx["实验对象"]]),
                "paradigm": _cell_scalar(row[idx["实验范式"]]),
                "notes": _cell_scalar(row[idx["备注"]]),
            })
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20260705_094649")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-hard-fail", action="store_true", default=True)
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    targets = fetch_skipped_empty(cfg, args.run_id)
    if args.skip_hard_fail:
        targets = [t for t in targets if not t["notes"].startswith("hard_fail")]
    print(f"targets={len(targets)} run_id={args.run_id}")
    if args.dry_run:
        for t in targets[:20]:
            print(f"  {t['result_record_id']} {t['subject']}/{t['paradigm']} task={t['task_record_id']}")
        if len(targets) > 20:
            print(f"  ... +{len(targets)-20} more")
        return 0

    tasks = {t["record_id"]: t for t in fetch_tasks_by_ids(cfg, [x["task_record_id"] for x in targets])}
    ok = err = 0
    for i, t in enumerate(targets):
        if args.limit and i >= args.limit:
            break
        task = tasks.get(t["task_record_id"])
        if not task:
            print(f"SKIP missing task {t['task_record_id']}")
            err += 1
            continue
        fname = (task["attachments"][0].get("name") or "raw") if task.get("attachments") else "raw"
        try:
            row = process_one_task(cfg, task, args.run_id)
            if row is None:
                err += 1
                continue
        except Exception as exc:
            row = make_skipped_row(task, fname, str(exc), args.run_id)
        write_result(cfg, row, existing_record_id=t["result_record_id"])
        status = row.get("correction_status")
        nseg = len(row.get("segment_paths") or [])
        print(f"OK {t['result_record_id']} status={status} seg={nseg}")
        ok += 1
        time.sleep(0.25)

    print(f"done ok={ok} err={err}")
    return 1 if err else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
