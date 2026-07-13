#!/usr/bin/env python3
"""Reprocess tasks and re-upload all segment/feature attachments for selected result rows."""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import load_config
from canine_eeg.feishu_client import LarkCliError, list_records
from canine_eeg.output import make_run_id
from canine_eeg.result_fields import PROCESSING_RESULT_FIELD_IDS
from backfill_skipped import fetch_tasks_by_ids
from run_batch import make_skipped_row, process_one_task, write_result

AUDIO1_EMOTIONS = frozenset({"happy", "angry", "curious", "fear"})
_OLD_AUDIO1_SEG = re.compile(r"_音频1_segment\.mat")


def _segment_filenames(segs) -> list[str]:
    if not segs:
        return []
    if isinstance(segs, list):
        return [s.get("name", "") if isinstance(s, dict) else str(s) for s in segs]
    return [str(segs)]


def _audio1_needs_emotion_refill(segs) -> bool:
    """True when 音频1 row lacks four emotion-labeled segment attachments."""
    names = _segment_filenames(segs)
    if not names:
        return True
    found = {e for e in AUDIO1_EMOTIONS if any(e in n for n in names)}
    old_pattern = any(
        _OLD_AUDIO1_SEG.search(n) and not any(e in n for e in AUDIO1_EMOTIONS)
        for n in names
    )
    return len(names) < 4 or found != AUDIO1_EMOTIONS or old_pattern


def _cell_scalar(val):
    if isinstance(val, list):
        return val[0] if val else ""
    return val if val is not None else ""


def fetch_targets(cfg: dict, batch_id: str | None, *, emotion_only: bool) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    fid_task = PROCESSING_RESULT_FIELD_IDS["task_record_id"]
    names = ["批次ID", "实验对象", "实验范式", "备注", "分段文件", fid_task]
    targets: list[dict] = []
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
            batch = _cell_scalar(row[idx["批次ID"]])
            if batch_id and batch != batch_id:
                continue
            notes = _cell_scalar(row[idx["备注"]]) if "备注" in idx else ""
            para = _cell_scalar(row[idx["实验范式"]])
            subject = _cell_scalar(row[idx["实验对象"]])
            segs = row[idx["分段文件"]]
            names_list = _segment_filenames(segs)
            n_seg = len(names_list)
            task_id = _cell_scalar(row[idx[fid_task]])
            emo = bool(re.search(r"分段输出\d+个MAT\(按emotion\)|情绪event", notes or ""))
            if emotion_only:
                if para != "音频1" or not _audio1_needs_emotion_refill(segs):
                    continue
            elif not (emo or n_seg > 1):
                continue
            targets.append(
                {
                    "result_rid": rid,
                    "task_id": task_id,
                    "subject": subject,
                    "paradigm": para,
                    "batch_id": batch,
                    "emotion": emo,
                }
            )
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", default="run_20260705_040507")
    parser.add_argument(
        "--all-batches",
        action="store_true",
        help="with --emotion-only, refill incomplete 音频1 rows in any batch",
    )
    parser.add_argument("--emotion-only", action="store_true", help="only 音频1 rows with emotion grouping")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    batch_id = None if args.all_batches else args.batch_id
    targets = fetch_targets(cfg, batch_id, emotion_only=args.emotion_only)
    batch_label = "all" if batch_id is None else batch_id
    print(f"Targets: {len(targets)} (batch={batch_label}, emotion_only={args.emotion_only})")
    for t in targets:
        print(f"  {t['result_rid']} {t['subject']}/{t['paradigm']} task={t['task_id']}")

    if args.dry_run or not targets:
        return 0

    run_id = args.run_id or make_run_id()
    print(f"run_id={run_id}")
    tasks = {t["record_id"]: t for t in fetch_tasks_by_ids(cfg, [x["task_id"] for x in targets])}
    ok = err = 0
    for t in targets:
        task = tasks.get(t["task_id"])
        if not task:
            print(f"SKIP missing task {t['task_id']} for {t['result_rid']}")
            err += 1
            continue
        fname = (task["attachments"][0].get("name") or "raw") if task.get("attachments") else "raw"
        try:
            row = process_one_task(cfg, task, run_id)
            if row is None:
                print(f"SKIP null row {t['result_rid']}")
                err += 1
                continue
        except Exception as exc:
            row = make_skipped_row(task, fname, str(exc), run_id)
        write_result(cfg, row, existing_record_id=t["result_rid"])
        nseg = len(row.get("segment_paths") or [])
        nfeat = len(row.get("feature_paths") or [])
        print(f"OK {t['result_rid']} {t['paradigm']} segment_paths={nseg} feature_paths={nfeat}")
        ok += 1
        time.sleep(0.3)

    print(f"Done ok={ok} err={err} run_id={run_id}")
    return 1 if err else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
