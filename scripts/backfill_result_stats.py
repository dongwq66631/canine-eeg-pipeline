#!/usr/bin/env python3
"""Backfill processed_mean/median/delta stats from local clean.mat files."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import MAT_ROOT, load_config
from canine_eeg.feishu_client import LarkCliError, list_records, update_record
from canine_eeg.process import compute_processed_stats
from canine_eeg.result_fields import PROCESSING_RESULT_FIELD_IDS, to_result_row_by_id
from upload_result_attachments import _cell_scalar, _paths_for_row


def fetch_rows(cfg: dict, run_id: str) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    names = [
        "批次ID", "实验对象", "实验范式",
        "处理后平均幅值uV", "处理后幅值中位数uV", "Delta频段占比%",
        "任务记录ID",
    ]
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
            stats_empty = any(
                row[idx[c]] is None or row[idx[c]] == ""
                for c in ("处理后平均幅值uV", "处理后幅值中位数uV", "Delta频段占比%")
            )
            if not stats_empty:
                continue
            rows.append({
                "result_record_id": rid,
                "subject_id": _cell_scalar(row[idx["实验对象"]]),
                "paradigm": _cell_scalar(row[idx["实验范式"]]),
                "task_record_id": _cell_scalar(row[idx["任务记录ID"]]),
            })
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20260705_094649")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    run_dir = MAT_ROOT / args.run_id
    rows = fetch_rows(cfg, args.run_id)
    table_id = cfg["table_ids"]["processing_results"]
    updated = skipped = 0

    for rec in rows:
        clean_p, _, _ = _paths_for_row(run_dir, rec["subject_id"], rec["paradigm"])
        if not clean_p or not clean_p.exists():
            skipped += 1
            print(f"skip {rec['result_record_id']}: no clean.mat")
            continue
        mat = sio.loadmat(str(clean_p), squeeze_me=True, struct_as_record=False)
        eeg = mat.get("clean_data")
        fs = float(mat.get("fs", 250))
        if eeg is None:
            skipped += 1
            print(f"skip {rec['result_record_id']}: clean_data missing in mat")
            continue
        stats = compute_processed_stats(eeg, fs)
        row = {"task_record_id": rec["task_record_id"], **stats}
        fields = to_result_row_by_id(row)
        if args.dry_run:
            print(f"would update {rec['result_record_id']}: {stats}")
            updated += 1
            continue
        update_record(cfg["results_base_token"], table_id, rec["result_record_id"], fields)
        updated += 1
        print(f"OK {rec['result_record_id']} mean={stats['processed_mean_abs_uv']}")

    print(f"done: updated={updated}, skipped={skipped}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
