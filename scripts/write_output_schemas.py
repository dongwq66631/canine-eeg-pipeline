#!/usr/bin/env python3
"""Backfill 清洗/分段/特征数据结构 columns on 处理结果 from local MAT files."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import MAT_ROOT, load_config
from canine_eeg.feishu_client import LarkCliError, list_records, update_record
from canine_eeg.output import resolve_feature_path
from canine_eeg.result_fields import PROCESSING_RESULT_FIELD_IDS, to_result_row_by_id
from canine_eeg.schema_report import describe_output_triplet


def _cell_scalar(val):
    if isinstance(val, list):
        return val[0] if val else ""
    return val if val is not None else ""


def fetch_results(cfg: dict, run_id: str | None) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    names = ["任务记录ID", "实验对象", "实验范式", "批次ID"]
    rows: list[dict] = []
    page = None
    while True:
        kw = dict(
            base_token=cfg["results_base_token"], table_id=table_id,
            field_names=names, limit=200,
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload.get("data", {})
        idx = {names[i]: i for i in range(len(names))}
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            batch = _cell_scalar(row[idx["批次ID"]])
            if run_id and batch != run_id:
                continue
            rows.append({
                "result_record_id": rid,
                "task_record_id": _cell_scalar(row[idx["任务记录ID"]]),
                "subject_id": _cell_scalar(row[idx["实验对象"]]),
                "paradigm": _cell_scalar(row[idx["实验范式"]]),
                "run_id": batch,
            })
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return rows


def _safe_name(s: str) -> str:
    return (s or "unknown").replace("/", "_")


def _paths_for_row(run_dir: Path, subject: str, paradigm: str) -> tuple[Path, Path, Path]:
    base = f"{_safe_name(subject)}_{_safe_name(paradigm)}"
    clean_p = run_dir / f"{base}_clean.mat"
    seg_p = run_dir / f"{base}_segment.mat"
    feat_p = resolve_feature_path(seg_p)
    return clean_p, seg_p, feat_p


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None, help="only rows with this 批次ID")
    parser.add_argument("--latest", action="store_true", help="use newest output/mat run folder")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    run_id = args.run_id
    if args.latest and not run_id:
        runs = sorted(MAT_ROOT.glob("run_*"), key=lambda p: p.name, reverse=True)
        if not runs:
            print("No run_* folders under output/mat")
            return 1
        run_id = runs[0].name
        print(f"Using latest run: {run_id}")

    results = fetch_results(cfg, run_id)
    if not results:
        print("No matching result rows.")
        return 1

    run_dir = MAT_ROOT / (run_id or results[0]["run_id"])
    table_id = cfg["table_ids"]["processing_results"]
    updated = 0
    missing = 0

    for rec in results:
        clean_p, seg_p, feat_p = _paths_for_row(run_dir, rec["subject_id"], rec["paradigm"])
        schemas = describe_output_triplet(clean_p, seg_p, feat_p)
        if not any(schemas.values()):
            missing += 1
            continue
        row = {
            "task_record_id": rec["task_record_id"],
            **schemas,
        }
        fields = to_result_row_by_id(row)
        update_record(cfg["results_base_token"], table_id, rec["result_record_id"], fields)
        updated += 1
        if updated % 10 == 0:
            print(f"updated {updated}...")

    print(f"done: updated={updated}, missing_local_files={missing}, run_dir={run_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
