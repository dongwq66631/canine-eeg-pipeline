#!/usr/bin/env python3
"""Re-run V13 §15.1 / §6.7 validation on existing 处理结果 records (no reprocessing)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import BASELINE_PATH, load_config
from canine_eeg.feishu_client import LarkCliError, list_records
from canine_eeg.output import normalize_bad_channels, validate_batch_statistics
from run_batch import STATUS_ZH_TO_EN

RESULT_FIELD_NAMES = [
    "task_record_id",
    "raw_file",
    "run_id",
    "correction_status",
    "qc_score",
    "paradigm",
    "subject_id",
    "montage_id",
    "bad_channels",
    "review_recommended",
    "notes",
]


def _field_index(payload: dict, names: list[str]) -> dict[str, int]:
    ids = payload.get("data", {}).get("field_id_list") or []
    return {names[i]: i for i in range(min(len(names), len(ids)))}


def _cell_scalar(val):
    if isinstance(val, list):
        return val[0] if val else ""
    return val if val is not None else ""


def fetch_result_rows(cfg: dict, run_id: str | None, limit: int = 2000) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    names = [
        "任务记录ID", "原始文件名", "批次ID", "校正状态", "质量评分",
        "实验范式", "实验对象", "采集设备", "坏导列表", "建议复核", "备注",
    ]
    rows: list[dict] = []
    page = None
    while len(rows) < limit:
        kw = dict(
            base_token=cfg["results_base_token"], table_id=table_id,
            field_names=names, limit=min(200, limit - len(rows)),
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload.get("data", {})
        idx = _field_index(payload, names)
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            row_run = _cell_scalar(row[idx["批次ID"]] if idx.get("批次ID") is not None else "")
            if run_id and row_run != run_id:
                continue
            status_zh = _cell_scalar(row[idx["校正状态"]] if idx.get("校正状态") is not None else "")
            bad_raw = _cell_scalar(row[idx["坏导列表"]] if idx.get("坏导列表") is not None else "")
            bad_list = []
            if isinstance(bad_raw, str) and bad_raw.strip():
                try:
                    bad_list = json.loads(bad_raw)
                except json.JSONDecodeError:
                    bad_list = []
            rows.append({
                "task_record_id": _cell_scalar(row[idx["任务记录ID"]] if idx.get("任务记录ID") is not None else rid),
                "raw_file": _cell_scalar(row[idx["原始文件名"]] if idx.get("原始文件名") is not None else ""),
                "run_id": row_run,
                "correction_status": STATUS_ZH_TO_EN.get(status_zh, status_zh),
                "qc_score": row[idx["质量评分"]] if idx.get("质量评分") is not None else None,
                "paradigm": row[idx["实验范式"]] if idx.get("实验范式") is not None else "",
                "subject_id": row[idx["实验对象"]] if idx.get("实验对象") is not None else "",
                "montage_id": row[idx["采集设备"]] if idx.get("采集设备") is not None else "",
                "bad_channels": bad_raw if isinstance(bad_raw, str) else json.dumps(bad_raw, ensure_ascii=False),
                "bad_channels_list": bad_list if isinstance(bad_list, list) else [],
                "review_recommended": row[idx["建议复核"]] if idx.get("建议复核") is not None else "[]",
                "notes": row[idx["备注"]] if idx.get("备注") is not None else "",
            })
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20260705_015209", help="filter by 批次ID")
    parser.add_argument("--all-runs", action="store_true", help="validate all result rows")
    parser.add_argument("--write-baseline", action="store_true", help="overwrite historical_baseline.json")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    run_id = None if args.all_runs else args.run_id
    records = fetch_result_rows(cfg, run_id)
    if not records:
        print("No matching result records found.")
        return 1

    baseline = None
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    report = validate_batch_statistics(records, baseline)
    review_count = 0
    for r in records:
        raw = r.get("review_recommended", "[]")
        try:
            review_count += len(json.loads(raw) if isinstance(raw, str) else raw)
        except json.JSONDecodeError:
            pass

    print("=== REVALIDATION ===")
    print(f"records: {len(records)}")
    print(f"status_ratio: {report['summary'].get('status_ratio')}")
    print(f"skipped_count: {report['summary'].get('skipped_count', 0)}")
    print(f"batch_anomaly: {report.get('is_anomalous_batch')}")
    anomalies = report.get("anomalies") or []
    print(f"anomaly_count: {len(anomalies)}")
    for a in anomalies[:20]:
        print(f"  - {a}")
    if len(anomalies) > 20:
        print(f"  ... and {len(anomalies) - 20} more")
    print(f"review_items: {review_count}")

    if args.write_baseline:
        out = {
            "status_ratio": report["summary"].get("status_ratio", {}),
            "created_from_run": baseline.get("created_from_run", args.run_id) if baseline else args.run_id,
            "updated_from_run": args.run_id or "all_runs",
        }
        BASELINE_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"baseline updated: {BASELINE_PATH}")

    return 2 if report.get("is_anomalous_batch") else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
