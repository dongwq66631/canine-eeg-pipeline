#!/usr/bin/env python3
"""Audit empty cells in 处理结果 table and cross-check local MAT files."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import MAT_ROOT, load_config
from canine_eeg.feishu_client import list_records
from canine_eeg.output import resolve_feature_path
from upload_result_attachments import _paths_for_row, _has_attachment, _cell_scalar

COLUMNS = [
    "分段文件", "清洗数据文件", "特征文件",
    "处理后平均幅值uV", "处理后幅值中位数uV", "Delta频段占比%",
    "清洗数据结构", "分段数据结构", "特征数据结构",
    "备注", "坏导列表", "校正状态", "批次ID",
]
META = ["实验对象", "实验范式", "任务记录ID"]


def _is_empty(val, col: str) -> bool:
    if val is None:
        return True
    if col in ("分段文件", "清洗数据文件", "特征文件"):
        return not _has_attachment(val)
    if isinstance(val, list):
        return len(val) == 0
    if isinstance(val, (int, float)):
        return False
    return str(val).strip() == ""


def fetch_all(cfg: dict) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    names = list(dict.fromkeys(META + COLUMNS))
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
            rec = {"record_id": rid}
            for n in names:
                rec[n] = row[idx[n]]
            rows.append(rec)
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return rows


def classify_empty(rec: dict, run_dir: Path | None) -> str:
    status = _cell_scalar(rec.get("校正状态"))
    notes = _cell_scalar(rec.get("备注"))
    paradigm = _cell_scalar(rec.get("实验范式"))
    subject = _cell_scalar(rec.get("实验对象"))
    batch = _cell_scalar(rec.get("批次ID"))

    if status == "跳过":
        if "unknown" in notes.lower() or "未知" in notes or "未注册" in notes:
            return "unknown_paradigm"
        if "duplicate" in notes.lower() or "重复" in notes:
            return "duplicate_cleaned"
        if "hard skip" in notes.lower() or "硬跳过" in notes:
            return "hard_skip"
        if "无附件" in notes or "no attachment" in notes.lower():
            return "skipped_no_attachment"
        if "处理失败" in notes or "failed" in notes.lower() or "error" in notes.lower():
            return "processing_failed"
        return "skipped_other"

    if run_dir and run_dir.is_dir():
        clean_p, seg_p, feat_paths = _paths_for_row(run_dir, subject, paradigm)
        local = {
            "clean": clean_p and clean_p.exists(),
            "segment": seg_p is not None,
            "feature": bool(feat_paths),
        }
        att_empty = (
            not _has_attachment(rec.get("分段文件"))
            or not _has_attachment(rec.get("清洗数据文件"))
            or not _has_attachment(rec.get("特征文件"))
        )
        if att_empty and any(local.values()):
            return "local_files_not_uploaded"
        if att_empty and not any(local.values()):
            if status in ("通过", "部分校正", "降级保留原信号"):
                return "processed_but_no_local_files"
            return "no_local_files"

    if not batch:
        return "missing_batch_id"

    stats_empty = any(
        _is_empty(rec.get(c), c)
        for c in ("处理后平均幅值uV", "处理后幅值中位数uV", "Delta频段占比%")
    )
    schema_empty = any(
        _is_empty(rec.get(c), c)
        for c in ("清洗数据结构", "分段数据结构", "特征数据结构")
    )
    if stats_empty and _has_attachment(rec.get("清洗数据文件")):
        return "stats_not_backfilled"
    if schema_empty and _has_attachment(rec.get("清洗数据文件")):
        return "schema_not_backfilled"

    if paradigm in ("", None):
        return "missing_paradigm"

    return "unknown"


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20260705_094649")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    rows = fetch_all(cfg)
    run_dir = MAT_ROOT / args.run_id if args.run_id else None

    counts: dict[str, dict[str, int]] = {c: {"empty": 0, "filled": 0} for c in COLUMNS}
    total = len(rows)
    problematic: list[dict] = []

    for rec in rows:
        empty_cols = [c for c in COLUMNS if _is_empty(rec.get(c), c)]
        for c in COLUMNS:
            if _is_empty(rec.get(c), c):
                counts[c]["empty"] += 1
            else:
                counts[c]["filled"] += 1
        if empty_cols:
            reason = classify_empty(rec, run_dir)
            clean_p, seg_p, feat_paths = (None, None, [])
            if run_dir and run_dir.is_dir():
                clean_p, seg_p, feat_paths = _paths_for_row(
                    run_dir,
                    _cell_scalar(rec.get("实验对象")),
                    _cell_scalar(rec.get("实验范式")),
                )
            problematic.append({
                "record_id": rec["record_id"],
                "实验对象": _cell_scalar(rec.get("实验对象")),
                "实验范式": _cell_scalar(rec.get("实验范式")),
                "批次ID": _cell_scalar(rec.get("批次ID")),
                "校正状态": _cell_scalar(rec.get("校正状态")),
                "备注": _cell_scalar(rec.get("备注")),
                "empty_columns": empty_cols,
                "reason": reason,
                "local_clean": bool(clean_p and clean_p.exists()) if clean_p else False,
                "local_segment": seg_p is not None,
                "local_feature": bool(feat_paths),
            })

    report = {
        "total_records": total,
        "run_id_checked": args.run_id,
        "column_counts": counts,
        "problematic_rows": problematic,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"TOTAL={total}")
    print("\n=== 列空/满统计 ===")
    for c in COLUMNS:
        e, f = counts[c]["empty"], counts[c]["filled"]
        print(f"  {c}: 空={e} 满={f} ({100*e/total:.1f}%空)" if total else f"  {c}: 空={e} 满={f}")

    print(f"\n=== 有空列的行 ({len(problematic)}) ===")
    for p in problematic:
        print(json.dumps(p, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
