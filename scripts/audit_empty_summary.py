#!/usr/bin/env python3
"""Read-only summary of empty cells + raw-file keyed local file match."""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import MAT_ROOT, load_config
from canine_eeg.feishu_client import list_records


def _cell_scalar(val):
    if isinstance(val, list):
        return val[0] if val else ""
    return val if val is not None else ""


def _has_attachment(val) -> bool:
    if val is None:
        return False
    if isinstance(val, list):
        return len(val) > 0
    return bool(val)


def fetch_all(cfg: dict) -> list[dict]:
    names = [
        "批次ID", "校正状态", "实验对象", "实验范式", "原始文件名", "任务记录ID",
        "分段文件", "清洗数据文件", "特征文件", "备注",
        "处理后平均幅值uV", "处理后幅值中位数uV", "Delta频段占比%",
        "清洗数据结构", "分段数据结构", "特征数据结构", "坏导列表",
    ]
    rows: list[dict] = []
    page = None
    while True:
        kw = dict(
            base_token=cfg["results_base_token"],
            table_id=cfg["table_ids"]["processing_results"],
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


def _safe(s: str) -> str:
    return (s or "unknown").replace("/", "_")


def main() -> int:
    os.chdir(ROOT)
    cfg = load_config()
    rows = fetch_all(cfg)
    run_id = "run_20260705_094649"
    run_dir = MAT_ROOT / run_id

    cols_att = ["分段文件", "清洗数据文件", "特征文件"]
    cols_stats = ["处理后平均幅值uV", "处理后幅值中位数uV", "Delta频段占比%"]
    cols_schema = ["清洗数据结构", "分段数据结构", "特征数据结构"]

    def is_empty(rec, col):
        v = rec.get(col)
        if col in cols_att:
            return not _has_attachment(v)
        if v is None:
            return True
        if isinstance(v, (int, float)):
            return False
        return str(v).strip() == ""

    counts = {}
    for group_name, group_cols in [
        ("attachment", cols_att),
        ("stats", cols_stats),
        ("schema", cols_schema),
        ("meta", ["备注", "坏导列表", "校正状态", "批次ID"]),
    ]:
        counts[group_name] = {c: {"empty": 0, "filled": 0} for c in group_cols}

    for rec in rows:
        for c in cols_att + cols_stats + cols_schema + ["备注", "坏导列表", "校正状态", "批次ID"]:
            bucket = None
            if c in cols_att:
                bucket = counts["attachment"]
            elif c in cols_stats:
                bucket = counts["stats"]
            elif c in cols_schema:
                bucket = counts["schema"]
            else:
                bucket = counts["meta"]
            if is_empty(rec, c):
                bucket[c]["empty"] += 1
            else:
                bucket[c]["filled"] += 1

    batch_rows = [r for r in rows if _cell_scalar(r["批次ID"]) == run_id]
    print(f"TOTAL={len(rows)} batch_{run_id}={len(batch_rows)}")
    print("\n=== 全表列空/满 ===")
    for c in cols_att + cols_stats + cols_schema + ["备注", "坏导列表", "校正状态", "批次ID"]:
        e = sum(1 for r in rows if is_empty(r, c))
        print(f"  {c}: 空={e} 满={len(rows)-e}")

    print(f"\n=== {run_id} 校正状态 ===")
    print(Counter(_cell_scalar(r["校正状态"]) for r in batch_rows))

    # subject+paradigm collision
    sp = Counter(
        (_cell_scalar(r["实验对象"]), _cell_scalar(r["实验范式"]))
        for r in batch_rows
    )
    dups = [(k, v) for k, v in sp.items() if v > 1]
    print(f"\n同对象+范式重复: {len(dups)} 组")
    for k, v in sorted(dups, key=lambda x: -x[1])[:8]:
        print(f"  {k[0]}/{k[1]} x{v}")

    # classify problematic
    notes_counter = Counter()
    reasons: dict[str, list] = defaultdict(list)
    for rec in batch_rows:
        empty_cols = [c for c in cols_att + cols_stats + cols_schema if is_empty(rec, c)]
        if not empty_cols:
            continue
        notes = _cell_scalar(rec["备注"])
        notes_counter[notes] += 1
        status = _cell_scalar(rec["校正状态"])
        subject = _cell_scalar(rec["实验对象"])
        paradigm = _cell_scalar(rec["实验范式"])
        raw = _cell_scalar(rec["原始文件名"])
        base = f"{_safe(subject)}_{_safe(paradigm)}"
        clean_p = run_dir / f"{base}_clean.mat"
        seg_p = run_dir / f"{base}_segment.mat"
        grouped_seg = list(run_dir.glob(f"{base}_*_segment.mat"))
        feat = list(run_dir.glob(f"{base}*.features.mat"))

        if notes.startswith("hard_fail"):
            reason = "hard_skip_empty_eeg"
        elif "Could not convert None" in notes:
            reason = "processing_failed_none_array"
        elif "padlen" in notes:
            reason = "processing_failed_short_signal"
        elif "out of bounds" in notes:
            reason = "processing_failed_empty_segments"
        elif status != "跳过":
            reason = "partial_upload_or_backfill_gap"
        else:
            reason = "skipped_other"

        local_any = clean_p.exists() or seg_p.exists() or bool(grouped_seg)
        reasons[reason].append({
            "record_id": rec["record_id"],
            "subject": subject,
            "paradigm": paradigm,
            "raw_file": raw,
            "status": status,
            "notes": notes[:100],
            "empty_columns": empty_cols,
            "local_clean": clean_p.exists(),
            "local_segment": seg_p.exists() or bool(grouped_seg),
            "local_feature": bool(feat),
            "local_any": local_any,
        })

    print("\n=== 备注分布 (有空列的行) ===")
    for n, c in notes_counter.most_common():
        print(f"  [{c}] {n[:90]}")

    print("\n=== 原因分类 ===")
    for reason, items in sorted(reasons.items(), key=lambda x: -len(x[1])):
        local_uploadable = sum(
            1 for i in items
            if i["local_any"] and "分段文件" in i["empty_columns"]
        )
        print(f"  {reason}: {len(items)} (可上传clean/seg={local_uploadable})")

    out = {
        "total": len(rows),
        "batch_total": len(batch_rows),
        "column_counts": counts,
        "reasons": {k: v for k, v in reasons.items()},
    }
    Path("output/audit_empty_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("\nWrote output/audit_empty_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
