#!/usr/bin/env python3
"""Add attachment + task-mirror fields to 处理结果 table."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import load_config
from canine_eeg.feishu_client import LarkCliError, _run, list_tables

NEW_FIELDS = [
    {"type": "datetime", "name": "日期", "style": {"format": "yyyy/MM/dd"}},
    {"type": "text", "name": "实验目的"},
    {"type": "text", "name": "实验用电极"},
    {"type": "text", "name": "是否需要加涂导电膏"},
    {"type": "text", "name": "数据采集软件"},
    {"type": "attachment", "name": "分段文件"},
    {"type": "attachment", "name": "清洗数据文件"},
    {"type": "attachment", "name": "特征文件"},
    {"type": "number", "name": "处理后平均幅值uV"},
    {"type": "number", "name": "处理后幅值中位数uV"},
    {"type": "number", "name": "Delta频段占比%"},
    {"type": "text", "name": "清洗数据结构"},
    {"type": "text", "name": "分段数据结构"},
    {"type": "text", "name": "特征数据结构"},
]


def main() -> int:
    os.chdir(ROOT)
    cfg = load_config()
    base = cfg["results_base_token"]
    table_id = cfg["table_ids"]["processing_results"]
    existing = {f["name"] for t in list_tables(base) for f in []}
    # field-list via CLI
    fl = _run([
        "lark-cli", "base", "+field-list",
        "--base-token", base, "--table-id", table_id,
        "--as", "user", "--format", "json",
    ])
    existing = {f["name"] for f in fl.get("data", {}).get("fields", [])}
    created = []
    for spec in NEW_FIELDS:
        if spec["name"] in existing:
            print(f"[skip] {spec['name']}")
            continue
        cache = ROOT / "data" / "cache" / "field_create.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        rel = cache.relative_to(ROOT)
        data = _run([
            "lark-cli", "base", "+field-create",
            "--base-token", base, "--table-id", table_id,
            "--json", f"@{rel.as_posix()}",
            "--as", "user", "--format", "json",
        ])
        fid = data.get("data", {}).get("field", {}).get("id", "")
        print(f"[ok] {spec['name']}: {fid}")
        created.append((spec["name"], fid))
    if created:
        print("Drag new columns in Feishu UI to match 实验记录 order.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
