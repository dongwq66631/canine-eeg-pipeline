"""Load pipeline configuration from config/tables.json."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "tables.json"
OUTPUT_ROOT = ROOT / "output"
DOWNLOAD_ROOT = ROOT / "data" / "downloads"
MAT_ROOT = OUTPUT_ROOT / "mat"
BASELINE_PATH = ROOT / "config" / "historical_baseline.json"

# 可选：本地开发用的额外脚本目录（如早期 Claude/Cursor skill 脚本）。
# 不再硬编码 ~/.claude 路径；通过环境变量注入，未设置则为 None（服务器环境默认跳过）。
SKILL_SCRIPTS_DIR = os.environ.get("CANINE_EEG_SKILL_SCRIPTS_DIR", "")
SKILL_SCRIPTS = Path(SKILL_SCRIPTS_DIR) if SKILL_SCRIPTS_DIR else None


def load_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("table_ids", {})
    # task source base (read-only task table)
    cfg.setdefault("task_base_token", cfg.get("base_token", ""))
    # results base (processing_results etc.)
    cfg.setdefault("results_base_token", cfg.get("base_token", ""))
    return cfg


def ensure_dirs() -> None:
    for p in (OUTPUT_ROOT, DOWNLOAD_ROOT, MAT_ROOT, ROOT / "data" / "cache"):
        p.mkdir(parents=True, exist_ok=True)
