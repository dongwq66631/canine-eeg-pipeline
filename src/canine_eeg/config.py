"""Load pipeline configuration from config/tables.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "tables.json"
OUTPUT_ROOT = ROOT / "output"
DOWNLOAD_ROOT = ROOT / "data" / "downloads"
MAT_ROOT = OUTPUT_ROOT / "mat"
BASELINE_PATH = ROOT / "config" / "historical_baseline.json"

SKILL_SCRIPTS = Path.home() / ".claude" / "skills" / "eeg-canine-pipeline" / "scripts"


def load_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("table_ids", {})
    return cfg


def ensure_dirs() -> None:
    for p in (OUTPUT_ROOT, DOWNLOAD_ROOT, MAT_ROOT, ROOT / "data" / "cache"):
        p.mkdir(parents=True, exist_ok=True)
