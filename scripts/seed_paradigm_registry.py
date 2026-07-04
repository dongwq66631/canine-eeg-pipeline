#!/usr/bin/env python3
"""Seed paradigm_registry with V13 default paradigm rows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import load_config
from canine_eeg.feishu_client import batch_create_records
from canine_eeg.output import DEFAULT_PARADIGMS


def main() -> int:
    cfg = load_config()
    table_id = cfg.get("table_ids", {}).get("paradigm_registry")
    if not table_id:
        print("Run scripts/setup_feishu_tables.py first", file=sys.stderr)
        return 1
    rows = []
    for label, spec in DEFAULT_PARADIGMS.items():
        rows.append({
            "paradigm_id": spec["paradigm_id"],
            "segmentation_strategy": spec["segmentation_strategy"],
            "window_sec": spec["window_sec"],
            "grouping_key": spec.get("grouping_key") or "",
            "output_naming_pattern": spec["output_naming_pattern"],
            "needs_averaging": spec["needs_averaging"],
        })
    batch_create_records(cfg["base_token"], table_id, rows)
    print(f"Seeded {len(rows)} paradigm rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
