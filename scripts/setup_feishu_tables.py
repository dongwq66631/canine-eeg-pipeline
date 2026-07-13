#!/usr/bin/env python3
"""Create processing_results / device_registry / paradigm_registry tables via lark-cli."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import load_config
from canine_eeg.feishu_client import LarkCliError, create_table, list_tables

SCHEMAS = ROOT / "config" / "feishu_table_schemas.json"
FIELDS_DIR = ROOT / "config"


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-token", help="override base_token from config")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    base = args.base_token or cfg.get("results_base_token") or cfg.get("base_token", "")
    if not base:
        print("No results_base_token in config", file=sys.stderr)
        return 1
    schemas = json.loads(SCHEMAS.read_text(encoding="utf-8"))
    existing = {t["name"]: t["id"] for t in list_tables(base)}
    created: dict[str, str] = {}
    for key, spec in schemas.items():
        name = spec["name"]
        if name in existing:
            print(f"[skip] {name} already exists: {existing[name]}")
            created[key] = existing[name]
            continue
        fields_path = FIELDS_DIR / f"fields_{key}.json"
        table_id = create_table(base, name, fields_path)
        print(f"[ok] created {name}: {table_id}")
        created[key] = table_id

    cfg["table_ids"] = created
    out = ROOT / "config" / "tables.json"
    base_cfg = json.loads(out.read_text(encoding="utf-8"))
    base_cfg["table_ids"] = created
    out.write_text(json.dumps(base_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Updated config/tables.json")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        print("\nIf you see 'not bound' or missing scope:", file=sys.stderr)
        print("  1) lark-cli config bind --source hermes --identity user-default", file=sys.stderr)
        print("  2) Open scope link from error and authorize user", file=sys.stderr)
        raise SystemExit(1)
