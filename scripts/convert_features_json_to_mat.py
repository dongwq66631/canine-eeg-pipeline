#!/usr/bin/env python3
"""Convert legacy *.features.json to *.features.mat under output/mat."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import MAT_ROOT
from canine_eeg.output import convert_features_json_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None, help="limit to one run folder")
    parser.add_argument("--delete-json", action="store_true", help="remove JSON after successful MAT write")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    root = MAT_ROOT / args.run_id if args.run_id else MAT_ROOT
    if not root.is_dir():
        print(f"Missing directory: {root}")
        return 1

    json_files = sorted(root.rglob("*.features.json"))
    converted = skipped = errors = 0

    for jp in json_files:
        mat_p = Path(str(jp).replace(".features.json", ".features.mat"))
        if mat_p.exists():
            skipped += 1
            continue
        if args.dry_run:
            print(f"would convert: {jp.relative_to(MAT_ROOT)}")
            converted += 1
            continue
        try:
            out = convert_features_json_file(jp)
            converted += 1
            print(f"OK {jp.relative_to(MAT_ROOT)} -> {out.name}")
            if args.delete_json:
                jp.unlink(missing_ok=True)
        except Exception as exc:
            errors += 1
            print(f"ERR {jp}: {exc}", file=sys.stderr)

    print(f"\nDone: converted={converted} skipped_existing_mat={skipped} errors={errors} scanned={len(json_files)}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
