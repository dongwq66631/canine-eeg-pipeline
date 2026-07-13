#!/usr/bin/env python3
"""
Process all EEG files in a local folder using canine-eeg-pipeline logic.

Default input: D:\\实验数据\\脑电数据 (BrainVision .vhdr)

Usage:
  python scripts/local_folder_process/run.py
  python scripts/local_folder_process/run.py --input "D:\\other\\data" --output "D:\\out"
  python scripts/local_folder_process/run.py --list-loaders
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PKG))

import loaders  # noqa: F401,E402 — register built-in loaders
from pipeline import run_folder, run_paths  # noqa: E402
from loaders import list_loaders  # noqa: E402


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Local-folder canine EEG batch processor")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config.json",
        help="JSON config path",
    )
    parser.add_argument("--input", type=Path, help="Override input_dir from config, or a single EEG file")
    parser.add_argument("--output", type=Path, help="Override output_dir from config")
    parser.add_argument("--run-id", help="Fixed run_id subdirectory name")
    parser.add_argument("--recursive", action="store_true", help="Scan subfolders")
    parser.add_argument(
        "--allow-synthetic-events",
        action="store_true",
        help="Allow synthetic event fallback when logs/markers missing",
    )
    parser.add_argument("--list-loaders", action="store_true", help="Show registered loaders and exit")
    parser.add_argument(
        "--score-clean",
        type=Path,
        metavar="CLEAN_MAT",
        help="Score an existing *_clean.mat file (clean_only mode)",
    )
    args = parser.parse_args()

    if args.score_clean:
        from scoring import score_clean_mat
        import json as _json
        result = score_clean_mat(args.score_clean)
        print(_json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.list_loaders:
        for entry in list_loaders():
            print(
                f"{entry.name:16} priority={entry.priority:3} "
                f"ext={','.join(sorted(entry.primary_extensions))} "
                f"sidecar={','.join(sorted(entry.sidecar_extensions)) or '-'}"
            )
        return 0

    cfg = load_config(args.config)
    if args.recursive:
        cfg["recursive"] = True
    if args.allow_synthetic_events:
        cfg["allow_synthetic_events"] = True

    input_arg = args.input
    if input_arg is None:
        input_arg = Path(cfg["input_dir"])
    output_root = Path(args.output or cfg["output_dir"])

    if input_arg.is_file():
        from loaders import resolve_loader
        if resolve_loader(input_arg) is None:
            print(f"Unsupported EEG file: {input_arg}", file=sys.stderr)
            return 1
        run_paths(
            [input_arg.resolve()],
            output_root,
            cfg,
            run_id=args.run_id,
            allow_synthetic_events=cfg.get("allow_synthetic_events"),
        )
        return 0

    if not input_arg.is_dir():
        print(f"Input not found: {input_arg}", file=sys.stderr)
        return 1

    run_folder(
        input_arg,
        output_root,
        cfg,
        run_id=args.run_id,
        allow_synthetic_events=cfg.get("allow_synthetic_events"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
