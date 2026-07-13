#!/usr/bin/env python3
"""
Standalone canine EEG processor — one entry for local file/folder or Feishu task date.

Examples:
  # Single raw file
  python scripts/local_folder_process/run_standalone.py --input "D:\\data\\bonnie_vep1.hdf5"

  # Local folder
  python scripts/local_folder_process/run_standalone.py --input "D:\\实验数据\\脑电数据"

  # Feishu task table by date (wiki tbllqPIA8gLHbCv0)
  python scripts/local_folder_process/run_standalone.py --date 2026-07-09
  python scripts/local_folder_process/run_standalone.py --date 2026/7/9 --output "D:\\out"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PKG))

import loaders  # noqa: F401,E402
from canine_eeg.feishu_client import LarkCliError  # noqa: E402
from canine_eeg.output import make_run_id  # noqa: E402
from feishu_tasks import (  # noqa: E402
    download_task_attachment,
    fetch_tasks_for_date,
    load_feishu_config,
    normalize_date,
)
from loaders import discover_entry_files, list_loaders, resolve_loader  # noqa: E402
from naming import task_from_feishu  # noqa: E402
from pipeline import run_paths  # noqa: E402


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_input_files(input_path: Path, *, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if resolve_loader(input_path) is None:
            raise ValueError(f"unsupported EEG file: {input_path}")
        return [input_path.resolve()]
    if input_path.is_dir():
        files = discover_entry_files(input_path, recursive=recursive)
        if not files:
            raise ValueError(f"no supported EEG files under {input_path}")
        return files
    raise FileNotFoundError(f"input not found: {input_path}")


def prepare_feishu_jobs(
    date_str: str,
    download_root: Path,
    feishu_cfg: dict,
) -> tuple[list[Path], dict[str, dict]]:
    tasks = fetch_tasks_for_date(date_str, feishu_cfg=feishu_cfg)
    if not tasks:
        raise ValueError(f"no task rows with attachments for {normalize_date(date_str)}")

    paths: list[Path] = []
    task_by_path: dict[str, dict] = {}
    manifest_rows: list[dict] = []

    for task in tasks:
        local_path = download_task_attachment(task, download_root, feishu_cfg=feishu_cfg)
        resolved = local_path.resolve()
        paths.append(resolved)
        task_by_path[str(resolved)] = task
        manifest_rows.append({
            "record_id": task["record_id"],
            "subject": task.get("subject"),
            "paradigm": task.get("paradigm"),
            "device": task.get("device"),
            "raw_file": local_path.name,
            "local_path": str(resolved),
        })
        print(f"Downloaded: {local_path.name} ({task.get('subject')} / {task.get('paradigm')})", flush=True)

    manifest_path = download_root / f"feishu_{normalize_date(date_str).replace('-', '')}_manifest.json"
    manifest_path.write_text(
        json.dumps({"date": normalize_date(date_str), "tasks": manifest_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Manifest: {manifest_path}", flush=True)
    return paths, task_by_path


def build_task_map(paths: list[Path], task_by_path: dict[str, dict], cfg: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in paths:
        feishu_task = task_by_path.get(str(path.resolve()))
        if feishu_task:
            out[str(path.resolve())] = task_from_feishu(path, feishu_task, cfg)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone local/Feishu canine EEG processor")
    parser.add_argument("--config", type=Path, default=PKG / "config.json")
    parser.add_argument("--tables-config", type=Path, default=ROOT / "config" / "tables.json")
    parser.add_argument("--input", type=Path, help="Local EEG file or folder")
    parser.add_argument("--date", help="Feishu task date, e.g. 2026-07-09 or 2026/7/9")
    parser.add_argument("--output", type=Path, help="Output root directory")
    parser.add_argument("--download-dir", type=Path, help="Where to save Feishu attachments (default: <output>/downloads)")
    parser.add_argument("--run-id", help="Fixed run_id subdirectory name")
    parser.add_argument("--recursive", action="store_true", help="Scan subfolders when --input is a directory")
    parser.add_argument("--allow-synthetic-events", action="store_true")
    parser.add_argument("--skip-download", action="store_true", help="With --date: reuse files already in --download-dir")
    parser.add_argument("--list-loaders", action="store_true")
    args = parser.parse_args()

    if args.list_loaders:
        for entry in list_loaders():
            print(
                f"{entry.name:16} priority={entry.priority:3} "
                f"ext={','.join(sorted(entry.primary_extensions))} "
                f"sidecar={','.join(sorted(entry.sidecar_extensions)) or '-'}"
            )
        return 0

    if not args.input and not args.date:
        parser.error("provide --input (file/folder) or --date (Feishu task date)")

    os.chdir(ROOT)
    cfg = load_config(args.config)
    if args.recursive:
        cfg["recursive"] = True
    if args.allow_synthetic_events:
        cfg["allow_synthetic_events"] = True

    output_root = Path(args.output or cfg["output_dir"])
    run_id = args.run_id or make_run_id()
    task_by_path: dict[str, dict] = {}
    default_download_root = ROOT / "data" / "downloads" / f"feishu_{normalize_date(args.date or 'local')}"

    try:
        if args.date:
            feishu_cfg = load_feishu_config(args.tables_config)
            download_root = Path(args.download_dir or default_download_root)
            download_root.mkdir(parents=True, exist_ok=True)

            if args.skip_download:
                manifest = download_root / f"feishu_{normalize_date(args.date).replace('-', '')}_manifest.json"
                if not manifest.exists():
                    print(f"Manifest missing for --skip-download: {manifest}", file=sys.stderr)
                    return 1
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                tasks_by_id = {
                    t["record_id"]: t
                    for t in fetch_tasks_for_date(args.date, feishu_cfg=feishu_cfg)
                }
                paths = []
                for row in payload.get("tasks") or []:
                    p = Path(row["local_path"]).resolve()
                    if not p.exists():
                        print(f"Missing downloaded file: {p}", file=sys.stderr)
                        return 1
                    paths.append(p)
                    rid = row.get("record_id")
                    if rid and rid in tasks_by_id:
                        task_by_path[str(p)] = tasks_by_id[rid]
            else:
                paths, task_by_path = prepare_feishu_jobs(args.date, download_root, feishu_cfg)

            process_tasks = build_task_map(paths, task_by_path, cfg)
            summary = run_paths(
                paths,
                output_root,
                cfg,
                run_id=run_id,
                allow_synthetic_events=cfg.get("allow_synthetic_events"),
                task_by_path=process_tasks,
            )
            summary["feishu_date"] = normalize_date(args.date)
            summary["feishu_task_count"] = len(paths)
            (output_root / run_id / "batch_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            input_path = Path(args.input)
            paths = resolve_input_files(input_path, recursive=bool(cfg.get("recursive")))
            summary = run_paths(
                paths,
                output_root,
                cfg,
                run_id=run_id,
                allow_synthetic_events=cfg.get("allow_synthetic_events"),
            )
    except (LarkCliError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nOutput directory: {output_root / run_id}")
    return 0 if summary.get("n_ok", 0) > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
