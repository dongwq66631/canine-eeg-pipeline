#!/usr/bin/env python3
"""Upload clean/segment/feature attachments to 处理结果 rows from local MAT files."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import MAT_ROOT, load_config
from canine_eeg.feishu_client import LarkCliError, list_records, upload_record_attachment
from canine_eeg.naming import ascii_file_stem, gtech_clean_name, gtech_segment_name
from canine_eeg.output import resolve_feature_path
from canine_eeg.result_fields import attachment_field_ids


def _cell_scalar(val):
    if isinstance(val, list):
        return val[0] if val else ""
    return val if val is not None else ""


def _attachment_names(val) -> list[str]:
    if not val:
        return []
    items = val if isinstance(val, list) else [val]
    return [x.get("name", "") for x in items if isinstance(x, dict)]


def _needs_mat_feature_replace(existing_feature, feat_paths: list[Path]) -> bool:
    names = _attachment_names(existing_feature)
    if not feat_paths:
        return False
    has_json = any(n.endswith(".features.json") for n in names)
    has_mat = any(n.endswith(".features.mat") for n in names)
    return has_json and not has_mat and any(p.suffix == ".mat" for p in feat_paths)


def _has_attachment(val) -> bool:
    if val is None:
        return False
    if isinstance(val, list):
        return len(val) > 0
    if isinstance(val, dict):
        return bool(val.get("file_token"))
    return bool(val)


def fetch_results(cfg: dict, run_id: str | None, *, skip_complete: bool = True) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    names = ["批次ID", "实验对象", "实验范式", "原始文件名", "分段文件", "清洗数据文件", "特征文件"]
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
            batch = _cell_scalar(row[idx["批次ID"]])
            if run_id and batch != run_id:
                continue
            att = {
                "segment": row[idx["分段文件"]],
                "clean": row[idx["清洗数据文件"]],
                "feature": row[idx["特征文件"]],
            }
            if skip_complete and all(_has_attachment(v) for v in att.values()):
                continue
            rows.append({
                "result_record_id": rid,
                "subject_id": _cell_scalar(row[idx["实验对象"]]),
                "paradigm": _cell_scalar(row[idx["实验范式"]]),
                "raw_file": _cell_scalar(row[idx["原始文件名"]]),
                "run_id": batch,
                "attachments": att,
            })
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return rows


def _safe_name(s: str) -> str:
    return (s or "unknown").replace("/", "_")


def _paths_for_row(
    run_dir: Path,
    subject: str,
    paradigm: str,
    raw_file: str | None = None,
) -> tuple[Path | None, Path | None, list[Path]]:
    """Return clean, primary segment, and all feature MAT paths (grouped paradigms)."""
    if raw_file:
        clean_g = run_dir / gtech_clean_name(raw_file)
        seg_g = run_dir / gtech_segment_name(raw_file)
        feat_paths: list[Path] = []
        if seg_g.exists():
            mat_p = resolve_feature_path(seg_g)
            if mat_p and mat_p.suffix == ".mat" and mat_p.exists():
                feat_paths.append(mat_p)
        grouped = sorted(run_dir.glob(f"{ascii_file_stem(raw_file)}_*_segment.features.mat"))
        if grouped:
            feat_paths = grouped
        primary_seg = seg_g if seg_g.exists() else None
        if primary_seg is None:
            segs = sorted(run_dir.glob(f"{ascii_file_stem(raw_file)}_*_segment.mat"))
            primary_seg = segs[0] if segs else None
        if clean_g.exists() or primary_seg or feat_paths:
            return (
                clean_g if clean_g.exists() else None,
                primary_seg,
                feat_paths,
            )

    base = f"{_safe_name(subject)}_{_safe_name(paradigm)}"
    clean_p = run_dir / f"{base}_clean.mat"
    seg_p = run_dir / f"{base}_segment.mat"
    feat_paths: list[Path] = []
    if seg_p.exists():
        mat_p = resolve_feature_path(seg_p)
        if mat_p and mat_p.suffix == ".mat" and mat_p.exists():
            feat_paths.append(mat_p)
        elif mat_p and mat_p.exists():
            pass
    grouped = sorted(run_dir.glob(f"{base}_*_segment.features.mat"))
    if grouped:
        feat_paths = grouped
    elif not feat_paths:
        legacy = sorted(run_dir.glob(f"{base}*_segment.features.mat"))
        feat_paths = [p for p in legacy if p.name.endswith(".features.mat")]
    primary_seg = seg_p if seg_p.exists() else None
    if primary_seg is None:
        segs = sorted(run_dir.glob(f"{base}_*_segment.mat"))
        primary_seg = segs[0] if segs else None
    return (
        clean_p if clean_p.exists() else None,
        primary_seg,
        feat_paths,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None, help="only rows with this 批次ID")
    parser.add_argument("--latest", action="store_true", help="use newest output/mat run folder")
    parser.add_argument("--limit", type=int, default=0, help="max rows to upload (0 = all)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-skip-complete",
        action="store_true",
        help="process rows even when all three attachment fields are already populated",
    )
    parser.add_argument(
        "--replace-json-features",
        action="store_true",
        help="re-upload feature_attachment when Feishu has .features.json but local .features.mat exists",
    )
    parser.add_argument("--log-file", default=None, help="optional path to append progress log")
    args = parser.parse_args()

    log_path = Path(args.log_file) if args.log_file else None

    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_path:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")
            except OSError:
                pass

    os.chdir(ROOT)
    cfg = load_config()
    run_id = args.run_id
    if args.latest and not run_id:
        runs = sorted(MAT_ROOT.glob("run_*"), key=lambda p: p.name, reverse=True)
        if not runs:
            print("No run_* folders under output/mat")
            return 1
        run_id = runs[0].name
        print(f"Using latest run: {run_id}")

    skip_complete = not args.no_skip_complete
    results = fetch_results(cfg, run_id, skip_complete=skip_complete)
    if not results:
        log("No matching result rows (all complete or none found).")
        return 0

    run_dir = MAT_ROOT / (run_id or results[0]["run_id"])
    if not run_dir.is_dir():
        log(f"Run directory missing: {run_dir}")
        return 1

    log(f"start: pending_rows={len(results)} run_dir={run_dir}")

    table_id = cfg["table_ids"]["processing_results"]
    att = attachment_field_ids()
    seg_fid = att["segment_attachment"]
    clean_fid = att["clean_attachment"]
    feat_fid = att["feature_attachment"]

    uploaded_rows = 0
    skipped_rows = 0
    already_complete_rows = 0
    errors = 0
    pause_s = 0.2

    for i, rec in enumerate(results):
        if args.limit and i >= args.limit:
            break
        clean_p, seg_p, feat_paths = _paths_for_row(
            run_dir, rec["subject_id"], rec["paradigm"], rec.get("raw_file"),
        )
        existing = rec.get("attachments") or {}
        feat_p = feat_paths[0] if feat_paths else None
        paths = [
            ("clean", clean_fid, clean_p, existing.get("clean")),
            ("segment", seg_fid, seg_p, existing.get("segment")),
            ("feature", feat_fid, feat_p, existing.get("feature")),
        ]
        missing = [name for name, _, p, _ in paths if p is None or not p.exists()]
        replace_feat = args.replace_json_features and _needs_mat_feature_replace(
            existing.get("feature"), feat_paths,
        )
        pending = [(name, fid, path) for name, fid, path, cur in paths if path and (
            not _has_attachment(cur) or (name == "feature" and replace_feat)
        )]
        if not pending:
            if missing and not replace_feat:
                skipped_rows += 1
                log(
                    f"skip {rec['result_record_id']} ({rec['subject_id']}/{rec['paradigm']}): "
                    f"missing {missing}",
                )
            else:
                already_complete_rows += 1
            continue

        if args.dry_run:
            log(
                f"would upload {len(pending)} file(s) -> {rec['result_record_id']} "
                f"({rec['subject_id']}/{rec['paradigm']}): {[n for n, _, _ in pending]}"
            )
            uploaded_rows += 1
            continue

        rid = rec["result_record_id"]
        row_error = False
        row_uploaded = 0
        for name, fid, path in pending:
            try:
                multi_feat = name == "feature" and len(feat_paths) > 1
                replace = (name == "feature" and replace_feat) or multi_feat
                upload_record_attachment(
                    cfg["results_base_token"], table_id, rid, fid, path, replace=replace,
                )
                row_uploaded += 1
                if multi_feat:
                    for extra in feat_paths[1:]:
                        upload_record_attachment(
                            cfg["results_base_token"], table_id, rid, fid, extra, replace=False,
                        )
                        row_uploaded += 1
                        time.sleep(pause_s)
                time.sleep(pause_s)
            except Exception as exc:
                row_error = True
                log(f"error {rid} ({name}): {exc}")

        if row_error:
            errors += 1
        elif row_uploaded:
            uploaded_rows += 1
            if uploaded_rows % 5 == 0:
                log(f"uploaded {uploaded_rows} rows...")

    log(
        f"done: uploaded={uploaded_rows}, already_complete={already_complete_rows}, "
        f"skipped={skipped_rows}, errors={errors}, pending_rows={len(results)}, run_dir={run_dir}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
