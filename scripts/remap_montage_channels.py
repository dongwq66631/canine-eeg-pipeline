#!/usr/bin/env python3
"""
Remap EEG channel names/order in local MAT files and re-upload to Feishu.

Uses 电极点位放置实物图 txt attachments (记录/真实) from the task table to map
EEG1..EEG8 slots to standard names, then reorder to:
Fp1, F3, P3, O1, Fp2, F4, O2, P4, Cz, Oz, T3, T4 (skip missing, compact forward).

Updates:
  - Task table (tbllqPIA8gLHbCv0): 处理后数据 / 数据分段 / 特征提取
  - Results table (tbl7iiydZydqKVYk): 清洗数据文件 / 分段文件 / 特征文件
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import MAT_ROOT, load_config
from canine_eeg.feishu_client import (
    LarkCliError,
    clear_record_attachment_field,
    download_attachment,
    list_records,
    update_record,
    upload_record_attachment,
)
from canine_eeg.montage_remap import (
    MontageMapping,
    apply_remap_to_mat_dict,
    fallback_mapping_for_channels,
    mapping_from_channel_names,
    needs_remap,
    normalize_electrode,
    parse_montage_txt,
    remap_bad_channels,
)
from canine_eeg.output import resolve_feature_path
from canine_eeg.result_fields import PROCESSING_RESULT_FIELD_IDS, attachment_field_ids

TASK_FIELD_IDS = {
    "montage_txt": "fldBloQXpY",
    "subject": "fld4GG91xI",
    "paradigm": "fldF8shqFs",
    "processed": "fldLsUNN5C",
    "segment": "fldIHicm4H",
    "feature": "fld4UR7dFj",
}

MONTAGE_CACHE = ROOT / "data" / "cache" / "montage_txt"
MONTAGE_INDEX = ROOT / "data" / "cache" / "montage_by_token.json"


def _cell_scalar(val):
    if isinstance(val, list):
        return val[0] if val else ""
    return val if val is not None else ""


def _safe_name(s: str) -> str:
    return (s or "unknown").replace("/", "_")


def _as_str_list(arr) -> list[str]:
    if arr is None:
        return []
    flat = np.atleast_1d(arr)
    return [str(x) for x in flat.tolist()]


def fetch_task_montage_rows(cfg: dict) -> list[dict]:
    field_ids = list(TASK_FIELD_IDS.values())
    id_to_key = {v: k for k, v in TASK_FIELD_IDS.items()}
    rows: list[dict] = []
    page = None
    while True:
        kw = dict(
            base_token=cfg["task_base_token"],
            table_id=cfg["task_table_id"],
            field_names=field_ids,
            limit=200,
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload["data"]
        for rid, row in zip(data["record_id_list"], data["data"]):
            rec = {"task_record_id": rid}
            for i, fid in enumerate(field_ids):
                rec[id_to_key[fid]] = row[i]
            att = rec.get("montage_txt")
            if not att:
                continue
            items = att if isinstance(att, list) else [att]
            txts = [x for x in items if str(x.get("name", "")).lower().endswith(".txt")]
            if txts:
                rec["montage_txt_item"] = txts[0]
                rows.append(rec)
        page = data.get("page_token")
        if not data.get("has_more"):
            break
    return rows


def ensure_montage_cache(cfg: dict, task_rows: list[dict]) -> dict[str, MontageMapping]:
    MONTAGE_CACHE.mkdir(parents=True, exist_ok=True)
    token_to_path: dict[str, str] = {}
    if MONTAGE_INDEX.exists():
        token_to_path = json.loads(MONTAGE_INDEX.read_text(encoding="utf-8"))

    mappings: dict[str, MontageMapping] = {}
    base = cfg["task_base_token"]
    table = cfg["task_table_id"]

    for row in task_rows:
        item = row["montage_txt_item"]
        token = item["file_token"]
        if token in mappings:
            continue
        path_str = token_to_path.get(token)
        path = Path(path_str) if path_str else None
        if not path or not path.exists():
            path = download_attachment(
                base, table, row["task_record_id"], token, MONTAGE_CACHE,
            )
            token_to_path[token] = str(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        try:
            mappings[token] = parse_montage_txt(text)
        except ValueError as exc:
            print(f"WARN skip montage {path.name}: {exc}")

    MONTAGE_INDEX.write_text(json.dumps(token_to_path, ensure_ascii=False, indent=2), encoding="utf-8")
    return mappings


def fetch_all_results(cfg: dict) -> list[dict]:
    fids = [
        PROCESSING_RESULT_FIELD_IDS["task_record_id"],
        PROCESSING_RESULT_FIELD_IDS["subject_id"],
        PROCESSING_RESULT_FIELD_IDS["paradigm"],
        PROCESSING_RESULT_FIELD_IDS["run_id"],
        PROCESSING_RESULT_FIELD_IDS["bad_channels"],
    ]
    rows: list[dict] = []
    page = None
    while True:
        kw = dict(
            base_token=cfg["results_base_token"],
            table_id=cfg["table_ids"]["processing_results"],
            field_names=fids,
            limit=200,
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload["data"]
        keys = ["task_record_id", "subject_id", "paradigm", "run_id", "bad_channels"]
        for rid, row in zip(data["record_id_list"], data["data"]):
            rec = {"result_record_id": rid}
            for i, key in enumerate(keys):
                rec[key] = _cell_scalar(row[i])
            rows.append(rec)
        page = data.get("page_token")
        if not data.get("has_more"):
            break
    return rows


def mat_paths_for_result(run_dir: Path, subject: str, paradigm: str) -> dict[str, list[Path]]:
    base = f"{_safe_name(subject)}_{_safe_name(paradigm)}"
    paths: dict[str, list[Path]] = {"clean": [], "segment": [], "feature": []}

    def _collect(root: Path) -> None:
        clean = root / f"{base}_clean.mat"
        if clean.exists() and clean not in paths["clean"]:
            paths["clean"].append(clean)
        seg = root / f"{base}_segment.mat"
        if seg.exists() and seg not in paths["segment"]:
            paths["segment"].append(seg)
            feat = resolve_feature_path(seg)
            if feat and feat.suffix == ".mat" and feat.exists() and feat not in paths["feature"]:
                paths["feature"].append(feat)
        for p in sorted(root.glob(f"{base}_*_segment.mat")):
            if p not in paths["segment"]:
                paths["segment"].append(p)
            feat = resolve_feature_path(p)
            if feat and feat.suffix == ".mat" and feat.exists() and feat not in paths["feature"]:
                paths["feature"].append(feat)
        loaded = root / f"{base}_loaded.mat"
        if loaded.exists():
            paths.setdefault("loaded", [])
            if loaded not in paths["loaded"]:
                paths["loaded"].append(loaded)

    if run_dir.is_dir():
        _collect(run_dir)
    if not paths["clean"] and not paths["segment"]:
        for alt in sorted(MAT_ROOT.glob("run_*"), key=lambda p: p.name, reverse=True):
            if alt == run_dir:
                continue
            _collect(alt)
            if paths["clean"] or paths["segment"]:
                break

    return paths


def load_mat_dict(path: Path) -> dict:
    return sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)


def save_mat_dict(path: Path, data: dict) -> None:
    out: dict = {}
    for k, v in data.items():
        if k.startswith("__"):
            continue
        out[k] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    sio.savemat(str(tmp_path), out)
    tmp_path.replace(path)


def _is_network_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    needles = (
        "network",
        "timeout",
        "timed out",
        "connection reset",
        "connection aborted",
        "temporary failure",
        "502",
        "503",
        "504",
    )
    return any(x in msg for x in needles)


def _call_lark_with_retries(label: str, fn, *args, max_attempts: int = 4, **kwargs):
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(*args, **kwargs)
        except LarkCliError as exc:
            if attempt < max_attempts and _is_network_error(exc):
                wait = 1.2 * attempt
                print(f"  retry {attempt}/{max_attempts} for {label}: {exc}")
                time.sleep(wait)
                continue
            raise


def _normalize_exact_cz_labels(channel_names) -> tuple[np.ndarray, bool]:
    names = [str(x) for x in np.atleast_1d(channel_names).tolist()]
    changed = False
    out: list[str] = []
    for name in names:
        if name == "CZ":
            out.append("Cz")
            changed = True
        else:
            out.append(name)
    return np.array(out, dtype=object), changed


def remap_mat_file(path: Path, mapping: MontageMapping, *, dry_run: bool) -> bool:
    data = load_mat_dict(path)
    ch_key = "channel_names" if "channel_names" in data else "ch_names"
    ch = data.get(ch_key)
    if ch is None:
        print(f"  skip (no channel names): {path.name}")
        return False
    if not needs_remap(ch):
        normalized_names, changed = _normalize_exact_cz_labels(ch)
        if not changed:
            print(f"  skip (already remapped): {path.name} -> {list(np.atleast_1d(ch))}")
            return False
        print(f"  normalize {path.name}: CZ -> Cz")
        if not dry_run:
            data[ch_key] = normalized_names
            data["channel_names"] = normalized_names
            if "ch_names" in data:
                data["ch_names"] = normalized_names
            save_mat_dict(path, data)
        return True
    updated = apply_remap_to_mat_dict(data, mapping)
    new_names = [str(x) for x in np.atleast_1d(updated["channel_names"]).tolist()]
    if any(name == "CZ" for name in new_names):
        updated_names = [normalize_electrode(name) if name == "CZ" else name for name in new_names]
        updated_arr = np.array(updated_names, dtype=object)
        updated["channel_names"] = updated_arr
        if "ch_names" in updated:
            updated["ch_names"] = updated_arr
        new_names = updated_names
    print(f"  remap {path.name}: {list(np.atleast_1d(ch))} -> {new_names}")
    if not dry_run:
        save_mat_dict(path, updated)
    return True


def upload_triplet(
    cfg: dict,
    *,
    task_record_id: str,
    result_record_id: str,
    clean_paths: list[Path],
    segment_paths: list[Path],
    feature_paths: list[Path],
    dry_run: bool,
) -> None:
    task_base = cfg["task_base_token"]
    task_table = cfg["task_table_id"]
    res_base = cfg["results_base_token"]
    res_table = cfg["table_ids"]["processing_results"]
    res_att = attachment_field_ids()

    uploads = [
        (task_base, task_table, task_record_id, TASK_FIELD_IDS["processed"], clean_paths[:1]),
        (task_base, task_table, task_record_id, TASK_FIELD_IDS["segment"], segment_paths),
        (task_base, task_table, task_record_id, TASK_FIELD_IDS["feature"], feature_paths),
        (res_base, res_table, result_record_id, res_att["clean_attachment"], clean_paths[:1]),
        (res_base, res_table, result_record_id, res_att["segment_attachment"], segment_paths),
        (res_base, res_table, result_record_id, res_att["feature_attachment"], feature_paths),
    ]

    for base, table, rid, fid, files in uploads:
        existing = [p for p in files if p and p.exists()]
        if not fid or not existing:
            continue
        label = f"{table}/{rid}/{fid}"
        if dry_run:
            print(f"  [dry-run] upload {label}: {[p.name for p in existing]}")
            continue
        _call_lark_with_retries(label + ":clear", clear_record_attachment_field, base, table, rid, fid)
        for p in existing:
            _call_lark_with_retries(
                label + f":upload:{p.name}",
                upload_record_attachment,
                base,
                table,
                rid,
                fid,
                p,
                replace=False,
            )
            time.sleep(0.35)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-id", default=None, help="only process this batch folder")
    parser.add_argument("--task-record-id", default=None, help="only one task record")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-upload", action="store_true", help="remap local files only")
    parser.add_argument("--upload-only", action="store_true", help="re-upload local MAT files without remapping")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()

    print("Fetching task montage rows...")
    task_rows = fetch_task_montage_rows(cfg)
    task_by_id = {r["task_record_id"]: r for r in task_rows}
    print(f"  {len(task_rows)} task rows with montage txt")

    print("Caching montage txt mappings...")
    token_mappings = ensure_montage_cache(cfg, task_rows)

    print("Fetching processing results...")
    results = fetch_all_results(cfg)
    if args.run_id:
        results = [r for r in results if r.get("run_id") == args.run_id]
    if args.task_record_id:
        results = [r for r in results if r.get("task_record_id") == args.task_record_id]
    print(f"  {len(results)} result rows to consider")

    remapped = 0
    skipped = 0
    errors = 0

    for i, rec in enumerate(results):
        if args.limit and i >= args.limit:
            break
        tid = rec.get("task_record_id")
        if not tid:
            skipped += 1
            continue
        task_row = task_by_id.get(tid, {})
        mapping: MontageMapping | None = None
        if task_row.get("montage_txt_item"):
            token = task_row["montage_txt_item"]["file_token"]
            mapping = token_mappings.get(token)
        run_id = rec.get("run_id") or ""
        run_dir = MAT_ROOT / run_id if run_id else MAT_ROOT

        subject = rec.get("subject_id") or _cell_scalar(task_row.get("subject"))
        paradigm = rec.get("paradigm") or _cell_scalar(task_row.get("paradigm"))
        paths = mat_paths_for_result(run_dir, subject, paradigm)
        all_mats = paths["clean"] + paths.get("loaded", []) + paths["segment"] + paths["feature"]
        if not all_mats:
            print(f"skip no local mats: {subject}/{paradigm} run={run_id}")
            skipped += 1
            continue

        if mapping is None:
            probe = paths["clean"][0] if paths["clean"] else all_mats[0]
            probe_names = _as_str_list(load_mat_dict(probe).get("channel_names"))
            mapping = fallback_mapping_for_channels(probe_names)
            if mapping is not None:
                print(f"  using default gtech EEG1-8 montage (no txt on task {tid})")
            else:
                mapping = mapping_from_channel_names(probe_names)
                if mapping is not None:
                    print(f"  using channel-name montage fallback (no txt on task {tid})")

        if mapping is None:
            print(f"skip no montage mapping: {tid}")
            skipped += 1
            continue

        print(f"\n[{i+1}] {subject}/{paradigm} task={tid} run={run_id}")
        changed_any = False
        if args.upload_only:
            changed_any = True
        else:
            try:
                for p in all_mats:
                    if remap_mat_file(p, mapping, dry_run=args.dry_run):
                        changed_any = True
            except Exception as exc:
                print(f"  ERROR: {exc}")
                errors += 1
                continue

        if not changed_any:
            skipped += 1
            continue

        remapped += 1

        if not args.skip_upload:
            bad_raw = rec.get("bad_channels") or "[]"
            try:
                bad_list = json.loads(bad_raw) if isinstance(bad_raw, str) else list(bad_raw)
            except json.JSONDecodeError:
                bad_list = []
            if bad_list:
                new_bad = remap_bad_channels(bad_list, list(mapping.recorded), mapping)
                if new_bad != bad_list and not args.dry_run:
                    try:
                        _call_lark_with_retries(
                            f"bad_channels:{rec['result_record_id']}",
                            update_record,
                            cfg["results_base_token"],
                            cfg["table_ids"]["processing_results"],
                            rec["result_record_id"],
                            {PROCESSING_RESULT_FIELD_IDS["bad_channels"]: json.dumps(new_bad, ensure_ascii=False)},
                        )
                    except LarkCliError as exc:
                        print(f"  bad_channels update ERROR (continuing): {exc}")

            try:
                upload_triplet(
                    cfg,
                    task_record_id=tid,
                    result_record_id=rec["result_record_id"],
                    clean_paths=paths["clean"],
                    segment_paths=paths["segment"],
                    feature_paths=paths["feature"],
                    dry_run=args.dry_run,
                )
            except LarkCliError as exc:
                print(f"  upload ERROR: {exc}")
                errors += 1

    print(f"\nDone: remapped={remapped} skipped={skipped} errors={errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
