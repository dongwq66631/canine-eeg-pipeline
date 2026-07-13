#!/usr/bin/env python3
"""
V13 batch runner: read experiment records (原始数据连接), process, append to processing_results.

Usage:
  python scripts/run_batch.py --limit 10
  python scripts/run_batch.py --all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEISHU_MAX_ATTACHMENTS_PER_RECORD = 49
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import BASELINE_PATH, DOWNLOAD_ROOT, MAT_ROOT, ensure_dirs, load_config
from canine_eeg.device import ensure_device_empty_channels
from canine_eeg.result_fields import PROCESSING_RESULT_FIELD_IDS, attachment_field_ids, to_result_row_by_id
from canine_eeg.feishu_client import (
    LarkCliError, clear_record_attachment_field, create_record, download_attachment,
    list_records, update_record, upload_record_attachment,
)
from canine_eeg.load import load_eeg_file
from canine_eeg.stimulus_log import apply_injection_to_eeg, inject_audio1_events
from canine_eeg.stimulus_log_flicker import inject_flicker_events
from canine_eeg.stimulus_log_image import inject_image_events
from canine_eeg.erp_analysis import format_erp_notes, run_paradigm_erp
from canine_eeg.schema_report import describe_output_triplet
from canine_eeg.output import (
    DEFAULT_PARADIGMS,
    cross_trial_artifact_consistency_check,
    extract_features_per_trial,
    feature_mat_path,
    format_segment_filename,
    group_segments_by_key,
    make_run_id,
    route_by_paradigm,
    save_clean_mat,
    save_features_mat,
    save_segment_mat,
    segment_trials,
    validate_batch_statistics,
)
from canine_eeg.process import process_eeg

PIPELINE_VERSION = "V13.0"

STATUS_ZH_TO_EN = {
    "通过": "pass",
    "部分校正": "partial",
    "降级保留原信号": "degraded_raw_fallback",
    "跳过": "skipped",
}


def build_review_flags(paradigm: str, segmented: np.ndarray, bad_time: np.ndarray, fs: float) -> list[dict]:
    """6.7 cross-trial check — only when there are real multi-trial segments."""
    if segmented.shape[1] < 3:
        return []
    if paradigm in ("静息", "unknown", ""):
        return []
    win = int(0.5 * fs)
    flagged: list[tuple[float, float]] = []
    step = max(1, win // 2)
    for start in range(0, bad_time.shape[0] - win, step):
        if bad_time[start : start + win].mean() > 0.5:
            flagged.append((start / fs, (start + win) / fs))
    if not flagged:
        return []
    return cross_trial_artifact_consistency_check(
        [flagged for _ in range(segmented.shape[1])],
        [paradigm] * segmented.shape[1],
    )


def make_skipped_row(task: dict, fname: str, reason: str, run_id: str) -> dict:
    paradigm = task["paradigm"][0] if task.get("paradigm") else "unknown"
    subject = task.get("subject") or "unknown"
    return {
        "task_record_id": task["record_id"],
        "raw_file": fname,
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "correction_status": "skipped",
        "qc_score": None,
        "paradigm": paradigm,
        "subject_id": subject,
        "montage_id": task.get("device") or "",
        "bad_channels": "[]",
        "bad_channels_list": [],
        "segment_path": "",
        "clean_path": "",
        "feature_path": "",
        "review_recommended": "[]",
        "notes": reason,
        "n_channels": None,
        "channel_names": [],
        "task_meta": task.get("task_meta", {}),
    }


def _field_value(row_fields: list, idx: int):
    if idx >= len(row_fields):
        return None
    return row_fields[idx]


def _load_field_index(field_list_payload: dict, names: list[str]) -> dict[str, int]:
    # record-list returns rows as value arrays; we map by field order from --field-id list
    return {name: i for i, name in enumerate(names)}


def _parse_task_row(rid: str, row: list, field_names: list[str]) -> dict | None:
    data = {name: _field_value(row, i) for i, name in enumerate(field_names)}
    attachments = data.get("原始数据连接") or []
    if not attachments:
        return None
    paradigm = data.get("实验范式") or []
    subject = data.get("实验对象") or ""
    device = data.get("实验采集设备") or ""
    return {
        "record_id": rid,
        "attachments": attachments if isinstance(attachments, list) else [attachments],
        "paradigm": paradigm if isinstance(paradigm, list) else [paradigm],
        "subject": subject,
        "device": (device or "").strip() or "unknown_device",
        "task_meta": data,
    }


def fetch_pending_tasks(cfg: dict, limit: int = 500) -> list[dict]:
    field_names = cfg.get("task_copy_fields") or list(cfg["task_fields"].values())
    tasks: list[dict] = []
    page_token = None
    while len(tasks) < limit:
        page_limit = min(200, limit - len(tasks))
        payload = list_records(
            cfg["task_base_token"], cfg["task_table_id"],
            field_names=field_names, limit=page_limit, page_token=page_token,
        )
        data = payload.get("data", {})
        record_ids = data.get("record_id_list") or []
        rows = data.get("data") or []
        for rid, row in zip(record_ids, rows):
            task = _parse_task_row(rid, row, field_names)
            if task:
                tasks.append(task)
        page_token = data.get("page_token")
        if not data.get("has_more") or not page_token:
            break
    return tasks


def select_per_device(tasks: list[dict], per_device: int) -> list[dict]:
    """Keep up to N unprocessed tasks per 实验采集设备 (first-seen order)."""
    buckets: dict[str, list[dict]] = {}
    for task in tasks:
        key = task.get("device") or "unknown_device"
        buckets.setdefault(key, []).append(task)
    selected: list[dict] = []
    for device, items in sorted(buckets.items()):
        picked = items[:per_device]
        selected.extend(picked)
        print(f"  device={device!r}: picked {len(picked)}/{len(items)}")
    return selected


def fetch_all_tasks(cfg: dict, limit: int = 5000) -> list[dict]:
    return fetch_pending_tasks(cfg, limit)


def build_result_record_index(cfg: dict) -> dict[str, str]:
    """Map task_record_id -> latest processing_results record_id."""
    table_id = cfg.get("table_ids", {}).get("processing_results")
    if not table_id:
        return {}
    tid_fid = PROCESSING_RESULT_FIELD_IDS["task_record_id"]
    index: dict[str, str] = {}
    page = None
    while True:
        kw = dict(
            base_token=cfg["results_base_token"], table_id=table_id,
            field_names=[tid_fid], limit=200,
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload.get("data", {})
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            task_id = row[0] if row else None
            if task_id:
                index[str(task_id)] = rid
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return index


def already_processed_task_ids(cfg: dict) -> set[str]:
    return set(build_result_record_index(cfg).keys())


def process_one_task(cfg: dict, task: dict, run_id: str, *, allow_synthetic_events: bool = False) -> dict | None:
    att = task["attachments"][0]
    file_token = att.get("file_token")
    fname = att.get("name", "raw")
    dl_dir = DOWNLOAD_ROOT / task["record_id"]
    local_path = download_attachment(
        cfg["task_base_token"], cfg["task_table_id"], task["record_id"], file_token, dl_dir,
    )

    device_label = task.get("device") or ""
    eeg_data = load_eeg_file(local_path)
    if eeg_data is None:
        return make_skipped_row(task, fname, "hard_fail: unsupported or empty EEG", run_id)

    paradigm = task["paradigm"][0] if task["paradigm"] else "unknown"
    if paradigm == "音频1":
        injection = inject_audio1_events(
            eeg_data,
            paradigm=paradigm,
            raw_filename=fname,
            task_meta=task.get("task_meta"),
            allow_synthetic_fallback=allow_synthetic_events,
        )
    elif paradigm == "频闪":
        injection = inject_flicker_events(
            eeg_data,
            paradigm=paradigm,
            raw_filename=fname,
            task_meta=task.get("task_meta"),
            allow_synthetic_fallback=allow_synthetic_events,
        )
    elif paradigm == "图片人房子狗":
        injection = inject_image_events(
            eeg_data,
            paradigm=paradigm,
            raw_filename=fname,
            task_meta=task.get("task_meta"),
            allow_synthetic_fallback=allow_synthetic_events,
        )
    else:
        injection = None
    if injection is not None:
        apply_injection_to_eeg(eeg_data, injection)

    empty_ch, device_meta = ensure_device_empty_channels(
        device_label, eeg_data.eeg_signal, eeg_data.channel_names,
    )
    result = process_eeg(eeg_data, preset_empty_channels=empty_ch)
    n_ch = len(eeg_data.channel_names)
    assert result["eeg_clean"].shape[0] == n_ch, "clean EEG channel count mismatch"
    paradigm_cfg = route_by_paradigm(task["paradigm"], DEFAULT_PARADIGMS)
    note_parts_pre: list[str] = []
    if injection is not None and injection.reason == "ok":
        log_name = injection.match.log_path.name if injection.match else "?"
        note_parts_pre.append(
            f"刺激日志匹配({log_name}, Δ{injection.match.delta_sec:.0f}s)"
            if injection.match
            else "刺激日志匹配"
        )
    elif injection is not None and injection.reason == "existing_events":
        note_parts_pre.append(f"已有event×{len(eeg_data.events)}")
    elif injection is not None and injection.reason == "synthetic_fallback":
        print(
            f"[SYNTHETIC_EVENTS] task={task['record_id']} subject={task.get('subject')} "
            f"paradigm={paradigm} file={fname} n={len(eeg_data.events)}",
            flush=True,
        )
    segmented, trial_labels, strategy_used = segment_trials(
        result["eeg_clean"], eeg_data.fs, paradigm_cfg, eeg_data.events,
    )
    assert segmented.shape[0] == n_ch, "segment channel count mismatch"

    subject = task["subject"] or "unknown"
    safe = lambda s: s.replace("/", "_")
    clean_name = f"{safe(subject)}_{safe(paradigm)}_clean.mat"
    clean_path = MAT_ROOT / run_id / clean_name
    meta_base = {
        "fs": eeg_data.fs,
        "channel_names": eeg_data.channel_names,
        "n_channels": n_ch,
        "montage_id": device_label or "unknown",
        "bad_channels": result["bad_channels"],
        "empty_acquisition_channels": empty_ch,
        "device_profile_source": device_meta.get("device_profile_source"),
        "interpolated_bad_channels": result["interpolated_bad_channels"],
        "interpolated_channel_names": result["interpolated_channel_names"],
        "amplitude_threshold_uv": result["amplitude_threshold_uv"],
        "amplitude_repair_method": result["amplitude_repair_method"],
        "bad_time_ratio_150uv": result["bad_time_ratio_150uv"],
        "correction": result["correction"],
        "qc": {"qc_score": result["qc_score"], "motion_ratio": result["motion_ratio"]},
        "paradigm": paradigm,
        "subject_id": subject,
        "segmentation_strategy": strategy_used,
        "window_sec": paradigm_cfg.get("window_sec"),
        "has_events": bool(eeg_data.events),
        "n_events": len(eeg_data.events),
    }
    save_clean_mat(clean_path, result["eeg_clean"], meta_base)

    grouping_key = paradigm_cfg.get("grouping_key")
    groups = group_segments_by_key(segmented, trial_labels, grouping_key)
    pattern = paradigm_cfg.get("output_naming_pattern", "{subject}_{paradigm}_segment.mat")
    segment_paths: list[str] = []
    feature_paths: list[str] = []
    segment_schemas: list[str] = []

    for group_key, (seg_arr, labels) in groups.items():
        group_kw = {
            "emotion": group_key if grouping_key == "emotion" else None,
            "freq": group_key if grouping_key == "flicker_freq" else None,
            "category": group_key if grouping_key == "category" else None,
            "group_value": group_key,
        }
        mat_name = format_segment_filename(pattern, subject=subject, paradigm=paradigm, **group_kw)
        mat_path = MAT_ROOT / run_id / mat_name
        seg_meta = {
            **meta_base,
            "n_trials": int(seg_arr.shape[1]),
            "trial_labels": labels,
            "group_key": grouping_key,
            "group_value": group_key if group_key != "all" else "",
        }
        save_segment_mat(mat_path, seg_arr, seg_meta)
        segment_paths.append(str(mat_path))

        feat_path: Path | None = None
        if seg_arr.shape[1] > 0:
            feat_path = feature_mat_path(mat_path)
            feat_payload = extract_features_per_trial(seg_arr, eeg_data.fs, labels)
            feat_payload["health"] = eeg_data.metadata.get("health", {})
            feat_payload["group_key"] = grouping_key
            feat_payload["group_value"] = group_key if group_key != "all" else ""
            feat_payload.update({
                k: result[k]
                for k in (
                    "processed_mean_abs_uv", "processed_median_abs_uv",
                    "processed_delta_ratio", "processed_delta_ratio_pct",
                )
            })
            save_features_mat(
                feat_path,
                feat_payload,
                meta={
                    "fs": eeg_data.fs,
                    "channel_names": eeg_data.channel_names,
                    "n_channels": n_ch,
                    "paradigm": paradigm,
                    "subject_id": subject,
                },
            )
            feature_paths.append(str(feat_path))
        segment_schemas.append(describe_output_triplet(None, mat_path, feat_path if seg_arr.shape[1] > 0 else None)["segment_schema"])

    primary_seg = segment_paths[0] if segment_paths else ""
    primary_feat = feature_paths[0] if feature_paths else ""
    review = build_review_flags(paradigm, segmented, result["bad_time_mask"], eeg_data.fs)

    erp_result: dict = {"status": "skip"}
    erp_plot_paths: list[str] = []
    if paradigm in ("频闪", "图片人房子狗") and eeg_data.events:
        erp_dir = MAT_ROOT / run_id / "erp_plots"
        erp_result = run_paradigm_erp(
            result["eeg_clean"],
            eeg_data.fs,
            eeg_data.channel_names,
            eeg_data.events,
            paradigm_cfg,
            subject=subject,
            paradigm=paradigm,
            output_dir=erp_dir,
        )
        erp_plot_paths = list(erp_result.get("plot_paths") or [])

    note_parts: list[str] = list(note_parts_pre)
    if injection is not None and injection.reason == "ok" and strategy_used == "trial_direct":
        note_parts.append(f"event×{len(eeg_data.events)}")
    if erp_result.get("status") == "ok":
        note_parts.append(format_erp_notes(erp_result))
    elif paradigm in ("频闪", "图片人房子狗") and not eeg_data.events:
        note_parts.append("无event/markers，ERP跳过")
    elif strategy_used == "trial_direct_fixed_window" and paradigm_cfg.get("segmentation_strategy") == "trial_direct":
        if injection is None or injection.reason not in ("ok", "existing_events", "synthetic_fallback"):
            note_parts.append("无event/markers，按9s不重叠试次切分")
    if len(segment_paths) > 1:
        note_parts.append(f"分段输出{len(segment_paths)}个MAT(按{grouping_key or '组'})")
    if result["interpolated_bad_channels"]:
        note_parts.append(
            "坏导已加权插值:" + ",".join(result["interpolated_channel_names"]),
        )
    if empty_ch:
        note_parts.append(f"空采集通道({device_meta.get('device_profile_source', 'detected')}):{','.join(empty_ch)}")
    if result["bad_time_ratio_150uv"] > 0:
        note_parts.append(
            f"窗口峰峰值>{result['amplitude_threshold_uv']:.0f}µV坏段线性修复({result['bad_time_ratio_150uv']:.1%})",
        )

    schema_triplet = describe_output_triplet(clean_path, primary_seg or None, primary_feat or None)
    if len(segment_schemas) > 1:
        schema_triplet["segment_schema"] = json.dumps(
            {"files": [json.loads(s) for s in segment_schemas if s]},
            ensure_ascii=False,
            separators=(",", ":"),
        )

    row = {
        "task_record_id": task["record_id"],
        "raw_file": fname,
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "processed_at": None,
        "correction_status": result["correction"]["correction_status"],
        "qc_score": result["qc_score"],
        "paradigm": paradigm,
        "subject_id": subject,
        "montage_id": device_label,
        "bad_channels": json.dumps(result["bad_channels"], ensure_ascii=False),
        "segment_path": primary_seg,
        "segment_paths": segment_paths,
        "clean_path": str(clean_path),
        "feature_path": primary_feat,
        "feature_paths": feature_paths,
        "review_recommended": json.dumps(review, ensure_ascii=False),
        "notes": "; ".join(note_parts),
        "bad_channels_list": result["bad_channels"],
        "n_channels": n_ch,
        "channel_names": list(eeg_data.channel_names),
        "task_meta": task.get("task_meta", {}),
        "processed_mean_abs_uv": result.get("processed_mean_abs_uv"),
        "processed_median_abs_uv": result.get("processed_median_abs_uv"),
        "processed_delta_ratio_pct": result.get("processed_delta_ratio_pct"),
        "erp_status": erp_result.get("status"),
        "erp_plot_paths": erp_plot_paths,
        **schema_triplet,
    }
    if injection is not None and injection.reason == "synthetic_fallback":
        row["_synthetic_events"] = True
    return row


def write_result(cfg: dict, row: dict, *, existing_record_id: str | None = None) -> str:
    table_id = cfg.get("table_ids", {}).get("processing_results")
    if not table_id:
        raise LarkCliError("processing_results table_id missing; run setup_feishu_tables.py")
    fields = to_result_row_by_id(row)
    if existing_record_id:
        record_id = update_record(cfg["results_base_token"], table_id, existing_record_id, fields)
        if not record_id:
            record_id = existing_record_id
    else:
        record_id = create_record(cfg["results_base_token"], table_id, fields)
        if not record_id:
            return ""
    att_fields = attachment_field_ids()
    seg_fid = att_fields.get("segment_attachment")
    clean_fid = att_fields.get("clean_attachment")
    feat_fid = att_fields.get("feature_attachment")
    base = cfg["results_base_token"]

    if existing_record_id:
        for fid in (seg_fid, clean_fid, feat_fid):
            if fid:
                clear_record_attachment_field(base, table_id, record_id, fid)

    def _upload_many(field_id: str | None, paths: list[str], *, max_count: int | None = None) -> int:
        """Clear field once, then upload each existing local file (no per-file append)."""
        existing = [p for p in paths if p and Path(p).exists()]
        if max_count is not None:
            existing = existing[:max_count]
        if not field_id or not existing:
            return 0
        upload_record_attachment(
            base, table_id, record_id, field_id, Path(existing[0]), replace=True,
        )
        for extra in existing[1:]:
            upload_record_attachment(
                base, table_id, record_id, field_id, Path(extra), replace=False,
            )
        return len(existing)

    seg_paths = row.get("segment_paths") or (
        [row["segment_path"]] if row.get("segment_path") else []
    )
    feat_paths = row.get("feature_paths") or (
        [row["feature_path"]] if row.get("feature_path") else []
    )
    budget = FEISHU_MAX_ATTACHMENTS_PER_RECORD
    clean_path = row.get("clean_path")
    if clean_fid and clean_path and Path(clean_path).exists():
        budget -= 1
    seg_cap = min(len(seg_paths), max(budget // 2, 1)) if seg_paths else 0
    feat_cap = min(len(feat_paths), max(budget - seg_cap, 0)) if feat_paths else 0
    if seg_cap + feat_cap > budget:
        feat_cap = max(budget - seg_cap, 0)
    n_seg = _upload_many(seg_fid, seg_paths, max_count=seg_cap or None)
    if clean_fid and clean_path and Path(clean_path).exists():
        upload_record_attachment(
            base, table_id, record_id, clean_fid, Path(clean_path), replace=True,
        )
    _upload_many(feat_fid, feat_paths, max_count=feat_cap or None)
    if n_seg < len(seg_paths) or feat_cap < len(feat_paths):
        print(
            f"[ATTACHMENT_CAP] record={record_id} uploaded seg={n_seg}/{len(seg_paths)} "
            f"feat={feat_cap}/{len(feat_paths)} (Feishu limit {FEISHU_MAX_ATTACHMENTS_PER_RECORD})",
            flush=True,
        )
    return record_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500, help="max task records to scan from Feishu")
    parser.add_argument("--all", action="store_true", help="process all pending (no per-device cap)")
    parser.add_argument(
        "--refill-all",
        action="store_true",
        help="reprocess every task with 原始数据连接 and update existing 处理结果 rows in place",
    )
    parser.add_argument(
        "--per-device", type=int, default=2,
        help="when not --all, take up to N files per 实验采集设备 (default 2)",
    )
    parser.add_argument(
        "--allow-synthetic-events",
        action="store_true",
        help="when stimulus logs fail, inject evenly-spaced synthetic events (logged to console only)",
    )
    args = parser.parse_args()

    os.chdir(ROOT)
    ensure_dirs()
    cfg = load_config()
    run_id = make_run_id()
    result_index = build_result_record_index(cfg) if args.refill_all else {}

    if args.refill_all:
        tasks = fetch_all_tasks(cfg, max(args.limit, 5000))
        print(f"Mode: refill-all ({len(tasks)} tasks, {len(result_index)} existing result rows)")
    else:
        done_ids = already_processed_task_ids(cfg)
        candidates = [t for t in fetch_pending_tasks(cfg, args.limit) if t["record_id"] not in done_ids]
        if args.all:
            tasks = candidates
            print(f"Mode: all pending ({len(tasks)} files)")
        else:
            print(f"Mode: per-device sample (max {args.per_device} per device)")
            tasks = select_per_device(candidates, args.per_device)
            print(f"Selected {len(tasks)} files across devices")

    batch_records: list[dict] = []
    skipped_hard: list[tuple[str, str]] = []
    synthetic_used: list[dict] = []

    for task in tasks:
        fname = (task["attachments"][0].get("name") or "raw") if task.get("attachments") else "raw"
        try:
            row = process_one_task(cfg, task, run_id, allow_synthetic_events=args.allow_synthetic_events)
        except Exception as exc:
            row = make_skipped_row(task, fname, str(exc), run_id)
            skipped_hard.append((task["record_id"], str(exc)))
        if row is None:
            continue
        if row.get("correction_status") == "skipped":
            skipped_hard.append((row["task_record_id"], row.get("notes", "")))
        existing_rid = result_index.get(task["record_id"]) if args.refill_all else None
        write_result(cfg, row, existing_record_id=existing_rid)
        batch_records.append(row)
        if row.get("_synthetic_events"):
            synthetic_used.append({
                "task_record_id": row["task_record_id"],
                "subject_id": row.get("subject_id"),
                "paradigm": row.get("paradigm"),
                "raw_file": row.get("raw_file"),
            })

    baseline = None
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    batch_report = validate_batch_statistics(batch_records, baseline)
    review_count = sum(len(json.loads(r.get("review_recommended", "[]"))) for r in batch_records)

    print("\n=== BATCH SUMMARY ===")
    print(f"processed: {len(batch_records)}")
    status_dist = {}
    for r in batch_records:
        s = r.get("correction_status", "unknown")
        status_dist[s] = status_dist.get(s, 0) + 1
    print(f"correction_status: {status_dist}")
    print(f"batch_anomaly: {batch_report.get('is_anomalous_batch')}")
    if batch_report.get("anomalies"):
        print(f"anomalies: {batch_report['anomalies']}")
    print(f"review_items: {review_count}")
    print(f"hard_skipped: {len(skipped_hard)}")
    for name, reason in skipped_hard:
        print(f"  - {name}: {reason}")
    if synthetic_used:
        print(f"\n=== SYNTHETIC EVENTS (console only, not in Feishu notes) ===")
        print(f"count: {len(synthetic_used)}")
        for s in synthetic_used:
            print(f"  - {s['task_record_id']} {s['subject_id']}/{s['paradigm']} {s['raw_file']}")

    if batch_records:
        baseline_out = {
            "status_ratio": batch_report["summary"].get("status_ratio", {}),
            "created_from_run": baseline.get("created_from_run", run_id) if baseline else run_id,
            "updated_from_run": run_id,
        }
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(json.dumps(baseline_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"historical_baseline written: {BASELINE_PATH}")

    if batch_report.get("is_anomalous_batch"):
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
