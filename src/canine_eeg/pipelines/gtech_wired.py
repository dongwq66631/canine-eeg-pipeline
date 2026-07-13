"""gtech wired research (Smarting HDF5) EEG pipeline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from canine_eeg.config import DOWNLOAD_ROOT, MAT_ROOT
from canine_eeg.device import ensure_device_empty_channels
from canine_eeg.erp_analysis import format_erp_notes, run_paradigm_erp
from canine_eeg.feishu_client import download_attachment
from canine_eeg.load import load_eeg_file
from canine_eeg.naming import gtech_clean_name, gtech_loaded_name, gtech_segment_name
from canine_eeg.output import (
    DEFAULT_PARADIGMS,
    cross_trial_artifact_consistency_check,
    extract_features_per_trial,
    feature_mat_path,
    group_segments_by_key,
    route_by_paradigm,
    save_clean_mat,
    save_features_mat,
    save_loaded_mat,
    save_segment_mat,
    segment_trials,
)
from canine_eeg.process import process_eeg
from canine_eeg.schema_report import describe_output_triplet
from canine_eeg.stimulus_log import apply_injection_to_eeg, inject_audio1_events
from canine_eeg.stimulus_log_flicker import inject_flicker_events
from canine_eeg.stimulus_log_image import inject_image_events

PIPELINE_VERSION = "gtech_wired_v1"


def _make_skipped_row(task: dict, fname: str, reason: str, run_id: str) -> dict:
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
        "loaded_path": "",
        "review_recommended": "[]",
        "notes": reason,
        "n_channels": None,
        "channel_names": [],
        "task_meta": task.get("task_meta", {}),
    }


def _build_review_flags(paradigm: str, segmented: np.ndarray, bad_time: np.ndarray, fs: float) -> list[dict]:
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


def _inject_events(
    eeg_data: Any,
    paradigm: str,
    fname: str,
    task: dict,
    *,
    allow_synthetic_events: bool,
) -> Any | None:
    task_meta = task.get("task_meta")
    if paradigm == "音频1":
        return inject_audio1_events(
            eeg_data,
            paradigm=paradigm,
            raw_filename=fname,
            task_meta=task_meta,
            allow_synthetic_fallback=allow_synthetic_events,
        )
    if paradigm == "频闪":
        return inject_flicker_events(
            eeg_data,
            paradigm=paradigm,
            raw_filename=fname,
            task_meta=task_meta,
            allow_synthetic_fallback=allow_synthetic_events,
        )
    if paradigm == "图片人房子狗":
        return inject_image_events(
            eeg_data,
            paradigm=paradigm,
            raw_filename=fname,
            task_meta=task_meta,
            allow_synthetic_fallback=allow_synthetic_events,
        )
    return None


def process_gtech_task(
    cfg: dict,
    task: dict,
    run_id: str,
    *,
    allow_synthetic_events: bool = False,
) -> dict | None:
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
        return _make_skipped_row(task, fname, "hard_fail: unsupported or empty EEG", run_id)

    paradigm = task["paradigm"][0] if task["paradigm"] else "unknown"
    subject = task["subject"] or "unknown"
    out_dir = MAT_ROOT / run_id

    loaded_name = gtech_loaded_name(fname)
    loaded_path = out_dir / loaded_name
    loaded_meta = {
        "fs": eeg_data.fs,
        "channel_names": eeg_data.channel_names,
        "n_channels": len(eeg_data.channel_names),
        "montage_id": device_label or "gtech_wired",
        "raw_file": fname,
        "format": eeg_data.metadata.get("format"),
        "paradigm": paradigm,
        "subject_id": subject,
        "pipeline": PIPELINE_VERSION,
        "stage": "loaded",
    }
    save_loaded_mat(loaded_path, eeg_data.eeg_signal, loaded_meta)

    injection = _inject_events(
        eeg_data, paradigm, fname, task, allow_synthetic_events=allow_synthetic_events,
    )
    if injection is not None:
        apply_injection_to_eeg(eeg_data, injection)

    empty_ch, device_meta = ensure_device_empty_channels(
        device_label, eeg_data.eeg_signal, eeg_data.channel_names,
    )
    result = process_eeg(eeg_data, preset_empty_channels=empty_ch)
    n_ch = len(eeg_data.channel_names)
    assert result["eeg_clean"].shape[0] == n_ch, "clean EEG channel count mismatch"

    paradigm_cfg = route_by_paradigm(task["paradigm"], DEFAULT_PARADIGMS)
    note_parts_pre: list[str] = [f"loaded:{loaded_name}"]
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
            f"[SYNTHETIC_EVENTS] task={task['record_id']} subject={subject} "
            f"paradigm={paradigm} file={fname} n={len(eeg_data.events)}",
            flush=True,
        )

    segmented, trial_labels, strategy_used = segment_trials(
        result["eeg_clean"], eeg_data.fs, paradigm_cfg, eeg_data.events,
    )
    assert segmented.shape[0] == n_ch, "segment channel count mismatch"

    clean_name = gtech_clean_name(fname)
    clean_path = out_dir / clean_name
    meta_base = {
        "fs": eeg_data.fs,
        "channel_names": eeg_data.channel_names,
        "n_channels": n_ch,
        "montage_id": device_label or "gtech_wired",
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
        "raw_file": fname,
        "segmentation_strategy": strategy_used,
        "window_sec": paradigm_cfg.get("window_sec"),
        "has_events": bool(eeg_data.events),
        "n_events": len(eeg_data.events),
        "pipeline": PIPELINE_VERSION,
        "stage": "clean",
    }
    save_clean_mat(clean_path, result["eeg_clean"], meta_base)

    grouping_key = paradigm_cfg.get("grouping_key")
    groups = group_segments_by_key(segmented, trial_labels, grouping_key)
    segment_paths: list[str] = []
    feature_paths: list[str] = []
    segment_schemas: list[str] = []

    for group_key, (seg_arr, labels) in groups.items():
        group_label = group_key if group_key not in ("", "all") else None
        mat_name = gtech_segment_name(fname, group_label)
        mat_path = out_dir / mat_name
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
                    "raw_file": fname,
                    "pipeline": PIPELINE_VERSION,
                },
            )
            feature_paths.append(str(feat_path))
        segment_schemas.append(
            describe_output_triplet(None, mat_path, feat_path if seg_arr.shape[1] > 0 else None)["segment_schema"],
        )

    primary_seg = segment_paths[0] if segment_paths else ""
    primary_feat = feature_paths[0] if feature_paths else ""
    review = _build_review_flags(paradigm, segmented, result["bad_time_mask"], eeg_data.fs)

    erp_result: dict = {"status": "skip"}
    erp_plot_paths: list[str] = []
    if paradigm in ("频闪", "图片人房子狗") and eeg_data.events:
        erp_dir = out_dir / "erp_plots"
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
        "loaded_path": str(loaded_path),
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
