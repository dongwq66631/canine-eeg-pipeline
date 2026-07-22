"""Local-folder EEG processing — same V13 steps as run_batch, without Feishu."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from canine_eeg.device import ensure_device_empty_channels
from canine_eeg.erp_analysis import format_erp_notes, run_paradigm_erp
from canine_eeg.output import (
    DEFAULT_PARADIGMS,
    cross_trial_artifact_consistency_check,
    extract_features_per_trial,
    group_segments_by_key,
    make_run_id,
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

from loaders import load_eeg
from channels import apply_to_eegdata, remap_channel_list, reorder_2d, reorder_3d
from events import IMAGE_CATEGORIES, apply_embedded_events, is_vep3_paradigm
from naming import (
    file_stem,
    output_clean_name,
    output_feature_name,
    output_loaded_name,
    output_segment_name,
    task_from_feishu,
    task_from_path,
)
from scoring import SCORING_CRITERIA, build_qc_breakdown, score_clean_eeg

PIPELINE_VERSION = "local_folder_v2"


def _local_paradigm_cfg(paradigm: str, base: dict) -> dict:
    """本地有线数据：图片 ERP -200~+800ms；vep3 按物种×情绪 1.5s 试次窗。"""
    from events import VEP3_GROUPS, is_vep3_paradigm

    cfg = dict(base)
    if paradigm == "图片人房子狗":
        erp = dict(cfg.get("erp_analysis") or {})
        erp.update({
            "enabled": True,
            "strategy": "erp_locked",
            "epoch_pre_sec": 0.2,
            "epoch_post_sec": 0.8,
            "baseline": (-0.2, 0.0),
            "categories": list(IMAGE_CATEGORIES),
            "grouping_key": "category",
            "peaks": ["P100", "N100"],
            "p100_window_ms": (60, 120),
            "n100_window_ms": (80, 150),
        })
        cfg["erp_analysis"] = erp
        cfg["grouping_key"] = "category"
    elif is_vep3_paradigm(paradigm):
        # vep3.py: STIM_DUR=1.5s，按 human/dog × emotion 六组分段 + ERP
        cfg["segmentation_strategy"] = "trial_direct"
        cfg["window_sec"] = 1.5
        cfg["grouping_key"] = "emotion"
        erp = dict(cfg.get("erp_analysis") or {})
        erp.update({
            "enabled": True,
            "strategy": "erp_locked",
            "epoch_pre_sec": 0.2,
            "epoch_post_sec": 0.8,
            "baseline": (-0.2, 0.0),
            "categories": list(VEP3_GROUPS),
            "grouping_key": "emotion",
            "peaks": ["P100", "N100"],
            "p100_window_ms": (60, 120),
            "n100_window_ms": (80, 150),
        })
        cfg["erp_analysis"] = erp
    elif paradigm in ("音频1", "音频2-换新素材", "音频2", "视频"):
        cfg["grouping_key"] = "emotion"
        cfg["segmentation_strategy"] = "trial_direct"
        cfg["window_sec"] = float(cfg.get("window_sec") or 9.0)
    elif paradigm == "频闪":
        cfg["grouping_key"] = "flicker_freq"
    elif paradigm in ("睡觉", "睡眠静息", "吃饭静息", "叫名字静息"):
        cfg["grouping_key"] = None
        cfg["segmentation_strategy"] = "trial_direct"
        cfg["window_sec"] = float(cfg.get("window_sec") or 9.0)
    return cfg


def _inject_events(
    eeg_data: Any,
    paradigm: str,
    fname: str,
    task: dict,
    cfg: dict,
    *,
    allow_synthetic_events: bool,
) -> Any | None:
    """优先内嵌 marker（有线）；vep2 走 S+R 配对；不足时再走外部刺激日志。"""
    source_path = task.get("task_meta", {}).get("source_path")
    embedded, emb_reason, vep2_trials = apply_embedded_events(
        eeg_data, paradigm, cfg, source_path=Path(source_path) if source_path else None,
    )
    if vep2_trials:
        eeg_data.metadata = dict(getattr(eeg_data, "metadata", {}) or {})
        if emb_reason == "vep1_rs_paired":
            eeg_data.metadata["vep1_pairing"] = vep2_trials
        else:
            eeg_data.metadata["vep2_pairing"] = vep2_trials
    use_embedded = cfg.get("prefer_embedded_events", True) and embedded

    if use_embedded and paradigm == "频闪":
        freqs = {e[1] for e in embedded}
        if len(embedded) >= 1 and len(freqs) >= 1:
            eeg_data.events = embedded
            from canine_eeg.stimulus_log import InjectedEvents
            return InjectedEvents(events=embedded, match=None, reason=emb_reason)

    if use_embedded and paradigm == "图片人房子狗":
        if len(embedded) >= 1:
            eeg_data.events = embedded
            from canine_eeg.stimulus_log import InjectedEvents
            return InjectedEvents(events=embedded, match=None, reason=emb_reason)

    if use_embedded and paradigm == "音频1":
        emos = {e[1] for e in embedded}
        if len(embedded) >= 1 and len(emos) >= 1:
            eeg_data.events = embedded
            from canine_eeg.stimulus_log import InjectedEvents
            return InjectedEvents(events=embedded, match=None, reason=emb_reason)

    if use_embedded and paradigm in ("音频2-换新素材", "音频2", "视频"):
        emos = {e[1] for e in embedded}
        if len(embedded) >= 1 and len(emos) >= 1:
            eeg_data.events = embedded
            from canine_eeg.stimulus_log import InjectedEvents
            return InjectedEvents(events=embedded, match=None, reason=emb_reason)

    if use_embedded and is_vep3_paradigm(paradigm):
        emos = {e[1] for e in embedded}
        if len(embedded) >= 1 and len(emos) >= 1:
            eeg_data.events = embedded
            from canine_eeg.stimulus_log import InjectedEvents
            return InjectedEvents(events=embedded, match=None, reason=emb_reason)

    task_meta = task.get("task_meta")
    if paradigm in ("音频1", "音频2-换新素材", "音频2", "视频"):
        return inject_audio1_events(
            eeg_data,
            paradigm="音频1",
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


def _build_review_flags(paradigm: str, segmented, bad_time, fs: float) -> list[dict]:
    if segmented.shape[1] < 3 or paradigm in ("静息", "unknown", ""):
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


def process_one_file(
    path: Path,
    out_dir: Path,
    cfg: dict,
    *,
    allow_synthetic_events: bool | None = None,
    task: dict | None = None,
) -> dict:
    """Load → preprocess → segment → features → MAT; returns summary row."""
    if task is None:
        task = task_from_path(path, cfg)
    paradigm = task["paradigm"][0]
    subject = task["subject"]
    stem = task["safe_stem"]
    emotion_file = task["emotion_file"]
    fname = path.name
    device_label = task.get("device") or "local"
    loader_order = cfg.get("loader_priority")

    eeg_data = load_eeg(
        path,
        loader_order=loader_order,
        loader_kwargs={"skip_channels": cfg.get("skip_channels")},
    )
    if eeg_data is None:
        return {
            "source": str(path),
            "stem": stem,
            "subject": subject,
            "paradigm": paradigm,
            "status": "skipped",
            "reason": "unsupported or empty EEG",
        }

    apply_to_eegdata(eeg_data)

    loaded_path = out_dir / output_loaded_name(stem)
    save_loaded_mat(
        loaded_path,
        eeg_data.eeg_signal,
        {
            "fs": eeg_data.fs,
            "channel_names": eeg_data.channel_names,
            "n_channels": len(eeg_data.channel_names),
            "montage_id": device_label,
            "raw_file": fname,
            "source_format": eeg_data.metadata.get("source_format"),
            "paradigm": paradigm,
            "subject_id": subject,
            "pipeline": PIPELINE_VERSION,
            "stage": "loaded",
            "n_events": len(eeg_data.events),
        },
    )

    synth = cfg.get("allow_synthetic_events") if allow_synthetic_events is None else allow_synthetic_events
    injection = _inject_events(eeg_data, paradigm, fname, task, cfg, allow_synthetic_events=bool(synth))
    if injection is not None:
        apply_injection_to_eeg(eeg_data, injection)

    vep2_pairing = (getattr(eeg_data, "metadata", {}) or {}).get("vep2_pairing")
    if vep2_pairing:
        pair_path = out_dir / f"{stem}_vep2_pairing.json"
        pair_path.write_text(
            json.dumps(vep2_pairing, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    vep1_pairing = (getattr(eeg_data, "metadata", {}) or {}).get("vep1_pairing")
    if vep1_pairing:
        pair_path = out_dir / f"{stem}_vep1_pairing.json"
        pair_path.write_text(
            json.dumps(vep1_pairing, ensure_ascii=False, indent=2), encoding="utf-8",
        )

    empty_ch, device_meta = ensure_device_empty_channels(
        device_label, eeg_data.eeg_signal, eeg_data.channel_names,
    )
    result = process_eeg(eeg_data, preset_empty_channels=empty_ch)
    n_ch = len(eeg_data.channel_names)
    bad_channels = remap_channel_list(result["bad_channels"], eeg_data.channel_names)
    result["bad_channels"] = bad_channels

    eeg_clean, ch_names = reorder_2d(result["eeg_clean"], eeg_data.channel_names)
    result["eeg_clean"] = eeg_clean
    eeg_data.channel_names = ch_names

    paradigm_cfg = _local_paradigm_cfg(paradigm, route_by_paradigm(task["paradigm"], DEFAULT_PARADIGMS))
    segmented, trial_labels, strategy_used = segment_trials(
        result["eeg_clean"], eeg_data.fs, paradigm_cfg, eeg_data.events,
    )
    segmented, _ = reorder_3d(segmented, eeg_data.channel_names)

    clean_path = out_dir / output_clean_name(stem)
    meta_base = {
        "fs": eeg_data.fs,
        "channel_names": eeg_data.channel_names,
        "n_channels": n_ch,
        "montage_id": device_label,
        "bad_channels": bad_channels,
        "empty_acquisition_channels": empty_ch,
        "device_profile_source": device_meta.get("device_profile_source"),
        "interpolated_bad_channels": result["interpolated_bad_channels"],
        "interpolated_channel_names": result["interpolated_channel_names"],
        "amplitude_threshold_uv": result["amplitude_threshold_uv"],
        "amplitude_repair_method": result["amplitude_repair_method"],
        "bad_time_ratio_150uv": result["bad_time_ratio_150uv"],
        "correction": result["correction"],
        "qc": {
            "qc_score": result["qc_score"],
            "motion_ratio": result["motion_ratio"],
            "residual_motion_ratio": result.get("residual_motion_ratio"),
            "raw_motion_ratio": result.get("raw_motion_ratio"),
            "accel_motion_ratio": result.get("accel_motion_ratio"),
            "interpolated_ratio": result.get("interpolated_ratio"),
        },
        "paradigm": paradigm,
        "subject_id": subject,
        "segmentation_strategy": strategy_used,
        "window_sec": paradigm_cfg.get("window_sec"),
        "has_events": bool(eeg_data.events),
        "n_events": len(eeg_data.events),
        "raw_file": fname,
        "loaded_path": str(loaded_path),
    }
    save_clean_mat(clean_path, result["eeg_clean"], meta_base)

    clean_scoring = score_clean_eeg(
        result["eeg_clean"], eeg_data.fs, eeg_data.channel_names,
        amplitude_threshold_uv=result.get("amplitude_threshold_uv", 150.0),
        known_bad_channels=bad_channels,
        correction_status=result.get("correction", {}).get("correction_status", "pass"),
        snr_db=result.get("snr_db", 10.0),
        motion_ratio=float(result.get("motion_ratio", 0.0)),
        paradigm=paradigm,
        interpolated_ratio=float(result.get("interpolated_ratio", 0.0)),
    )
    clean_scoring["raw_motion_ratio"] = round(float(result.get("raw_motion_ratio", 0.0)), 4)
    clean_scoring["raw_motion_ratio_pct"] = round(float(result.get("raw_motion_ratio", 0.0)) * 100, 2)
    clean_scoring["residual_motion_ratio"] = round(float(result.get("residual_motion_ratio", 0.0)), 4)
    clean_scoring["residual_motion_ratio_pct"] = round(float(result.get("residual_motion_ratio", 0.0)) * 100, 2)
    clean_scoring["accel_motion_ratio"] = round(float(result.get("accel_motion_ratio", 0.0)), 4)
    clean_scoring["accel_motion_ratio_pct"] = round(float(result.get("accel_motion_ratio", 0.0)) * 100, 2)
    clean_scoring["interpolated_ratio"] = round(float(result.get("interpolated_ratio", 0.0)), 4)
    clean_scoring["interpolated_ratio_pct"] = round(float(result.get("interpolated_ratio", 0.0)) * 100, 2)
    clean_scoring["imu_channels"] = list(getattr(eeg_data, "imu_channel_names", []) or [])

    grouping_key = paradigm_cfg.get("grouping_key")
    groups = group_segments_by_key(segmented, trial_labels, grouping_key)
    segment_paths: list[str] = []
    feature_paths: list[str] = []

    for group_key, (seg_arr, labels) in groups.items():
        seg_name = output_segment_name(stem, group_key, emotion_file=emotion_file)
        seg_path = out_dir / seg_name
        seg_meta = {
            **meta_base,
            "group_key": grouping_key,
            "group_value": group_key,
            "trial_labels": labels,
            "n_trials": int(seg_arr.shape[1]),
        }
        save_segment_mat(seg_path, seg_arr, seg_meta)
        segment_paths.append(str(seg_path))

        feat_name = output_feature_name(seg_name)
        feat_path = out_dir / feat_name
        feat_payload = extract_features_per_trial(seg_arr, eeg_data.fs, labels)
        feat_payload.update({
            "group_key": grouping_key,
            "group_value": group_key,
            "processed_mean_abs_uv": result.get("processed_mean_abs_uv"),
            "processed_median_abs_uv": result.get("processed_median_abs_uv"),
            "processed_delta_ratio": result.get("processed_delta_ratio"),
            "processed_delta_ratio_pct": result.get("processed_delta_ratio_pct"),
        })
        save_features_mat(feat_path, feat_payload, meta={"segment_path": str(seg_path)})
        feature_paths.append(str(feat_path))

    erp_summary = None
    if paradigm_cfg.get("erp_analysis", {}).get("enabled") and eeg_data.events:
        erp_dir = out_dir / "erp_plots" / stem
        erp_summary = run_paradigm_erp(
            result["eeg_clean"],
            eeg_data.fs,
            eeg_data.channel_names,
            eeg_data.events,
            paradigm_cfg,
            subject=subject,
            paradigm=paradigm,
            output_dir=erp_dir,
        )

    review_flags = _build_review_flags(paradigm, segmented, result["bad_time_mask"], eeg_data.fs)
    qc_breakdown = build_qc_breakdown(result, n_channels=n_ch)
    notes: list[str] = []
    if injection is not None and injection.reason == "ok":
        log_name = injection.match.log_path.name if injection.match else "?"
        notes.append(f"刺激日志匹配({log_name})")
    elif injection is not None and injection.reason in (
        "existing_events",
        "embedded_flicker_markers",
        "embedded_image_markers",
        "embedded_audio_markers",
        "embedded_vep3_markers",
        "vep1_rs_paired",
        "vep2_rs_paired",
    ):
        note = f"内嵌event×{len(eeg_data.events)}({injection.reason})"
        meta = getattr(eeg_data, "metadata", {}) or {}
        if injection.reason == "vep1_rs_paired":
            trials = meta.get("vep1_pairing") or []
            freqs = sorted({t.get("flicker_freq") for t in trials if t.get("flicker_freq")})
            note += f"; 配对{len(trials)}; 频率Hz={','.join(freqs)}"
        elif injection.reason == "vep2_rs_paired":
            trials = meta.get("vep2_pairing") or []
            cats = sorted({t.get("category") for t in trials if t.get("category")})
            note += f"; 配对{len(trials)}; 类别={','.join(cats)}"
        elif injection.reason == "embedded_vep3_markers":
            groups = sorted({str(e[1]) for e in (eeg_data.events or [])})
            note += f"; 组别={','.join(groups)}"
        notes.append(note)
    if strategy_used == "trial_direct_fixed_window":
        notes.append("无有效event，9s滑窗分段")
    if erp_summary:
        notes.append(format_erp_notes(erp_summary))

    if clean_scoring.get("exclude_recommended"):
        reason = clean_scoring.get("non_eeg_reason") or "疑似非EEG"
        notes.append(f"建议剔除({reason})")

    row = {
        "source": str(path),
        "stem": stem,
        "subject": subject,
        "paradigm": paradigm,
        "feishu_record_id": (task.get("task_meta") or {}).get("feishu_record_id"),
        "emotion_file": emotion_file,
        "status": result["correction"]["correction_status"],
        "qc_score": result["qc_score"],
        "qc_breakdown": qc_breakdown,
        "clean_scoring": clean_scoring,
        "exclude_recommended": clean_scoring.get("exclude_recommended", False),
        "non_eeg_flags": clean_scoring.get("non_eeg_flags", []),
        "non_eeg_reason": clean_scoring.get("non_eeg_reason"),
        "n_channels": n_ch,
        "fs": eeg_data.fs,
        "channel_names": eeg_data.channel_names,
        "bad_channels": bad_channels,
        "n_events": len(eeg_data.events),
        "segmentation_strategy": strategy_used,
        "n_trials": int(segmented.shape[1]),
        "n_segment_files": len(segment_paths),
        "loaded_path": str(loaded_path),
        "clean_path": str(clean_path),
        "segment_paths": segment_paths,
        "feature_paths": feature_paths,
        "erp_status": (erp_summary or {}).get("status"),
        "review_flags": review_flags,
        "notes": "; ".join(notes),
        "schema": describe_output_triplet(
            clean_path,
            segment_paths[0] if segment_paths else None,
            feature_paths[0] if feature_paths else None,
        ),
        "bad_channel_diagnosis": result.get("bad_channel_diagnosis"),
    }
    return row


def run_paths(
    files: list[Path],
    output_root: Path,
    cfg: dict,
    *,
    run_id: str | None = None,
    allow_synthetic_events: bool | None = None,
    task_by_path: dict[str, dict] | None = None,
) -> dict:
    run_id = run_id or make_run_id()
    out_dir = output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    bad_ch_records: list[dict] = []
    task_by_path = task_by_path or {}
    for path in files:
        print(f"Processing: {path.name}", flush=True)
        try:
            task = task_by_path.get(str(path.resolve()))
            row = process_one_file(
                path,
                out_dir,
                cfg,
                allow_synthetic_events=allow_synthetic_events,
                task=task,
            )
        except Exception as exc:
            row = {
                "source": str(path),
                "stem": file_stem(path),
                "status": "error",
                "reason": str(exc),
            }
            print(f"  ERROR: {exc}", flush=True)
        diag = row.pop("bad_channel_diagnosis", None)
        if diag:
            bad_ch_records.append({
                "stem": row.get("stem"),
                "source": row.get("source"),
                "paradigm": row.get("paradigm"),
                "status": row.get("status"),
                "fs": row.get("fs"),
                **diag,
            })
        rows.append(row)
        grade = row.get("grade", "-")
        clean = row.get("clean_scoring") or {}
        print(
            f"  -> {row.get('status', '?')} | clean_qc={clean.get('qc_score', '-')} ({clean.get('grade', '-')}) "
            f"| exclude={'Y' if row.get('exclude_recommended') else 'N'} "
            f"| bad_seg={clean.get('bad_segment_ratio_pct', '-')}% "
            f"motion={clean.get('motion_ratio_pct', '-')}% "
            f"amp={clean.get('median_abs_uv', '-')}µV "
            f"| trials={row.get('n_trials', '-')} | {row.get('notes', '')}",
            flush=True,
        )

    input_label = str(files[0].parent) if len(files) == 1 else str(output_root)
    summary = {
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "input_dir": input_label,
        "output_dir": str(out_dir),
        "n_files": len(files),
        "n_ok": sum(1 for r in rows if r.get("status") not in ("skipped", "error")),
        "n_exclude_recommended": sum(1 for r in rows if r.get("exclude_recommended")),
        "scoring_criteria": SCORING_CRITERIA,
        "records": rows,
    }
    summary_path = out_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bad_ch_diag = {
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "input_dir": input_label,
        "output_dir": str(out_dir),
        "criteria": bad_ch_records[0]["criteria"] if bad_ch_records else {},
        "records": [{k: v for k, v in rec.items() if k != "criteria"} for rec in bad_ch_records],
    }
    diag_path = out_dir / "bad_channel_diagnosis.json"
    if bad_ch_records:
        diag_path.write_text(json.dumps(bad_ch_diag, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nDone. {summary['n_ok']}/{summary['n_files']} files processed.")
    print(f"Summary: {summary_path}")
    if bad_ch_records:
        print(f"Bad-channel diagnosis: {diag_path}")
    return summary


def run_folder(
    input_dir: Path,
    output_root: Path,
    cfg: dict,
    *,
    run_id: str | None = None,
    allow_synthetic_events: bool | None = None,
) -> dict:
    from loaders import discover_entry_files

    files = discover_entry_files(input_dir, recursive=bool(cfg.get("recursive")))
    return run_paths(
        files,
        output_root,
        cfg,
        run_id=run_id,
        allow_synthetic_events=allow_synthetic_events,
    )
