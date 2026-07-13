"""Map internal pipeline keys to Chinese Feishu result-table field names."""
from __future__ import annotations

CORRECTION_STATUS_ZH = {
    "pass": "通过",
    "partial": "部分校正",
    "degraded_raw_fallback": "降级保留原信号",
    "skipped": "跳过",
}

# 处理结果表字段 ID（tbl7iiydZydqKVYk）；新增列跑 add_result_fields.py 后更新
PROCESSING_RESULT_FIELD_IDS: dict[str, str] = {
    "task_record_id": "fldbH5zS8O",
    "raw_file": "fldLwp5Gc8",
    "run_id": "fld0HWALgr",
    "pipeline_version": "fldaANt1lo",
    "correction_status": "fldcj3jmLr",
    "qc_score": "fldIJAac7x",
    "paradigm": "fld0YYKvnJ",
    "subject_id": "fld1BJrMyV",
    "montage_id": "fldhF4ygKj",
    "bad_channels": "fldJmfrwvz",
    "review_recommended": "fldZbVUewx",
    "notes": "fldIXVEICQ",
    # 实验记录镜像列
    "date": "fldJXW1q71",
    "experiment_purpose": "fldM6NkUjw",
    "electrode": "flddT8WjA5",
    "conductive_paste": "fldorawY3Z",
    "acquisition_software": "fld4g4frss",
    "segment_attachment": "fldHTW7kmn",
    "clean_attachment": "fldst095bp",
    "feature_attachment": "fldAe1QmQ3",
    "processed_mean_abs_uv": "fldKf04CbK",
    "processed_median_abs_uv": "fldOMIZpKJ",
    "processed_delta_ratio_pct": "fldR3yUQC6",
    "clean_schema": "fldxPH0IxM",
    "segment_schema": "fldNlaRplJ",
    "feature_schema": "fldzUHTaVH",
}

TASK_META_KEY_MAP = {
    "日期": "date",
    "实验目的": "experiment_purpose",
    "实验用电极": "electrode",
    "是否需要加涂导电膏？": "conductive_paste",
    "数据采集软件（注意表明版本号）": "acquisition_software",
}

SEGMENTATION_STRATEGY_ZH = {
    "sliding_window": "滑动窗口",
    "trial_direct": "按试次",
    "flicker_window_average": "频闪窗口平均",
    "erp_locked": "ERP锁定",
}


def _cell_text(val) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        if val and isinstance(val[0], dict):
            return ", ".join(str(v.get("name", v)) for v in val)
        return ", ".join(str(v) for v in val)
    return str(val)


def to_result_row(row: dict) -> dict:
    status = row.get("correction_status", "")
    out = {
        "task_record_id": row.get("task_record_id", ""),
        "raw_file": row.get("raw_file", ""),
        "run_id": row.get("run_id", ""),
        "pipeline_version": row.get("pipeline_version", ""),
        "correction_status": CORRECTION_STATUS_ZH.get(status, status),
        "qc_score": row.get("qc_score"),
        "paradigm": row.get("paradigm", ""),
        "subject_id": row.get("subject_id", ""),
        "montage_id": row.get("montage_id", ""),
        "bad_channels": row.get("bad_channels", ""),
        "review_recommended": row.get("review_recommended", ""),
        "notes": row.get("notes", ""),
        "processed_mean_abs_uv": row.get("processed_mean_abs_uv"),
        "processed_median_abs_uv": row.get("processed_median_abs_uv"),
        "processed_delta_ratio_pct": row.get("processed_delta_ratio_pct"),
        "clean_schema": row.get("clean_schema", ""),
        "segment_schema": row.get("segment_schema", ""),
        "feature_schema": row.get("feature_schema", ""),
    }
    meta = row.get("task_meta") or {}
    for cn, key in TASK_META_KEY_MAP.items():
        if cn in meta:
            out[key] = _cell_text(meta[cn])
    if meta.get("日期"):
        out["date"] = _cell_text(meta["日期"])
    return out


def to_result_row_by_id(row: dict) -> dict:
    mapped = to_result_row(row)
    out: dict = {}
    for key, val in mapped.items():
        if val is None or val == "":
            continue
        fid = PROCESSING_RESULT_FIELD_IDS.get(key)
        if not fid or fid.endswith("_FIELD_ID"):
            continue
        out[fid] = val
    return out


def attachment_field_ids() -> dict[str, str]:
    out: dict[str, str] = {}
    for k in ("segment_attachment", "clean_attachment", "feature_attachment"):
        fid = PROCESSING_RESULT_FIELD_IDS.get(k, "")
        if fid and not fid.endswith("_FIELD_ID"):
            out[k] = fid
    return out


def to_paradigm_row(label: str, spec: dict) -> dict:
    strategy = spec.get("segmentation_strategy", "")
    return {
        "范式ID": spec.get("paradigm_id", label),
        "分段策略": SEGMENTATION_STRATEGY_ZH.get(strategy, strategy),
        "窗口秒数": spec.get("window_sec"),
        "分组键": spec.get("grouping_key") or "",
        "输出命名模式": spec.get("output_naming_pattern", ""),
        "需要平均": spec.get("needs_averaging", False),
    }
