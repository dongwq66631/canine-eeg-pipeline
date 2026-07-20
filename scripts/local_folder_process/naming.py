"""Infer subject/paradigm and unified output filenames from raw paths."""
from __future__ import annotations

import re
from pathlib import Path

DEFAULT_EMOTION_FILE_PATTERNS = ("voice", "vedio", "video", "vep")


def safe_name(s: str) -> str:
    return str(s).replace("/", "_").replace("\\", "_").replace(" ", "_")


def file_stem(path: Path) -> str:
    return safe_name(path.stem)


def infer_paradigm(stem: str, rules: list[dict]) -> str:
    name = stem.lower()
    for rule in rules:
        if "contains" in rule and rule["contains"].lower() in name:
            return rule["paradigm"]
        if "regex" in rule:
            if re.search(rule["regex"], stem, re.I):
                return rule["paradigm"]
    return "静息"


def infer_subject(stem: str, rules: list[dict]) -> str:
    for rule in rules:
        pat = rule.get("regex")
        if not pat:
            continue
        m = re.match(pat, stem, re.I)
        if m:
            group = int(rule.get("group", 1))
            val = m.group(group).strip()
            if val:
                return val.replace(" ", "_")
    if "_" in stem:
        return stem.split("_", 1)[0].replace(" ", "_")
    parts = stem.split()
    return parts[0].replace(" ", "_") if parts else stem


def is_emotion_file(stem: str, cfg: dict) -> bool:
    """voice / vedio / video / vep 等情绪范式文件。"""
    patterns = cfg.get("emotion_file_patterns") or list(DEFAULT_EMOTION_FILE_PATTERNS)
    name = stem.lower()
    # 纯 vep1=频闪、vep2=图片类别：不当作情绪文件命名
    if "vep1" in name or "vep2" in name:
        # bonnie_vep1 / becca_vep 在飞书「图片2」下仍按情绪命名；文件名含 vep1/vep2 时
        # 仅当规则显式包含 "vep" 且飞书 paradigm 已标情绪时由 task_from_feishu 覆盖
        if any(p.lower() == "vep" for p in patterns) and ("vep1" in name or "vep2" in name):
            # keep False for classic vep1/vep2 image/flicker unless forced
            pass
        return False
    return any(p.lower() in name for p in patterns)


def output_clean_name(stem: str) -> str:
    return f"{stem}_clean.mat"


def output_loaded_name(stem: str) -> str:
    return f"{stem}_loaded.mat"


def output_segment_name(stem: str, group_key: str | None, *, emotion_file: bool) -> str:
    """
    统一分段命名：
    - 情绪文件（voice/vedio/video）：{stem}_{emotion}_segment.mat
    - 其他单组：{stem}_segment.mat
    - 其他多组：{stem}_{group}_segment.mat
    """
    group = safe_name(str(group_key)) if group_key not in (None, "", "all") else ""
    if emotion_file and group:
        return f"{stem}_{group}_segment.mat"
    if group:
        return f"{stem}_{group}_segment.mat"
    return f"{stem}_segment.mat"


def output_feature_name(segment_name: str) -> str:
    """{stem}_segment.mat -> {stem}_feature.mat；情绪文件同理。"""
    if segment_name.endswith("_segment.mat"):
        return segment_name[:-12] + "_feature.mat"
    return segment_name.replace(".mat", "_feature.mat")


def task_from_path(path: Path, cfg: dict) -> dict:
    stem = path.stem
    safe_stem = file_stem(path)
    paradigm = infer_paradigm(stem, cfg.get("paradigm_rules") or [])
    subject = infer_subject(stem, cfg.get("subject_rules") or [])
    return {
        "record_id": safe_stem,
        "subject": subject,
        "paradigm": [paradigm],
        "device": cfg.get("device_label") or "local",
        "attachments": [{"name": path.name}],
        "task_meta": {"source_path": str(path), "stem": stem, "safe_stem": safe_stem},
        "safe_stem": safe_stem,
        "emotion_file": is_emotion_file(stem, cfg),
    }


def task_from_feishu(path: Path, feishu_task: dict, cfg: dict) -> dict:
    """Build a process task using Feishu table fields, with filename fallbacks."""
    from events import is_vep3_paradigm

    stem = path.stem
    safe_stem = file_stem(path)
    rules = cfg.get("paradigm_rules") or []
    subject_rules = cfg.get("subject_rules") or []

    paradigm_list = feishu_task.get("paradigm") or []
    if isinstance(paradigm_list, str):
        paradigm_list = [paradigm_list]
    # Prefer stimulus paradigms over resting when multi-select
    prefer = ("图片2", "音频", "视频", "频闪", "图片人", "图片1")
    chosen = None
    for p in paradigm_list:
        if any(k in str(p) for k in prefer):
            chosen = p
            break
    paradigm = chosen or (paradigm_list[0] if paradigm_list else infer_paradigm(stem, rules))

    subject = (feishu_task.get("subject") or "").strip() or infer_subject(stem, subject_rules)
    device = (feishu_task.get("device") or "").strip() or cfg.get("device_label") or "local"

    task_meta = dict(feishu_task.get("task_meta") or {})
    task_meta.update({
        "source_path": str(path),
        "stem": stem,
        "safe_stem": safe_stem,
        "feishu_record_id": feishu_task.get("record_id"),
    })
    if feishu_task.get("date") is not None:
        task_meta.setdefault("日期", feishu_task.get("date"))

    emotion = is_emotion_file(stem, cfg) or is_vep3_paradigm(paradigm) or paradigm in (
        "音频1", "音频2-换新素材", "音频2", "视频",
    )

    return {
        "record_id": feishu_task.get("record_id") or safe_stem,
        "subject": subject.replace(" ", "_"),
        "paradigm": [paradigm],
        "device": device,
        "attachments": feishu_task.get("attachments") or [{"name": path.name}],
        "task_meta": task_meta,
        "safe_stem": safe_stem,
        "emotion_file": emotion,
    }
