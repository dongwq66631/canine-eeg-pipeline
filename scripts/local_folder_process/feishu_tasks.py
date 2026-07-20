"""Fetch task rows from Feishu Base and download EEG attachments for local processing."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from canine_eeg.feishu_client import download_attachment, list_records

# Default task table from config/tables.json (wiki Qt0CwnZQyiwdzukkRNvcsKHMnxe).
DEFAULT_FEISHU = {
    "task_base_token": "KAP9bQbL6aUZuYs0dODckBWXnyg",
    "task_table_id": "tbllqPIA8gLHbCv0",
    "task_view_id": "vewQQOyNyr",
}

EEG_ATTACHMENT_SUFFIXES = (
    ".hdf5",
    ".h5",
    ".vhdr",
    ".edf",
    ".bdf",
    ".xdf",
    ".set",
    ".fif",
    ".cnt",
    ".gdf",
)

SIDECAR_SUFFIXES = (".eeg", ".vmrk", ".csv", ".txt", ".mat")

TASK_FIELD_NAMES = [
    "日期",
    "实验范式",
    "实验对象",
    "实验采集设备",
    "原始数据连接",
]

TASK_FIELD_IDS = {
    "processed": "fldLsUNN5C",
    "segment": "fldIHicm4H",
    "feature": "fld4UR7dFj",
    "usable": "fldi6w7Dro",
    "report": "fldY1CDUfm",
    "qc_score": "fldisxVh0K",
}


def load_feishu_config(config_path: Path | None = None) -> dict[str, str]:
    cfg = dict(DEFAULT_FEISHU)
    if config_path and config_path.exists():
        tables = json.loads(config_path.read_text(encoding="utf-8"))
        cfg["task_base_token"] = tables.get("task_base_token", cfg["task_base_token"])
        cfg["task_table_id"] = tables.get("task_table_id", cfg["task_table_id"])
    return cfg


def normalize_date(text: str) -> str:
    text = str(text or "").strip()
    if not text:
        return ""
    m = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        y, mo, d = m.groups()
        return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    return text.replace("/", "-")[:10]


def _parse_paradigm(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    text = str(value).strip()
    return [text] if text else []


def _row_to_task(record_id: str, row: list, field_names: list[str]) -> dict | None:
    data = {name: row[i] if i < len(row) else None for i, name in enumerate(field_names)}
    attachments = data.get("原始数据连接") or []
    if not isinstance(attachments, list):
        attachments = [attachments]
    attachments = [a for a in attachments if isinstance(a, dict) and a.get("file_token")]
    if not attachments:
        return None
    return {
        "record_id": record_id,
        "date": data.get("日期"),
        "paradigm": _parse_paradigm(data.get("实验范式")),
        "subject": (data.get("实验对象") or "").strip(),
        "device": (data.get("实验采集设备") or "").strip() or "local",
        "attachments": attachments,
        "task_meta": data,
    }


def fetch_tasks_for_date(
    date_str: str,
    *,
    feishu_cfg: dict[str, str] | None = None,
    require_attachments: bool = True,
) -> list[dict]:
    """Return task rows whose 日期 matches YYYY-MM-DD."""
    feishu_cfg = feishu_cfg or DEFAULT_FEISHU
    target = normalize_date(date_str)
    if not target:
        raise ValueError(f"invalid date: {date_str!r}")

    tasks: list[dict] = []
    offset = 0
    page_size = 200
    filter_json = {
        "logic": "and",
        "conditions": [["日期", "==", f"ExactDate({target})"]],
    }
    while True:
        payload = list_records(
            base_token=feishu_cfg["task_base_token"],
            table_id=feishu_cfg["task_table_id"],
            field_names=TASK_FIELD_NAMES,
            limit=page_size,
            offset=offset,
            filter_json=filter_json,
        )
        data = payload.get("data", {})
        ids = data.get("record_id_list") or []
        rows = data.get("data") or []
        if not ids:
            break
        for record_id, row in zip(ids, rows):
            task = _row_to_task(record_id, row, TASK_FIELD_NAMES)
            if task is None and require_attachments:
                continue
            if task is None:
                continue
            # Keep date normalized on task
            task["date"] = target
            tasks.append(task)
        if not data.get("has_more"):
            break
        offset += len(ids)
        if len(ids) == 0:
            break
    return tasks


def fetch_tasks_for_date_range(
    start_date: str,
    end_date: str,
    *,
    feishu_cfg: dict[str, str] | None = None,
) -> list[dict]:
    """Inclusive date range YYYY-MM-DD."""
    start = normalize_date(start_date)
    end = normalize_date(end_date)
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    out: list[dict] = []
    cur = start_dt
    while cur <= end_dt:
        out.extend(fetch_tasks_for_date(cur.strftime("%Y-%m-%d"), feishu_cfg=feishu_cfg))
        cur += timedelta(days=1)
    return out


def pick_eeg_attachment(attachments: list[dict]) -> dict | None:
    """Prefer primary EEG files over sidecars like CSV/TXT."""
    if not attachments:
        return None
    ranked: list[tuple[int, dict]] = []
    for att in attachments:
        name = (att.get("name") or "").lower()
        ext = Path(name).suffix
        if ext in EEG_ATTACHMENT_SUFFIXES:
            ranked.append((EEG_ATTACHMENT_SUFFIXES.index(ext), att))
    if ranked:
        ranked.sort(key=lambda item: item[0])
        return ranked[0][1]
    return attachments[0]


def download_task_attachments(
    task: dict,
    download_root: Path,
    *,
    feishu_cfg: dict[str, str] | None = None,
) -> Path:
    """Download primary EEG + BrainVision sidecars (.eeg/.vmrk) into record folder."""
    feishu_cfg = feishu_cfg or DEFAULT_FEISHU
    dest = download_root / task["record_id"]
    dest.mkdir(parents=True, exist_ok=True)
    attachments = task.get("attachments") or []
    primary = pick_eeg_attachment(attachments)
    if primary is None:
        raise ValueError(f"no attachment for task {task.get('record_id')}")

    primary_stem = Path(primary.get("name") or "").stem.lower()
    saved_primary: Path | None = None
    for att in attachments:
        name = att.get("name") or ""
        ext = Path(name).suffix.lower()
        stem = Path(name).stem.lower()
        is_primary = att.get("file_token") == primary.get("file_token")
        is_sidecar = ext in SIDECAR_SUFFIXES and stem == primary_stem
        if not (is_primary or is_sidecar):
            continue
        path = download_attachment(
            feishu_cfg["task_base_token"],
            feishu_cfg["task_table_id"],
            task["record_id"],
            att["file_token"],
            dest,
        )
        if is_primary:
            saved_primary = path
    if saved_primary is None:
        raise ValueError(f"failed to download primary for {task.get('record_id')}")
    return saved_primary


def download_task_attachment(
    task: dict,
    download_root: Path,
    *,
    feishu_cfg: dict[str, str] | None = None,
) -> Path:
    """Backward-compatible: download primary (+sidecars) and return primary path."""
    return download_task_attachments(task, download_root, feishu_cfg=feishu_cfg)
