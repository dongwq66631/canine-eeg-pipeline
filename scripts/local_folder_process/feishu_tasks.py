"""Fetch task rows from Feishu Base and download EEG attachments for local processing."""
from __future__ import annotations

import json
import re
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

TASK_FIELD_NAMES = [
    "日期",
    "实验范式",
    "实验对象",
    "实验采集设备",
    "原始数据连接",
]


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
    page_token = None
    while True:
        kwargs: dict[str, Any] = {
            "base_token": feishu_cfg["task_base_token"],
            "table_id": feishu_cfg["task_table_id"],
            "field_names": TASK_FIELD_NAMES,
            "limit": 200,
        }
        if page_token:
            kwargs["page_token"] = page_token
        payload = list_records(**kwargs)
        data = payload.get("data", {})
        for record_id, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            task = _row_to_task(record_id, row, TASK_FIELD_NAMES)
            if task is None and require_attachments:
                continue
            row_date = normalize_date(str((row[0] if row else "") or ""))
            if row_date != target:
                continue
            if task is None:
                continue
            tasks.append(task)
        page_token = data.get("page_token")
        if not data.get("has_more") or not page_token:
            break
    return tasks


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


def download_task_attachment(
    task: dict,
    download_root: Path,
    *,
    feishu_cfg: dict[str, str] | None = None,
) -> Path:
    feishu_cfg = feishu_cfg or DEFAULT_FEISHU
    att = pick_eeg_attachment(task.get("attachments") or [])
    if att is None:
        raise ValueError(f"no attachment for task {task.get('record_id')}")
    dest = download_root / task["record_id"]
    return download_attachment(
        feishu_cfg["task_base_token"],
        feishu_cfg["task_table_id"],
        task["record_id"],
        att["file_token"],
        dest,
    )
