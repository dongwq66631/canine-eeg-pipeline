"""Thin wrapper around lark-cli for Base record operations."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any


class LarkCliError(RuntimeError):
    pass


def _run(cmd: list[str], *, check: bool = True) -> dict[str, Any]:
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        shell=False,
        encoding="utf-8",
    )
    if result.returncode != 0 and check:
        raise LarkCliError(result.stdout or result.stderr or f"exit {result.returncode}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise LarkCliError(f"Invalid JSON from lark-cli: {result.stdout[:500]}") from exc
    if not payload.get("ok", True) and check:
        raise LarkCliError(json.dumps(payload, ensure_ascii=False))
    return payload


def list_tables(base_token: str) -> list[dict]:
    data = _run([
        "lark-cli", "base", "+table-list",
        "--base-token", base_token,
        "--as", "user", "--format", "json",
    ])
    return data.get("data", {}).get("tables", [])


def create_table(base_token: str, name: str, fields_json_path: Path) -> str:
    data = _run([
        "lark-cli", "base", "+table-create",
        "--base-token", base_token,
        "--name", name,
        "--fields", f"@{fields_json_path}",
        "--as", "user", "--format", "json",
    ])
    return data["data"]["table_id"]


def list_records(
    base_token: str,
    table_id: str,
    *,
    field_names: list[str] | None = None,
    limit: int = 200,
    page_token: str | None = None,
) -> dict:
    cmd = [
        "lark-cli", "base", "+record-list",
        "--base-token", base_token,
        "--table-id", table_id,
        "--limit", str(limit),
        "--as", "user", "--format", "json",
    ]
    if page_token:
        cmd += ["--page-token", page_token]
    for name in field_names or []:
        cmd += ["--field-id", name]
    return _run(cmd)


def create_record(base_token: str, table_id: str, fields: dict) -> str:
    data = _run([
        "lark-cli", "base", "+record-create",
        "--base-token", base_token,
        "--table-id", table_id,
        "--fields", json.dumps(fields, ensure_ascii=False),
        "--as", "user", "--format", "json",
    ])
    rec = data.get("data", {}).get("record", {})
    return rec.get("record_id") or data.get("data", {}).get("record_id", "")


def download_attachment(
    base_token: str,
    table_id: str,
    record_id: str,
    file_token: str,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _run([
        "lark-cli", "base", "+record-download-attachment",
        "--base-token", base_token,
        "--table-id", table_id,
        "--record-id", record_id,
        "--file-token", file_token,
        "--output", str(output_dir),
        "--as", "user", "--format", "json",
    ])
    downloaded = data.get("data", {}).get("downloaded") or []
    if not downloaded:
        raise LarkCliError(f"download failed for {file_token}")
    saved = downloaded[0].get("saved_path")
    if not saved:
        raise LarkCliError(f"no saved_path for {file_token}")
    return Path(saved)


def batch_create_records(base_token: str, table_id: str, rows: list[dict], pause_s: float = 0.15) -> None:
    for row in rows:
        create_record(base_token, table_id, row)
        time.sleep(pause_s)
