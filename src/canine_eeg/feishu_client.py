"""Thin wrapper around lark-cli for Base record operations."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class LarkCliError(RuntimeError):
    pass


def _relative_to_cwd(path: Path) -> str:
    """lark-cli requires paths relative to the current working directory."""
    p = Path(path)
    try:
        rel = p.relative_to(Path.cwd())
    except ValueError as exc:
        raise LarkCliError(
            f"path must be under cwd ({Path.cwd()}); got {p}"
        ) from exc
    text = rel.as_posix()
    return text if text.startswith(".") else f"./{text}"


def _run(cmd: list[str], *, check: bool = True) -> dict[str, Any]:
    if sys.platform == "win32":
        line = subprocess.list2cmdline(cmd)
        result = subprocess.run(
            line,
            capture_output=True,
            text=True,
            shell=True,
            encoding="utf-8",
        )
    else:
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
    fields_path = Path(fields_json_path)
    if fields_path.is_absolute():
        try:
            fields_ref = f"@{fields_path.relative_to(Path.cwd())}"
        except ValueError:
            raise LarkCliError(
                f"fields file must be under cwd ({Path.cwd()}); got {fields_path}"
            )
    else:
        fields_ref = f"@{fields_path}"
    data = _run([
        "lark-cli", "base", "+table-create",
        "--base-token", base_token,
        "--name", name,
        "--fields", fields_ref,
        "--as", "user", "--format", "json",
    ])
    return data.get("data", {}).get("table", {}).get("id") or data["data"]["table_id"]


def list_records(
    base_token: str,
    table_id: str,
    *,
    field_names: list[str] | None = None,
    limit: int = 200,
    page_token: str | None = None,
    offset: int | None = None,
    filter_json: str | dict | None = None,
    sort_json: str | list | None = None,
    view_id: str | None = None,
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
    if offset is not None:
        cmd += ["--offset", str(int(offset))]
    if view_id:
        cmd += ["--view-id", view_id]
    if filter_json is not None:
        if isinstance(filter_json, (dict, list)):
            cache_dir = Path.cwd() / "data" / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / "record_list_filter.json"
            cache_path.write_text(json.dumps(filter_json, ensure_ascii=False), encoding="utf-8")
            cmd += ["--filter-json", f"@{_relative_to_cwd(cache_path)}"]
        else:
            cmd += ["--filter-json", str(filter_json)]
    if sort_json is not None:
        if isinstance(sort_json, (dict, list)):
            cache_dir = Path.cwd() / "data" / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / "record_list_sort.json"
            cache_path.write_text(json.dumps(sort_json, ensure_ascii=False), encoding="utf-8")
            cmd += ["--sort-json", f"@{_relative_to_cwd(cache_path)}"]
        else:
            cmd += ["--sort-json", str(sort_json)]
    for name in field_names or []:
        cmd += ["--field-id", name]
    return _run(cmd)


def create_record(base_token: str, table_id: str, fields: dict) -> str:
    return _upsert_record(base_token, table_id, fields, record_id=None)


def update_record(base_token: str, table_id: str, record_id: str, fields: dict) -> str:
    return _upsert_record(base_token, table_id, fields, record_id=record_id)


def _upsert_record(
    base_token: str,
    table_id: str,
    fields: dict,
    *,
    record_id: str | None,
) -> str:
    # Windows cmdline mangles non-ASCII in --json; write UTF-8 file under cwd.
    cache_dir = Path.cwd() / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "record_upsert.json"
    cache_path.write_text(json.dumps(fields, ensure_ascii=False), encoding="utf-8")
    cmd = [
        "lark-cli", "base", "+record-upsert",
        "--base-token", base_token,
        "--table-id", table_id,
        "--json", f"@{_relative_to_cwd(cache_path)}",
        "--as", "user", "--format", "json",
    ]
    if record_id:
        cmd += ["--record-id", record_id]
    data = _run(cmd)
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
        "--output", _relative_to_cwd(output_dir),
        "--overwrite",
        "--as", "user", "--format", "json",
    ])
    downloaded = data.get("data", {}).get("downloaded") or []
    if not downloaded:
        raise LarkCliError(f"download failed for {file_token}")
    saved = downloaded[0].get("saved_path")
    if not saved:
        raise LarkCliError(f"no saved_path for {file_token}")
    saved_path = Path(saved)
    if not saved_path.is_absolute():
        saved_path = (Path.cwd() / saved_path).resolve()
    return saved_path


def get_record(
    base_token: str,
    table_id: str,
    record_id: str,
    *,
    field_ids: list[str] | None = None,
) -> dict:
    cmd = [
        "lark-cli", "base", "+record-get",
        "--base-token", base_token,
        "--table-id", table_id,
        "--record-id", record_id,
        "--as", "user", "--format", "json",
    ]
    for fid in field_ids or []:
        cmd += ["--field-id", fid]
    return _run(cmd)


def _attachment_file_tokens(cell_value) -> list[str]:
    if not cell_value:
        return []
    if isinstance(cell_value, dict):
        return [cell_value["file_token"]] if cell_value.get("file_token") else []
    if isinstance(cell_value, list):
        return [
            x["file_token"]
            for x in cell_value
            if isinstance(x, dict) and x.get("file_token")
        ]
    return []


def clear_record_attachment_field(
    base_token: str,
    table_id: str,
    record_id: str,
    field_id: str,
) -> None:
    payload = get_record(base_token, table_id, record_id, field_ids=[field_id])
    rows = payload.get("data", {}).get("data") or []
    if not rows or not rows[0]:
        return
    tokens = _attachment_file_tokens(rows[0][0])
    remove_record_attachments(base_token, table_id, record_id, field_id, tokens)


def upload_record_attachment(
    base_token: str,
    table_id: str,
    record_id: str,
    field_id: str,
    file_path: Path,
    *,
    replace: bool = False,
) -> None:
    if not file_path.exists():
        raise LarkCliError(f"upload file missing: {file_path}")
    if replace:
        clear_record_attachment_field(base_token, table_id, record_id, field_id)
    _run([
        "lark-cli", "base", "+record-upload-attachment",
        "--base-token", base_token,
        "--table-id", table_id,
        "--record-id", record_id,
        "--field-id", field_id,
        "--file", _relative_to_cwd(file_path),
        "--as", "user", "--format", "json",
    ])


def remove_record_attachments(
    base_token: str,
    table_id: str,
    record_id: str,
    field_id: str,
    file_tokens: list[str],
    *,
    dry_run: bool = False,
) -> None:
    if not file_tokens:
        return
    cmd = [
        "lark-cli", "base", "+record-remove-attachment",
        "--base-token", base_token,
        "--table-id", table_id,
        "--record-id", record_id,
        "--field-id", field_id,
        "--as", "user", "--format", "json",
        "--yes",
    ]
    if dry_run:
        cmd.append("--dry-run")
    for token in file_tokens:
        cmd += ["--file-token", token]
    _run(cmd)


def batch_create_records(base_token: str, table_id: str, rows: list[dict], pause_s: float = 0.15) -> None:
    for row in rows:
        create_record(base_token, table_id, row)
        time.sleep(pause_s)
