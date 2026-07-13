"""Route tasks to device-specific pipelines."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from canine_eeg.config import ROOT

_PIPELINES_PATH = ROOT / "config" / "device_pipelines.json"


def load_device_pipelines() -> dict[str, Any]:
    if not _PIPELINES_PATH.exists():
        return {"pipelines": {}}
    return json.loads(_PIPELINES_PATH.read_text(encoding="utf-8"))


def match_pipeline(device_label: str) -> str | None:
    label = (device_label or "").strip().lower()
    if not label:
        return None
    cfg = load_device_pipelines()
    for pipeline_id, spec in cfg.get("pipelines", {}).items():
        aliases = [str(a).lower() for a in spec.get("aliases") or []]
        if label in aliases or any(label in a or a in label for a in aliases):
            return pipeline_id
    return None


def process_task_for_pipeline(
    pipeline_id: str,
    cfg: dict,
    task: dict,
    run_id: str,
    *,
    allow_synthetic_events: bool = False,
) -> dict | None:
    if pipeline_id == "gtech_wired":
        from canine_eeg.pipelines.gtech_wired import process_gtech_task

        return process_gtech_task(
            cfg, task, run_id, allow_synthetic_events=allow_synthetic_events,
        )
    raise ValueError(f"unknown pipeline: {pipeline_id}")
