#!/usr/bin/env python3
"""
Audit event readability across paradigms: raw load + stimulus log injection.

Writes output/_event_audit.json and prints counts by paradigm.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from canine_eeg.config import DOWNLOAD_ROOT, load_config
from canine_eeg.feishu_client import download_attachment, list_records
from canine_eeg.load import load_eeg_file
from canine_eeg.output import DEFAULT_PARADIGMS, route_by_paradigm, segment_trials
from canine_eeg.stimulus_log import apply_injection_to_eeg, inject_audio1_events
from canine_eeg.stimulus_log_flicker import inject_flicker_events
from canine_eeg.stimulus_log_image import inject_image_events
from run_batch import _parse_task_row


PARADIGMS = ("静息", "音频1", "频闪", "图片人房子狗")


def _inject(paradigm: str, eeg, fname: str, task_meta: dict | None, *, allow_synthetic: bool):
    if paradigm == "音频1":
        return inject_audio1_events(
            eeg, paradigm=paradigm, raw_filename=fname, task_meta=task_meta,
            allow_synthetic_fallback=allow_synthetic,
        )
    if paradigm == "频闪":
        return inject_flicker_events(
            eeg, paradigm=paradigm, raw_filename=fname, task_meta=task_meta,
            allow_synthetic_fallback=allow_synthetic,
        )
    if paradigm == "图片人房子狗":
        return inject_image_events(
            eeg, paradigm=paradigm, raw_filename=fname, task_meta=task_meta,
            allow_synthetic_fallback=allow_synthetic,
        )
    return None


def fetch_tasks(cfg: dict, limit: int = 5000) -> list[dict]:
    field_names = cfg.get("task_copy_fields") or list(cfg["task_fields"].values())
    tasks: list[dict] = []
    page = None
    while len(tasks) < limit:
        kw = dict(
            base_token=cfg["task_base_token"], table_id=cfg["task_table_id"],
            field_names=field_names, limit=min(200, limit - len(tasks)),
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload.get("data", {})
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            task = _parse_task_row(rid, row, field_names)
            if task:
                tasks.append(task)
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return tasks


def resolve_local(cfg: dict, task: dict) -> Path | None:
    rid = task["record_id"]
    att = task["attachments"][0]
    token = att.get("file_token")
    fname = att.get("name", "raw")
    cached = list((DOWNLOAD_ROOT / rid).glob("*"))
    if cached:
        return cached[0]
    try:
        return download_attachment(
            cfg["task_base_token"], cfg["task_table_id"], rid, token,
            DOWNLOAD_ROOT / rid,
        )
    except Exception:
        return None


def audit_task(cfg: dict, task: dict, *, allow_synthetic: bool) -> dict:
    paradigm = task["paradigm"][0] if task.get("paradigm") else "unknown"
    att = task["attachments"][0]
    fname = att.get("name", "raw")
    local = resolve_local(cfg, task)
    out = {
        "task_record_id": task["record_id"],
        "subject": task.get("subject"),
        "paradigm": paradigm,
        "raw_file": fname,
        "load_ok": False,
        "raw_events": 0,
        "after_injection": 0,
        "injection_reason": None,
        "segmentation_strategy": None,
        "n_trials": 0,
        "event_source": None,
        "synthetic": False,
    }
    if local is None or not local.exists():
        out["error"] = "no_local_file"
        return out

    eeg = load_eeg_file(local)
    if eeg is None:
        out["error"] = "load_failed"
        return out

    out["load_ok"] = True
    out["raw_events"] = len(eeg.events or [])
    out["event_source"] = (eeg.metadata or {}).get("event_source")

    injection = _inject(paradigm, eeg, fname, task.get("task_meta"), allow_synthetic=allow_synthetic)
    if injection is not None:
        apply_injection_to_eeg(eeg, injection)
        out["injection_reason"] = injection.reason
        out["synthetic"] = injection.reason == "synthetic_fallback"

    out["after_injection"] = len(eeg.events or [])
    cfg_p = route_by_paradigm(task.get("paradigm") or [paradigm], DEFAULT_PARADIGMS)
    seg, _, strat = segment_trials(eeg.eeg_signal, eeg.fs, cfg_p, eeg.events)
    out["segmentation_strategy"] = strat
    out["n_trials"] = int(seg.shape[1]) if seg.ndim >= 2 else 0
    out["has_readable_events"] = out["after_injection"] > 0 and strat == "trial_direct"
    return out


def summarize(details: list[dict]) -> dict:
    by_para: dict[str, dict] = {}
    for p in PARADIGMS:
        rows = [d for d in details if d.get("paradigm") == p]
        by_para[p] = {
            "total": len(rows),
            "load_ok": sum(1 for r in rows if r.get("load_ok")),
            "raw_with_events": sum(1 for r in rows if r.get("raw_events", 0) > 0),
            "after_injection_events": sum(1 for r in rows if r.get("after_injection", 0) > 0),
            "trial_direct": sum(1 for r in rows if r.get("segmentation_strategy") == "trial_direct"),
            "log_matched": sum(1 for r in rows if r.get("injection_reason") == "ok"),
            "existing_events": sum(1 for r in rows if r.get("injection_reason") == "existing_events"),
            "synthetic": sum(1 for r in rows if r.get("synthetic")),
            "fixed_window_fallback": sum(
                1 for r in rows if r.get("segmentation_strategy") == "trial_direct_fixed_window"
            ),
        }
    other = [d for d in details if d.get("paradigm") not in PARADIGMS]
    return {"by_paradigm": by_para, "other_paradigms": len(other), "total_tasks": len(details)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--from-audit-json", default="", help="use output/_mvp_audit.json instead of Feishu")
    args = parser.parse_args()

    os.chdir(ROOT)
    details: list[dict] = []

    if args.from_audit_json:
        audit_path = Path(args.from_audit_json)
        records = json.loads(audit_path.read_text(encoding="utf-8"))
        for rec in records[: args.limit]:
            paradigm = rec.get("paradigm", "unknown")
            task = {
                "record_id": rec.get("task_id") or rec.get("record_id"),
                "subject": rec.get("subject"),
                "paradigm": [paradigm],
                "attachments": [{"name": rec.get("raw_file", "raw"), "file_token": ""}],
                "task_meta": rec.get("task_meta") or {},
            }
            local = None
            for p in DOWNLOAD_ROOT.rglob(rec.get("raw_file", "")):
                if p.is_file():
                    local = p
                    break
            if local:
                try:
                    eeg = load_eeg_file(local)
                except Exception as exc:
                    details.append({
                        "task_record_id": task["record_id"],
                        "subject": task.get("subject"),
                        "paradigm": paradigm,
                        "raw_file": rec.get("raw_file"),
                        "load_ok": False,
                        "error": str(exc),
                    })
                    continue
                if eeg:
                    d = {
                        "task_record_id": task["record_id"],
                        "subject": task.get("subject"),
                        "paradigm": paradigm,
                        "raw_file": rec.get("raw_file"),
                        "load_ok": True,
                        "raw_events": len(eeg.events or []),
                    }
                    inj = _inject(paradigm, eeg, rec.get("raw_file", ""), task.get("task_meta"),
                                  allow_synthetic=args.allow_synthetic)
                    if inj:
                        apply_injection_to_eeg(eeg, inj)
                        d["injection_reason"] = inj.reason
                        d["synthetic"] = inj.reason == "synthetic_fallback"
                    d["after_injection"] = len(eeg.events or [])
                    cfg_p = route_by_paradigm([paradigm], DEFAULT_PARADIGMS)
                    seg, _, strat = segment_trials(eeg.eeg_signal, eeg.fs, cfg_p, eeg.events)
                    d["segmentation_strategy"] = strat
                    d["n_trials"] = int(seg.shape[1])
                    d["has_readable_events"] = d["after_injection"] > 0 and strat == "trial_direct"
                    details.append(d)
        summary = summarize(details)
    else:
        cfg = load_config()
        tasks = fetch_tasks(cfg, args.limit)
        for task in tasks:
            details.append(audit_task(cfg, task, allow_synthetic=args.allow_synthetic))
        summary = summarize(details)

    out_path = ROOT / "output" / "_event_audit.json"
    report = {"summary": summary, "details": details}
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== EVENT AUDIT BY PARADIGM ===")
    for p, s in summary["by_paradigm"].items():
        if s["total"] == 0:
            continue
        print(
            f"{p}: total={s['total']} load_ok={s['load_ok']} "
            f"raw_events={s['raw_with_events']} after_injection={s['after_injection_events']} "
            f"trial_direct={s['trial_direct']} log_ok={s['log_matched']} "
            f"synthetic={s['synthetic']} fixed_window={s['fixed_window_fallback']}"
        )
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
