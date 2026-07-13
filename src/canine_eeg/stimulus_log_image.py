"""Stimulus log discovery and event injection for 图片人房子狗 (exp_main.py)."""
from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from canine_eeg.stimulus_log import (
    DEFAULT_MATCH_TOLERANCE_SEC,
    DEFAULT_STIMULUS_ROOT,
    InjectedEvents,
    StimulusLogMatch,
    parse_acquisition_datetime,
    trials_to_eeg_events,
)

from canine_eeg.synthetic_events import synthetic_events_for_paradigm

MARKER_START = {"human": 1, "dog": 17, "house": 33, "grating": 49, "blank": 65}
IMAGE_ERP_CATEGORIES = ("human", "dog", "house")
CAT_LABELS_ZH = {"human": "人脸", "dog": "狗脸", "house": "房屋"}

_EXP_LOG_RE = re.compile(r"exp_log_(\d{8})_(\d{6})\.txt$", re.I)


def _parse_dt(text: str, fmt: str) -> datetime | None:
    try:
        return datetime.strptime(text.strip(), fmt)
    except ValueError:
        return None


def _log_filename_datetime(path: Path) -> datetime | None:
    m = _EXP_LOG_RE.search(path.name)
    if not m:
        return None
    d, t = m.groups()
    return _parse_dt(f"{d}_{t}", "%Y%m%d_%H%M%S")


def marker_to_category(value: Any) -> str | None:
    try:
        v = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= v <= 16:
        return "human"
    if 17 <= v <= 32:
        return "dog"
    if 33 <= v <= 48:
        return "house"
    if 49 <= v <= 64:
        return "grating"
    if 65 <= v <= 80:
        return "blank"
    return None


def _read_exp_log(path: Path) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts_raw = (row.get("timestamp") or "").strip()
            if not ts_raw:
                continue
            dt = _parse_dt(ts_raw.replace("T", " ")[:26], "%Y-%m-%d %H:%M:%S.%f")
            if dt is None:
                dt = _parse_dt(ts_raw.replace("T", " ")[:19], "%Y-%m-%d %H:%M:%S")
            if dt is None:
                continue
            category = (row.get("category") or "").strip().lower()
            if category not in IMAGE_ERP_CATEGORIES:
                marker_cat = marker_to_category(row.get("marker"))
                if marker_cat in IMAGE_ERP_CATEGORIES:
                    category = marker_cat
            if category not in IMAGE_ERP_CATEGORIES:
                continue
            trials.append(
                {
                    "timestamp": dt,
                    "category": category,
                    "marker": row.get("marker"),
                    "img_idx": row.get("img_idx"),
                }
            )
    return trials


def discover_image_logs(root: Path | str | None = None) -> list[Path]:
    base = Path(root or DEFAULT_STIMULUS_ROOT)
    if not base.exists():
        return []
    return sorted(base.rglob("exp_log_*.txt"))


def locate_image_log(
    acquisition_dt: datetime | None,
    *,
    root: Path | str | None = None,
    tolerance_sec: float = DEFAULT_MATCH_TOLERANCE_SEC,
    log_paths: list[Path] | None = None,
) -> StimulusLogMatch | None:
    if acquisition_dt is None:
        return None
    candidates = log_paths if log_paths is not None else discover_image_logs(root)
    best: StimulusLogMatch | None = None
    for path in candidates:
        log_fn_dt = _log_filename_datetime(path)
        trials = _read_exp_log(path)
        first_trial_dt = trials[0]["timestamp"] if trials else None
        for ref_dt, source in ((log_fn_dt, "filename"), (first_trial_dt, "first_trial")):
            if ref_dt is None:
                continue
            delta = abs((ref_dt - acquisition_dt).total_seconds())
            if delta > tolerance_sec:
                continue
            if best is None or delta < best.delta_sec:
                best = StimulusLogMatch(
                    log_path=path,
                    acquisition_dt=acquisition_dt,
                    log_start_dt=first_trial_dt or ref_dt,
                    delta_sec=delta,
                    trials=trials,
                    source=source,
                )
    return best


def _normalize_existing_image_events(events: list) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for item in events:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            onset, label = float(item[0]), item[1]
        elif isinstance(item, dict):
            onset = float(item.get("onset", item.get("timestamp", 0)))
            label = item.get("label", item.get("category", ""))
        else:
            continue
        cat = str(label).lower() if isinstance(label, str) else marker_to_category(label)
        if cat in IMAGE_ERP_CATEGORIES:
            out.append((onset, cat))
    return out


def inject_image_events(
    eeg_data: Any,
    *,
    paradigm: str,
    raw_filename: str,
    task_meta: dict | None = None,
    root: Path | str | None = None,
    tolerance_sec: float = DEFAULT_MATCH_TOLERANCE_SEC,
    log_paths: list[Path] | None = None,
    force: bool = False,
    allow_synthetic_fallback: bool = False,
) -> InjectedEvents:
    if paradigm != "图片人房子狗":
        return InjectedEvents(events=list(getattr(eeg_data, "events", []) or []), match=None, reason="not_image")

    existing = list(getattr(eeg_data, "events", []) or [])
    if existing and not force:
        normalized = _normalize_existing_image_events(existing)
        if len({e[1] for e in normalized}) >= 2:
            eeg_data.events = normalized
            return InjectedEvents(events=normalized, match=None, reason="existing_events")

    acq_dt = parse_acquisition_datetime(raw_filename, task_meta)
    n_samples = getattr(eeg_data, "eeg_signal", None)
    fs = float(getattr(eeg_data, "fs", 0) or 0)
    duration = (n_samples.shape[1] / fs) if n_samples is not None and fs > 0 else None

    def _try_synthetic() -> InjectedEvents | None:
        if not allow_synthetic_fallback or not duration or duration <= 20:
            return None
        syn = synthetic_events_for_paradigm("图片人房子狗", duration)
        cats = {e[1] for e in syn}
        if len(syn) >= 3 and len(cats) >= 2:
            return InjectedEvents(events=syn, match=None, reason="synthetic_fallback")
        return None

    match = locate_image_log(acq_dt, root=root, tolerance_sec=tolerance_sec, log_paths=log_paths)
    if match is None or not match.trials:
        syn_inj = _try_synthetic()
        if syn_inj:
            return syn_inj
        return InjectedEvents(events=existing, match=match, reason="no_log_match")

    if acq_dt is None:
        syn_inj = _try_synthetic()
        if syn_inj:
            return syn_inj
        return InjectedEvents(events=existing, match=match, reason="no_acquisition_time")

    events = trials_to_eeg_events(match.trials, acq_dt, eeg_duration_sec=duration)
    events = [(onset, label) for onset, label in events]
    cats = {e[1] for e in events}
    if len(events) < 3 or len(cats) < 2:
        syn_inj = _try_synthetic()
        if syn_inj:
            return syn_inj
        return InjectedEvents(events=existing, match=match, reason="insufficient_category_events")

    return InjectedEvents(events=events, match=match, reason="ok")


def audit_image_coverage(
    records: list[dict],
    *,
    root: Path | str | None = None,
    tolerance_sec: float = DEFAULT_MATCH_TOLERANCE_SEC,
) -> dict[str, Any]:
    log_paths = discover_image_logs(root)
    image = [r for r in records if r.get("paradigm") == "图片人房子狗"]
    seen: set[str] = set()
    matchable = 0
    details: list[dict] = []

    for rec in image:
        tid = rec.get("task_id") or rec.get("record_id") or ""
        if tid in seen:
            continue
        seen.add(tid)
        raw = rec.get("raw_file") or ""
        acq = parse_acquisition_datetime(raw, rec.get("task_meta"))
        match = locate_image_log(acq, root=root, tolerance_sec=tolerance_sec, log_paths=log_paths)
        cats = sorted({t["category"] for t in match.trials}) if match and match.trials else []
        ok = bool(match and match.trials and len(cats) >= 2)
        if ok:
            matchable += 1
        details.append(
            {
                "task_id": tid,
                "subject": rec.get("subject"),
                "raw_file": raw,
                "acquisition_dt": acq.isoformat(sep=" ") if acq else None,
                "matched": ok,
                "log": str(match.log_path) if match else None,
                "delta_sec": round(match.delta_sec, 1) if match else None,
                "n_trials": len(match.trials) if match else 0,
                "categories": cats,
            }
        )

    return {
        "total_image_unique": len(seen),
        "matchable_with_categories": matchable,
        "log_files_found": len(log_paths),
        "tolerance_sec": tolerance_sec,
        "details": details,
    }
