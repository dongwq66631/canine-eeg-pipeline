"""Stimulus log discovery and EEG event injection for 音频1 (voice_com.py paradigm)."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# voice_com.py — emotion labels and serial markers (read-only reference)
AUDIO1_EMOTIONS = ("happy", "fear", "angry", "curious")
EMOTION_MARKERS = {"happy": 11, "fear": 12, "angry": 13, "curious": 14}
MARKER_TO_EMOTION = {v: k for k, v in EMOTION_MARKERS.items()}
DEFAULT_STIMULUS_ROOT = Path(r"D:\代码\py\范式")
DEFAULT_MATCH_TOLERANCE_SEC = 600.0  # log filename / first trial vs EEG start
EXPECTED_TRIALS = 12  # 4 categories × 3 repeats

from canine_eeg.synthetic_events import synthetic_events_for_paradigm

_LOG_NAME_RE = re.compile(r"stimuli_log_(\d{8})_(\d{6})\.csv$", re.I)
# Embedded Smarting/HDF5-style timestamp: 2026.06.30_15.20.46
_EMBEDDED_TS_RE = re.compile(
    r"(20\d{2})\.(0[1-9]|1[0-2])\.(0[1-9]|[12]\d|3[01])[_\s]"
    r"([01]\d|2[0-3])\.([0-5]\d)\.([0-5]\d)"
)
# UnicornRecorder_12_06_2026_15_47_440.csv  (last field = deciseconds or ms)
_UNICORN_RE = re.compile(
    r"(?:Unicorn(?:RawData)?Recorder)_(\d{2})_(\d{2})_(\d{4})_(\d{2})_(\d{2})_(\d{3})",
    re.I,
)
# Record_30_2026_05_20_15_16_33
_RECORD_RE = re.compile(
    r"Record_\d+_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})",
    re.I,
)
# 0622dog1_dry.xdf — date-only fallback MMDD prefix
_MMDD_PREFIX_RE = re.compile(r"(?<!\d)(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)")


@dataclass
class StimulusLogMatch:
    log_path: Path
    acquisition_dt: datetime
    log_start_dt: datetime
    delta_sec: float
    trials: list[dict[str, Any]] = field(default_factory=list)
    source: str = "stimuli_csv"


@dataclass
class InjectedEvents:
    events: list[tuple[float, str]]
    match: StimulusLogMatch | None
    reason: str = ""


def _parse_dt(text: str, fmt: str) -> datetime | None:
    try:
        return datetime.strptime(text.strip(), fmt)
    except ValueError:
        return None


def parse_acquisition_datetime(
    raw_filename: str,
    task_meta: dict | None = None,
    *,
    default_year: int = 2026,
) -> datetime | None:
    """Infer recording start from raw file name and optional Feishu 日期 field."""
    name = Path(raw_filename).name
    meta = task_meta or {}

    m = _EMBEDDED_TS_RE.search(name)
    if m:
        y, mo, d, h, mi, s = m.groups()
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))

    m = _UNICORN_RE.search(name)
    if m:
        dd, mo, y, h, mi, frac = m.groups()
        sec = int(frac) // 10
        return datetime(int(y), int(mo), int(dd), int(h), int(mi), sec)

    m = _RECORD_RE.search(name)
    if m:
        y, mo, d, h, mi, s = m.groups()
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))

    date_val = meta.get("日期") or meta.get("采集时间") or meta.get("date")
    if date_val is not None:
        if isinstance(date_val, (int, float)):
            # Feishu ms timestamp
            ts = float(date_val)
            if ts > 1e12:
                ts /= 1000.0
            return datetime.fromtimestamp(ts)
        if isinstance(date_val, str):
            for fmt in (
                "%Y/%m/%d %H:%M:%S",
                "%Y-%m-%d %H:%M:%S",
                "%Y/%m/%d",
                "%Y-%m-%d",
            ):
                dt = _parse_dt(date_val, fmt)
                if dt:
                    return dt

    m = _MMDD_PREFIX_RE.search(name)
    if m:
        mo, d = int(m.group(1)), int(m.group(2))
        return datetime(default_year, mo, d)

    return None


def _log_filename_datetime(path: Path) -> datetime | None:
    m = _LOG_NAME_RE.search(path.name)
    if not m:
        return None
    d, t = m.groups()
    return _parse_dt(f"{d}_{t}", "%Y%m%d_%H%M%S")


def _read_stimuli_csv(path: Path) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts_raw = (row.get("timestamp") or "").strip()
            if not ts_raw:
                continue
            dt = _parse_dt(ts_raw, "%Y-%m-%d %H:%M:%S")
            if dt is None:
                dt = _parse_dt(ts_raw, "%Y-%m-%d %H:%M:%S.%f")
            if dt is None:
                continue
            skipped = str(row.get("skipped", "")).strip().lower() in ("true", "1", "yes")
            category = (row.get("category") or row.get("emotion") or "").strip().lower()
            if skipped or not category:
                continue
            trials.append(
                {
                    "trial_index": int(row.get("trial_index") or len(trials) + 1),
                    "timestamp": dt,
                    "category": category,
                    "video_path": row.get("video_path", ""),
                }
            )
    return trials


def discover_stimulus_logs(root: Path | str | None = None) -> list[Path]:
    base = Path(root or DEFAULT_STIMULUS_ROOT)
    if not base.exists():
        return []
    return sorted(base.rglob("stimuli_log_*.csv"))


def locate_stimulus_log(
    acquisition_dt: datetime | None,
    *,
    root: Path | str | None = None,
    tolerance_sec: float = DEFAULT_MATCH_TOLERANCE_SEC,
    log_paths: list[Path] | None = None,
) -> StimulusLogMatch | None:
    """Match acquisition time to nearest stimuli_log_*.csv (±tolerance_sec)."""
    if acquisition_dt is None:
        return None

    candidates = log_paths if log_paths is not None else discover_stimulus_logs(root)
    best: StimulusLogMatch | None = None

    for path in candidates:
        log_fn_dt = _log_filename_datetime(path)
        trials = _read_stimuli_csv(path)
        first_trial_dt = trials[0]["timestamp"] if trials else None

        for ref_dt, source in (
            (log_fn_dt, "filename"),
            (first_trial_dt, "first_trial"),
        ):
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


def trials_to_eeg_events(
    trials: list[dict[str, Any]],
    acquisition_dt: datetime,
    *,
    eeg_duration_sec: float | None = None,
) -> list[tuple[float, str]]:
    """Convert absolute log timestamps to seconds relative to EEG recording start."""
    events: list[tuple[float, str]] = []
    for trial in trials:
        onset = (trial["timestamp"] - acquisition_dt).total_seconds()
        if onset < -5.0:
            continue
        if eeg_duration_sec is not None and onset > eeg_duration_sec:
            continue
        events.append((onset, trial["category"]))
    return events


def _event_label_strings(events: list) -> set[str]:
    out: set[str] = set()
    for item in events or []:
        if isinstance(item, dict):
            out.add(str(item.get("label", item.get("condition", ""))).strip().lower())
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.add(str(item[1]).strip().lower())
    return {x for x in out if x}


def _normalize_existing_audio1_events(events: list) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for item in events:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            onset, label = float(item[0]), item[1]
        elif isinstance(item, dict):
            onset = float(item.get("onset", item.get("timestamp", 0)))
            label = item.get("label", item.get("emotion", item.get("category", "")))
        else:
            continue
        if isinstance(label, str) and label.lower() in AUDIO1_EMOTIONS:
            out.append((onset, label.lower()))
            continue
        try:
            code = int(label)
        except (TypeError, ValueError):
            continue
        emo = MARKER_TO_EMOTION.get(code)
        if emo:
            out.append((onset, emo))
    return out


def inject_audio1_events(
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
    """
    Attach emotion-labeled events to EEGData for 音频1 when raw file has no markers.
    Skips if events already present unless force=True.
    """
    if paradigm != "音频1":
        return InjectedEvents(events=list(getattr(eeg_data, "events", []) or []), match=None, reason="not_audio1")

    existing = list(getattr(eeg_data, "events", []) or [])
    if existing and not force:
        normalized = _normalize_existing_audio1_events(existing)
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
        syn = synthetic_events_for_paradigm("音频1", duration)
        if len(syn) >= 2 and len({e[1] for e in syn}) >= 2:
            return InjectedEvents(events=syn, match=None, reason="synthetic_fallback")
        return None

    match = locate_stimulus_log(acq_dt, root=root, tolerance_sec=tolerance_sec, log_paths=log_paths)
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
    if len(events) < 2:
        syn_inj = _try_synthetic()
        if syn_inj:
            return syn_inj
        return InjectedEvents(events=existing, match=match, reason="insufficient_in_window_events")

    distinct = len({e[1] for e in events})
    if distinct < 2:
        syn_inj = _try_synthetic()
        if syn_inj:
            return syn_inj
        return InjectedEvents(events=existing, match=match, reason="single_emotion_only")

    return InjectedEvents(events=events, match=match, reason="ok")


def apply_injection_to_eeg(eeg_data: Any, injection: InjectedEvents) -> None:
    """Mutate EEGData in place with injected events and metadata."""
    if injection.reason not in ("ok", "existing_events", "synthetic_fallback"):
        return
    if injection.events:
        eeg_data.events = list(injection.events)
    if injection.reason == "synthetic_fallback":
        meta = dict(getattr(eeg_data, "metadata", {}) or {})
        meta["stimulus_log"] = {
            "synthetic": True,
            "n_events": len(injection.events),
            "labels": sorted({e[1] for e in injection.events}),
        }
        eeg_data.metadata = meta
        return
    if injection.reason != "ok":
        return
    meta = dict(getattr(eeg_data, "metadata", {}) or {})
    meta["stimulus_log"] = {
        "path": str(injection.match.log_path) if injection.match else "",
        "delta_sec": injection.match.delta_sec if injection.match else None,
        "n_events": len(injection.events),
        "labels": sorted({e[1] for e in injection.events}),
        "match_source": injection.match.source if injection.match else "",
        "tolerance_sec": DEFAULT_MATCH_TOLERANCE_SEC,
    }
    eeg_data.metadata = meta


def audit_audio1_coverage(
    records: list[dict],
    *,
    root: Path | str | None = None,
    tolerance_sec: float = DEFAULT_MATCH_TOLERANCE_SEC,
) -> dict[str, Any]:
    """Estimate how many 音频1 tasks would gain emotion labels from stimulus logs."""
    log_paths = discover_stimulus_logs(root)
    audio1 = [r for r in records if r.get("paradigm") == "音频1"]
    seen_tasks: set[str] = set()
    matchable = 0
    details: list[dict] = []

    for rec in audio1:
        tid = rec.get("task_id") or rec.get("record_id") or ""
        if tid in seen_tasks:
            continue
        seen_tasks.add(tid)

        raw = rec.get("raw_file") or ""
        acq = parse_acquisition_datetime(raw, rec.get("task_meta"))
        match = locate_stimulus_log(acq, root=root, tolerance_sec=tolerance_sec, log_paths=log_paths)
        ok = bool(match and match.trials and len({t["category"] for t in match.trials}) >= 2)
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
                "emotions": sorted({t["category"] for t in match.trials}) if match and match.trials else [],
            }
        )

    return {
        "total_audio1_unique": len(seen_tasks),
        "matchable_with_emotions": matchable,
        "log_files_found": len(log_paths),
        "tolerance_sec": tolerance_sec,
        "details": details,
    }
