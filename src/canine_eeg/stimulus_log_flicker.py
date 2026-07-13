"""Stimulus log discovery and event injection for 频闪 (black_white.py / SSVEP)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from canine_eeg.stimulus_log import (
    DEFAULT_MATCH_TOLERANCE_SEC,
    DEFAULT_STIMULUS_ROOT,
    InjectedEvents,
    StimulusLogMatch,
    parse_acquisition_datetime,
)

from canine_eeg.synthetic_events import synthetic_events_for_paradigm

FLICKER_PROGRAM_DIRS = ("new", "")

_SSVEP_LOG_RE = re.compile(r"ssvep_log_(\d{8})_(\d{6})\.txt$", re.I)
_LOG_LINE_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+) - (?:\[UDP\] )?(.+)$"
)


def _parse_dt(text: str, fmt: str) -> datetime | None:
    try:
        return datetime.strptime(text.strip(), fmt)
    except ValueError:
        return None


def _log_filename_datetime(path: Path) -> datetime | None:
    m = _SSVEP_LOG_RE.search(path.name)
    if not m:
        return None
    d, t = m.groups()
    return _parse_dt(f"{d}_{t}", "%Y%m%d_%H%M%S")


def _freq_label(freq_code: int) -> str:
    return f"{freq_code / 10.0:g}"


def _parse_udp_marker(marker: str) -> dict[str, Any] | None:
    """Parse black_white.py markers: 3_5 (freq start), 4_5_1 (flip ON)."""
    parts = marker.strip().split("_")
    if not parts:
        return None
    if parts[0] == "3" and len(parts) == 2 and parts[1].isdigit():
        freq = _freq_label(int(parts[1]))
        return {"event_type": "freq_start", "flicker_freq": freq}
    if parts[0] == "4" and len(parts) == 3 and parts[1].isdigit() and parts[2] in ("0", "1"):
        freq = _freq_label(int(parts[1]))
        return {
            "event_type": "flip_on" if parts[2] == "1" else "flip_off",
            "flicker_freq": freq,
        }
    if parts[0] == "5" and len(parts) == 2 and parts[1].isdigit():
        return {"event_type": "freq_end", "flicker_freq": _freq_label(int(parts[1]))}
    return None


def _read_ssvep_log(path: Path) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _LOG_LINE_RE.match(line.strip())
        if not m:
            continue
        ts_raw, marker = m.groups()
        dt = _parse_dt(ts_raw, "%Y-%m-%d %H:%M:%S.%f")
        if dt is None:
            dt = _parse_dt(ts_raw, "%Y-%m-%d %H:%M:%S")
        parsed = _parse_udp_marker(marker)
        if dt is None or parsed is None:
            continue
        if parsed["event_type"] != "flip_on":
            continue
        trials.append(
            {
                "timestamp": dt,
                "flicker_freq": parsed["flicker_freq"],
                "category": parsed["flicker_freq"],
                "marker": marker,
            }
        )
    return trials


def discover_flicker_logs(root: Path | str | None = None) -> list[Path]:
    base = Path(root or DEFAULT_STIMULUS_ROOT)
    if not base.exists():
        return []
    logs = sorted(base.rglob("ssvep_log_*.txt"))
    # Prefer new/black_white.py logs under 范式/new
    return logs


def locate_flicker_log(
    acquisition_dt: datetime | None,
    *,
    root: Path | str | None = None,
    tolerance_sec: float = DEFAULT_MATCH_TOLERANCE_SEC,
    log_paths: list[Path] | None = None,
) -> StimulusLogMatch | None:
    if acquisition_dt is None:
        return None
    candidates = log_paths if log_paths is not None else discover_flicker_logs(root)
    best: StimulusLogMatch | None = None
    for path in candidates:
        log_fn_dt = _log_filename_datetime(path)
        trials = _read_ssvep_log(path)
        first_trial_dt = trials[0]["timestamp"] if trials else None
        for ref_dt, source in ((log_fn_dt, "filename"), (first_trial_dt, "first_flip")):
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


def inject_flicker_events(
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
    if paradigm != "频闪":
        return InjectedEvents(events=list(getattr(eeg_data, "events", []) or []), match=None, reason="not_flicker")

    existing = list(getattr(eeg_data, "events", []) or [])
    if existing and not force:
        normalized = _normalize_existing_flicker_events(existing)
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
        syn = synthetic_events_for_paradigm("频闪", duration)
        freqs = {e[1] for e in syn}
        if len(syn) >= 4 and len(freqs) >= 2:
            return InjectedEvents(events=syn, match=None, reason="synthetic_fallback")
        return None

    match = locate_flicker_log(acq_dt, root=root, tolerance_sec=tolerance_sec, log_paths=log_paths)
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

    events: list[tuple[float, str]] = []
    for trial in match.trials:
        onset = (trial["timestamp"] - acq_dt).total_seconds()
        if onset < -5.0:
            continue
        if duration is not None and onset > duration:
            continue
        events.append((onset, trial["flicker_freq"]))

    freqs = {e[1] for e in events}
    if len(events) < 4 or len(freqs) < 2:
        syn_inj = _try_synthetic()
        if syn_inj:
            return syn_inj
        return InjectedEvents(events=existing, match=match, reason="insufficient_flip_events")

    return InjectedEvents(events=events, match=match, reason="ok")


def _normalize_existing_flicker_events(events: list) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for item in events:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            onset, label = float(item[0]), item[1]
        elif isinstance(item, dict):
            onset = float(item.get("onset", item.get("timestamp", 0)))
            label = item.get("label", item.get("flicker_freq", ""))
        else:
            continue
        label_s = str(label)
        parsed = _parse_udp_marker(label_s)
        if parsed and parsed.get("event_type") == "flip_on":
            out.append((onset, parsed["flicker_freq"]))
            continue
        if isinstance(label, (int, float)):
            code = int(label)
            if 400 <= code < 600:
                freq_code = (code - 400) // 10
                if code % 10 == 1:
                    out.append((onset, _freq_label(freq_code)))
            elif 300 <= code < 400:
                out.append((onset, _freq_label(code - 300)))
        elif label_s.replace(".", "", 1).isdigit():
            out.append((onset, label_s))
    return out


def audit_flicker_coverage(
    records: list[dict],
    *,
    root: Path | str | None = None,
    tolerance_sec: float = DEFAULT_MATCH_TOLERANCE_SEC,
) -> dict[str, Any]:
    log_paths = discover_flicker_logs(root)
    flicker = [r for r in records if r.get("paradigm") == "频闪"]
    seen: set[str] = set()
    matchable = 0
    details: list[dict] = []

    for rec in flicker:
        tid = rec.get("task_id") or rec.get("record_id") or ""
        if tid in seen:
            continue
        seen.add(tid)
        raw = rec.get("raw_file") or ""
        acq = parse_acquisition_datetime(raw, rec.get("task_meta"))
        match = locate_flicker_log(acq, root=root, tolerance_sec=tolerance_sec, log_paths=log_paths)
        freqs = sorted({t["flicker_freq"] for t in match.trials}) if match and match.trials else []
        ok = bool(match and match.trials and len(freqs) >= 2)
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
                "n_flips": len(match.trials) if match else 0,
                "frequencies_hz": freqs,
            }
        )

    return {
        "total_flicker_unique": len(seen),
        "matchable_with_freqs": matchable,
        "log_files_found": len(log_paths),
        "tolerance_sec": tolerance_sec,
        "details": details,
    }
