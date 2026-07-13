"""BrainVision Stimulus/Response pairing shared by vep1 (flicker) and vep2 (image)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_STIM_RE = re.compile(r"Stimulus/S\s*(\d+)", re.I)
_RESP_RE = re.compile(r"Response/R\s*(\d+)", re.I)


def combo_label(resp_num: int, stim_num: int) -> str:
    return f"R{resp_num}S{stim_num}"


def parse_stim_resp_from_vhdr(vhdr_path: Path | str) -> tuple[list[tuple[int, int]], list[tuple[int, int]], float]:
    """Return (stim_events, resp_events, sfreq); each event is (sample, num)."""
    import mne

    path = Path(vhdr_path)
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_brainvision(str(path), preload=False, verbose=False)
    events, event_id = mne.events_from_annotations(raw)
    sfreq = float(raw.info["sfreq"])
    id_to_desc = {v: k for k, v in event_id.items()}

    stim_events: list[tuple[int, int]] = []
    resp_events: list[tuple[int, int]] = []

    for ev in events:
        sample = int(ev[0])
        code = int(ev[2])
        desc = str(id_to_desc.get(code, ""))
        m_s = _STIM_RE.search(desc)
        if m_s:
            stim_events.append((sample, int(m_s.group(1))))
            continue
        m_r = _RESP_RE.search(desc)
        if m_r:
            resp_events.append((sample, int(m_r.group(1))))

    stim_events.sort(key=lambda x: x[0])
    resp_events.sort(key=lambda x: x[0])
    return stim_events, resp_events, sfreq


def pair_stimulus_response(
    stim_events: list[tuple[int, int]],
    resp_events: list[tuple[int, int]],
    sfreq: float,
    *,
    max_lag_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """
    每个 Stimulus 匹配其后 max_lag_sec 内第一个 Response。
    返回 dict 含 time_sec / stim_num / resp_num / combo。
    """
    max_lag = max_lag_sec * sfreq
    pairs: list[dict[str, Any]] = []
    r_idx = 0

    for s_samp, s_num in stim_events:
        while r_idx < len(resp_events) and resp_events[r_idx][0] < s_samp:
            r_idx += 1
        found = None
        temp = r_idx
        while temp < len(resp_events) and resp_events[temp][0] - s_samp <= max_lag:
            found = resp_events[temp]
            break
        if not found:
            continue
        r_samp, r_num = found
        pairs.append({
            "time_sec": round(s_samp / sfreq, 4),
            "stim_num": s_num,
            "resp_num": r_num,
            "combo": combo_label(r_num, s_num),
            "stim_code": s_samp,
            "resp_code": r_samp,
        })
    return pairs
