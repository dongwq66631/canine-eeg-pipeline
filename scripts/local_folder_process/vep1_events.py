"""
bonnie_vep1 等打标异常频闪数据：Stimulus+Response 配对 → R{r}S{s} → marker(S) → freq_code → Hz。

流程（与 vep2 配对相同，频率解码不同）：
  1. Stimulus S{n} + 2s 内 Response R{r} → R{r}S{n}
  2. marker = Stimulus 编号 n（即 freq_code，Hz×10；flip 对 8/9→20）
  3. 频率 Hz = freq_code / 10，吸附到 0.5 / 1 / 1.5 / 2
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from events import WIRED_FLICKER_PAIR_TO_FREQ_CODE, _canonical_flicker_hz
from rs_pairing import pair_stimulus_response, parse_stim_resp_from_vhdr


def is_vep1_session(stem: str, cfg: dict) -> bool:
    patterns = cfg.get("vep1_pairing_patterns") or ["vep1"]
    name = stem.lower()
    return any(p.lower() in name for p in patterns)


def stim_num_to_freq_code(stim_num: int, cfg: dict | None = None) -> int:
    """Stimulus 编号 → freq_code（flip 对 alias，如 8/9→20）。"""
    pair_map = (cfg or {}).get("wired_flicker_pair_to_freq_code") or WIRED_FLICKER_PAIR_TO_FREQ_CODE
    return int(pair_map.get(stim_num, stim_num))


def freq_code_to_hz(freq_code: int, cfg: dict | None = None) -> str | None:
    return _canonical_flicker_hz(freq_code / 10.0, cfg)


def rs_to_flicker_hz(resp_num: int, stim_num: int, cfg: dict | None = None) -> str | None:
    """R{r}S{s} → marker(stim_num) → freq_code → Hz。"""
    _ = resp_num  # Response 用于配对有效性；频率由 Stimulus 编号决定
    freq_code = stim_num_to_freq_code(stim_num, cfg)
    return freq_code_to_hz(freq_code, cfg)


def extract_vep1_events_from_vhdr(
    vhdr_path: Path | str,
    cfg: dict | None = None,
    *,
    max_lag_sec: float = 2.0,
) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    """返回 (events as (onset, hz_label), pairing detail records)。"""
    cfg = cfg or {}
    stim_events, resp_events, sfreq = parse_stim_resp_from_vhdr(vhdr_path)
    raw_pairs = pair_stimulus_response(
        stim_events, resp_events, sfreq, max_lag_sec=max_lag_sec,
    )

    trials: list[dict[str, Any]] = []
    for row in raw_pairs:
        r_num, s_num = row["resp_num"], row["stim_num"]
        marker = s_num
        freq_code = stim_num_to_freq_code(s_num, cfg)
        hz = freq_code_to_hz(freq_code, cfg)
        if hz is None:
            continue
        trials.append({
            **row,
            "marker": marker,
            "freq_code": freq_code,
            "flicker_freq": hz,
        })

    eeg_events = [(t["time_sec"], t["flicker_freq"]) for t in trials]
    return eeg_events, trials
