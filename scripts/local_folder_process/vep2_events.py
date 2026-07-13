"""
bonnie_vep2 等打标异常数据：Stimulus/Response 配对 → R{r}S{s} → 标准 marker → 类别。

映射规则（Response 决定类别，Stimulus 决定类内索引 1~15）：
  R1 + S{n} → human   marker = 1  + (n-1)
  R2 + S{n} → dog     marker = 17 + (n-1)   例 R2S1 → 17
  R3 + S{n} → house   marker = 33 + (n-1)
  R4 + S{n} → grating marker = 49 + (n-1)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from events import MARKER_START, marker_to_image_category
from rs_pairing import combo_label, pair_stimulus_response, parse_stim_resp_from_vhdr

# Response 编号 → 刺激类别（R5 可扩展 blank）
RESPONSE_TO_CATEGORY: dict[int, str] = {
    1: "human",
    2: "dog",
    3: "house",
    4: "grating",
}


def is_vep2_session(stem: str, cfg: dict) -> bool:
    patterns = cfg.get("vep2_pairing_patterns") or ["vep2"]
    name = stem.lower()
    return any(p.lower() in name for p in patterns)


def rs_to_marker(resp_num: int, stim_num: int) -> int | None:
    cat = RESPONSE_TO_CATEGORY.get(resp_num)
    if not cat or not (1 <= stim_num <= 16):
        return None
    return MARKER_START[cat] + (stim_num - 1)


def rs_to_category(resp_num: int, stim_num: int) -> str | None:
    marker = rs_to_marker(resp_num, stim_num)
    if marker is None:
        return None
    return marker_to_image_category(marker)


def extract_vep2_events_from_vhdr(
    vhdr_path: Path | str,
    *,
    max_lag_sec: float = 2.0,
) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    """返回 (events for pipeline as (onset, category), pairing detail records)。"""
    stim_events, resp_events, sfreq = parse_stim_resp_from_vhdr(vhdr_path)
    raw_pairs = pair_stimulus_response(
        stim_events, resp_events, sfreq, max_lag_sec=max_lag_sec,
    )

    trials: list[dict[str, Any]] = []
    for row in raw_pairs:
        r_num, s_num = row["resp_num"], row["stim_num"]
        cat = rs_to_category(r_num, s_num)
        marker = rs_to_marker(r_num, s_num)
        if cat is None or marker is None:
            continue
        trials.append({
            **row,
            "marker": marker,
            "category": cat,
        })

    eeg_events = [(t["time_sec"], t["category"]) for t in trials]
    return eeg_events, trials


def extract_vep2_events_from_raw_events(
    raw_events: list,
    sfreq: float,
    *,
    max_lag_sec: float = 2.0,
) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    """从 BrainVision loader 已提取的 Stimulus 整数 events 无法做 R/S 配对；需 vhdr 路径。"""
    raise NotImplementedError("vep2 pairing requires .vhdr path for Stimulus/Response descriptions")
