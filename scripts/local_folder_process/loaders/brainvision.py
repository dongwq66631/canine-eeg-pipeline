"""BrainVision (.vhdr + .eeg + .vmrk) loader via MNE."""
from __future__ import annotations

import re
from pathlib import Path

import mne
import numpy as np

from canine_eeg.load import EEGData, _raw_to_eegdata

_STIMULUS_RE = re.compile(r"Stimulus/S\s*(\d+)", re.I)
_DEFAULT_SKIP = frozenset({"jiedi", "gnd", "ref", "no", "status", "trigger"})


def _brainvision_to_uv(data: np.ndarray, *, header_unit: str = "uV") -> tuple[np.ndarray, str]:
    """
    BrainVision .vhdr 声明通道单位为 µV，但 MNE Raw.get_data() 返回的数量级通常接近伏特刻度
    （例如 p95≈6e-5，×1e6 后≈60µV，符合 EEG 幅值）。

    原始 .eeg 二进制 + Resolution(0.0488281 µV/LSB) → 物理量本是微伏；
    进入 MNE 后统一用 SI 浮点存储，故需换算到 pipeline 内部标准单位 µV。
    """
    p95 = float(np.percentile(np.abs(data), 95))
    if p95 < 0.01:
        # MNE 按伏特刻度（典型 1e-4~1e-3）→ 转 µV
        return data.astype(np.float64) * 1e6, "brainvision_mne_volts_to_uv"
    if p95 > 5000:
        # 极少数头文件标 nV 或增益异常
        return data.astype(np.float64) / 1e3, "brainvision_auto_nV_to_uv"
    # 已在 µV 量级（例如经其他工具预缩放）
    return data.astype(np.float64), "brainvision_already_uv"


def _parse_brainvision_events(raw: mne.io.BaseRaw) -> list[tuple[float, int | str]]:
    """Keep Stimulus/S markers; drop Response/R and segment boundaries."""
    events: list[tuple[float, int | str]] = []
    ann = raw.annotations
    for onset, desc in zip(ann.onset, ann.description):
        text = str(desc).strip()
        if not text or text.startswith("New Segment"):
            continue
        if text.lower().startswith("response/"):
            continue
        m = _STIMULUS_RE.search(text)
        if m:
            events.append((float(onset), int(m.group(1))))
            continue
        tail = text.split()[-1]
        try:
            events.append((float(onset), int(tail)))
        except ValueError:
            events.append((float(onset), text))
    events.sort(key=lambda x: x[0])
    return events


def load_brainvision(
    path: Path,
    device: dict | None = None,
    *,
    skip_channels: frozenset[str] | None = None,
) -> EEGData | None:
    if path.suffix.lower() != ".vhdr":
        return None
    skip = skip_channels or _DEFAULT_SKIP
    mne.set_log_level("ERROR")
    try:
        raw = mne.io.read_raw_brainvision(str(path), preload=True, verbose=False)
    except Exception:
        return None

    picks = [i for i, ch in enumerate(raw.ch_names) if ch.lower().strip() not in skip]
    if not picks:
        return None
    raw = raw.pick(picks)
    data_raw = raw.get_data().astype(np.float64)
    data_uv, unit_note = _brainvision_to_uv(data_raw)
    events = _parse_brainvision_events(raw)
    extra = {
        "format": "brainvision",
        "brainvision_header": path.name,
        "header_channel_unit": "uV",
        "event_source": "brainvision_stimulus",
        "unit_note": unit_note,
    }
    if events:
        extra["events"] = events
    # 已手动换算为 µV，避免 _raw_to_eegdata 对 brainvision 再 ×1e6
    extra["edf_loader"] = "tolerant_manual"
    return _raw_to_eegdata(
        data_uv,
        list(raw.ch_names),
        float(raw.info["sfreq"]),
        "brainvision",
        path,
        device,
        extra,
    )
