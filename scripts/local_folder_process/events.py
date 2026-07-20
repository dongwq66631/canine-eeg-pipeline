"""Wired (BrainVision) embedded marker normalization for local folder pipeline."""
from __future__ import annotations

from pathlib import Path

AUDIO1_MARKERS = {11: "happy", 12: "fear", 13: "angry", 14: "curious"}
MARKER_EXP_START = 0x01
MARKER_EXP_END = 0x02
MARKER_FREQ_START_BASE = 0x10
MARKER_FLIP_BASE = 0x20
MARKER_FREQ_END_BASE = 0x30
FREQ_CODE_MAX = 50

# 图片刺激：起始标记 + 图片索引 0~15
MARKER_START = {
    "human": 1,
    "dog": 17,
    "house": 33,
    "grating": 49,
    "blank": 65,
}
IMAGE_CATEGORIES = tuple(MARKER_START.keys())

# vep3.py（图片2-人、狗情绪）：物种×情绪 marker，按情绪分组
# human happy=11 neutral=12 threatening=13; dog happy=21 neutral=22 threatening=23
VEP3_MARKERS = {
    11: "happy",
    12: "neutral",
    13: "threatening",
    21: "happy",
    22: "neutral",
    23: "threatening",
    # 部分 gtech 记录 dog 侧误打成 10/9/8（见 becca_vep 实测 block 序）
    10: "happy",
    9: "neutral",
    8: "threatening",
}
VEP3_SPECIES_EMOTION = {
    11: ("human", "happy"),
    12: ("human", "neutral"),
    13: ("human", "threatening"),
    21: ("dog", "happy"),
    22: ("dog", "neutral"),
    23: ("dog", "threatening"),
    10: ("dog", "happy"),
    9: ("dog", "neutral"),
    8: ("dog", "threatening"),
}
VEP3_CONTROL_MARKERS = {100, 200, 250, 255}  # baseline / block / recovery / end
VEP3_EMOTIONS = ("happy", "neutral", "threatening")
# 分段/特征分组：人/狗 × 情绪（与输出文件名一致）
VEP3_GROUPS = (
    "human_happy",
    "dog_happy",
    "human_neutral",
    "dog_neutral",
    "human_threatening",
    "dog_threatening",
)
# gtech loader 会把 11–14 先解成音频名；仅 11–14 会变字符串，故映射为人侧
VEP3_AUDIO_STRING_REMAP = {
    "happy": "happy",
    "fear": "neutral",
    "angry": "threatening",
    "anger": "threatening",
    "curious": "neutral",
    "neutral": "neutral",
    "threatening": "threatening",
}
VEP3_AUDIO_STRING_TO_GROUP = {
    "happy": "human_happy",
    "fear": "human_neutral",
    "angry": "human_threatening",
    "anger": "human_threatening",
    "curious": "human_neutral",
    "neutral": "human_neutral",
    "threatening": "human_threatening",
    "human_happy": "human_happy",
    "human_neutral": "human_neutral",
    "human_threatening": "human_threatening",
    "dog_happy": "dog_happy",
    "dog_neutral": "dog_neutral",
    "dog_threatening": "dog_threatening",
}
VEP3_PARADIGM_ALIASES = ("图片2-人、狗情绪", "图片2", "vep3", "人狗情绪")

# 频闪真实刺激频率 (Hz)；freq_code = Hz × 10 → 5→0.5, 10→1, 15→1.5, 20→2
DEFAULT_FLICKER_FREQS_HZ = (0.5, 1.0, 1.5, 2.0)
DEFAULT_FLICKER_FREQ_SNAP_TOL = 0.05

# BrainVision 有线 flip 对：marker 4/5→0.5Hz, 10/11→1Hz, 14/15→1.5Hz, 8/9→2Hz
WIRED_FLICKER_PAIR_TO_FREQ_CODE = {
    4: 5, 5: 5,
    10: 10, 11: 10,
    14: 15, 15: 15,
    8: 20, 9: 20,
    20: 20,
}


def freq_code_to_hz(freq_code: int) -> str:
    """freq_code = freq(Hz) × 10，如 5 → 0.5Hz，20 → 2Hz。"""
    return f"{freq_code / 10.0:g}"


def decode_flicker_marker(code: int) -> tuple[str, str | None] | None:
    if code == MARKER_EXP_START:
        return ("exp_start", None)
    if code == MARKER_EXP_END:
        return ("exp_end", None)
    # 注意：flip 区间 (0x20+) 与 freq_start 区间 (0x10+) 存在重叠
    # （例如 43/53/63 既在 freq_start 区间也可能被误判）。flip 标记的语义优先级
    # 更高，必须先于 freq_start 判断，否则 vep1 的 flip_on 标记会被 freq_start 吞掉。
    if MARKER_FLIP_BASE <= code <= MARKER_FLIP_BASE + (FREQ_CODE_MAX << 1) + 1:
        offset = code - MARKER_FLIP_BASE
        state = offset & 1
        freq_code = offset >> 1
        if freq_code <= FREQ_CODE_MAX:
            freq = freq_code_to_hz(freq_code)
            return ("flip_on" if state == 1 else "flip_off", freq)
    if MARKER_FREQ_START_BASE <= code <= MARKER_FREQ_START_BASE + FREQ_CODE_MAX:
        return ("freq_start", freq_code_to_hz(code - MARKER_FREQ_START_BASE))
    if MARKER_FREQ_END_BASE <= code <= MARKER_FREQ_END_BASE + FREQ_CODE_MAX:
        return ("freq_end", freq_code_to_hz(code - MARKER_FREQ_END_BASE))
    return None


def marker_to_image_category(code: int) -> str | None:
    try:
        val = int(code)
    except (TypeError, ValueError):
        return None
    for cat, start in MARKER_START.items():
        if start <= val <= start + 15:
            return cat
    return None


def _iter_onset_label(events: list) -> list[tuple[float, object]]:
    out: list[tuple[float, object]] = []
    for item in events or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((float(item[0]), item[1]))
        elif isinstance(item, dict):
            out.append((
                float(item.get("onset", item.get("timestamp", 0))),
                item.get("label", item.get("category", item.get("emotion", ""))),
            ))
    return out


def _canonical_flicker_hz(hz: float, cfg: dict | None = None) -> str | None:
    """将 Hz 吸附到配置的真实频率集合（默认 0.5/1/1.5/2）。"""
    targets = (cfg or {}).get("flicker_freqs_hz") or list(DEFAULT_FLICKER_FREQS_HZ)
    tol = float((cfg or {}).get("flicker_freq_snap_tol", DEFAULT_FLICKER_FREQ_SNAP_TOL))
    for target in targets:
        t = float(target)
        if abs(hz - t) <= tol:
            return f"{t:g}"
    return None


def _freq_code_to_canonical_hz(freq_code: int, cfg: dict | None = None) -> str | None:
    return _canonical_flicker_hz(freq_code / 10.0, cfg)


def _wired_simple_marker_to_hz(code: int, cfg: dict | None = None) -> str | None:
    """BrainVision Stimulus/S N：flip 对映射或 freq_code=Hz×10。"""
    if code in (MARKER_EXP_START, MARKER_EXP_END):
        return None
    pair_map = (cfg or {}).get("wired_flicker_pair_to_freq_code") or WIRED_FLICKER_PAIR_TO_FREQ_CODE
    if code in pair_map:
        return _freq_code_to_canonical_hz(int(pair_map[code]), cfg)
    if 400 <= code < 600:
        freq_code = (code - 400) // 10
        if code % 10 == 1:
            return _freq_code_to_canonical_hz(freq_code, cfg)
        return None
    if 300 <= code < 400:
        return _freq_code_to_canonical_hz(code - 300, cfg)
    return _freq_code_to_canonical_hz(code, cfg)


def marker_to_flicker_hz(code: int, cfg: dict | None = None) -> str | None:
    """
    有线频闪 marker → Hz 标签。
    优先 0x10/0x20/0x30 协议；否则 flip 对 / freq_code (Hz×10)。
    """
    decoded = decode_flicker_marker(code)
    if decoded:
        etype, freq = decoded
        if etype in ("flip_on", "freq_start") and freq:
            try:
                return _canonical_flicker_hz(float(freq), cfg)
            except ValueError:
                pass
        return None
    return _wired_simple_marker_to_hz(code, cfg)


def normalize_wired_flicker_events(events: list, cfg: dict | None = None) -> list[tuple[float, str]]:
    """
    有线频闪：解析 0x10/0x20/0x30 协议；flip_on 优先，否则 freq_start。
    频率统一映射为 0.5 / 1 / 1.5 / 2 Hz（freq_code = Hz×10）。
    """
    flip_on: list[tuple[float, str]] = []
    freq_start: list[tuple[float, str]] = []

    for onset, label in _iter_onset_label(events):
        try:
            code = int(label)
        except (TypeError, ValueError):
            continue
        decoded = decode_flicker_marker(code)
        if decoded:
            etype, freq = decoded
            if etype == "flip_on" and freq:
                hz = _canonical_flicker_hz(float(freq), cfg) if freq else None
                if hz:
                    flip_on.append((onset, hz))
            elif etype == "freq_start" and freq:
                hz = _canonical_flicker_hz(float(freq), cfg) if freq else None
                if hz:
                    freq_start.append((onset, hz))
            continue
        hz = _wired_simple_marker_to_hz(code, cfg)
        if hz:
            freq_start.append((onset, hz))

    out = flip_on if flip_on else freq_start
    out.sort(key=lambda x: x[0])
    return out


def normalize_wired_image_events(events: list) -> list[tuple[float, str]]:
    """人/狗/房子/光栅/空白：marker = MARKER_START[cat] + index(0~15)。"""
    out: list[tuple[float, str]] = []
    for onset, label in _iter_onset_label(events):
        try:
            code = int(label)
        except (TypeError, ValueError):
            cat = str(label).lower() if isinstance(label, str) else None
            if cat in IMAGE_CATEGORIES:
                out.append((onset, cat))
            continue
        cat = marker_to_image_category(code)
        if cat:
            out.append((onset, cat))
    out.sort(key=lambda x: x[0])
    return out


def normalize_wired_audio1_events(events: list) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for onset, label in _iter_onset_label(events):
        if isinstance(label, str) and label.lower() in AUDIO1_MARKERS.values():
            out.append((onset, label.lower()))
            continue
        try:
            emo = AUDIO1_MARKERS.get(int(label))
        except (TypeError, ValueError):
            emo = None
        if emo:
            out.append((onset, emo))
    out.sort(key=lambda x: x[0])
    return out


def is_vep3_paradigm(paradigm: str) -> bool:
    p = str(paradigm or "").strip()
    if p in VEP3_PARADIGM_ALIASES:
        return True
    return "图片2" in p and ("情绪" in p or "狗" in p)


def _species_emotion_group(species: str, emotion: str) -> str:
    return f"{species}_{emotion}"


def normalize_vep3_emotion_events(events: list) -> list[tuple[float, str]]:
    """vep3.py: marker → species_emotion group (e.g. human_happy); skip control codes.

    gtech loader 将 11–14 解成 happy/fear/angry 字符串（人侧）；狗侧多为 21–23 或 10/9/8 整型。
    """
    out: list[tuple[float, str]] = []
    for onset, label in _iter_onset_label(events):
        if isinstance(label, str):
            key = label.lower().strip().replace("-", "_").replace(" ", "_")
            group = VEP3_AUDIO_STRING_TO_GROUP.get(key)
            if group:
                out.append((onset, group))
                continue
            # "human/happy" or "dog_neutral" already handled; try species/emotion split
            if "/" in key:
                sp, em = key.split("/", 1)
                em = VEP3_AUDIO_STRING_REMAP.get(em, em)
                if sp in ("human", "dog") and em in VEP3_EMOTIONS:
                    out.append((onset, _species_emotion_group(sp, em)))
                    continue
        try:
            code = int(label)
        except (TypeError, ValueError):
            continue
        if code in VEP3_CONTROL_MARKERS:
            continue
        pair = VEP3_SPECIES_EMOTION.get(code)
        if pair:
            out.append((onset, _species_emotion_group(pair[0], pair[1])))
    out.sort(key=lambda x: x[0])
    return out


def apply_embedded_events(
    eeg_data,
    paradigm: str,
    cfg: dict,
    *,
    source_path: Path | None = None,
) -> tuple[list, str, list[dict] | None]:
    """
    返回 (events, reason, extra_meta)。
    extra_meta 可含 vep2_pairing 试次明细。

    路由策略：
    - .vhdr 文件：优先 R/S 配对（Stimulus+Response），失败后回退到 marker 值映射
    - 非 .vhdr 文件（HDF5 等）：直接按 marker 值映射，不走 R/S 配对
    """
    if not cfg.get("prefer_embedded_events", True):
        return list(getattr(eeg_data, "events", []) or []), "disabled", None

    stem = Path(source_path).stem if source_path else ""
    if getattr(eeg_data, "source_path", "") and not stem:
        stem = Path(eeg_data.source_path).stem

    src = Path(source_path) if source_path else None
    is_vhdr = src is not None and src.suffix.lower() == ".vhdr"

    # ── .vhdr 文件：优先 R/S 配对 ──
    if is_vhdr and paradigm == "频闪":
        from vep1_events import extract_vep1_events_from_vhdr, is_vep1_session

        if is_vep1_session(stem, cfg):
            max_lag = float(cfg.get("vep1_pair_max_lag_sec", cfg.get("vep2_pair_max_lag_sec", 2.0)))
            paired, trials = extract_vep1_events_from_vhdr(source_path, cfg, max_lag_sec=max_lag)
            if paired:
                return paired, "vep1_rs_paired", trials

    if is_vhdr and paradigm == "图片人房子狗":
        from vep2_events import extract_vep2_events_from_vhdr, is_vep2_session

        if is_vep2_session(stem, cfg):
            max_lag = float(cfg.get("vep2_pair_max_lag_sec", 2.0))
            paired, trials = extract_vep2_events_from_vhdr(source_path, max_lag_sec=max_lag)
            if paired:
                return paired, "vep2_rs_paired", trials

    # ── 非 .vhdr（HDF5 等）或 R/S 配对失败：直接按 marker 值映射 ──
    existing = list(getattr(eeg_data, "events", []) or [])
    if not existing:
        return [], "no_embedded_markers", None

    if paradigm == "频闪":
        norm = normalize_wired_flicker_events(existing, cfg)
        if norm:
            return norm, "embedded_flicker_markers", None
    elif paradigm == "图片人房子狗":
        norm = normalize_wired_image_events(existing)
        if norm:
            return norm, "embedded_image_markers", None
    elif is_vep3_paradigm(paradigm):
        norm = normalize_vep3_emotion_events(existing)
        if norm:
            return norm, "embedded_vep3_markers", None
    elif paradigm in ("音频1", "音频2-换新素材", "音频2", "视频"):
        norm = normalize_wired_audio1_events(existing)
        if len(norm) >= 1 and len({e[1] for e in norm}) >= 1:
            return norm, "embedded_audio_markers", None

    return existing, "embedded_raw", None
