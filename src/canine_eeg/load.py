"""V13 data import: multi-format load, unit standardization, EEG/IMU separation."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from canine_eeg.config import SKILL_SCRIPTS

if SKILL_SCRIPTS is not None and SKILL_SCRIPTS.exists():
    sys.path.insert(0, str(SKILL_SCRIPTS))

IMU_PREFIXES = ("Acc", "Gyro", "Quat")

# gtech Smarting HDF5: fallback labels when XML has no ChannelName (EEG1..EEG8 slot order)
GTECH_8CH_DEFAULT_NAMES = ["Fp1", "F3", "P3", "O1", "Fp2", "F4", "O2", "P4"]
GTECH_EMOTION_MARKERS = {11: "happy", 12: "fear", 13: "angry", 14: "curious"}


@dataclass
class EEGData:
    eeg_signal: np.ndarray  # ch x samples, uV
    fs: float
    channel_names: list[str]
    has_imu: bool = False
    imu_signal: np.ndarray | None = None
    imu_channel_names: list[str] = field(default_factory=list)
    unit: str = "uV"
    events: list[tuple[float, Any]] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    source_path: str = ""


def fallback_detect_imu(channel_names: list[str]) -> tuple[bool, list[str], list[str]]:
    imu = [c for c in channel_names if c.upper().startswith(tuple(p.upper() for p in IMU_PREFIXES))]
    eeg = [c for c in channel_names if c not in imu]
    return bool(imu), eeg, imu


def separate_eeg_imu(signal: np.ndarray, channel_names: list[str], registry_channel_count: int | None):
    has_imu_by_name, eeg_by_name, imu_by_name = fallback_detect_imu(channel_names)
    warning = None
    if registry_channel_count is not None:
        eeg_by_pos = channel_names[:registry_channel_count]
        imu_by_pos = channel_names[registry_channel_count:]
        if set(eeg_by_pos) != set(eeg_by_name):
            warning = "name_and_position_mismatch"
        eeg_channels, imu_channels = eeg_by_pos, imu_by_pos
    else:
        eeg_channels, imu_channels = eeg_by_name, imu_by_name
        warning = "no_registry_channel_count_fallback_to_name_only"
    eeg_idx = [channel_names.index(c) for c in eeg_channels]
    imu_idx = [channel_names.index(c) for c in imu_channels]
    eeg_signal = signal[eeg_idx, :]
    imu_signal = signal[imu_idx, :] if imu_idx else None
    return eeg_signal, imu_signal, eeg_channels, imu_channels, warning


def standardize_unit_to_uv(
    eeg_signal: np.ndarray,
    source_format: str,
    *,
    input_unit: str | None = None,
) -> tuple[np.ndarray, str]:
    if input_unit and input_unit.lower() in ("uv", "µv", "microvolt"):
        eeg_signal = eeg_signal.astype(np.float64)
        p95 = float(np.percentile(np.abs(eeg_signal), 95))
        if p95 > 5000:
            eeg_signal = eeg_signal / 1e3
            return eeg_signal, "auto_corrected_from_nV_or_gain_mismatch"
        return eeg_signal, "verified_uV"
    fmt = source_format.lower()
    # gtech Smarting HDF5 RawData/Samples are already microvolts; skip V/nV heuristics.
    if fmt == "gtech_hdf5":
        return eeg_signal.astype(np.float64), "gtech_hdf5_uv"
    if fmt in ("edf", "bdf", "brainvision", "eeglab", "cnt", "gdf"):
        eeg_signal = eeg_signal * 1e6
    p95 = float(np.percentile(np.abs(eeg_signal), 95))
    if p95 < 0.01:
        eeg_signal = eeg_signal * 1e6
        return eeg_signal, "auto_corrected_from_V"
    if p95 > 5000:
        eeg_signal = eeg_signal / 1e3
        return eeg_signal, "auto_corrected_from_nV_or_gain_mismatch"
    return eeg_signal, "verified_uV"


def infer_symmetric_pairs(channel_names: list[str]) -> list[list[str]]:
    pairs: list[list[str]] = []
    parsed: dict[str, dict[int, str]] = {}
    for ch in channel_names:
        m = re.match(r"([A-Za-z]+)(\d+)$", ch)
        if m:
            parsed.setdefault(m.group(1), {})[int(m.group(2))] = ch
    for nums in parsed.values():
        for odd in [n for n in nums if n % 2 == 1]:
            even = odd + 1
            if even in nums:
                pairs.append([nums[odd], nums[even]])
    return pairs


def _parse_header_value(line: str) -> str:
    if ":" in line:
        return line.split(":", 1)[1].strip().replace("：", "").strip()
    return ""


def load_cn_eeg_export_txt(path: Path) -> tuple[np.ndarray, float, list[str], dict, list[tuple[float, Any]]] | None:
    """
    脑电数据导出文件 | 格式版本 V1.0（Smarting 等设备常用导出格式，扩展名常为 .txt）。
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    meta: dict[str, Any] = {"format": "cn_eeg_export_v1"}
    fs = 250.0
    ch_names: list[str] = []
    n_events_declared = 0
    for line in lines[:30]:
        if "采样率" in line:
            m = re.search(r"([\d.]+)\s*Hz", line, re.I)
            if m:
                fs = float(m.group(1))
        if "事件数量" in line:
            m = re.search(r"(\d+)", line)
            if m:
                n_events_declared = int(m.group(1))
        if "列说明" in line:
            parts = [p.strip() for p in re.split(r"[/,\t]", _parse_header_value(line)) if p.strip()]
            ch_names = [p for p in parts if p not in ("时间", "相对时间")]

    events: list[tuple[float, Any]] = []
    data_start = None
    for i, line in enumerate(lines):
        if "脑电数据" in line and "====" in line:
            data_start = i + 1
            break
    if data_start is None:
        return None

    hdr_idx = 0
    for i, line in enumerate(lines):
        if "事件信息" in line:
            hdr_idx = i + 1
            break
    while hdr_idx < (data_start or len(lines)):
        row = lines[hdr_idx].strip()
        if not row or row.startswith("#") or "事件格式" in row or "====" in row:
            hdr_idx += 1
            continue
        if "脑电数据" in row:
            break
        parts = row.split()
        if len(parts) >= 2:
            try:
                onset = float(parts[0])
                label = parts[2] if len(parts) >= 3 else parts[1]
                events.append((onset, label))
            except ValueError:
                pass
        hdr_idx += 1
        if n_events_declared and len(events) >= n_events_declared:
            break

    hdr_idx = data_start
    while hdr_idx < len(lines):
        row = lines[hdr_idx].strip()
        if not row or row.startswith("#"):
            hdr_idx += 1
            continue
        sep = "\t" if "\t" in row else ","
        parts = [p.strip() for p in row.split(sep)]
        if len(parts) >= 2 and parts[0] in ("相对时间", "时间"):
            if not ch_names:
                ch_names = parts[1:]
            hdr_idx += 1
            break
        hdr_idx += 1
    if not ch_names:
        return None
    rows: list[list[float]] = []
    sep = "\t"
    for line in lines[hdr_idx:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sep = "\t" if "\t" in line else ","
        parts = [p.strip() for p in line.split(sep)]
        if len(parts) < len(ch_names) + 1:
            continue
        try:
            vals = [float(parts[i + 1].replace(" ", "")) for i in range(len(ch_names))]
        except ValueError:
            continue
        rows.append(vals)
    if not rows:
        return None
    data = np.array(rows, dtype=np.float64).T
    meta["n_samples"] = data.shape[1]
    meta["n_channels"] = data.shape[0]
    meta["n_events"] = len(events)
    return data, fs, ch_names, meta, events


def compute_health_report(eeg: np.ndarray, fs: float, channel_names: list[str]) -> dict:
    """V13 §12.1 简化版：幅值 + delta 占比。"""
    from scipy.signal import welch

    mean_abs = np.mean(np.abs(eeg), axis=1)
    rms = np.sqrt(np.mean(eeg**2, axis=1))
    freqs, psd = welch(eeg, fs=fs, axis=-1)
    delta_idx = (freqs >= 0.5) & (freqs <= 4)
    total = np.maximum(psd.sum(axis=-1), 1e-12)
    delta_ratio = psd[:, delta_idx].sum(axis=-1) / total
    low_amp_ch = [channel_names[i] for i, v in enumerate(mean_abs) if v < 5.0]
    return {
        "mean_abs_amplitude_uv": {channel_names[i]: round(float(v), 2) for i, v in enumerate(mean_abs)},
        "rms_uv": {channel_names[i]: round(float(v), 2) for i, v in enumerate(rms)},
        "delta_ratio_mean": round(float(np.mean(delta_ratio)), 4),
        "delta_ratio_per_channel": {channel_names[i]: round(float(v), 4) for i, v in enumerate(delta_ratio)},
        "low_amplitude_channels": low_amp_ch,
        "overall_mean_abs_uv": round(float(np.mean(mean_abs)), 2),
    }


def _raw_to_eegdata(
    data_v: np.ndarray,
    ch_names: list[str],
    fs: float,
    ext: str,
    path: Path,
    device: dict | None,
    extra_meta: dict | None = None,
) -> EEGData:
    data_uv, unit_note = standardize_unit_to_uv(
        data_v, ext,
        input_unit="uV" if (extra_meta or {}).get("edf_loader") == "tolerant_manual" else None,
    )
    reg_count = device.get("channel_count") if device else None
    eeg, imu, eeg_ch, imu_ch, split_warn = separate_eeg_imu(data_uv, ch_names, reg_count)
    meta = {
        "source_format": ext,
        "unit_note": unit_note,
        "channel_split_warning": split_warn,
        "symmetric_pairs": infer_symmetric_pairs(eeg_ch),
        "health": compute_health_report(eeg, fs, eeg_ch),
        "n_channels_source": len(ch_names),
        "n_channels_eeg": len(eeg_ch),
    }
    if extra_meta:
        meta.update(extra_meta)
    event_list = list(extra_meta.get("events") or []) if extra_meta else []
    return EEGData(
        eeg_signal=eeg,
        fs=fs,
        channel_names=eeg_ch,
        has_imu=imu is not None and imu.size > 0,
        imu_signal=imu,
        imu_channel_names=imu_ch,
        metadata=meta,
        source_path=str(path),
        events=event_list,
    )


def _parse_edf_signal_header(data: bytes, ns: int) -> dict[str, list]:
    off = 256
    fields: dict[str, list] = {}
    spec = [
        ("labels", 16),
        ("transducer", 80),
        ("physical_dim", 8),
        ("physical_min", 8),
        ("physical_max", 8),
        ("digital_min", 8),
        ("digital_max", 8),
        ("prefilter", 80),
        ("n_samps", 8),
        ("reserved", 32),
    ]
    for name, width in spec:
        block = data[off : off + ns * width]
        vals = [block[i * width : (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
        fields[name] = vals
        off += ns * width
    fields["_header_end"] = off
    return fields


def _edf_num_field(text: str, default: float) -> float:
    text = (text or "").strip().replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return default


def _is_aux_edf_channel(label: str) -> bool:
    up = label.upper().strip()
    if not up or up.startswith("EDF "):
        return True
    if up in ("REF", "TRIGGER", "EVENT", "AX", "AY", "AZ"):
        return True
    if up.startswith("IMP"):
        return True
    if "ANNOT" in up:
        return True
    return False


def _select_edf_eeg_channels(labels: list[str]) -> list[int]:
    """Keep EEG channels; drop standalone REF/trigger/IMU/impedance/annotation/aux."""
    eeg_named = [i for i, label in enumerate(labels) if label.upper().strip().startswith("EEG")]
    if eeg_named:
        return eeg_named
    picks = [i for i, label in enumerate(labels) if not _is_aux_edf_channel(label)]
    return picks or list(range(min(8, len(labels))))


def load_edf_tolerant(path: Path) -> tuple[np.ndarray, float, list[str], dict] | None:
    """
    Fallback EDF/EDF+C loader when MNE fails on non-numeric prefilter strings
    (e.g. 'Non-Filtered', 'NA') or mis-declared header bytes.
    """
    data = path.read_bytes()
    if len(data) < 512:
        return None
    try:
        ns = int(data[252:256].decode("latin-1").strip())
        record_len = float(data[244:252].decode("latin-1").strip() or "1")
    except ValueError:
        return None
    if ns <= 0 or record_len <= 0:
        return None

    hdr = _parse_edf_signal_header(data, ns)
    header_end = int(hdr["_header_end"])
    labels = hdr["labels"]
    n_samps = [int(v) if v else 0 for v in hdr["n_samps"]]
    record_bytes = sum(n_samps) * 2
    if record_bytes <= 0:
        return None
    n_records = (len(data) - header_end) // record_bytes
    if n_records <= 0:
        return None

    picks = _select_edf_eeg_channels(labels)

    def _scale_for(idx: int) -> tuple[float, float]:
        phys_min = _edf_num_field(hdr["physical_min"][idx], -9830.0)
        phys_max = _edf_num_field(hdr["physical_max"][idx], 9830.0)
        dig_min = _edf_num_field(hdr["digital_min"][idx], -32767.0)
        dig_max = _edf_num_field(hdr["digital_max"][idx], 32767.0)
        scale = (phys_max - phys_min) / max(dig_max - dig_min, 1e-12)
        offset_phys = phys_min - dig_min * scale
        return scale, offset_phys

    ch_data: list[list[np.ndarray]] = []
    ch_names: list[str] = []
    units: list[str] = []

    for rec in range(n_records):
        rec_start = header_end + rec * record_bytes
        raw = np.frombuffer(data[rec_start : rec_start + record_bytes], dtype="<i2")
        offset = 0
        rec_parts: list[np.ndarray] = []
        for n in n_samps:
            rec_parts.append(raw[offset : offset + n])
            offset += n
        if rec == 0:
            for idx in picks:
                units.append(hdr["physical_dim"][idx] or "uV")
                ch_names.append(labels[idx])
                ch_data.append([])
        for j, idx in enumerate(picks):
            scale, offset_phys = _scale_for(idx)
            ch_data[j].append(rec_parts[idx].astype(np.float64) * scale + offset_phys)

    stacked = [np.concatenate(parts) for parts in ch_data]
    signal = np.stack(stacked, axis=0)
    samples_per_record = [n_samps[i] for i in picks]
    sfreq = float(np.mean([n / record_len for n in samples_per_record if n > 0]))
    meta = {
        "edf_loader": "tolerant_manual",
        "n_channels_source": len(picks),
        "n_channels_file": ns,
        "prefilter_values": [hdr["prefilter"][i] for i in picks],
        "physical_unit": units,
    }
    return signal, sfreq, ch_names, meta


def _mne_annotation_events(raw) -> list[tuple[float, Any]]:
    """Extract onset/label pairs from MNE Raw annotations (EDF+/BDF)."""
    ann = getattr(raw, "annotations", None)
    if ann is None or len(ann) == 0:
        return []
    out: list[tuple[float, Any]] = []
    for onset, desc in zip(ann.onset, ann.description):
        label = str(desc).strip()
        if not label or label.upper() in ("START", "END", "NEW SEGMENT"):
            continue
        try:
            label_val: Any = int(float(label))
        except ValueError:
            label_val = label
        out.append((float(onset), label_val))
    return out


def _extract_xdf_events(path: Path) -> list[tuple[float, Any]]:
    """Parse marker/marker stream from XDF; onsets relative to first EEG sample."""
    try:
        import pyxdf
    except ImportError:
        return []

    try:
        streams, _ = pyxdf.load_xdf(str(path))
    except Exception:
        return []

    eeg_t0: float | None = None
    events: list[tuple[float, Any]] = []

    for stream in streams:
        info = stream.get("info") or {}
        stype = (info.get("type") or [""])[0] if info.get("type") else ""
        stype_up = stype.upper()
        ts_raw = stream.get("time_stamps")
        ts = np.array(ts_raw if ts_raw is not None else [], dtype=np.float64)
        if "EEG" in stype_up and eeg_t0 is None and len(ts):
            eeg_t0 = float(ts[0])
        is_marker = "MARKER" in stype_up or stype_up in ("EVENTS", "TRIGGERS")
        if not is_marker:
            continue
        series = stream.get("time_series")
        if series is None:
            series = []
        for j, raw_val in enumerate(series):
            if j >= len(ts):
                break
            val = raw_val
            if isinstance(val, np.ndarray):
                val = val.flat[0] if val.size else None
            elif isinstance(val, (list, tuple)):
                val = val[0] if val else None
            if val is None:
                continue
            try:
                label: Any = int(val)
            except (TypeError, ValueError):
                label = str(val).strip()
                if not label:
                    continue
            rel = float(ts[j]) - (eeg_t0 or float(ts[0]))
            if rel >= -1.0:
                events.append((rel, label))

    events.sort(key=lambda x: x[0])
    return events


def _normalize_gtech_channel_names(channel_names: list[str]) -> list[str]:
    """Keep HDF5 electrode names; only normalize casing (FP1->Fp1), no position remap."""
    from canine_eeg.montage_remap import normalize_electrode

    return [normalize_electrode(c) or c for c in channel_names]


def _extract_gtech_hdf5_events(path: Path, fs: float) -> list[tuple[float, Any]]:
    """Parse gtech HDF5 AsynchronData markers to seconds from recording start.

    Emotion markers (11–14) are returned as string labels ("happy", "fear", …).
    All other markers are returned as raw integer values so that downstream
    paradigm routing (VEP image / flicker / etc.) can decode them via
    marker_to_image_category() or marker_to_flicker_hz().
    """
    if fs <= 0:
        return []
    try:
        import h5py
    except ImportError:
        return []
    try:
        with h5py.File(path, "r") as f:
            if "AsynchronData/Time" not in f or "AsynchronData/Value" not in f:
                return []
            times = np.asarray(f["AsynchronData/Time"][()]).reshape(-1)
            vals = np.asarray(f["AsynchronData/Value"][()]).reshape(-1)
    except OSError:
        return []

    events: list[tuple[float, Any]] = []
    for t_raw, val in zip(times, vals):
        ival = int(val)
        emo = GTECH_EMOTION_MARKERS.get(ival)
        if emo:
            events.append((float(t_raw) / fs, emo))
        else:
            events.append((float(t_raw) / fs, ival))
    events.sort(key=lambda x: x[0])
    return events


def _parse_gtech_hdf5_meta(path: Path) -> tuple[float, list[str], int]:
    """Return (fs, channel_names, n_samples) from gtech Smarting HDF5."""
    import xml.etree.ElementTree as ET

    try:
        import h5py
    except ImportError:
        return 256.0, [], 0

    fs = 256.0
    ch_names: list[str] = []
    n_samples = 0
    try:
        with h5py.File(path, "r") as f:
            if "RawData/Samples" not in f:
                return fs, ch_names, 0
            n_samples = int(f["RawData/Samples"].shape[0])
            n_ch = int(f["RawData/Samples"].shape[1])
            desc = ""
            if "RawData/AcquisitionTaskDescription" in f:
                arr = np.asarray(f["RawData/AcquisitionTaskDescription"][()])
                if arr.size:
                    v = arr.flat[0]
                    desc = v.decode("utf-8", "ignore") if isinstance(v, bytes) else str(v)
    except OSError:
        return fs, ch_names, 0

    if desc:
        try:
            root = ET.fromstring(desc)
            for el in root.iter():
                tag = el.tag.split("}")[-1]
                if tag == "SamplingFrequency" and el.text:
                    fs = float(el.text)
                if tag == "ChannelName" and el.text:
                    ch_names.append(el.text)
        except ET.ParseError:
            pass

    if len(ch_names) != n_ch:
        ch_names = list(GTECH_8CH_DEFAULT_NAMES[:n_ch]) if n_ch <= len(GTECH_8CH_DEFAULT_NAMES) else [
            f"EEG{i + 1}" for i in range(n_ch)
        ]
    return fs, ch_names, n_samples


def _load_gtech_hdf5(path: Path, device: dict | None) -> EEGData | None:
    try:
        import h5py
    except ImportError:
        return None

    fs, ch_names, n_samples = _parse_gtech_hdf5_meta(path)
    if n_samples <= 0:
        return None

    try:
        with h5py.File(path, "r") as f:
            samples = f["RawData/Samples"][:].astype(np.float64)
    except OSError:
        return None

    # RawData/Samples values are microvolts (not Volts).
    data_uv = samples.T
    ch_names = _normalize_gtech_channel_names(ch_names)
    events = _extract_gtech_hdf5_events(path, fs)
    extra: dict[str, Any] = {"gtech_hdf5": True}
    if events:
        extra["events"] = events
        extra["event_source"] = "gtech_hdf5_async"
    return _raw_to_eegdata(data_uv, ch_names, fs, "gtech_hdf5", path, device, extra)


def _extract_file_events(path: Path, ext: str) -> list[tuple[float, Any]]:
    """Best-effort event extraction independent of EEG channel loading."""
    if ext in ("hdf5", "h5"):
        fs, _, n_samples = _parse_gtech_hdf5_meta(path)
        if n_samples > 0:
            return [(t, e) for t, e in _extract_gtech_hdf5_events(path, fs)]
        return []
    if ext == "xdf":
        return _extract_xdf_events(path)
    if ext in ("edf", "bdf"):
        import mne

        loader = mne.io.read_raw_bdf if ext == "bdf" else mne.io.read_raw_edf
        try:
            raw = loader(str(path), preload=False, verbose=False)
            return _mne_annotation_events(raw)
        except Exception:
            return []
    return []


def _load_edf_path(path: Path, device: dict | None) -> EEGData | None:
    import mne

    try:
        raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
        events = _mne_annotation_events(raw)
        picks = [
            i for i, ch in enumerate(raw.ch_names)
            if "status" not in ch.lower() and "trig" not in ch.lower()
        ]
        raw = raw.pick(picks)
        raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})
        extra: dict[str, Any] = {"edf_loader": "mne"}
        if events:
            extra["events"] = events
            extra["event_source"] = "mne_annotations"
        return _raw_to_eegdata(
            raw.get_data(), list(raw.ch_names), float(raw.info["sfreq"]), "edf", path, device,
            extra,
        )
    except (ValueError, RuntimeError):
        parsed = load_edf_tolerant(path)
        if not parsed:
            return None
        data, fs, ch_names, extra = parsed
        ann_events = _extract_file_events(path, "edf")
        if ann_events:
            extra["events"] = ann_events
            extra["event_source"] = "mne_annotations"
        return _raw_to_eegdata(data, ch_names, fs, "edf", path, device, extra)


def load_eeg_file(filepath: str | Path, device: dict | None = None) -> EEGData | None:
    path = Path(filepath)
    if not path.exists():
        return None
    ext = path.suffix.lower().lstrip(".")

    if ext == "txt":
        parsed = load_cn_eeg_export_txt(path)
        if parsed:
            data, fs, ch_names, extra, events = parsed
            extra["events"] = events
            return _raw_to_eegdata(data, ch_names, fs, ext, path, device, extra)

    if ext == "edf":
        return _load_edf_path(path, device)

    if ext in ("hdf5", "h5"):
        return _load_gtech_hdf5(path, device)

    # 不支持的扩展名：不再引用不存在的 preprocessing 模块（架构问题 #3）
    return None
