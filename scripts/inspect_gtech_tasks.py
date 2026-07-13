#!/usr/bin/env python3
"""Diagnose why gtech tasks fail with unsupported/empty EEG."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from backfill_skipped import fetch_tasks_by_ids
from canine_eeg.config import DOWNLOAD_ROOT, ensure_dirs, load_config
from canine_eeg.feishu_client import download_attachment
from canine_eeg.load import _parse_gtech_hdf5_meta, load_eeg_file

IDS = [
    "recvohmoXM9WSR",
    "recvohmPNIkpNn",
    "recvoFvgKxWzNG",
    "recvoLiGp8Acbo",
    "recvoLw7d6IqSB",
    "recvoLxM9IUJps",
]


def inspect_hdf5(path: Path) -> dict:
    info: dict = {"path": str(path), "exists": path.exists(), "size_bytes": None}
    if not path.exists():
        info["error"] = "file missing"
        return info
    info["size_bytes"] = path.stat().st_size
    info["suffix"] = path.suffix.lower()
    fs, ch_names, n_samples = _parse_gtech_hdf5_meta(path)
    info["hdf5_fs"] = fs
    info["hdf5_channels"] = ch_names
    info["hdf5_n_samples"] = n_samples
    try:
        import h5py

        with h5py.File(path, "r") as f:
            info["hdf5_keys"] = list(f.keys())
            if "RawData" in f:
                info["rawdata_keys"] = list(f["RawData"].keys())
            else:
                info["rawdata_keys"] = []
    except Exception as exc:
        info["hdf5_open_error"] = str(exc)
    eeg = load_eeg_file(path)
    info["load_eeg_file_ok"] = eeg is not None
    if eeg is not None:
        info["loaded_shape"] = list(eeg.eeg_signal.shape)
        info["loaded_fs"] = eeg.fs
        info["loaded_format"] = eeg.metadata.get("format")
    else:
        if info["suffix"] not in {".hdf5", ".h5"}:
            info["likely_reason"] = f"not HDF5 (suffix={info['suffix']})"
        elif info["size_bytes"] == 0:
            info["likely_reason"] = "empty file"
        elif info["hdf5_n_samples"] <= 0:
            info["likely_reason"] = "HDF5 missing RawData/Samples or zero samples"
        else:
            info["likely_reason"] = "load_eeg_file returned None for unknown reason"
    return info


def main() -> int:
    os.chdir(ROOT)
    ensure_dirs()
    cfg = load_config()
    tasks = fetch_tasks_by_ids(cfg, IDS)
    print(f"tasks found: {len(tasks)}\n")
    for task in tasks:
        rid = task["record_id"]
        paradigm = task.get("paradigm")
        subject = task.get("subject")
        device = task.get("device")
        atts = task.get("attachments") or []
        print("=" * 72)
        print(f"record_id: {rid}")
        print(f"subject: {subject}")
        print(f"paradigm: {paradigm}")
        print(f"device: {device}")
        print(f"attachments: {len(atts)}")
        if not atts:
            print("  ERROR: no attachments on task row")
            continue
        for i, att in enumerate(atts):
            fname = att.get("name", "raw")
            token = att.get("file_token")
            print(f"  [{i}] name={fname}")
            print(f"      file_token={token}")
            dl_dir = DOWNLOAD_ROOT / rid
            try:
                local_path = download_attachment(
                    cfg["task_base_token"],
                    cfg["task_table_id"],
                    rid,
                    token,
                    dl_dir,
                )
            except Exception as exc:
                print(f"      download_error: {exc}")
                continue
            print(f"      local_path: {local_path}")
            info = inspect_hdf5(Path(local_path))
            for k, v in info.items():
                print(f"      {k}: {v}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
