#!/usr/bin/env python3
"""Smoke-test ERP pipeline on local EEG files when available."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.erp_analysis import run_paradigm_erp
from canine_eeg.load import load_eeg_file
from canine_eeg.output import DEFAULT_PARADIGMS, route_by_paradigm
from canine_eeg.process import process_eeg
from canine_eeg.stimulus_log import apply_injection_to_eeg
from canine_eeg.stimulus_log_flicker import inject_flicker_events
from canine_eeg.stimulus_log_image import inject_image_events


def _try_file(path: Path, paradigm: str) -> None:
    eeg = load_eeg_file(path)
    if eeg is None:
        print(f"  load fail: {path.name}")
        return
    if paradigm == "频闪":
        inj = inject_flicker_events(eeg, paradigm=paradigm, raw_filename=path.name)
    else:
        inj = inject_image_events(eeg, paradigm=paradigm, raw_filename=path.name)
    apply_injection_to_eeg(eeg, inj)
    print(f"  {path.name} | inject={inj.reason} | events={len(eeg.events)}")
    if not eeg.events:
        return
    proc = process_eeg(eeg)
    cfg = route_by_paradigm([paradigm], DEFAULT_PARADIGMS)
    out_dir = ROOT / "output" / "erp_test" / paradigm
    erp = run_paradigm_erp(
        proc["eeg_clean"], eeg.fs, eeg.channel_names, eeg.events, cfg,
        subject="test", paradigm=paradigm, output_dir=out_dir,
    )
    print(f"    ERP status={erp.get('status')} plots={erp.get('plot_paths')}")


def main() -> int:
    print("=== ERP smoke test ===")
    tested = 0
    for path in sorted(ROOT.glob("data/downloads/**/*")):
        if not path.is_file():
            continue
        name = path.name.lower()
        if "vep1" in name or "flicker" in name or "pingshan" in name:
            _try_file(path, "频闪")
            tested += 1
        elif "vep2" in name or "vep3" in name or "peopledog" in name:
            _try_file(path, "图片人房子狗")
            tested += 1
        if tested >= 4:
            break
    if tested == 0:
        print("No local VEP sample files under data/downloads/ — log audit only.")
        print("Run: python scripts/audit_erp_logs.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
