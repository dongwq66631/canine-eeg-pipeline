#!/usr/bin/env python3
"""Audit 音频1 stimulus log matching coverage and smoke-test injection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.load import load_eeg_file
from canine_eeg.output import DEFAULT_PARADIGMS, route_by_paradigm, segment_trials
from canine_eeg.stimulus_log import (
    apply_injection_to_eeg,
    audit_audio1_coverage,
    inject_audio1_events,
)


def main() -> int:
    audit_path = ROOT / "output" / "_mvp_audit.json"
    records = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else []
    report = audit_audio1_coverage(records)
    print("=== COVERAGE AUDIT ===")
    print(f"unique 音频1: {report['total_audio1_unique']}")
    print(f"matchable: {report['matchable_with_emotions']}")
    print(f"log files: {report['log_files_found']}")
    print(f"tolerance: {report['tolerance_sec']} s")
    print()
    for d in report["details"]:
        flag = "OK" if d["matched"] else "--"
        name = Path(d["raw_file"]).name[:55]
        print(f"{flag} {d.get('subject','?'):10} delta={d['delta_sec']} n={d['n_trials']} {name}")
        if d["matched"] and d.get("log"):
            print(f"   log: {Path(d['log']).name} emotions: {d['emotions']}")

    print("\n=== LIVE TEST (local downloads) ===")
    tested = 0
    for path in sorted(ROOT.glob("data/downloads/**/*")):
        if not path.is_file():
            continue
        name_l = path.name.lower()
        if not any(k in name_l for k in ("voice", "yinpin", "shengyin", "audio", "unicornrecorder")):
            continue
        eeg = load_eeg_file(path)
        if eeg is None:
            print(f"load fail: {path.name}")
            continue
        inj = inject_audio1_events(eeg, paradigm="音频1", raw_filename=path.name)
        log_name = inj.match.log_path.name if inj.match else None
        print(f"{path.name} | reason={inj.reason} | events={len(inj.events)} | log={log_name}")
        if inj.reason == "ok":
            apply_injection_to_eeg(eeg, inj)
            cfg = route_by_paradigm(["音频1"], DEFAULT_PARADIGMS)
            seg, labels, strat = segment_trials(eeg.eeg_signal, eeg.fs, cfg, eeg.events)
            print(f"  strategy={strat} trials={seg.shape[1]} emotions={sorted(set(labels))}")
        tested += 1
        if tested >= 3:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
