#!/usr/bin/env python3
"""Audit 频闪 / 图片人房子狗 stimulus log matching coverage."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.stimulus_log import audit_audio1_coverage
from canine_eeg.stimulus_log_flicker import audit_flicker_coverage
from canine_eeg.stimulus_log_image import audit_image_coverage


def main() -> int:
    audit_path = ROOT / "output" / "_mvp_audit.json"
    records = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else []

    audio = audit_audio1_coverage(records)
    flicker = audit_flicker_coverage(records)
    image = audit_image_coverage(records)

    print("=== 音频1 ===")
    print(f"unique: {audio['total_audio1_unique']}  matchable: {audio['matchable_with_emotions']}  logs: {audio['log_files_found']}")
    print("\n=== 频闪 ===")
    print(f"unique: {flicker['total_flicker_unique']}  matchable: {flicker['matchable_with_freqs']}  logs: {flicker['log_files_found']}")
    for d in flicker["details"][:8]:
        flag = "OK" if d["matched"] else "--"
        print(f"  {flag} {d.get('subject','?'):8} delta={d['delta_sec']} flips={d['n_flips']} freqs={d['frequencies_hz']}  {Path(d['raw_file']).name}")

    print("\n=== 图片人房子狗 ===")
    print(f"unique: {image['total_image_unique']}  matchable: {image['matchable_with_categories']}  logs: {image['log_files_found']}")
    for d in image["details"][:8]:
        flag = "OK" if d["matched"] else "--"
        print(f"  {flag} {d.get('subject','?'):8} delta={d['delta_sec']} trials={d['n_trials']} cats={d['categories']}  {Path(d['raw_file']).name}")

    out = ROOT / "output" / "_erp_log_audit.json"
    out.write_text(
        json.dumps({"audio1": audio, "flicker": flicker, "image": image}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
