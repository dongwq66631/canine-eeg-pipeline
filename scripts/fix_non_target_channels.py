#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

import sys

sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import MAT_ROOT, load_config
from canine_eeg.feishu_client import (
    LarkCliError,
    clear_record_attachment_field,
    list_records,
    upload_record_attachment,
)
from canine_eeg.montage_remap import (
    STANDARD_MONTAGE,
    apply_remap_to_mat_dict,
    fallback_mapping_for_channels,
    mapping_from_channel_names,
)
from canine_eeg.output import resolve_feature_path
from canine_eeg.result_fields import PROCESSING_RESULT_FIELD_IDS as RF, attachment_field_ids


TASK_FIELDS = {
    "processed": "fldLsUNN5C",
    "segment": "fldIHicm4H",
    "feature": "fld4UR7dFj",
}


def _cell_scalar(v):
    if isinstance(v, list):
        return v[0] if v else ""
    return v if v is not None else ""


def _safe_name(s: str) -> str:
    return (s or "unknown").replace("/", "_")


def _target_projection(names: list[str]) -> list[str]:
    wanted = [c for c in STANDARD_MONTAGE if c in names]
    return wanted if wanted else names


def _is_old_or_non_target(names: list[str]) -> bool:
    if any(re.fullmatch(r"EEG\d+", n, flags=re.I) for n in names):
        return True
    return names != _target_projection(names)


def _load_channel_names(path: Path) -> list[str]:
    d = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    ch = d.get("channel_names", d.get("ch_names"))
    if ch is None:
        return []
    return [str(x).strip() for x in np.atleast_1d(ch).tolist()]


def _paths_for_row(run_dir: Path, subject: str, paradigm: str) -> dict[str, list[Path]]:
    base = f"{_safe_name(subject)}_{_safe_name(paradigm)}"
    out = {"clean": [], "segment": [], "feature": []}
    clean = run_dir / f"{base}_clean.mat"
    if clean.exists():
        out["clean"].append(clean)
    seg = run_dir / f"{base}_segment.mat"
    if seg.exists():
        out["segment"].append(seg)
        feat = resolve_feature_path(seg)
        if feat and feat.suffix == ".mat" and feat.exists():
            out["feature"].append(feat)
    for p in sorted(run_dir.glob(f"{base}_*_segment.mat")):
        if p not in out["segment"]:
            out["segment"].append(p)
        feat = resolve_feature_path(p)
        if feat and feat.suffix == ".mat" and feat.exists() and feat not in out["feature"]:
            out["feature"].append(feat)
    return out


def _retry(label: str, fn, tries: int = 3):
    last = None
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            if i < tries:
                time.sleep(2 * i)
    raise RuntimeError(f"{label} failed after {tries} tries: {last}") from last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="data/cache/non_target_record_ids.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    fids = [
        RF["task_record_id"],
        RF["subject_id"],
        RF["paradigm"],
        RF["run_id"],
        RF["clean_attachment"],
        RF["segment_attachment"],
        RF["feature_attachment"],
    ]
    rows = []
    page = None
    while True:
        kw = dict(
            base_token=cfg["results_base_token"],
            table_id=cfg["table_ids"]["processing_results"],
            field_names=fids,
            limit=200,
        )
        if page:
            kw["page_token"] = page
        data = list_records(**kw)["data"]
        rows.extend(zip(data.get("record_id_list") or [], data.get("data") or []))
        if not data.get("has_more"):
            break
        page = data.get("page_token")

    targets = []
    for rid, row in rows:
        task_id = _cell_scalar(row[0])
        subject = _cell_scalar(row[1])
        paradigm = _cell_scalar(row[2])
        run_id = _cell_scalar(row[3])
        run_dir = MAT_ROOT / run_id
        paths = _paths_for_row(run_dir, subject, paradigm)
        checked = []
        bad = []
        for k in ("clean", "segment", "feature"):
            for p in paths[k]:
                checked.append(str(p))
                names = _load_channel_names(p)
                if names and _is_old_or_non_target(names):
                    bad.append({"file": str(p), "channels": names})
        if bad:
            targets.append(
                {
                    "result_record_id": rid,
                    "task_record_id": task_id,
                    "subject": subject,
                    "paradigm": paradigm,
                    "run_id": run_id,
                    "issues": bad,
                }
            )

    export_path = ROOT / args.export
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text(json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported {len(targets)} target rows -> {export_path}")

    if args.dry_run:
        return 0

    att_res = attachment_field_ids()
    fixed = 0
    for t in targets:
        run_dir = MAT_ROOT / t["run_id"]
        paths = _paths_for_row(run_dir, t["subject"], t["paradigm"])
        changed = False
        for kind in ("clean", "segment", "feature"):
            for p in paths[kind]:
                d = sio.loadmat(str(p), squeeze_me=True, struct_as_record=False)
                names = [str(x).strip() for x in np.atleast_1d(d.get("channel_names", d.get("ch_names"))).tolist()]
                if not names or not _is_old_or_non_target(names):
                    continue
                mapping = fallback_mapping_for_channels(names) or mapping_from_channel_names(names)
                if mapping is None:
                    continue
                try:
                    out = apply_remap_to_mat_dict(d, mapping)
                except ValueError:
                    # Some legacy files contain 1D signal placeholders; normalize labels only.
                    out = dict(d)
                    idx, new_names = mapping.source_indices_and_names(names)
                    if not new_names:
                        continue
                    narr = np.array(new_names, dtype=object)
                    out["channel_names"] = narr
                    if "ch_names" in out:
                        out["ch_names"] = narr
                    out["n_channels"] = len(new_names)
                sio.savemat(str(p), {k: v for k, v in out.items() if not k.startswith("__")})
                changed = True
        if not changed:
            continue

        # reupload result table
        uploads_res = [
            (att_res["clean_attachment"], paths["clean"]),
            (att_res["segment_attachment"], paths["segment"]),
            (att_res["feature_attachment"], paths["feature"]),
        ]
        for fid, files in uploads_res:
            existing = [p for p in files if p.exists()]
            if not existing:
                continue
            _retry(
                f"clear results {t['result_record_id']} {fid}",
                lambda fid=fid: clear_record_attachment_field(
                    cfg["results_base_token"], cfg["table_ids"]["processing_results"], t["result_record_id"], fid
                ),
            )
            for p in existing:
                _retry(
                    f"upload results {t['result_record_id']} {p.name}",
                    lambda p=p, fid=fid: upload_record_attachment(
                        cfg["results_base_token"],
                        cfg["table_ids"]["processing_results"],
                        t["result_record_id"],
                        fid,
                        p,
                        replace=False,
                    ),
                )

        # reupload task table
        if t["task_record_id"]:
            uploads_task = [
                (TASK_FIELDS["processed"], paths["clean"]),
                (TASK_FIELDS["segment"], paths["segment"]),
                (TASK_FIELDS["feature"], paths["feature"]),
            ]
            for fid, files in uploads_task:
                existing = [p for p in files if p.exists()]
                if not existing:
                    continue
                _retry(
                    f"clear task {t['task_record_id']} {fid}",
                    lambda fid=fid: clear_record_attachment_field(
                        cfg["task_base_token"], cfg["task_table_id"], t["task_record_id"], fid
                    ),
                )
                for p in existing:
                    _retry(
                        f"upload task {t['task_record_id']} {p.name}",
                        lambda p=p, fid=fid: upload_record_attachment(
                            cfg["task_base_token"],
                            cfg["task_table_id"],
                            t["task_record_id"],
                            fid,
                            p,
                            replace=False,
                        ),
                    )
        fixed += 1
        print(f"fixed+reuploaded: result={t['result_record_id']} task={t['task_record_id']}")

    print(f"done fixed rows: {fixed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

