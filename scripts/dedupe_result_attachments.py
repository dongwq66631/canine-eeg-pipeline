#!/usr/bin/env python3
"""Remove stale duplicate attachments from 处理结果 rows (keep best file per field)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from canine_eeg.config import load_config
from canine_eeg.feishu_client import LarkCliError, list_records, remove_record_attachments
from canine_eeg.result_fields import attachment_field_ids


ATT_FIELD_NAMES = {
    "segment": "分段文件",
    "clean": "清洗数据文件",
    "feature": "特征文件",
}
META_FIELD_NAMES = ["批次ID", "实验对象", "实验范式"]

AUDIO1_EMOTIONS = frozenset({"happy", "angry", "curious", "fear"})


def _cell_scalar(val):
    if isinstance(val, list):
        return val[0] if val else ""
    return val if val is not None else ""


def _normalize_attachments(val) -> list[dict]:
    if not val:
        return []
    if isinstance(val, dict):
        return [val]
    if isinstance(val, list):
        return [x for x in val if isinstance(x, dict) and x.get("file_token")]
    return []


def _safe_name(s: str) -> str:
    return (s or "unknown").replace("/", "_")


def score_attachment(name: str, subject: str, paradigm: str, field_kind: str) -> int:
    """Higher score = preferred keep candidate."""
    base = f"{_safe_name(subject)}_{_safe_name(paradigm)}"
    score = 0
    if name.startswith(base):
        score += 100
    elif _safe_name(subject) in name and _safe_name(paradigm) in name:
        score += 40
    else:
        score -= 80

    stem = name.rsplit(".", 1)[0]
    extra_parts = stem[len(base) :] if stem.startswith(base) else ""
    if extra_parts and extra_parts not in ("_segment", "_clean"):
        score += 25

    if field_kind == "feature":
        if name.endswith(".features.mat"):
            score += 40
        elif name.endswith(".features.json"):
            score += 5
    elif field_kind == "segment" and name.endswith("_segment.mat"):
        score += 10
    elif field_kind == "clean" and name.endswith("_clean.mat"):
        score += 10

    return score


def _is_legacy_audio1_generic(name: str, subject: str, paradigm: str) -> bool:
    """True for pre-emotion {subject}_音频1_segment(.features).mat without emotion token."""
    if paradigm != "音频1":
        return False
    if any(f"_{e}_" in name for e in AUDIO1_EMOTIONS):
        return False
    legacy = f"{_safe_name(subject)}_{_safe_name(paradigm)}_segment"
    return name.startswith(legacy) and (
        name.endswith("_segment.mat") or name.endswith("_segment.features.mat")
    )


def _group_suffix(name: str, subject: str, paradigm: str) -> str:
    """Group key from {subject}_{paradigm}_{group}_segment(.features).mat."""
    if _is_legacy_audio1_generic(name, subject, paradigm):
        return "__legacy_generic__"
    base = f"{_safe_name(subject)}_{_safe_name(paradigm)}_"
    if not name.startswith(base):
        return name
    rest = name[len(base) :]
    for tail in ("_segment.features.mat", "_segment.mat", "_clean.mat"):
        if rest.endswith(tail):
            token = rest[: -len(tail)]
            return token or name
    return name


def pick_keep(att_list: list[dict], subject: str, paradigm: str, field_kind: str) -> dict | None:
    if not att_list:
        return None
    if len(att_list) == 1:
        return att_list[0]
    best_idx = 0
    best_score = -10_000
    for i, att in enumerate(att_list):
        s = score_attachment(att.get("name", ""), subject, paradigm, field_kind)
        if s > best_score or (s == best_score and i > best_idx):
            best_score = s
            best_idx = i
    return att_list[best_idx]


def pick_keep_per_group(
    att_list: list[dict], subject: str, paradigm: str, field_kind: str,
) -> list[dict]:
    """Keep best attachment per emotion/category suffix; fall back to single best."""
    if not att_list:
        return []
    if len(att_list) == 1:
        return att_list
    groups: dict[str, dict] = {}
    for i, att in enumerate(att_list):
        name = att.get("name", "")
        key = _group_suffix(name, subject, paradigm)
        s = score_attachment(name, subject, paradigm, field_kind)
        prev = groups.get(key)
        if prev is None or s > prev["_score"] or (s == prev["_score"] and i > prev["_idx"]):
            groups[key] = {"att": att, "_score": s, "_idx": i}
    if paradigm == "音频1" and field_kind == "feature":
        has_emotions = any(k in AUDIO1_EMOTIONS for k in groups)
        if has_emotions and "__legacy_generic__" in groups:
            del groups["__legacy_generic__"]
        if has_emotions:
            groups = {k: v for k, v in groups.items() if k in AUDIO1_EMOTIONS}
    if len(groups) > 1:
        return [g["att"] for g in groups.values()]
    return [pick_keep(att_list, subject, paradigm, field_kind)]


def fetch_all_results(cfg: dict) -> list[dict]:
    table_id = cfg["table_ids"]["processing_results"]
    field_names = META_FIELD_NAMES + list(ATT_FIELD_NAMES.values())
    rows: list[dict] = []
    page = None
    while True:
        kw = dict(
            base_token=cfg["results_base_token"],
            table_id=table_id,
            field_names=field_names,
            limit=200,
        )
        if page:
            kw["page_token"] = page
        payload = list_records(**kw)
        data = payload.get("data", {})
        idx = {field_names[i]: i for i in range(len(field_names))}
        for rid, row in zip(data.get("record_id_list") or [], data.get("data") or []):
            rec = {
                "record_id": rid,
                "run_id": _cell_scalar(row[idx["批次ID"]]),
                "subject": _cell_scalar(row[idx["实验对象"]]),
                "paradigm": _cell_scalar(row[idx["实验范式"]]),
            }
            for key, fname in ATT_FIELD_NAMES.items():
                rec[key] = _normalize_attachments(row[idx[fname]])
            rows.append(rec)
        page = data.get("page_token")
        if not data.get("has_more") or not page:
            break
    return rows


def plan_removals(records: list[dict], att_ids: dict[str, str]) -> list[dict]:
    key_by_fid = {
        "segment_attachment": "segment",
        "clean_attachment": "clean",
        "feature_attachment": "feature",
    }
    plans: list[dict] = []
    for rec in records:
        subject = rec["subject"]
        paradigm = rec["paradigm"]
        for att_key, fid in att_ids.items():
            key = key_by_fid.get(att_key, att_key)
            if key not in ATT_FIELD_NAMES:
                continue
            att_list = rec.get(key) or []
            if len(att_list) <= 1:
                continue
            keep_list = pick_keep_per_group(att_list, subject, paradigm, key)
            if not keep_list:
                continue
            keep_tokens = {a["file_token"] for a in keep_list}
            remove = [a for a in att_list if a["file_token"] not in keep_tokens]
            if not remove:
                continue
            plans.append(
                {
                    "record_id": rec["record_id"],
                    "run_id": rec["run_id"],
                    "subject": subject,
                    "paradigm": paradigm,
                    "field_key": key,
                    "field_id": fid,
                    "keep": keep_list[0] if len(keep_list) == 1 else keep_list,
                    "keep_all": keep_list,
                    "remove": remove,
                }
            )
    return plans


def audit_stats(records: list[dict]) -> dict:
    batches: dict[str, dict] = {}
    multi = 0
    for rec in records:
        batch = rec.get("run_id") or "(empty)"
        batches.setdefault(batch, {"total": 0, "any_multi": 0})
        batches[batch]["total"] += 1
        if any(len(rec.get(k) or []) > 1 for k in ATT_FIELD_NAMES):
            batches[batch]["any_multi"] += 1
            multi += 1
    return {"total": len(records), "multi": multi, "batches": batches}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print removals without executing")
    parser.add_argument("--limit", type=int, default=0, help="max removal actions (0 = all)")
    parser.add_argument("--pause", type=float, default=0.25, help="seconds between API calls")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config()
    table_id = cfg["table_ids"]["processing_results"]
    att_ids = attachment_field_ids()

    records = fetch_all_results(cfg)
    before = audit_stats(records)
    print(f"Before: {before['total']} records, {before['multi']} with multi-attachment cells")
    for batch, s in sorted(before["batches"].items()):
        print(f"  {batch}: total={s['total']} any_multi={s['any_multi']}")

    plans = plan_removals(records, att_ids)
    total_remove = sum(len(p["remove"]) for p in plans)
    print(f"Planned: {len(plans)} cell cleanups, {total_remove} file_token removals")

    if not plans:
        print("Nothing to dedupe.")
        return 0

    shown = 0
    actions = 0
    errors = 0
    removed_count = 0

    for plan in plans:
        if args.limit and actions >= args.limit:
            break
        keep_name = [a.get("name", "?") for a in plan.get("keep_all") or [plan["keep"]]]
        remove_names = [a.get("name", "?") for a in plan["remove"]]
        if shown < 10:
            print(
                f"  {plan['record_id']} [{plan['run_id']}] {plan['subject']}/{plan['paradigm']} "
                f"{plan['field_key']}: keep={keep_name!r} remove={remove_names}"
            )
            shown += 1

        tokens = [a["file_token"] for a in plan["remove"]]
        if args.dry_run:
            removed_count += len(tokens)
            actions += 1
            continue

        try:
            remove_record_attachments(
                cfg["results_base_token"],
                table_id,
                plan["record_id"],
                plan["field_id"],
                tokens,
            )
            removed_count += len(tokens)
            actions += 1
            time.sleep(args.pause)
        except LarkCliError as exc:
            errors += 1
            print(f"  ERROR {plan['record_id']} {plan['field_key']}: {exc}", file=sys.stderr)

    if shown < len(plans):
        print(f"  ... and {len(plans) - shown} more cell cleanups")

    mode = "dry-run" if args.dry_run else "executed"
    print(
        f"Done ({mode}): actions={actions}, removed_tokens={removed_count}, errors={errors}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LarkCliError as exc:
        print("Feishu error:", exc, file=sys.stderr)
        raise SystemExit(1)
