#!/usr/bin/env python3
"""
Batch: Feishu task table 2026-07-13..17
  download → canine-eeg-hdf5-style preprocess/segment/features
  → upload clean/segment/feature → VEP ERP + emotion significance
  → analysis report (audio/video usable ratio + sig-diff ratio)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from scipy import stats

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PKG))

import loaders  # noqa: F401,E402
from canine_eeg.feishu_client import (  # noqa: E402
    LarkCliError,
    clear_record_attachment_field,
    update_record,
    upload_record_attachment,
)
from canine_eeg.output import make_run_id  # noqa: E402
from events import VEP3_EMOTIONS, VEP3_GROUPS, is_vep3_paradigm  # noqa: E402
from feishu_tasks import (  # noqa: E402
    TASK_FIELD_IDS,
    download_task_attachments,
    fetch_tasks_for_date_range,
    load_feishu_config,
    normalize_date,
)
from naming import task_from_feishu  # noqa: E402
from pipeline import process_one_file  # noqa: E402

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FEATURE_NAMES_17 = [
    "delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power",
    "total_power",
    "delta_relative", "theta_relative", "alpha_relative", "beta_relative", "gamma_relative",
    "peak_frequency", "mean_frequency", "median_frequency",
    "spectral_entropy", "spectral_centroid", "spectral_bandwidth",
]

CHANNEL_ORDER = ["Fp1", "F3", "P3", "O1", "Fp2", "F4", "O2", "P4", "Cz", "Oz", "T3", "T4"]

AUDIO_KEYS = ("音频", "voice", "audio")
VIDEO_KEYS = ("视频", "video", "vedio")
VEP_KEYS = ("图片2", "vep")


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _usable_label(row: dict) -> str:
    scoring = row.get("clean_scoring") or {}
    if row.get("exclude_recommended") or scoring.get("exclude_recommended"):
        return "否"
    qc = float(row.get("qc_score") or scoring.get("clean_qc_score") or 0)
    if qc >= 70:
        return "是-质量好"
    if qc >= 50:
        return "是-质量中等"
    if qc > 0:
        return "是"
    return "否"


def _is_audio_task(paradigm: str, stem: str) -> bool:
    blob = f"{paradigm} {stem}".lower()
    return any(k.lower() in blob for k in AUDIO_KEYS) and "视频" not in paradigm


def _is_video_task(paradigm: str, stem: str) -> bool:
    blob = f"{paradigm} {stem}".lower()
    return any(k.lower() in blob for k in VIDEO_KEYS)


def _is_vep_task(paradigm: str, stem: str) -> bool:
    if is_vep3_paradigm(paradigm):
        return True
    return "vep" in stem.lower()


def upload_outputs(
    feishu_cfg: dict,
    record_id: str,
    row: dict,
    *,
    report_path: Path | None = None,
) -> None:
    base = feishu_cfg["task_base_token"]
    table = feishu_cfg["task_table_id"]
    clean = Path(row["clean_path"]) if row.get("clean_path") else None
    segs = [Path(p) for p in (row.get("segment_paths") or []) if Path(p).exists()]
    feats = [Path(p) for p in (row.get("feature_paths") or []) if Path(p).exists()]

    if clean and clean.exists():
        upload_record_attachment(base, table, record_id, TASK_FIELD_IDS["processed"], clean, replace=True)
    if segs:
        clear_record_attachment_field(base, table, record_id, TASK_FIELD_IDS["segment"])
        for p in segs:
            upload_record_attachment(base, table, record_id, TASK_FIELD_IDS["segment"], p, replace=False)
    if feats:
        clear_record_attachment_field(base, table, record_id, TASK_FIELD_IDS["feature"])
        for p in feats:
            upload_record_attachment(base, table, record_id, TASK_FIELD_IDS["feature"], p, replace=False)
    if report_path and report_path.exists():
        upload_record_attachment(base, table, record_id, TASK_FIELD_IDS["report"], report_path, replace=True)

    fields: dict[str, Any] = {
        "处理后是否可用": _usable_label(row),
    }
    qc = row.get("qc_score")
    if qc is not None:
        fields["质量评分"] = round(float(qc), 1)
    update_record(base, table, record_id, fields)


def _load_feature_trials(feat_path: Path) -> tuple[list[str], np.ndarray, list[str]]:
    mat = sio.loadmat(str(feat_path), simplify_cells=True)
    names = mat.get("feature_names")
    if names is None:
        return [], np.empty((0, 0)), []
    if isinstance(names, np.ndarray):
        names = [str(x) for x in names.tolist()]
    else:
        names = [str(x) for x in names]
    feats = np.asarray(mat.get("features_mean"), dtype=float)
    if feats.ndim == 1:
        feats = feats.reshape(1, -1)
    labels = mat.get("trial_labels")
    if labels is None:
        labels = [""] * feats.shape[0]
    elif isinstance(labels, np.ndarray):
        labels = [str(x) for x in np.atleast_1d(labels).tolist()]
    else:
        labels = [str(x) for x in labels]
    return names, feats, labels


def plot_vep_erp(clean_path: Path, events: list, out_png: Path, title: str) -> dict:
    """Average ERP by species×emotion; epoch -200..+800 ms on O1/O2/Oz if present else all ch mean."""
    mat = sio.loadmat(str(clean_path), simplify_cells=True)
    eeg = np.asarray(mat["clean_data"], dtype=float)
    fs = float(mat.get("fs", 250))
    ch_names = [str(x) for x in np.atleast_1d(mat.get("channel_names")).tolist()]
    pre, post = int(0.2 * fs), int(0.8 * fs)
    roi = [i for i, n in enumerate(ch_names) if n in ("O1", "O2", "Oz", "P3", "P4")]
    if not roi:
        roi = list(range(min(eeg.shape[0], 8)))

    by_group: dict[str, list[np.ndarray]] = defaultdict(list)
    for onset, label in events:
        group = str(label).lower()
        if group not in VEP3_GROUPS:
            continue
        c = int(float(onset) * fs)
        s, e = c - pre, c + post
        if s < 0 or e > eeg.shape[1]:
            continue
        ep = eeg[np.ix_(roi, range(s, e))]
        bl = ep[:, :pre].mean(axis=1, keepdims=True)
        ep = ep - bl
        if np.nanmax(np.abs(ep)) > 100:
            continue
        by_group[group].append(ep.mean(axis=0))

    t = np.arange(-pre, post) / fs * 1000.0
    colors = {
        "human_happy": "#e74c3c",
        "dog_happy": "#c0392b",
        "human_neutral": "#3498db",
        "dog_neutral": "#2980b9",
        "human_threatening": "#2ecc71",
        "dog_threatening": "#27ae60",
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = {}
    for group in VEP3_GROUPS:
        trials = by_group.get(group) or []
        counts[group] = len(trials)
        if not trials:
            continue
        avg = np.mean(np.stack(trials, axis=0), axis=0)
        ax.plot(t, avg, color=colors[group], label=f"{group} (n={len(trials)})", lw=1.6)
    ax.axvline(0, color="#888", ls="--", lw=0.8)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (uV)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return {"counts": counts, "plot": str(out_png)}


def emotion_feature_significance(feature_paths: list[Path]) -> dict:
    """Kruskal-Wallis across condition groups for each of 17 features; return sig ratio."""
    buckets: dict[str, list[np.ndarray]] = defaultdict(list)
    feat_names: list[str] = []
    for fp in feature_paths:
        if not fp.exists():
            continue
        names, feats, labels = _load_feature_trials(fp)
        if feats.size == 0:
            continue
        if not feat_names:
            feat_names = names
        stem = fp.stem
        group_from_name = None
        for g in sorted(VEP3_GROUPS, key=len, reverse=True):
            if f"_{g}_" in f"_{stem}_" or stem.endswith(f"_{g}_feature") or f"_{g}." in f"_{stem}.":
                group_from_name = g
                break
        if group_from_name is None:
            for e in VEP3_EMOTIONS:
                if f"_{e}_" in f"_{stem}_" or stem.endswith(f"_{e}_feature"):
                    group_from_name = e
                    break
        for i in range(feats.shape[0]):
            emo = group_from_name or (labels[i].lower() if i < len(labels) else "")
            if emo in VEP3_GROUPS or emo in VEP3_EMOTIONS:
                pass
            elif emo in ("happy", "fear", "angry", "curious", "neutral", "threatening"):
                pass
            else:
                continue
            buckets[emo].append(feats[i])

    if len(buckets) < 2 or not feat_names:
        return {
            "n_emotions": len(buckets),
            "n_features_tested": 0,
            "n_significant": 0,
            "sig_ratio": 0.0,
            "per_feature": [],
            "emotion_counts": {k: len(v) for k, v in buckets.items()},
        }

    per = []
    n_sig = 0
    for fi, fname in enumerate(feat_names):
        groups = []
        for emo, rows in buckets.items():
            arr = np.stack(rows, axis=0)
            if arr.ndim == 1:
                continue
            if fi >= arr.shape[1]:
                continue
            col = arr[:, fi]
            col = col[np.isfinite(col)]
            if len(col) >= 2:
                groups.append(col)
        if len(groups) < 2:
            continue
        try:
            h, p = stats.kruskal(*groups)
        except Exception:
            continue
        sig = bool(p < 0.05)
        if sig:
            n_sig += 1
        per.append({"feature": fname, "H": float(h), "p": float(p), "significant": sig})

    n_tested = len(per)
    return {
        "n_emotions": len(buckets),
        "n_features_tested": n_tested,
        "n_significant": n_sig,
        "sig_ratio": (n_sig / n_tested) if n_tested else 0.0,
        "per_feature": per,
        "emotion_counts": {k: len(v) for k, v in buckets.items()},
    }


def build_report(
    rows: list[dict],
    vep_analyses: list[dict],
    av_sig: dict,
    out_dir: Path,
) -> Path:
    audio_rows = [r for r in rows if r.get("modality") == "audio"]
    video_rows = [r for r in rows if r.get("modality") == "video"]
    vep_rows = [r for r in rows if r.get("modality") == "vep"]

    def usable_ratio(subset: list[dict]) -> dict:
        if not subset:
            return {"n": 0, "usable": 0, "ratio": 0.0}
        ok = sum(1 for r in subset if str(r.get("usable_label", "")).startswith("是"))
        return {"n": len(subset), "usable": ok, "ratio": ok / len(subset)}

    audio_u = usable_ratio(audio_rows)
    video_u = usable_ratio(video_rows)
    vep_u = usable_ratio(vep_rows)

    vep_sig_ratios = [a["significance"]["sig_ratio"] for a in vep_analyses if a.get("significance")]
    vep_has_sig = sum(1 for a in vep_analyses if (a.get("significance") or {}).get("n_significant", 0) > 0)
    vep_sig_file_ratio = (vep_has_sig / len(vep_analyses)) if vep_analyses else 0.0

    lines = [
        "# 犬脑电数据分析报告（2026-07-13 ~ 2026-07-17）",
        "",
        "## 1. 通道命名规则（处理后数据）",
        "",
        "保存顺序（缺失电极跳过、后续前移；大小写规范化）：",
        "",
        "`" + ", ".join(CHANNEL_ORDER) + "`",
        "",
        "典型 8 导 montage：`Fp1, F3, P3, O1, Fp2, F4, O2, P4`",
        "",
        "## 2. 提取的 17 维频域特征",
        "",
        "频段：Delta(0.5–4) / Theta(4–8) / Alpha(8–13) / Beta(13–30) / Gamma(30–50)",
        "",
    ]
    for i, name in enumerate(FEATURE_NAMES_17, 1):
        lines.append(f"{i}. `{name}`")
    lines += [
        "",
        "另含：`total_power`(0.5–45 Hz)、5 个相对功率、Peak/Mean/MedianFrequency、",
        "SpectralEntropy / SpectralCentroid / SpectralBandwidth。",
        "",
        "## 3. VEP（图片2 / vep3.py）处理说明",
        "",
        "打标映射（vep3.py）：",
        "- human: happy=11, neutral=12, threatening=13",
        "- dog: happy=21, neutral=22, threatening=23（实测兼容 10/9/8）",
        "- 控制码 100/200/250/255 跳过",
        "- **分段窗**：刺激 onset 起 **1.5 s**（vep3 STIM_DUR），六组分别输出 segment/feature：",
        "  `human_happy` / `dog_happy` / `human_neutral` / `dog_neutral` / `human_threatening` / `dog_threatening`",
        "- ERP：-200~+800 ms 叠加平均（基线 -200~0 ms）",
        "",
        "## 4. 有效比汇总",
        "",
        f"| 模态 | 样本数 | 可用数 | 可用比例 |",
        f"|---|---:|---:|---:|",
        f"| 音频 | {audio_u['n']} | {audio_u['usable']} | {audio_u['ratio']:.1%} |",
        f"| 视频 | {video_u['n']} | {video_u['usable']} | {video_u['ratio']:.1%} |",
        f"| VEP图片情绪 | {vep_u['n']} | {vep_u['usable']} | {vep_u['ratio']:.1%} |",
        "",
        "### 情绪特征显著性",
        "",
        f"- 音频/视频合并显著性检验：测试特征数={av_sig.get('n_features_tested', 0)}，"
        f"显著(p<0.05)={av_sig.get('n_significant', 0)}，"
        f"显著比例={av_sig.get('sig_ratio', 0):.1%}",
        f"- VEP 文件级：有显著特征差异的文件比例={vep_sig_file_ratio:.1%} "
        f"({vep_has_sig}/{len(vep_analyses)})",
    ]
    if vep_sig_ratios:
        lines.append(
            f"- VEP 文件内特征显著比例均值={float(np.mean(vep_sig_ratios)):.1%}"
        )
    lines += ["", "## 5. 逐条处理结果", ""]
    for r in rows:
        lines.append(
            f"- `{r.get('date')}` | {r.get('subject')} | {r.get('paradigm')} | "
            f"{r.get('stem')} | status={r.get('status')} | usable={r.get('usable_label')} | "
            f"qc={r.get('qc_score')} | events={r.get('n_events')} | modality={r.get('modality')}"
        )
    lines += ["", "## 6. VEP 显著性明细", ""]
    for a in vep_analyses:
        sig = a.get("significance") or {}
        lines.append(
            f"### {a.get('stem')}",
        )
        lines.append(
            f"- ERP图: `{a.get('erp_plot')}` | trials={a.get('erp_counts')} | "
            f"sig_ratio={sig.get('sig_ratio', 0):.1%} "
            f"({sig.get('n_significant', 0)}/{sig.get('n_features_tested', 0)})"
        )
        for pf in (sig.get("per_feature") or []):
            if pf.get("significant"):
                lines.append(f"  - **{pf['feature']}**: p={pf['p']:.4g}")

    lines += [
        "",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"流水线: local_folder_v2 / canine-eeg-hdf5 方法（通道重排 + 预处理 + 9s/试次分段 + 17特征）",
    ]
    out_path = out_dir / "analysis_report_20260713_20260717.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    # also plain txt for Feishu attachment friendliness
    txt = out_dir / "analysis_report_20260713_20260717.txt"
    txt.write_text("\n".join(lines), encoding="utf-8")
    return txt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-07-13")
    parser.add_argument("--end", default="2026-07-17")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "jul13_17")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--skip-process", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", nargs="*", default=[], help="Only these Feishu record IDs")
    parser.add_argument("--allow-synthetic-events", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    cfg = load_config(PKG / "config.json")
    if args.allow_synthetic_events:
        cfg["allow_synthetic_events"] = True
    feishu_cfg = load_feishu_config(ROOT / "config" / "tables.json")
    run_id = args.run_id or make_run_id()
    out_dir = (Path(args.output) / run_id).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    download_root = (Path(args.output) / "downloads").resolve()
    download_root.mkdir(parents=True, exist_ok=True)

    print(f"Fetching tasks {args.start} .. {args.end}", flush=True)
    tasks = fetch_tasks_for_date_range(args.start, args.end, feishu_cfg=feishu_cfg)
    if args.ids:
        idset = set(args.ids)
        tasks = [t for t in tasks if t["record_id"] in idset]
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"Tasks with attachments: {len(tasks)}", flush=True)

    rows: list[dict] = []
    vep_analyses: list[dict] = []
    av_feat_paths: list[Path] = []

    for i, task in enumerate(tasks, 1):
        rid = task["record_id"]
        print(f"\n[{i}/{len(tasks)}] {rid} {task.get('subject')} {task.get('paradigm')}", flush=True)
        try:
            if args.skip_download:
                dest = download_root / rid
                cands = list(dest.glob("*"))
                primary = None
                for ext in (".hdf5", ".h5", ".vhdr", ".edf", ".bdf", ".xdf"):
                    hits = [p for p in cands if p.suffix.lower() == ext]
                    if hits:
                        primary = hits[0]
                        break
                if primary is None:
                    raise FileNotFoundError(f"no downloaded EEG in {dest}")
                path = primary
            else:
                path = download_task_attachments(task, download_root, feishu_cfg=feishu_cfg)
            print(f"  file={path.name}", flush=True)

            if args.skip_process:
                continue

            proc_task = task_from_feishu(path, task, cfg)
            row = process_one_file(path, out_dir, cfg, task=proc_task)
            paradigm = row.get("paradigm") or ""
            stem = row.get("stem") or path.stem
            if _is_vep_task(paradigm, stem):
                modality = "vep"
            elif _is_video_task(paradigm, stem):
                modality = "video"
            elif _is_audio_task(paradigm, stem):
                modality = "audio"
            else:
                modality = "other"
            row["modality"] = modality
            row["usable_label"] = _usable_label(row)
            row["date"] = normalize_date(str(task.get("date") or ""))
            row["feishu_record_id"] = rid
            rows.append(row)

            # VEP ERP + significance
            if modality == "vep" and row.get("status") != "skipped":
                events_path = out_dir / f"{stem}_events.json"
                events = []
                # reconstruct from segment labels / clean events file if present
                # prefer reading from feature/segment group values
                feat_paths = [Path(p) for p in (row.get("feature_paths") or [])]
                erp_png = out_dir / "erp_plots" / stem / f"{stem}_species_emotion_erp.png"
                # Try to recover events from segment mats' trial timing is hard; use feature files for sig,
                # and for ERP re-read markers from raw via clean — store events in row during process
                # Workaround: load from eeg by re-opening is expensive; use run_paradigm_erp output if exists
                existing_erp = list((out_dir / "erp_plots" / stem).glob("*.png"))
                # Re-extract from HDF5 quickly for VEP only:
                try:
                    from loaders import load_eeg
                    from events import normalize_vep3_emotion_events

                    eeg = load_eeg(path, loader_order=cfg.get("loader_priority"),
                                   loader_kwargs={"skip_channels": cfg.get("skip_channels")})
                    if eeg is not None:
                        events = normalize_vep3_emotion_events(eeg.events)
                        erp_info = plot_vep_erp(
                            Path(row["clean_path"]), events, erp_png,
                            title=f"{stem} VEP species×emotion ERP",
                        )
                    else:
                        erp_info = {"counts": {}, "plot": str(existing_erp[0]) if existing_erp else ""}
                except Exception as exc:
                    print(f"  VEP ERP warn: {exc}", flush=True)
                    erp_info = {"counts": {}, "plot": ""}

                sig = emotion_feature_significance(feat_paths)
                vep_analyses.append({
                    "stem": stem,
                    "record_id": rid,
                    "erp_plot": erp_info.get("plot"),
                    "erp_counts": erp_info.get("counts"),
                    "significance": sig,
                    "feature_paths": [str(p) for p in feat_paths],
                })
                # upload ERP png into 数据分析报告 later via report; also attach plot to report field per-file optional

            if modality in ("audio", "video"):
                av_feat_paths.extend(Path(p) for p in (row.get("feature_paths") or []))

            if not args.skip_upload and row.get("status") != "skipped":
                print("  uploading...", flush=True)
                upload_outputs(feishu_cfg, rid, row)
                print("  uploaded", flush=True)

        except Exception as exc:
            print(f"  ERROR: {exc}", flush=True)
            traceback.print_exc()
            rows.append({
                "feishu_record_id": rid,
                "subject": task.get("subject"),
                "paradigm": (task.get("paradigm") or [""])[0],
                "stem": "",
                "status": "error",
                "usable_label": "否",
                "modality": "other",
                "error": str(exc),
                "qc_score": 0,
                "n_events": 0,
                "date": normalize_date(str(task.get("date") or "")),
            })

    av_sig = emotion_feature_significance(av_feat_paths)

    report_path = build_report(rows, vep_analyses, av_sig, out_dir)
    print(f"\nReport: {report_path}", flush=True)

    # Upload report to first VEP/audio/video record and also save summary json
    summary = {
        "run_id": run_id,
        "n_tasks": len(tasks),
        "n_rows": len(rows),
        "vep_analyses": vep_analyses,
        "av_significance": av_sig,
        "rows": [
            {k: v for k, v in r.items() if k not in ("schema", "bad_channel_diagnosis", "qc_breakdown")}
            for r in rows
        ],
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8",
    )

    if not args.skip_upload:
        # attach report to all AV/VEP records
        targets = [r for r in rows if r.get("modality") in ("audio", "video", "vep") and r.get("feishu_record_id")]
        if not targets:
            targets = [r for r in rows if r.get("feishu_record_id")][:3]
        for r in targets:
            try:
                upload_record_attachment(
                    feishu_cfg["task_base_token"],
                    feishu_cfg["task_table_id"],
                    r["feishu_record_id"],
                    TASK_FIELD_IDS["report"],
                    report_path,
                    replace=True,
                )
                print(f"  report -> {r['feishu_record_id']}", flush=True)
            except LarkCliError as exc:
                print(f"  report upload fail {r.get('feishu_record_id')}: {exc}", flush=True)

    print("DONE", flush=True)
    print(f"Channel order: {CHANNEL_ORDER}")
    print(f"17 features: {FEATURE_NAMES_17}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
