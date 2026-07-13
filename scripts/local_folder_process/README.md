# Local folder batch processor

Standalone entry for processing raw EEG in a directory without Feishu.

## Standalone entry (file / folder / Feishu date)

```powershell
# Single file
python scripts/local_folder_process/run_standalone.py --input "D:\data\bonnie_vep1.hdf5"

# Folder
python scripts/local_folder_process/run_standalone.py --input "D:\data"

# Feishu task table — 2026/7/9 (wiki tbllqPIA8gLHbCv0)
python scripts/local_folder_process/run_standalone.py --date 2026-07-09
python scripts/local_folder_process/run_standalone.py --date 2026/7/9 --output "D:\out"
```

`run_standalone.py` downloads attachments to `data/downloads/feishu_{date}/` under the repo (lark-cli requires cwd-relative paths), runs the same V13 local pipeline, and writes `batch_summary.json`. Requires `lark-cli auth login` for `--date` mode.

## Quick start (folder only)

```powershell
cd d:\下载\edge\canine-eeg-pipeline
.\.venv\Scripts\activate
python scripts/local_folder_process/run.py
```

Default paths (see `config.json`):

- Input: `D:\实验数据\脑电数据`
- Output: `D:\实验数据\脑电数据\pipeline_output\run_YYYYMMDD_HHMMSS\`

## What it does

Same V13 flow as `run_batch.py`:

1. Load raw file (BrainVision `.vhdr` today; extensible)
2. Optional stimulus-log / embedded marker injection
3. Preprocess (filter, CAR, bad-channel repair, ICA, ASR)
4. 9s segmentation + 17-dim spectral features
5. ERP plots for 频闪 / 图片人房子狗 when events exist
6. Write `*_loaded.mat`, `*_clean.mat`, `*_segment.mat`, `*.features.mat`

## CLI

```powershell
python scripts/local_folder_process/run.py --input "D:\data" --output "D:\out"
python scripts/local_folder_process/run.py --recursive
python scripts/local_folder_process/run.py --allow-synthetic-events
python scripts/local_folder_process/run.py --list-loaders
```

## Paradigm / subject from filename

Rules in `config.json` → `paradigm_rules` / `subject_rules`:

| filename pattern | paradigm |
|------------------|----------|
| `*voice*` | 音频1 |
| `*vep1*` | 频闪 |
| `*vep2*` | 图片人房子狗 |
| `*jingxi*` | 静息 |

## Add a new file format

1. Create `loaders/my_format.py` with `load_my_format(path, device) -> EEGData | None`
2. Register in `loaders/__init__.py`:

```python
from .my_format import load_my_format

register_loader(LoaderEntry(
    priority=15,
    name="my_format",
    primary_extensions=frozenset({"abc"}),
    sidecar_extensions=frozenset({"abc_side"}),  # optional
    load=load_my_format,
))
```

3. Add extension to `loader_priority` in `config.json` if order matters
4. Run `python scripts/local_folder_process/run.py --list-loaders` to verify

Lower `priority` = tried first when multiple loaders match the same extension.

## Output naming (unified)

All outputs use the **raw file stem** (no spaces):

| step | pattern | example |
|------|---------|---------|
| loaded | `{stem}_loaded.mat` | `bonnie_jingxi_loaded.mat` |
| clean | `{stem}_clean.mat` | `bonnie_jingxi_clean.mat` |
| segment | `{stem}_segment.mat` | `becca_jingxi_segment.mat` |
| feature | `{stem}_feature.mat` | `becca_jingxi_feature.mat` |

**Emotion files** (`voice` / `vedio` / `video` in filename):

| step | pattern | example |
|------|---------|---------|
| segment | `{stem}_{emotion}_segment.mat` | `bonnie_voice_happy_segment.mat` |
| feature | `{stem}_{emotion}_feature.mat` | `bonnie_voice_happy_feature.mat` |

Multi-group non-emotion files (e.g. 频闪): `{stem}_{group}_segment.mat` / `_feature.mat`

## Scoring (QC)

See `scoring.py` and `batch_summary.json` → `scoring_criteria`.

| 等级 | qc_score | correction_status |
|------|----------|-------------------|
| 优 | ≥ 80 | pass |
| 良 | 60–79 | partial |
| 差 | < 60 或 degraded | degraded_raw_fallback（上限 40 分）|

**qc_score 公式**（clean 评分，0–100）：

```
100 - bad_segment×40 - motion_ratio×40 - SNR罚 - bad_ch×20
    - band_ratio_penalty（含 delta 过低/过高）
    - amplitude_low_penalty（<5µV）
    - amplitude_high_penalty（>100µV，每超 10µV 扣 1 分）
    - rhythmicity_penalty
若 exclude_recommended=true → 分数封顶 40
```

**建议剔除**（`exclude_recommended` / `non_eeg_flags`）：
- 范式含「陀螺仪」等关键词
- 中位幅值 >100µV **且** delta 占比 <10%
- motion_ratio ≥95% **且** 中位幅值 >80µV

| 等级 | clean_qc_score |
|------|----------------|
| 优 | ≥ 80 |
| 良 | 60–79 |
| 差 | < 60 或 exclude_recommended |

### 信号活性与节律丰富度（rhythmicity，合计封顶 35 分）

本批数据实测校准，补上「幅值/频段比例达标但时域死寂、无 α 节律」的漏检：

| 子指标 | 算法 | 阈值 | 子项封顶 | 抓什么 |
|--------|------|------|----------|--------|
| 包络活跃占比 | 2s 滑窗 std；活跃窗 = std > 0.3×包络 95 分位 | ≥ 0.5 | 20 | 时域死寂 |
| α/θ 相对功率 | 各通道 Welch 谱，取通道间中位数 | α≥3%、θ≥3% | 15+8 | 无节律 |
| 1/f 斜率 | log-log PSD 1–45Hz 最小二乘斜率 | [-2.5, -0.8] | 15 | 过平/发白 |

输出字段：`rhythmicity_penalty`、`rhythmicity_flags`（如 `low_active_envelope`、`low_alpha`、`slope_too_flat`）。

## Output layout

```
pipeline_output/run_20260710_154500/
  bonnie_voice_clean.mat
  bonnie_voice_happy_segment.mat
  bonnie_voice_happy_feature.mat
  bonnie_voice_fear_segment.mat
  bonnie_voice_fear_feature.mat
  ...
  erp_plots/bonnie_vep1/
  batch_summary.json      # 含 scoring_criteria + 每条 qc_breakdown
```
