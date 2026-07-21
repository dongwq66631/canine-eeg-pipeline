# Local folder batch processor

Standalone entry for processing raw EEG in a directory（无飞书，仅本地文件）.

## Quick start

```powershell
cd d:\下载\edge\canine-eeg-pipeline
.\.venv\Scripts\activate
python scripts/local_folder_process/run.py --input "D:\data" --output "D:\out"
```

Default paths (see `config.json`):

- Input: `D:\实验数据\脑电数据`
- Output: `D:\实验数据\脑电数据\pipeline_output\run_YYYYMMDD_HHMMSS\`

## What it does

1. Load raw file (HDF5 / EDF / BrainVision / TXT / XDF)
2. Embedded marker injection（按范式）
3. Preprocess (filter, CAR, bad-channel repair, ICA, ASR)
4. Segmentation + 17-dim spectral features
5. ERP plots for 频闪 / 图片人房子狗 / 图片2 when events exist
6. Write `*_loaded.mat`, `*_clean.mat`, `*_segment.mat`, `*_feature.mat`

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
| `*video*` / `*vedio*` | 视频 |
| `*vep*_20xx*`（含 vep1/vep2 带日期） | 图片2-人、狗情绪 |
| `*vep1*`（无日期） | 频闪 |
| `*vep2*`（无日期） | 图片人房子狗 |
| `*vep*` | 图片2-人、狗情绪 |
| `*jingxi*` / `*rest*` | 静息 |

## 图片2（vep3）输出

刺激 onset 起 **1.5 s** 分段；六组分别输出：

- `human_happy` / `dog_happy`
- `human_neutral` / `dog_neutral`
- `human_threatening` / `dog_threatening`

例：`becca_vep_…_human_happy_segment.mat` → `…_human_happy_feature.mat`

Marker：人 11/12/13，狗 21/22/23（兼容狗侧 10/9/8）；控制码 100/200/250/255 跳过。

## Output naming (unified)

| step | pattern | example |
|------|---------|---------|
| loaded | `{stem}_loaded.mat` | `bonnie_jingxi_loaded.mat` |
| clean | `{stem}_clean.mat` | `bonnie_jingxi_clean.mat` |
| segment | `{stem}_segment.mat` | `becca_jingxi_segment.mat` |
| feature | `{stem}_feature.mat` | `becca_jingxi_feature.mat` |

**Emotion / vep3 文件**：`{stem}_{group}_segment.mat` / `_feature.mat`

## Scoring (QC)

See `scoring.py` and `batch_summary.json` → `scoring_criteria`.

| 等级 | qc_score | correction_status |
|------|----------|-------------------|
| 优 | ≥ 80 | pass |
| 良 | 60–79 | partial |
| 差 | < 60 或 degraded | degraded_raw_fallback（上限 40 分）|

## Add a new file format

1. Create `loaders/my_format.py` with `load_my_format(path, device) -> EEGData | None`
2. Register in `loaders/__init__.py`
3. Run `python scripts/local_folder_process/run.py --list-loaders` to verify
