# canine-eeg-standalone — 犬类 EEG 本地预处理管线

从**本地文件夹**批量处理 EEG（HDF5 / EDF / BrainVision / TXT / XDF）：
加载 → 通道重映射 → 预处理（滤波/ICA/ASR）→ 分段 → 17 维频域特征 →（可选）ERP 出图。

**不依赖飞书**：clone 后改 `scripts/local_folder_process/config.json` 的输入输出路径即可跑。

## 快速开始

```powershell
cd canine-eeg-standalone
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

python scripts/local_folder_process/run.py --input "D:/实验数据/脑电数据" --output "D:/out"
# 单文件
python scripts/local_folder_process/run.py --input "D:/data/becca_vep_2026.07.16.hdf5" --output "D:/out"
```

也可使用 `--score-clean` 对已有 `_clean.mat` 重新打分：
```powershell
python scripts/local_folder_process/run.py --score-clean "D:/out/run_xxx/036_voice_clean.mat"
```

---

## 与旧版 `canine-eeg-hdf5` 的差异

本版本以 `brainvue-tech/canine-eeg-pipeline`（新版）为基础裁剪，同时保留旧版 `canine-eeg-hdf5` 的预处理核心逻辑。
以下是与旧版 `canine-eeg-hdf5` 的逐项对比：

### 1. 核心库 `src/canine_eeg/`

| 文件 | 与旧版关系 | 说明 |
|------|-----------|------|
| `__init__.py` | 完全相同 | 版本号均为 v13.0.0 |
| `config.py` | 完全相同 | |
| `load.py` | 完全相同 | `EEGData`、`load_eeg_file()` 等完全一致 |
| `device.py` | 完全相同 | |
| `erp_analysis.py` | 完全相同 | |
| `montage_remap.py` | 完全相同 | |
| `output.py` | 完全相同 | `segment_trials()`、`extract_features()`、`save_segment_mat()` 等完全一致 |
| `schema_report.py` | 完全相同 | |
| `stimulus_log.py` | 完全相同 | |
| `stimulus_log_flicker.py` | 完全相同 | |
| `stimulus_log_image.py` | 完全相同 | |
| `synthetic_events.py` | 完全相同 | |
| `process.py` | **与旧版完全相同** | 含加速度计运动门控、ICA annotation 剔除、残差运动指标 |

### 2. `process.py` — 使用旧版逻辑（关键）

| 特性 | 本版本（=旧版） | 新版 canine-eeg-pipeline |
|------|----------------|--------------------------|
| `_accel_motion_mask()` | ✅ 有 | ❌ 已删除 |
| `_mask_to_annotations()` | ✅ 有 | ❌ 已删除 |
| ICA `reject_by_annotation="omit"` | ✅ 使用 | ❌ 不使用 |
| `process_eeg()` 返回 `raw_motion_ratio` | ✅ 有 | ❌ 已删除 |
| `process_eeg()` 返回 `residual_motion_ratio` | ✅ 有 | ❌ 已删除 |
| `process_eeg()` 返回 `accel_motion_ratio` | ✅ 有 | ❌ 已删除 |
| `process_eeg()` 返回 `interpolated_ratio` | ✅ 有 | ❌ 已删除 |
| 加速度计 IMU 运动门控 | ✅ 启用 | ❌ 已移除 |

### 3. `scoring.py` — 新旧合并

| 特性 | 本版本 | 旧版 canine-eeg-hdf5 | 新版 canine-eeg-pipeline |
|------|--------|---------------------|--------------------------|
| `INTERPOLATED_RATIO_EXCLUDE = 0.80` | ✅ 有 | ✅ 有 | ❌ 已删除 |
| `interpolated_saturated` 标记 | ✅ 有 | ✅ 有 | ❌ 已删除 |
| `interpolated_ratio` 参数 | ✅ 有 | ✅ 有 | ❌ 已删除 |
| 信号活性与节律丰富度评分 | ✅ **有（新增）** | ❌ 无 | ✅ 有 |
| 节律丰富度封顶 35 分 | ✅ **有（新增）** | ❌ 无 | ✅ 有 |
| 包络活跃占比 | ✅ **有（新增）** | ❌ 无 | ✅ 有 |
| α/θ 下限检查 | ✅ **有（新增）** | ❌ 无 | ✅ 有 |
| 1/f 频谱斜率检查 | ✅ **有（新增）** | ❌ 无 | ✅ 有 |
| degraded 封顶 40 分 | ❌ 不封顶 | ❌ 不封顶 | ❌ 不封顶 |

**总结**：scoring.py = 新版的节律丰富度评分 + 旧版的 `interpolated_ratio` 剔除逻辑。

### 4. `pipeline.py` — 新版 + 旧版 process 适配

| 特性 | 本版本 | 旧版 canine-eeg-hdf5 |
|------|--------|---------------------|
| VEP3 六组标记支持 | ✅ 有（新增） | ❌ 无 |
| `_local_paradigm_cfg()` VEP3 分支 | ✅ 有（新增） | ❌ 无 |
| `feishu_record_id` 字段 | ✅ 有（新增） | ❌ 无 |
| QC dict 含 5 个运动指标 | ✅ 有 | ✅ 有 |
| `clean_scoring` 含 9 个扩展字段 | ✅ 有 | ✅ 有 |
| `score_clean_eeg()` 传 `interpolated_ratio` | ✅ 有 | ✅ 有 |
| `build_qc_breakdown()` 含 4 个运动指标 | ✅ 有（新增） | ❌ 无 |

### 5. `events.py` — 新版（含 VEP3）

| 特性 | 本版本 | 旧版 canine-eeg-hdf5 |
|------|--------|---------------------|
| VEP3 物种×情绪 marker | ✅ 有（新增） | ❌ 无 |
| `normalize_vep3_emotion_events()` | ✅ 有（新增） | ❌ 无 |
| `VEP3_GROUPS` / `VEP3_SPECIES_EMOTION` | ✅ 有（新增） | ❌ 无 |
| 频闪/图片/音频 marker 解析 | ✅ 有 | ✅ 有 |

### 6. 脚本体系

| 特性 | 本版本 | 旧版 canine-eeg-hdf5 |
|------|--------|---------------------|
| `run.py` | ✅ 有（新版，含 `--score-clean`） | ✅ 有 |
| `run1.py` / `run2.py` / `run3.py` | ❌ 无 | ✅ 有 |
| `stages.py` | ❌ 无 | ✅ 有 |
| `examples/` 目录 | ❌ 无 | ✅ 有 |

### 7. 依赖

| 依赖 | 本版本 | 旧版 canine-eeg-hdf5 |
|------|--------|---------------------|
| h5py, matplotlib, mne, numpy, pyxdf, scipy | ✅ | ✅ |
| pandas, scikit-learn, neurokit2 | ❌ 不需要 | ❌ 不需要 |

### 8. 不包含的模块（相对于新版 canine-eeg-pipeline）

以下模块在新版 `canine-eeg-pipeline` 中存在，但本版本**不包含**：

| 模块 | 说明 |
|------|------|
| `src/canine_eeg/ecg_pipeline.py` | ECG 心电处理管线 |
| `src/canine_eeg/feishu_client.py` | 飞书 Base API 封装 |
| `src/canine_eeg/naming.py` | ASCII 安全文件名（仅 gtech_wired 管线使用） |
| `src/canine_eeg/result_fields.py` | 飞书结果表字段映射 |
| `src/canine_eeg/pipelines/` | 设备管线注册表 + gtech_wired 管线 |
| `scripts/run_batch.py` | 通用飞书批处理 |
| `scripts/upload_result_attachments.py` | 飞书附件回传 |
| `scripts/run_jul13_17_batch.py` | 7.13-7.17 飞书批处理入口 |
| `scripts/audit_*.py` / `backfill_*.py` 等 | 审计/回溯脚本 |

---

## 支持的范式

| 文件名关键字 | 范式 | 分段 |
|-------------|------|------|
| `voice` | 音频1 | 按情绪（happy/fear/angry/curious） |
| `video` / `vedio` | 视频 | 按情绪 |
| `*_vep*_20xx*` | 图片2-人、狗情绪（vep3） | 六组 1.5s 试次 |
| `vep1`（无日期） | 频闪 | 按频率（0.5/1/1.5/2 Hz） |
| `vep2`（无日期） | 图片人房子狗 | 按类别（人/房/狗/光栅/空白） |
| `jingxi` / `rest` | 静息 | 固定窗口 |
| `sleep` | 睡觉 | 固定窗口 |

## 支持的文件格式

| 格式 | 扩展名 | Loader | 事件 |
|---|---|---|---|
| g.tec Smarting HDF5 | `.hdf5` / `.h5` | `canine_default` | 多范式 marker |
| EDF / BDF | `.edf` / `.bdf` | `edf_tolerant` | 通常无事件 |
| BrainVision | `.vhdr` | `brainvision` (MNE) | Stimulus/S marker |
| TXT | `.txt` | `canine_default` | 视导出内容 |
| XDF | `.xdf` | `xdf loader` | 多流同步事件 |

## 通道命名顺序

`Fp1, F3, P3, O1, Fp2, F4, O2, P4, Cz, Oz, T3, T4`

（缺失电极跳过、后续前移；大小写规范化）

## 17 维频域特征

5 频段功率（delta/theta/alpha/beta/gamma）+ 5 相对功率 + total_power +
peak/mean/median frequency + spectral_entropy/centroid/bandwidth

## 产物文件

每个输入文件产出：

| 文件 | 说明 |
|------|------|
| `{stem}_loaded.mat` | 原始加载后信号（通道重映射后） |
| `{stem}_clean.mat` | 预处理后连续信号 |
| `{stem}_{group}_segment.mat` | 分段数据（按组输出多个） |
| `{stem}_{group}_feature.mat` | 17 维特征（按组输出多个） |
| `erp_plots/{stem}/` | ERP 波形图（频闪/图片范式） |
| `batch_summary.json` | 批处理汇总 |
| `bad_channel_diagnosis.json` | 坏通道诊断 |
