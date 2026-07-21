# canine-eeg-pipeline — 犬类 EEG 本地预处理管线

从**本地文件夹**批量处理 EEG（HDF5 / EDF / BrainVision / TXT / XDF）：加载 → 预处理 → 分段 → 17 维频域特征 →（可选）ERP 出图。  
**不依赖飞书**：clone 后改 `scripts/local_folder_process/config.json` 的输入输出路径即可跑。

## 快速开始

```powershell
cd canine-eeg-pipeline
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

python scripts/local_folder_process/run.py --input "D:/实验数据/脑电数据" --output "D:/out"
# 单文件
python scripts/local_folder_process/run.py --input "D:/data/becca_vep_2026.07.16.hdf5" --output "D:/out"
```

也可分步：`run1.py`（clean）→ `run2.py`（segment）→ `run3.py`（feature）。

## 支持的范式

| 文件名关键字 | 范式 | 分段 |
|-------------|------|------|
| `voice` | 音频1 | 按情绪（happy/fear/angry/curious 等） |
| `video` / `vedio` | 视频 | 按情绪 |
| `*_vep*_20xx*`（含带日期的 vep1/vep2） | **图片2-人、狗情绪** | **六组** 1.5s 试次 |
| `vep1`（无日期） | 频闪 | 按频率 |
| `vep2`（无日期） | 图片人房子狗 | 按类别 |
| `vep` | 图片2-人、狗情绪 | 六组 1.5s |
| `jingxi` / `rest` | 静息 | 9s 滑窗 |

### 图片2（vep3）六组

刺激 onset 起 **1.5 s**；分别输出 segment / feature：

`human_happy` · `dog_happy` · `human_neutral` · `dog_neutral` · `human_threatening` · `dog_threatening`

Marker：人 11/12/13，狗 21/22/23（兼容狗侧 10/9/8）；控制码 100/200/250/255 跳过。

### 通道命名

保存顺序（缺则跳过前移）：`Fp1, F3, P3, O1, Fp2, F4, O2, P4, Cz, Oz, T3, T4`

### 17 维特征（`*_feature.mat` 中为字母序）

`alpha_power`, `alpha_relative`, `beta_power`, `beta_relative`, `delta_power`, `delta_relative`, `gamma_power`, `gamma_relative`, `mean_frequency`, `median_frequency`, `peak_frequency`, `spectral_bandwidth`, `spectral_centroid`, `spectral_entropy`, `theta_power`, `theta_relative`, `total_power`

频段：Delta(0.5–4) / Theta(4–8) / Alpha(8–13) / Beta(13–30) / Gamma(30–50)；`total_power` 等频谱指标在 0.5–45 Hz。

## 输出命名

| 步骤 | 模式 |
|------|------|
| loaded / clean | `{stem}_loaded.mat` / `{stem}_clean.mat` |
| 单组 | `{stem}_segment.mat` → `{stem}_feature.mat` |
| 多组（情绪 / vep3） | `{stem}_{group}_segment.mat` → `{stem}_{group}_feature.mat` |

## 目录

```
src/canine_eeg/                    核心：加载、预处理、分段、特征、ERP
scripts/local_folder_process/      本地批处理入口（run / run1 / run2 / run3）
config/                            设备与表配置（本地跑可不依赖飞书表）
output/                            运行产物（已 gitignore）
```

更细的 loader / 评分说明见 [`scripts/local_folder_process/README.md`](scripts/local_folder_process/README.md)。

## 相关仓库

纯本地精简版（无飞书脚本）：[canine-eeg-hdf5](https://github.com/dongwq66631/canine-eeg-hdf5)
