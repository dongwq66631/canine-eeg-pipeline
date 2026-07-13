# 犬类 EEG 流水线 V13.0

按 `d:\下载\edge\犬类EEG处理流程_V13.0.md` 实现的批处理项目。

## 任务来源

- 任务 Base: `KAP9bQbL6aUZuYs0dODckBWXnyg`
- 打开链接（租户域名，不要用 www.feishu.cn）: https://lcnqf6zcpsft.feishu.cn/base/KAP9bQbL6aUZuYs0dODckBWXnyg
- Wiki 导航页（在「实验记录」子节点下）: https://lcnqf6zcpsft.feishu.cn/wiki/U7Q2wWmOiil9DskogwFcwJT3n7d
- 任务表: `tbllqPIA8gLHbCv0`（实验记录(任务表)，只读）
- 原始文件列: `原始数据连接`
- 元数据: `实验范式` / `实验对象` / `实验采集设备`

Wiki「实验记录」(Sheet) 与 Pipeline Base 是**两个不同资源**；结果表 `processing_results` / `device_registry` / `paradigm_registry` 在 Base 内，不在 Sheet 里。

## 一次性环境准备

```powershell
cd d:\下载\edge\canine-eeg-pipeline
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 飞书 CLI 绑定（必须做一次）

当前 Agent 环境报 `hermes context detected but lark-cli is not bound`。在终端执行：

```powershell
lark-cli config bind --source hermes --identity user-default
```

并开通用户身份 scope（建表需要）：

https://open.feishu.cn/app/cli_aaaca442dff8dccb/auth?q=bitable:app,base:table:create&op_from=openapi&token_type=user

授权后重新登录（按需）：

```powershell
lark-cli auth login --scope "base:app:readonly base:record:read base:record:write base:table:create drive:drive:readonly"
```

### 创建三张表 + 写入范式配置

```powershell
python scripts/setup_feishu_tables.py
python scripts/seed_paradigm_registry.py
```

会在 `config/tables.json` 写入 `table_ids`。

## 跑批处理

```powershell
python scripts/run_batch.py --limit 10
```

- 结果只 **追加** 到 `processing_results`，不改任务表
- 首批跑完会生成 `config/historical_baseline.json`
- 批次结束打印 15.1 / 6.7 摘要

## 目录

```
src/canine_eeg/     核心模块
scripts/            建表、种子数据、批处理入口
config/             表配置、字段 JSON、基线
output/mat/         MAT 输出
data/downloads/     从飞书下载的原始文件
```

## 无监督运行前提

1. 至少跑过一批并确认 `historical_baseline.json` 合理
2. `lark-cli` 已绑定且 scope 足够
3. Cursor Agent 开启 Auto-run（Settings → Agents）
