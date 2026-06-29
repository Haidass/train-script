# train_script — 多机 NPU 训练自动化系统

Multi-Node MindSpeed-LLM Training Orchestrator for Ascend 910B3 NPU clusters.

## 概述

本系统提供一键式多机训练启动、实时监控、错误自动处理能力。基于 MindSpeed-LLM 框架，支持在任意数量的 NPU 节点上进行分布式预训练。

核心功能：
1. **一键启动** — 选择机器 → 自动生成 rank_table → 生成训练脚本 → 确认 → 启动
2. **错误自动清理** — 检测到关键错误后立即杀死所有节点的训练进程并报告原因
3. **参数自定义** — 训练参数、数据路径、保存路径全部可交互修改
4. **自动判断 load** — 检查 checkpoint 目录是否存在有效 checkpoint，自动决定是否加 `--load`
5. **实时日志监控** — 多节点日志实时 tail，解析训练指标（loss/lr/tflops/iter）
6. **动态 rank_table** — 根据用户选择的机器自动生成 rank_table.json
7. **NPU 实时监控** — AICore 利用率、HBM 占用、温度、功耗
8. **启动前确认** — 完整参数展示 + 用户确认后才执行
9. **模板解耦** — 模型架构、训练参数、LR 策略分别独立为命名模板，可组合使用
10. **自动化验证** — 启动前检查 batch 算术、模型结构、LR、数据、并行度等规则
11. **自动化计算** — 输入目标 token 数自动计算 train_iters / warmup / save_interval
12. **数据集检测** — 启动前检查数据目录存在性、文件大小、token 估算
13. **配置留档** — 每次运行自动生成含日期/模型/数据/目标的 YAML 配置文件

## 目录结构

```
train_script/
├── train.sh              # 一键入口（bash wrapper）
├── train_script.py       # 主编排器（机器选择、脚本生成、启动、确认、验证、留档）
├── monitor.py            # 实时监控（日志 tail + NPU 监控 + 错误检测）
├── kill_all.py           # 紧急杀进程（所有机器）
├── config.py             # 配置中心（机器注册表、路径、从模板组装默认参数）
├── validators.py         # 验证规则（batch算术/模型结构/LR/数据/并行度）
├── calculator.py         # 自动化计算（token目标→iters/warmup/save_interval）
├── data_inspector.py     # 数据集检测（存在性/大小/token估算/充分性判断）
├── templates/            # 解耦模板
│   ├── models.py         #   模型架构模板（qwen3-150M/0.6B/1.7B/4B/8B）
│   ├── training.py       #   训练参数模板（default/large-batch/small-model/wsd/finetune）
│   └── lr_schedulers.py  #   LR策略模板（cosine/wsd/linear/constant）
├── README.md             # 本文档
├── .gitignore
├── generated/            # 自动生成的训练脚本（gitignore）
├── configs/              # 自动留档的 YAML 配置 + 手动预设
│   ├── 20260629_qwen3-150M_fineweb_30B.yaml  (自动生成)
│   └── example.yaml                           (手动预设示例)
```

## 机器注册表

当前集群有 8 台 NPU 机器，每台 8x Ascend 910B3：

| ID  | IP           | 主机名         | 板型              | 认证方式  | NPU IP 范围         |
|-----|-------------|---------------|-------------------|----------|---------------------|
| .5  | 110.129.0.5  | gpu-server-05 | IT21HMDA6_N0      | SSH key  | 192.168.10.50-57    |
| .7  | 110.129.0.7  | gpu-server-06 | IT21HMDA6_N0      | SSH key  | 192.168.10.60-67    |
| .12 | 110.129.0.12 | gpu-server-07 | IT21HMDA6_N0      | SSH key  | 192.168.10.70-77    |
| .14 | 110.129.0.14 | gpu-server-08 | IT21HMDA6_N0      | SSH key  | 192.168.10.80-87    |
| .16 | 110.129.0.16 | gpu-server-02 | IT21HMDC_Bin1     | SSH key  | 192.168.10.116-123  |
| .18 | 110.129.0.18 | gpu-server-03 | IT21HMDC_Bin1     | SSH key  | 192.168.10.124-131  |
| .20 | 110.129.0.20 | gpu-server-00 | IT21HMDC_Bin6     | SSH key  | 192.168.10.100-107  |
| .22 | 110.129.0.22 | gpu-server-01 | IT21HMDC_Bin6     | SSH key  | 192.168.10.108-115  |

注意：IT21HMDA6 和 IT21HMDC 是不同系列的板卡。跨系列组网时需要确保 TLS 设置一致（参考 hccl_test 工具）。

## 快速开始

### 一键启动（交互模式）

```bash
cd /mnt/models/CODE/train_script
bash train.sh
```

脚本会依次执行：
1. 列出所有可用机器并检测 SSH 连通性
2. 用户选择参与训练的机器 → 自动生成 rank_table.json
3. 检查 checkpoint 目录，判断是 fresh 还是 resume 模式
4. 数据集检测：扫描数据目录，检查 .bin/.idx 文件、大小、token 估算
5. 自动计算：如有 --target-tokens，计算 train_iters / warmup / save_interval
6. 配置验证：检查 batch 算术、模型结构、LR、数据、并行度等规则
7. 配置留档：自动生成 YAML 配置文件到 configs/
8. 显示完整参数表，用户可编辑
9. 生成每台机器的训练脚本
10. 用户确认后启动训练
11. 启动后自动进入实时监控

### 直接指定机器

```bash
# 用 .16 和 .22 两台机器训练（.16 为 master）
bash train.sh 16 22

# 用 4 台机器
bash train.sh 16 22 7 5

# 全部参数跳过确认（用于自动化）
bash train.sh 16 22 --no-confirm

# 完整示例：30B tokens + WSD 调度器 + 每 5B 存 checkpoint
bash train.sh 16 22 \
  --model-preset qwen3-150M \
  --lr-scheduler wsd-default \
  --target-tokens 30 --save-every 5 \
  --dry-run
```

### CLI 参数速查

| 参数 | 说明 |
|------|------|
| `--list` | 列出所有机器 |
| `--list-templates` | 列出模型/训练/LR 模板 |
| `--model-preset NAME` | 选择模型架构模板 |
| `--training-template NAME` | 选择训练参数模板 |
| `--lr-scheduler NAME` | 选择 LR 策略模板 |
| `--target-tokens N` | 目标训练 N billion tokens（自动计算 iters） |
| `--save-every N` | 每 N billion tokens 存一次 checkpoint |
| `--eval-every N` | 每 N billion tokens 评估一次 |
| `--fresh` | 强制从头训练（不加 --load） |
| `--resume` | 强制 resume（加 --load） |
| `--dry-run` | 只生成脚本不启动（验证有 error 也继续） |
| `--no-confirm` | 跳过所有交互确认 |
| `--config FILE` | 从 YAML 文件加载配置覆盖 |
| `--kill [ids]` | 杀死所有/指定机器的训练进程 |
| `--monitor LOG` | 监控日志文件 |
| `--npu [ids]` | 只看 NPU 利用率 |

### Fresh vs Resume

```bash
# 强制从头训练（不加 --load）
bash train.sh 16 22 --fresh

# 强制 resume（加 --load）
bash train.sh 16 22 --resume

# 自动检测（默认）：检查 ckpt_load_dir 是否有有效 checkpoint
bash train.sh 16 22
```

自动检测逻辑：
- 检查 `CKPT_LOAD_DIR` 是否存在
- 检查是否有 `iter_*` 目录（Megatron checkpoint 格式）
- 检查目录内是否有 `.pt` 或 `.bin` 文件
- 如果找到有效 checkpoint → resume 模式（加 `--load` 和 `--exit-on-missing-checkpoint`）
- 如果没有 → fresh 模式（不加 `--load`）

### Dry Run（只生成脚本不启动）

```bash
bash train.sh 16 22 --dry-run
# 生成的脚本在 generated/train_node*.sh
# 可以手动检查后执行
# dry-run 模式下即使验证有 error 也会继续生成脚本
```

## 模板系统

模型架构、训练参数、LR 策略分别独立为命名模板，可自由组合。

### 查看所有模板

```bash
bash train.sh --list-templates
```

输出示例：
```
Model Architecture Templates:
  qwen3-150M       Qwen3-150M — MiniCPM style, 28L/768H/12H/4GQA
  qwen3-0.6B       Qwen3-0.6B — 28L/1024H/16H/8GQA, standard Qwen3
  qwen3-1.7B       Qwen3-1.7B — 28L/2048H/16H/8GQA
  qwen3-4B         Qwen3-4B — 36L/2560H/32H/8GQA
  qwen3-8B         Qwen3-8B — 40L/4096H/32H/8GQA

Training Parameter Templates:
  pretrain-default         Standard pretraining — cosine LR, moderate batch size
  pretrain-large-batch     Large batch pretraining — higher LR, more warmup
  pretrain-small-model     Small model (<500M) — lower LR, smaller batch
  pretrain-wsd             WSD scheduler — warmup-stable-decay
  finetune-full            Full fine-tuning — lower LR, cosine decay

LR Scheduler Templates:
  cosine-default           Cosine annealing — smooth decay
  cosine-long-warmup       Cosine with longer warmup — for large batch sizes
  wsd-default              WSD — Warmup-Stable-Decay, stable then rapid decay
  wsd-short-decay          WSD with short decay — only last 10% decays
  linear-decay             Linear decay — simple, predictable
  constant                 Constant LR — no decay, for fine-tuning
```

每个模板都包含 `source_file` 字段，指向对应的 MindSpeed-LLM 脚本，方便查阅原始配置。

### 选择模板

```bash
# 用 qwen3-0.6B 模型 + large-batch 训练参数 + WSD 调度器
bash train.sh 16 22 7 5 \
  --model-preset qwen3-0.6B \
  --training-template pretrain-large-batch \
  --lr-scheduler wsd-default

# 只换模型，其他用默认
bash train.sh 16 22 --model-preset qwen3-4B
```

### 添加新模板

在对应的模板文件中添加一个字典条目即可：

- `templates/models.py` — 新模型架构
- `templates/training.py` — 新训练参数组合
- `templates/lr_schedulers.py` — 新 LR 策略

修改 `config.py` 中的 `DEFAULT_MODEL_TEMPLATE` / `DEFAULT_TRAINING_TEMPLATE` / `DEFAULT_LR_SCHEDULER` 可改变全局默认模板。

## 自动化计算

通过 `--target-tokens` 指定训练目标（以 B 为单位），系统自动计算所有衍生参数：

```bash
# 训练 30B tokens，每 5B 存一次 checkpoint
bash train.sh 16 22 --target-tokens 30 --save-every 5

# 训练 100B tokens，用 WSD 调度器，每 10B 评估一次
bash train.sh 16 22 7 5 12 14 18 20 \
  --model-preset qwen3-0.6B \
  --lr-scheduler wsd-default \
  --target-tokens 100 --save-every 10 --eval-every 20
```

计算公式：
```
tokens_per_iter = GBS * seq_length
train_iters     = target_tokens_B * 1e9 / tokens_per_iter
lr_warmup_iters = clamp(train_iters * warmup_ratio, warmup_min, warmup_max)
save_interval   = save_every_B * 1e9 / tokens_per_iter
```

示例（GBS=208, seq=4096, target=30B）：
```
tokens_per_iter = 208 * 4096 = 851,968
train_iters     = 30e9 / 851,968 = 35,212
lr_warmup_iters = max(35212 * 0.01, 500) = 500  (cosine-default, 1%)
save_interval   = 5e9 / 851,968 = 5,868  (每 5B tokens)
```

不指定 `--target-tokens` 时，使用模板中的 `train_iters` 默认值（300000）。

## 自动化验证

启动前自动检查配置合理性，验证规则在 `validators.py` 中独立维护。

### 验证规则一览

| 类别 | 规则 | 级别 |
|------|------|------|
| batch | GBS = MBS * DP，DP = world_size / (TP * PP) | error |
| batch | GBS 必须能被 MBS 整除 | error |
| batch | world_size 必须能被 TP*PP 整除 | error |
| batch | DP > 64 时警告 | warning |
| batch | GBS < 32 时警告 | warning |
| memory | 估算 HBM 用量 vs 64GB 限制 | warning |
| model | hidden_size 必须能被 num_attention_heads 整除 | error |
| model | num_attention_heads 必须能被 num_query_groups 整除 (GQA) | error |
| model | seq_length 不能超过 max_position_embeddings | error |
| model | ffn_hidden_size 与 hidden_size 比例异常 | warning |
| lr | min_lr 必须小于 lr | error |
| lr | warmup 不能超过 train_iters 的 20% | warning |
| lr | LR 范围与模型大小不匹配 | warning |
| data | data_dirs 和 dir_weights 数量必须匹配 | error |
| data | 权重和应接近 1.0 | warning |
| data | 目标 token 超过数据量 10x 时警告过拟合 | warning |
| checkpoint | save_interval 超过 train_iters 的 10% | warning |
| parallelism | PP 必须整除 num_layers | warning |
| parallelism | 小模型用 TP > 1 不划算 | warning |

### 添加新规则

在 `validators.py` 中：
1. 写一个函数 `def validate_xxx(params, model, ctx) -> List[Rule]`
2. 把函数加入 `ALL_RULES` 列表
3. 完成 — `run_all()` 会自动调用

### 验证行为

- **error**：阻止启动（交互模式下可输入 y 强制继续，--no-confirm 模式下退出）
- **warning**：显示警告但允许启动
- **dry-run 模式**：即使有 error 也会继续生成脚本（方便检查）

## 数据集检测

启动前自动扫描所有数据目录：

```
[Data Inspection]
  Directory                                     Status     Files    Size         Tokens       Weight
  ----------------------------------------------------------------------------------------------------
  CPM/Fineweb-Edu-Chinese                       OK             42    12.34GB      6.17B        0.30
  CPM/Ultra-FineWeb-L3                          OK             18     5.67B        2.84B        0.20
  CPM/fineweb-edu-merged                        MISSING        0        -            -            0.20
  CPM/dclm-edu                                  OK             24     8.90B        4.45B        0.30
  ----------------------------------------------------------------------------------------------------
  TOTAL                                                                          26.91GB     13.46B
```

检测内容：
- 目录是否存在
- .bin/.idx 文件对数量（Megatron 二进制格式）
- 总大小（GB）
- Token 估算（按 int16 = 2 bytes/token）
- 加权后 token 数

如果指定了 `--target-tokens`，还会检查数据是否足够：
- 数据 > 目标：数据充足，无需重复
- 数据 < 目标：显示重复次数，超过 10x 警告过拟合

## 配置留档

每次运行自动在 `configs/` 目录生成 YAML 配置文件，文件名格式：
```
configs/{日期}_{模型}_{数据摘要}_{目标token}.yaml
```

示例：`configs/20260629_qwen3-150M_Fineweb-Edu-Chinese_30B.yaml`

文件内容包含：
- `_meta`：创建时间、训练模式、节点列表、world_size、目标 token、数据总量
- 模板引用：model_preset、training_template、lr_scheduler、model_source_file
- 全部训练参数

留档文件可直接用于 `--config` 参数复现训练：
```bash
bash train.sh 16 22 --config configs/20260629_qwen3-150M_Fineweb-Edu-Chinese_30B.yaml
```

## 实时监控

### 启动后自动监控

训练启动成功后，系统会询问是否启动实时监控。选择 Y 后进入监控界面。

### 手动启动监控

```bash
# 监控单个日志
python3 monitor.py /mnt/models/CODE/MindSpeed-LLM-v2.3.0/logs/experiment_node0_20250627_090000.log

# 监控多个节点日志
python3 monitor.py node0.log node1.log

# 自动查找最近的日志文件
python3 monitor.py

# 只看 NPU 利用率
python3 monitor.py --npu-only 16 22

# 列出所有正在运行的训练进程
python3 monitor.py --list
```

### 监控内容

**日志监控：**
- 实时 tail 所有节点的日志文件
- 每个节点的日志用不同颜色标记（N0 蓝色背景, N1 绿色, N2 黄色, ...）
- 自动解析训练指标：iteration, loss, learning rate, tflops, grad norm
- 自动检测 checkpoint 保存事件

**NPU 监控（每 30 秒）：**
- 每台机器 8 个 NPU 的 AICore 利用率
- HBM 内存占用百分比
- 温度和功耗
- 可视化条形图（█ = 高利用率, ▌ = 中等, · = 空闲）

**错误检测：**
- 监控以下关键错误模式：
  - RuntimeError
  - CUDA/NPU OOM
  - HCCL 错误 (EI0004, EI0005)
  - 网络连接错误
  - Checkpoint 未找到
  - 端口被占用
  - Segfault / Core dump
  - Python Traceback
  - 进程被杀 (SIGKILL/OOM Killer)
  - World size 不匹配
  - HCCL 超时
- 累计 3 个错误后自动触发 kill_all
- 5 分钟无日志输出触发静默告警（可能 hang）

## 紧急停止

### 杀死所有机器上的训练进程

```bash
# 杀死所有可达机器
bash train.sh --kill

# 或直接用 Python
python3 kill_all.py

# 杀死指定机器
python3 kill_all.py 16 22

# 跳过确认直接杀
python3 kill_all.py --force
```

杀进程流程：
1. 在 docker 容器内查找 torchrun / pretrain_gpt 进程
2. 先发 SIGTERM（优雅退出），等 2 秒
3. 如果还活着，发 SIGKILL（强制杀死）
4. 在宿主机上查找直接使用 /dev/davinci* 的进程并杀死
5. 重置 NPU 状态
6. 验证所有进程已清理

## 参数详解

### 可修改的参数

通过交互模式编辑，或通过 YAML 配置文件覆盖：

| 分类 | 参数 | 默认值 | 说明 |
|------|------|--------|------|
| **模型** | model_preset | qwen3-150M | 模型预设（见下表） |
| | tokenizer_path | /mnt/models/MiniCPM | HuggingFace tokenizer 路径 |
| | seq_length | 4096 | 序列长度 |
| | tp / pp | 1 / 1 | 张量并行 / 流水线并行 |
| **训练** | mbs | 13 | micro batch size |
| | gbs | 1664 | global batch size |
| | train_iters | 300000 | 训练迭代次数 |
| | lr / min_lr | 5e-4 / 5e-5 | 学习率 / 最小学习率 |
| | lr_warmup_iters | 3000 | 学习率预热迭代 |
| | weight_decay | 1e-4 | 权重衰减 |
| | clip_grad | 1.0 | 梯度裁剪 |
| | seed | 42 | 随机种子 |
| **Checkpoint** | ckpt_save_dir | /mnt/models/0627 | 保存路径 |
| | ckpt_load_dir | /mnt/models/0627 | 加载路径 |
| | save_interval | 5000 | 每 N 迭代保存 |
| **数据** | base_data_dir | /mnt/models/DATA_BIN | 数据根目录 |
| | data_dirs | (见配置) | 数据子目录列表 |
| | dir_weights | (见配置) | 各数据目录权重 |
| | data_cache_path | /mnt/models/dataset_cache_final | 数据缓存路径 |
| **输出** | log_interval | 10 | 每 N 迭代输出日志 |
| | eval_interval | 10000 | 评估间隔 |
| | wandb_project | 0521 | W&B 项目名 |
| | wandb_experiment | cpm-mini-150M-cleaned_data | W&B 实验名 |
| **分布式** | master_port | 26011 | torchrun master 端口 |
| | npus_per_node | 8 | 每节点 NPU 数 |

### 模型预设

在 `config.py` 的 `MODEL_PRESETS` 中定义：

| 预设名 | 层数 | 隐藏维度 | 注意力头 | FFN | 词表大小 | 说明 |
|--------|------|---------|---------|-----|---------|------|
| qwen3-150M | 28 | 768 | 12 (4 KV) | 1536 | 73440 | MiniCPM 风格 150M |
| qwen3-0.6B | 28 | 1024 | 16 (8 KV) | 3072 | 151936 | Qwen3 0.6B |

添加新模型：在 `config.py` 的 `MODEL_PRESETS` 字典中添加新条目即可。

### YAML 配置文件

```yaml
# configs/my_experiment.yaml
model_preset: qwen3-150M
ckpt_save_dir: /mnt/models/exp01
ckpt_load_dir: /mnt/models/exp01
train_iters: 100000
mbs: 8
gbs: 512
lr: "3e-4"
data_dirs:
  - CPM/Fineweb-Edu-Chinese
  - CPM/dclm-edu
dir_weights:
  - "0.5"
  - "0.5"
wandb_experiment: my-experiment-01
```

使用：
```bash
bash train.sh 16 22 --config configs/my_experiment.yaml
```

## 工作原理

### 架构

```
┌──────────────────────────────────────────────────┐
│  Host (train_script.py)                          │
│                                                  │
│  1. 选择机器 → 生成 rank_table.json             │
│  2. 生成 per-node 训练脚本 (generated/*.sh)     │
│  3. SSH 到每台机器 → docker exec 启动训练       │
│  4. 监控日志 + NPU + 错误检测                   │
│                                                  │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐          │
│  │ Node 0  │  │ Node 1  │  │ Node 2  │          │
│  │ .16     │  │ .22     │  │ .7      │          │
│  │ Master  │  │ Worker  │  │ Worker  │          │
│  │         │  │         │  │         │          │
│  │ Docker  │  │ Docker  │  │ Docker  │          │
│  │ verl    │  │ verl    │  │ verl    │          │
│  │         │  │         │  │         │          │
│  │ torchrun│  │ torchrun│  │ torchrun│          │
│  │ 8 NPUs  │  │ 8 NPUs  │  │ 8 NPUs  │          │
│  └────┬────┘  └────┬────┘  └────┬────┘          │
│       │            │            │                │
│       └────────────┴────────────┘                │
│              HCCL over RoCE                       │
│              (192.168.10.x)                       │
│                                                   │
│  共享存储: /mnt (NFS)                             │
│  - rank_table_generated.json                     │
│  - MindSpeed-LLM-v2.3.0/                         │
│  - DATA_BIN/                                     │
│  - checkpoint dir                                │
└──────────────────────────────────────────────────┘
```

### Rank Table 生成

系统根据用户选择的机器动态生成 rank_table.json：

```python
# 选择 .16 + .22 → 生成:
{
    "status": "completed",
    "server_count": "2",
    "server_list": [
        {
            "server_id": "110.129.0.16",
            "device": [
                {"device_id": "0", "device_ip": "192.168.10.116", "rank_id": "0"},
                {"device_id": "1", "device_ip": "192.168.10.117", "rank_id": "1"},
                ...  # 8 devices
            ]
        },
        {
            "server_id": "110.129.0.22",
            "device": [
                {"device_id": "0", "device_ip": "192.168.10.108", "rank_id": "8"},
                ...  # 8 devices
            ]
        }
    ]
}
```

注意：不包含 `version` 字段，兼容 CANN 8.3.RC1（HCCL 8.3 不支持 version "2.0"）。

### 生成的训练脚本

每台机器生成一个独立的训练脚本 `generated/train_nodeN.sh`：

- 包含完整的容器内环境设置（conda activate ms, CANN env, driver env）
- 自动 unset proxy
- 设置 HCCL 超时参数
- 数据目录扫描逻辑（自动查找 .bin/.idx 对，按权重分配）
- torchrun 启动命令（带所有 Megatron 参数）
- 日志输出到指定文件

脚本可以直接手动执行（在容器内）：
```bash
docker exec -it verl bash
cd /mnt/models/CODE/MindSpeed-LLM-v2.3.0
bash /mnt/models/CODE/train_script/generated/train_node0.sh
```

### SSH 通信

- 无密码机器（.16, .18, .20, .22）：使用 SSH key 认证
- 有密码机器（.5, .7, .12, .14）：使用 sshpass
- 命令通过 base64 编码传输，避免引号转义问题
- 所有 SSH 连接设置 StrictHostKeyChecking=no

## 故障排查

### 训练启动失败

**症状：** 某个节点启动失败

**排查步骤：**
1. 检查 SSH 连通性：`python3 train_script.py --list`
2. 检查 Docker 容器状态：`ssh root@<ip> 'docker ps'`
3. 检查日志文件：`tail -100 <log_file>`
4. 常见原因：
   - 容器未运行 → `docker start verl`
   - conda ms 环境不存在 → 检查容器镜像
   - rank_table 不在共享存储上 → 检查 NFS 挂载
   - 端口被占用 → 修改 `--master_port`

### HCCL 通信失败

**症状：** `Invalid_Ranktable_Configuration(EI0004)` 或 HCCL timeout

**排查步骤：**
1. 检查 rank_table 格式（不能有 version 字段）
2. 检查 TLS 一致性（跨系列组网时）：
   ```bash
   # 在每台机器上检查
   hccn_tool -i 0 -tls -g
   # 如果 tls=1 而其他机器 tls=0，需要统一：
   hccn_tool -i 0 -tls -s enable 0
   ```
3. 用 HCCL 测试工具验证：`python3 /mnt/models/CODE/hccl_test/run_hccl_test.py 16 22`

### NPU OOM

**症状：** `CUDA out of memory` 或 `Killed` (OOM Killer)

**排查步骤：**
1. 检查 NPU HBM 占用：`python3 monitor.py --npu-only 16`
2. 减小 micro batch size：`mbs` 从 13 降到 8 或 4
3. 检查序列长度：`seq_length` 过大会增加显存
4. 检查是否有残留进程占用 NPU：`python3 kill_all.py --force`

### 训练 Hang（无日志输出）

**症状：** 监控器报告节点静默超过 5 分钟

**排查步骤：**
1. 检查日志文件是否有新内容：`tail -f <log_file>`
2. 检查 NPU 利用率：如果 AICore=0% 说明确实 hang
3. 检查 HCCL 是否在等待：可能是某个节点崩溃导致其他节点等待
4. 杀掉所有进程重新启动：`python3 kill_all.py --force`

### 进程残留

**症状：** 启动新训练时报告端口被占用或 NPU 被占用

**解决：**
```bash
python3 kill_all.py --force
# 或指定机器
python3 kill_all.py 16 22 --force
```

## 与现有工具的关系

| 工具 | 位置 | 关系 |
|------|------|------|
| launch_multi_node.sh | MindSpeed-LLM/examples/mcore/qwen3/ | 本系统的前身，bash 实现。本系统是其 Python 重写，功能更全面 |
| run_hccl_test.py | /mnt/models/CODE/hccl_test/ | HCCL 通信测试工具，本系统复用了其机器注册表和 SSH 工具模式 |
| diag_node.sh | MindSpeed-LLM/examples/mcore/qwen3/ | 节点诊断脚本，本系统的环境设置逻辑参考了它 |
| pretrain_qwen3_*.sh | MindSpeed-LLM/examples/mcore/qwen3/ | 原始训练脚本模板，本系统自动生成等价脚本 |

## 更新机器列表

如果集群新增或移除机器，修改 `config.py` 的 `MACHINES` 列表：

```python
MACHINES = [
    {
        "id": 24,                    # 机器 ID（用于命令行指定）
        "ip": "110.129.0.24",        # SSH IP
        "name": "gpu-server-09",     # 主机名
        "board": "IT21HMDC_Bin6",    # 板卡型号
        "password": None,            # None=SSH key, "xxx"=sshpass
        "npu_ips": [                 # 8 个 NPU 的 RoCE IP
            "192.168.10.132",
            "192.168.10.133",
            ...
        ],
        "iface": "enp189s0f0",       # 网卡接口名
    },
]
```

## 最佳实践

1. **先用 dry-run 检查**：`bash train.sh 16 22 --dry-run`，检查生成的脚本
2. **小规模测试**：先用 1-2 台机器测试，确认无误后再扩展
3. **监控前 10 分钟**：训练启动后密切关注日志，大多数错误在前几个 iteration 出现
4. **定期检查 NPU**：长时间训练时定期查看 NPU 温度和 HBM 占用
5. **checkpoint 验证**：resume 模式启动后检查是否正确加载了上一个 checkpoint 的 iter
6. **避免端口冲突**：同时跑多个训练时使用不同的 master_port
