# VideoPRR：重新审视生成式视频奖励模型中串行维度评估的必要性

[English](README.md) | [中文](README_zh.md)

**论文标题：** Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models

**作者：** Yuan-Ming Li<sup>1</sup>, Xinyu Li<sup>1</sup>, Yu-Ming Tang<sup>2</sup>, Zehan Wang<sup>3</sup>, Bowen Ping<sup>4</sup>, Wei-Jin Huang<sup>1</sup>, Kun-Yu Lin<sup>5</sup>, Wei-Shi Zheng<sup>1</sup>

<sup>1</sup>中山大学 &nbsp; <sup>2</sup>DeepCybo &nbsp; <sup>3</sup>浙江大学 &nbsp; <sup>4</sup>西安交通大学 &nbsp; <sup>5</sup>南洋理工大学

---

## 简介

现有的生成式视频奖励模型（VideoGRMs）通常在单条自回归思维链（CoT）中串行推理并输出多个评估维度（如**视觉质量**、**图文对齐**、**物理/常识一致性**）的分数。本文发现，这种串行设计会引入固有的跨维度偏差：仅仅调换评估维度的顺序就会改变大部分样本的预测分数；对前序维度分数的单点扰动会显著偏移下游维度的判断；即便在全部维度排列组合上进行混合训练，也无法消除这种串行依赖。

为此，我们提出 **VideoPRR（Parallel Rubric Reasoning，并行维度推理）**，在统一多模态模型中共享视频视觉表征与模型参数，同时隔离各评估维度的生成推理轨迹：

$$p(\{y_r\}_{r \in \mathcal{R}} \mid x) = \prod_{r \in \mathcal{R}} p(y_r \mid x, r)$$

- **第一阶段 — 维度隔离监督微调（Rubric-Isolated SFT）：** 将每条多维度标注视频拆分为 $K$ 条单维度训练样本 $\{(x, r, y_r^\star)\}_{r \in \mathcal{R}}$，在同一个共享多模态模型上以标准交叉熵训练。
- **第二阶段 — 联合组相对策略优化（Joint-GRPO）：** 每个维度分支独立采样 $G$ 条 rollout，仅通过分级多维度联合任务奖励（叠加分支局部格式奖励）建立协同监督；训练采用显存受控的三分支顺序 replay 与反向传播。
- **共享前缀扇出推理（Shared-Prefix Fan-Out Serving）：** 每个视频仅执行一次视觉编码与共享前缀 prefill，存入只读 Paged KV 块（vLLM）或可分叉前缀 KV 状态（HF），随后并行扇出解码 $K$ 个维度分支，消除冗余计算。

---

## 主要实验结果

### 域内（`VideoScore-Bench-v2`）与域外（OOD）基准对比

| 模型 | 基座模型 | ID Acc. (%) | ID Relaxed (%) | ID PLCC | OOD Avg. | VideoGen | T2VQA | MJ-Bench | VideoPhy2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VideoScore2 (Report) | Qwen2.5-VL-7B | 44.35 | 90.78 | 60.37 | 50.37 | 51.53 | 50.60 | 65.77 | 33.58 |
| **VideoPRR-SFT (7B)** | Qwen2.5-VL-7B | 43.47 | 89.60 | 58.34 | 53.46 | 56.45 | 57.52 | 68.53 | 31.35 |
| **VideoPRR-GRPO (7B)** | Qwen2.5-VL-7B | **49.93** | **92.93** | **66.81** | **54.49** | **59.64** | 54.23 | **69.40** | 34.67 |
| **VideoPRR-GRPO (9B)** | Qwen3.5-9B | **52.20** | **95.00** | **71.02** | **58.56** | **61.51** | **63.56** | **71.98** | **37.18** |

### 推理服务效率（单张 NVIDIA H20，vLLM）

- 在 16 并发视频负载下，共享前缀扇出（Shared-Prefix Fan-Out）将 VideoPRR 吞吐量从 **1.711** 提升至 **2.915 videos/s**（**+70.4%**），并将 p50 延迟从 **8.87 s** 降至 **5.15 s**。
- 在同等约 2.2 videos/s 吞吐量下，相比优化后的串行 VideoScore2，VideoPRR 将 p50 延迟降低 **4.0×**（**1.72 s** vs. **6.84 s**）。

---

## 代码结构

Qwen2.5-VL-7B 与 Qwen3.5-9B 的训练代码分别独立存放在 `train_qwen25/` 与 `train_qwen35/` 两个子目录中：

```text
VideoPRR/
├── README.md                              # 英文文档
├── README_zh.md                           # 中文文档
├── videoprr/                              # 公共核心协议、奖励函数与基础 GRPO 训练器
│   ├── prompts.py                         # 维度定义、分支 prompt/response 构造与分数解析
│   ├── joint_utils.py                     # 分级联合奖励、格式奖励与分支优势归一化
│   └── grpo_base.py                       # 多模态 GRPO 基础训练器
├── train_qwen25/                          # Qwen2.5-VL-7B 训练代码（SFT + Joint-GRPO）
│   ├── configs/
│   │   ├── sft_qwen25_branch.yaml         # LLaMA-Factory Branch-SFT 配置（lr=5e-5, ZeRO-3）
│   │   ├── ds_zero3_sft.json              # SFT DeepSpeed ZeRO-3 配置
│   │   └── ds_zero3_grpo.json             # GRPO DeepSpeed ZeRO-3 配置
│   ├── data/
│   │   ├── prepare_branch_sft_data.py     # 将 VideoFeedback2 SFT 数据拆分为三维度分支数据
│   │   └── prepare_branch_grpo_data.py    # 将 VideoFeedback2 RL 数据构造为三分支 GRPO 清单
│   ├── joint_branch_grpo_trainer.py       # Qwen2.5-VL Joint-GRPO 核心训练器
│   ├── train_joint_branch_grpo.py         # Qwen2.5-VL Joint-GRPO 启动入口
│   ├── scripts/
│   │   ├── run_sft_qwen25.sh              # Stage 1 SFT 启动脚本（8 卡）
│   │   └── run_grpo_qwen25.sh             # Stage 2 Joint-GRPO 启动脚本（4x8 卡）
│   └── requirements.txt
├── train_qwen35/                          # Qwen3.5-9B 训练代码（FSDP2 SFT + ZeRO-2 Joint-GRPO）
│   ├── configs/
│   │   ├── sft_qwen35_branch.yaml         # LLaMA-Factory Branch-SFT 配置（qwen3_5_nothink, lr=1e-5）
│   │   ├── fsdp2_config.yaml              # Accelerate FSDP2 配置
│   │   └── ds_zero2_grpo.json             # DeepSpeed ZeRO-2 配置（非重叠 BF16 归约，保证数值稳定）
│   ├── branch_protocol.py                 # Qwen3.5 对话模板与对齐的视频采样/解码协议
│   ├── materialize_full_checkpoint.py     # 将冻结的基座视觉权重合并回 FSDP2 权重目录
│   ├── qwen35_joint_branch_grpo_trainer.py# Qwen3.5 Joint-GRPO 训练后端
│   ├── train_qwen35_joint_branch_grpo.py  # Qwen3.5 Joint-GRPO 启动入口
│   ├── scripts/
│   │   ├── run_sft_qwen35.sh              # Stage 1 FSDP2 SFT + 权重合并启动脚本
│   │   └── run_grpo_qwen35.sh             # Stage 2 Joint-GRPO 启动脚本（4x8 卡）
│   └── requirements.txt
├── eval/                                  # VideoScore-Bench-v2 评测（同时支持 Qwen2.5-VL 与 Qwen3.5）
│   ├── evaluate_videoscorebench.py
│   ├── summarize_eval.py
│   └── run_eval.sh
└── serving/                               # 共享前缀扇出推理（vLLM + HF KV Fork）
    ├── grouped_request.py                 # 父子分组请求生命周期管理与级联取消
    ├── vllm_patches.py                    # vLLM 运行时兼容补丁
    ├── native_vllm_runner.py              # 原生 vLLM 批量推理评测脚本
    ├── async_vllm_runner.py               # vLLM 连续批处理共享前缀扇出服务脚本
    ├── hf_fanout/                         # HuggingFace 级视觉特征复用与共享前缀 KV Fork
    └── run_serving_benchmark.sh
```

---

## 环境安装

由于 **Qwen2.5-VL-7B** 和 **Qwen3.5-9B** 所依赖的 `transformers` / `trl` 版本不同，建议分别创建独立环境。

### 1. Qwen2.5-VL-7B 环境（Python 3.10）

```bash
conda create -n videoprr-qwen25 python=3.10 -y
conda activate videoprr-qwen25
pip install -r train_qwen25/requirements.txt
# Stage 1 SFT 需要安装 LLaMA-Factory：
pip install llamafactory
```

### 2. Qwen3.5-9B 环境（Python 3.11）

```bash
conda create -n videoprr-qwen35 python=3.11 -y
conda activate videoprr-qwen35
pip install -r train_qwen35/requirements.txt
# Stage 1 FSDP2 SFT 需要安装支持 Qwen3.5 的 LLaMA-Factory：
# git clone https://github.com/hiyouga/LLaMA-Factory.git && pip install -e LLaMA-Factory
# Stage 2 GRPO 推荐安装 GatedDeltaNet 加速算子：
# pip install fla-core==0.5.2 flash-linear-attention==0.5.2 causal-conv1d==1.7.0
```

---

## 数据准备

请从 [VideoFeedback2](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2) 下载数据（包含 `data_27k_train_SFT.json`、`data_27k_train_RL.json`、`data_27k_test (VideoScoreBench-v2).json` 及对应视频文件）。

Qwen2.5-VL-7B 与 Qwen3.5-9B 共享同一份处理后的 Branch-SFT 和 Branch-GRPO 数据：

```bash
# 1. 构建维度隔离 Branch-SFT 数据（ShareGPT 格式 + dataset_info.json）
python3 train_qwen25/data/prepare_branch_sft_data.py \
  --source /path/to/VideoFeedback2/data_27k_train_SFT.json \
  --video-dir /path/to/VideoFeedback2/videos_27k/all_videos \
  --output-dir ./data/branch_sft

# 2. 构建三分支 Joint-GRPO 清单
python3 train_qwen25/data/prepare_branch_grpo_data.py \
  --source /path/to/VideoFeedback2/data_27k_train_RL.json \
  --video-root /path/to/VideoFeedback2/videos_27k/all_videos \
  --output ./data/branch_grpo/data_27k_train_RL_joint_branch.json
```

---

## 训练启动命令

### A. Qwen2.5-VL-7B（`train_qwen25/`）

**Stage 1 — 维度隔离 SFT（8 卡，DeepSpeed ZeRO-3，`lr=5e-5`，2 epochs）：**

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen25-7b-sft \
NPROC_PER_NODE=8 \
bash train_qwen25/scripts/run_sft_qwen25.sh
```

**Stage 2 — Joint-GRPO（4×8 卡，DeepSpeed ZeRO-3，`G=8`，`lr=2e-6`，`beta=0.04`）：**

在各个节点上分别运行（设置 `NODE_RANK=0,1,2,3`）：

```bash
MODEL_PATH=./checkpoints/videoprr-qwen25-7b-sft \
DATA_PATH=./data/branch_grpo/data_27k_train_RL_joint_branch.json \
MEDIA_ROOT=/path/to/VideoFeedback2/videos_27k/all_videos \
OUTPUT_DIR=./checkpoints/videoprr-qwen25-7b-grpo \
NNODES=4 NODE_RANK=0 NPROC_PER_NODE=8 \
MASTER_ADDR=<MASTER_IP> MASTER_PORT=29500 \
bash train_qwen25/scripts/run_grpo_qwen25.sh
```

---

### B. Qwen3.5-9B（`train_qwen35/`）

**Stage 1 — 维度隔离 SFT（8 卡，Accelerate FSDP2，`lr=1e-5`，2 epochs）：**

> 说明：由于 FSDP2 可训练 state dict 不包含冻结的视觉编码器权重，`run_sft_qwen35.sh` 会在训练结束后自动调用 `materialize_full_checkpoint.py`，将基座模型的视觉权重合并回输出目录，得到可直接由 `from_pretrained` 加载的完整权重。

```bash
BASE_MODEL=Qwen/Qwen3.5-9B \
LLAMAFACTORY_TRAIN_PY=/path/to/LLaMA-Factory/src/train.py \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen35-9b-sft \
NPROC_PER_NODE=8 \
bash train_qwen35/scripts/run_sft_qwen35.sh
```

**Stage 2 — Joint-GRPO（4×8 卡，DeepSpeed ZeRO-2，`G=8`，`lr=2e-6`，`beta=0.04`）：**

在各个节点上分别运行（设置 `NODE_RANK=0,1,2,3`）：

```bash
MODEL_PATH=./checkpoints/videoprr-qwen35-9b-sft \
DATA_PATH=./data/branch_grpo/data_27k_train_RL_joint_branch.json \
MEDIA_ROOT=/path/to/VideoFeedback2/videos_27k/all_videos \
OUTPUT_DIR=./checkpoints/videoprr-qwen35-9b-grpo \
NNODES=4 NODE_RANK=0 NPROC_PER_NODE=8 \
MASTER_ADDR=<MASTER_IP> MASTER_PORT=29500 \
bash train_qwen35/scripts/run_grpo_qwen35.sh
```

---

## 评测

`eval/evaluate_videoscorebench.py` 会根据权重目录中的 `config.json` 自动识别 `qwen2_5_vl` 与 `qwen3_5`，支持多卡分片评测与自动指标汇总：

```bash
NUM_GPUS=8 bash eval/run_eval.sh \
  ./checkpoints/videoprr-qwen25-7b-grpo \
  "/path/to/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /path/to/VideoFeedback2/videos_27k_test \
  ./outputs/eval_qwen25_grpo \
  42
```

---

## 共享前缀扇出推理（Shared-Prefix Fan-Out Serving）

基于 vLLM 评测连续批处理共享前缀扇出吞吐与延迟（需安装 `vllm`）：

```bash
CONCURRENCY=1,4,8,16,32 bash serving/run_serving_benchmark.sh \
  ./checkpoints/videoprr-qwen25-7b-grpo \
  "/path/to/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /path/to/VideoFeedback2/videos_27k_test \
  ./outputs/serving_fanout.json
```

HuggingFace 级别的视觉特征复用与共享前缀 KV Fork 实现位于 `serving/hf_fanout/`。

---

## 引用

如果本工作对您的研究有帮助，欢迎引用：

```bibtex
@article{li2026videoprr,
  title={Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models},
  author={Li, Yuan-Ming and Li, Xinyu and Tang, Yu-Ming and Wang, Zehan and Ping, Bowen and Huang, Wei-Jin and Lin, Kun-Yu and Zheng, Wei-Shi},
  journal={arXiv preprint},
  year={2026}
}
```

## 致谢

本项目基于 [VideoScore2](https://github.com/TIGER-AI-Lab/VideoScore)、[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)、[Video-R1](https://github.com/tulerfeng/Video-R1)、[TRL](https://github.com/huggingface/trl) 与 [vLLM](https://github.com/vllm-project/vllm) 构建，感谢上述开源项目的贡献。
