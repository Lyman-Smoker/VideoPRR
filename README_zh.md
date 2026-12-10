# VideoPRR：重新审视生成式视频奖励模型中串行维度评估的必要性

[English](README.md) | [中文](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.12565-b31b1b.svg)](https://arxiv.org/abs/2612.12565)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Lymann%2FVideoPRR-yellow)](https://huggingface.co/Lymann/VideoPRR)

**论文标题：** Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models

Yuan-Ming Li<sup>1</sup>, Xinyu Li<sup>1</sup>, Yu-Ming Tang<sup>2</sup>, Zehan Wang<sup>3</sup>, Bowen Ping<sup>4</sup>, Wei-Jin Huang<sup>1</sup>, Kun-Yu Lin<sup>5</sup>, Wei-Shi Zheng<sup>1</sup>

<sup>1</sup>中山大学 &nbsp; <sup>2</sup>DeepCybo &nbsp; <sup>3</sup>浙江大学 &nbsp; <sup>4</sup>西安交通大学 &nbsp; <sup>5</sup>南洋理工大学

[论文链接 (arXiv)](https://arxiv.org/abs/2612.12565) | [模型权重 (HuggingFace)](https://huggingface.co/Lymann/VideoPRR)

## 📢 最新动态（News）
- [2026/12/10] **VideoPRR (7B)** 与 **VideoPRR (9B)** 预训练权重（Stage-1 SFT 与 Stage-2 GRPO）已上传至 [🤗 HuggingFace](https://huggingface.co/Lymann/VideoPRR)！
- [2026/12/10] 论文已发布至 [arXiv](https://arxiv.org/abs/2612.12565)！
- [2026/12/04] 发布 **VideoPRR** 核心训练、评测与共享前缀扇出推理代码库（同时支持 **Qwen2.5-VL-7B** 与 **Qwen3.5-9B**）。

## 👀 概述（Overview）

本文重新审视了生成式视频奖励模型（VideoGRMs）中的一个基础设计假设：**多个评估维度是否必须在单条自回归思维链（CoT）中串行推理并打分？** 通过三组受控诊断实验（维度顺序排列、前序分数单点干预、以及全排列混合训练对比），我们发现串行评估会引入固有的跨维度偏差——调换维度顺序会改变大部分样本的打分，前序分数的微小扰动会显著偏移后续维度的判断，且即便在全部维度排列组合上训练也无法消除这种依赖。

基于上述发现，我们提出 **VideoPRR（Parallel Rubric Reasoning，并行维度推理）**，在统一多模态模型中共享视觉表征与模型参数，同时隔离各评估维度的生成推理轨迹：

$$p(\{y_r\}_{r \in \mathcal{R}} \mid x) = \prod_{r \in \mathcal{R}} p(y_r \mid x, r)$$

VideoPRR 采用**维度隔离监督微调（Stage-1）**与**联合组相对策略优化（Stage-2）**两阶段训练，并结合**共享前缀扇出推理（Shared-Prefix Fan-Out Serving）**，每个视频仅执行一次视觉编码和共享前缀 prefill，随后并行解码各个维度分支。

<p align="center">
  <img src="assets/teaser.png" alt="串行评估与并行维度推理对比" width="95%">
</p>

## 🏠 模型库（Model Zoo）

所有权重已托管至 [🤗 Lymann/VideoPRR](https://huggingface.co/Lymann/VideoPRR)：

| 训练阶段 | Qwen2.5-VL-7B | Qwen3.5-9B |
|---|---|---|
| 基座模型（Base Model） | [🤗 Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | [🤗 Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Stage-1 (`VideoPRR-SFT`) | [🤗 VideoPRR-7B-SFT](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-7B-SFT) | [🤗 VideoPRR-9B-SFT](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-9B-SFT) |
| Stage-2 (`VideoPRR-GRPO`) | [🤗 VideoPRR-7B-GRPO](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-7B-GRPO) | [🤗 VideoPRR-9B-GRPO](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-9B-GRPO) |

按需下载单个权重子目录（以 `VideoPRR-9B-GRPO` 为例）：

```bash
hf download Lymann/VideoPRR --include "VideoPRR-9B-GRPO/*" --local-dir ./checkpoints
```

## 🏆 主要实验结果（Main Results）

在域内 **VideoScore-Bench-v2** 与四个域外基准（**VideoGen-RewardBench**、**T2VQA-DB**、**MJ-Bench-Video**、**VideoPhy2**）上的对比结果：

| 模型 | 基座模型 | ID Acc. | ID Relaxed | ID PLCC | OOD Avg. | VideoGen | T2VQA | MJ-Bench | VideoPhy2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VideoScore2 (Report) | Qwen2.5-VL-7B | 44.35 | 90.78 | 60.37 | 50.37 | 51.53 | 50.60 | 65.77 | 33.58 |
| **VideoPRR-SFT (7B)** | Qwen2.5-VL-7B | 43.47 | 89.60 | 58.34 | 53.46 | 56.45 | 57.52 | 68.53 | 31.35 |
| **VideoPRR-GRPO (7B)** | Qwen2.5-VL-7B | **49.93** | **92.93** | **66.81** | **54.49** | **59.64** | 54.23 | **69.40** | 34.67 |
| **VideoPRR-GRPO (9B)** | Qwen3.5-9B | **52.20** | **95.00** | **71.02** | **58.56** | **61.51** | **63.56** | **71.98** | **37.18** |

## 📂 代码结构（Repository Structure）

**Qwen2.5-VL-7B** 与 **Qwen3.5-9B** 的训练代码与启动脚本分别放置在两个独立子文件夹（`train_qwen25/` 与 `train_qwen35/`）中：

```text
VideoPRR/
├── assets/                                # README 展示配图
├── videoprr/                              # 公共核心协议、奖励函数与多模态基础 GRPO 训练器
│   ├── prompts.py                         # 维度定义、分支 prompt/response 构造与解析
│   ├── joint_utils.py                     # 分级联合奖励、分支格式奖励与优势归一化
│   └── grpo_base.py                       # 多模态 GRPO 基础训练器
├── train_qwen25/                          # Qwen2.5-VL-7B 训练代码（Stage-1 SFT + Stage-2 Joint-GRPO）
│   ├── configs/                           # LLaMA-Factory YAML 与 DeepSpeed ZeRO-3 配置
│   ├── data/                              # Branch-SFT 与 Branch-GRPO 数据准备脚本
│   ├── joint_branch_grpo_trainer.py
│   ├── train_joint_branch_grpo.py
│   ├── scripts/                           # run_sft_qwen25.sh 与 run_grpo_qwen25.sh
│   └── requirements.txt
├── train_qwen35/                          # Qwen3.5-9B 训练代码（Stage-1 FSDP2 SFT + Stage-2 ZeRO-2 GRPO）
│   ├── configs/                           # LLaMA-Factory YAML、FSDP2 与 DeepSpeed ZeRO-2 配置
│   ├── branch_protocol.py                 # Qwen3.5 SFT 对话模板与对齐的视频采样/解码协议
│   ├── materialize_full_checkpoint.py     # 将冻结基座视觉权重合并回 FSDP2 权重目录
│   ├── qwen35_joint_branch_grpo_trainer.py
│   ├── train_qwen35_joint_branch_grpo.py
│   ├── scripts/                           # run_sft_qwen35.sh 与 run_grpo_qwen35.sh
│   └── requirements.txt
├── eval/                                  # VideoScore-Bench-v2 评测（自动支持 Qwen2.5-VL 与 Qwen3.5）
└── serving/                               # 共享前缀扇出推理（vLLM + HF KV Fork）
```

## ⛰️ 快速开始（Get Started）

### 环境安装

由于 **Qwen2.5-VL-7B** 和 **Qwen3.5-9B** 依赖不同版本的 `transformers` 与 `trl`，建议分别创建独立的 Conda 环境。

#### 环境 1：Qwen2.5-VL-7B（Python 3.10）

```bash
conda create -n videoprr-qwen25 python=3.10 -y
conda activate videoprr-qwen25
pip install -r train_qwen25/requirements.txt
# Stage-1 SFT 需要安装 LLaMA-Factory
pip install llamafactory
```

#### 环境 2：Qwen3.5-9B（Python 3.11）

```bash
conda create -n videoprr-qwen35 python=3.11 -y
conda activate videoprr-qwen35
pip install -r train_qwen35/requirements.txt
# Stage-1 FSDP2 SFT 需要安装支持 Qwen3.5 模板的 LLaMA-Factory：
# git clone https://github.com/hiyouga/LLaMA-Factory.git && pip install -e LLaMA-Factory
# （可选，Stage-2 GRPO 推荐）安装 GatedDeltaNet 加速算子：
# pip install fla-core==0.5.2 flash-linear-attention==0.5.2 causal-conv1d==1.7.0
```

### 准备 VideoFeedback2 数据集

请从 [🤗 TIGER-Lab/VideoFeedback2](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2) 下载数据集（包含 `data_27k_train_SFT.json`、`data_27k_train_RL.json`、`data_27k_test (VideoScoreBench-v2).json` 及对应视频文件）。

### 构建维度隔离 SFT 与 Joint-GRPO 训练数据

Qwen2.5-VL-7B 与 Qwen3.5-9B 共享同一份处理后的 Branch-SFT 和 Branch-GRPO 数据：

```bash
# 1️⃣ 构建维度隔离 Branch-SFT 数据（ShareGPT 格式 + dataset_info.json）
python3 train_qwen25/data/prepare_branch_sft_data.py \
  --source /PATH/TO/VideoFeedback2/data_27k_train_SFT.json \
  --video-dir /PATH/TO/VideoFeedback2/videos_27k/all_videos \
  --output-dir ./data/branch_sft

# 2️⃣ 构建三分支 Joint-GRPO 清单
python3 train_qwen25/data/prepare_branch_grpo_data.py \
  --source /PATH/TO/VideoFeedback2/data_27k_train_RL.json \
  --video-root /PATH/TO/VideoFeedback2/videos_27k/all_videos \
  --output ./data/branch_grpo/data_27k_train_RL_joint_branch.json
```

## 🔥 训练（Training）

使用以下脚本即可复现两阶段训练，请将命令中的占位路径替换为你的实际数据集和模型路径。

### Qwen2.5-VL-7B（`train_qwen25/`）

#### Stage-1：维度隔离 SFT

将每条多维度标注视频拆分为三条单维度训练样本，冻结视觉编码器与多模态投影层并微调语言模型（DeepSpeed ZeRO-3，`lr=5e-5`，2 epochs，8 卡）：

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen25-7b-sft \
NPROC_PER_NODE=8 \
bash train_qwen25/scripts/run_sft_qwen25.sh
```

#### Stage-2：Joint-GRPO

每个维度分支独立采样 $G=8$ 条 rollout，仅通过分级多维度联合任务奖励与分支局部格式奖励耦合优化共享策略（`4×8` 卡，DeepSpeed ZeRO-3，`lr=2e-6`，`beta=0.04`）。在各节点上分别启动（设置 `NODE_RANK=0,1,2,3`）：

```bash
MODEL_PATH=./checkpoints/videoprr-qwen25-7b-sft \
DATA_PATH=./data/branch_grpo/data_27k_train_RL_joint_branch.json \
MEDIA_ROOT=/PATH/TO/VideoFeedback2/videos_27k/all_videos \
OUTPUT_DIR=./checkpoints/videoprr-qwen25-7b-grpo \
NNODES=4 NODE_RANK=0 NPROC_PER_NODE=8 \
MASTER_ADDR=<MASTER_IP> MASTER_PORT=29500 \
bash train_qwen25/scripts/run_grpo_qwen25.sh
```

---

### Qwen3.5-9B（`train_qwen35/`）

**NOTE**：在 Transformers 5.x + DeepSpeed ZeRO-3 下，`zero.init()` 会导致 Qwen3.5 语言模型权重加载异常，因此 Stage-1 采用 **Accelerate FSDP2**（`lr=1e-5`），Stage-2 采用禁用重叠通信的 **DeepSpeed ZeRO-2** 以确保 BF16 数值稳定。由于 FSDP2 可训练状态字典不包含冻结的视觉权重，`run_sft_qwen35.sh` 会在训练完成后自动运行 `materialize_full_checkpoint.py` 合并基座视觉权重，输出可直接被 `from_pretrained` 加载的完整模型。

#### Stage-1：维度隔离 SFT（FSDP2）

```bash
BASE_MODEL=Qwen/Qwen3.5-9B \
LLAMAFACTORY_TRAIN_PY=/PATH/TO/LLaMA-Factory/src/train.py \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen35-9b-sft \
NPROC_PER_NODE=8 \
bash train_qwen35/scripts/run_sft_qwen35.sh
```

#### Stage-2：Joint-GRPO（DeepSpeed ZeRO-2）

在各节点上分别启动（设置 `NODE_RANK=0,1,2,3`）：

```bash
MODEL_PATH=./checkpoints/videoprr-qwen35-9b-sft \
DATA_PATH=./data/branch_grpo/data_27k_train_RL_joint_branch.json \
MEDIA_ROOT=/PATH/TO/VideoFeedback2/videos_27k/all_videos \
OUTPUT_DIR=./checkpoints/videoprr-qwen35-9b-grpo \
NNODES=4 NODE_RANK=0 NPROC_PER_NODE=8 \
MASTER_ADDR=<MASTER_IP> MASTER_PORT=29500 \
bash train_qwen35/scripts/run_grpo_qwen35.sh
```

## 📏 评测（Evaluation）

`eval/evaluate_videoscorebench.py` 会自动根据权重目录中的 `config.json` 识别 `qwen2_5_vl` 或 `qwen3_5`，并在 **VideoScore-Bench-v2** 上完成多卡分片评测与指标汇总：

```bash
NUM_GPUS=8 bash eval/run_eval.sh \
  /PATH/TO/YOUR/VIDEOPRR/MODEL \
  "/PATH/TO/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /PATH/TO/VideoFeedback2/videos_27k_test \
  ./outputs/eval_videoscorebench \
  42
```

## ⚡ 共享前缀扇出推理（Shared-Prefix Fan-Out Serving）

为消除多分支独立推理带来的重复视觉编码与前缀 prefill（在 VideoScore-Bench-v2 上，共享视频+提示前缀平均占输入长度的 85.5%，约 1,242 tokens），我们提供了基于 vLLM 连续批处理只读 Paged KV 复用的**共享前缀扇出推理**实现，以及 HuggingFace 级别的视觉特征复用与 KV Fork 原语（位于 `serving/hf_fanout/`）。

<p align="center">
  <img src="assets/serving_schematic.png" alt="共享前缀扇出推理示意图" width="95%">
</p>

在单张 NVIDIA H20 GPU 上，16 并发视频负载下，共享前缀扇出将 VideoPRR 吞吐量从 **1.711** 提升至 **2.915 videos/s**（**+70.4%**），并将 p50 延迟从 **8.87 s** 降至 **5.15 s**；在同等约 2.2 videos/s 吞吐下，相比优化后的串行 VideoScore2 将 p50 延迟降低 **4.0×**。

<p align="center">
  <img src="assets/serving_throughput.png" alt="推理吞吐量与延迟对比" width="60%">
</p>

```bash
CONCURRENCY=1,4,8,16,32 bash serving/run_serving_benchmark.sh \
  /PATH/TO/YOUR/VIDEOPRR/MODEL \
  "/PATH/TO/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /PATH/TO/VideoFeedback2/videos_27k_test \
  ./outputs/serving_fanout.json
```

## ✒️ 引用（Citation）

如果本工作对您的研究有帮助，欢迎引用：

```bibtex
@article{li2026videoprr,
  title={Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models},
  author={Li, Yuan-Ming and Li, Xinyu and Tang, Yu-Ming and Wang, Zehan and Ping, Bowen and Huang, Wei-Jin and Lin, Kun-Yu and Zheng, Wei-Shi},
  journal={arXiv preprint arXiv:2612.12565},
  year={2026}
}
```

## 📜 开源协议（License）

- 本项目的代码与模型基于 **CC-BY-NC-SA 4.0** 协议开源，**仅限**学术研究用途，禁止商业使用。
- 本项目模型基于 [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) 与 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 开发，并遵循其原始协议。

## 🙏 致谢（Acknowledgement）

我们衷心感谢以下开源项目为本工作奠定的基础：[VideoScore2](https://github.com/TIGER-AI-Lab/VideoScore)、[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)、[Video-R1](https://github.com/tulerfeng/Video-R1)、[TRL](https://github.com/huggingface/trl) 与 [vLLM](https://github.com/vllm-project/vllm)。
