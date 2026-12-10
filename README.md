# VideoPRR: Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models

[English](README.md) | [中文](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.12565-b31b1b.svg)](https://arxiv.org/abs/2612.12565)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Lymann%2FVideoPRR-yellow)](https://huggingface.co/Lymann/VideoPRR)

Yuan-Ming Li<sup>1</sup>, Xinyu Li<sup>1</sup>, Yu-Ming Tang<sup>2</sup>, Zehan Wang<sup>3</sup>, Bowen Ping<sup>4</sup>, Wei-Jin Huang<sup>1</sup>, Kun-Yu Lin<sup>5</sup>, Wei-Shi Zheng<sup>1</sup>

<sup>1</sup>Sun Yat-sen University &nbsp; <sup>2</sup>DeepCybo &nbsp; <sup>3</sup>Zhejiang University &nbsp; <sup>4</sup>Xi'an Jiaotong University &nbsp; <sup>5</sup>Nanyang Technological University

[Paper (arXiv)](https://arxiv.org/abs/2612.12565) | [Models (HuggingFace)](https://huggingface.co/Lymann/VideoPRR)

## 📢 News
- [2026/12/10] Pretrained checkpoints for **VideoPRR (7B)** and **VideoPRR (9B)** (Stage-1 SFT & Stage-2 GRPO) are now released on [🤗 HuggingFace](https://huggingface.co/Lymann/VideoPRR)!
- [2026/12/10] Our paper is now available on [arXiv](https://arxiv.org/abs/2612.12565)!
- [2026/12/04] We release the core training, evaluation, and Shared-Prefix Fan-Out Serving codebase for **VideoPRR** (supporting both **Qwen2.5-VL-7B** and **Qwen3.5-9B**).

## 👀 Overview

Rather than proposing a complicated new architecture, this paper revisits a basic design choice in generative video reward modeling: *must multiple evaluation rubrics be reasoned about and scored serially within a single autoregressive chain?* Through controlled diagnostic probes (rubric-order permutations, single-score rollout interventions, and matched fixed- vs. all-order structured-CoT training), we reveal that serial rubric evaluation introduces inherent cross-rubric bias that even all-order training fails to remove.

To address this, we introduce **VideoPRR** (**Parallel Rubric Reasoning**), which shares visual evidence and model parameters across rubrics while isolating each rubric's generated reasoning trajectory:

$$p(\{y_r\}_{r \in \mathcal{R}} \mid x) = \prod_{r \in \mathcal{R}} p(y_r \mid x, r)$$

VideoPRR is trained via **Rubric-Isolated SFT (Stage-1)** and **Joint Group-Relative Policy Optimization (Stage-2)**, and served with **Shared-Prefix Fan-Out Serving** that encodes each video and prefills the shared prefix once before fanning out parallel rubric branches.

<p align="center">
  <img src="assets/teaser.png" alt="Serial vs Parallel Rubric Reasoning" width="95%">
</p>

## 🏠 Model Zoo

All checkpoints are hosted at [🤗 Lymann/VideoPRR](https://huggingface.co/Lymann/VideoPRR):

| Stage | Qwen2.5-VL-7B | Qwen3.5-9B |
|---|---|---|
| Base Model | [🤗 Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | [🤗 Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Stage-1 (`VideoPRR-SFT`) | [🤗 VideoPRR-7B-SFT](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-7B-SFT) | [🤗 VideoPRR-9B-SFT](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-9B-SFT) |
| Stage-2 (`VideoPRR-GRPO`) | [🤗 VideoPRR-7B-GRPO](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-7B-GRPO) | [🤗 VideoPRR-9B-GRPO](https://huggingface.co/Lymann/VideoPRR/tree/main/VideoPRR-9B-GRPO) |

To download a specific checkpoint subfolder (e.g., `VideoPRR-9B-GRPO`):

```bash
hf download Lymann/VideoPRR --include "VideoPRR-9B-GRPO/*" --local-dir ./checkpoints
```

## 🏆 Main Results

Comparison on in-domain **VideoScore-Bench-v2** and four out-of-domain benchmarks (**VideoGen-RewardBench**, **T2VQA-DB**, **MJ-Bench-Video**, **VideoPhy2**):

| Model | Backbone | ID Acc. | ID Relaxed | ID PLCC | OOD Avg. | VideoGen | T2VQA | MJ-Bench | VideoPhy2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VideoScore2 (Report) | Qwen2.5-VL-7B | 44.35 | 90.78 | 60.37 | 50.37 | 51.53 | 50.60 | 65.77 | 33.58 |
| **VideoPRR-SFT (7B)** | Qwen2.5-VL-7B | 43.47 | 89.60 | 58.34 | 53.46 | 56.45 | 57.52 | 68.53 | 31.35 |
| **VideoPRR-GRPO (7B)** | Qwen2.5-VL-7B | **49.93** | **92.93** | **66.81** | **54.49** | **59.64** | 54.23 | **69.40** | 34.67 |
| **VideoPRR-GRPO (9B)** | Qwen3.5-9B | **52.20** | **95.00** | **71.02** | **58.56** | **61.51** | **63.56** | **71.98** | **37.18** |

## 📂 Repository Structure

Training pipelines for **Qwen2.5-VL-7B** and **Qwen3.5-9B** are organized into two separate folders (`train_qwen25/` and `train_qwen35/`):

```text
VideoPRR/
├── assets/                                # Figures for documentation
├── videoprr/                              # Shared core protocols, reward utilities & base GRPO trainer
│   ├── prompts.py                         # Rubric definitions, branch prompt/response builders & parsers
│   ├── joint_utils.py                     # Graded joint reward, format reward & branch-normalized advantage
│   └── grpo_base.py                       # Base multimodal GRPO trainer
├── train_qwen25/                          # Qwen2.5-VL-7B training (Stage-1 SFT + Stage-2 Joint-GRPO)
│   ├── configs/                           # LLaMA-Factory YAML & DeepSpeed ZeRO-3 configs
│   ├── data/                              # Branch-SFT & Branch-GRPO data preparation scripts
│   ├── joint_branch_grpo_trainer.py
│   ├── train_joint_branch_grpo.py
│   ├── scripts/                           # run_sft_qwen25.sh & run_grpo_qwen25.sh
│   └── requirements.txt
├── train_qwen35/                          # Qwen3.5-9B training (Stage-1 FSDP2 SFT + Stage-2 ZeRO-2 GRPO)
│   ├── configs/                           # LLaMA-Factory YAML, FSDP2 & DeepSpeed ZeRO-2 configs
│   ├── branch_protocol.py                 # Qwen3.5 SFT chat template & matched video preprocessing
│   ├── materialize_full_checkpoint.py     # Merge frozen base vision weights into FSDP2 checkpoints
│   ├── qwen35_joint_branch_grpo_trainer.py
│   ├── train_qwen35_joint_branch_grpo.py
│   ├── scripts/                           # run_sft_qwen35.sh & run_grpo_qwen35.sh
│   └── requirements.txt
├── eval/                                  # Unified evaluation for Qwen2.5-VL & Qwen3.5 on VideoScore-Bench-v2
└── serving/                               # Shared-Prefix Fan-Out Serving (vLLM + HF KV Fork)
```

## ⛰️ Get Started

### Build Environment

We recommend creating separate conda environments for **Qwen2.5-VL-7B** and **Qwen3.5-9B** because they require different `transformers` and `trl` versions.

#### Option 1: Qwen2.5-VL-7B Environment (Python 3.10)

```bash
conda create -n videoprr-qwen25 python=3.10 -y
conda activate videoprr-qwen25
pip install -r train_qwen25/requirements.txt
# Install LLaMA-Factory for Stage-1 SFT
pip install llamafactory
```

#### Option 2: Qwen3.5-9B Environment (Python 3.11)

```bash
conda create -n videoprr-qwen35 python=3.11 -y
conda activate videoprr-qwen35
pip install -r train_qwen35/requirements.txt
# Install LLaMA-Factory with Qwen3.5 template support for Stage-1 FSDP2 SFT:
# git clone https://github.com/hiyouga/LLaMA-Factory.git && pip install -e LLaMA-Factory
# (Optional, recommended for Stage-2 GRPO) Fast GatedDeltaNet kernels:
# pip install fla-core==0.5.2 flash-linear-attention==0.5.2 causal-conv1d==1.7.0
```

### Prepare the VideoFeedback2 Dataset

Download the **VideoFeedback2** dataset (`data_27k_train_SFT.json`, `data_27k_train_RL.json`, `data_27k_test (VideoScoreBench-v2).json`, and video files) from [🤗 TIGER-Lab/VideoFeedback2](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2).

### Prepare Rubric-Isolated SFT and Joint-GRPO Data

Both Qwen2.5-VL-7B and Qwen3.5-9B share the exact same prepared SFT and GRPO datasets:

```bash
# 1️⃣ Prepare Rubric-Isolated Branch-SFT data (ShareGPT format + dataset_info.json)
python3 train_qwen25/data/prepare_branch_sft_data.py \
  --source /PATH/TO/VideoFeedback2/data_27k_train_SFT.json \
  --video-dir /PATH/TO/VideoFeedback2/videos_27k/all_videos \
  --output-dir ./data/branch_sft

# 2️⃣ Prepare 3-Branch Joint-GRPO manifest
python3 train_qwen25/data/prepare_branch_grpo_data.py \
  --source /PATH/TO/VideoFeedback2/data_27k_train_RL.json \
  --video-root /PATH/TO/VideoFeedback2/videos_27k/all_videos \
  --output ./data/branch_grpo/data_27k_train_RL_joint_branch.json
```

## 🔥 Training

You can train your own VideoPRR models using the scripts below. Remember to replace placeholder paths with the actual paths to your datasets and pretrained models.

### Qwen2.5-VL-7B (`train_qwen25/`)

#### Stage-1: Rubric-Isolated SFT

In Stage-1, we unpack each multi-rubric training video into three single-rubric instances and fine-tune the language model (with frozen vision tower and projector, DeepSpeed ZeRO-3, `lr=5e-5`, 2 epochs, 8 GPUs):

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen25-7b-sft \
NPROC_PER_NODE=8 \
bash train_qwen25/scripts/run_sft_qwen25.sh
```

#### Stage-2: Joint-GRPO

In Stage-2, we sample $G=8$ independent rollouts per rubric branch, couple them through the graded multi-rubric joint reward and branch-local format reward, and optimize the shared policy (`4×8` GPUs, DeepSpeed ZeRO-3, `lr=2e-6`, `beta=0.04`). Run on each node (`NODE_RANK=0,1,2,3`):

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

### Qwen3.5-9B (`train_qwen35/`)

**NOTE**: Under Transformers 5.x + DeepSpeed ZeRO-3, `zero.init()` drops Qwen3.5 language-model weights. Therefore, Stage-1 uses **Accelerate FSDP2** (`lr=1e-5`) and Stage-2 uses **DeepSpeed ZeRO-2** with non-overlapping BF16 gradient reductions. Because frozen vision weights are omitted from the FSDP2 trainable state dict, `run_sft_qwen35.sh` automatically runs `materialize_full_checkpoint.py` after Stage-1 to produce a standard `from_pretrained`-ready checkpoint.

#### Stage-1: Rubric-Isolated SFT (FSDP2)

```bash
BASE_MODEL=Qwen/Qwen3.5-9B \
LLAMAFACTORY_TRAIN_PY=/PATH/TO/LLaMA-Factory/src/train.py \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen35-9b-sft \
NPROC_PER_NODE=8 \
bash train_qwen35/scripts/run_sft_qwen35.sh
```

#### Stage-2: Joint-GRPO (DeepSpeed ZeRO-2)

Run on each node (`NODE_RANK=0,1,2,3`):

```bash
MODEL_PATH=./checkpoints/videoprr-qwen35-9b-sft \
DATA_PATH=./data/branch_grpo/data_27k_train_RL_joint_branch.json \
MEDIA_ROOT=/PATH/TO/VideoFeedback2/videos_27k/all_videos \
OUTPUT_DIR=./checkpoints/videoprr-qwen35-9b-grpo \
NNODES=4 NODE_RANK=0 NPROC_PER_NODE=8 \
MASTER_ADDR=<MASTER_IP> MASTER_PORT=29500 \
bash train_qwen35/scripts/run_grpo_qwen35.sh
```

## 📏 Evaluation

`eval/evaluate_videoscorebench.py` automatically detects `qwen2_5_vl` or `qwen3_5` from `config.json` and evaluates all three rubrics across sharded GPUs on **VideoScore-Bench-v2**:

```bash
NUM_GPUS=8 bash eval/run_eval.sh \
  /PATH/TO/YOUR/VIDEOPRR/MODEL \
  "/PATH/TO/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /PATH/TO/VideoFeedback2/videos_27k_test \
  ./outputs/eval_videoscorebench \
  42
```

## ⚡ Shared-Prefix Fan-Out Serving

To eliminate redundant visual encoding and multimodal prefill across branches (the shared video–prompt prefix averages 1,242 tokens, or 85.5% of each branch input), we provide **Shared-Prefix Fan-Out Serving** on vLLM (continuous batching with read-only paged KV prefix sharing) as well as HuggingFace-level visual-feature reuse and KV-fork primitives (`serving/hf_fanout/`).

<p align="center">
  <img src="assets/serving_schematic.png" alt="Shared-Prefix Fan-Out Serving Schematic" width="95%">
</p>

On a single NVIDIA H20 GPU, Shared-Prefix Fan-Out raises VideoPRR throughput at 16 in-flight videos from **1.711** to **2.915 videos/s** (**+70.4%**) and lowers p50 latency from **8.87 s** to **5.15 s** (cutting p50 latency by **4.0×** vs. serial VideoScore2 at matched ~2.2 videos/s throughput).

<p align="center">
  <img src="assets/serving_throughput.png" alt="Serving Throughput and Latency Comparison" width="60%">
</p>

```bash
CONCURRENCY=1,4,8,16,32 bash serving/run_serving_benchmark.sh \
  /PATH/TO/YOUR/VIDEOPRR/MODEL \
  "/PATH/TO/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /PATH/TO/VideoFeedback2/videos_27k_test \
  ./outputs/serving_fanout.json
```

## ✒️ Citation

If you find our work helpful for your research, please consider citing our work:

```bibtex
@article{li2026videoprr,
  title={Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models},
  author={Li, Yuan-Ming and Li, Xinyu and Tang, Yu-Ming and Wang, Zehan and Ping, Bowen and Huang, Wei-Jin and Lin, Kun-Yu and Zheng, Wei-Shi},
  journal={arXiv preprint arXiv:2612.12565},
  year={2026}
}
```

## 📜 License

- Our code and models are released under the **CC-BY-NC-SA 4.0** License for academic research purposes only. Commercial use is not permitted.
- Our models are built upon [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) under their respective licenses.

## 🙏 Acknowledgement

We sincerely acknowledge and appreciate the open-source contributions that form the foundation of our work: [VideoScore2](https://github.com/TIGER-AI-Lab/VideoScore), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [Video-R1](https://github.com/tulerfeng/Video-R1), [TRL](https://github.com/huggingface/trl), and [vLLM](https://github.com/vllm-project/vllm).
