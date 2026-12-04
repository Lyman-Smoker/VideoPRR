# VideoPRR: Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models

[English](README.md) | [中文](README_zh.md)

**Authors:** Yuan-Ming Li<sup>1</sup>, Xinyu Li<sup>1</sup>, Yu-Ming Tang<sup>2</sup>, Zehan Wang<sup>3</sup>, Bowen Ping<sup>4</sup>, Wei-Jin Huang<sup>1</sup>, Kun-Yu Lin<sup>5</sup>, Wei-Shi Zheng<sup>1</sup>

<sup>1</sup>Sun Yat-sen University &nbsp; <sup>2</sup>DeepCybo &nbsp; <sup>3</sup>Zhejiang University &nbsp; <sup>4</sup>Xi'an Jiaotong University &nbsp; <sup>5</sup>Nanyang Technological University

---

## Overview

Generative video reward models (VideoGRMs) typically reason about and score multiple evaluation rubrics (e.g., *visual quality*, *text-to-video alignment*, and *physical/common-sense consistency*) serially inside a single autoregressive chain-of-thought (CoT). We show that this serial design introduces inherent cross-rubric bias—permuting rubrics alters predictions, perturbing an earlier score shifts downstream judgments, and even training across all rubric orders fails to eliminate the dependence.

**VideoPRR** (**Parallel Rubric Reasoning**) addresses this by sharing perceptual evidence and model parameters across rubrics while isolating each rubric's generated reasoning trajectory:

$$p(\{y_r\}_{r \in \mathcal{R}} \mid x) = \prod_{r \in \mathcal{R}} p(y_r \mid x, r)$$

- **Stage 1 — Rubric-Isolated SFT:** Decomposes each multi-rubric annotated video into $K$ single-rubric training instances $\{(x, r, y_r^\star)\}_{r \in \mathcal{R}}$ trained on one shared multimodal model.
- **Stage 2 — Joint Group-Relative Policy Optimization (Joint-GRPO):** Samples $G$ independent rollouts per rubric branch, couples them solely through a graded multi-rubric joint reward plus branch-local format reward, and updates the shared policy with memory-bounded sequential three-branch backward passes.
- **Shared-Prefix Fan-Out Serving:** Encodes the video and prefills the shared video–prompt prefix once into read-only paged KV blocks (vLLM) or forked prefix KV states (HF), then fans out the $K$ rubric branches in parallel.

---

## Main Results

### In-Domain (`VideoScore-Bench-v2`) & Out-of-Domain Benchmarks

| Model | Backbone | ID Acc. (%) | ID Relaxed (%) | ID PLCC | OOD Avg. | VideoGen | T2VQA | MJ-Bench | VideoPhy2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VideoScore2 (Report) | Qwen2.5-VL-7B | 44.35 | 90.78 | 60.37 | 50.37 | 51.53 | 50.60 | 65.77 | 33.58 |
| **VideoPRR-SFT (7B)** | Qwen2.5-VL-7B | 43.47 | 89.60 | 58.34 | 53.46 | 56.45 | 57.52 | 68.53 | 31.35 |
| **VideoPRR-GRPO (7B)** | Qwen2.5-VL-7B | **49.93** | **92.93** | **66.81** | **54.49** | **59.64** | 54.23 | **69.40** | 34.67 |
| **VideoPRR-GRPO (9B)** | Qwen3.5-9B | **52.20** | **95.00** | **71.02** | **58.56** | **61.51** | **63.56** | **71.98** | **37.18** |

### Serving Efficiency (Single NVIDIA H20, vLLM)

- Shared-Prefix Fan-Out raises VideoPRR throughput at 16 in-flight videos from **1.711** to **2.915 videos/s** (**+70.4%**) and lowers p50 latency from **8.87 s** to **5.15 s**.
- At matched ~2.2 videos/s throughput, VideoPRR cuts p50 latency by **4.0×** compared to optimized serial VideoScore2 (**1.72 s** vs. **6.84 s**).

---

## Repository Structure

```text
VideoPRR/
├── README.md                              # English documentation
├── README_zh.md                           # Chinese documentation
├── videoprr/                              # Shared core protocols, reward utilities & base GRPO trainer
│   ├── prompts.py                         # Rubric definitions, branch prompt/response builders & parsers
│   ├── joint_utils.py                     # Graded joint reward, format reward & branch advantage computation
│   └── grpo_base.py                       # Base multimodal GRPO trainer
├── train_qwen25/                          # Qwen2.5-VL-7B training (SFT + Joint-GRPO)
│   ├── configs/
│   │   ├── sft_qwen25_branch.yaml         # LLaMA-Factory Branch-SFT config (lr=5e-5, ZeRO-3)
│   │   ├── ds_zero3_sft.json              # DeepSpeed ZeRO-3 config for SFT
│   │   └── ds_zero3_grpo.json             # DeepSpeed ZeRO-3 config for GRPO
│   ├── data/
│   │   ├── prepare_branch_sft_data.py     # Convert VideoFeedback2 SFT JSON into 3-rubric branch data
│   │   └── prepare_branch_grpo_data.py    # Convert VideoFeedback2 RL JSON into 3-branch GRPO manifest
│   ├── joint_branch_grpo_trainer.py       # Memory-bounded Joint-GRPO trainer for Qwen2.5-VL
│   ├── train_joint_branch_grpo.py         # Qwen2.5-VL Joint-GRPO entry point
│   ├── scripts/
│   │   ├── run_sft_qwen25.sh              # Launch Stage 1 SFT (8 GPUs)
│   │   └── run_grpo_qwen25.sh             # Launch Stage 2 Joint-GRPO (4x8 GPUs)
│   └── requirements.txt
├── train_qwen35/                          # Qwen3.5-9B training (FSDP2 SFT + ZeRO-2 Joint-GRPO)
│   ├── configs/
│   │   ├── sft_qwen35_branch.yaml         # LLaMA-Factory Branch-SFT config (qwen3_5_nothink, lr=1e-5)
│   │   ├── fsdp2_config.yaml              # Accelerate FSDP2 config
│   │   └── ds_zero2_grpo.json             # DeepSpeed ZeRO-2 config (non-overlapping BF16 reductions)
│   ├── branch_protocol.py                 # Qwen3.5 SFT chat template & matched video preprocessing
│   ├── materialize_full_checkpoint.py     # Merge frozen base vision weights into FSDP2 checkpoints
│   ├── qwen35_joint_branch_grpo_trainer.py# Joint-GRPO trainer backend for Qwen3.5
│   ├── train_qwen35_joint_branch_grpo.py  # Qwen3.5 Joint-GRPO entry point
│   ├── scripts/
│   │   ├── run_sft_qwen35.sh              # Launch Stage 1 FSDP2 SFT + checkpoint materialization
│   │   └── run_grpo_qwen35.sh             # Launch Stage 2 Joint-GRPO (4x8 GPUs)
│   └── requirements.txt
├── eval/                                  # Evaluation on VideoScore-Bench-v2 (Qwen2.5-VL & Qwen3.5)
│   ├── evaluate_videoscorebench.py
│   ├── summarize_eval.py
│   └── run_eval.sh
└── serving/                               # Shared-Prefix Fan-Out Serving (vLLM + HF KV Fork)
    ├── grouped_request.py                 # Parent-child grouped execution & cascaded cancellation
    ├── vllm_patches.py                    # vLLM runtime compatibility patches
    ├── native_vllm_runner.py              # Native vLLM batch runner
    ├── async_vllm_runner.py               # Continuous-batching vLLM Shared-Prefix Fan-Out runner
    ├── hf_fanout/                         # HF visual-feature reuse & shared-prefix KV fork modules
    └── run_serving_benchmark.sh
```

---

## Installation

We recommend separate environments for **Qwen2.5-VL-7B** and **Qwen3.5-9B** due to different `transformers` / `trl` versions.

### 1. Qwen2.5-VL-7B Environment (Python 3.10)

```bash
conda create -n videoprr-qwen25 python=3.10 -y
conda activate videoprr-qwen25
pip install -r train_qwen25/requirements.txt
# Install LLaMA-Factory for Stage 1 SFT:
pip install llamafactory
```

### 2. Qwen3.5-9B Environment (Python 3.11)

```bash
conda create -n videoprr-qwen35 python=3.11 -y
conda activate videoprr-qwen35
pip install -r train_qwen35/requirements.txt
# Clone and install LLaMA-Factory (with Qwen3.5 template support) for Stage 1 FSDP2 SFT:
# git clone https://github.com/hiyouga/LLaMA-Factory.git && pip install -e LLaMA-Factory
# Optional fast GatedDeltaNet kernels for Stage 2 GRPO:
# pip install fla-core==0.5.2 flash-linear-attention==0.5.2 causal-conv1d==1.7.0
```

---

## Data Preparation

Download the **VideoFeedback2** dataset (SFT split `data_27k_train_SFT.json`, RL split `data_27k_train_RL.json`, benchmark `data_27k_test (VideoScoreBench-v2).json`, and video files) from [VideoScore2](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2).

Both Qwen2.5-VL-7B and Qwen3.5-9B share the exact same prepared SFT and GRPO datasets:

```bash
# 1. Prepare Rubric-Isolated Branch-SFT data (ShareGPT format + dataset_info.json)
python3 train_qwen25/data/prepare_branch_sft_data.py \
  --source /path/to/VideoFeedback2/data_27k_train_SFT.json \
  --video-dir /path/to/VideoFeedback2/videos_27k/all_videos \
  --output-dir ./data/branch_sft

# 2. Prepare 3-Branch Joint-GRPO manifest
python3 train_qwen25/data/prepare_branch_grpo_data.py \
  --source /path/to/VideoFeedback2/data_27k_train_RL.json \
  --video-root /path/to/VideoFeedback2/videos_27k/all_videos \
  --output ./data/branch_grpo/data_27k_train_RL_joint_branch.json
```

---

## Training

### A. Qwen2.5-VL-7B (`train_qwen25/`)

**Stage 1 — Rubric-Isolated SFT (8 GPUs, DeepSpeed ZeRO-3, `lr=5e-5`, 2 epochs):**

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen25-7b-sft \
NPROC_PER_NODE=8 \
bash train_qwen25/scripts/run_sft_qwen25.sh
```

**Stage 2 — Joint-GRPO (4×8 GPUs, DeepSpeed ZeRO-3, `G=8`, `lr=2e-6`, `beta=0.04`):**

Run on each node (`NODE_RANK=0,1,2,3`):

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

### B. Qwen3.5-9B (`train_qwen35/`)

**Stage 1 — Rubric-Isolated SFT (8 GPUs, Accelerate FSDP2, `lr=1e-5`, 2 epochs):**

> Note: Since frozen vision weights are omitted from the FSDP2 trainable state dict, `run_sft_qwen35.sh` automatically runs `materialize_full_checkpoint.py` after training to merge the base vision weights into a standard `from_pretrained`-ready checkpoint.

```bash
BASE_MODEL=Qwen/Qwen3.5-9B \
LLAMAFACTORY_TRAIN_PY=/path/to/LLaMA-Factory/src/train.py \
DATA_DIR=./data/branch_sft \
OUTPUT_DIR=./checkpoints/videoprr-qwen35-9b-sft \
NPROC_PER_NODE=8 \
bash train_qwen35/scripts/run_sft_qwen35.sh
```

**Stage 2 — Joint-GRPO (4×8 GPUs, DeepSpeed ZeRO-2, `G=8`, `lr=2e-6`, `beta=0.04`):**

Run on each node (`NODE_RANK=0,1,2,3`):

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

## Evaluation

`eval/evaluate_videoscorebench.py` automatically detects `qwen2_5_vl` vs. `qwen3_5` from `config.json` and runs sharded evaluation on `VideoScore-Bench-v2`:

```bash
NUM_GPUS=8 bash eval/run_eval.sh \
  ./checkpoints/videoprr-qwen25-7b-grpo \
  "/path/to/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /path/to/VideoFeedback2/videos_27k_test \
  ./outputs/eval_qwen25_grpo \
  42
```

---

## Shared-Prefix Fan-Out Serving

Benchmark continuous-batching Shared-Prefix Fan-Out Serving on vLLM (requires `vllm`):

```bash
CONCURRENCY=1,4,8,16,32 bash serving/run_serving_benchmark.sh \
  ./checkpoints/videoprr-qwen25-7b-grpo \
  "/path/to/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json" \
  /path/to/VideoFeedback2/videos_27k_test \
  ./outputs/serving_fanout.json
```

HuggingFace-level visual feature reuse and shared-prefix KV fork primitives are provided under `serving/hf_fanout/`.

---

## Citation

If you find this work helpful, please consider citing:

```bibtex
@article{li2026videoprr,
  title={Revisiting the Necessity of Serial Rubric Evaluation for Generative Video Reward Models},
  author={Li, Yuan-Ming and Li, Xinyu and Tang, Yu-Ming and Wang, Zehan and Ping, Bowen and Huang, Wei-Jin and Lin, Kun-Yu and Zheng, Wei-Shi},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements

This codebase builds upon [VideoScore2](https://github.com/TIGER-AI-Lab/VideoScore), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [Video-R1](https://github.com/tulerfeng/Video-R1), [TRL](https://github.com/huggingface/trl), and [vLLM](https://github.com/vllm-project/vllm). We thank the authors for open-sourcing their work.
