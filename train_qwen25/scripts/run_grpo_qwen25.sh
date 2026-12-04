#!/usr/bin/env bash
# Stage 2: Joint-GRPO RL for VideoPRR (Qwen2.5-VL-7B)
# Paper setting: 4 nodes x 8 GPUs (logical video batch size = 32), G = 8 rollouts/rubric.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/checkpoints/videoprr-qwen25-7b-sft}"
DATA_PATH="${DATA_PATH:-${ROOT_DIR}/data/branch_grpo/data_27k_train_RL_joint_branch.json}"
MEDIA_ROOT="${MEDIA_ROOT:-${ROOT_DIR}/data/videos}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/checkpoints/videoprr-qwen25-7b-grpo}"
DS_CONFIG="${DS_CONFIG:-${ROOT_DIR}/train_qwen25/configs/ds_zero3_grpo.json}"

NNODES="${NNODES:-4}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export FORCE_QWENVL_VIDEO_READER=torchvision
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXTRA_ARGS=()
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
  EXTRA_ARGS+=(--resume_from_checkpoint "${RESUME_CHECKPOINT}")
fi

torchrun \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${ROOT_DIR}/train_qwen25/train_joint_branch_grpo.py" \
  --output_dir "${OUTPUT_DIR}" \
  --model_name_or_path "${MODEL_PATH}" \
  --dataset_name "${DATA_PATH}" \
  --media_root "${MEDIA_ROOT}" \
  --deepspeed "${DS_CONFIG}" \
  --max_prompt_length 8192 \
  --max_completion_length "${MAX_COMPLETION_LENGTH:-640}" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 2e-6 \
  --lr_scheduler_type cosine \
  --weight_decay 0.01 \
  --bf16 \
  --gradient_checkpointing true \
  --temporal false \
  --len_control false \
  --attn_implementation sdpa \
  --max_pixels 151200 \
  --max_frames 4 \
  --video_fps 2.0 \
  --num_train_epochs 1 \
  --seed 42 \
  --data_seed 42 \
  --run_name "videoprr_qwen25_7b_grpo" \
  --report_to none \
  --logging_steps 1 \
  --save_strategy steps \
  --save_steps 100 \
  --save_total_limit 2 \
  --save_only_model false \
  --beta 0.04 \
  --max_grad_norm 5 \
  --num_generations "${NUM_GENERATIONS:-8}" \
  --format_reward_weight "${FORMAT_REWARD_WEIGHT:-0.1}" \
  --advantage_mode "${ADVANTAGE_MODE:-shared}" \
  --temperature 1.0 \
  "${EXTRA_ARGS[@]}"
