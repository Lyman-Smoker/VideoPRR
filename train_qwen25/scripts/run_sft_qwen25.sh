#!/usr/bin/env bash
# Stage 1: Rubric-Isolated SFT for VideoPRR (Qwen2.5-VL-7B-Instruct)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data/branch_sft}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/checkpoints/videoprr-qwen25-7b-sft}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
CONFIG="${CONFIG:-${ROOT_DIR}/train_qwen25/configs/sft_qwen25_branch.yaml}"
DS_CONFIG="${DS_CONFIG:-${ROOT_DIR}/train_qwen25/configs/ds_zero3_sft.json}"

export FORCE_TORCHRUN=1
export NPROC_PER_NODE="${NPROC_PER_NODE}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUTPUT_DIR}"

LATEST_CKPT="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -n 1 || true)"
RESUME_ARGS=()
if [[ -n "${LATEST_CKPT}" ]]; then
  echo "Resuming from ${LATEST_CKPT}"
  RESUME_ARGS+=(resume_from_checkpoint="${LATEST_CKPT}" overwrite_output_dir=false)
else
  RESUME_ARGS+=(overwrite_output_dir=true)
fi

llamafactory-cli train "${CONFIG}" \
  model_name_or_path="${MODEL_PATH}" \
  dataset_dir="${DATA_DIR}" \
  media_dir="${DATA_DIR}" \
  deepspeed="${DS_CONFIG}" \
  output_dir="${OUTPUT_DIR}" \
  "${RESUME_ARGS[@]}"
