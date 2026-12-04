#!/usr/bin/env bash
# Stage 1: Rubric-Isolated SFT for VideoPRR (Qwen3.5-9B, Accelerate FSDP2)
# Automatically merges frozen base vision weights into the saved FSDP2 checkpoint.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data/branch_sft}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/checkpoints/videoprr-qwen35-9b-sft}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
LLAMAFACTORY_TRAIN_PY="${LLAMAFACTORY_TRAIN_PY:?Set LLAMAFACTORY_TRAIN_PY to path/to/LLaMA-Factory/src/train.py}"
CONFIG="${CONFIG:-${ROOT_DIR}/train_qwen35/configs/sft_qwen35_branch.yaml}"
FSDP2_CONFIG="${FSDP2_CONFIG:-${ROOT_DIR}/train_qwen35/configs/fsdp2_config.yaml}"

export TOKENIZERS_PARALLELISM=false
export ACCELERATE_LOG_LEVEL=info

mkdir -p "${OUTPUT_DIR}"

LATEST_CKPT="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -n 1 || true)"
RESUME_ARGS=()
if [[ -n "${LATEST_CKPT}" ]]; then
  echo "Resuming from ${LATEST_CKPT}"
  RESUME_ARGS+=(resume_from_checkpoint="${LATEST_CKPT}" overwrite_output_dir=false)
else
  RESUME_ARGS+=(overwrite_output_dir=true)
fi

accelerate launch \
  --config_file "${FSDP2_CONFIG}" \
  --num_processes "${NPROC_PER_NODE}" \
  "${LLAMAFACTORY_TRAIN_PY}" \
  "${CONFIG}" \
  model_name_or_path="${BASE_MODEL}" \
  dataset_dir="${DATA_DIR}" \
  media_dir="${DATA_DIR}" \
  output_dir="${OUTPUT_DIR}" \
  "${RESUME_ARGS[@]}"

python3 "${ROOT_DIR}/train_qwen35/materialize_full_checkpoint.py" \
  --checkpoint "${OUTPUT_DIR}" \
  --base-model "${BASE_MODEL}"
