#!/usr/bin/env bash
# Evaluate VideoPRR (Qwen2.5-VL-7B or Qwen3.5-9B) on VideoScore-Bench-v2 across GPUs.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${1:?Usage: $0 <MODEL_PATH> [INPUT_JSON] [VIDEO_ROOT] [OUTPUT_DIR] [SEED]}"
INPUT_JSON="${2:-${ROOT_DIR}/data/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json}"
VIDEO_ROOT="${3:-${ROOT_DIR}/data/VideoFeedback2/videos_27k_test}"
OUTPUT_DIR="${4:-${ROOT_DIR}/outputs/eval_videoscorebench}"
SEED="${5:-42}"
NUM_GPUS="${NUM_GPUS:-8}"

export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export FORCE_QWENVL_VIDEO_READER=torchvision
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUTPUT_DIR}"

declare -a pids=()
for ((gpu = 0; gpu < NUM_GPUS; gpu++)); do
  CUDA_VISIBLE_DEVICES="${gpu}" python3 "${ROOT_DIR}/eval/evaluate_videoscorebench.py" \
    --model "${MODEL_PATH}" \
    --input "${INPUT_JSON}" \
    --video-root "${VIDEO_ROOT}" \
    --num-shards "${NUM_GPUS}" \
    --shard-index "${gpu}" \
    --seed "${SEED}" \
    --output "${OUTPUT_DIR}/shard_${gpu}.jsonl" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "${pid}" || failed=1
done
[[ "${failed}" -eq 0 ]] || exit 1

python3 "${ROOT_DIR}/eval/summarize_eval.py" \
  --input-dir "${OUTPUT_DIR}" \
  --output "${OUTPUT_DIR}/summary.json"
