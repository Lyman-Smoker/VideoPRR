#!/usr/bin/env bash
# Benchmark Shared-Prefix Fan-Out Serving for VideoPRR on vLLM.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${1:?Usage: $0 <MODEL_PATH> [INPUT_JSON] [VIDEO_ROOT] [OUTPUT_JSON]}"
INPUT_JSON="${2:-${ROOT_DIR}/data/VideoFeedback2/data_27k_test (VideoScoreBench-v2).json}"
VIDEO_ROOT="${3:-${ROOT_DIR}/data/VideoFeedback2/videos_27k_test}"
OUTPUT_JSON="${4:-${ROOT_DIR}/outputs/serving_fanout_benchmark.json}"

export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false

python3 "${ROOT_DIR}/serving/async_vllm_runner.py" \
  --config branch \
  --prefix-cache on \
  --model "${MODEL_PATH}" \
  --input "${INPUT_JSON}" \
  --video-root "${VIDEO_ROOT}" \
  --concurrency "${CONCURRENCY:-1,4,8,16,32}" \
  --sample-count "${SAMPLE_COUNT:-64}" \
  --repeats "${REPEATS:-3}" \
  --output "${OUTPUT_JSON}"
