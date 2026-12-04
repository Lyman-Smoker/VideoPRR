#!/usr/bin/env python3
"""Fair native-vLLM benchmark for Serial and Branch video scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.evaluate_videoscorebench import parse_score  # noqa: E402
from serving.vllm_patches import apply_runtime_patches  # noqa: E402
from videoprr.prompts import (  # noqa: E402
    CANONICAL_ORDER,
    OFFICIAL_TEMPLATE,
    branch_prompt_from_generation_prompt,
    parse_hard_scores,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=("serial", "branch"), required=True)
    parser.add_argument("--prefix-cache", choices=("on", "off"), required=True)
    parser.add_argument("--shared-mm-uuid", choices=("on", "off"), default="on")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", default="1,4,8,16,32,64")
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--max-pixels", type=int, default=691200)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--detailed-metrics", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.batch_sizes = [
        int(value) for value in args.batch_sizes.split(",") if value.strip()
    ]
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    return args


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=repr) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def build_prompt(processor, text: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": text},
            ],
        }
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def load_inputs(data: list[dict[str, Any]], args, processor):
    import cv2
    import numpy as np
    from qwen_vl_utils.vision_process import smart_nframes
    from vllm.assets.video import video_to_ndarrays

    records = []
    for item in data:
        path = str(args.video_root / f"{item['video_name']}.mp4")
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
        nframes = smart_nframes(
            {"fps": 2.0, "max_frames": args.num_frames},
            total_frames=total_frames,
            video_fps=raw_fps,
        )
        frames = video_to_ndarrays(path, num_frames=nframes)
        frame_indices = np.linspace(
            0,
            max(0, total_frames - 1),
            nframes,
            dtype=int,
        ).tolist()
        metadata = {
            "total_num_frames": total_frames,
            "fps": raw_fps,
            "duration": total_frames / raw_fps,
            "height": int(frames.shape[-3]),
            "width": int(frames.shape[-2]),
            "video_backend": "vllm.assets.video",
            "frames_indices": frame_indices,
        }
        if args.config == "serial":
            text = OFFICIAL_TEMPLATE.substitute(t2v_prompt=item["prompt"])
            prompts = [(None, build_prompt(processor, text))]
        else:
            prompts = [
                (
                    dimension,
                    build_prompt(
                        processor,
                        branch_prompt_from_generation_prompt(
                            item["prompt"],
                            dimension,
                            include_video_placeholder=False,
                        ),
                    ),
                )
                for dimension in CANONICAL_ORDER
            ]
        records.append(
            {
                "item": item,
                "frames": frames,
                "video_metadata": metadata,
                "prompts": prompts,
            }
        )
    return tuple(records)


def engine_inputs(batch, args, cache_salt: str):
    prompts, keys = [], []
    for entry in batch:
        sample_id = str(entry["item"]["video_name"])
        for dimension, prompt in entry["prompts"]:
            uuid_suffix = (
                sample_id
                if args.shared_mm_uuid == "on"
                else f"{sample_id}-{dimension or 'serial'}"
            )
            salt_suffix = sample_id
            if args.config == "branch" and args.prefix_cache == "off":
                salt_suffix = f"{sample_id}-{dimension}"
            prompts.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": {
                        "video": (entry["frames"], entry["video_metadata"])
                    },
                    "multi_modal_uuids": {"video": [f"vs2-{uuid_suffix}"]},
                    "cache_salt": f"{cache_salt}:{salt_suffix}",
                }
            )
            keys.append((sample_id, dimension))
    return prompts, keys


def parsed_outputs(outputs, keys, args):
    records = []
    for output, (sample_id, dimension) in zip(outputs, keys):
        candidate = output.outputs[0]
        text = candidate.text
        if args.config == "serial":
            hard, _ = parse_hard_scores(text)
        else:
            hard = {dimension: parse_score(text, dimension)}
        records.append(
            {
                "sample_id": sample_id,
                "dimension": dimension,
                "hard_scores": hard,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "output_text": text,
                "output_tokens": len(candidate.token_ids),
                "finish_reason": candidate.finish_reason,
            }
        )
    return records


def metric_snapshot(llm) -> list[dict[str, Any]]:
    result = []
    try:
        metrics = llm.get_metrics()
    except Exception as exc:  # noqa: BLE001
        return [{"error": repr(exc)}]
    for metric in metrics:
        if hasattr(metric, "model_dump"):
            value = metric.model_dump()
        elif hasattr(metric, "_asdict"):
            value = metric._asdict()
        elif hasattr(metric, "__dict__"):
            value = vars(metric)
        else:
            value = {"repr": repr(metric)}
        result.append(value)
    return result


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams, __version__ as vllm_version

    patch_report = apply_runtime_patches()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    all_data = json.loads(args.input.read_text(encoding="utf-8"))[: args.sample_count]
    data = [
        item
        for index, item in enumerate(all_data)
        if index % args.num_shards == args.shard_index
    ]
    decode_started = time.perf_counter()
    prepared = load_inputs(data, args, processor)
    video_decode_seconds = time.perf_counter() - decode_started

    llm = LLM(
        model=str(args.model),
        trust_remote_code=True,
        dtype="bfloat16",
        seed=42,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=8192,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        limit_mm_per_prompt={"video": 1},
        enable_prefix_caching=args.prefix_cache == "on",
        enable_chunked_prefill=True,
        mm_processor_cache_gb=4,
        mm_processor_cache_type="lru",
        mm_processor_kwargs={
            "max_pixels": args.max_pixels,
            "cap_pixels_per_frame": True,
        },
        kv_cache_metrics=True,
        kv_cache_metrics_sample=1.0,
        enable_mm_processor_stats=True,
        disable_log_stats=False,
        enable_logging_iteration_details=args.detailed_metrics,
        performance_mode="throughput",
        enforce_eager=args.enforce_eager,
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=42,
    )
    results = []
    for batch_size in args.batch_sizes:
        block: dict[str, Any] = {
            "batch_size_videos": batch_size,
            "repeats": [],
        }
        if batch_size > len(prepared):
            block.update(status="skipped", reason="batch size exceeds sample count")
            results.append(block)
            continue
        try:
            warm_prompts, _ = engine_inputs(
                prepared[:batch_size],
                args,
                f"warmup-bs{batch_size}",
            )
            llm.generate(warm_prompts, sampling, use_tqdm=False)
            for repeat in range(args.repeats):
                records = []
                latencies = []
                output_tokens = 0
                video_count = 0
                request_count = 0
                metrics_before = metric_snapshot(llm)
                wall_started = time.perf_counter()
                for start in range(0, len(prepared), batch_size):
                    batch = prepared[start : start + batch_size]
                    if len(batch) != batch_size:
                        continue
                    prompts, keys = engine_inputs(
                        batch,
                        args,
                        f"bs{batch_size}-repeat{repeat}-start{start}",
                    )
                    call_started = time.perf_counter()
                    outputs = llm.generate(prompts, sampling, use_tqdm=False)
                    latencies.append(time.perf_counter() - call_started)
                    parsed = parsed_outputs(outputs, keys, args)
                    records.extend(parsed)
                    video_count += len(batch)
                    request_count += len(prompts)
                    output_tokens += sum(row["output_tokens"] for row in parsed)
                wall_seconds = time.perf_counter() - wall_started
                metrics_after = metric_snapshot(llm)
                block["repeats"].append(
                    {
                        "repeat": repeat,
                        "video_count": video_count,
                        "request_count": request_count,
                        "wall_seconds": wall_seconds,
                        "videos_per_second": video_count / wall_seconds,
                        "requests_per_second": request_count / wall_seconds,
                        "gpu_seconds_per_video": wall_seconds / video_count,
                        "batch_call_latency_seconds": {
                            "p50": percentile(latencies, 0.5),
                            "p95": percentile(latencies, 0.95),
                        },
                        "mean_output_tokens_per_video": output_tokens / video_count,
                        "parser_success_count": sum(
                            all(value is not None for value in row["hard_scores"].values())
                            for row in records
                        ),
                        "records": records if repeat == 0 else None,
                        "metrics_before": metrics_before,
                        "metrics_after": metrics_after,
                    }
                )
            block["status"] = "success"
        except Exception as exc:  # noqa: BLE001
            block.update(
                status="failed",
                error=repr(exc),
                traceback=traceback.format_exc(),
            )
        results.append(block)
        write_json(
            args.output,
            {
                "schema_version": 1,
                "engine": {
                    "name": "vllm",
                    "version": vllm_version,
                    "patches": patch_report.to_dict(),
                    "prefix_cache": args.prefix_cache,
                    "shared_mm_uuid": args.shared_mm_uuid,
                    "chunked_prefill": True,
                },
                "config": args.config,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "video_decode_seconds": video_decode_seconds,
                "results": results,
            },
        )


if __name__ == "__main__":
    main()
