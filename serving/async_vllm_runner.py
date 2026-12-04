#!/usr/bin/env python3
"""Continuous-batching benchmark with grouped Branch requests and fair Serial."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.evaluate_videoscorebench import parse_score  # noqa: E402
from serving.grouped_request import (  # noqa: E402
    ChildSpec,
    RequestState,
    run_group,
)
from serving.native_vllm_runner import (  # noqa: E402
    load_inputs,
    percentile,
)
from serving.vllm_patches import apply_runtime_patches  # noqa: E402
from videoprr.prompts import parse_hard_scores  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=("serial", "branch"), required=True)
    parser.add_argument("--prefix-cache", choices=("on", "off"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", default="1,4,8,16,32,64")
    parser.add_argument("--workload", choices=("closed", "open"), default="closed")
    parser.add_argument("--arrival-rates", default="2,3,4")
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--max-pixels", type=int, default=691200)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--cancel-rate", type=float, default=0.0)
    parser.add_argument("--cancel-after-seconds", type=float, default=0.2)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.concurrency = [
        int(value) for value in args.concurrency.split(",") if value.strip()
    ]
    args.arrival_rates = [
        float(value) for value in args.arrival_rates.split(",") if value.strip()
    ]
    args.batch_sizes = []
    if not 0 <= args.cancel_rate <= 1:
        parser.error("cancel-rate must be in [0, 1]")
    return args


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=repr) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def group_children(entry, args, run_salt: str) -> list[ChildSpec]:
    sample_id = str(entry["item"]["video_name"])
    children = []
    for dimension, prompt in entry["prompts"]:
        salt = sample_id
        if args.config == "branch" and args.prefix_cache == "off":
            salt = f"{sample_id}-{dimension}"
        text_prompt = {
            "prompt": prompt,
            "multi_modal_data": {
                "video": (entry["frames"], entry["video_metadata"])
            },
            "multi_modal_uuids": {
                "video": [f"vs2-{run_salt}-{sample_id}"]
            },
            "cache_salt": f"{run_salt}:{salt}",
        }
        children.append(ChildSpec(dimension or "serial", text_prompt))
    return children


def parse_group(result, args) -> dict[str, Any]:
    hard_scores = {}
    output_tokens = 0
    records = []
    for name, child in result.children.items():
        if child.output is None:
            continue
        candidate = child.output.outputs[0]
        output_tokens += len(candidate.token_ids)
        if args.config == "serial":
            parsed, _ = parse_hard_scores(candidate.text)
            hard_scores.update(parsed)
        else:
            hard_scores[name] = parse_score(candidate.text, name)
        records.append(
            {
                "dimension": None if name == "serial" else name,
                "text": candidate.text,
                "output_tokens": len(candidate.token_ids),
                "finish_reason": candidate.finish_reason,
                "score_ready_seconds": (
                    child.finished_at - result.started_at
                    if child.finished_at is not None
                    else None
                ),
            }
        )
    return {
        "state": result.state.value,
        "elapsed_seconds": result.elapsed_seconds,
        "hard_scores": hard_scores,
        "output_tokens": output_tokens,
        "records": records,
        "cancel_reason": result.cancel_reason,
    }


def prometheus_snapshot() -> list[dict[str, Any]]:
    from prometheus_client import REGISTRY

    keep = (
        "vllm:kv_cache_usage_perc",
        "vllm:prefix_cache_queries",
        "vllm:prefix_cache_hits",
        "vllm:mm_cache_queries",
        "vllm:mm_cache_hits",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:request_success",
        "vllm:num_preemptions",
    )
    values = []
    for family in REGISTRY.collect():
        for sample in family.samples:
            if sample.name not in keep:
                continue
            values.append(
                {
                    "name": sample.name,
                    "labels": dict(sample.labels),
                    "value": float(sample.value),
                }
            )
    return values


async def run_closed_loop(engine, prepared, sampling, args, concurrency: int, repeat: int):
    queue: asyncio.Queue[tuple[int, Any]] = asyncio.Queue()
    for index, entry in enumerate(prepared):
        queue.put_nowait((index, entry))
    results: list[dict[str, Any]] = []
    randomizer = random.Random(42 + repeat * 1009 + concurrency)
    cancel_flags = {
        index: randomizer.random() < args.cancel_rate
        for index in range(len(prepared))
    }
    started = time.perf_counter()

    async def worker(worker_index: int):
        while True:
            try:
                index, entry = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            run_salt = f"c{concurrency}-r{repeat}-i{index}"
            result = await run_group(
                engine,
                group_children(entry, args, run_salt),
                sampling,
                group_id=f"{run_salt}-w{worker_index}",
                timeout_seconds=args.timeout_seconds,
                cancel_after_seconds=(
                    args.cancel_after_seconds if cancel_flags[index] else None
                ),
            )
            parsed = parse_group(result, args)
            parsed.update(
                sample_id=entry["item"]["video_name"],
                sample_index=index,
            )
            results.append(parsed)
            queue.task_done()

    await asyncio.gather(
        *(worker(worker_index) for worker_index in range(concurrency))
    )
    wall_seconds = time.perf_counter() - started
    return summarize_results(results, wall_seconds, repeat)


def summarize_results(
    results: list[dict[str, Any]],
    wall_seconds: float,
    repeat: int,
) -> dict[str, Any]:
    completed = [
        row for row in results if row["state"] == RequestState.COMPLETED.value
    ]
    cancelled = [
        row for row in results if row["state"] == RequestState.CANCELLED.value
    ]
    failed = [
        row for row in results if row["state"] == RequestState.FAILED.value
    ]
    latencies = [row["elapsed_seconds"] for row in completed]
    first_score = [
        min(
            record["score_ready_seconds"]
            for record in row["records"]
            if record["score_ready_seconds"] is not None
        )
        for row in completed
    ]
    return {
        "repeat": repeat,
        "submitted_videos": len(results),
        "completed_videos": len(completed),
        "cancelled_videos": len(cancelled),
        "failed_videos": len(failed),
        "wall_seconds": wall_seconds,
        "videos_per_second": len(completed) / wall_seconds,
        "submitted_videos_per_second": len(results) / wall_seconds,
        "gpu_seconds_per_completed_video": (
            wall_seconds / len(completed) if completed else None
        ),
        "latency_seconds": {
            "p50": percentile(latencies, 0.5),
            "p95": percentile(latencies, 0.95),
        },
        "first_score_ready_seconds": {
            "p50": percentile(first_score, 0.5),
            "p95": percentile(first_score, 0.95),
        },
        "parser_success_count": sum(
            len(row["hard_scores"]) == 3
            and all(value is not None for value in row["hard_scores"].values())
            for row in completed
        ),
        "records": results if repeat == 0 else None,
        "metrics_after": prometheus_snapshot(),
    }


async def run_open_loop(
    engine,
    prepared,
    sampling,
    args,
    arrival_rate: float,
    repeat: int,
):
    randomizer = random.Random(42 + repeat * 1009)
    cancel_flags = {
        index: randomizer.random() < args.cancel_rate
        for index in range(len(prepared))
    }
    inter_arrivals = [
        randomizer.expovariate(arrival_rate)
        for _ in range(max(0, len(prepared) - 1))
    ]
    started = time.perf_counter()

    async def submit(index: int, entry, delay: float):
        target = started + delay
        await asyncio.sleep(max(0.0, target - time.perf_counter()))
        run_salt = f"open{arrival_rate:g}-r{repeat}-i{index}"
        result = await run_group(
            engine,
            group_children(entry, args, run_salt),
            sampling,
            group_id=run_salt,
            timeout_seconds=args.timeout_seconds,
            cancel_after_seconds=(
                args.cancel_after_seconds if cancel_flags[index] else None
            ),
        )
        parsed = parse_group(result, args)
        parsed.update(
            sample_id=entry["item"]["video_name"],
            sample_index=index,
            scheduled_arrival_seconds=delay,
        )
        return parsed

    delays, cumulative = [0.0], 0.0
    for interval in inter_arrivals:
        cumulative += interval
        delays.append(cumulative)
    results = await asyncio.gather(
        *(
            submit(index, entry, delays[index])
            for index, entry in enumerate(prepared)
        )
    )
    wall_seconds = time.perf_counter() - started
    value = summarize_results(list(results), wall_seconds, repeat)
    value["arrival_rate_videos_per_second"] = arrival_rate
    value["offered_duration_seconds"] = delays[-1] if delays else 0.0
    return value


async def async_main(args) -> None:
    from transformers import AutoProcessor
    from vllm import SamplingParams, __version__ as vllm_version
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    patch_report = apply_runtime_patches()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    data = json.loads(args.input.read_text(encoding="utf-8"))[: args.sample_count]
    prepared = load_inputs(data, args, processor)
    engine_args = AsyncEngineArgs(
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
        performance_mode="throughput",
        enforce_eager=args.enforce_eager,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=42,
    )
    results = []
    try:
        workload_points = (
            args.concurrency if args.workload == "closed" else args.arrival_rates
        )
        for point in workload_points:
            block = {
                (
                    "concurrency_videos"
                    if args.workload == "closed"
                    else "arrival_rate_videos_per_second"
                ): point,
                "repeats": [],
            }
            for repeat in range(args.repeats):
                block["repeats"].append(
                    (
                        await run_closed_loop(
                            engine,
                            prepared,
                            sampling,
                            args,
                            int(point),
                            repeat,
                        )
                        if args.workload == "closed"
                        else await run_open_loop(
                            engine,
                            prepared,
                            sampling,
                            args,
                            float(point),
                            repeat,
                        )
                    )
                )
            block["status"] = "success"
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
                        "continuous_batching": True,
                    },
                    "config": args.config,
                    "workload": args.workload,
                    "cancel_rate": args.cancel_rate,
                    "results": results,
                },
            )
    finally:
        engine.shutdown()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(args.output)
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
