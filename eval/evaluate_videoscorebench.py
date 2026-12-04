#!/usr/bin/env python3
"""Evaluate a dimension-local Branch-SFT checkpoint on VideoScoreBench-v2."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train_qwen35 import branch_protocol as qwen35_protocol  # noqa: E402
from videoprr.prompts import (  # noqa: E402
    CANONICAL_ORDER,
    DIMENSIONS,
    branch_prompt_from_generation_prompt,
)


DATA_ROOT = Path(os.environ.get("VIDEOSCORE2_DATA_ROOT", "./data/VideoFeedback2"))
GROUND_TRUTH_KEYS = {"visual": "visual_score", "alignment": "t2v_score", "physics": "phy_score"}
ANSWER_LABEL_PATTERNS = {
    "visual": r"visual quality",
    "alignment": r"text-to-video alignment",
    "physics": r"(?:physical/common-sense consistency|physical consistency)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=DATA_ROOT / "data_27k_test (VideoScoreBench-v2).json")
    parser.add_argument("--video-root", type=Path, default=DATA_ROOT / "videos_27k_test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-pixels", type=int, default=691200)
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-generation-attempts", type=int, default=5)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--dimension", choices=CANONICAL_ORDER)
    parser.add_argument(
        "--explicit-thinking-target",
        action="store_true",
        help="Obsolete; rejected for Qwen3.5, whose SFT template never prefills <think></think>.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_completed(path: Path) -> set[tuple[str, str, int]]:
    completed = set()
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    if record.get("status") == "success":
                        completed.add((record["sample_id"], record["dimension"], record["inference_seed"]))
    return completed


def append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_model(path: Path, attention: str):
    import torch
    from transformers import AutoProcessor

    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    model_type = config.get("model_type")
    if model_type == "qwen3_5":
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            path,
            dtype=torch.bfloat16,
            attn_implementation=attention,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
    elif model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attention,
            local_files_only=True,
        )
    else:
        raise ValueError(f"Unsupported Branch evaluator model_type={model_type!r}")
    model = model.eval().to("cuda")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    return model, processor, processor.tokenizer


def score_probabilities(tokenizer, logits) -> dict[str, float]:
    import torch

    labels, ids = [], []
    for score in range(1, 6):
        encoded = tokenizer.encode(str(score), add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Score {score} is not a single token: {encoded}")
        labels.append(str(score))
        ids.append(encoded[0])
    values = torch.softmax(logits[ids].float(), dim=-1).detach().cpu().tolist()
    return dict(zip(labels, map(float, values)))


def score_match(output_text: str, dimension: str) -> tuple[re.Match[str], int] | None:
    answer = output_text.rsplit("</think>", 1)[-1]
    answer_offset = len(output_text) - len(answer)
    label = ANSWER_LABEL_PATTERNS[dimension]
    patterns = (
        rf"(?im)^\s*(?:\(\d+\)\s*)?{label}\s*:\s*([1-5])",
        (
            r"(?i)(?:assigned|final|overall)?\s*(?:score|level)"
            r"(?:\s+for\s+[^:.\n]{1,80})?\s*(?:is|of|:)\s*([1-5])\b"
        ),
    )
    for pattern in patterns:
        matches = list(re.finditer(pattern, answer))
        if matches:
            return matches[-1], answer_offset
    return None


def parse_score(output_text: str, dimension: str) -> int | None:
    matched = score_match(output_text, dimension)
    return int(matched[0].group(1)) if matched else None


def score_token_index(tokenizer, generated_ids: list[int], dimension: str) -> int:
    text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    matched = score_match(text, dimension)
    if matched is None:
        return -1
    match, answer_offset = matched
    score_end = answer_offset + match.end(1)
    for index in range(len(generated_ids)):
        decoded = tokenizer.decode(
            generated_ids[: index + 1], skip_special_tokens=False
        )
        if len(decoded) >= score_end:
            return index
    return -1


def generate_one(model, processor, tokenizer, video_path: str, prompt: str, dimension: str, args, seed: int):
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    qwen35 = model.config.model_type == "qwen3_5"
    generation_kwargs = {}
    if qwen35:
        if getattr(args, "explicit_thinking_target", False):
            raise ValueError(
                "--explicit-thinking-target is obsolete for Qwen3.5: the SFT template never "
                "prefills <think></think>"
            )
        inputs = qwen35_protocol.eval_inputs(
            processor,
            video_path,
            prompt,
            fps=args.fps,
            max_frames=args.max_frames,
            max_pixels=args.max_pixels,
        ).to("cuda")
        generation_kwargs = qwen35_protocol.eval_generation_kwargs(tokenizer)
    else:
        from qwen_vl_utils import process_vision_info

        content = {
            "type": "video",
            "video": video_path,
            "fps": args.fps,
            "max_pixels": args.max_pixels,
            "max_frames": args.max_frames,
        }
        messages = [{"role": "user", "content": [content, {"type": "text", "text": prompt}]}]
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[rendered],
            images=image_inputs,
            videos=video_inputs,
            fps=args.fps,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True,
            do_sample=True,
            temperature=args.temperature,
            **generation_kwargs,
        )
    elapsed = time.perf_counter() - started
    input_length = inputs.input_ids.shape[1]
    output_ids = generated.sequences[0, input_length:].tolist()
    output_text = processor.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    hard = parse_score(output_text, dimension)
    token_index = score_token_index(tokenizer, output_ids, dimension)
    probabilities = None
    expected = None
    if hard is not None and 0 <= token_index < len(generated.scores):
        probabilities = score_probabilities(tokenizer, generated.scores[token_index][0])
        expected = sum(int(score) * probability for score, probability in probabilities.items())
    return {
        "hard_score": hard,
        "float_score": round(expected, 6) if expected is not None else None,
        "score_token_index": token_index,
        "score_probabilities": probabilities,
        "output_text": output_text,
        "input_tokens": int(input_length),
        "output_tokens": len(output_ids),
        "elapsed_seconds": round(elapsed, 4),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        **({"protocol": qwen35_protocol.EVAL_PROTOCOL} if qwen35 else {}),
    }


def main() -> None:
    args = parse_args()
    if args.max_generation_attempts < 1:
        raise ValueError("--max-generation-attempts must be positive")
    if args.overwrite:
        args.output.unlink(missing_ok=True)
    completed = load_completed(args.output)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    dimensions = (args.dimension,) if args.dimension else CANONICAL_ORDER
    tasks = [
        (index, dimension, item)
        for index, item in enumerate(data)
        for dimension in dimensions
        if (index * len(dimensions) + dimensions.index(dimension)) % args.num_shards == args.shard_index
    ]
    model, processor, tokenizer = load_model(args.model, args.attn_implementation)
    if model.config.model_type == "qwen3_5":
        qwen35_protocol.require_protocol(args.output)
    print(f"tasks={len(tasks)} shard={args.shard_index}/{args.num_shards}")
    for task_index, (original_index, dimension, item) in enumerate(tasks, 1):
        inference_seed = args.seed + original_index * 1009
        key = (item["video_name"], dimension, inference_seed)
        if key in completed:
            continue
        video_path = args.video_root / f"{item['video_name']}.mp4"
        record = {
            "schema_version": 1,
            "model": str(args.model),
            "sample_index": original_index,
            "sample_id": item["video_name"],
            "dimension": dimension,
            "ground_truth": item[GROUND_TRUTH_KEYS[dimension]],
            "inference_seed": inference_seed,
            "video_path": str(video_path),
            "prompt": branch_prompt_from_generation_prompt(
                item["prompt"], dimension, include_video_placeholder=False
            ),
        }
        try:
            for attempt in range(1, args.max_generation_attempts + 1):
                generation_seed = inference_seed + (attempt - 1) * 1_000_003
                result = generate_one(
                    model,
                    processor,
                    tokenizer,
                    str(video_path),
                    record["prompt"],
                    dimension,
                    args,
                    generation_seed,
                )
                result["status"] = (
                    "success"
                    if result["hard_score"] is not None
                    and result["float_score"] is not None
                    else "incomplete"
                )
                record.update(
                    result,
                    generation_attempt=attempt,
                    generation_seed=generation_seed,
                )
                if record["status"] == "success":
                    break
        except Exception as exc:  # noqa: BLE001
            import traceback

            record.update(status="error", error=repr(exc), traceback=traceback.format_exc())
        append_record(args.output, record)
        print(f"[{task_index}] sample={item['video_name']} dimension={dimension} status={record['status']}")


if __name__ == "__main__":
    main()
