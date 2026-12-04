#!/usr/bin/env python3
"""Merge frozen Qwen3.5 vision weights into an FSDP2 language-only checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import Qwen3_5ForConditionalGeneration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="FSDP2 output checkpoint directory")
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Base Qwen3.5-9B model path or HuggingFace repo ID (source of frozen vision weights)",
    )
    parser.add_argument("--max-shard-size", default="5GB")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weight_path = args.checkpoint / "model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError(f"Expected an unsharded FSDP checkpoint at {weight_path}")

    trained_state = load_file(weight_path, device="cpu")
    if any(name.startswith("model.visual.") for name in trained_state):
        print("checkpoint=status=already_full")
        return

    misplaced_visual = [
        name for name in trained_state if name.startswith("model.language_model.visual.")
    ]
    for name in misplaced_visual:
        trained_state.pop(name)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    incompatible = model.load_state_dict(trained_state, strict=False)
    unexpected = sorted(incompatible.unexpected_keys)
    missing = sorted(incompatible.missing_keys)
    invalid_missing = [name for name in missing if not name.startswith("model.visual.")]
    if unexpected or invalid_missing:
        raise RuntimeError(
            f"Cannot materialize checkpoint: unexpected={unexpected}, invalid_missing={invalid_missing}"
        )
    if not missing:
        raise RuntimeError("Checkpoint has no vision weights but loading reported no missing vision parameters")

    del trained_state
    gc.collect()
    model.config.use_cache = True
    model.config.text_config.use_cache = True
    model.save_pretrained(
        args.checkpoint,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    manifest = {
        "base_model": str(args.base_model),
        "checkpoint": str(args.checkpoint),
        "merged_frozen_tensors": len(missing),
        "merged_prefix": "model.visual.",
        "discarded_fsdp_aliases": len(misplaced_visual),
    }
    (args.checkpoint / "full_checkpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"checkpoint=status=materialized merged_frozen_tensors={len(missing)}")


if __name__ == "__main__":
    main()
