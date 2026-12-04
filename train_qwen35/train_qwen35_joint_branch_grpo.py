#!/usr/bin/env python3
"""Entry point for VideoPRR Joint-GRPO training on Qwen3.5-9B."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from datasets import Dataset, DatasetDict
from trl import GRPOConfig, ModelConfig, TrlParser

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train_qwen25.train_joint_branch_grpo import (  # noqa: E402
    JointBranchScriptArguments,
    SaveFinalStepCallback,
    StopAfterStepCallback,
)
from train_qwen35.qwen35_joint_branch_grpo_trainer import (  # noqa: E402
    SFT_DEFAULT_SYSTEM,
    Qwen35JointBranchGRPOTrainer,
)


@dataclass
class Qwen35JointBranchScriptArguments(JointBranchScriptArguments):
    system_prompt: str = field(
        default=SFT_DEFAULT_SYSTEM,
        metadata={"help": "System turn rendered before every prompt; empty disables it"},
    )
    freeze_vision_tower: bool = field(
        default=True,
        metadata={"help": "Freeze the Qwen3.5 vision tower and merger, as in Qwen3.5 Branch-SFT"},
    )
    video_min_pixels: int = field(
        default=100_352,
        metadata={"help": "Per-frame lower pixel bound matching Qwen2.5-VL video preprocessing"},
    )


def main() -> None:
    parser = TrlParser((Qwen35JointBranchScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    if training_args.use_vllm:
        raise ValueError("Qwen3.5 Joint Branch GRPO does not use vLLM during training rollouts")
    if script_args.media_root is None:
        raise ValueError("--media_root is required")
    if not script_args.dataset_name.endswith((".json", ".jsonl")):
        raise ValueError("Joint Branch GRPO requires a local JSON/JSONL manifest")
    dataset = DatasetDict({"train": Dataset.from_json(script_args.dataset_name)})
    trainer = Qwen35JointBranchGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=[],
        args=training_args,
        script_args=script_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=None,
        attn_implementation=model_args.attn_implementation,
        system_prompt=script_args.system_prompt,
        freeze_vision_tower=script_args.freeze_vision_tower,
        video_min_pixels=script_args.video_min_pixels,
        media_root=script_args.media_root,
        video_fps=script_args.video_fps,
        max_frames=script_args.max_frames,
        video_max_pixels=script_args.max_pixels,
        format_reward_weight=script_args.format_reward_weight,
        advantage_mode=script_args.advantage_mode,
        hybrid_local_weight=script_args.hybrid_local_weight,
        coma_weight=script_args.coma_weight,
        coma_final_weight=script_args.coma_final_weight,
        coma_hold_steps=script_args.coma_hold_steps,
        coma_decay_end_steps=script_args.coma_decay_end_steps,
        coma_std_floor=script_args.coma_std_floor,
        modulation_weight=script_args.modulation_weight,
        modulation_temperature=script_args.modulation_temperature,
        modulation_min_signal_ratio=script_args.modulation_min_signal_ratio,
        modulation_full_signal_ratio=script_args.modulation_full_signal_ratio,
        sampled_joint_group_size=script_args.sampled_joint_group_size,
    )
    if script_args.stop_after_steps < 0:
        raise ValueError("--stop_after_steps must be non-negative")
    if script_args.stop_after_steps:
        if training_args.max_steps <= script_args.stop_after_steps:
            raise ValueError(
                "--max_steps must be greater than --stop_after_steps so the LR "
                "scheduler retains the full-run horizon"
            )
        trainer.add_callback(StopAfterStepCallback(script_args.stop_after_steps))
    if os.environ.get("BRANCH_GRPO_SKIP_SAVE") == "1":
        trainer.save_model = lambda *args, **kwargs: None
    else:
        trainer.add_callback(SaveFinalStepCallback())
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
