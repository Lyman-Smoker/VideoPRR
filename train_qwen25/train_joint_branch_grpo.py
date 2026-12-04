#!/usr/bin/env python3
"""Entry point for VideoPRR Joint-GRPO training on Qwen2.5-VL-7B."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from datasets import Dataset, DatasetDict
from transformers import TrainerCallback
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser, get_peft_config

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train_qwen25.joint_branch_grpo_trainer import JointBranchGRPOTrainer  # noqa: E402


@dataclass
class JointBranchScriptArguments(ScriptArguments):
    media_root: Optional[str] = field(
        default=None, metadata={"help": "Directory containing the VideoFeedback2 video files"}
    )
    video_fps: float = field(default=2.0)
    max_frames: int = field(default=4)
    max_pixels: int = field(default=151_200)
    min_pixels: int = field(default=3_136)
    temporal: Optional[bool] = field(default=False)
    len_control: Optional[bool] = field(default=False)
    format_reward_weight: float = field(
        default=0.1,
        metadata={
            "help": (
                "Branch-local bonus for an ordered <think>...</think> envelope "
                "and a parseable requested-dimension score after </think>"
            )
        },
    )
    advantage_mode: str = field(
        default="shared",
        metadata={
            "help": (
                "Credit assignment: shared, marginal, local, hybrid, coma, "
                "cube, modulated, or sampled_joint"
            )
        },
    )
    hybrid_local_weight: float = field(default=0.5)
    coma_weight: float = field(default=0.25)
    coma_final_weight: float = field(default=0.0)
    coma_hold_steps: int = field(default=200)
    coma_decay_end_steps: int = field(default=500)
    coma_std_floor: float = field(default=0.1)
    modulation_weight: float = field(default=0.1)
    modulation_temperature: float = field(default=1.0)
    modulation_min_signal_ratio: float = field(default=0.1)
    modulation_full_signal_ratio: float = field(default=0.3)
    sampled_joint_group_size: int = field(default=32)
    stop_after_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Gracefully stop after this optimizer step while preserving the "
                "TrainingArguments max_steps scheduler horizon; 0 disables early stop"
            )
        },
    )


class StopAfterStepCallback(TrainerCallback):
    def __init__(self, stop_after_steps: int):
        self.stop_after_steps = int(stop_after_steps)

    def on_step_end(self, args, state, control, **kwargs):
        del args, kwargs
        if state.global_step >= self.stop_after_steps:
            control.should_save = True
            control.should_training_stop = True
        return control


class SaveFinalStepCallback(TrainerCallback):
    """Force a resumable checkpoint at the exact scheduler horizon."""

    def on_step_end(self, args, state, control, **kwargs):
        del args, kwargs
        if state.max_steps > 0 and state.global_step >= state.max_steps:
            control.should_save = True
        return control


def main() -> None:
    parser = TrlParser((JointBranchScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    if training_args.use_vllm:
        raise ValueError("Joint Branch GRPO does not use vLLM during training rollouts")
    if script_args.media_root is None:
        raise ValueError("--media_root is required")
    if not script_args.dataset_name.endswith((".json", ".jsonl")):
        raise ValueError("Joint Branch GRPO requires a local JSON/JSONL manifest")
    dataset = DatasetDict({"train": Dataset.from_json(script_args.dataset_name)})
    trainer = JointBranchGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=[],
        args=training_args,
        script_args=script_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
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
    trainer.add_callback(SaveFinalStepCallback())
    if os.environ.get("BRANCH_GRPO_SKIP_SAVE") == "1":
        trainer.save_model = lambda *args, **kwargs: None
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
