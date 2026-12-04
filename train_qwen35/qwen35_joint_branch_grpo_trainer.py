#!/usr/bin/env python3
"""Qwen3.5 backend for the dimension-local Branch Joint-ID GRPO trainer.

``Qwen35JointBranchGRPOTrainer`` inherits the Qwen2.5 ``JointBranchGRPOTrainer``
training step, credit assignment, loss and serial three-branch backward
unchanged. ``Qwen35GRPOBackend`` is inserted between it and Video-R1's
``Qwen2VLGRPOTrainer`` in the MRO and replaces only model, reference-model,
processor and sampler construction. Rollout and replay preprocessing are
overridden on the leaf class because they precede ``JointBranchGRPOTrainer``.
"""

from __future__ import annotations

import json
import os
import sys
import types
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig, Trainer
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from videoprr.grpo_base import Qwen2VLGRPOTrainer  # noqa: E402
from videoprr.joint_utils import (  # noqa: E402
    DIMENSIONS,
    branch_dimension_leakage,
    branch_format_compliant,
    parse_branch_score,
)
from train_qwen25.joint_branch_grpo_trainer import JointBranchGRPOTrainer  # noqa: E402
from train_qwen35.branch_protocol import (  # noqa: E402
    QWEN35_SFT_CHAT_TEMPLATE,
    QWEN35_STOP_TOKENS,
    SFT_DEFAULT_SYSTEM,
    sft_messages,
)


def build_generation_config(tokenizer, max_new_tokens: int, num_generations: int) -> GenerationConfig:
    """Video-R1's Qwen2.5 sampler: temperature 1, top-p 0.95, Transformers' implicit
    top-k 50, no repetition penalty, stopping on <|im_end|> or <|endoftext|>."""
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        top_k=50,
        repetition_penalty=1.0,
        num_return_sequences=num_generations,
        eos_token_id=tokenizer.convert_tokens_to_ids(list(QWEN35_STOP_TOKENS)),
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )


class Qwen35GRPOBackend(Qwen2VLGRPOTrainer):
    """Qwen3.5 model, fixed SFT reference, processor and Video-R1-equivalent sampler."""

    def __init__(
        self,
        model: str,
        reward_funcs,
        args,
        script_args,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        reward_processing_classes=None,
        callbacks=None,
        optimizers=(None, None),
        peft_config=None,
        max_pixels: int = 151_200,
        min_pixels: int = 3_136,
        attn_implementation: str = "sdpa",
        system_prompt: str = SFT_DEFAULT_SYSTEM,
        freeze_vision_tower: bool = True,
        video_min_pixels: int = 100_352,
    ):
        del max_pixels, min_pixels, reward_processing_classes
        if not isinstance(model, str):
            raise TypeError("Qwen3.5 Branch GRPO loads the policy from a checkpoint path")
        if reward_funcs:
            raise ValueError("Joint Branch GRPO computes rewards internally; reward_funcs must be empty")
        if peft_config is not None:
            raise ValueError("Qwen3.5 Branch GRPO trains the full language model; PEFT is unsupported")
        if processing_class is not None:
            raise ValueError("The Qwen3.5 processor is loaded from the policy checkpoint")
        if is_deepspeed_zero3_enabled():
            raise ValueError(
                "Qwen3.5 Branch GRPO requires DeepSpeed ZeRO-2: Transformers' ZeRO-3 zero.init "
                "drops Qwen3.5 language-model weights"
            )
        if float(args.temperature) != 1.0:
            raise ValueError("Video-R1's GRPO sampler is fixed at temperature=1.0")

        model_init_kwargs = dict(args.model_init_kwargs or {})
        policy = AutoModelForImageTextToText.from_pretrained(
            model,
            dtype=torch.bfloat16 if args.bf16 else torch.float32,
            attn_implementation=attn_implementation,
            local_files_only=True,
            **model_init_kwargs,
        )
        if policy.config.model_type != "qwen3_5":
            raise ValueError(f"expected a qwen3_5 checkpoint, got {policy.config.model_type!r}")
        if freeze_vision_tower:
            policy.model.visual.requires_grad_(False)
        reference = create_reference_model(policy)

        processing_class = AutoProcessor.from_pretrained(model, local_files_only=True)
        tokenizer = processing_class.tokenizer
        processing_class.pad_token_id = tokenizer.pad_token_id
        processing_class.eos_token_id = tokenizer.eos_token_id
        stop_token_ids = tokenizer.convert_tokens_to_ids(list(QWEN35_STOP_TOKENS))
        if processing_class.eos_token_id != stop_token_ids[0]:
            raise ValueError(
                f"tokenizer eos {processing_class.eos_token_id} is not {QWEN35_STOP_TOKENS[0]}"
            )
        policy.generation_config.eos_token_id = stop_token_ids
        policy.generation_config.pad_token_id = tokenizer.pad_token_id
        reference.generation_config.eos_token_id = stop_token_ids
        reference.generation_config.pad_token_id = tokenizer.pad_token_id

        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.temporal = script_args.temporal
        self.len_control = script_args.len_control
        self.beta = args.beta
        self.reward_funcs = []
        self.reward_processing_classes = []
        self.system_prompt = system_prompt
        self.video_min_pixels = int(video_min_pixels)
        self.generation_config = build_generation_config(
            tokenizer, self.max_completion_length, self.num_generations
        )
        self._metrics = defaultdict(list)

        Trainer.__init__(
            self,
            model=policy,
            args=args,
            data_collator=lambda features: features,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        self.model_accepts_loss_kwargs = False
        if self.is_deepspeed_enabled:
            self.ref_model = prepare_deepspeed(reference, self.accelerator)
        else:
            self.ref_model = self.accelerator.prepare_model(reference, evaluation_mode=True)

    def _get_per_token_logps(self, model, input_ids, prompt_length: int, **kwargs):
        """Full-length log-probs whose prompt positions are zero-filled.

        Only completion logits are materialized (Qwen3.5's vocabulary is 248K);
        callers slice ``[:, prompt_length - 1:]`` exactly as for Qwen2.5.
        """
        logits_to_keep = input_ids.size(1) - prompt_length + 1
        logits = model(
            input_ids, logits_to_keep=logits_to_keep, use_cache=False, **kwargs
        ).logits.clone()
        logits = logits[:, :-1, :]
        targets = input_ids[:, prompt_length:]
        completion = torch.stack(
            [
                torch.gather(row.log_softmax(dim=-1), dim=1, index=ids.unsqueeze(1)).squeeze(1)
                for row, ids in zip(logits, targets)
            ]
        )
        prefix = completion.new_zeros(input_ids.size(0), prompt_length - 1)
        return torch.cat([prefix, completion], dim=1)


class Qwen35JointBranchGRPOTrainer(JointBranchGRPOTrainer, Qwen35GRPOBackend):
    """Joint-ID Branch GRPO with Qwen3.5 rollout and replay preprocessing."""

    def _messages(self, record: dict[str, Any], dimension: str) -> list[dict[str, Any]]:
        return sft_messages(
            {"type": "video", "video": self._resolve_video(record)},
            record[f"prompt_{dimension}"],
            self.system_prompt,
        )

    def _video_kwargs(self) -> dict[str, Any]:
        # Qwen3-VL budgets pixels over all frames of a temporal-patch-padded
        # clip; scale the Qwen2.5 per-frame limits by that frame count.
        temporal_patch = int(self.processing_class.video_processor.temporal_patch_size)
        padded_frames = -(-self.max_frames // temporal_patch) * temporal_patch
        return {
            "num_frames": self.max_frames,
            "fps": None,
            "size": {
                "longest_edge": padded_frames * self.video_max_pixels,
                "shortest_edge": padded_frames * self.video_min_pixels,
            },
        }

    def _processor_inputs(self, record: dict[str, Any], dimension: str) -> dict[str, Any]:
        processed = dict(
            self.processing_class.apply_chat_template(
                self._messages(record, dimension),
                chat_template=QWEN35_SFT_CHAT_TEMPLATE,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"videos_kwargs": self._video_kwargs()},
            )
        )
        processed.pop("second_per_grid_ts", None)
        processed = Trainer._prepare_inputs(self, processed)
        if self.max_prompt_length is not None and processed["input_ids"].shape[1] > self.max_prompt_length:
            raise ValueError(
                f"{record['record_id']}/{dimension}: prompt length {processed['input_ids'].shape[1]} "
                f"exceeds max_prompt_length={self.max_prompt_length}; truncation would desynchronize "
                "video placeholders from pixel_values_videos"
            )
        return processed

    def _generate_all_dimensions(self, model, record: dict[str, Any]) -> dict[str, dict[str, Any]]:
        rollouts: dict[str, dict[str, Any]] = {}
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            was_training = unwrapped_model.training
            # Gradient checkpointing disables the KV / GatedDeltaNet cache in
            # train mode; Qwen3.5 has no dropout, so eval mode only enables it.
            unwrapped_model.eval()
            try:
                for dimension in DIMENSIONS:
                    prompt_inputs = self._processor_inputs(record, dimension)
                    prompt_length = int(prompt_inputs["input_ids"].shape[1])
                    device_index = self.accelerator.device.index
                    rng_context = (
                        torch.random.fork_rng(devices=[device_index])
                        if self.accelerator.device.type == "cuda" and device_index is not None
                        else nullcontext()
                    )
                    with rng_context, torch.no_grad():
                        seed = self._generation_seed(record, dimension)
                        torch.manual_seed(seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed(seed)
                        generated_ids = unwrapped_model.generate(
                            **prompt_inputs,
                            generation_config=self.generation_config,
                        )
                    if generated_ids.shape[0] != self.num_generations:
                        raise RuntimeError(
                            f"{dimension}: expected {self.num_generations} generations, got {generated_ids.shape[0]}"
                        )
                    completion_ids = generated_ids[:, prompt_length:]
                    output_texts = self.processing_class.batch_decode(
                        completion_ids, skip_special_tokens=True
                    )
                    predictions = [parse_branch_score(text, dimension) for text in output_texts]
                    format_rewards = [
                        branch_format_compliant(text, dimension) for text in output_texts
                    ]
                    rollouts[dimension] = {
                        "full_ids_cpu": generated_ids.detach().cpu(),
                        "prompt_length": prompt_length,
                        "output_texts": output_texts,
                        "predictions": predictions,
                        "format_rewards": format_rewards,
                        "parse_rate": sum(score is not None for score in predictions) / self.num_generations,
                        "format_rate": sum(format_rewards) / self.num_generations,
                        "leakage_rate": sum(
                            branch_dimension_leakage(text, dimension) for text in output_texts
                        )
                        / self.num_generations,
                    }
                    del completion_ids, generated_ids, prompt_inputs
            finally:
                unwrapped_model.train(was_training)
        self._maybe_dump_rollouts(record, rollouts)
        return rollouts

    def _maybe_dump_rollouts(self, record: dict[str, Any], rollouts: dict[str, dict[str, Any]]) -> None:
        dump_dir = os.environ.get("QWEN35_BRANCH_GRPO_ROLLOUT_DUMP_DIR")
        if not dump_dir:
            return
        path = Path(dump_dir) / f"rank{self.accelerator.process_index:02d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for dimension in DIMENSIONS:
                for sample, text in enumerate(rollouts[dimension]["output_texts"]):
                    handle.write(
                        json.dumps(
                            {
                                "step": int(self.state.global_step) + 1,
                                "record_id": record["record_id"],
                                "dimension": dimension,
                                "label": int(record[f"label_{dimension}"]),
                                "sample": sample,
                                "prediction": rollouts[dimension]["predictions"][sample],
                                "format": bool(rollouts[dimension]["format_rewards"][sample]),
                                "output": text,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    def _replay_model_inputs(
        self,
        record: dict[str, Any],
        dimension: str,
        full_ids: torch.Tensor,
        prompt_length: int,
    ) -> dict[str, Any]:
        processed = self._processor_inputs(record, dimension)
        if int(processed["input_ids"].shape[1]) != prompt_length:
            raise RuntimeError(
                f"{dimension}: replay prompt length changed from {prompt_length} "
                f"to {processed['input_ids'].shape[1]}"
            )
        expected_prefix = processed["input_ids"].expand(self.num_generations, -1)
        if not torch.equal(full_ids[:, :prompt_length], expected_prefix):
            raise RuntimeError(f"{dimension}: replay prompt tokens do not match rollout prefix")
        prompt_types = processed["mm_token_type_ids"]
        completion_types = prompt_types.new_zeros(1, full_ids.size(1) - prompt_length)
        return {
            "pixel_values_videos": processed["pixel_values_videos"].repeat(self.num_generations, 1),
            "video_grid_thw": processed["video_grid_thw"].repeat(self.num_generations, 1),
            "mm_token_type_ids": torch.cat([prompt_types, completion_types], dim=1).expand(
                self.num_generations, -1
            ),
            "prompt_length": prompt_length,
        }
