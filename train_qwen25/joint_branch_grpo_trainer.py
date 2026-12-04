#!/usr/bin/env python3
"""Memory-bounded Joint-ID GRPO trainer for the dimension-local Branch model."""

from __future__ import annotations

import copy
import os
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import transformers
from accelerate.utils import DistributedType
from packaging import version
from qwen_vl_utils import process_vision_info
from transformers import Trainer
from trl.models import unwrap_model_for_generation

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from videoprr.grpo_base import Qwen2VLGRPOTrainer
from videoprr.joint_utils import (
    CREDIT_ASSIGNMENT_MODES,
    DIMENSIONS,
    branch_dimension_leakage,
    branch_format_compliant,
    combine_joint_and_format_rewards,
    credit_assignment,
    deterministic_joint_group_seed,
    deterministic_rollout_seed,
    normalize_group_rewards,
    parse_branch_score,
    scheduled_coma_weight,
)


class JointBranchGRPOTrainer(Qwen2VLGRPOTrainer):
    """Train three factorized branch policies from one shared joint advantage.

    The data loader emits one RL record per rank. Each record contains
    three dimension-local prompts and one three-score target. Generation is
    performed sequentially for the three dimensions. After the joint rewards
    are known, each dimension is replayed and backpropagated separately so no
    more than one multimodal policy graph is resident at a time.
    """

    def __init__(
        self,
        *args,
        media_root: str,
        video_fps: float = 2.0,
        max_frames: int = 4,
        video_max_pixels: int = 151_200,
        format_reward_weight: float = 0.1,
        advantage_mode: str = "shared",
        hybrid_local_weight: float = 0.5,
        coma_weight: float = 0.25,
        coma_final_weight: float = 0.0,
        coma_hold_steps: int = 200,
        coma_decay_end_steps: int = 500,
        coma_std_floor: float = 0.1,
        modulation_weight: float = 0.1,
        modulation_temperature: float = 1.0,
        modulation_min_signal_ratio: float = 0.1,
        modulation_full_signal_ratio: float = 0.3,
        sampled_joint_group_size: int = 32,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.args.per_device_train_batch_size != 1:
            raise ValueError("JointBranchGRPOTrainer currently requires per_device_train_batch_size=1")
        if self.args.gradient_accumulation_steps != 1:
            raise ValueError("JointBranchGRPOTrainer currently requires gradient_accumulation_steps=1")
        if self.num_generations < 2:
            raise ValueError("Joint GRPO requires at least two generations")
        if self.temporal:
            raise ValueError("Temporal GRPO is not defined for the Joint-ID branch baseline")
        if self.len_control:
            raise ValueError("Length control must be disabled for dimension-local Branch outputs")
        self.media_root = Path(media_root)
        self.video_fps = float(video_fps)
        self.max_frames = int(max_frames)
        self.video_max_pixels = int(video_max_pixels)
        self.format_reward_weight = float(format_reward_weight)
        if self.format_reward_weight < 0:
            raise ValueError("format_reward_weight must be non-negative")
        self.advantage_mode = str(advantage_mode)
        if self.advantage_mode not in CREDIT_ASSIGNMENT_MODES:
            raise ValueError(
                f"advantage_mode must be one of {CREDIT_ASSIGNMENT_MODES}, "
                f"got {self.advantage_mode!r}"
            )
        self.hybrid_local_weight = float(hybrid_local_weight)
        if not 0.0 <= self.hybrid_local_weight <= 1.0:
            raise ValueError("hybrid_local_weight must be in [0, 1]")
        self.coma_weight = float(coma_weight)
        self.coma_final_weight = float(coma_final_weight)
        self.coma_hold_steps = int(coma_hold_steps)
        self.coma_decay_end_steps = int(coma_decay_end_steps)
        self.coma_std_floor = float(coma_std_floor)
        scheduled_coma_weight(
            self.coma_weight,
            self.coma_final_weight,
            0,
            self.coma_hold_steps,
            self.coma_decay_end_steps,
        )
        if self.coma_std_floor <= 0:
            raise ValueError("coma_std_floor must be positive")
        self.modulation_weight = float(modulation_weight)
        self.modulation_temperature = float(modulation_temperature)
        self.modulation_min_signal_ratio = float(modulation_min_signal_ratio)
        self.modulation_full_signal_ratio = float(modulation_full_signal_ratio)
        self.sampled_joint_group_size = int(sampled_joint_group_size)
        if not 0.0 <= self.modulation_weight < 1.0:
            raise ValueError("modulation_weight must be in [0, 1)")
        if self.modulation_temperature <= 0:
            raise ValueError("modulation_temperature must be positive")
        if not (
            0.0
            <= self.modulation_min_signal_ratio
            < self.modulation_full_signal_ratio
        ):
            raise ValueError(
                "Require 0 <= modulation_min_signal_ratio < modulation_full_signal_ratio"
            )
        max_sampled_group_size = self.num_generations**3
        if not 2 <= self.sampled_joint_group_size <= max_sampled_group_size:
            raise ValueError(
                "sampled_joint_group_size must be in "
                f"[2, {max_sampled_group_size}] for G={self.num_generations}"
            )
        self._metrics = defaultdict(list)

    def _current_coma_weight(self) -> float:
        return scheduled_coma_weight(
            self.coma_weight,
            self.coma_final_weight,
            int(self.state.global_step),
            self.coma_hold_steps,
            self.coma_decay_end_steps,
        )

    def compute_loss(self, *args, **kwargs):
        raise RuntimeError("JointBranchGRPOTrainer performs serial backward in training_step")

    def _set_signature_columns_if_needed(self) -> None:
        if self._signature_columns is None:
            self._signature_columns = [
                "record_id",
                "source_row_index",
                "problem_id",
                "occurrence_index",
                "duplicate_count",
                "path",
                "video_name",
                "generation_prompt",
                "label_visual",
                "label_alignment",
                "label_physics",
                "prompt_visual",
                "prompt_alignment",
                "prompt_physics",
            ]

    def _resolve_video(self, record: dict[str, Any]) -> str:
        candidates = []
        source_path = Path(record["path"])
        if source_path.is_absolute():
            candidates.append(source_path)
        else:
            candidates.extend(
                [
                    self.media_root / str(source_path).removeprefix("./"),
                    self.media_root / record["video_name"],
                    self.media_root / source_path.name,
                ]
            )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        raise FileNotFoundError(f"Cannot resolve video for {record['record_id']}: {candidates}")

    def _messages(self, record: dict[str, Any], dimension: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": self._resolve_video(record),
                        "fps": self.video_fps,
                        "max_frames": self.max_frames,
                        "max_pixels": self.video_max_pixels,
                    },
                    {"type": "text", "text": record[f"prompt_{dimension}"]},
                ],
            }
        ]

    def _processor_inputs(self, record: dict[str, Any], dimension: str) -> dict[str, Any]:
        messages = self._messages(record, dimension)
        rendered = self.processing_class.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, _ = process_vision_info(messages, return_video_kwargs=True)
        processed = self.processing_class(
            text=[rendered],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        processed = Trainer._prepare_inputs(self, processed)
        if self.max_prompt_length is not None:
            processed["input_ids"] = processed["input_ids"][:, -self.max_prompt_length :]
            processed["attention_mask"] = processed["attention_mask"][:, -self.max_prompt_length :]
        return processed

    def _generation_seed(self, record: dict[str, Any], dimension: str) -> int:
        return deterministic_rollout_seed(
            int(self.args.seed), int(self.state.global_step), record["record_id"], dimension
        )

    def _generate_all_dimensions(self, model, record: dict[str, Any]) -> dict[str, dict[str, Any]]:
        rollouts: dict[str, dict[str, Any]] = {}
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            for dimension in DIMENSIONS:
                prompt_inputs = self._processor_inputs(record, dimension)
                prompt_length = int(prompt_inputs["input_ids"].shape[1])
                device_index = self.accelerator.device.index
                rng_context = (
                    torch.random.fork_rng(devices=[device_index])
                    if self.accelerator.device.type == "cuda" and device_index is not None
                    else nullcontext()
                )
                with rng_context:
                    seed = self._generation_seed(record, dimension)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed(seed)
                    generated_ids = unwrapped_model.generate(
                        **prompt_inputs,
                        generation_config=self.generation_config,
                        use_model_defaults=False,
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
        return rollouts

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
        processed.pop("input_ids")
        processed.pop("attention_mask")
        processed.pop("second_per_grid_ts", None)
        if "pixel_values_videos" in processed:
            processed["pixel_values_videos"] = processed["pixel_values_videos"].repeat(
                self.num_generations, 1
            )
            processed["video_grid_thw"] = processed["video_grid_thw"].repeat(
                self.num_generations, 1
            )
        if "pixel_values" in processed:
            processed["pixel_values"] = processed["pixel_values"].repeat(
                self.num_generations, 1
            )
            processed["image_grid_thw"] = processed["image_grid_thw"].repeat(
                self.num_generations, 1
            )
        return processed

    def _completion_mask(self, completion_ids: torch.Tensor) -> torch.Tensor:
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_index = torch.full(
            (is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=completion_ids.device
        )
        has_eos = is_eos.any(dim=1)
        eos_index[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        positions = torch.arange(is_eos.size(1), device=completion_ids.device).expand(
            is_eos.size(0), -1
        )
        return (positions <= eos_index.unsqueeze(1)).int()

    def _branch_loss(
        self,
        model,
        record: dict[str, Any],
        dimension: str,
        rollout: dict[str, Any],
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        full_ids = rollout["full_ids_cpu"].to(self.accelerator.device)
        prompt_length = int(rollout["prompt_length"])
        completion_ids = full_ids[:, prompt_length:]
        completion_mask = self._completion_mask(completion_ids)
        model_inputs = self._replay_model_inputs(
            record, dimension, full_ids, prompt_length
        )

        with torch.inference_mode():
            if self.ref_model is None:
                raise RuntimeError("Joint Branch baseline requires an explicit reference model")
            ref_per_token_logps = self._get_per_token_logps(
                self.ref_model, full_ids, **model_inputs
            )[:, prompt_length - 1 :]

        per_token_logps = self._get_per_token_logps(model, full_ids, **model_inputs)[
            :, prompt_length - 1 :
        ]
        if per_token_logps.shape != completion_mask.shape:
            raise RuntimeError(
                f"{dimension}: log-prob shape {per_token_logps.shape} != mask {completion_mask.shape}"
            )
        delta = torch.clamp(ref_per_token_logps - per_token_logps, min=-10, max=10)
        per_token_kl = torch.exp(delta) - delta - 1
        advantages = advantages.to(per_token_logps.device, dtype=per_token_logps.dtype)
        policy_ratio = torch.exp(per_token_logps - per_token_logps.detach())
        per_token_loss = -(policy_ratio * advantages.unsqueeze(1) - self.beta * per_token_kl)
        token_counts = completion_mask.sum(dim=1).clamp_min(1)
        loss = ((per_token_loss * completion_mask).sum(dim=1) / token_counts).mean()
        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / token_counts).mean()
        metrics = {
            "completion_length": float(token_counts.float().mean().detach().cpu()),
            "kl": float(mean_kl.detach().cpu()),
            "loss": float(loss.detach().cpu()),
        }
        return loss, metrics

    def _gather_mean(self, value: float) -> float:
        tensor = torch.tensor([value], dtype=torch.float32, device=self.accelerator.device)
        return float(self.accelerator.gather_for_metrics(tensor).mean().cpu())

    def _credit_diagnostics(
        self,
        predictions: list[int | None],
        target: int,
        advantages: torch.Tensor,
    ) -> dict[str, float]:
        errors = torch.tensor(
            [
                4.0 if prediction is None else float(abs(int(prediction) - target))
                for prediction in predictions
            ],
            dtype=torch.float32,
        )
        advantage_cpu = advantages.detach().float().cpu()
        quality = -errors
        if quality.std(unbiased=True) > 0 and advantage_cpu.std(unbiased=True) > 0:
            correlation = float(torch.corrcoef(torch.stack((advantage_cpu, quality)))[0, 1])
        else:
            correlation = 0.0
        wrong = errors > 0
        positive_on_wrong = (
            float(((advantage_cpu > 0) & wrong).float().sum() / wrong.float().sum())
            if bool(wrong.any())
            else 0.0
        )
        positive_mass = torch.clamp(advantage_cpu, min=0)
        negative_mass = torch.clamp(-advantage_cpu, min=0)
        positive_mass_on_wrong = (
            float(positive_mass[wrong].sum() / positive_mass.sum())
            if float(positive_mass.sum()) > 0
            else 0.0
        )
        correct = errors == 0
        negative_mass_on_correct = (
            float(negative_mass[correct].sum() / negative_mass.sum())
            if float(negative_mass.sum()) > 0
            else 0.0
        )
        return {
            "advantage_quality_corr": correlation,
            "positive_advantage_on_wrong_rate": positive_on_wrong,
            "positive_advantage_mass_on_wrong_rate": positive_mass_on_wrong,
            "negative_advantage_mass_on_correct_rate": negative_mass_on_correct,
            "advantage_mean": float(advantage_cpu.mean()),
            "advantage_std": float(advantage_cpu.std(unbiased=True)),
        }

    def _set_branch_boundary(self, model, *, is_last: bool) -> None:
        """Set the ZeRO-3 accumulation boundary before branch forward/backward."""
        if self.accelerator.distributed_type != DistributedType.DEEPSPEED:
            return
        if not hasattr(model, "set_gradient_accumulation_boundary"):
            raise TypeError("Expected a DeepSpeed engine with gradient-boundary control")
        model.set_gradient_accumulation_boundary(is_last)

    def _backward_branch(self, model, loss: torch.Tensor, *, is_last: bool) -> None:
        """Backpropagate one branch while stepping DeepSpeed exactly once.

        Accelerate's DeepSpeed wrapper calls both ``engine.backward`` and
        ``engine.step``. The first two branch losses therefore call the engine
        backward method directly; the final branch goes through Accelerate and
        performs the single optimizer step for the joint video group. Outside
        DeepSpeed, all three calls only accumulate gradients and the enclosing
        Transformers loop performs the optimizer step as usual.
        """
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED and not is_last:
            if not hasattr(model, "backward"):
                raise TypeError("Expected a DeepSpeed engine with a backward method")
            model.backward(loss, scale_wrt_gas=False)
            return
        kwargs = {}
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            kwargs["scale_wrt_gas"] = False
        self.accelerator.backward(loss, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        del num_items_in_batch
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()
        if not isinstance(inputs, list) or len(inputs) != 1:
            raise ValueError(
                f"JointBranchGRPOTrainer expects one raw record per rank, got {type(inputs)} len={len(inputs)}"
            )
        record = copy.deepcopy(inputs[0])
        labels = {
            "visual": int(record["label_visual"]),
            "alignment": int(record["label_alignment"]),
            "physics": int(record["label_physics"]),
        }
        rollouts = self._generate_all_dimensions(model, record)
        predictions = {
            dimension: rollouts[dimension]["predictions"] for dimension in DIMENSIONS
        }
        format_rewards = {
            dimension: rollouts[dimension]["format_rewards"] for dimension in DIMENSIONS
        }
        current_coma_weight = self._current_coma_weight()
        sampled_joint_seed = deterministic_joint_group_seed(
            int(self.args.seed),
            int(self.state.global_step),
            record["record_id"],
        )
        (
            joint_rewards,
            dimension_rewards,
            dimension_advantages,
            credit_signals,
        ) = credit_assignment(
            self.advantage_mode,
            predictions,
            labels,
            format_rewards,
            self.format_reward_weight,
            hybrid_local_weight=self.hybrid_local_weight,
            coma_weight=current_coma_weight,
            coma_std_floor=self.coma_std_floor,
            modulation_weight=self.modulation_weight,
            modulation_temperature=self.modulation_temperature,
            modulation_min_signal_ratio=self.modulation_min_signal_ratio,
            modulation_full_signal_ratio=self.modulation_full_signal_ratio,
            sampled_joint_group_size=self.sampled_joint_group_size,
            sampled_joint_seed=sampled_joint_seed,
        )
        if os.environ.get("BRANCH_GRPO_SMOKE_REWARD") == "alternating":
            joint_rewards = torch.tensor(
                [float(index % 2) for index in range(self.num_generations)],
                dtype=torch.float32,
            )
            dimension_rewards = combine_joint_and_format_rewards(
                joint_rewards, format_rewards, self.format_reward_weight
            )
            dimension_advantages = {
                dimension: normalize_group_rewards(dimension_rewards[dimension])
                for dimension in DIMENSIONS
            }

        detached_loss = torch.zeros((), device=self.accelerator.device)
        for dimension_index, dimension in enumerate(DIMENSIONS):
            is_last = dimension_index == len(DIMENSIONS) - 1
            self._set_branch_boundary(model, is_last=is_last)
            with self.compute_loss_context_manager():
                branch_loss, branch_metrics = self._branch_loss(
                    model,
                    record,
                    dimension,
                    rollouts[dimension],
                    dimension_advantages[dimension],
                )
                scaled_loss = branch_loss / len(DIMENSIONS)
            self._backward_branch(
                model,
                scaled_loss,
                is_last=is_last,
            )
            detached_loss += scaled_loss.detach()
            self._metrics[f"{dimension}_completion_length"].append(
                self._gather_mean(branch_metrics["completion_length"])
            )
            self._metrics[f"{dimension}_kl"].append(
                self._gather_mean(branch_metrics["kl"])
            )
            self._metrics[f"{dimension}_parse_rate"].append(
                self._gather_mean(rollouts[dimension]["parse_rate"])
            )
            self._metrics[f"{dimension}_format_rate"].append(
                self._gather_mean(rollouts[dimension]["format_rate"])
            )
            self._metrics[f"{dimension}_total_reward"].append(
                self._gather_mean(float(dimension_rewards[dimension].mean()))
            )
            self._metrics[f"{dimension}_total_reward_std"].append(
                self._gather_mean(float(dimension_rewards[dimension].std(unbiased=True)))
            )
            self._metrics[f"{dimension}_local_reward"].append(
                self._gather_mean(
                    float(credit_signals["local_rewards"][dimension].mean())
                )
            )
            self._metrics[f"{dimension}_marginal_value"].append(
                self._gather_mean(
                    float(credit_signals["marginal_values"][dimension].mean())
                )
            )
            self._metrics[f"{dimension}_leakage_rate"].append(
                self._gather_mean(rollouts[dimension]["leakage_rate"])
            )
            parsed = rollouts[dimension]["predictions"]
            target = labels[dimension]
            credit_metrics = self._credit_diagnostics(
                parsed, target, dimension_advantages[dimension]
            )
            for metric_name, metric_value in credit_metrics.items():
                self._metrics[f"{dimension}_{metric_name}"].append(
                    self._gather_mean(metric_value)
                )
            if self.advantage_mode == "coma":
                coma_raw = credit_signals["coma_raw_advantages"][dimension]
                coma_advantage = credit_signals["coma_advantages"][dimension]
                shared_advantage = credit_signals["shared_advantages"][dimension]
                coma_baseline = credit_signals["coma_baselines"][dimension]
                if (
                    coma_advantage.std(unbiased=True) > 0
                    and shared_advantage.std(unbiased=True) > 0
                ):
                    shared_coma_corr = float(
                        torch.corrcoef(
                            torch.stack((shared_advantage, coma_advantage))
                        )[0, 1]
                    )
                else:
                    shared_coma_corr = 0.0
                self._metrics[f"{dimension}_coma_raw_advantage_std"].append(
                    self._gather_mean(float(coma_raw.std(unbiased=True)))
                )
                self._metrics[f"{dimension}_coma_advantage_std"].append(
                    self._gather_mean(float(coma_advantage.std(unbiased=True)))
                )
                self._metrics[f"{dimension}_coma_baseline_mean"].append(
                    self._gather_mean(float(coma_baseline.mean()))
                )
                self._metrics[f"{dimension}_shared_coma_corr"].append(
                    self._gather_mean(shared_coma_corr)
                )
            if self.advantage_mode == "cube":
                cube_advantage = credit_signals["cube_advantages"][dimension]
                cube_diagnostics = credit_signals["cube_diagnostics"]
                self._metrics[f"{dimension}_cube_advantage_mean"].append(
                    self._gather_mean(float(cube_advantage.mean()))
                )
                self._metrics[f"{dimension}_cube_advantage_std"].append(
                    self._gather_mean(float(cube_advantage.std(unbiased=True)))
                )
                self._metrics[f"{dimension}_cube_signal_ratio"].append(
                    self._gather_mean(
                        float(cube_diagnostics[f"{dimension}_cube_signal_ratio"])
                    )
                )
            if self.advantage_mode == "modulated":
                values = credit_signals["modulation_diagnostics"][dimension]
                gate = values["gate"]
                self._metrics[f"{dimension}_modulation_gate_mean"].append(
                    self._gather_mean(float(gate.mean()))
                )
                self._metrics[f"{dimension}_modulation_gate_std"].append(
                    self._gather_mean(float(gate.std(unbiased=True)))
                )
                self._metrics[f"{dimension}_modulation_gate_min"].append(
                    self._gather_mean(float(gate.min()))
                )
                self._metrics[f"{dimension}_modulation_gate_max"].append(
                    self._gather_mean(float(gate.max()))
                )
                for metric_name in (
                    "reliability",
                    "signal_ratio",
                    "sign_flip_rate",
                    "relative_rms_change",
                ):
                    self._metrics[f"{dimension}_modulation_{metric_name}"].append(
                        self._gather_mean(float(values[metric_name]))
                    )
            if self.advantage_mode == "sampled_joint":
                values = credit_signals["sampled_joint_diagnostics"]
                for metric_name in (
                    "coverage",
                    "occurrence_min",
                    "occurrence_max",
                    "zero_fraction",
                    "collapsed_advantage_std",
                ):
                    self._metrics[f"{dimension}_sampled_joint_{metric_name}"].append(
                        self._gather_mean(
                            float(values[f"{dimension}_{metric_name}"])
                        )
                    )
            self._metrics[f"{dimension}_exact_rate"].append(
                self._gather_mean(
                    sum(score == target for score in parsed if score is not None)
                    / self.num_generations
                )
            )
            self._metrics[f"{dimension}_within1_rate"].append(
                self._gather_mean(
                    sum(abs(score - target) <= 1 for score in parsed if score is not None)
                    / self.num_generations
                )
            )
            self._metrics[f"{dimension}_branch_loss"].append(
                self._gather_mean(branch_metrics["loss"])
            )
            del branch_loss, scaled_loss

        reward_mean = float(joint_rewards.mean())
        reward_std = float(joint_rewards.std(unbiased=True))
        all_branches_format_rate = sum(
            all(format_rewards[dimension][index] for dimension in DIMENSIONS)
            for index in range(self.num_generations)
        ) / self.num_generations
        self._metrics["format_reward_weight"].append(self.format_reward_weight)
        self._metrics["hybrid_local_weight"].append(self.hybrid_local_weight)
        self._metrics["coma_weight"].append(current_coma_weight)
        self._metrics["coma_std_floor"].append(self.coma_std_floor)
        self._metrics["modulation_weight"].append(self.modulation_weight)
        self._metrics["modulation_temperature"].append(
            self.modulation_temperature
        )
        self._metrics["modulation_min_signal_ratio"].append(
            self.modulation_min_signal_ratio
        )
        self._metrics["modulation_full_signal_ratio"].append(
            self.modulation_full_signal_ratio
        )
        self._metrics["sampled_joint_group_size"].append(
            float(self.sampled_joint_group_size)
        )
        if self.advantage_mode == "sampled_joint":
            values = credit_signals["sampled_joint_diagnostics"]
            self._metrics["sampled_joint_reward_mean"].append(
                self._gather_mean(float(values["sampled_joint_reward_mean"]))
            )
            self._metrics["sampled_joint_reward_std"].append(
                self._gather_mean(float(values["sampled_joint_reward_std"]))
            )
        self._metrics["advantage_mode_code"].append(
            float(CREDIT_ASSIGNMENT_MODES.index(self.advantage_mode))
        )
        self._metrics["all_branches_format_rate"].append(
            self._gather_mean(all_branches_format_rate)
        )
        self._metrics["joint_reward"].append(self._gather_mean(reward_mean))
        self._metrics["joint_reward_std"].append(self._gather_mean(reward_std))
        self._metrics["degenerate_group_rate"].append(
            self._gather_mean(float(reward_std == 0.0))
        )
        self._metrics["all_zero_group_rate"].append(
            self._gather_mean(float(bool(torch.all(joint_rewards == 0))))
        )
        if self.advantage_mode in ("cube", "modulated"):
            cube_diagnostics = credit_signals["cube_diagnostics"]
            self._metrics["cube_reward_mean"].append(
                self._gather_mean(float(cube_diagnostics["cube_reward_mean"]))
            )
            self._metrics["cube_reward_std"].append(
                self._gather_mean(float(cube_diagnostics["cube_reward_std"]))
            )
            self._metrics["cube_group_size"].append(
                float(self.num_generations**len(DIMENSIONS))
            )
        for reward_value in (0.0, 0.1, 0.4, 0.7, 1.0):
            rate = float((joint_rewards == reward_value).float().mean())
            key = str(reward_value).replace(".", "_")
            self._metrics[f"joint_reward_{key}_rate"].append(self._gather_mean(rate))
        return detached_loss

    def log(self, logs: dict[str, float], start_time=None) -> None:
        metrics = {key: sum(values) / len(values) for key, values in self._metrics.items()}
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            Trainer.log(self, logs, start_time)
        else:
            Trainer.log(self, logs)
        self._metrics.clear()
