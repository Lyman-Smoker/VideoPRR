"""Shared multimodal prefix state for HF KV-fork inference."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Sequence

from .common_prefix import PrefixSplit, split_common_prefix
from .visual_cache import VisualReuseMetrics, measure_video_feature_calls


@dataclass
class ChildPromptState:
    input_ids: Any
    suffix_ids: Any
    position_ids: Any
    suffix_position_ids: Any
    rope_deltas: Any


@dataclass
class SharedPrefixState:
    cache: Any
    prefix_ids: Any
    prefix_position_ids: Any
    prefix_length: int
    children: tuple[ChildPromptState, ...]
    prefix_split: PrefixSplit
    prefix_next_logits: Any
    prefill_seconds: float
    vision_metrics: VisualReuseMetrics
    cache_bytes: int


def clone_cache(cache):
    """Create a physically independent DynamicCache."""

    clone = copy.deepcopy(cache)
    for source_layer, cloned_layer in zip(cache.layers, clone.layers):
        if not getattr(source_layer, "is_initialized", False):
            continue
        if source_layer.keys.data_ptr() == cloned_layer.keys.data_ptr():
            raise AssertionError("deep-copied cache still aliases source keys")
        if source_layer.values.data_ptr() == cloned_layer.values.data_ptr():
            raise AssertionError("deep-copied cache still aliases source values")
    return clone


def cache_nbytes(cache) -> int:
    total = 0
    for layer in cache.layers:
        if not getattr(layer, "is_initialized", False):
            continue
        total += layer.keys.numel() * layer.keys.element_size()
        total += layer.values.numel() * layer.values.element_size()
    return int(total)


def _full_prompt_positions(model, row):
    return model.model.get_rope_index(
        row.input_ids,
        image_grid_thw=row.get("image_grid_thw"),
        video_grid_thw=row.get("video_grid_thw"),
        attention_mask=row.attention_mask,
        second_per_grid_ts=row.get("second_per_grid_ts"),
        mm_token_type_ids=row.get("mm_token_type_ids"),
    )


def prepare_child_states(model, rows: Sequence[Any]) -> tuple[PrefixSplit, tuple[ChildPromptState, ...]]:
    token_rows = [row.input_ids[0].tolist() for row in rows]
    split = split_common_prefix(token_rows)
    prefix_length = len(split.common_prefix)
    children = []
    prefix_positions = None
    for row, suffix in zip(rows, split.suffixes):
        position_ids, rope_deltas = _full_prompt_positions(model, row)
        current_prefix = position_ids[:, :, :prefix_length]
        if prefix_positions is None:
            prefix_positions = current_prefix
        elif not current_prefix.equal(prefix_positions):
            raise AssertionError("branch prefix position IDs differ")
        suffix_ids = row.input_ids[:, prefix_length:]
        if suffix_ids.tolist()[0] != list(suffix):
            raise AssertionError("suffix IDs do not match token split")
        children.append(
            ChildPromptState(
                input_ids=row.input_ids,
                suffix_ids=suffix_ids,
                position_ids=position_ids,
                suffix_position_ids=position_ids[:, :, prefix_length:],
                rope_deltas=rope_deltas,
            )
        )
    return split, tuple(children)


def prefill_shared(model, rows: Sequence[Any]) -> SharedPrefixState:
    """Encode vision and prefill the exact common decoder prefix once."""

    import torch
    from transformers import DynamicCache

    if not rows:
        raise ValueError("rows must not be empty")
    split, children = prepare_child_states(model, rows)
    prefix_length = len(split.common_prefix)
    first = rows[0]
    prefix_ids = first.input_ids[:, :prefix_length]
    prefix_position_ids = children[0].position_ids[:, :, :prefix_length]
    attention_mask = torch.ones(
        (1, prefix_length),
        dtype=first.attention_mask.dtype,
        device=first.attention_mask.device,
    )
    mm_token_type_ids = first.get("mm_token_type_ids")
    if mm_token_type_ids is not None:
        mm_token_type_ids = mm_token_type_ids[:, :prefix_length]

    cache = DynamicCache(config=model.config)
    model.model.rope_deltas = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    with measure_video_feature_calls(model) as vision_metrics:
        with torch.inference_mode():
            output = model(
                input_ids=prefix_ids,
                attention_mask=attention_mask,
                position_ids=prefix_position_ids,
                past_key_values=cache,
                use_cache=True,
                pixel_values_videos=first.get("pixel_values_videos"),
                video_grid_thw=first.get("video_grid_thw"),
                second_per_grid_ts=first.get("second_per_grid_ts"),
                mm_token_type_ids=mm_token_type_ids,
                logits_to_keep=1,
                return_dict=True,
            )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    cache = output.past_key_values
    if cache.get_seq_length() != prefix_length:
        raise AssertionError(
            f"prefix cache length {cache.get_seq_length()} != {prefix_length}"
        )
    if vision_metrics.vision_encoder_calls != 1:
        raise AssertionError(
            f"expected one vision call, got {vision_metrics.vision_encoder_calls}"
        )
    return SharedPrefixState(
        cache=cache,
        prefix_ids=prefix_ids,
        prefix_position_ids=prefix_position_ids,
        prefix_length=prefix_length,
        children=children,
        prefix_split=split,
        prefix_next_logits=output.logits[:, -1, :].detach(),
        prefill_seconds=elapsed,
        vision_metrics=vision_metrics,
        cache_bytes=cache_nbytes(cache),
    )
