"""Request-local video preprocessing and vision-feature reuse."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence


@dataclass(frozen=True)
class VisualCacheKey:
    video_sha256: str
    fps: float
    max_frames: int
    max_pixels: int
    model_revision: str
    dtype: str
    frame_indices: tuple[int, ...] = ()

    @classmethod
    def from_video(
        cls,
        video_path: Path,
        *,
        fps: float,
        max_frames: int,
        max_pixels: int,
        model_revision: str,
        dtype: str,
        frame_indices: Sequence[int] = (),
    ) -> "VisualCacheKey":
        digest = hashlib.sha256()
        with video_path.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
        return cls(
            video_sha256=digest.hexdigest(),
            fps=float(fps),
            max_frames=int(max_frames),
            max_pixels=int(max_pixels),
            model_revision=str(model_revision),
            dtype=str(dtype),
            frame_indices=tuple(map(int, frame_indices)),
        )

    def stable_digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class VisualReuseMetrics:
    vision_encoder_calls: int = 0
    encoded_videos: int = 0
    vision_encoder_seconds: float = 0.0
    cache_hits: int = 0
    reused_feature_copies: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@contextmanager
def measure_video_feature_calls(
    model,
    metrics: VisualReuseMetrics | None = None,
) -> Iterator[VisualReuseMetrics]:
    """Measure the unchanged model's vision-feature calls."""

    import torch

    state = metrics or VisualReuseMetrics()
    if hasattr(model.model, "get_video_features"):
        target = model.model
        attribute = "get_video_features"
    else:
        target = model.visual
        attribute = "forward"
    original = getattr(target, attribute)

    def measured(*args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = original(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        state.vision_encoder_seconds += time.perf_counter() - started
        state.vision_encoder_calls += 1
        grid = kwargs.get("video_grid_thw", kwargs.get("grid_thw"))
        if grid is None and len(args) > 1:
            grid = args[1]
        state.encoded_videos += int(grid.shape[0]) if grid is not None else 1
        return result

    setattr(target, attribute, measured)
    try:
        yield state
    finally:
        setattr(target, attribute, original)


def _expand_video_placeholder(processor, text: str, video_grid_thw) -> str:
    vision_processor = getattr(processor, "video_processor", processor.image_processor)
    merge_length = vision_processor.merge_size**2
    expanded = text
    grid_index = 0
    while processor.video_token in expanded:
        if grid_index >= len(video_grid_thw):
            raise ValueError("more video placeholders than video grids")
        count = int(video_grid_thw[grid_index].prod().item()) // merge_length
        expanded = expanded.replace(
            processor.video_token,
            "<|placeholder|>" * count,
            1,
        )
        grid_index += 1
    if grid_index != len(video_grid_thw):
        raise ValueError("more video grids than video placeholders")
    return expanded.replace("<|placeholder|>", processor.video_token)


def build_reused_video_inputs(
    processor,
    rendered_texts: Sequence[str],
    single_video_inputs,
):
    """Build one unpadded model input per branch around shared video tensors.

    ``single_video_inputs`` must come from one normal processor invocation. Its
    processed video tensor and grid metadata are shared by object identity
    across all returned rows; only text tokenization is repeated.
    """

    import torch
    from transformers.feature_extraction_utils import BatchFeature

    video_grid = single_video_inputs["video_grid_thw"]
    if len(video_grid) != 1:
        raise ValueError(f"expected exactly one preprocessed video, got {len(video_grid)}")

    shared_names = ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")
    missing = [name for name in shared_names if name not in single_video_inputs]
    if missing:
        raise KeyError(f"single_video_inputs missing {missing}")

    rows = []
    for rendered in rendered_texts:
        expanded = _expand_video_placeholder(processor, rendered, video_grid)
        text_inputs = processor.tokenizer(
            [expanded],
            padding=True,
            return_tensors="pt",
        )
        data = dict(text_inputs)
        if hasattr(processor, "create_mm_token_type_ids"):
            mm_types = processor.create_mm_token_type_ids(text_inputs["input_ids"].tolist())
            data["mm_token_type_ids"] = torch.tensor(mm_types, dtype=torch.long)
        for name in shared_names:
            data[name] = single_video_inputs[name]

        video_token_id = getattr(
            processor,
            "video_token_id",
            processor.tokenizer.convert_tokens_to_ids(processor.video_token),
        )
        video_tokens = int((data["input_ids"] == video_token_id).sum().item())
        vision_processor = getattr(processor, "video_processor", processor.image_processor)
        expected_tokens = int(video_grid[0].prod().item()) // (
            vision_processor.merge_size**2
        )
        if video_tokens != expected_tokens:
            raise AssertionError(
                f"video token count mismatch: tokens={video_tokens}, expected={expected_tokens}"
            )
        rows.append(BatchFeature(data=data))
    return rows


def move_shared_inputs_to_device(rows, device: str):
    """Move rows to a device while preserving shared tensor storage."""

    from transformers.feature_extraction_utils import BatchFeature

    moved_by_identity: dict[int, Any] = {}
    moved_rows = []
    for row in rows:
        data = {}
        for name, value in row.items():
            if hasattr(value, "to"):
                identity = id(value)
                if identity not in moved_by_identity:
                    moved_by_identity[identity] = value.to(device)
                data[name] = moved_by_identity[identity]
            else:
                data[name] = value
        moved_rows.append(BatchFeature(data=data))
    return moved_rows


def stack_reused_video_inputs(rows, pad_token_id: int):
    """Left-pad branch rows and retain a single physical video tensor."""

    import torch
    from transformers.feature_extraction_utils import BatchFeature

    if not rows:
        raise ValueError("rows must not be empty")
    widths = [int(row["input_ids"].shape[1]) for row in rows]
    max_width = max(widths)

    def left_pad(value, width: int, fill: int):
        amount = max_width - width
        if amount == 0:
            return value
        padding = torch.full(
            (value.shape[0], amount),
            fill,
            dtype=value.dtype,
            device=value.device,
        )
        return torch.cat((padding, value), dim=1)

    input_ids = []
    attention_masks = []
    mm_types = []
    for row, width in zip(rows, widths):
        if "attention_mask" in row:
            attention = row["attention_mask"]
        else:
            attention = torch.ones_like(row["input_ids"])
        input_ids.append(left_pad(row["input_ids"], width, int(pad_token_id)))
        attention_masks.append(left_pad(attention, width, 0))
        if "mm_token_type_ids" in row:
            mm_types.append(left_pad(row["mm_token_type_ids"], width, 0))

    first = rows[0]
    copies = len(rows)
    second_per_grid = first["second_per_grid_ts"]
    if hasattr(second_per_grid, "repeat"):
        second_per_grid = second_per_grid.repeat(copies)
    else:
        second_per_grid = list(second_per_grid) * copies
    data = {
        "input_ids": torch.cat(input_ids, dim=0),
        "attention_mask": torch.cat(attention_masks, dim=0),
        "pixel_values_videos": first["pixel_values_videos"],
        "video_grid_thw": first["video_grid_thw"].repeat(copies, 1),
        "second_per_grid_ts": second_per_grid,
    }
    if mm_types:
        data["mm_token_type_ids"] = torch.cat(mm_types, dim=0)
    return BatchFeature(data=data)


def stack_video_fanout_groups(groups, pad_token_id: int):
    """Stack multiple videos, each with one preprocessed tensor and N children."""

    import torch
    from transformers.feature_extraction_utils import BatchFeature

    if not groups or any(not group for group in groups):
        raise ValueError("groups must contain at least one non-empty group")
    rows = [row for group in groups for row in group]
    widths = [int(row["input_ids"].shape[1]) for row in rows]
    max_width = max(widths)

    def left_pad(value, width: int, fill: int):
        amount = max_width - width
        if amount == 0:
            return value
        padding = torch.full(
            (value.shape[0], amount),
            fill,
            dtype=value.dtype,
            device=value.device,
        )
        return torch.cat((padding, value), dim=1)

    input_ids, attention_masks, mm_types = [], [], []
    for row, width in zip(rows, widths):
        input_ids.append(left_pad(row["input_ids"], width, int(pad_token_id)))
        attention_masks.append(left_pad(row["attention_mask"], width, 0))
        if "mm_token_type_ids" in row:
            mm_types.append(left_pad(row["mm_token_type_ids"], width, 0))

    source_grids = torch.cat([group[0]["video_grid_thw"] for group in groups], dim=0)
    decoder_grids = torch.cat(
        [
            group[0]["video_grid_thw"].repeat(len(group), 1)
            for group in groups
        ],
        dim=0,
    )
    pixels = torch.cat([group[0]["pixel_values_videos"] for group in groups], dim=0)
    seconds = []
    for group in groups:
        value = group[0]["second_per_grid_ts"]
        if hasattr(value, "detach"):
            value = value.detach().cpu().tolist()
        seconds.extend(list(value) * len(group))
    data = {
        "input_ids": torch.cat(input_ids, dim=0),
        "attention_mask": torch.cat(attention_masks, dim=0),
        "pixel_values_videos": pixels,
        "video_grid_thw": decoder_grids,
        "second_per_grid_ts": seconds,
    }
    if mm_types:
        data["mm_token_type_ids"] = torch.cat(mm_types, dim=0)
    return BatchFeature(data=data), source_grids


@contextmanager
def fanout_video_features(
    model,
    source_video_grid_thw,
    repeat_counts: Sequence[int],
    metrics: VisualReuseMetrics | None = None,
) -> Iterator[VisualReuseMetrics]:
    """Encode each source video once and repeat features in child order."""

    import torch

    state = metrics or VisualReuseMetrics()
    if len(source_video_grid_thw) != len(repeat_counts):
        raise ValueError("repeat_counts must match source videos")
    modern_api = hasattr(model.model, "get_video_features")
    if modern_api:
        target = model.model
        attribute = "get_video_features"
    else:
        target = model.visual
        attribute = "forward"
    original = getattr(target, attribute)

    def time_call(function, *args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = function(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        state.vision_encoder_seconds += time.perf_counter() - started
        state.vision_encoder_calls += 1
        state.encoded_videos += len(source_video_grid_thw)
        return result

    def modern(pixel_values_videos, video_grid_thw=None, **kwargs):
        output = time_call(
            original,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=source_video_grid_thw,
            **kwargs,
        )
        features = tuple(output.pooler_output)
        if len(features) != len(repeat_counts):
            raise AssertionError("vision output count does not match source videos")
        result = copy.copy(output)
        result.pooler_output = tuple(
            feature
            for feature, repeat in zip(features, repeat_counts)
            for _ in range(repeat)
        )
        state.reused_feature_copies += sum(repeat_counts) - len(repeat_counts)
        return result

    def legacy(hidden_states, grid_thw=None, **kwargs):
        features = time_call(
            original,
            hidden_states,
            grid_thw=source_video_grid_thw,
            **kwargs,
        )
        merge = model.visual.spatial_merge_size**2
        split_sizes = (source_video_grid_thw.prod(-1) // merge).tolist()
        split = torch.split(features, split_sizes)
        state.reused_feature_copies += sum(repeat_counts) - len(repeat_counts)
        return torch.cat(
            [
                feature
                for feature, repeat in zip(split, repeat_counts)
                for _ in range(repeat)
            ],
            dim=0,
        )

    setattr(target, attribute, modern if modern_api else legacy)
    try:
        yield state
    finally:
        setattr(target, attribute, original)


@contextmanager
def request_local_video_feature_cache(
    model,
    metrics: VisualReuseMetrics | None = None,
) -> Iterator[VisualReuseMetrics]:
    """Cache one vision-encoder result and fan it out to requested grids."""

    import torch

    state = metrics or VisualReuseMetrics()
    modern_api = hasattr(model.model, "get_video_features")
    if modern_api:
        target = model.model
        attribute = "get_video_features"
    else:
        target = model.visual
        attribute = "forward"
    original = getattr(target, attribute)
    cached_output = None

    def cached_modern(pixel_values_videos, video_grid_thw=None, **kwargs):
        nonlocal cached_output
        if video_grid_thw is None:
            raise ValueError("video_grid_thw is required for visual reuse")
        copies = int(video_grid_thw.shape[0])
        if cached_output is None:
            source_grid = video_grid_thw[:1]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            cached_output = original(
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=source_grid,
                **kwargs,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            state.vision_encoder_seconds += time.perf_counter() - started
            state.vision_encoder_calls += 1
            state.encoded_videos += 1
        else:
            state.cache_hits += 1

        base = tuple(cached_output.pooler_output)
        if len(base) != 1:
            raise AssertionError(f"expected one cached video feature, got {len(base)}")
        state.reused_feature_copies += max(0, copies - 1)
        result = copy.copy(cached_output)
        result.pooler_output = base * copies
        return result

    def cached_legacy(hidden_states, grid_thw=None, **kwargs):
        nonlocal cached_output
        if grid_thw is None:
            raise ValueError("grid_thw is required for visual reuse")
        copies = int(grid_thw.shape[0])
        if cached_output is None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            cached_output = original(hidden_states, grid_thw=grid_thw[:1], **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            state.vision_encoder_seconds += time.perf_counter() - started
            state.vision_encoder_calls += 1
            state.encoded_videos += 1
        else:
            state.cache_hits += 1
        state.reused_feature_copies += max(0, copies - 1)
        return torch.cat([cached_output] * copies, dim=0)

    setattr(target, attribute, cached_modern if modern_api else cached_legacy)
    try:
        yield state
    finally:
        setattr(target, attribute, original)
