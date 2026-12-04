"""Explicit suffix-prefill and greedy decoding from a shared HF prefix."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .prefix_state import SharedPrefixState, cache_nbytes, clone_cache


@dataclass
class ForkChildResult:
    output_token_ids: list[int]
    scores: list[Any]
    suffix_prefill_seconds: float
    decode_seconds: float
    fork_seconds: float
    child_cache_bytes_after_prompt: int
    score_probabilities_by_step: list[dict[str, float]] | None = None


@dataclass
class ForkGenerateResult:
    children: tuple[ForkChildResult, ...]
    suffix_prefill_seconds: float
    decode_seconds: float
    fork_seconds: float
    peak_child_cache_bytes: int


def _eos_ids(model, tokenizer) -> set[int]:
    value = model.generation_config.eos_token_id
    if value is None:
        value = tokenizer.eos_token_id
    if isinstance(value, int):
        return {value}
    return {int(token_id) for token_id in value}


def _score_token_ids(tokenizer) -> tuple[list[str], list[int]]:
    labels, token_ids = [], []
    for score in range(1, 6):
        encoded = tokenizer.encode(str(score), add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"score {score} is not a single token")
        labels.append(str(score))
        token_ids.append(int(encoded[0]))
    return labels, token_ids


def _score_probabilities(logits, labels: list[str], token_ids: list[int]):
    import torch

    values = torch.softmax(logits[token_ids].float(), dim=-1).detach().cpu().tolist()
    return dict(zip(labels, map(float, values)))


def _decode_position(length: int, rope_deltas):
    import torch

    base = torch.full(
        (1, 1, 1),
        length,
        dtype=torch.long,
        device=rope_deltas.device,
    )
    return (base + rope_deltas.view(1, 1, 1)).expand(3, 1, 1)


def generate_child(
    model,
    tokenizer,
    prefix_state: SharedPrefixState,
    child_index: int,
    max_new_tokens: int,
) -> ForkChildResult:
    """Physically fork a prefix cache, prefill one suffix, and decode at B=1."""

    import torch

    child = prefix_state.children[child_index]
    if child.suffix_ids.shape[1] == 0:
        raise ValueError("child suffix must not be empty")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fork_started = time.perf_counter()
    cache = clone_cache(prefix_state.cache)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fork_seconds = time.perf_counter() - fork_started

    full_prompt_length = int(child.input_ids.shape[1])
    suffix_length = int(child.suffix_ids.shape[1])
    attention_mask = torch.ones(
        (1, prefix_state.prefix_length + suffix_length),
        dtype=torch.long,
        device=child.suffix_ids.device,
    )
    model.model.rope_deltas = child.rope_deltas
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    suffix_started = time.perf_counter()
    with torch.inference_mode():
        output = model(
            input_ids=child.suffix_ids,
            attention_mask=attention_mask,
            position_ids=child.suffix_position_ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    suffix_seconds = time.perf_counter() - suffix_started
    cache = output.past_key_values
    if cache.get_seq_length() != full_prompt_length:
        raise AssertionError(
            f"child cache length {cache.get_seq_length()} != {full_prompt_length}"
        )
    prompt_cache_bytes = cache_nbytes(cache)

    eos_ids = _eos_ids(model, tokenizer)
    generated: list[int] = []
    scores: list[Any] = []
    logits = output.logits[:, -1, :]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_started = time.perf_counter()
    with torch.inference_mode():
        for step in range(max_new_tokens):
            scores.append(logits.detach())
            next_token = logits.argmax(dim=-1)
            token_id = int(next_token.item())
            generated.append(token_id)
            if token_id in eos_ids:
                break

            absolute_position = full_prompt_length + step
            attention_mask = torch.ones(
                (1, absolute_position + 1),
                dtype=torch.long,
                device=next_token.device,
            )
            output = model(
                input_ids=next_token[:, None],
                attention_mask=attention_mask,
                position_ids=_decode_position(absolute_position, child.rope_deltas),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = output.past_key_values
            logits = output.logits[:, -1, :]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - decode_started
    return ForkChildResult(
        output_token_ids=generated,
        scores=scores,
        suffix_prefill_seconds=suffix_seconds,
        decode_seconds=decode_seconds,
        fork_seconds=fork_seconds,
        child_cache_bytes_after_prompt=prompt_cache_bytes,
    )


def fork_generate(
    model,
    tokenizer,
    prefix_state: SharedPrefixState,
    max_new_tokens: int,
) -> ForkGenerateResult:
    children = tuple(
        generate_child(
            model,
            tokenizer,
            prefix_state,
            child_index,
            max_new_tokens,
        )
        for child_index in range(len(prefix_state.children))
    )
    return ForkGenerateResult(
        children=children,
        suffix_prefill_seconds=sum(child.suffix_prefill_seconds for child in children),
        decode_seconds=sum(child.decode_seconds for child in children),
        fork_seconds=sum(child.fork_seconds for child in children),
        peak_child_cache_bytes=max(
            child.child_cache_bytes_after_prompt for child in children
        ),
    )


def fork_generate_batched(
    model,
    tokenizer,
    prefix_state: SharedPrefixState,
    max_new_tokens: int,
) -> ForkGenerateResult:
    """Physically repeat prefix KV and decode all children as one static batch."""

    import torch

    batch_size = len(prefix_state.children)
    suffix_lengths = [
        int(child.suffix_ids.shape[1]) for child in prefix_state.children
    ]
    max_suffix = max(suffix_lengths)
    pad_token_id = int(tokenizer.pad_token_id)

    suffix_ids = torch.full(
        (batch_size, max_suffix),
        pad_token_id,
        dtype=prefix_state.children[0].suffix_ids.dtype,
        device=prefix_state.children[0].suffix_ids.device,
    )
    suffix_mask = torch.zeros(
        (batch_size, max_suffix),
        dtype=torch.long,
        device=suffix_ids.device,
    )
    suffix_positions = torch.zeros(
        (3, batch_size, max_suffix),
        dtype=torch.long,
        device=suffix_ids.device,
    )
    for row, (child, length) in enumerate(zip(prefix_state.children, suffix_lengths)):
        suffix_ids[row, :length] = child.suffix_ids[0]
        suffix_mask[row, :length] = 1
        suffix_positions[:, row, :length] = child.suffix_position_ids[:, 0]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fork_started = time.perf_counter()
    cache = clone_cache(prefix_state.cache)
    cache.batch_repeat_interleave(batch_size)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fork_seconds = time.perf_counter() - fork_started

    attention_mask = torch.cat(
        [
            torch.ones(
                (batch_size, prefix_state.prefix_length),
                dtype=torch.long,
                device=suffix_ids.device,
            ),
            suffix_mask,
        ],
        dim=1,
    )
    rope_deltas = torch.cat(
        [child.rope_deltas for child in prefix_state.children], dim=0
    )
    model.model.rope_deltas = rope_deltas
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    suffix_started = time.perf_counter()
    with torch.inference_mode():
        output = model(
            input_ids=suffix_ids,
            attention_mask=attention_mask,
            position_ids=suffix_positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=0,
            return_dict=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    suffix_seconds = time.perf_counter() - suffix_started
    cache = output.past_key_values
    expected_cache_length = prefix_state.prefix_length + max_suffix
    if cache.get_seq_length() != expected_cache_length:
        raise AssertionError(
            f"batched cache length {cache.get_seq_length()} != {expected_cache_length}"
        )
    prompt_cache_bytes = cache_nbytes(cache)
    logits = torch.stack(
        [
            output.logits[row, length - 1, :]
            for row, length in enumerate(suffix_lengths)
        ],
        dim=0,
    )

    eos_ids = _eos_ids(model, tokenizer)
    generated: list[list[int]] = [[] for _ in range(batch_size)]
    scores: list[list[Any]] = [[] for _ in range(batch_size)]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=suffix_ids.device)
    full_lengths = torch.tensor(
        [int(child.input_ids.shape[1]) for child in prefix_state.children],
        dtype=torch.long,
        device=suffix_ids.device,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_started = time.perf_counter()
    with torch.inference_mode():
        for step in range(max_new_tokens):
            next_tokens = logits.argmax(dim=-1)
            for row in range(batch_size):
                if finished[row]:
                    continue
                scores[row].append(logits[row : row + 1].detach())
                token_id = int(next_tokens[row].item())
                generated[row].append(token_id)
                if token_id in eos_ids:
                    finished[row] = True
            if bool(finished.all()):
                break

            active = ~finished
            feed_tokens = next_tokens.masked_fill(finished, pad_token_id)
            attention_mask = torch.cat(
                [attention_mask, active.to(torch.long)[:, None]], dim=1
            )
            logical_positions = full_lengths + step
            position_ids = (
                logical_positions.view(1, batch_size, 1)
                + rope_deltas.view(1, batch_size, 1)
            ).expand(3, batch_size, 1)
            position_ids = position_ids.masked_fill(
                finished.view(1, batch_size, 1), 0
            )
            output = model(
                input_ids=feed_tokens[:, None],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = output.past_key_values
            logits = output.logits[:, -1, :]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - decode_started
    children = tuple(
        ForkChildResult(
            output_token_ids=generated[row],
            scores=scores[row],
            suffix_prefill_seconds=suffix_seconds / batch_size,
            decode_seconds=decode_seconds / batch_size,
            fork_seconds=fork_seconds / batch_size,
            child_cache_bytes_after_prompt=prompt_cache_bytes,
        )
        for row in range(batch_size)
    )
    return ForkGenerateResult(
        children=children,
        suffix_prefill_seconds=suffix_seconds,
        decode_seconds=decode_seconds,
        fork_seconds=fork_seconds,
        peak_child_cache_bytes=prompt_cache_bytes,
    )


def _merge_prefix_caches(prefix_states: list[SharedPrefixState], repeats: int):
    """Right-pad variable-length prefix KV and concatenate batch rows."""

    import copy
    import torch

    if not prefix_states:
        raise ValueError("prefix_states must not be empty")
    max_prefix = max(state.prefix_length for state in prefix_states)
    merged = copy.deepcopy(prefix_states[0].cache)
    for layer_index, target_layer in enumerate(merged.layers):
        key_rows, value_rows = [], []
        for state in prefix_states:
            source = state.cache.layers[layer_index]
            pad = max_prefix - state.prefix_length
            keys = source.keys
            values = source.values
            if pad:
                keys = torch.cat(
                    [
                        keys,
                        torch.zeros(
                            (*keys.shape[:-2], pad, keys.shape[-1]),
                            dtype=keys.dtype,
                            device=keys.device,
                        ),
                    ],
                    dim=-2,
                )
                values = torch.cat(
                    [
                        values,
                        torch.zeros(
                            (*values.shape[:-2], pad, values.shape[-1]),
                            dtype=values.dtype,
                            device=values.device,
                        ),
                    ],
                    dim=-2,
                )
            key_rows.append(keys.repeat_interleave(repeats, dim=0))
            value_rows.append(values.repeat_interleave(repeats, dim=0))
        target_layer.keys = torch.cat(key_rows, dim=0)
        target_layer.values = torch.cat(value_rows, dim=0)
        target_layer.is_initialized = True
    return merged, max_prefix


def fork_generate_multi_batched(
    model,
    tokenizer,
    prefix_states: list[SharedPrefixState],
    max_new_tokens: int,
) -> ForkGenerateResult:
    """Batch three children from each of multiple variable-length video prefixes."""

    import torch

    children_per_video = len(prefix_states[0].children)
    if any(len(state.children) != children_per_video for state in prefix_states):
        raise ValueError("all prefix states must have the same child count")
    flat_children = [
        child for state in prefix_states for child in state.children
    ]
    batch_size = len(flat_children)
    suffix_lengths = [int(child.suffix_ids.shape[1]) for child in flat_children]
    max_suffix = max(suffix_lengths)
    pad_token_id = int(tokenizer.pad_token_id)
    device = flat_children[0].suffix_ids.device

    suffix_ids = torch.full(
        (batch_size, max_suffix),
        pad_token_id,
        dtype=flat_children[0].suffix_ids.dtype,
        device=device,
    )
    suffix_mask = torch.zeros(
        (batch_size, max_suffix), dtype=torch.long, device=device
    )
    suffix_positions = torch.zeros(
        (3, batch_size, max_suffix), dtype=torch.long, device=device
    )
    for row, (child, length) in enumerate(zip(flat_children, suffix_lengths)):
        suffix_ids[row, :length] = child.suffix_ids[0]
        suffix_mask[row, :length] = 1
        suffix_positions[:, row, :length] = child.suffix_position_ids[:, 0]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fork_started = time.perf_counter()
    cache, max_prefix = _merge_prefix_caches(prefix_states, children_per_video)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fork_seconds = time.perf_counter() - fork_started

    prefix_mask_rows = []
    for state in prefix_states:
        mask = torch.zeros(
            (children_per_video, max_prefix), dtype=torch.long, device=device
        )
        mask[:, : state.prefix_length] = 1
        prefix_mask_rows.append(mask)
    attention_mask = torch.cat(
        [torch.cat(prefix_mask_rows, dim=0), suffix_mask], dim=1
    )
    rope_deltas = torch.cat(
        [child.rope_deltas for child in flat_children], dim=0
    )
    model.model.rope_deltas = rope_deltas
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    suffix_started = time.perf_counter()
    with torch.inference_mode():
        model_output = model.model(
            input_ids=suffix_ids,
            attention_mask=attention_mask,
            position_ids=suffix_positions,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        selected_hidden = torch.stack(
            [
                model_output.last_hidden_state[row, length - 1, :]
                for row, length in enumerate(suffix_lengths)
            ],
            dim=0,
        )
        logits = model.lm_head(selected_hidden)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    suffix_seconds = time.perf_counter() - suffix_started
    cache = model_output.past_key_values
    expected_cache_length = max_prefix + max_suffix
    if cache.get_seq_length() != expected_cache_length:
        raise AssertionError(
            f"multi cache length {cache.get_seq_length()} != {expected_cache_length}"
        )
    prompt_cache_bytes = cache_nbytes(cache)

    eos_ids = _eos_ids(model, tokenizer)
    score_labels, score_ids = _score_token_ids(tokenizer)
    generated: list[list[int]] = [[] for _ in range(batch_size)]
    probabilities: list[list[dict[str, float]]] = [
        [] for _ in range(batch_size)
    ]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    full_lengths = torch.tensor(
        [int(child.input_ids.shape[1]) for child in flat_children],
        dtype=torch.long,
        device=device,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_started = time.perf_counter()
    with torch.inference_mode():
        for step in range(max_new_tokens):
            next_tokens = logits.argmax(dim=-1)
            for row in range(batch_size):
                if finished[row]:
                    continue
                probabilities[row].append(
                    _score_probabilities(logits[row], score_labels, score_ids)
                )
                token_id = int(next_tokens[row].item())
                generated[row].append(token_id)
                if token_id in eos_ids:
                    finished[row] = True
            if bool(finished.all()):
                break

            active = ~finished
            feed_tokens = next_tokens.masked_fill(finished, pad_token_id)
            attention_mask = torch.cat(
                [attention_mask, active.to(torch.long)[:, None]], dim=1
            )
            logical_positions = full_lengths + step
            position_ids = (
                logical_positions.view(1, batch_size, 1)
                + rope_deltas.view(1, batch_size, 1)
            ).expand(3, batch_size, 1)
            position_ids = position_ids.masked_fill(
                finished.view(1, batch_size, 1), 0
            )
            output = model(
                input_ids=feed_tokens[:, None],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = output.past_key_values
            logits = output.logits[:, -1, :]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - decode_started
    children = tuple(
        ForkChildResult(
            output_token_ids=generated[row],
            scores=[],
            suffix_prefill_seconds=suffix_seconds / batch_size,
            decode_seconds=decode_seconds / batch_size,
            fork_seconds=fork_seconds / batch_size,
            child_cache_bytes_after_prompt=prompt_cache_bytes,
            score_probabilities_by_step=probabilities[row],
        )
        for row in range(batch_size)
    )
    return ForkGenerateResult(
        children=children,
        suffix_prefill_seconds=suffix_seconds,
        decode_seconds=decode_seconds,
        fork_seconds=fork_seconds,
        peak_child_cache_bytes=prompt_cache_bytes,
    )
