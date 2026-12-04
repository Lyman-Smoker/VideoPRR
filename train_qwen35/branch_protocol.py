"""Qwen3.5 Branch prompt, video and decoding protocol shared by GRPO and evaluation.

Prompts reproduce Qwen3.5 Branch-SFT (LLaMA-Factory ``qwen3_5_nothink``).
Evaluation video sampling and decoding reproduce what the Qwen2.5-VL Branch
checkpoints effectively received from ``evaluate_branch_sft.py``, so the two
backbones are scored on the same frames with the same sampler.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SFT_DEFAULT_SYSTEM = "You are a helpful assistant."
QWEN35_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")
EVAL_PROTOCOL = "qwen35_sft_template_qwen25_frames_v1"

# Byte-for-byte LLaMA-Factory ``qwen3_5_nothink`` rendering used by Qwen3.5
# Branch-SFT. The checkpoint's own template differs in two ways that matter:
# it trims message content (the SFT prompts end with "\n") and, with
# enable_thinking=False, prefills an empty <think></think> block, whereas the
# SFT targets generate "\n<think>\n...</think>" themselves.
QWEN35_SFT_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' }}"
    "{%- for item in message['content'] %}"
    "{%- if item['type'] == 'video' %}{{- '<|vision_start|><|video_pad|><|vision_end|>' }}"
    "{%- elif item['type'] == 'text' %}{{- item['text'] }}"
    "{%- else %}{{- raise_exception('unsupported content type: ' + item['type']) }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{{- '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)

# Qwen2.5-VL checkpoints are evaluated without a generation_config argument, so
# their generation_config.json (repetition_penalty=1.05) and Transformers 4.50
# defaults (top_k=50, top_p=1.0) apply on top of the explicit sampling args.
QWEN25_EFFECTIVE_DECODING = {"top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05}
# qwen-vl-utils bounds each frame by token counts times (patch * merge)^2;
# Qwen2.5-VL uses patch 14 and merge 2.
QWEN25_VIDEO_FACTOR = 28


def sft_messages(video: dict[str, Any], prompt: str, system_prompt: str = SFT_DEFAULT_SYSTEM) -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    messages.append({"role": "user", "content": [video, {"type": "text", "text": prompt}]})
    return messages


def eval_inputs(processor, video_path: str, prompt: str, *, fps: float, max_frames: int, max_pixels: int):
    """Qwen3.5 eval inputs on the frames and per-frame pixel window Qwen2.5-VL saw.

    Frames are decoded and resized by qwen-vl-utils exactly as in the Qwen2.5-VL
    evaluator (same frame count and indices); only the resize grid follows
    Qwen3.5's 32-pixel factor.
    """
    from qwen_vl_utils import process_vision_info
    from qwen_vl_utils.vision_process import VIDEO_MAX_TOKEN_NUM, VIDEO_MIN_TOKEN_NUM

    video = {
        "type": "video",
        "video": video_path,
        "fps": fps,
        "max_frames": max_frames,
        "min_pixels": VIDEO_MIN_TOKEN_NUM * QWEN25_VIDEO_FACTOR**2,
        "max_pixels": min(max_pixels, VIDEO_MAX_TOKEN_NUM * QWEN25_VIDEO_FACTOR**2),
    }
    messages = sft_messages(video, prompt)
    text = processor.apply_chat_template(
        messages, chat_template=QWEN35_SFT_CHAT_TEMPLATE, tokenize=False, add_generation_prompt=True
    )
    _, videos, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.video_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    frames, metadata = zip(*videos)
    return processor(
        text=[text],
        videos=list(frames),
        video_metadata=list(metadata),
        do_resize=False,
        return_tensors="pt",
        **video_kwargs,
    )


def require_protocol(output: Path) -> None:
    """Refuse to resume an output file written under another Qwen3.5 eval protocol.

    Error records carry no model output and therefore no protocol tag.
    """
    if not output.exists():
        return
    with output.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line) if line.strip() else {}
            if "output_text" in record and record.get("protocol") != EVAL_PROTOCOL:
                raise ValueError(
                    f"{output}:{line_number} was not written with protocol {EVAL_PROTOCOL}; "
                    "evaluate into a new output path"
                )


def eval_generation_kwargs(tokenizer) -> dict[str, Any]:
    return {
        **QWEN25_EFFECTIVE_DECODING,
        "eos_token_id": tokenizer.convert_tokens_to_ids(list(QWEN35_STOP_TOKENS)),
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
