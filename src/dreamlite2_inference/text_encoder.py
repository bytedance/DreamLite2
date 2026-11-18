# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training-aligned Qwen3.5 text encoding."""

from __future__ import annotations

from typing import Any

import torch

from .constants import (
    QWEN_DROP_INDEX,
    QWEN_EDIT_DROP_INDEX,
    QWEN_EDIT_TEXT_ONLY_TEMPLATE,
    QWEN_T2I_TEMPLATE,
    TEXT_MAX_LENGTH,
)


def load_qwen(
    model_path: str,
    device: str,
    dtype: torch.dtype,
    local_files_only: bool = True,
) -> tuple[Any, Any]:
    """Load the tokenizer and exact Qwen3.5 conditional-generation model."""

    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model_class = getattr(
        transformers,
        "Qwen3_5ForConditionalGeneration",
        None,
    )
    if model_class is None:
        model_class = getattr(
            transformers,
            "AutoModelForImageTextToText",
            None,
        )
    if model_class is None:
        raise RuntimeError(
            "This Transformers installation does not provide "
            "Qwen3_5ForConditionalGeneration. Install transformers==5.18.0 "
            "or another release that explicitly includes Qwen3.5 support."
        )
    text_encoder = model_class.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    text_encoder = text_encoder.to(device).requires_grad_(False).eval()
    return tokenizer, text_encoder


def hidden_size(text_encoder: Any) -> int:
    config = text_encoder.config
    value = getattr(config, "hidden_size", None)
    if value is None:
        value = getattr(getattr(config, "text_config", None), "hidden_size", None)
    if value is None:
        raise AttributeError(f"Cannot infer hidden size from {type(config).__name__}")
    return int(value)


@torch.no_grad()
def _encode_text_prompts(
    prompts: list[str],
    tokenizer: Any,
    text_encoder: Any,
    device: str,
    dtype: torch.dtype,
    *,
    template: str,
    drop_index: int,
    allow_empty: bool,
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one training template, its fixed prefix drop, and right padding."""

    rendered = [template.format(prompt) for prompt in prompts]
    tokenizer.padding_side = "right"
    encoded = tokenizer(
        text=rendered,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    backbone = getattr(text_encoder, "model", None)
    if backbone is not None:
        hidden_states = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=None,
            image_grid_thw=None,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )[0]
    else:
        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=None,
            image_grid_thw=None,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = output.hidden_states[-1]

    valid_lengths = attention_mask.bool().sum(dim=1)
    selected = hidden_states[attention_mask.bool()]
    splits = torch.split(selected, valid_lengths.tolist(), dim=0)
    splits = [embedding[drop_index:] for embedding in splits]
    if any(embedding.shape[0] == 0 for embedding in splits) and not allow_empty:
        raise RuntimeError("A prompt became empty after dropping the Qwen prefix")

    normalized_splits: list[tuple[torch.Tensor, bool]] = []
    for embedding in splits:
        is_empty = embedding.shape[0] == 0
        if is_empty:
            embedding = hidden_states.new_zeros((1, hidden_states.shape[-1]))
        normalized_splits.append((embedding, is_empty))

    max_length = max(embedding.shape[0] for embedding, _ in normalized_splits)
    embeddings = hidden_states.new_zeros(
        (len(normalized_splits), max_length, hidden_states.shape[-1])
    )
    masks = torch.zeros(
        (len(normalized_splits), max_length),
        dtype=torch.long,
        device=device,
    )
    for index, (embedding, is_empty) in enumerate(normalized_splits):
        length = embedding.shape[0]
        embeddings[index, :length] = embedding
        if not is_empty:
            masks[index, :length] = 1
    return embeddings.to(dtype=dtype), masks


def encode_prompts(
    prompts: list[str],
    tokenizer: Any,
    text_encoder: Any,
    device: str,
    dtype: torch.dtype,
    max_length: int | None = TEXT_MAX_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ordinary T2I prompts with the training-aligned contract."""

    return _encode_text_prompts(
        prompts,
        tokenizer,
        text_encoder,
        device,
        dtype,
        template=QWEN_T2I_TEMPLATE,
        drop_index=QWEN_DROP_INDEX,
        allow_empty=False,
        max_length=TEXT_MAX_LENGTH if max_length is None else max_length,
    )


def encode_edit_prompts(
    prompts: list[str],
    tokenizer: Any,
    text_encoder: Any,
    device: str,
    dtype: torch.dtype,
    max_length: int | None = TEXT_MAX_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode text-only Edit conditions; source pixels use ``ref_latents``."""

    return _encode_text_prompts(
        prompts,
        tokenizer,
        text_encoder,
        device,
        dtype,
        template=QWEN_EDIT_TEXT_ONLY_TEMPLATE,
        drop_index=QWEN_EDIT_DROP_INDEX,
        allow_empty=True,
        max_length=TEXT_MAX_LENGTH if max_length is None else max_length,
    )
