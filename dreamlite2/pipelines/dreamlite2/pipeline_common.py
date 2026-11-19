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

"""Shared DreamLite2 loading, conditioning, scheduling, and CLI helpers."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image, ImageOps
from safetensors.torch import load_file

from ...models import DreamLite2Transformer2DModel


QWEN_T2I_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
QWEN_DROP_INDEX = 34
QWEN_EDIT_TEXT_ONLY_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, "
    "texture, objects, background), then explain how the user's text "
    "instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
QWEN_EDIT_DROP_INDEX = 64
TEXT_MAX_LENGTH = 300

VAE_SCALE_FACTOR = 8
TIME_SHIFT_BASE_IMAGE_SEQ_LEN = 256
TIME_SHIFT_MAX_IMAGE_SEQ_LEN = 4096
TIME_SHIFT_BASE = 0.5
TIME_SHIFT_MAX = 1.15


FIBO2_NATIVE_SCHEDULE = "fibo2_native"
DMD_CONFIG_SCHEDULE = "dmd_config"
DMD5_CONFIG_SCHEDULE = DMD_CONFIG_SCHEDULE


def calculate_time_shift_mu(
    image_seq_len: int,
    base_image_seq_len: int = TIME_SHIFT_BASE_IMAGE_SEQ_LEN,
    max_image_seq_len: int = TIME_SHIFT_MAX_IMAGE_SEQ_LEN,
    base_shift: float = TIME_SHIFT_BASE,
    max_shift: float = TIME_SHIFT_MAX,
) -> float:
    slope = (max_shift - base_shift) / (max_image_seq_len - base_image_seq_len)
    intercept = base_shift - slope * base_image_seq_len
    return float(image_seq_len * slope + intercept)


def build_scheduler(
    dynamic_time_shift: bool = True,
    *,
    rollout_schedule: str = "student_default",
    fibo_scheduler_path: str | Path | None = None,
) -> FlowMatchEulerDiscreteScheduler:
    """Construct the scheduler used by the reference benchmark command.

    ``fibo2_native`` loads Fibo-2.0's own scheduler config, exactly like the
    benchmark launcher does. Every other schedule keeps the training-aligned
    Student scheduler built from DreamLite2 constants.
    """

    if rollout_schedule == FIBO2_NATIVE_SCHEDULE:
        if fibo_scheduler_path is None:
            raise ValueError(
                "fibo2_native requires the Fibo-2.0 root directory via "
                "fibo_scheduler_path"
            )
        scheduler_root = Path(fibo_scheduler_path).expanduser().resolve()
        config_path = scheduler_root / "scheduler" / "scheduler_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Fibo scheduler config does not exist: {config_path}"
            )
        return FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(scheduler_root),
            subfolder="scheduler",
            local_files_only=True,
        )

    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        use_dynamic_shifting=dynamic_time_shift,
        base_image_seq_len=TIME_SHIFT_BASE_IMAGE_SEQ_LEN,
        max_image_seq_len=TIME_SHIFT_MAX_IMAGE_SEQ_LEN,
        base_shift=TIME_SHIFT_BASE,
        max_shift=TIME_SHIFT_MAX,
        time_shift_type="exponential",
    )


def _pad_condition(
    embedding: torch.Tensor,
    mask: torch.Tensor,
    target_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    current = embedding.shape[1]
    if current == target_length:
        return embedding, mask
    pad = target_length - current
    return (
        torch.cat(
            [
                embedding,
                embedding.new_zeros((embedding.shape[0], pad, embedding.shape[2])),
            ],
            dim=1,
        ),
        torch.cat(
            [
                mask,
                mask.new_zeros((mask.shape[0], pad)),
            ],
            dim=1,
        ),
    )


def _configure_sampling_timesteps(
    scheduler: FlowMatchEulerDiscreteScheduler,
    *,
    num_steps: int,
    height: int,
    width: int,
    latent_height: int,
    latent_width: int,
    vae_scale_factor: int,
    rollout_schedule: str,
    device: str,
    dmd_config: DMDConfig | None = None,
) -> None:
    if rollout_schedule == DMD_CONFIG_SCHEDULE:
        if dmd_config is None:
            raise ValueError("DMD sampling requires its training config")
        if num_steps != dmd_config.steps:
            raise ValueError(
                f"DMD requires {dmd_config.steps} steps, got {num_steps}"
            )
        if dmd_config.sigma_schedule != "linear":
            raise ValueError(
                "DMD sampling only supports sigma_schedule='linear', got "
                f"{dmd_config.sigma_schedule!r}"
            )
        # Match the production benchmark exactly: build the linear grid in
        # NumPy float32, then apply the same exponential time shift.
        token_count = latent_height * latent_width // 4
        mu = calculate_time_shift_mu(token_count)
        sigmas_np = np.linspace(
            dmd_config.sigma_max,
            dmd_config.sigma_min,
            dmd_config.steps,
        ).astype(np.float32)
        if dmd_config.use_time_shift:
            multiplier = float(np.exp(mu))
            sigmas_np = multiplier / (multiplier + (1.0 / sigmas_np - 1.0))
        sigmas = torch.from_numpy(sigmas_np)
        scheduler.set_timesteps(
            sigmas=sigmas.tolist(),
            device=device,
        )
        scheduler._dmd_shift_mu = mu
        scheduler._dmd_sigmas = sigmas
        return
    if rollout_schedule == FIBO2_NATIVE_SCHEDULE:
        # Fibo-2.0 consumes one token per f16 latent location while DreamLite
        # operates on f8 latents, so the teacher grid gains one spatial factor
        # of two. The benchmark uses the same explicit sigma grid and mu.
        patchified_factor = int(vae_scale_factor) * 2
        if (
            patchified_factor <= 0
            or height % patchified_factor
            or width % patchified_factor
        ):
            raise ValueError(
                "fibo2_native height/width must be divisible by "
                f"{patchified_factor}: {height}x{width}"
            )
        image_seq_len = (height // patchified_factor) * (
            width // patchified_factor
        )
        mu = calculate_time_shift_mu(
            image_seq_len,
            int(scheduler.config.get("base_image_seq_len", 256)),
            int(scheduler.config.get("max_image_seq_len", 4096)),
            float(scheduler.config.get("base_shift", 0.5)),
            float(scheduler.config.get("max_shift", 1.15)),
        )
        sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
        if bool(scheduler.config.get("use_flow_sigmas", False)):
            scheduler.set_timesteps(num_steps, device=device, mu=mu)
        else:
            scheduler.set_timesteps(
                sigmas=sigmas.tolist(),
                device=device,
                mu=mu,
            )
        scheduler.set_begin_index(0)
        return
    if rollout_schedule != "student_default":
        raise ValueError(f"Unsupported rollout schedule: {rollout_schedule}")

    timestep_kwargs: dict[str, Any] = {}
    if bool(scheduler.config.get("use_dynamic_shifting", False)):
        image_seq_len = latent_height * latent_width // 4
        timestep_kwargs["mu"] = calculate_time_shift_mu(
            image_seq_len,
            int(scheduler.config.get("base_image_seq_len", 256)),
            int(scheduler.config.get("max_image_seq_len", 4096)),
            float(scheduler.config.get("base_shift", 0.5)),
            float(scheduler.config.get("max_shift", 1.15)),
        )
    scheduler.set_timesteps(num_steps, device=device, **timestep_kwargs)


def _decode_latents(
    vae: Any,
    latents: torch.Tensor,
    dtype: torch.dtype,
) -> list[Image.Image]:
    shift = float(vae.config.get("shift_factor", 0.0) or 0.0)
    scale = float(vae.config.get("scaling_factor", 1.0) or 1.0)
    decoded = vae.decode(
        (latents / scale + shift).to(dtype=vae.dtype),
        return_dict=False,
    )[0]
    if dtype == torch.float16:
        decoded = decoded.float().cpu()
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    arrays = (
        (decoded * 255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return [Image.fromarray(np.asarray(array)) for array in arrays]


@torch.no_grad()
def encode_reference_images(
    images: list[Image.Image],
    vae: Any,
    *,
    height: int,
    width: int,
    device: str,
    dtype: torch.dtype,
    buckets: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
) -> list[torch.Tensor]:
    """Resize and VAE-encode ordered Edit/Compose reference images."""

    references: list[torch.Tensor] = []
    shift = float(vae.config.get("shift_factor", 0.0) or 0.0)
    scale = float(vae.config.get("scaling_factor", 1.0) or 1.0)
    if buckets is None:
        buckets = [(height, width)] * len(images)
    if len(buckets) != len(images):
        raise ValueError("Reference image and bucket counts must match")
    for image, (reference_height, reference_width) in zip(images, buckets):
        resized = image.resize(
            (reference_width, reference_height),
            Image.Resampling.LANCZOS,
        )
        try:
            array = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
            pixels = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)
        finally:
            resized.close()
        pixels = pixels.to(device=device, dtype=vae.dtype)
        latent = vae.encode(pixels).latent
        references.append(
            ((latent - shift) * scale)[0].to(device=device, dtype=dtype)
        )
    return references


def _build_reference_pack(
    references: list[torch.Tensor],
) -> dict[str, Any]:
    """Build the three-branch ragged reference contract used by Edit CFG."""

    flat_latents: list[torch.Tensor] = []
    batch_idx: list[int] = []
    slot_idx: list[int] = []
    for branch in range(3):
        for slot, reference in enumerate(references):
            flat_latents.append(
                torch.zeros_like(reference) if branch == 0 else reference
            )
            batch_idx.append(branch)
            slot_idx.append(slot)
    return {
        "latents": flat_latents,
        "batch_idx": torch.tensor(batch_idx, dtype=torch.long),
        "slot_idx": torch.tensor(slot_idx, dtype=torch.long),
        "batch_size": 3,
        "num_ref": len(references),
    }


def _build_dmd_reference_pack(
    references: list[torch.Tensor],
) -> dict[str, Any]:
    return {
        "latents": list(references),
        "batch_idx": torch.zeros(len(references), dtype=torch.long),
        "slot_idx": torch.arange(len(references), dtype=torch.long),
        "batch_size": 1,
        "num_ref": len(references),
    }


@torch.no_grad()
def sample(
    transformer: Any,
    vae: Any,
    scheduler: FlowMatchEulerDiscreteScheduler,
    prompt_embeds: torch.Tensor,
    prompt_mask: torch.Tensor,
    negative_embeds: torch.Tensor | None,
    negative_mask: torch.Tensor | None,
    *,
    height: int,
    width: int,
    num_steps: int,
    guidance_scale: float,
    seed: int,
    device: str,
    dtype: torch.dtype,
    vae_scale_factor: int = 8,
    rollout_schedule: str = "student_default",
    dmd_config: DMDConfig | None = None,
) -> list[Image.Image]:
    """Generate one batch with classifier-free guidance batched in one pass."""

    if height % vae_scale_factor or width % vae_scale_factor:
        raise ValueError(
            f"height/width must be divisible by {vae_scale_factor}: "
            f"{height}x{width}"
        )
    latent_height = height // vae_scale_factor
    latent_width = width // vae_scale_factor
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn(
        (
            prompt_embeds.shape[0],
            int(transformer.config.in_channels),
            latent_height,
            latent_width,
        ),
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    ).to(device)

    _configure_sampling_timesteps(
        scheduler,
        num_steps=num_steps,
        height=height,
        width=width,
        latent_height=latent_height,
        latent_width=latent_width,
        vae_scale_factor=vae_scale_factor,
        rollout_schedule=rollout_schedule,
        device=device,
        dmd_config=dmd_config,
    )
    is_dmd = rollout_schedule == DMD_CONFIG_SCHEDULE
    if is_dmd and guidance_scale != 1.0:
        raise ValueError("DMD generator inference is CFG-free; guidance_scale must be 1")
    do_cfg = guidance_scale > 1.0
    if do_cfg:
        if negative_embeds is None or negative_mask is None:
            raise ValueError("CFG sampling requires a negative text condition")
        target_length = max(
            negative_embeds.shape[1],
            prompt_embeds.shape[1],
        )
        negative_embeds, negative_mask = _pad_condition(
            negative_embeds,
            negative_mask,
            target_length,
        )
        prompt_embeds, prompt_mask = _pad_condition(
            prompt_embeds,
            prompt_mask,
            target_length,
        )
        condition = torch.cat([negative_embeds, prompt_embeds], dim=0)
        condition_mask = torch.cat([negative_mask, prompt_mask], dim=0)
    else:
        condition = prompt_embeds
        condition_mask = prompt_mask

    timestep_scale = float(transformer.config.get("timestep_scale", 1.0) or 1.0)
    for timestep in scheduler.timesteps:
        latent_input = torch.cat([latents, latents], dim=0) if do_cfg else latents
        prediction = transformer(
            hidden_states=latent_input.to(dtype=dtype),
            encoder_hidden_states=condition.to(dtype=dtype),
            encoder_attention_mask=condition_mask,
            timestep=(timestep.expand(latent_input.shape[0]) * timestep_scale).to(
                device=device,
                dtype=dtype,
            ),
            return_dict=False,
        )[0].float()
        if do_cfg:
            unconditional, conditional = prediction.chunk(2)
            prediction = unconditional + guidance_scale * (conditional - unconditional)
        latents = scheduler.step(
            prediction,
            timestep,
            latents,
            return_dict=False,
        )[0]

    return _decode_latents(vae, latents, dtype)


_CONFIGURED_BACKEND: str | None = None


def detect_backend(requested: str = "auto") -> str:
    """Resolve ``auto`` to Ascend or CUDA without allocating a device."""

    requested = requested.lower()
    if requested not in {"auto", "ascend", "cuda", "cpu"}:
        raise ValueError(
            f"Unsupported device backend {requested!r}; use auto/ascend/cuda/cpu"
        )
    if requested != "auto":
        return requested
    device_type = os.environ.get("ARNOLD_DEVICE_TYPE", "")
    if "Ascend" in device_type:
        return "ascend"
    if (
        importlib.util.find_spec("torch_npu") is not None
        and shutil.which("npu-smi") is not None
    ):
        return "ascend"
    return "cuda"


def configure_backend(requested: str = "auto") -> str:
    """Configure CPU, CUDA, or the Ascend compatibility shim."""

    global _CONFIGURED_BACKEND
    backend = detect_backend(requested)
    if _CONFIGURED_BACKEND is not None:
        if _CONFIGURED_BACKEND != backend:
            raise RuntimeError(
                f"Backend already configured as {_CONFIGURED_BACKEND}, "
                f"cannot switch to {backend}"
            )
        return backend

    if backend == "ascend":
        os.environ.setdefault("ARNOLD_DEVICE_TYPE", "Ascend")
        try:
            import torch_npu  # noqa: F401
            from torch_npu.contrib import transfer_to_npu  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "Ascend backend requested but torch_npu is unavailable. "
                "Install the torch_npu build matching PyTorch and CANN."
            ) from error
    elif backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA backend requested but torch.cuda.is_available() is false"
        )

    _CONFIGURED_BACKEND = backend
    return backend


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
            "Qwen3_5ForConditionalGeneration. Install transformers>=5.16.1 "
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
    """Apply one training template, fixed prefix drop, and right padding."""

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

    normalized_length = max(
        embedding.shape[0] for embedding, _ in normalized_splits
    )
    embeddings = hidden_states.new_zeros(
        (len(normalized_splits), normalized_length, hidden_states.shape[-1])
    )
    masks = torch.zeros(
        (len(normalized_splits), normalized_length),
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


@dataclass(frozen=True)
class CheckpointPaths:
    """Resolved DreamLite2 checkpoint paths and checkpoint family."""

    root: Path
    ema_file: Path
    family: str


def resolve_checkpoint(
    value: str | Path,
    *,
    family_hint: str | None = None,
) -> CheckpointPaths:
    """Resolve nested EMA, flat EMA, or experiment checkpoint layouts."""

    path = Path(value).expanduser().resolve()
    ema_names = {"transformer_ema": "transformer", "generator_ema": "dmd"}
    filename = "diffusion_pytorch_model.safetensors"
    if family_hint is not None:
        family_hint = str(family_hint).strip().lower()
        if family_hint == "dmd5":
            family_hint = "dmd"
        if family_hint not in {"transformer", "dmd"}:
            raise ValueError(f"Unsupported checkpoint family hint: {family_hint}")
    flat_family = family_hint or "transformer"

    if path.is_file():
        if path.name != filename:
            raise ValueError(
                "Checkpoint file must be named diffusion_pytorch_model.safetensors"
            )
        if path.parent.name in ema_names:
            root = path.parent.parent
            family = ema_names[path.parent.name]
        else:
            root = path.parent
            family = flat_family
        ema_file = path
    elif path.is_dir() and path.name in ema_names:
        root = path.parent
        ema_file = path / filename
        family = ema_names[path.name]
    elif path.is_dir():
        direct = [
            (path / name / filename, family_name)
            for name, family_name in ema_names.items()
            if (path / name / filename).is_file()
        ]
        flat_file = path / filename
        if len(direct) > 1:
            raise ValueError(
                f"Checkpoint contains both transformer_ema and generator_ema: {path}"
            )
        if direct:
            root = path
            ema_file, family = direct[0]
        elif flat_file.is_file():
            root = path
            ema_file = flat_file
            family = flat_family
        else:
            candidates: list[tuple[int, Path]] = []
            for child in path.iterdir():
                if not child.is_dir() or not child.name.startswith("checkpoint-"):
                    continue
                try:
                    step = int(child.name.removeprefix("checkpoint-"))
                except ValueError:
                    continue
                candidate = child / "generator_ema" / filename
                if candidate.is_file():
                    candidates.append((step, candidate))
            if not candidates:
                raise FileNotFoundError(
                    "No transformer_ema, generator_ema, or flat "
                    f"diffusion_pytorch_model.safetensors found under {path}"
                )
            _, ema_file = max(candidates, key=lambda item: item[0])
            root = ema_file.parent.parent
            family = "dmd"
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    if not ema_file.is_file() or ema_file.stat().st_size <= 0:
        raise FileNotFoundError(f"EMA weights are missing or empty: {ema_file}")
    return CheckpointPaths(root=root, ema_file=ema_file, family=family)


def load_model_config(path: str | Path) -> tuple[dict[str, Any], list[str]]:
    """Load only fields accepted by the bundled transformer constructor."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config does not exist: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Model config must be a JSON object: {config_path}")
    accepted = set(
        inspect.signature(DreamLite2Transformer2DModel.__init__).parameters
    ) - {"self"}
    config = {key: value for key, value in payload.items() if key in accepted}
    ignored = sorted(set(payload) - set(config))
    if not config:
        raise RuntimeError(f"No model constructor fields found in {config_path}")
    return config, ignored


def load_transformer(
    ema_file: str | Path,
    config: dict[str, Any],
    device: str,
    dtype: torch.dtype,
) -> DreamLite2Transformer2DModel:
    """Strictly load the DreamLite2 EMA transformer."""

    transformer = DreamLite2Transformer2DModel(**config)
    state_dict = load_file(str(ema_file), device="cpu")
    transformer.load_state_dict(state_dict, strict=True)
    del state_dict
    return transformer.to(device=device, dtype=dtype).requires_grad_(False).eval()


@dataclass(frozen=True)
class DMDConfig:
    config_path: Path
    steps: int
    sigma_max: float
    sigma_min: float
    use_time_shift: bool
    sigma_schedule: str
    data: dict[str, Any]

    def text_max_length(self, task: str) -> int:
        if task == "t2i":
            return int(self.data.get("text_max_length", 300))
        task_config = self.data.get(task) or self.data.get("edit") or {}
        return int(task_config.get("qwen_text_only_max_length", 300))


DMD5Config = DMDConfig

DEFAULT_DMD_CONFIG_SOURCE = (
    "/mnt/bn/mobile-hl/projects/efficient_diffusion_DMD/configs/"
    "train_configs/dreamlite2_dmd/"
    "dreamlite2_v2_7_3_dmd4_from_step20k_ema_unify_pix1024_v3_5.yaml"
)
DEFAULT_DMD_CONFIG_LABEL = Path(
    "<builtin>/dreamlite2_v2_7_3_dmd4_from_step20k_ema_unify_pix1024_v3_5.yaml"
)
DEFAULT_DMD_STEPS = 4
DEFAULT_DMD_SIGMA_MAX = 1.0
DEFAULT_DMD_SIGMA_MIN = 0.25
DEFAULT_DMD_USE_TIME_SHIFT = True
DEFAULT_DMD_TEXT_MAX_LENGTH = 300
DEFAULT_DMD_TOKEN_DOWNSAMPLE_FACTOR = 32
DEFAULT_DMD_BUCKETS = (
    (1024, 1024),
    (928, 1088),
    (832, 1184),
    (768, 1280),
    (704, 1408),
    (640, 1536),
    (608, 1696),
    (544, 1824),
    (512, 2048),
    (1088, 928),
    (1184, 832),
    (1280, 768),
    (1408, 704),
    (1536, 640),
    (1696, 608),
    (1824, 544),
    (2048, 512),
)
DEFAULT_DMD_MULTI_SCALE_CONFIG = {
    "width": 1024,
    "height": 1024,
    "init_w": 1024,
    "increase_w": 64,
    "max_val": 1024,
    "drop_thresh": 0.5,
}
DEFAULT_DMD_DATA = {
    "text_max_length": DEFAULT_DMD_TEXT_MAX_LENGTH,
    "buckets": DEFAULT_DMD_BUCKETS,
    "multi_scale_config": DEFAULT_DMD_MULTI_SCALE_CONFIG,
    "edit": {
        "buckets": DEFAULT_DMD_BUCKETS,
        "reference_buckets": DEFAULT_DMD_BUCKETS,
        "token_downsample_factor": DEFAULT_DMD_TOKEN_DOWNSAMPLE_FACTOR,
        "text_max_length": DEFAULT_DMD_TEXT_MAX_LENGTH,
        "qwen_text_only_max_length": DEFAULT_DMD_TEXT_MAX_LENGTH,
    },
    "compose": {
        "buckets": DEFAULT_DMD_BUCKETS,
        "reference_buckets": DEFAULT_DMD_BUCKETS,
        "token_downsample_factor": DEFAULT_DMD_TOKEN_DOWNSAMPLE_FACTOR,
        "text_max_length": DEFAULT_DMD_TEXT_MAX_LENGTH,
        "qwen_text_only_max_length": DEFAULT_DMD_TEXT_MAX_LENGTH,
    },
}
DEFAULT_DMD_CONFIG = DMDConfig(
    config_path=DEFAULT_DMD_CONFIG_LABEL,
    steps=DEFAULT_DMD_STEPS,
    sigma_max=DEFAULT_DMD_SIGMA_MAX,
    sigma_min=DEFAULT_DMD_SIGMA_MIN,
    use_time_shift=DEFAULT_DMD_USE_TIME_SHIFT,
    sigma_schedule="linear",
    data=DEFAULT_DMD_DATA,
)


@dataclass(frozen=True)
class DMDInferenceContract:
    rollout_schedule: str
    steps: int
    dmd: DMDConfig
    checkpoint: CheckpointPaths


def load_dmd_config(
    checkpoint: CheckpointPaths,
    config_path: str | Path | None = None,
) -> DMDConfig:
    """Return the built-in DMD4 contract unless YAML overrides it."""

    if config_path is None:
        return DEFAULT_DMD_CONFIG
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DMD config does not exist: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"DMD config must be a YAML mapping: {path}")
    train = payload.get("train") or {}
    rollout = train.get("rollout") or {}
    generator = train.get("generator") or {}
    steps = int(train.get("distill_steps", 0))
    sigma_max = float(rollout.get("sigma_max", 1.0))
    sigma_min = float(rollout.get("sigma_min", 1.0 / steps if steps else 0.0))
    if str(train.get("objective", "")).lower() != "dmd":
        raise ValueError(f"DMD config train.objective must be dmd: {path}")
    if steps <= 0:
        raise ValueError(
            f"DMD config train.distill_steps must be positive, got {steps}: {path}"
        )
    sigma_schedule = str(rollout.get("sigma_schedule", "linear")).strip().lower()
    if sigma_schedule != "linear":
        raise ValueError(
            "Unsupported DMD sigma schedule "
            f"{sigma_schedule!r}; only 'linear' is implemented: {path}"
        )
    if bool(generator.get("use_cfg", False)):
        raise ValueError("DMD generator inference requires train.generator.use_cfg=false")
    if not (0.0 < sigma_min <= sigma_max <= 1.0):
        raise ValueError("DMD sigmas must satisfy 0 < min <= max <= 1")
    data = payload.get("data") or {}
    if not isinstance(data, dict):
        raise TypeError("DMD config data section must be a mapping")
    return DMDConfig(
        config_path=path,
        steps=steps,
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        use_time_shift=bool(rollout.get("use_time_shift", True)),
        sigma_schedule=sigma_schedule,
        data=data,
    )


load_dmd5_config = load_dmd_config


def resolve_dmd_contract(
    checkpoint: str | Path,
    *,
    dmd_config: str | Path | None = None,
) -> DMDInferenceContract:
    paths = resolve_checkpoint(checkpoint, family_hint="dmd")
    if paths.family not in {"dmd", "dmd5"}:
        raise ValueError(
            "DMD inference requires generator_ema weights; "
            f"got {paths.ema_file.parent.name}/"
        )
    dmd = load_dmd_config(paths, dmd_config)
    return DMDInferenceContract(
        rollout_schedule=DMD_CONFIG_SCHEDULE,
        steps=dmd.steps,
        dmd=dmd,
        checkpoint=paths,
    )


def _normalize_buckets(raw: Any, name: str) -> tuple[tuple[int, int], ...]:
    buckets = []
    for index, value in enumerate(raw or []):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{name}[{index}] must be [height, width]")
        height, width = int(value[0]), int(value[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"{name}[{index}] must be positive")
        buckets.append((height, width))
    if not buckets:
        raise ValueError(f"{name} must not be empty")
    return tuple(buckets)


def _nearest_bucket(
    image_size: tuple[int, int],
    buckets: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    width, height = image_size
    image_log_ratio = math.log(width / height)
    return min(
        buckets,
        key=lambda bucket: abs(math.log(bucket[1] / bucket[0]) - image_log_ratio),
    )


def select_dmd_buckets(
    config: DMDConfig,
    task: str,
    reference_sizes: Sequence[tuple[int, int]],
    *,
    height: int | None = None,
    width: int | None = None,
) -> tuple[tuple[int, int], tuple[tuple[int, int], ...]]:
    task = str(task).strip().lower()
    if task not in {"t2i", "edit", "compose"}:
        raise ValueError(f"Unsupported DreamLite2 DMD task: {task!r}")
    if task == "t2i" and reference_sizes:
        raise ValueError("T2I inference does not accept reference images")
    if task == "edit" and len(reference_sizes) != 1:
        raise ValueError("Edit inference requires exactly one reference image")
    if task == "compose" and len(reference_sizes) < 2:
        raise ValueError("Compose inference requires at least two reference images")
    if (height is None) != (width is None):
        raise ValueError("height and width must be provided together")
    task_config = config.data.get(task) or config.data.get("edit") or {}
    target_buckets = _normalize_buckets(
        task_config.get("buckets", config.data.get("buckets")),
        f"data.{task}.buckets",
    )
    if height is not None and width is not None:
        target = (int(height), int(width))
    elif task == "t2i":
        multi = config.data.get("multi_scale_config") or {}
        target = (
            int(multi.get("height", target_buckets[0][0])),
            int(multi.get("width", target_buckets[0][1])),
        )
    else:
        target = _nearest_bucket(reference_sizes[0], target_buckets)

    factor = int(task_config.get("token_downsample_factor", 32))
    if target[0] % factor or target[1] % factor:
        raise ValueError(f"DMD target bucket {target} must be divisible by {factor}")
    target_tokens = (target[0] // factor) * (target[1] // factor)
    if not reference_sizes:
        return target, ()
    reference_buckets = _normalize_buckets(
        task_config.get("reference_buckets", target_buckets),
        f"data.{task}.reference_buckets",
    )
    compatible = tuple(
        bucket
        for bucket in reference_buckets
        if bucket[0] % factor == 0
        and bucket[1] % factor == 0
        and (bucket[0] // factor) * (bucket[1] // factor) == target_tokens
    ) or (target,)
    return target, tuple(_nearest_bucket(size, compatible) for size in reference_sizes)


@torch.no_grad()
def sample_edit(
    transformer: Any,
    vae: Any,
    scheduler: FlowMatchEulerDiscreteScheduler,
    prompt_embeds: torch.Tensor,
    prompt_mask: torch.Tensor,
    references: list[torch.Tensor],
    *,
    height: int,
    width: int,
    num_steps: int,
    text_guidance_scale: float,
    image_guidance_scale: float,
    seed: int,
    device: str,
    dtype: torch.dtype,
    vae_scale_factor: int = 8,
    rollout_schedule: str = "student_default",
    dmd_config: DMDConfig | None = None,
    cfg_free: bool = False,
) -> list[Image.Image]:
    """Denoise one target using an ordered source/reference image list.

    Base checkpoints use three CFG branches. Distilled Mobile and DMD
    checkpoints use one conditional branch and ignore guidance scales.
    """

    is_dmd = rollout_schedule == DMD_CONFIG_SCHEDULE
    single_branch = is_dmd or cfg_free
    expected_branches = 1 if single_branch else 3
    if (
        prompt_embeds.shape[0] != expected_branches
        or prompt_mask.shape[0] != expected_branches
    ):
        raise ValueError(
            f"Edit sampling requires {expected_branches} text branch(es)"
        )
    if not references:
        raise ValueError("Edit sampling requires at least one reference image")
    if height % vae_scale_factor or width % vae_scale_factor:
        raise ValueError(
            f"height/width must be divisible by {vae_scale_factor}: "
            f"{height}x{width}"
        )

    latent_height = height // vae_scale_factor
    latent_width = width // vae_scale_factor
    channels = int(transformer.config.in_channels)
    expected_tokens = (latent_height // 4) * (latent_width // 4)
    for index, reference in enumerate(references):
        if reference.ndim != 3 or int(reference.shape[0]) != channels:
            raise ValueError(
                f"Reference {index} has invalid latent shape {tuple(reference.shape)}"
            )
        ref_height, ref_width = map(int, reference.shape[-2:])
        if ref_height % 4 or ref_width % 4:
            raise ValueError("Reference latent H/W must be divisible by 4")
        if (ref_height // 4) * (ref_width // 4) != expected_tokens:
            raise ValueError(
                f"Reference {index} does not match target Middle token count"
            )

    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn(
        (1, channels, latent_height, latent_width),
        generator=generator,
        device="cpu",
        dtype=torch.float32,
    ).to(device)
    reference_pack = (
        _build_dmd_reference_pack(references)
        if single_branch
        else _build_reference_pack(references)
    )
    _configure_sampling_timesteps(
        scheduler,
        num_steps=num_steps,
        height=height,
        width=width,
        latent_height=latent_height,
        latent_width=latent_width,
        vae_scale_factor=vae_scale_factor,
        rollout_schedule=rollout_schedule,
        device=device,
        dmd_config=dmd_config,
    )

    timestep_scale = float(transformer.config.get("timestep_scale", 1.0) or 1.0)
    for timestep in scheduler.timesteps:
        prediction = transformer(
            hidden_states=latents.repeat(expected_branches, 1, 1, 1).to(dtype=dtype),
            encoder_hidden_states=prompt_embeds.to(dtype=dtype),
            encoder_attention_mask=prompt_mask,
            timestep=(timestep.expand(expected_branches) * timestep_scale).to(
                device=device,
                dtype=dtype,
            ),
            ref_latents=reference_pack,
            return_dict=False,
        )[0].float()
        if not single_branch:
            unconditional, image_only, text_and_image = prediction.chunk(3)
            prediction = (
                unconditional
                + text_guidance_scale * (text_and_image - image_only)
                + image_guidance_scale * (image_only - unconditional)
            )
        latents = scheduler.step(
            prediction,
            timestep,
            latents,
            return_dict=False,
        )[0]

    return _decode_latents(vae, latents, dtype)


PROJECT_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_DIR / "outputs"


@dataclass(frozen=True)
class ReferenceCase:
    case_id: str
    prompt: str
    image_paths: tuple[Path, ...]
    default_output: str


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add shared DMD Edit/Compose command-line arguments."""

    parser.add_argument(
        "--model-path",
        "--model_path",
        dest="model_path",
        required=True,
        help="DMD checkpoint containing generator_ema weights",
    )
    parser.add_argument("--qwen-path", required=True)
    parser.add_argument("--taef2-path", required=True)
    parser.add_argument("--model-config", default=None)
    parser.add_argument(
        "--dmd-config",
        default=None,
        help=(
            "Optional DMD training YAML override; defaults to the built-in "
            "DMD4 v3.5 schedule (4 steps, sigma 1.0 -> 0.25)"
        ),
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="English instruction; loaded from the case directory when omitted",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path; defaults under the project outputs/ directory",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-backend",
        choices=("auto", "ascend", "cuda"),
        default="auto",
        help="Backend for BF16; FP16 follows the T2I entry and runs on CPU",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output height; provide together with --width",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Output width; provide together with --height",
    )
    parser.add_argument("--seed", type=int, default=42)


def _case_file(case_dir: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"condition.json {field} must be a non-empty filename")
    path = (case_dir / value).resolve()
    if case_dir not in path.parents:
        raise ValueError(f"condition.json {field} escapes its case directory")
    if not path.is_file():
        raise FileNotFoundError(f"Case image does not exist: {path}")
    return path


def load_reference_case(case_id: str, task: str) -> ReferenceCase:
    """Load one repository-local Edit or Compose case by its ID."""

    case_id = str(case_id).strip()
    if not case_id or Path(case_id).name != case_id or case_id in {".", ".."}:
        raise ValueError("case_id must be one directory name without path separators")
    if task not in {"edit", "compose"}:
        raise ValueError(f"Unsupported reference task: {task}")

    case_dir = (PROJECT_DIR / "data" / task / case_id).resolve()
    expected_root = (PROJECT_DIR / "data" / task).resolve()
    if case_dir.parent != expected_root or not case_dir.is_dir():
        raise FileNotFoundError(f"Unknown {task} case: {case_id} ({case_dir})")

    condition_path = case_dir / "condition.json"
    instruction_path = case_dir / "instruction.txt"
    if not condition_path.is_file() or not instruction_path.is_file():
        raise FileNotFoundError(
            f"Case requires condition.json and instruction.txt: {case_dir}"
        )
    condition = json.loads(condition_path.read_text(encoding="utf-8"))
    if not isinstance(condition, dict):
        raise TypeError(f"condition.json must contain an object: {condition_path}")
    if condition.get("id") != case_id:
        raise ValueError(
            f"Case ID mismatch: directory={case_id!r}, json={condition.get('id')!r}"
        )

    prompt = instruction_path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"Case instruction is empty: {instruction_path}")
    json_prompt = str(condition.get("instruction", "")).strip()
    if json_prompt and json_prompt != prompt:
        raise ValueError(
            f"instruction.txt and condition.json instruction differ: {case_dir}"
        )

    source = _case_file(case_dir, condition.get("source_image"), "source_image")
    raw_references = condition.get("reference_images", [])
    if not isinstance(raw_references, list):
        raise TypeError("condition.json reference_images must be a list")
    references = tuple(
        _case_file(case_dir, value, f"reference_images[{index}]")
        for index, value in enumerate(raw_references)
    )
    if task == "edit" and references:
        raise ValueError(f"Edit case must not contain reference images: {case_id}")
    if task == "compose" and not references:
        raise ValueError(f"Compose case requires at least one reference image: {case_id}")

    suffix = "edited" if task == "edit" else "composed"
    return ReferenceCase(
        case_id=case_id,
        prompt=prompt,
        image_paths=(source, *references),
        default_output=str(OUTPUT_DIR / f"{case_id}_{suffix}.png"),
    )


def resolve_reference_inputs(
    args: argparse.Namespace,
    task: str,
    explicit_image_paths: list[str | Path | None],
) -> list[str | Path]:
    """Resolve a case ID shortcut or validate explicit CLI inputs."""

    explicit = [path for path in explicit_image_paths if path is not None]
    case_id = getattr(args, "task_source", None)
    if case_id is not None:
        if explicit:
            raise ValueError(
                "--task-source cannot be combined with explicit input/reference images"
            )
        case = load_reference_case(case_id, task)
        if args.prompt is None:
            args.prompt = case.prompt
        if args.output is None:
            args.output = case.default_output
        print(f"[case] id={case.case_id} root={case.image_paths[0].parent}")
        return list(case.image_paths)

    source = explicit_image_paths[0] if explicit_image_paths else None
    reference_count = sum(path is not None for path in explicit_image_paths[1:])
    if source is None or (task == "compose" and reference_count < 1):
        requirement = (
            "--input-image"
            if task == "edit"
            else "--base-image and at least one --reference-image"
        )
        raise ValueError(
            f"{task} requires --task-source or explicit {requirement}"
        )
    if args.prompt is None:
        raise ValueError("--prompt is required when --task-source is omitted")
    if args.output is None:
        args.output = str(OUTPUT_DIR / f"{task}.png")
    return explicit


def _load_rgb(path: str | Path) -> Image.Image:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input image does not exist: {resolved}")
    with Image.open(resolved) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def run_reference_inference(
    args: argparse.Namespace,
    image_paths: list[str | Path],
) -> int:
    """Run DMD Edit/Compose for the standalone command-line entries."""

    from .pipeline_dreamlite2 import DreamLite2Pipeline

    if not image_paths:
        raise ValueError("At least one base image is required")
    images = [_load_rgb(path) for path in image_paths]
    output_image = None
    try:
        contract = resolve_dmd_contract(
            args.model_path,
            dmd_config=args.dmd_config,
        )
        task = "edit" if len(images) == 1 else "compose"
        target_bucket, _ = select_dmd_buckets(
            contract.dmd,
            task,
            [image.size for image in images],
            height=args.height,
            width=args.width,
        )
        height, width = target_bucket
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
        if dtype == torch.float16:
            device_backend = "cpu"
            device = "cpu"
            print(
                "[runtime] FP16 selected: running Qwen, transformer and TAEF2 on CPU"
            )
        else:
            device_backend = args.device_backend
            device = args.device

        print(f"[{task}] mode=dmd images={len(images)} target={height}x{width}")
        print(
            f"[schedule] steps={contract.steps} no_cfg=true "
            f"sigma_max={contract.dmd.sigma_max:g} "
            f"sigma_min={contract.dmd.sigma_min:g} "
            f"config={contract.dmd.config_path}"
        )
        pipe = DreamLite2Pipeline.from_pretrained(
            contract.checkpoint.root,
            qwen_path=args.qwen_path,
            taef2_path=args.taef2_path,
            model_config=args.model_config,
            checkpoint_family=contract.checkpoint.family,
            dtype=dtype,
            device_backend=device_backend,
            rollout_schedule=contract.rollout_schedule,
            dmd_config=contract.dmd,
        )
        pipe.to(device)
        output_image = pipe(
            prompt=args.prompt,
            image=images[0],
            reference_images=images[1:],
            generator=torch.Generator().manual_seed(args.seed),
            height=height,
            width=width,
            num_inference_steps=contract.steps,
            output="images",
        )[0]

        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_image.save(output_path)
        print(f"[done] {output_path}")
        return 0
    finally:
        if output_image is not None:
            output_image.close()
        for image in images:
            image.close()
