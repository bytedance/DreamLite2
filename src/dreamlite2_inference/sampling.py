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

"""DreamLite2 FlowMatch scheduler and denoising loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image

from .constants import (
    TIME_SHIFT_BASE,
    TIME_SHIFT_BASE_IMAGE_SEQ_LEN,
    TIME_SHIFT_MAX,
    TIME_SHIFT_MAX_IMAGE_SEQ_LEN,
)
from .dmd import DMD_CONFIG_SCHEDULE, DMDConfig


FIBO2_NATIVE_SCHEDULE = "fibo2_native"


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
) -> list[Image.Image]:
    """Denoise one target using an ordered source/reference image list."""

    is_dmd = rollout_schedule == DMD_CONFIG_SCHEDULE
    expected_branches = 1 if is_dmd else 3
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
        if is_dmd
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
        if not is_dmd:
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
