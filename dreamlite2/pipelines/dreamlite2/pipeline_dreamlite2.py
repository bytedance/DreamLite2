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

"""DreamLite2 T2I / Edit / Compose pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ...models import load_taef2
from .pipeline_common import (
    DEFAULT_ROLLOUT_SCHEDULE,
    STUDENT_DEFAULT_SCHEDULE,
    VAE_SCALE_FACTOR,
    build_scheduler,
    configure_backend,
    encode_edit_prompts,
    encode_prompts,
    encode_reference_images,
    load_model_config,
    load_qwen,
    load_transformer,
    normalize_rollout_schedule,
    sample,
    sample_edit,
    select_image_buckets,
)


class DreamLite2Pipeline:
    """Load DreamLite2 EMA checkpoint and generate images on one device."""

    default_num_inference_steps: int | None = None
    default_guidance_scale: float | None = None
    cfg_free: bool = False

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        qwen_path: str | Path,
        taef2_path: str | Path,
        model_config: str | Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device_backend: str = "cuda",
        vae_scaling_factor: float = 1.137,
        vae_shift_factor: float = 0.0,
        dynamic_time_shift: bool = True,
        rollout_schedule: str = DEFAULT_ROLLOUT_SCHEDULE,
        local_files_only: bool = True,
    ) -> None:
        rollout_schedule = normalize_rollout_schedule(rollout_schedule)
        if rollout_schedule not in (DEFAULT_ROLLOUT_SCHEDULE, STUDENT_DEFAULT_SCHEDULE):
            raise ValueError(f"Unsupported rollout schedule: {rollout_schedule}")

        torch.set_grad_enabled(False)
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        filename = "diffusion_pytorch_model.safetensors"
        if checkpoint_path.is_dir():
            checkpoint_path /= filename
        elif checkpoint_path.is_file() and checkpoint_path.name != filename:
            raise ValueError(f"Checkpoint file must be named {filename}")
        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty weight file: {checkpoint_path}")

        if model_config is None:
            model_config = checkpoint_path.with_name("config.json")
        config, _ = load_model_config(model_config)

        self.tokenizer, self.text_encoder = load_qwen(
            str(qwen_path),
            "cpu",
            dtype,
            local_files_only=local_files_only,
        )
        caption_channels = int(config.get("caption_channels", -1))
        qwen_hidden_size = int(self.text_encoder.config.get_text_config().hidden_size)
        if qwen_hidden_size != caption_channels:
            raise RuntimeError(
                "Qwen hidden size and DreamLite caption_channels differ: "
                f"{qwen_hidden_size} != {caption_channels}"
            )

        self.transformer = load_transformer(checkpoint_path, config, "cpu", dtype,)
        self.vae = load_taef2(
            str(taef2_path),
            scaling_factor=vae_scaling_factor,
            shift_factor=vae_shift_factor,
        ).to(device="cpu", dtype=dtype)
        self.vae.requires_grad_(False).eval()

        self.scheduler = build_scheduler(
            dynamic_time_shift=(
                dynamic_time_shift and rollout_schedule == STUDENT_DEFAULT_SCHEDULE
            ),
            rollout_schedule=rollout_schedule,
        )
        self.rollout_schedule = rollout_schedule
        self.dtype = dtype
        self.device_backend = device_backend
        self.device = "cpu"
        self.negative_embeds: torch.Tensor | None = None
        self.negative_mask: torch.Tensor | None = None
        self._ready = False

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        *,
        qwen_path: str | Path,
        taef2_path: str | Path,
        model_config: str | Path | None = None,
        **kwargs: Any,
    ) -> "DreamLite2Pipeline":
        """Load external EMA, Qwen3.5 and TAEF2 weights on CPU."""

        return cls(
            checkpoint=checkpoint,
            model_config=model_config,
            qwen_path=qwen_path,
            taef2_path=taef2_path,
            **kwargs,
        )

    def to(self, device: str) -> "DreamLite2Pipeline":
        """Move all inference components to the requested inference device."""

        configure_backend(self.device_backend)
        self.text_encoder = self.text_encoder.to(device).requires_grad_(False).eval()
        self.transformer = self.transformer.to(device).requires_grad_(False).eval()
        self.vae = self.vae.to(device).requires_grad_(False).eval()
        self.device = device
        if not self.cfg_free:
            self.negative_embeds, self.negative_mask = encode_prompts(
                [""],
                self.tokenizer,
                self.text_encoder,
                self.device,
                self.dtype,
            )
        self._ready = True
        return self

    def resolve_num_inference_steps(self, num_inference_steps: int | None) -> int:
        """Use the requested step count or the default for this pipeline."""

        if num_inference_steps is not None:
            return num_inference_steps
        if self.default_num_inference_steps is not None:
            return self.default_num_inference_steps
        return 20 if self.rollout_schedule == DEFAULT_ROLLOUT_SCHEDULE else 30

    @torch.no_grad()
    def __call__(
        self,
        *,
        prompt: str,
        generator: torch.Generator | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        output: str = "images",
        image: Any | None = None,
        reference_images: list[Any] | tuple[Any, ...] | None = None,
        negative_prompt: str = "",
        text_guidance_scale: float | None = None,
        image_guidance_scale: float = 1.5,
    ) -> list[Any]:
        """Generate T2I, or Edit when ``image`` supplies the source image."""

        num_inference_steps = self.resolve_num_inference_steps(num_inference_steps)
        if self.cfg_free:
            guidance_scale = 1.0
        elif guidance_scale is None:
            if self.default_guidance_scale is not None:
                guidance_scale = self.default_guidance_scale
            elif self.rollout_schedule == DEFAULT_ROLLOUT_SCHEDULE:
                guidance_scale = 7.5
            else:
                guidance_scale = 4.5
        if image is not None:
            references = [image]
            references.extend(list(reference_images or ()))
            return self.edit(
                prompt=prompt,
                images=references,
                generator=generator,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                text_guidance_scale=text_guidance_scale,
                image_guidance_scale=image_guidance_scale,
                negative_prompt=negative_prompt,
                output=output,
            )
        if reference_images:
            raise ValueError("reference_images requires a base image")
        height = 1024 if height is None else height
        width = 1024 if width is None else width
        if output != "images":
            raise ValueError("Only output='images' is supported")
        if not self._ready:
            raise RuntimeError("Call pipe.to(...) before inference")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError("height and width must be positive multiples of 32")
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")

        prompt = prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        seed = 0 if generator is None else int(generator.initial_seed())
        prompt_embeds, prompt_mask = encode_prompts(
            [prompt],
            self.tokenizer,
            self.text_encoder,
            self.device,
            self.dtype,
        )
        return sample(
            self.transformer,
            self.vae,
            self.scheduler,
            prompt_embeds,
            prompt_mask,
            self.negative_embeds,
            self.negative_mask,
            height=height,
            width=width,
            num_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            device=self.device,
            dtype=self.dtype,
            vae_scale_factor=VAE_SCALE_FACTOR,
            rollout_schedule=self.rollout_schedule,
        )

    @torch.no_grad()
    def edit(
        self,
        *,
        prompt: str,
        images: list[Any] | tuple[Any, ...],
        generator: torch.Generator | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        text_guidance_scale: float | None = None,
        image_guidance_scale: float = 1.5,
        negative_prompt: str = "",
        output: str = "images",
    ) -> list[Any]:
        """Edit at the nearest built-in bucket with compatible reference buckets."""

        from PIL import Image

        if not self._ready:
            raise RuntimeError("Call pipe.to(...) before inference")
        if output != "images":
            raise ValueError("Only output='images' is supported")
        num_inference_steps = self.resolve_num_inference_steps(num_inference_steps)
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        if text_guidance_scale is None:
            text_guidance_scale = (
                4.0 if self.rollout_schedule == DEFAULT_ROLLOUT_SCHEDULE else 3.5
            )
        if text_guidance_scale < 0 or image_guidance_scale < 0:
            raise ValueError("Edit guidance scales must be non-negative")

        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Edit prompt must not be empty")
        ordered_images = list(images)
        if not ordered_images:
            raise ValueError("Edit requires a base image")
        if any(not isinstance(item, Image.Image) for item in ordered_images):
            raise TypeError("Edit images must be PIL.Image.Image instances")

        task = "edit" if len(ordered_images) == 1 else "compose"
        target_bucket, reference_buckets = select_image_buckets(
            task,
            [item.size for item in ordered_images],
            height=height,
            width=width,
        )
        height, width = target_bucket
        prompt_embeds, prompt_mask = encode_edit_prompts(
            [prompt] if self.cfg_free else [negative_prompt, negative_prompt, prompt],
            self.tokenizer,
            self.text_encoder,
            self.device,
            self.dtype,
        )
        references = encode_reference_images(
            ordered_images,
            self.vae,
            height=height,
            width=width,
            device=self.device,
            dtype=self.dtype,
            buckets=reference_buckets,
        )
        seed = 0 if generator is None else int(generator.initial_seed())
        return sample_edit(
            self.transformer,
            self.vae,
            self.scheduler,
            prompt_embeds,
            prompt_mask,
            references,
            height=height,
            width=width,
            num_steps=num_inference_steps,
            text_guidance_scale=text_guidance_scale,
            image_guidance_scale=image_guidance_scale,
            seed=seed,
            device=self.device,
            dtype=self.dtype,
            vae_scale_factor=VAE_SCALE_FACTOR,
            rollout_schedule=self.rollout_schedule,
            cfg_free=self.cfg_free,
        )
