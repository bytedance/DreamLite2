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

"""Minimal DreamLite2 T2I / Edit / Compose pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ...models import load_taef2
from .pipeline_common import (
    DMD_CONFIG_SCHEDULE,
    DMDConfig,
    FIBO2_NATIVE_SCHEDULE,
    VAE_SCALE_FACTOR,
    build_scheduler,
    configure_backend,
    encode_edit_prompts,
    encode_prompts,
    encode_reference_images,
    hidden_size,
    load_dmd_config,
    load_model_config,
    load_qwen,
    load_transformer,
    resolve_checkpoint,
    sample,
    sample_edit,
    select_dmd_buckets,
)


class DreamLite2Pipeline:
    """Load one DreamLite2 EMA checkpoint and generate images on one device."""

    default_num_inference_steps: int | None = None
    default_guidance_scale: float | None = None
    cfg_free: bool = False

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        model_config: str | Path,
        qwen_path: str | Path,
        taef2_path: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device_backend: str = "auto",
        vae_scaling_factor: float = 1.137,
        vae_shift_factor: float = 0.0,
        dynamic_time_shift: bool = True,
        rollout_schedule: str = "student_default",
        dmd_config: DMDConfig | str | Path | None = None,
        fibo_scheduler_path: str | Path | None = None,
        local_files_only: bool = True,
        checkpoint_family: str | None = None,
    ) -> None:
        torch.set_grad_enabled(False)
        checkpoint_paths = resolve_checkpoint(
            checkpoint, family_hint=checkpoint_family
        )
        config, _ = load_model_config(model_config)

        self.tokenizer, self.text_encoder = load_qwen(
            str(qwen_path),
            "cpu",
            dtype,
            local_files_only=local_files_only,
        )
        configured_hidden_size = int(config.get("caption_channels", -1))
        qwen_hidden_size = hidden_size(self.text_encoder)
        if configured_hidden_size != qwen_hidden_size:
            raise RuntimeError(
                "Qwen hidden size and DreamLite caption_channels differ: "
                f"{qwen_hidden_size} != {configured_hidden_size}"
            )

        self.transformer = load_transformer(
            checkpoint_paths.ema_file,
            config,
            "cpu",
            dtype,
        )
        self.vae = load_taef2(
            str(taef2_path),
            scaling_factor=vae_scaling_factor,
            shift_factor=vae_shift_factor,
        ).to(device="cpu", dtype=dtype)
        self.vae.requires_grad_(False).eval()

        if rollout_schedule not in {
            "student_default",
            FIBO2_NATIVE_SCHEDULE,
            DMD_CONFIG_SCHEDULE,
        }:
            raise ValueError(f"Unsupported rollout schedule: {rollout_schedule}")
        if rollout_schedule == DMD_CONFIG_SCHEDULE:
            if checkpoint_paths.family not in {"dmd", "dmd5"}:
                raise ValueError("DMD schedule requires generator_ema weights")
            self.dmd_config = (
                dmd_config
                if isinstance(dmd_config, DMDConfig)
                else load_dmd_config(checkpoint_paths, dmd_config)
            )
        else:
            if dmd_config is not None:
                raise ValueError("dmd_config is only valid with the DMD schedule")
            self.dmd_config = None
        self.scheduler = build_scheduler(
            dynamic_time_shift=(
                dynamic_time_shift and rollout_schedule == "student_default"
            ),
            rollout_schedule=rollout_schedule,
            fibo_scheduler_path=fibo_scheduler_path,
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
        checkpoint_family: str | None = None,
        **kwargs: Any,
    ) -> "DreamLite2Pipeline":
        """Load external EMA, Qwen3.5 and TAEF2 weights on CPU."""

        checkpoint_paths = resolve_checkpoint(
            checkpoint, family_hint=checkpoint_family
        )
        config_path = (
            Path(model_config).expanduser().resolve()
            if model_config is not None
            else checkpoint_paths.ema_file.parent / "config.json"
        )
        if not config_path.is_file():
            raise FileNotFoundError(
                "DreamLite2 model config is required. Expected "
                f"{config_path}, or pass model_config explicitly."
            )
        return cls(
            checkpoint=checkpoint_paths.root,
            model_config=config_path,
            qwen_path=qwen_path,
            taef2_path=taef2_path,
            checkpoint_family=checkpoint_family,
            **kwargs,
        )

    def to(self, device: str) -> "DreamLite2Pipeline":
        """Move all inference components to the requested inference device."""

        configure_backend(self.device_backend)
        self.text_encoder = self.text_encoder.to(device).requires_grad_(False).eval()
        self.transformer = self.transformer.to(device).requires_grad_(False).eval()
        self.vae = self.vae.to(device).requires_grad_(False).eval()
        self.device = device
        if self.rollout_schedule != DMD_CONFIG_SCHEDULE and not self.cfg_free:
            self.negative_embeds, self.negative_mask = encode_prompts(
                [""],
                self.tokenizer,
                self.text_encoder,
                self.device,
                self.dtype,
            )
        self._ready = True
        return self

    @torch.no_grad()
    def __call__(
        self,
        *,
        prompt: str,
        generator: torch.Generator | None = None,
        height: int = 1024,
        width: int = 1024,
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

        if num_inference_steps is None:
            if self.default_num_inference_steps is not None:
                num_inference_steps = self.default_num_inference_steps
            elif self.rollout_schedule == DMD_CONFIG_SCHEDULE:
                num_inference_steps = self.dmd_config.steps
            elif self.rollout_schedule == FIBO2_NATIVE_SCHEDULE:
                num_inference_steps = 20
            else:
                num_inference_steps = 30
        if self.cfg_free:
            guidance_scale = 1.0
        elif guidance_scale is None:
            if self.default_guidance_scale is not None:
                guidance_scale = self.default_guidance_scale
            elif self.rollout_schedule == DMD_CONFIG_SCHEDULE:
                guidance_scale = 1.0
            elif self.rollout_schedule == FIBO2_NATIVE_SCHEDULE:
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
            max_length=(
                self.dmd_config.text_max_length("t2i")
                if self.dmd_config is not None
                else None
            ),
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
            dmd_config=self.dmd_config,
        )

    @torch.no_grad()
    def edit(
        self,
        *,
        prompt: str,
        images: list[Any] | tuple[Any, ...],
        generator: torch.Generator | None = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int | None = None,
        text_guidance_scale: float | None = None,
        image_guidance_scale: float = 1.5,
        negative_prompt: str = "",
        output: str = "images",
    ) -> list[Any]:
        """Edit one base image with zero or more ordered reference images."""

        from PIL import Image

        if not self._ready:
            raise RuntimeError("Call pipe.to(...) before inference")
        if output != "images":
            raise ValueError("Only output='images' is supported")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError("height and width must be positive multiples of 32")
        if num_inference_steps is None:
            if self.default_num_inference_steps is not None:
                num_inference_steps = self.default_num_inference_steps
            elif self.rollout_schedule == DMD_CONFIG_SCHEDULE:
                num_inference_steps = self.dmd_config.steps
            elif self.rollout_schedule == FIBO2_NATIVE_SCHEDULE:
                num_inference_steps = 20
            else:
                num_inference_steps = 30
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        if text_guidance_scale is None:
            text_guidance_scale = (
                4.0
                if self.rollout_schedule == FIBO2_NATIVE_SCHEDULE
                else 3.5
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

        is_dmd = self.rollout_schedule == DMD_CONFIG_SCHEDULE
        single_branch = is_dmd or self.cfg_free
        task = "edit" if len(ordered_images) == 1 else "compose"
        prompt_embeds, prompt_mask = encode_edit_prompts(
            [prompt]
            if single_branch
            else [negative_prompt, negative_prompt, prompt],
            self.tokenizer,
            self.text_encoder,
            self.device,
            self.dtype,
            max_length=(
                self.dmd_config.text_max_length(task)
                if self.dmd_config is not None
                else None
            ),
        )
        reference_buckets = None
        if self.dmd_config is not None:
            target_bucket, reference_buckets = select_dmd_buckets(
                self.dmd_config,
                task,
                [item.size for item in ordered_images],
                height=height,
                width=width,
            )
            if target_bucket != (height, width):
                raise RuntimeError("DMD target bucket selection changed explicit size")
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
            dmd_config=self.dmd_config,
            cfg_free=self.cfg_free,
        )
