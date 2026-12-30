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

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from dreamlite2 import DreamLite2MobilePipeline, DreamLite2Pipeline
from dreamlite2.pipelines.dreamlite2.pipeline_common import (
    DEFAULT_ROLLOUT_SCHEDULE,
    STUDENT_DEFAULT_SCHEDULE,
    normalize_rollout_schedule,
)

PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DreamLite2 T2I / Edit / Compose inference"
    )
    parser.add_argument("checkpoint", help="DreamLite2 Base or Mobile model directory")
    parser.add_argument(
        "--model-variant",
        choices=("base", "mobile"),
        default="base",
        help="Base uses CFG. Mobile defaults to four CFG-free steps.",
    )
    parser.add_argument("--qwen-path", required=True, help="Qwen3.5-0.8B directory")
    parser.add_argument("--taef2-path", required=True, help="TAEF2 weight file")
    parser.add_argument("--model-config", help="Override the model directory's config.json")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", default=str(PROJECT_DIR / "outputs" / "dreamlite2.png"),)
    parser.add_argument(
        "--image", dest="images", action="append", default=[],
        help="Source image. Repeat to add reference images in order.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-backend",
        choices=("cuda", "ascend"),
        default="cuda",
        help="Inference backend. Defaults to CUDA.",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output height override (default: T2I 1024; Edit/Compose source height)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Output width override (default: T2I 1024; Edit/Compose source width)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Denoising steps (default: Base 20; Mobile 4)",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="T2I CFG scale (default: Base 7.5; Mobile 1)",
    )
    parser.add_argument(
        "--text-guidance-scale",
        type=float,
        default=4.0,
        help="Edit/Compose text guidance scale",
    )
    parser.add_argument(
        "--image-guidance-scale",
        type=float,
        default=1.5,
        help="Edit/Compose image guidance scale",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rollout-schedule",
        type=normalize_rollout_schedule,
        choices=(DEFAULT_ROLLOUT_SCHEDULE, STUDENT_DEFAULT_SCHEDULE),
        default=DEFAULT_ROLLOUT_SCHEDULE,
        help="Denoising schedule for Base and Mobile",
    )
    return parser.parse_args()


def _load_rgb(path: str | Path) -> Image.Image:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input image does not exist: {resolved}")
    with Image.open(resolved) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _resolve_output_size(
    source_image: Image.Image | None, width: int | None, height: int | None
) -> tuple[int, int]:
    if (width is None) != (height is None):
        raise SystemExit("--width and --height must be provided together")
    if width is not None and height is not None:
        if width <= 0 or height <= 0:
            raise SystemExit("--width and --height must be positive")
        return width, height
    if source_image is None:
        return 1024, 1024
    source_width, source_height = source_image.size
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source image dimensions must be positive")
    return source_width, source_height


def _inference_size(width: int, height: int) -> tuple[int, int]:
    """Align an exact requested output size to the model's latent grid."""

    return ((width + 31) // 32 * 32, (height + 31) // 32 * 32)


def _restore_output_size(image: Image.Image, width: int, height: int) -> Image.Image:
    if image.size == (width, height):
        return image
    restored = image.resize((width, height), Image.Resampling.LANCZOS)
    image.close()
    return restored


def main() -> int:
    args = parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    pipeline_class = (
        DreamLite2MobilePipeline
        if args.model_variant == "mobile"
        else DreamLite2Pipeline
    )
    images: list[Image.Image] = []
    output_image = None
    try:
        for path in args.images:
            images.append(_load_rgb(path))
        source_image = images[0] if images else None
        reference_images = images[1:]
        output_width, output_height = _resolve_output_size(
            source_image, args.width, args.height
        )
        inference_width, inference_height = output_width, output_height
        if source_image is None:
            task = "t2i"
            inference_width, inference_height = _inference_size(
                output_width, output_height
            )
        else:
            task = "compose" if reference_images else "edit"

        pipe = pipeline_class.from_pretrained(
            args.checkpoint,
            qwen_path=args.qwen_path,
            taef2_path=args.taef2_path,
            model_config=args.model_config,
            dtype=dtype,
            device_backend=args.device_backend,
            rollout_schedule=args.rollout_schedule,
        )
        num_steps = pipe.resolve_num_inference_steps(args.num_steps)
        print(
            f"[task] {task} variant={args.model_variant} "
            f"schedule={args.rollout_schedule} steps={num_steps} "
            f"size={output_width}x{output_height} "
            f"dtype={args.dtype}"
        )
        pipe.to(args.device)

        generator = torch.Generator().manual_seed(args.seed)
        output_image = pipe(
            prompt=args.prompt,
            image=source_image,
            reference_images=reference_images,
            generator=generator,
            height=inference_height,
            width=inference_width,
            num_inference_steps=num_steps,
            guidance_scale=args.guidance_scale,
            text_guidance_scale=args.text_guidance_scale,
            image_guidance_scale=args.image_guidance_scale,
            output="images",
        )[0]

        output_image = _restore_output_size(output_image, output_width, output_height)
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


if __name__ == "__main__":
    raise SystemExit(main())
