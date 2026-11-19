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


PROJECT_DIR = Path(__file__).resolve().parent

from dreamlite2 import DreamLite2MobilePipeline, DreamLite2Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DreamLite2 T2I / Edit / Compose inference"
    )
    parser.add_argument("checkpoint", help="DreamLite2 checkpoint directory")
    parser.add_argument(
        "--model-variant",
        choices=("base", "mobile"),
        default="base",
        help="Base uses CFG; Mobile uses distilled four-step CFG-free inference",
    )
    parser.add_argument("--qwen-path", required=True, help="Qwen3.5-0.8B directory")
    parser.add_argument("--taef2-path", required=True, help="TAEF2 weight file")
    parser.add_argument("--model-config", default=None)
    parser.add_argument(
        "--task",
        choices=("t2i", "edit", "compose"),
        default="t2i",
        help="t2i: text-to-image; edit: one source image; compose: source + references",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--output",
        default=str(PROJECT_DIR / "outputs" / "dreamlite2.png"),
    )
    parser.add_argument(
        "--image",
        "--input-image",
        "--base-image",
        dest="image",
        default=None,
        help="Source/base image for --task edit or --task compose",
    )
    parser.add_argument(
        "--reference-image",
        action="append",
        default=None,
        help="Reference image 2+ for --task compose; repeat for each reference",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-backend",
        choices=("auto", "ascend", "cuda"),
        default="auto",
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
        choices=("base_default", "student_default"),
        default="base_default",
        help="Sampling schedule; base_default is the default",
    )
    return parser.parse_args()


def _load_rgb(path: str | Path) -> Image.Image:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input image does not exist: {resolved}")
    with Image.open(resolved) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _load_task_images(args: argparse.Namespace) -> list[Image.Image]:
    if args.task == "t2i":
        if args.image is not None or args.reference_image:
            raise SystemExit(
                "--task t2i does not accept --image/--reference-image"
            )
        return []
    if args.task == "edit":
        if args.image is None:
            raise SystemExit("--task edit requires --image/--input-image")
        if args.reference_image:
            raise SystemExit(
                "--task edit accepts one image; use --task compose for references"
            )
        return [_load_rgb(args.image)]
    if args.image is None:
        raise SystemExit("--task compose requires --image/--base-image")
    if not args.reference_image:
        raise SystemExit(
            "--task compose requires at least one --reference-image"
        )
    return [
        _load_rgb(args.image),
        *[_load_rgb(path) for path in args.reference_image],
    ]


def _resolve_output_size(
    task: str,
    images: list[Image.Image],
    width: int | None,
    height: int | None,
) -> tuple[int, int]:
    if (width is None) != (height is None):
        raise SystemExit("--width and --height must be provided together")
    if width is not None and height is not None:
        if width <= 0 or height <= 0:
            raise SystemExit("--width and --height must be positive")
        return width, height
    if task == "t2i":
        return 1024, 1024
    if not images:
        raise RuntimeError(f"{task} requires a source image")
    source_width, source_height = images[0].size
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source image dimensions must be positive")
    return source_width, source_height


def _inference_size(width: int, height: int) -> tuple[int, int]:
    """Align an exact requested output size to the model's latent grid."""

    return ((width + 31) // 32 * 32, (height + 31) // 32 * 32)


def _restore_output_size(
    image: Image.Image,
    width: int,
    height: int,
) -> Image.Image:
    if image.size == (width, height):
        return image
    restored = image.resize((width, height), Image.Resampling.LANCZOS)
    image.close()
    return restored


def main() -> int:
    args = parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    task_images = _load_task_images(args)
    output_width, output_height = _resolve_output_size(
        args.task,
        task_images,
        args.width,
        args.height,
    )
    inference_width, inference_height = _inference_size(
        output_width,
        output_height,
    )
    pipeline_class = (
        DreamLite2MobilePipeline
        if args.model_variant == "mobile"
        else DreamLite2Pipeline
    )
    num_steps = args.num_steps
    if num_steps is None:
        num_steps = (
            4
            if args.model_variant == "mobile"
            else 20 if args.rollout_schedule == "base_default" else 30
        )
    guidance_scale = args.guidance_scale
    if args.model_variant == "mobile":
        guidance_scale = 1.0
    elif guidance_scale is None:
        guidance_scale = 7.5 if args.rollout_schedule == "base_default" else 4.5

    output_image = None
    try:
        print(
            f"[task] {args.task} variant={args.model_variant} "
            f"schedule={args.rollout_schedule} steps={num_steps} "
            f"size={output_width}x{output_height} "
            f"dtype={args.dtype}"
        )
        pipe = pipeline_class.from_pretrained(
            args.checkpoint,
            qwen_path=args.qwen_path,
            taef2_path=args.taef2_path,
            model_config=args.model_config,
            dtype=dtype,
            device_backend=args.device_backend,
            rollout_schedule=args.rollout_schedule,
        )
        pipe.to(args.device)

        generator = torch.Generator().manual_seed(args.seed)
        if args.task == "t2i":
            output_image = pipe(
                prompt=args.prompt,
                generator=generator,
                height=inference_height,
                width=inference_width,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                output="images",
            )[0]
        else:
            output_image = pipe.edit(
                prompt=args.prompt,
                images=task_images,
                generator=generator,
                height=inference_height,
                width=inference_width,
                num_inference_steps=num_steps,
                text_guidance_scale=args.text_guidance_scale,
                image_guidance_scale=args.image_guidance_scale,
                output="images",
            )[0]

        output_image = _restore_output_size(
            output_image,
            output_width,
            output_height,
        )
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_image.save(output_path)
        print(f"[done] {output_path}")
        return 0
    finally:
        if output_image is not None:
            output_image.close()
        for image in task_images:
            image.close()


if __name__ == "__main__":
    raise SystemExit(main())
