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
import os
from pathlib import Path

import torch
from PIL import Image, ImageOps


PROJECT_DIR = Path(__file__).resolve().parent

from dreamlite2 import DreamLite2MobilePipeline, DreamLite2Pipeline


DEFAULT_FIBO_SCHEDULER_PATH = "/mnt/bn/humangen-hl2/models/Fibo-2.0-dev"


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
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Denoising steps (default: Base 20 for fibo2_native; Mobile 4)",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="T2I CFG scale (default: Base 7.5 for fibo2_native; Mobile 1)",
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
        choices=("student_default", "fibo2_native"),
        default="fibo2_native",
        help="Benchmark-aligned schedule; fibo2_native is the default",
    )
    parser.add_argument(
        "--fibo-scheduler-path",
        default=os.environ.get(
            "FIBO_SCHEDULER_PATH",
            DEFAULT_FIBO_SCHEDULER_PATH,
        ),
        help="Fibo-2.0 root containing scheduler/scheduler_config.json",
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


def main() -> int:
    args = parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    task_images = _load_task_images(args)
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
            else 20 if args.rollout_schedule == "fibo2_native" else 30
        )
    guidance_scale = args.guidance_scale
    if args.model_variant == "mobile":
        guidance_scale = 1.0
    elif guidance_scale is None:
        guidance_scale = 7.5 if args.rollout_schedule == "fibo2_native" else 4.5

    output_image = None
    try:
        print(
            f"[task] {args.task} variant={args.model_variant} "
            f"schedule={args.rollout_schedule} steps={num_steps} "
            f"size={args.height}x{args.width} "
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
            fibo_scheduler_path=args.fibo_scheduler_path,
        )
        pipe.to(args.device)

        generator = torch.Generator().manual_seed(args.seed)
        if args.task == "t2i":
            output_image = pipe(
                prompt=args.prompt,
                generator=generator,
                height=args.height,
                width=args.width,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                output="images",
            )[0]
        else:
            output_image = pipe.edit(
                prompt=args.prompt,
                images=task_images,
                generator=generator,
                height=args.height,
                width=args.width,
                num_inference_steps=num_steps,
                text_guidance_scale=args.text_guidance_scale,
                image_guidance_scale=args.image_guidance_scale,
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
        for image in task_images:
            image.close()


if __name__ == "__main__":
    raise SystemExit(main())
