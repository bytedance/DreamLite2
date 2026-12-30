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
from PIL import Image

from dreamlite2 import DreamLite2Pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DreamLite2 T2I / Edit / Compose inference")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", action="append", default=[], help="Source image followed by references")
    parser.add_argument("--output", help="Output path (defaults to a filename based on the prompt)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-backend", choices=("cuda", "ascend"), default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--text-guidance-scale", type=float, default=4.0)
    parser.add_argument("--image-guidance-scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def run_inference(args: argparse.Namespace, pipeline_class: type[DreamLite2Pipeline]) -> None:
    from diffusers.utils import load_image

    if (args.width is None) != (args.height is None):
        raise SystemExit("--width and --height must be provided together")

    images = [load_image(str(Path(path).expanduser())) for path in args.image]
    source = images[0] if images else None
    width, height = source.size if source is not None else (1024, 1024)
    if args.width is not None:
        width, height = args.width, args.height
        if width <= 0 or height <= 0:
            raise SystemExit("--width and --height must be positive")

    inference_width, inference_height = width, height
    if source is None:
        inference_width = (width + 31) // 32 * 32
        inference_height = (height + 31) // 32 * 32

    pipe = pipeline_class.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16,
        device_backend=args.device_backend,
    ).to(args.device)
    image = pipe(
        prompt=args.prompt,
        image=source,
        reference_images=images[1:],
        generator=torch.Generator().manual_seed(args.seed),
        height=inference_height,
        width=inference_width,
        num_inference_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        text_guidance_scale=args.text_guidance_scale,
        image_guidance_scale=args.image_guidance_scale,
    )[0]

    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)

    filename = args.prompt.replace(" ", "_").replace("/", "_")
    filename = filename.encode()[:251].decode(errors="ignore")  # Leave room for .png.
    out_path = Path(args.output).expanduser() if args.output else Path(f"{filename}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    print(f"Image saved to {out_path}")


def main() -> None:
    parser = build_parser()
    parser.add_argument("--model_id", type=str, default="./models/DreamLite2-base")
    run_inference(parser.parse_args(), DreamLite2Pipeline)


if __name__ == "__main__":
    main()
