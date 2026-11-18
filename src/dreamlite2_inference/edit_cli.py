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

"""Shared command-line helpers for distilled Edit and Compose inference."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps

from .dmd import resolve_dmd_contract, select_dmd_buckets
from .pipeline import DreamLite2Pipeline


PROJECT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_DIR / "outputs"


@dataclass(frozen=True)
class ReferenceCase:
    case_id: str
    prompt: str
    image_paths: tuple[Path, ...]
    default_output: str


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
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
    """Resolve a case ID shortcut or validate the explicit CLI inputs."""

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
    reference_count = sum(
        path is not None for path in explicit_image_paths[1:]
    )
    if source is None or (task == "compose" and reference_count < 1):
        requirement = "--input-image" if task == "edit" else (
            "--base-image and at least one --reference-image"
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

        print(
            f"[{task}] mode=dmd images={len(images)} "
            f"target={height}x{width}"
        )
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
