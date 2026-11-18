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

"""DreamLite2 DMD inference contract and config-defined schedule."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from .checkpoint import CheckpointPaths, resolve_checkpoint


DMD_CONFIG_SCHEDULE = "dmd_config"
DMD5_CONFIG_SCHEDULE = DMD_CONFIG_SCHEDULE  # backward-compatible alias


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


DMD5Config = DMDConfig  # backward-compatible alias


# Built-in DMD4 contract copied from the training config
# configs/train_configs/dreamlite2_dmd/
# dreamlite2_v2_7_3_dmd4_from_step20k_ema_unify_pix1024_v3_5.yaml.
# Inference no longer needs that YAML (or any config.yaml next to the
# checkpoint); pass --dmd-config only to override these values.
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
    """Return the built-in DMD4 contract unless an explicit YAML overrides it."""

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


load_dmd5_config = load_dmd_config  # backward-compatible alias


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
