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

"""DreamLite2 EMA checkpoint resolution and strict loading."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from .models import DreamLite2Transformer2DModel


@dataclass(frozen=True)
class CheckpointPaths:
    root: Path
    ema_file: Path
    family: str


def resolve_checkpoint(
    value: str | Path,
    *,
    family_hint: str | None = None,
) -> CheckpointPaths:
    """Resolve standard ``transformer_ema``/``generator_ema`` or flat EMA layouts.

    Accepted layouts:
      - ``.../transformer_ema/diffusion_pytorch_model.safetensors``
      - ``.../generator_ema/diffusion_pytorch_model.safetensors``
      - ``<dir>/{transformer_ema,generator_ema}/diffusion_pytorch_model.safetensors``
      - experiment dir containing ``checkpoint-*/generator_ema/...``
      - flat ``<dir>/diffusion_pytorch_model.safetensors`` where the family is
        taken from ``family_hint`` and defaults to ``transformer``.
    """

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
                "Checkpoint file must be named " "diffusion_pytorch_model.safetensors"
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
                candidate = child / "generator_ema" / "diffusion_pytorch_model.safetensors"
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
    """Load only constructor fields accepted by the bundled model class."""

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
    """Strictly load the DreamLite2 EMA transformer on one accelerator."""

    transformer = DreamLite2Transformer2DModel(**config)
    state_dict = load_file(str(ema_file), device="cpu")
    transformer.load_state_dict(state_dict, strict=True)
    del state_dict
    return transformer.to(device=device, dtype=dtype).requires_grad_(False).eval()
