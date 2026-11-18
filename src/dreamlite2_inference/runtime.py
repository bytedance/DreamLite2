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

"""Minimal CUDA/Ascend runtime setup."""

from __future__ import annotations

import importlib.util
import os
import shutil


_CONFIGURED_BACKEND: str | None = None


def detect_backend(requested: str = "auto") -> str:
    """Resolve ``auto`` to Ascend or CUDA without allocating a device."""

    requested = requested.lower()
    if requested not in {"auto", "ascend", "cuda", "cpu"}:
        raise ValueError(
            f"Unsupported device backend {requested!r}; use auto/ascend/cuda/cpu"
        )
    if requested != "auto":
        return requested
    device_type = os.environ.get("ARNOLD_DEVICE_TYPE", "")
    if "Ascend" in device_type:
        return "ascend"
    if (
        importlib.util.find_spec("torch_npu") is not None
        and shutil.which("npu-smi") is not None
    ):
        return "ascend"
    return "cuda"


def configure_backend(requested: str = "auto") -> str:
    """Configure CPU, CUDA, or the Ascend compatibility shim."""

    global _CONFIGURED_BACKEND
    backend = detect_backend(requested)
    if _CONFIGURED_BACKEND is not None:
        if _CONFIGURED_BACKEND != backend:
            raise RuntimeError(
                f"Backend already configured as {_CONFIGURED_BACKEND}, "
                f"cannot switch to {backend}"
            )
        return backend

    import torch

    if backend == "ascend":
        os.environ.setdefault("ARNOLD_DEVICE_TYPE", "Ascend")
        try:
            import torch_npu  # noqa: F401
            from torch_npu.contrib import transfer_to_npu  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "Ascend backend requested but torch_npu is unavailable. "
                "Install the torch_npu build matching PyTorch and CANN."
            ) from error
    elif backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA backend requested but torch.cuda.is_available() is false"
        )

    _CONFIGURED_BACKEND = backend
    return backend
