"""Import-path safeguards for the standalone inference package."""

from __future__ import annotations

import os
import sys
from pathlib import Path


_KNOWN_STALE_ROOT = Path("/opt/tiger/efficient_diffusion")


def prefer_installed_diffusers() -> None:
    """Keep Arnold's stale editable Diffusers fork out of this process.

    The source project historically injected ``/opt/tiger/efficient_diffusion``
    through a ``.pth`` file. This standalone package vendors only DreamLite's
    custom model and intentionally uses the environment's installed Diffusers.
    """

    stale_root = Path(
        os.environ.get(
            "DREAMLITE_STALE_DIFFUSERS_ROOT",
            str(_KNOWN_STALE_ROOT),
        )
    )
    resolved_root = stale_root.resolve()
    normalized = str(resolved_root)

    def is_stale_entry(entry: str) -> bool:
        if not entry:
            return False
        try:
            Path(entry).resolve().relative_to(resolved_root)
        except (OSError, ValueError):
            return False
        return True

    sys.path[:] = [entry for entry in sys.path if not is_stale_entry(entry)]
    loaded = sys.modules.get("diffusers")
    loaded_path = getattr(loaded, "__file__", "") if loaded else ""
    if loaded_path and str(loaded_path).startswith(normalized):
        raise RuntimeError(
            "A stale Diffusers module was imported before DreamLite2. "
            "Start a fresh Python process or remove "
            f"{normalized} from PYTHONPATH."
        )
