"""Standalone DreamLite2 v2.7.3 inference package."""

from .bootstrap import prefer_installed_diffusers


prefer_installed_diffusers()

from .pipeline import DreamLite2Pipeline


__version__ = "1.0.0"

__all__ = ["DreamLite2Pipeline", "__version__"]
