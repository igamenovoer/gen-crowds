"""Autonomous stateful crowd simulation for general 3D scenes."""

from ._core import core_version, cpp_standard

__version__ = core_version()

__all__ = [
    "__version__",
    "core_version",
    "cpp_standard",
]
