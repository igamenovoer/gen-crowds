"""Model-blind pluggable MotionGenerator protocols."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .capabilities import MotionBackendCapabilities
from .contracts import MotionWindowRequest, SkeletonTrack


@runtime_checkable
class MotionGenerator(Protocol):
    """Minimal model-blind interface implemented by built-in or external motion backends."""

    def capabilities(self) -> MotionBackendCapabilities:
        """Declare this backend's model-agnostic operating envelope."""
        ...

    def generate_window(self, request: MotionWindowRequest) -> SkeletonTrack:
        """Synthesize a single Z-up SkeletonTrack matching the requested window."""
        ...


@runtime_checkable
class BatchMotionGenerator(MotionGenerator, Protocol):
    """Optional extension for generators that benefit from explicit batched window submission."""

    def generate_batch(self, requests: Sequence[MotionWindowRequest]) -> Sequence[SkeletonTrack]:
        """Synthesize an ordered batch of independent windows and return matching SkeletonTracks."""
        ...
