"""Interface for a caller-provided track grounding backend."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..compile import CompiledAvatarTrack
from ..motion import SkeletonTrack
from ..scene import NavScene
from .types import GroundedTrackResult, GroundingConfig


@runtime_checkable
class GroundingBackend(Protocol):
    def ground_track(
        self,
        scene: NavScene,
        track: SkeletonTrack,
        avatar_episode: CompiledAvatarTrack,
        episode_timestamps_s: NDArray[np.float64],
        *,
        config: GroundingConfig,
    ) -> GroundedTrackResult: ...
