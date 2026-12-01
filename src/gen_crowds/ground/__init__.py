"""Stage 4 terrain grounding and stance contact adaptation."""

from .grounder import ground_animated_crowd, ground_skeleton_track
from .protocol import GroundingBackend
from .types import (
    AvatarGroundingReport,
    GroundedTrackResult,
    GroundingConfig,
    GroundingResult,
    Stage4GroundingReport,
)
from .vertical import NavSceneVerticalGrounder

__all__ = [
    "AvatarGroundingReport",
    "GroundedTrackResult",
    "GroundingBackend",
    "GroundingConfig",
    "GroundingResult",
    "NavSceneVerticalGrounder",
    "Stage4GroundingReport",
    "ground_animated_crowd",
    "ground_skeleton_track",
]
