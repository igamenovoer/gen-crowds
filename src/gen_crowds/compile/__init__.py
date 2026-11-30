"""Stage 2 Motion-Act Compiler: offline editorial bridge from Stage 1 SimulationTrace to CrowdEpisode."""

from .coalesce import coalesce_behavior_spans, refresh_act_speed_stats
from .compiler import compile_crowd_episode
from .constraints import build_avatar_constraints
from .fairing import FairedAvatarData, FairingResult, fair_crowd_trajectories
from .io import (
    EPISODE_SCHEMA_VERSION,
    compute_crowd_episode_fingerprint,
    crowd_episode_to_payload,
    load_crowd_episode,
    save_crowd_episode,
)
from .types import (
    CompiledAvatarTrack,
    CompilerConfig,
    ConstraintSample,
    CrowdEpisode,
    MotionAct,
    MotionBackendCapabilities,
    MotionWindow,
    SeamKind,
    Stage2Audit,
    TightnessTier,
    WindowSeam,
)
from .windowing import segment_avatar_windows

__all__ = [
    "EPISODE_SCHEMA_VERSION",
    "CompiledAvatarTrack",
    "CompilerConfig",
    "ConstraintSample",
    "CrowdEpisode",
    "FairedAvatarData",
    "FairingResult",
    "MotionAct",
    "MotionBackendCapabilities",
    "MotionWindow",
    "SeamKind",
    "Stage2Audit",
    "TightnessTier",
    "WindowSeam",
    "build_avatar_constraints",
    "coalesce_behavior_spans",
    "compile_crowd_episode",
    "compute_crowd_episode_fingerprint",
    "crowd_episode_to_payload",
    "fair_crowd_trajectories",
    "load_crowd_episode",
    "refresh_act_speed_stats",
    "save_crowd_episode",
    "segment_avatar_windows",
]
