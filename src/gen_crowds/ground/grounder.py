"""Ground single tracks or a complete animated crowd."""

from dataclasses import replace
from inspect import signature

import numpy as np
from numpy.typing import NDArray

from ..compile import CompiledAvatarTrack, CrowdEpisode
from ..motion import AnimatedCrowd, SkeletonTrack
from ..scene import NavScene
from .protocol import GroundingBackend
from .support import validate_crowd_inputs
from .types import (
    AvatarGroundingReport,
    GroundedTrackResult,
    GroundingConfig,
    GroundingResult,
    Stage4GroundingReport,
)
from .vertical import NavSceneVerticalGrounder


def _grounding_options(
    backend: GroundingBackend | None, config: GroundingConfig | None
) -> tuple[GroundingBackend, GroundingConfig]:
    if backend is None:
        backend = NavSceneVerticalGrounder()
    if not isinstance(backend, GroundingBackend):
        raise TypeError("backend must implement GroundingBackend.ground_track")
    if config is None:
        config = GroundingConfig()
    if not isinstance(config, GroundingConfig):
        raise TypeError("config must be a GroundingConfig")
    return backend, config


def ground_skeleton_track(
    scene: NavScene,
    track: SkeletonTrack,
    avatar_episode: CompiledAvatarTrack,
    episode_timestamps_s: NDArray[np.float64],
    *,
    backend: GroundingBackend | None = None,
    config: GroundingConfig | None = None,
) -> GroundedTrackResult:
    if avatar_episode.avatar_id != track.avatar_id:
        raise ValueError(f"Reference avatar_id does not match track {track.avatar_id!r}")
    backend, config = _grounding_options(backend, config)

    fn = backend.ground_track
    args = (scene, track, avatar_episode, episode_timestamps_s)
    # Backends using only track-local information may omit the episode clock.
    try:
        parameters = signature(fn)
    except (TypeError, ValueError):
        parameters = None  # Native callables can omit Python signature metadata.
    if parameters is not None:
        try:
            parameters.bind(*args, config=config)
        except TypeError:
            parameters.bind(*args[:3], config=config)
            args = args[:3]
    result = fn(*args, config=config)
    aid = track.avatar_id
    if not isinstance(result, GroundedTrackResult) or not isinstance(result.track, SkeletonTrack):
        raise ValueError(f"Grounding backend returned an invalid track for {aid!r}")
    if not isinstance(result.report, AvatarGroundingReport) or result.report.avatar_id != aid:
        raise ValueError(f"Grounding backend returned an invalid report for {aid!r}")
    grounded = result.track
    for name in ("avatar_id", "num_frames", "joint_names", "parent_indices", "semantics", "fps"):
        if getattr(grounded, name) != getattr(track, name):
            raise ValueError(f"Grounding backend returned mismatched {name} for {aid!r}")
    if not np.array_equal(grounded.timestamps_s, track.timestamps_s):
        raise ValueError(f"Grounding backend returned mismatched timestamps_s for {aid!r}")
    if grounded.artifact_refs != track.artifact_refs:
        raise ValueError(f"Grounding backend changed artifact_refs for {aid!r}")
    if track.local_joint_rotations is not None and grounded.local_joint_rotations is None:
        raise ValueError(f"Grounding backend discarded local_joint_rotations for {aid!r}")
    return result


def ground_animated_crowd(
    scene: NavScene,
    episode: CrowdEpisode,
    crowd: AnimatedCrowd,
    *,
    backend: GroundingBackend | None = None,
    config: GroundingConfig | None = None,
) -> GroundingResult:
    validate_crowd_inputs(scene, episode, crowd)
    backend, config = _grounding_options(backend, config)
    tracks = {}
    reports = {}
    for aid in crowd.avatar_ids:
        result = ground_skeleton_track(
            scene,
            crowd.tracks[aid],
            episode.avatars[aid],
            episode.timestamps_s,
            backend=backend,
            config=config,
        )
        tracks[aid] = result.track
        reports[aid] = result.report
    grounded = replace(crowd, tracks=tracks, fingerprint="")
    return GroundingResult(grounded, Stage4GroundingReport(type(backend).__name__, reports))
