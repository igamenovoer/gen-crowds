"""Sample compiled terrain references on a generated track's time grid."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..compile import CompiledAvatarTrack, CrowdEpisode
from ..motion import AnimatedCrowd, SkeletonTrack
from ..scene import NavScene


@dataclass(frozen=True, slots=True)
class SupportSamples:
    reference_xyz: NDArray[np.float64]
    reference_indices: NDArray[np.intp]
    surface_ids: tuple[str, ...]
    portal_ids: tuple[str | None, ...]
    elevation_z: NDArray[np.float64]
    supported: NDArray[np.bool_]


def validate_crowd_inputs(scene: NavScene, episode: CrowdEpisode, crowd: AnimatedCrowd) -> None:
    if episode.scene_fingerprint != scene.fingerprint or crowd.scene_fingerprint != scene.fingerprint:
        raise ValueError("Scene fingerprint differs from episode or crowd")
    if crowd.episode_fingerprint != episode.fingerprint:
        raise ValueError("Crowd episode fingerprint differs from the supplied episode")
    if crowd.avatar_ids != episode.avatar_ids:
        raise ValueError("Crowd avatar IDs differ from the supplied episode")


def _elevations(
    scene: NavScene,
    points_xyz: NDArray[np.float64],
    reference_z: NDArray[np.float64],
    surface_ids: tuple[str, ...],
    portal_ids: tuple[str | None, ...],
    tolerance: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    elevations = reference_z.copy()
    supported = np.ones(len(elevations), dtype=bool)
    for i, (point, surface_id, portal_id) in enumerate(zip(points_xyz, surface_ids, portal_ids)):
        if portal_id is not None:
            continue
        loc = scene.locate_surface(
            (point[0], point[1], reference_z[i]),
            preferred_surface_id=surface_id,
            vertical_tolerance_m=tolerance,
        )
        supported[i] = loc.on_surface
        if loc.on_surface:
            elevations[i] = loc.elevation_z
    return elevations, supported


def sample_support(
    scene: NavScene,
    track: SkeletonTrack,
    avatar_episode: CompiledAvatarTrack,
    episode_timestamps_s: NDArray[np.float64],
    *,
    vertical_tolerance_m: float,
) -> SupportSamples:
    source_ts = np.asarray(episode_timestamps_s, dtype=np.float64)
    if source_ts.shape != (avatar_episode.num_frames,) or not np.all(np.isfinite(source_ts)):
        raise ValueError("episode timestamps must be finite and match the reference frame count")
    if np.any(np.diff(source_ts) <= 0):
        raise ValueError("episode timestamps must be strictly increasing")
    ts = track.timestamps_s
    reference = np.column_stack(
        [np.interp(ts, source_ts, col) for col in avatar_episode.positions_xyz.T]
    )
    # Continuous coordinates interpolate; labels switch at the nearest reference frame.
    indices = np.searchsorted(source_ts[:-1] + 0.5 * np.diff(source_ts), ts, side="left")
    surface_ids = tuple(avatar_episode.surface_ids[i] for i in indices)
    portal_ids = tuple(avatar_episode.active_portal_ids[i] for i in indices)
    z, supported = _elevations(
        scene, track.root_positions_xyz, reference[:, 2], surface_ids, portal_ids, vertical_tolerance_m
    )
    return SupportSamples(reference, indices, surface_ids, portal_ids, z, supported)


def foot_support(
    scene: NavScene,
    track: SkeletonTrack,
    support: SupportSamples,
    foot_index: int,
    *,
    vertical_tolerance_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    return _elevations(
        scene,
        track.joint_world_positions_xyz[:, foot_index],
        support.elevation_z,
        support.surface_ids,
        support.portal_ids,
        vertical_tolerance_m,
    )


def horizontal_speeds(
    xyz: NDArray[np.float64], timestamps_s: NDArray[np.float64]
) -> NDArray[np.float64]:
    if len(timestamps_s) == 1:
        return np.zeros(1)
    speeds = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1) / np.diff(timestamps_s)
    return np.r_[speeds[0], speeds]


def stance_foot_mask(
    foot_z: NDArray[np.float64], horizontal_speed: NDArray[np.float64], support_z: NDArray[np.float64],
    *, sole_offset_m: float, speed_threshold_mps: float, height_threshold_m: float,
) -> NDArray[np.bool_]:
    """Identify slow feet at stance height relative to the root's supporting surface."""
    return ((horizontal_speed <= speed_threshold_mps)
            & (foot_z <= support_z + sole_offset_m + height_threshold_m))
