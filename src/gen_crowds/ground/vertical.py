"""Deterministic per-frame vertical grounding on walkable terrain."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ..compile import CompiledAvatarTrack
from ..compile.fairing import _gaussian_kernel
from ..motion import SkeletonTrack
from ..scene import NavScene
from .support import foot_support, horizontal_speeds, sample_support, stance_foot_mask
from .types import AvatarGroundingReport, GroundedTrackResult, GroundingConfig


def _smooth(values: NDArray[np.float64], sigma_frames: float) -> NDArray[np.float64]:
    if values.size == 1 or sigma_frames <= 1e-6 or np.ptp(values) < 1e-9:
        return values.copy()
    # Edge padding keeps an elevated plateau level at either end of the clip.
    kernel = _gaussian_kernel(min(sigma_frames, float(values.size)))
    radius = len(kernel) // 2
    return np.convolve(np.pad(values, radius, mode="edge"), kernel, mode="valid")


class NavSceneVerticalGrounder:
    """Lift world joints to their support, then fit slow stance feet to local slope."""

    def ground_track(
        self,
        scene: NavScene,
        track: SkeletonTrack,
        avatar_episode: CompiledAvatarTrack,
        episode_timestamps_s: NDArray[np.float64],
        *,
        config: GroundingConfig,
    ) -> GroundedTrackResult:
        support = sample_support(
            scene,
            track,
            avatar_episode,
            episode_timestamps_s,
            vertical_tolerance_m=config.vertical_tolerance_m,
        )
        feet = tuple(dict.fromkeys((track.semantics.left_foot, track.semantics.right_foot)))
        joints = track.joint_world_positions_xyz.copy()
        roots = track.root_positions_xyz.copy()
        foot_z = joints[:, feet, 2]
        lowest_z = np.min(foot_z, axis=1)
        offset = config.foot_sole_offset_m
        if offset is None:
            offset = float(np.clip(np.percentile(lowest_z - roots[:, 2], 5), 0.0, 0.12))

        floors = []
        supported_feet = []
        for foot in feet:
            floor, supported = foot_support(
                scene, track, support, foot, vertical_tolerance_m=config.vertical_tolerance_m
            )
            floors.append(floor)
            supported_feet.append(supported)
        targets = np.column_stack(floors) + offset
        # The lowest foot sets the whole-body shift. A stance already grounded on its
        # own (possibly lower) patch of sloped terrain also needs zero vertical shift.
        raw_shift = support.elevation_z + offset - lowest_z
        local_residual = (foot_z - targets).min(axis=1)
        grounded = (np.abs(local_residual) < 1e-4) & (np.abs(roots[:, 2] - support.elevation_z) < 1e-4)
        raw_shift[grounded] = 0.0
        sigma_frames = config.vertical_smoothing_sigma_s * track.fps
        shift = np.maximum(_smooth(raw_shift, sigma_frames), raw_shift - config.max_penetration_m)
        shift[grounded] = 0.0
        joints[:, :, 2] += shift[:, None]
        roots[:, 2] = support.elevation_z

        max_adjust = 0.0
        unsupported = ~support.supported
        parent_shifts = {}
        for column, foot in enumerate(feet):
            residual = joints[:, foot, 2] - targets[:, column]
            # Use the pre-adjustment stance height above the root's local floor.
            # On a slope a planted foot downhill of the root can lie below this level.
            speed = horizontal_speeds(joints[:, foot], track.timestamps_s)
            stance = stance_foot_mask(
                joints[:, foot, 2],
                speed,
                support.elevation_z,
                sole_offset_m=offset,
                speed_threshold_mps=config.stance_speed_threshold_mps,
                height_threshold_m=config.stance_height_threshold_m,
            )
            unsupported |= stance & ~supported_feet[column]
            if config.adjust_slope_feet:
                slope = np.abs(floors[column] - support.elevation_z) > 1e-8
                on_slope = slope & support.supported & supported_feet[column] & ~grounded
                active = stance & on_slope
                delta = np.where(
                    active, np.clip(-residual, -config.max_foot_adjust_m, config.max_foot_adjust_m), 0.0
                )
                delta = np.where(active, _smooth(delta, sigma_frames * 0.5), 0.0)
                # Even a moving swing foot can strike uphill terrain. First absorb
                # penetration locally, within the same differential adjustment budget.
                minimum_delta = np.clip(
                    -residual - config.max_penetration_m, 0.0, config.max_foot_adjust_m
                )
                delta = np.where(
                    on_slope & (minimum_delta > 0), np.maximum(delta, minimum_delta), delta
                )
                joints[:, foot, 2] += delta
                max_adjust = max(max_adjust, float(np.max(np.abs(delta))))
                parent = track.parent_indices[foot]
                if parent >= 0 and parent != track.semantics.hips and parent not in feet:
                    parent_shifts.setdefault(parent, []).append(delta)
        for parent, deltas in parent_shifts.items():
            joints[:, parent, 2] += 0.5 * np.mean(deltas, axis=0)

        # If a foot exhausted its adjustment budget, translate the pose just far
        # enough to respect the penetration limit under each supported foot.
        residuals = joints[:, feet, 2] - targets
        supported_residuals = np.where(np.column_stack(supported_feet), residuals, np.inf)
        clearance_lift = np.maximum(-supported_residuals.min(axis=1) - config.max_penetration_m, 0.0)
        joints[:, :, 2] += clearance_lift[:, None]
        shift += clearance_lift
        lowest_residual = (residuals + clearance_lift[:, None]).min(axis=1)
        report = AvatarGroundingReport(
            avatar_id=track.avatar_id,
            max_vertical_lift_m=float(np.max(np.abs(shift))),
            max_foot_adjust_m=max_adjust,
            max_stance_gap_m=max(0.0, float(np.max(lowest_residual))),
            max_foot_penetration_m=max(0.0, -float(np.min(lowest_residual))),
            unsupported_frames=int(np.count_nonzero(unsupported)),
        )
        metadata = dict(
            track.backend_metadata,
            grounding_backend=type(self).__name__,
            max_vertical_lift_m=report.max_vertical_lift_m,
            max_foot_adjust_m=max_adjust,
        )
        return GroundedTrackResult(
            replace(
                track,
                joint_world_positions_xyz=joints,
                root_positions_xyz=roots,
                backend_metadata=metadata,
            ),
            report,
        )
