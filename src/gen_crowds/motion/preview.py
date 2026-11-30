"""Deterministic zero-GPU 15-joint articulated humanoid MotionGenerator for CI and preview."""

from __future__ import annotations

import math

import numpy as np

from .capabilities import ContinuationMode, MotionBackendCapabilities
from .contracts import MotionWindowRequest, SkeletonSemantics, SkeletonTrack

PREVIEW_JOINT_NAMES: tuple[str, ...] = (
    "Hips",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "LeftShoulder",
    "LeftElbow",
    "LeftHand",
    "RightShoulder",
    "RightElbow",
    "RightHand",
    "LeftKnee",
    "LeftFoot",
    "RightKnee",
    "RightFoot",
)

PREVIEW_PARENT_INDICES: tuple[int, ...] = (
    -1,  # 0: Hips
    0,   # 1: Spine
    1,   # 2: Chest
    2,   # 3: Neck
    3,   # 4: Head
    2,   # 5: LeftShoulder
    5,   # 6: LeftElbow
    6,   # 7: LeftHand
    2,   # 8: RightShoulder
    8,   # 9: RightElbow
    9,   # 10: RightHand
    0,   # 11: LeftKnee
    11,  # 12: LeftFoot
    0,   # 13: RightKnee
    13,  # 14: RightFoot
)

PREVIEW_SEMANTICS = SkeletonSemantics(
    hips=0,
    head=4,
    left_foot=12,
    right_foot=14,
    left_hand=7,
    right_hand=10,
    torso_radius_m=0.22,
    body_capsules=(
        (0, 2, 0.20),
        (2, 4, 0.14),
        (5, 7, 0.06),
        (8, 10, 0.06),
        (0, 11, 0.10),
        (11, 12, 0.08),
        (0, 13, 0.10),
        (13, 14, 0.08),
    ),
)

_IDLE_MODES: frozenset[str] = frozenset({"hold", "interact", "queue", "yield"})


def _wrap_angle_scalar(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _quat_z(angle_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _quat_y(angle_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    return (math.cos(half), 0.0, math.sin(half), 0.0)


class KinematicPreviewGenerator:
    """CPU-only NumPy MotionGenerator synthesizing a 15-joint articulated Z-up humanoid."""

    def __init__(
        self,
        *,
        output_fps: float = 30.0,
        max_window_duration_s: float | None = 10.0,
        min_window_duration_s: float = 2.0,
        min_act_duration_s: float = 1.5,
        continuation_mode: ContinuationMode = "overlap_blend",
        overlap_duration_s: float = 0.5,
        max_concurrency: int = 1,
        synthetic_drift_m: float = 0.0,
        emit_local_rotations: bool = True,
    ) -> None:
        if not math.isfinite(float(synthetic_drift_m)) or float(synthetic_drift_m) < 0.0:
            raise ValueError(
                f"synthetic_drift_m must be finite and non-negative, got {synthetic_drift_m!r}"
            )
        self._synthetic_drift_m = float(synthetic_drift_m)
        self._emit_local_rotations = bool(emit_local_rotations)
        self._caps = MotionBackendCapabilities(
            backend_name="kinematic-preview",
            max_window_duration_s=max_window_duration_s,
            min_window_duration_s=min_window_duration_s,
            min_act_duration_s=min_act_duration_s,
            output_fps=output_fps,
            supported_constraints=(
                "root_2d_waypoints",
                "root_3d_waypoints",
                "root_heading",
                "fullbody_keyframe",
                "structured_acts",
            ),
            continuation_mode=continuation_mode,
            overlap_duration_s=overlap_duration_s,
            expected_drift_margin_m=max(0.05, self._synthetic_drift_m),
            max_accel_mps2=1.4,
            max_decel_mps2=1.8,
            max_yaw_rate_rad_s=2.4,
            max_speed_mps=2.8,
            max_concurrency=max_concurrency,
            skeleton_profile="preview-humanoid-15j",
            supports_batch=False,
        )

    def capabilities(self) -> MotionBackendCapabilities:
        return self._caps

    def generate_window(self, request: MotionWindowRequest) -> SkeletonTrack:
        n = request.num_frames
        j_count = len(PREVIEW_JOINT_NAMES)
        ts = request.timestamps_s
        roots = request.root_positions_xyz.copy()
        headings = request.root_headings_rad.copy()
        speeds = request.root_speeds_mps

        scale = float(request.height_m) / 1.75
        rng = np.random.default_rng(int(request.seed))

        # Optional deterministic smooth lateral drift (for downstream Stage 5 audit tests).
        if self._synthetic_drift_m > 0.0 and n > 2:
            direction = 1.0 if float(rng.uniform(-1.0, 1.0)) >= 0.0 else -1.0
            u = np.linspace(0.0, 1.0, n, dtype=np.float64)
            # Zero at window boundaries so seed_keyframe / seam endpoints stay aligned.
            env = np.sin(math.pi * u) ** 2
            # Respect tightness_override="strict" by attenuating drift (models tighter conditioning).
            scale_drift = 0.35 if request.tightness_override == "strict" else 1.0
            drift_mag = direction * self._synthetic_drift_m * scale_drift * env
            roots[:, 0] += -np.sin(headings) * drift_mag
            roots[:, 1] += np.cos(headings) * drift_mag

        # Map each frame to its active MotionAct for gaze & idle-posture cues.
        frame_gaze: list[tuple[float, float, float] | None] = [None] * n
        frame_idle: list[bool] = [False] * n
        act_idx = 0
        for t in range(n):
            cur_t = float(ts[t])
            while act_idx + 1 < len(request.acts) and cur_t > request.acts[act_idx].t_end_s + 1e-9:
                act_idx += 1
            if request.acts:
                act = request.acts[act_idx]
                frame_gaze[t] = act.gaze_target_xyz
                frame_idle[t] = act.mode in _IDLE_MODES

        # Continuous gait phase across frames (continuing from initial_pose.backend_state if provided).
        init_phase = 0.0
        if request.initial_pose is not None:
            raw_phase = request.initial_pose.backend_state.get("gait_phase")
            if isinstance(raw_phase, (int, float)) and math.isfinite(float(raw_phase)):
                init_phase = float(raw_phase)
        else:
            # Tiny deterministic per-seed phase offset so crowds don't march in lockstep.
            init_phase = float(rng.uniform(0.0, 2.0 * math.pi))

        phases = np.empty(n, dtype=np.float64)
        phases[0] = init_phase
        for t in range(1, n):
            dt = max(float(ts[t] - ts[t - 1]), 1e-6)
            spd = float(speeds[t])
            stride_len = max(0.55, (0.72 + 0.35 * spd) * scale)
            phases[t] = phases[t - 1] + 2.0 * math.pi * (spd * dt) / stride_len

        joints = np.empty((n, j_count, 3), dtype=np.float64)
        local_rot = (
            np.zeros((n, j_count, 4), dtype=np.float64) if self._emit_local_rotations else None
        )
        if local_rot is not None:
            local_rot[..., 0] = 1.0  # identity wxyz

        hip_h = 0.94 * scale
        spine_h = 1.15 * scale
        chest_h = 1.38 * scale
        neck_h = 1.52 * scale
        head_h = 1.66 * scale
        shoulder_lat = 0.20 * scale
        hip_lat = 0.10 * scale
        foot_ground_h = 0.05 * scale

        for t in range(n):
            rx, ry, rz = float(roots[t, 0]), float(roots[t, 1]), float(roots[t, 2])
            hdg = float(headings[t])
            fwd_x, fwd_y = math.cos(hdg), math.sin(hdg)
            left_x, left_y = -fwd_y, fwd_x

            spd = float(speeds[t])
            walk_amp = 0.0 if (frame_idle[t] and spd <= 0.12) else min(1.0, max(0.0, (spd - 0.06) / 0.50))
            phi = float(phases[t])

            # Vertical pelvis bounce during walk + subtle calm breathing during idle.
            bob_z = (
                0.025 * scale * walk_amp * abs(math.sin(phi))
                + 0.004 * scale * math.sin(2.0 * math.pi * 0.25 * float(ts[t]))
            )
            lean_fwd = 0.04 * scale * walk_amp

            def _world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
                return (
                    rx + lx * fwd_x + ly * left_x,
                    ry + lx * fwd_y + ly * left_y,
                    rz + lz,
                )

            # Spine & torso chain
            joints[t, 0] = _world(0.0, 0.0, hip_h + bob_z)
            joints[t, 1] = _world(0.5 * lean_fwd, 0.0, spine_h + bob_z)
            joints[t, 2] = _world(lean_fwd, 0.0, chest_h + bob_z)
            joints[t, 3] = _world(lean_fwd, 0.0, neck_h + bob_z)

            # Gaze-aligned head orientation (clamped within +/- 1.1 rad of body heading).
            head_rel_yaw = 0.0
            gaze = frame_gaze[t]
            if gaze is not None:
                gx = gaze[0] - rx
                gy = gaze[1] - ry
                if math.hypot(gx, gy) > 1e-3:
                    gaze_yaw = math.atan2(gy, gx)
                    head_rel_yaw = max(-1.1, min(1.1, _wrap_angle_scalar(gaze_yaw - hdg)))
            head_fwd_x = math.cos(hdg + head_rel_yaw)
            head_fwd_y = math.sin(hdg + head_rel_yaw)
            joints[t, 4] = (
                joints[t, 3, 0] + 0.03 * scale * head_fwd_x,
                joints[t, 3, 1] + 0.03 * scale * head_fwd_y,
                rz + head_h + bob_z,
            )

            # Legs: alternating stride + grounded stance foot.
            stride_l = 0.30 * scale * walk_amp * math.sin(phi)
            stride_r = 0.30 * scale * walk_amp * math.sin(phi + math.pi)
            lift_l = 0.11 * scale * walk_amp * max(0.0, math.cos(phi))
            lift_r = 0.11 * scale * walk_amp * max(0.0, math.cos(phi + math.pi))

            l_foot = _world(stride_l, hip_lat, foot_ground_h + lift_l)
            r_foot = _world(stride_r, -hip_lat, foot_ground_h + lift_r)
            l_knee = _world(
                0.5 * stride_l + 0.05 * scale + 0.07 * scale * walk_amp * max(0.0, math.cos(phi)),
                hip_lat,
                0.50 * hip_h + 0.5 * lift_l + 0.5 * bob_z,
            )
            r_knee = _world(
                0.5 * stride_r
                + 0.05 * scale
                + 0.07 * scale * walk_amp * max(0.0, math.cos(phi + math.pi)),
                -hip_lat,
                0.50 * hip_h + 0.5 * lift_r + 0.5 * bob_z,
            )
            joints[t, 11] = l_knee
            joints[t, 12] = l_foot
            joints[t, 13] = r_knee
            joints[t, 14] = r_foot

            # Arms: counter-swing opposite the legs.
            arm_l = -0.24 * scale * walk_amp * math.sin(phi)
            arm_r = -0.24 * scale * walk_amp * math.sin(phi + math.pi)
            joints[t, 5] = _world(lean_fwd, shoulder_lat, chest_h - 0.02 * scale + bob_z)
            joints[t, 6] = _world(
                lean_fwd + 0.55 * arm_l - 0.02 * scale,
                shoulder_lat + 0.03 * scale,
                1.08 * scale + bob_z,
            )
            joints[t, 7] = _world(
                lean_fwd + arm_l + 0.04 * scale,
                shoulder_lat + 0.02 * scale,
                0.84 * scale + 0.03 * scale * abs(arm_l / max(scale, 1e-6)) + bob_z,
            )
            joints[t, 8] = _world(lean_fwd, -shoulder_lat, chest_h - 0.02 * scale + bob_z)
            joints[t, 9] = _world(
                lean_fwd + 0.55 * arm_r - 0.02 * scale,
                -(shoulder_lat + 0.03 * scale),
                1.08 * scale + bob_z,
            )
            joints[t, 10] = _world(
                lean_fwd + arm_r + 0.04 * scale,
                -(shoulder_lat + 0.02 * scale),
                0.84 * scale + 0.03 * scale * abs(arm_r / max(scale, 1e-6)) + bob_z,
            )

            if local_rot is not None:
                local_rot[t, 0] = _quat_z(hdg)
                local_rot[t, 4] = _quat_z(head_rel_yaw)
                local_rot[t, 5] = _quat_y(-0.65 * walk_amp * math.sin(phi))
                local_rot[t, 8] = _quat_y(-0.65 * walk_amp * math.sin(phi + math.pi))
                local_rot[t, 11] = _quat_y(0.55 * walk_amp * math.sin(phi))
                local_rot[t, 13] = _quat_y(0.55 * walk_amp * math.sin(phi + math.pi))

        return SkeletonTrack(
            avatar_id=request.avatar_id,
            fps=request.output_fps,
            timestamps_s=ts,
            joint_names=PREVIEW_JOINT_NAMES,
            parent_indices=PREVIEW_PARENT_INDICES,
            semantics=PREVIEW_SEMANTICS,
            joint_world_positions_xyz=joints,
            root_positions_xyz=roots,
            root_headings_rad=headings,
            local_joint_rotations=local_rot,
            rotation_format="quat_wxyz" if local_rot is not None else None,
            backend_metadata={
                "generator": "kinematic-preview",
                "synthetic_drift_m": self._synthetic_drift_m,
                "tail_backend_state": {"gait_phase": float(phases[-1])},
            },
        )
