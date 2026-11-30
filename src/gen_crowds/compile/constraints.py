"""Risk-adaptive neutral trajectory constraint scheduling for Stage 2 compilation."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from gen_crowds.motion.capabilities import MotionBackendCapabilities
from gen_crowds.motion.contracts import ConstraintSample, MotionAct, TightnessTier
from gen_crowds.scene import NavScene

from .types import CompilerConfig

_STRICT_DWELL_MODES: frozenset[str] = frozenset({"interact", "yield", "queue"})


def _wrap_angle_scalar(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _point_to_segment_dist_xy(
    x: float, y: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return math.hypot(x - ax, y - ay)
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / len_sq))
    return math.hypot(x - (ax + t * dx), y - (ay + t * dy))


def _nearest_bottleneck_id(
    scene: NavScene,
    surface_id: str,
    x: float,
    y: float,
    explicit_bn_id: str | None,
) -> str | None:
    if explicit_bn_id is not None:
        return explicit_bn_id
    best_id: str | None = None
    best_dist = math.inf
    for bid, bn in scene.bottlenecks.items():
        if bn.surface_id != surface_id:
            continue
        p0, p1 = bn.cross_section_xyz
        mx = 0.5 * (p0[0] + p1[0])
        my = 0.5 * (p0[1] + p1[1])
        dist_mid = math.hypot(x - mx, y - my)
        zone_mid = max(0.95, 0.85 * bn.width_m)
        in_zone = dist_mid <= zone_mid
        eff_dist = dist_mid
        if bn.staging_points_xyz is not None:
            s0, s1 = bn.staging_points_xyz
            dist_seg = _point_to_segment_dist_xy(x, y, s0[0], s0[1], s1[0], s1[1])
            if dist_seg <= max(0.55 * bn.width_m, 0.50):
                in_zone = True
                eff_dist = min(eff_dist, dist_seg)
        if in_zone and eff_dist < best_dist:
            best_dist = eff_dist
            best_id = bid
    return best_id


def _make_sample(
    *,
    frame_index: int,
    time_s: float,
    pos_xyz: NDArray[np.float64],
    heading_rad: float,
    speed_mps: float,
    tightness: TightnessTier,
    drift_budget_m: float,
    constrain_heading: bool,
    gaze_target_xyz: tuple[float, float, float] | None,
    surface_id: str,
    portal_id: str | None,
    bottleneck_id: str | None,
) -> ConstraintSample:
    return ConstraintSample(
        time_s=float(time_s),
        frame_index=int(frame_index),
        position_xyz=(float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])),
        heading_rad=float(heading_rad),
        speed_mps=max(0.0, float(speed_mps)),
        tightness=tightness,
        drift_budget_m=max(0.0, float(drift_budget_m)),
        constrain_heading=bool(constrain_heading),
        gaze_target_xyz=gaze_target_xyz,
        surface_id=surface_id,
        portal_id=portal_id,
        bottleneck_id=bottleneck_id,
    )


def build_avatar_constraints(
    *,
    scene: NavScene,
    timestamps_s: NDArray[np.float64],
    positions_xyz: NDArray[np.float64],
    headings_rad: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
    surface_ids: tuple[str, ...],
    active_portal_ids: tuple[str | None, ...],
    wall_clearances_m: NDArray[np.float64],
    nearest_neighbor_dists_m: NDArray[np.float64],
    acts: tuple[MotionAct, ...],
    body_radius_m: float,
    capabilities: MotionBackendCapabilities,
    config: CompilerConfig,
) -> tuple[
    tuple[TightnessTier, ...],
    NDArray[np.float64],
    tuple[ConstraintSample, ...],
    tuple[bool, ...],
    tuple[str | None, ...],
]:
    """Classify per-frame risk tiers and emit sparse/dense neutral Z-up ConstraintSamples."""
    n = int(timestamps_s.shape[0])
    expected_drift = float(capabilities.expected_drift_margin_m)

    # Map each frame to its owning MotionAct.
    frame_acts: list[MotionAct] = []
    act_start_frames: set[int] = {0, n - 1}
    act_idx = 0
    for t in range(n):
        ts = float(timestamps_s[t])
        while act_idx + 1 < len(acts) and ts >= acts[act_idx + 1].t_start_s - 1e-9:
            act_idx += 1
            act_start_frames.add(t)
        frame_acts.append(acts[act_idx])

    # Per-frame yaw rates.
    yaw_rates = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        dt = max(float(timestamps_s[t] - timestamps_s[t - 1]), 1e-9)
        yaw_rates[t] = abs(_wrap_angle_scalar(float(headings_rad[t] - headings_rad[t - 1]))) / dt
    if n > 1:
        yaw_rates[0] = yaw_rates[1]

    tiers: list[TightnessTier] = []
    drift_budgets = np.zeros(n, dtype=np.float64)
    constrain_headings: list[bool] = []
    bottleneck_ids: list[str | None] = []

    for t in range(n):
        act = frame_acts[t]
        sid = surface_ids[t]
        pid = active_portal_ids[t] or act.portal_id
        bid = _nearest_bottleneck_id(
            scene, sid, float(positions_xyz[t, 0]), float(positions_xyz[t, 1]), act.bottleneck_id
        )
        bottleneck_ids.append(bid)

        slack_wall = float(wall_clearances_m[t]) - body_radius_m
        nn = float(nearest_neighbor_dists_m[t])
        slack_pair = 0.5 * (nn - 2.0 * body_radius_m) if math.isfinite(nn) else math.inf
        local_slack = min(slack_wall, slack_pair)
        clamped_slack = max(0.0, local_slack)

        is_stationary_anchor = (
            act.mode in _STRICT_DWELL_MODES
            or (act.mode == "hold" and act.gaze_target_xyz is not None)
        ) and float(speeds_mps[t]) <= max(0.20, 2.0 * config.stationary_speed_threshold_mps)
        is_high_turn = float(yaw_rates[t]) > config.strict_yaw_rate_threshold_rad_s

        if (
            local_slack <= expected_drift + config.strict_slack_margin_m
            or pid is not None
            or bid is not None
            or is_stationary_anchor
            or is_high_turn
        ):
            tier: TightnessTier = "strict"
            budget = min(expected_drift, clamped_slack)
            lock_hdg = True
        elif local_slack <= expected_drift + config.moderate_slack_margin_m:
            tier = "moderate"
            budget = min(0.20, clamped_slack)
            lock_hdg = act.gaze_target_xyz is not None
        else:
            tier = "loose"
            budget = min(0.35, clamped_slack)
            lock_hdg = False

        tiers.append(tier)
        drift_budgets[t] = max(0.0, budget)
        constrain_headings.append(lock_hdg)

    drift_budgets.setflags(write=False)

    stride_map = {
        "strict": float(config.strict_stride_s),
        "moderate": float(config.moderate_stride_s),
        "loose": float(config.loose_stride_s),
    }

    samples: list[ConstraintSample] = []
    last_emitted_t = -math.inf
    for t in range(n):
        ts = float(timestamps_s[t])
        tier = tiers[t]
        tier_changed = t > 0 and (
            tiers[t] != tiers[t - 1]
            or bottleneck_ids[t] != bottleneck_ids[t - 1]
            or active_portal_ids[t] != active_portal_ids[t - 1]
        )
        mandatory = (t in act_start_frames) or tier_changed
        stride = stride_map[tier]
        if mandatory or (ts - last_emitted_t) >= (stride - 1e-9):
            act = frame_acts[t]
            pid = active_portal_ids[t] or act.portal_id
            samples.append(
                _make_sample(
                    frame_index=t,
                    time_s=ts,
                    pos_xyz=positions_xyz[t],
                    heading_rad=float(headings_rad[t]),
                    speed_mps=float(speeds_mps[t]),
                    tightness=tier,
                    drift_budget_m=float(drift_budgets[t]),
                    constrain_heading=constrain_headings[t],
                    gaze_target_xyz=act.gaze_target_xyz,
                    surface_id=surface_ids[t],
                    portal_id=pid,
                    bottleneck_id=bottleneck_ids[t],
                )
            )
            last_emitted_t = ts

    return (
        tuple(tiers),
        drift_budgets,
        tuple(samples),
        tuple(constrain_headings),
        tuple(bottleneck_ids),
    )
