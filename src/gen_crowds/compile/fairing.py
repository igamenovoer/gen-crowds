"""Clearance-verified kinematic trajectory and heading fairing with local binary-backoff rollback."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from gen_crowds.motion.capabilities import MotionBackendCapabilities
from gen_crowds.motion.contracts import MotionAct
from gen_crowds.scene import NavScene
from gen_crowds.sim.trace import SimulationTrace

from .types import CompilerConfig

_STATIONARY_MODES: frozenset[str] = frozenset({"hold", "interact", "queue", "yield"})


@dataclass(frozen=True, slots=True)
class FairedAvatarData:
    """Cleared, grounded, and kinematically faired per-avatar arrays before constraint/window passes."""

    avatar_id: str
    positions_xyz: NDArray[np.float64]
    velocities_xyz: NDArray[np.float64]
    headings_rad: NDArray[np.float64]
    speeds_mps: NDArray[np.float64]
    wall_clearances_m: NDArray[np.float64]
    nearest_neighbor_dists_m: NDArray[np.float64]
    max_displacement_m: float


@dataclass(frozen=True, slots=True)
class FairingResult:
    """Joint multi-avatar fairing output plus audit diagnostics."""

    avatars: Mapping[str, FairedAvatarData]
    fairing_rollbacks: int
    new_wall_breaches: int
    raw_min_wall_clearance_m: float
    compiled_min_wall_clearance_m: float
    raw_min_pairwise_distance_m: float | None
    compiled_min_pairwise_distance_m: float | None
    raw_peak_yaw_rate_rad_s: float
    compiled_peak_yaw_rate_rad_s: float
    raw_peak_accel_mps2: float
    compiled_peak_accel_mps2: float
    max_root_displacement_m: float


def _wrap_angle(rad: NDArray[np.float64]) -> NDArray[np.float64]:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _gaussian_kernel(sigma_frames: float) -> NDArray[np.float64]:
    if sigma_frames <= 1e-6:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(math.ceil(3.0 * sigma_frames)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma_frames) ** 2)
    k /= float(np.sum(k))
    return k


def _convolve_zero_padded(arr: NDArray[np.float64], kernel: NDArray[np.float64]) -> NDArray[np.float64]:
    if kernel.size <= 1 or arr.shape[0] <= 2:
        return arr.copy()
    pad = kernel.size // 2
    if arr.ndim == 1:
        padded = np.pad(arr, (pad, pad), mode="constant", constant_values=0.0)
        return np.convolve(padded, kernel, mode="valid")
    out = np.empty_like(arr)
    for col in range(arr.shape[1]):
        padded = np.pad(arr[:, col], (pad, pad), mode="constant", constant_values=0.0)
        out[:, col] = np.convolve(padded, kernel, mode="valid")
    return out


def _compute_velocities(
    positions_xyz: NDArray[np.float64], timestamps_s: NDArray[np.float64]
) -> NDArray[np.float64]:
    n = positions_xyz.shape[0]
    if n <= 1:
        return np.zeros_like(positions_xyz)
    vel = np.empty_like(positions_xyz)
    dt0 = max(float(timestamps_s[1] - timestamps_s[0]), 1e-9)
    vel[0] = (positions_xyz[1] - positions_xyz[0]) / dt0
    dtn = max(float(timestamps_s[-1] - timestamps_s[-2]), 1e-9)
    vel[-1] = (positions_xyz[-1] - positions_xyz[-2]) / dtn
    if n > 2:
        dt_mid = np.maximum(timestamps_s[2:] - timestamps_s[:-2], 1e-9)[:, None]
        vel[1:-1] = (positions_xyz[2:] - positions_xyz[:-2]) / dt_mid
    return vel


def _peak_yaw_rate(headings_rad: NDArray[np.float64], timestamps_s: NDArray[np.float64]) -> float:
    if headings_rad.size <= 1:
        return 0.0
    d_ang = np.abs(_wrap_angle(np.diff(headings_rad)))
    dts = np.maximum(np.diff(timestamps_s), 1e-9)
    return float(np.max(d_ang / dts))


def _peak_accel(positions_xyz: NDArray[np.float64], timestamps_s: NDArray[np.float64]) -> float:
    if positions_xyz.shape[0] <= 2:
        return 0.0
    dts = np.maximum(np.diff(timestamps_s), 1e-9)
    v_seg = np.diff(positions_xyz[:, :2], axis=0) / dts[:, None]
    dt_acc = 0.5 * (dts[:-1] + dts[1:])
    acc = np.linalg.norm(np.diff(v_seg, axis=0), axis=1) / np.maximum(dt_acc, 1e-9)
    return float(np.max(acc)) if acc.size > 0 else 0.0


def _fair_free_segment_xy(
    raw_seg_xy: NDArray[np.float64],
    *,
    dt_s: float,
    sigma_s: float,
    max_accel_mps2: float,
    max_decel_mps2: float,
    max_speed_mps: float,
) -> NDArray[np.float64]:
    length = raw_seg_xy.shape[0]
    if length <= 2:
        return raw_seg_xy.copy()

    # Chord-residual zero-phase Gaussian fairing: straight lines are invariant,
    # endpoints remain pinned identically, high-frequency zig-zags are smoothed.
    t_norm = np.linspace(0.0, 1.0, length, dtype=np.float64)[:, None]
    chord = (1.0 - t_norm) * raw_seg_xy[0:1] + t_norm * raw_seg_xy[-1:]
    residual = raw_seg_xy - chord
    if sigma_s > 0.0:
        kernel = _gaussian_kernel(sigma_s / max(dt_s, 1e-6))
        smooth_res = _convolve_zero_padded(residual, kernel)
        smooth_res[0] = 0.0
        smooth_res[-1] = 0.0
        cand = chord + smooth_res
    else:
        cand = raw_seg_xy.copy()

    # In-place acceleration/deceleration relaxation without shifting global timing.
    dt = max(dt_s, 1e-6)
    max_lat = max(max_accel_mps2, max_decel_mps2)
    for _ in range(8):
        updated = cand.copy()
        changed = False
        for k in range(1, length - 1):
            v_prev = (cand[k] - cand[k - 1]) / dt
            v_next = (cand[k + 1] - cand[k]) / dt
            spd_prev = float(np.hypot(v_prev[0], v_prev[1]))
            spd_next = float(np.hypot(v_next[0], v_next[1]))
            a_vec = (v_next - v_prev) / dt
            a_mag = float(np.hypot(a_vec[0], a_vec[1]))
            limit = max_accel_mps2 if spd_next >= spd_prev else max_decel_mps2
            eff_limit = min(max_lat, limit)
            excess = a_mag > eff_limit * 1.01
            over_speed = max(spd_prev, spd_next) > max_speed_mps * 1.01
            if excess or over_speed:
                mid = 0.5 * (cand[k - 1] + cand[k + 1])
                step = 0.40 if over_speed else min(0.45, 0.5 * (1.0 - eff_limit / max(a_mag, 1e-9)))
                updated[k] = cand[k] + step * (mid - cand[k])
                changed = True
        cand = updated
        if not changed:
            break
    cand[0] = raw_seg_xy[0]
    cand[-1] = raw_seg_xy[-1]
    return cand


def _build_candidate_xy_and_pinned(
    raw_pos: NDArray[np.float64],
    raw_speeds: NDArray[np.float64],
    timestamps_s: NDArray[np.float64],
    surface_ids: tuple[str, ...],
    active_portal_ids: tuple[str | None, ...],
    acts: tuple[MotionAct, ...],
    *,
    dt_s: float,
    capabilities: MotionBackendCapabilities,
    config: CompilerConfig,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    n = raw_pos.shape[0]
    cand_xy = raw_pos[:, :2].copy()
    pinned = np.zeros(n, dtype=np.bool_)
    if n <= 2:
        pinned[:] = True
        return cand_xy, pinned

    pinned[0] = True
    pinned[-1] = True

    # Pin all portal frames and surface-transition boundary frames.
    for t in range(n):
        if active_portal_ids[t] is not None:
            pinned[t] = True
        if t > 0 and surface_ids[t] != surface_ids[t - 1]:
            pinned[t - 1] = True
            pinned[t] = True

    # Stationary dwell anchoring: detect low-speed runs inside stationary acts
    # whose XY spread stays small (<= 0.15 m) and smoothly anchor them to median XY.
    stationary_mask = np.zeros(n, dtype=np.bool_)
    for act in acts:
        if act.mode not in _STATIONARY_MODES:
            continue
        in_act = (timestamps_s >= act.t_start_s - 1e-9) & (timestamps_s <= act.t_end_s + 1e-9)
        low = in_act & (~pinned) & (raw_speeds <= config.stationary_speed_threshold_mps)
        # Process contiguous low-speed runs inside this stationary act.
        idx = 0
        while idx < n:
            if not low[idx]:
                idx += 1
                continue
            end = idx
            while end + 1 < n and low[end + 1]:
                end += 1
            run_len = end - idx + 1
            if run_len >= 3:
                seg_xy = raw_pos[idx : end + 1, :2]
                anchor_xy = np.median(seg_xy, axis=0)
                spread = float(np.max(np.linalg.norm(seg_xy - anchor_xy[None, :], axis=1)))
                if spread <= 0.15:
                    stationary_mask[idx : end + 1] = True
                    # Blend interior frames smoothly onto anchor_xy; keep edges continuous.
                    cand_xy[idx + 1 : end] = anchor_xy[None, :]
                    pinned[idx] = True
                    pinned[end] = True
            idx = end + 1

    # Free-locomotion fairing on each contiguous segment between pinned/stationary boundaries.
    barrier = pinned | stationary_mask
    t = 0
    while t < n - 1:
        if barrier[t] and not barrier[t + 1]:
            s0 = t
            s1 = t + 1
            while s1 < n - 1 and not barrier[s1]:
                s1 += 1
            if s1 - s0 >= 2:
                cand_xy[s0 : s1 + 1] = _fair_free_segment_xy(
                    raw_pos[s0 : s1 + 1, :2],
                    dt_s=dt_s,
                    sigma_s=config.fairing_sigma_s,
                    max_accel_mps2=capabilities.max_accel_mps2,
                    max_decel_mps2=capabilities.max_decel_mps2,
                    max_speed_mps=capabilities.max_speed_mps,
                )
            t = s1
        else:
            t += 1

    return cand_xy, pinned


def _count_conflict_clusters(mask: NDArray[np.bool_]) -> int:
    if not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask, [False]))
    starts = np.where((~padded[:-1]) & padded[1:])[0]
    return int(starts.size)


def _attenuate_alpha(
    alpha: NDArray[np.float64],
    bad_mask: NDArray[np.bool_],
    *,
    radius: int,
    hard_zero: bool,
) -> None:
    n = alpha.shape[0]
    bad_indices = np.where(bad_mask)[0]
    if bad_indices.size == 0:
        return
    core = np.zeros(n, dtype=np.bool_)
    for idx in bad_indices:
        lo = max(0, int(idx) - radius)
        hi = min(n, int(idx) + radius + 1)
        core[lo:hi] = True
    if hard_zero:
        alpha[core] = 0.0
    else:
        alpha[core] *= 0.5
        # Smooth 2-frame feather outside the core rollback window.
        feather = 2
        for idx in np.where(core)[0]:
            for delta in range(1, feather + 1):
                w = 0.5 + 0.5 * (delta / (feather + 1))
                for nb in (int(idx) - delta, int(idx) + delta):
                    if 0 <= nb < n and not core[nb]:
                        alpha[nb] = min(alpha[nb], alpha[nb] * w + (1.0 - w) * alpha[int(idx)])


def _fair_headings(
    positions_xyz: NDArray[np.float64],
    velocities_xyz: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
    raw_headings_rad: NDArray[np.float64],
    timestamps_s: NDArray[np.float64],
    acts: tuple[MotionAct, ...],
    *,
    dt_s: float,
    capabilities: MotionBackendCapabilities,
    config: CompilerConfig,
) -> NDArray[np.float64]:
    n = positions_xyz.shape[0]
    if n <= 1:
        return raw_headings_rad.copy()

    # Map each frame to its owning MotionAct for gaze lookup during stationary dwells.
    act_gaze: list[tuple[float, float, float] | None] = [None] * n
    act_idx = 0
    for t in range(n):
        ts = float(timestamps_s[t])
        while act_idx + 1 < len(acts) and ts > acts[act_idx].t_end_s + 1e-9:
            act_idx += 1
        if acts:
            act_gaze[t] = acts[act_idx].gaze_target_xyz

    target = np.empty(n, dtype=np.float64)
    last_hdg = float(raw_headings_rad[0])
    for t in range(n):
        if speeds_mps[t] > config.stationary_speed_threshold_mps:
            vx, vy = float(velocities_xyz[t, 0]), float(velocities_xyz[t, 1])
            if math.hypot(vx, vy) > 1e-6:
                last_hdg = math.atan2(vy, vx)
        elif act_gaze[t] is not None:
            g = act_gaze[t]
            assert g is not None
            dx = g[0] - float(positions_xyz[t, 0])
            dy = g[1] - float(positions_xyz[t, 1])
            if math.hypot(dx, dy) > 1e-4:
                last_hdg = math.atan2(dy, dx)
        target[t] = last_hdg

    unwrapped = np.unwrap(target)
    if config.fairing_sigma_s > 0.0 and n > 2:
        sigma_h = min(config.fairing_sigma_s, 0.18)
        kernel = _gaussian_kernel(sigma_h / max(dt_s, 1e-6))
        t_norm = np.linspace(0.0, 1.0, n, dtype=np.float64)
        chord = (1.0 - t_norm) * unwrapped[0] + t_norm * unwrapped[-1]
        res = unwrapped - chord
        smooth_res = _convolve_zero_padded(res, kernel)
        smooth_res[0] = 0.0
        smooth_res[-1] = 0.0
        unwrapped = chord + smooth_res

    # Pin initial heading to Stage 1 start heading (nearest branch) and enforce slew-rate bound.
    start_delta = float(_wrap_angle(np.array([float(raw_headings_rad[0]) - unwrapped[0]]))[0])
    unwrapped[0] = unwrapped[0] + start_delta
    max_rate = float(capabilities.max_yaw_rate_rad_s)
    clamped = unwrapped.copy()
    for t in range(1, n):
        max_step = max_rate * max(float(timestamps_s[t] - timestamps_s[t - 1]), 1e-9)
        diff = clamped[t] - clamped[t - 1]
        if diff > max_step:
            clamped[t] = clamped[t - 1] + max_step
        elif diff < -max_step:
            clamped[t] = clamped[t - 1] - max_step

    return _wrap_angle(clamped)


def _compute_nearest_neighbors(
    ordered_ids: list[str],
    positions_by_id: Mapping[str, NDArray[np.float64]],
    vertical_tolerance_m: float,
) -> tuple[dict[str, NDArray[np.float64]], float | None]:
    n_frames = next(iter(positions_by_id.values())).shape[0] if ordered_ids else 0
    nn_map: dict[str, NDArray[np.float64]] = {
        aid: np.full(n_frames, np.inf, dtype=np.float64) for aid in ordered_ids
    }
    min_pair = math.inf
    for i in range(len(ordered_ids)):
        aid_a = ordered_ids[i]
        pos_a = positions_by_id[aid_a]
        for j in range(i + 1, len(ordered_ids)):
            aid_b = ordered_ids[j]
            pos_b = positions_by_id[aid_b]
            dz = np.abs(pos_a[:, 2] - pos_b[:, 2])
            compat = dz < vertical_tolerance_m
            if not np.any(compat):
                continue
            d_xy = np.hypot(pos_a[:, 0] - pos_b[:, 0], pos_a[:, 1] - pos_b[:, 1])
            masked = np.where(compat, d_xy, np.inf)
            nn_map[aid_a] = np.minimum(nn_map[aid_a], masked)
            nn_map[aid_b] = np.minimum(nn_map[aid_b], masked)
            cand = float(np.min(masked))
            if cand < min_pair:
                min_pair = cand
    return nn_map, (min_pair if math.isfinite(min_pair) else None)


def fair_crowd_trajectories(
    *,
    scene: NavScene,
    trace: SimulationTrace,
    acts_by_avatar: Mapping[str, tuple[MotionAct, ...]],
    capabilities: MotionBackendCapabilities,
    config: CompilerConfig,
    body_radii_m: Mapping[str, float],
    planning_radii_m: Mapping[str, float],
    frozen_actor_ids: Collection[str] = (),
) -> FairingResult:
    """Fair all N avatars' 3D trajectories while re-verifying wall and pairwise clearance."""
    ordered_ids = sorted(trace.avatars.keys())
    if isinstance(frozen_actor_ids, (str, bytes)):
        raise ValueError("frozen_actor_ids must be a collection of actor IDs")
    frozen = frozenset(frozen_actor_ids)
    if frozen.difference(ordered_ids):
        raise ValueError(f"unknown frozen actor IDs: {sorted(frozen.difference(ordered_ids))}")
    ts = trace.timestamps_s
    dt_s = float(trace.dt_s)
    n_frames = int(ts.size)
    tol = float(config.clearance_tolerance_m)

    if not ordered_ids:
        return FairingResult(
            avatars={},
            fairing_rollbacks=0,
            new_wall_breaches=0,
            raw_min_wall_clearance_m=0.0,
            compiled_min_wall_clearance_m=0.0,
            raw_min_pairwise_distance_m=None,
            compiled_min_pairwise_distance_m=None,
            raw_peak_yaw_rate_rad_s=0.0,
            compiled_peak_yaw_rate_rad_s=0.0,
            raw_peak_accel_mps2=0.0,
            compiled_peak_accel_mps2=0.0,
            max_root_displacement_m=0.0,
        )

    raw_pos_map: dict[str, NDArray[np.float64]] = {}
    cand_xy_map: dict[str, NDArray[np.float64]] = {}
    alpha_map: dict[str, NDArray[np.float64]] = {}
    wall_floor_map: dict[str, NDArray[np.float64]] = {}
    raw_seg_clr_map: dict[str, NDArray[np.float64]] = {}

    raw_min_wall = math.inf
    raw_peak_yaw = 0.0
    raw_peak_acc = 0.0

    for aid in ordered_ids:
        tr = trace.avatars[aid]
        raw_pos = tr.positions_xyz
        raw_pos_map[aid] = raw_pos
        raw_peak_yaw = max(raw_peak_yaw, _peak_yaw_rate(tr.headings_rad, ts))
        raw_peak_acc = max(raw_peak_acc, _peak_accel(raw_pos, ts))
        if tr.wall_clearances_m.size > 0:
            raw_min_wall = min(raw_min_wall, float(np.min(tr.wall_clearances_m)))

        if aid in frozen:
            cand_xy = raw_pos[:, :2].copy()
            pinned = np.ones(n_frames, dtype=np.bool_)
        else:
            cand_xy, pinned = _build_candidate_xy_and_pinned(
                raw_pos,
                tr.speeds_mps,
                ts,
                tr.surface_ids,
                tr.active_portal_ids,
                acts_by_avatar[aid],
                dt_s=dt_s,
                capabilities=capabilities,
                config=config,
            )
        cand_xy_map[aid] = cand_xy

        # Only enable alpha = 1.0 where candidate actually moves away from raw.
        moved = np.linalg.norm(cand_xy - raw_pos[:, :2], axis=1) > 1e-9
        alpha = np.where((~pinned) & moved, 1.0, 0.0)
        alpha_map[aid] = alpha

        # Per-avatar wall clearance floor: never degrade below Stage 1's clearance floor
        # or planning_radius_m (whichever is tighter at frame t).
        non_portal_mask = np.array([p is None for p in tr.active_portal_ids], dtype=np.bool_)
        if np.any(non_portal_mask):
            ep_wall_floor = float(np.min(tr.wall_clearances_m[non_portal_mask]))
        else:
            ep_wall_floor = float(np.min(tr.wall_clearances_m))
        plan_r = float(planning_radii_m[aid])
        target_floor = max(plan_r, ep_wall_floor)
        wall_floor_map[aid] = np.minimum(tr.wall_clearances_m, target_floor) - tol

        # Cache raw segment clearance for same-surface non-portal transitions where fairing moves.
        seg_clr = np.full(max(0, n_frames - 1), np.inf, dtype=np.float64)
        for t in range(1, n_frames):
            if (
                tr.active_portal_ids[t - 1] is None
                and tr.active_portal_ids[t] is None
                and tr.surface_ids[t - 1] == tr.surface_ids[t]
                and (alpha[t - 1] > 0.0 or alpha[t] > 0.0)
            ):
                seg_clr[t - 1] = scene.segment_clearance(
                    raw_pos[t - 1], raw_pos[t], surface_id=tr.surface_ids[t]
                )
        raw_seg_clr_map[aid] = seg_clr

    if not math.isfinite(raw_min_wall):
        raw_min_wall = 0.0

    # Precompute raw pairwise distance floors across all vertically compatible pairs.
    _, raw_min_pair = _compute_nearest_neighbors(
        ordered_ids, raw_pos_map, config.vertical_tolerance_m
    )
    pair_floors: dict[tuple[str, str], NDArray[np.float64]] = {}
    pair_raw_overlap: dict[tuple[str, str], NDArray[np.bool_]] = {}
    for i in range(len(ordered_ids)):
        aid_a = ordered_ids[i]
        pa = raw_pos_map[aid_a]
        for j in range(i + 1, len(ordered_ids)):
            aid_b = ordered_ids[j]
            pb = raw_pos_map[aid_b]
            dz = np.abs(pa[:, 2] - pb[:, 2])
            compat = dz < config.vertical_tolerance_m
            if not np.any(compat):
                continue
            d_xy = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1])
            masked = np.where(compat, d_xy, np.inf)
            raw_min_ab = float(np.min(masked))
            target_ab = max(
                float(planning_radii_m[aid_a]) + float(planning_radii_m[aid_b]),
                raw_min_ab,
            )
            pair_floors[(aid_a, aid_b)] = np.minimum(d_xy, target_ab) - tol
            r_body_sum = float(body_radii_m[aid_a]) + float(body_radii_m[aid_b])
            pair_raw_overlap[(aid_a, aid_b)] = compat & (d_xy < (r_body_sum - 1e-6))

    def _evaluate_positions_and_conflicts() -> tuple[
        dict[str, NDArray[np.float64]],
        dict[str, NDArray[np.float64]],
        dict[str, NDArray[np.bool_]],
    ]:
        cur_pos_map: dict[str, NDArray[np.float64]] = {}
        cur_wclr_map: dict[str, NDArray[np.float64]] = {}
        bad_map: dict[str, NDArray[np.bool_]] = {
            aid: np.zeros(n_frames, dtype=np.bool_) for aid in ordered_ids
        }

        for aid in ordered_ids:
            tr = trace.avatars[aid]
            raw_pos = raw_pos_map[aid]
            alpha = alpha_map[aid]
            cand_xy = cand_xy_map[aid]
            wfloor = wall_floor_map[aid]
            body_r = float(body_radii_m[aid])

            cur_pos = raw_pos.copy()
            cur_wclr = tr.wall_clearances_m.copy()
            moved_indices = np.where(alpha > 1e-9)[0]
            for idx in moved_indices:
                t = int(idx)
                a_w = float(alpha[t])
                bx = (1.0 - a_w) * float(raw_pos[t, 0]) + a_w * float(cand_xy[t, 0])
                by = (1.0 - a_w) * float(raw_pos[t, 1]) + a_w * float(cand_xy[t, 1])
                raw_z = float(raw_pos[t, 2])
                sid = tr.surface_ids[t]
                loc = scene.locate_surface(
                    (bx, by, raw_z),
                    preferred_surface_id=sid,
                    vertical_tolerance_m=config.vertical_tolerance_m,
                )
                if not loc.on_surface or loc.surface_id != sid:
                    bad_map[aid][t] = True
                    continue
                cq = scene.query_clearance((bx, by, loc.elevation_z), surface_id=sid)
                if not cq.inside:
                    bad_map[aid][t] = True
                    continue
                cur_pos[t, 0] = bx
                cur_pos[t, 1] = by
                cur_pos[t, 2] = loc.elevation_z
                cur_wclr[t] = cq.signed_clearance_m

                raw_breach = float(tr.wall_clearances_m[t]) < (body_r - 1e-6)
                new_breach = cq.signed_clearance_m < (body_r - 1e-6)
                if cq.signed_clearance_m < float(wfloor[t]) or (new_breach and not raw_breach):
                    bad_map[aid][t] = True

            # Verify sub-segment clearance on moved same-surface non-portal steps.
            raw_seg = raw_seg_clr_map[aid]
            for t in range(1, n_frames):
                if (
                    (alpha[t - 1] > 1e-9 or alpha[t] > 1e-9)
                    and not bad_map[aid][t - 1]
                    and not bad_map[aid][t]
                    and tr.active_portal_ids[t - 1] is None
                    and tr.active_portal_ids[t] is None
                    and tr.surface_ids[t - 1] == tr.surface_ids[t]
                ):
                    sid = tr.surface_ids[t]
                    sc = scene.segment_clearance(cur_pos[t - 1], cur_pos[t], surface_id=sid)
                    req_seg = min(float(raw_seg[t - 1]), float(wfloor[t - 1]), float(wfloor[t]))
                    if sc < req_seg:
                        bad_map[aid][t - 1] = True
                        bad_map[aid][t] = True

            cur_pos_map[aid] = cur_pos
            cur_wclr_map[aid] = cur_wclr

        # All-pairs clearance verification across vertically compatible avatars.
        for (aid_a, aid_b), pfloor in pair_floors.items():
            pa = cur_pos_map[aid_a]
            pb = cur_pos_map[aid_b]
            dz = np.abs(pa[:, 2] - pb[:, 2])
            compat = dz < config.vertical_tolerance_m
            if not np.any(compat):
                continue
            d_xy = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1])
            r_body_sum = float(body_radii_m[aid_a]) + float(body_radii_m[aid_b])
            new_ovlp = compat & (d_xy < (r_body_sum - 1e-6)) & (~pair_raw_overlap[(aid_a, aid_b)])
            viol = compat & ((d_xy < pfloor) | new_ovlp)
            if not np.any(viol):
                continue
            alpha_a = alpha_map[aid_a]
            alpha_b = alpha_map[aid_b]
            for t in np.where(viol)[0]:
                ti = int(t)
                if alpha_a[ti] > 1e-9:
                    bad_map[aid_a][ti] = True
                if alpha_b[ti] > 1e-9:
                    bad_map[aid_b][ti] = True

        return cur_pos_map, cur_wclr_map, bad_map

    rollback_radius = max(2, int(round(config.fairing_sigma_s / max(dt_s, 1e-6))))
    fairing_rollbacks = 0

    cur_pos_map, cur_wclr_map, bad_map = _evaluate_positions_and_conflicts()
    for step in range(config.max_backoff_steps):
        if not any(bool(np.any(bad_map[aid])) for aid in ordered_ids):
            break
        hard_zero = step == (config.max_backoff_steps - 1)
        for aid in ordered_ids:
            clusters = _count_conflict_clusters(bad_map[aid])
            if clusters > 0:
                fairing_rollbacks += clusters
                _attenuate_alpha(
                    alpha_map[aid],
                    bad_map[aid],
                    radius=rollback_radius,
                    hard_zero=hard_zero,
                )
        cur_pos_map, cur_wclr_map, bad_map = _evaluate_positions_and_conflicts()

    # Absolute safety guarantee: revert any residual bad frame straight to alpha = 0.0.
    if any(bool(np.any(bad_map[aid])) for aid in ordered_ids):
        for aid in ordered_ids:
            if np.any(bad_map[aid]):
                fairing_rollbacks += _count_conflict_clusters(bad_map[aid])
                alpha_map[aid][bad_map[aid]] = 0.0
        cur_pos_map, cur_wclr_map, _ = _evaluate_positions_and_conflicts()

    # Recompute nearest-neighbor distances, velocities, speeds, smooth headings, and audit stats.
    nn_map, compiled_min_pair = _compute_nearest_neighbors(
        ordered_ids, cur_pos_map, config.vertical_tolerance_m
    )

    faired_avatars: dict[str, FairedAvatarData] = {}
    compiled_min_wall = math.inf
    compiled_peak_yaw = 0.0
    compiled_peak_acc = 0.0
    max_root_disp = 0.0
    new_wall_breaches = 0

    for aid in ordered_ids:
        tr = trace.avatars[aid]
        pos = cur_pos_map[aid]
        wclr = cur_wclr_map[aid]
        if aid in frozen:
            vel = tr.velocities_xyz.copy()
            spd = tr.speeds_mps.copy()
            hdg = tr.headings_rad.copy()
        else:
            vel = _compute_velocities(pos, ts)
            spd = np.hypot(vel[:, 0], vel[:, 1])
            hdg = _fair_headings(
                pos,
                vel,
                spd,
                tr.headings_rad,
                ts,
                acts_by_avatar[aid],
                dt_s=dt_s,
                capabilities=capabilities,
                config=config,
            )
        disp = float(np.max(np.linalg.norm(pos - tr.positions_xyz, axis=1)))
        max_root_disp = max(max_root_disp, disp)

        if wclr.size > 0:
            compiled_min_wall = min(compiled_min_wall, float(np.min(wclr)))
            body_r = float(body_radii_m[aid])
            raw_breaches = tr.wall_clearances_m < (body_r - 1e-6)
            new_breaches = (wclr < (body_r - 1e-6)) & (~raw_breaches)
            new_wall_breaches += int(np.sum(new_breaches))

        compiled_peak_yaw = max(compiled_peak_yaw, _peak_yaw_rate(hdg, ts))
        compiled_peak_acc = max(compiled_peak_acc, _peak_accel(pos, ts))

        for arr in (pos, vel, hdg, spd, wclr, nn_map[aid]):
            arr.setflags(write=False)

        faired_avatars[aid] = FairedAvatarData(
            avatar_id=aid,
            positions_xyz=pos,
            velocities_xyz=vel,
            headings_rad=hdg,
            speeds_mps=spd,
            wall_clearances_m=wclr,
            nearest_neighbor_dists_m=nn_map[aid],
            max_displacement_m=disp,
        )

    if not math.isfinite(compiled_min_wall):
        compiled_min_wall = 0.0

    return FairingResult(
        avatars=faired_avatars,
        fairing_rollbacks=fairing_rollbacks,
        new_wall_breaches=new_wall_breaches,
        raw_min_wall_clearance_m=float(raw_min_wall),
        compiled_min_wall_clearance_m=float(compiled_min_wall),
        raw_min_pairwise_distance_m=raw_min_pair,
        compiled_min_pairwise_distance_m=compiled_min_pair,
        raw_peak_yaw_rate_rad_s=float(raw_peak_yaw),
        compiled_peak_yaw_rate_rad_s=float(compiled_peak_yaw),
        raw_peak_accel_mps2=float(raw_peak_acc),
        compiled_peak_accel_mps2=float(compiled_peak_acc),
        max_root_displacement_m=float(max_root_disp),
    )
