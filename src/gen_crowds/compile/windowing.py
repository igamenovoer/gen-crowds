"""Seam-aware MotionWindow segmentation respecting backend duration and continuation limits."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
import math

import numpy as np
from numpy.typing import NDArray

from gen_crowds.motion.capabilities import MotionBackendCapabilities
from gen_crowds.motion.contracts import ConstraintSample, MotionAct, TightnessTier, WindowSeam

from .coalesce import _speed_stats_for_interval
from .types import CompilerConfig, MotionWindow

_STATIONARY_SEAM_MODES: frozenset[str] = frozenset({"interact", "hold", "queue", "yield"})


def _wrap_angle_scalar(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _clip_acts_to_window(
    acts: Sequence[MotionAct],
    timestamps_s: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
    t_start_s: float,
    t_end_s: float,
) -> tuple[MotionAct, ...]:
    clipped: list[MotionAct] = []
    for act in acts:
        if act.t_end_s < t_start_s - 1e-9 or act.t_start_s > t_end_s + 1e-9:
            continue
        c0 = max(act.t_start_s, t_start_s)
        c1 = min(act.t_end_s, t_end_s)
        if c1 < c0:
            continue
        if (t_end_s - t_start_s) > 1e-6 and (c1 - c0) < 1e-6:
            continue
        mean_spd, peak_spd = _speed_stats_for_interval(timestamps_s, speeds_mps, c0, c1)
        clipped.append(
            MotionAct(
                act_id=act.act_id,
                t_start_s=c0,
                t_end_s=c1,
                mode=act.mode,
                gait=act.gait,
                action_tag=act.action_tag,
                mean_speed_mps=mean_spd,
                peak_speed_mps=peak_spd,
                goal_id=act.goal_id,
                gaze_target_xyz=act.gaze_target_xyz,
                interaction_peer_id=act.interaction_peer_id,
                portal_id=act.portal_id,
                bottleneck_id=act.bottleneck_id,
                style_tags=act.style_tags,
            )
        )
    if not clipped and acts:
        # Single-frame or boundary window fallback.
        mid = 0.5 * (t_start_s + t_end_s)
        best = min(acts, key=lambda a: abs(0.5 * (a.t_start_s + a.t_end_s) - mid))
        mean_spd, peak_spd = _speed_stats_for_interval(timestamps_s, speeds_mps, t_start_s, t_end_s)
        clipped.append(
            MotionAct(
                act_id=best.act_id,
                t_start_s=t_start_s,
                t_end_s=t_end_s,
                mode=best.mode,
                gait=best.gait,
                action_tag=best.action_tag,
                mean_speed_mps=mean_spd,
                peak_speed_mps=peak_spd,
                goal_id=best.goal_id,
                gaze_target_xyz=best.gaze_target_xyz,
                interaction_peer_id=best.interaction_peer_id,
                portal_id=best.portal_id,
                bottleneck_id=best.bottleneck_id,
                style_tags=best.style_tags,
            )
        )
    return tuple(clipped)


def _slice_window_constraints(
    *,
    start_frame: int,
    end_frame: int,
    episode_constraints: Sequence[ConstraintSample],
    timestamps_s: NDArray[np.float64],
    positions_xyz: NDArray[np.float64],
    headings_rad: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
    surface_ids: tuple[str, ...],
    active_portal_ids: tuple[str | None, ...],
    tightness_tiers: tuple[TightnessTier, ...],
    drift_budgets_m: NDArray[np.float64],
    constrain_headings: tuple[bool, ...],
    bottleneck_ids: tuple[str | None, ...],
    window_acts: tuple[MotionAct, ...],
) -> tuple[ConstraintSample, ...]:
    by_local_idx: dict[int, ConstraintSample] = {}
    for sample in episode_constraints:
        if start_frame <= sample.frame_index <= end_frame:
            local_idx = sample.frame_index - start_frame
            by_local_idx[local_idx] = ConstraintSample(
                time_s=sample.time_s,
                frame_index=local_idx,
                position_xyz=sample.position_xyz,
                heading_rad=sample.heading_rad,
                speed_mps=sample.speed_mps,
                tightness=sample.tightness,
                drift_budget_m=sample.drift_budget_m,
                constrain_heading=sample.constrain_heading,
                gaze_target_xyz=sample.gaze_target_xyz,
                surface_id=sample.surface_id,
                portal_id=sample.portal_id,
                bottleneck_id=sample.bottleneck_id,
            )

    # Guarantee exact window start and end frames are always anchored in constraints.
    for global_idx in (start_frame, end_frame):
        local_idx = global_idx - start_frame
        if local_idx not in by_local_idx:
            ts = float(timestamps_s[global_idx])
            gaze = None
            for act in window_acts:
                if act.t_start_s - 1e-9 <= ts <= act.t_end_s + 1e-9:
                    gaze = act.gaze_target_xyz
                    break
            pos = positions_xyz[global_idx]
            by_local_idx[local_idx] = ConstraintSample(
                time_s=ts,
                frame_index=local_idx,
                position_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
                heading_rad=float(headings_rad[global_idx]),
                speed_mps=max(0.0, float(speeds_mps[global_idx])),
                tightness=tightness_tiers[global_idx],
                drift_budget_m=max(0.0, float(drift_budgets_m[global_idx])),
                constrain_heading=constrain_headings[global_idx],
                gaze_target_xyz=gaze,
                surface_id=surface_ids[global_idx],
                portal_id=active_portal_ids[global_idx],
                bottleneck_id=bottleneck_ids[global_idx],
            )

    return tuple(by_local_idx[idx] for idx in sorted(by_local_idx.keys()))


def _frame_index_le(timestamps_s: NDArray[np.float64], target_t: float, min_idx: int) -> int:
    idx = int(np.searchsorted(timestamps_s, target_t + 1e-9, side="right")) - 1
    return max(min_idx, min(int(timestamps_s.size) - 1, idx))


def _frame_index_nearest(
    timestamps_s: NDArray[np.float64], target_t: float, lo_idx: int, hi_idx: int
) -> int:
    if lo_idx >= hi_idx:
        return lo_idx
    seg = timestamps_s[lo_idx : hi_idx + 1]
    rel = int(np.argmin(np.abs(seg - target_t)))
    return lo_idx + rel


def segment_avatar_windows(
    *,
    timestamps_s: NDArray[np.float64],
    positions_xyz: NDArray[np.float64],
    headings_rad: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
    surface_ids: tuple[str, ...],
    active_portal_ids: tuple[str | None, ...],
    tightness_tiers: tuple[TightnessTier, ...],
    drift_budgets_m: NDArray[np.float64],
    constrain_headings: tuple[bool, ...],
    bottleneck_ids: tuple[str | None, ...],
    acts: tuple[MotionAct, ...],
    constraints: tuple[ConstraintSample, ...],
    capabilities: MotionBackendCapabilities,
    config: CompilerConfig,
) -> tuple[MotionWindow, ...]:
    """Partition an avatar timeline into <= max_window_duration_s MotionWindows at natural seams."""
    n = int(timestamps_s.shape[0])
    t_start_all = float(timestamps_s[0])
    t_end_all = float(timestamps_s[-1])
    total_dur = t_end_all - t_start_all

    max_win = capabilities.max_window_duration_s
    min_win = float(capabilities.min_window_duration_s)
    req_pose = capabilities.continuation_mode == "seed_keyframe"
    overlap_s = (
        float(capabilities.overlap_duration_s)
        if capabilities.continuation_mode != "none"
        else 0.0
    )

    def _build_window(
        win_idx: int,
        sf: int,
        ef: int,
        entry_seam: WindowSeam | None,
        exit_seam: WindowSeam | None,
    ) -> MotionWindow:
        t0 = float(timestamps_s[sf])
        t1 = float(timestamps_s[ef])
        w_acts = _clip_acts_to_window(acts, timestamps_s, speeds_mps, t0, t1)
        w_cons = _slice_window_constraints(
            start_frame=sf,
            end_frame=ef,
            episode_constraints=constraints,
            timestamps_s=timestamps_s,
            positions_xyz=positions_xyz,
            headings_rad=headings_rad,
            speeds_mps=speeds_mps,
            surface_ids=surface_ids,
            active_portal_ids=active_portal_ids,
            tightness_tiers=tightness_tiers,
            drift_budgets_m=drift_budgets_m,
            constrain_headings=constrain_headings,
            bottleneck_ids=bottleneck_ids,
            window_acts=w_acts,
        )
        return MotionWindow(
            window_index=win_idx,
            start_frame=sf,
            end_frame=ef,
            t_start_s=t0,
            t_end_s=t1,
            acts=w_acts,
            constraints=w_cons,
            entry_seam=entry_seam,
            exit_seam=exit_seam,
        )

    if n <= 2:
        return (_build_window(0, 0, n - 1, None, None),)
    if not config.split_windows_on_pace_change and (
        max_win is None or total_dur <= max_win + 1e-9
    ):
        return (_build_window(0, 0, n - 1, None, None),)

    def _overlap_walk_next_start(cut_frame: int, cur_start: int) -> tuple[int, float]:
        cut_t = float(timestamps_s[cut_frame])
        if overlap_s > 0.0:
            next_start_target_t = cut_t - overlap_s
            next_start_frame = _frame_index_nearest(
                timestamps_s, next_start_target_t, cur_start + 1, cut_frame
            )
            # Ensure positive progress and actual overlap when possible.
            if next_start_frame <= cur_start:
                next_start_frame = cur_start + 1
            actual_overlap_s = max(0.0, cut_t - float(timestamps_s[next_start_frame]))
            return next_start_frame, actual_overlap_s
        return cut_frame, 0.0

    edge_act_min = config.min_window_edge_act_duration_s
    act_boundaries = tuple(a.t_start_s for a in acts[1:]) if edge_act_min else ()

    def _has_short_edge_act(cut_frame: int, next_start_frame: int) -> bool:
        # A cut exactly on a transition leaves no fragment of the act on the other side.
        cut_t = float(timestamps_s[cut_frame])
        start_t = float(timestamps_s[next_start_frame])
        previous = bisect_left(act_boundaries, cut_t - 1e-8) - 1
        following = bisect_right(act_boundaries, start_t + 1e-8)
        return (
            previous >= 0 and cut_t - act_boundaries[previous] < edge_act_min - 1e-8
        ) or (
            following < len(act_boundaries)
            and act_boundaries[following] - start_t < edge_act_min - 1e-8
        )

    def _find_earliest_pace_transition_frame(
        cur_start: int,
        prev_cut_frame: int,
        t_cur: float,
        max_cut_frame: int,
    ) -> int | None:
        if len(acts) < 2:
            return None
        min_t = t_cur + min_win - 1e-9
        max_t = (t_cur + max_win + 1e-9) if max_win is not None else (t_end_all + 1e-9)
        earliest_frame: int | None = None
        for i in range(len(acts) - 1):
            act_a = acts[i]
            act_b = acts[i + 1]
            if act_a.mode != "move" or act_b.mode != "move":
                continue
            if act_a.gait == act_b.gait and act_a.action_tag == act_b.action_tag:
                continue
            if act_a.portal_id is not None or act_b.portal_id is not None:
                continue
            if abs(act_b.t_start_s - act_a.t_end_s) > 1e-6:
                continue
            boundary_t = float(act_b.t_start_s)
            if boundary_t < min_t or boundary_t > max_t:
                continue
            cand_f = _frame_index_nearest(timestamps_s, boundary_t, cur_start + 1, max_cut_frame)
            if cand_f <= cur_start or cand_f <= prev_cut_frame or cand_f >= n - 1:
                continue
            cand_t = float(timestamps_s[cand_f])
            if cand_t < min_t or cand_t > max_t:
                continue
            if active_portal_ids[cand_f] is not None:
                continue
            next_start_frame, _ = _overlap_walk_next_start(cand_f, cur_start)
            if t_end_all - float(timestamps_s[next_start_frame]) < min_win - 1e-9:
                continue
            if act_boundaries and _has_short_edge_act(cand_f, next_start_frame):
                continue
            if earliest_frame is None or cand_f < earliest_frame:
                earliest_frame = cand_f
        return earliest_frame

    # Precompute yaw-rate curvature proxy for selecting low-curvature overlap_walk seams.
    yaw_rates: NDArray[np.float64] | None = None
    if max_win is not None and total_dur > max_win + 1e-9:
        yaw_rates = np.zeros(n, dtype=np.float64)
        for t in range(1, n):
            dt = max(float(timestamps_s[t] - timestamps_s[t - 1]), 1e-9)
            yaw_rates[t] = abs(_wrap_angle_scalar(float(headings_rad[t] - headings_rad[t - 1]))) / dt

    windows: list[MotionWindow] = []
    start_frame = 0
    prev_cut_frame = 0
    prev_seam: WindowSeam | None = None
    win_idx = 0
    stationary_min = config.min_stationary_seam_duration_s

    while True:
        t_cur = float(timestamps_s[start_frame])
        rem = t_end_all - t_cur
        fits_in_window = max_win is None or rem <= max_win + 1e-9
        if start_frame >= n - 1 or (fits_in_window and not config.split_windows_on_pace_change):
            windows.append(_build_window(win_idx, start_frame, n - 1, prev_seam, None))
            break

        max_cut_frame = (
            n - 1
            if max_win is None
            else _frame_index_le(timestamps_s, t_cur + max_win, start_frame + 1)
        )

        best_pace_frame: int | None = None
        if config.split_windows_on_pace_change:
            best_pace_frame = _find_earliest_pace_transition_frame(
                start_frame, prev_cut_frame, t_cur, max_cut_frame
            )

        if fits_in_window:
            if best_pace_frame is None:
                windows.append(_build_window(win_idx, start_frame, n - 1, prev_seam, None))
                break
            cut_frame = best_pace_frame
        else:
            assert max_win is not None
            assert yaw_rates is not None
            # The new window must cover at least one frame beyond the previous cut.
            earliest_cut = min(max_cut_frame, max(start_frame + 1, prev_cut_frame + 1))
            min_cut_frame = _frame_index_nearest(
                timestamps_s, t_cur + min_win, earliest_cut, max_cut_frame
            )

            # Pass 1: Search for a stationary hold seam inside [min_win, max_win].
            best_stat_frame: int | None = None
            best_stat_score = -math.inf
            preferred_t = t_cur + 0.75 * max_win
            for act in acts:
                if act.mode not in _STATIONARY_SEAM_MODES:
                    continue
                if stationary_min is None or act.duration_s + 1e-9 < stationary_min:
                    continue
                pad = min(0.25 * act.duration_s, 0.5)
                lo_t = max(act.t_start_s + pad, t_cur + min_win)
                hi_t = min(act.t_end_s - pad, t_cur + max_win)
                if t_end_all - hi_t < min_win and (t_end_all - min_win) >= lo_t:
                    hi_t = min(hi_t, t_end_all - min_win)
                if lo_t > hi_t + 1e-9:
                    continue
                act_mid = 0.5 * (act.t_start_s + act.t_end_s)
                cand_t = min(max(act_mid, lo_t), hi_t)
                cand_f = _frame_index_nearest(timestamps_s, cand_t, min_cut_frame, max_cut_frame)
                if float(timestamps_s[cand_f]) - t_cur > max_win + 1e-9:
                    cand_f = max(min_cut_frame, cand_f - 1)
                if cand_f <= start_frame or cand_f >= n - 1:
                    continue
                # Prefer stationary holds with generous duration near 75% of max_win.
                score = 2.0 * act.duration_s - abs(float(timestamps_s[cand_f]) - preferred_t)
                if score > best_stat_score:
                    best_stat_score = score
                    best_stat_frame = cand_f

            if best_pace_frame is not None and (
                best_stat_frame is None or best_pace_frame < best_stat_frame
            ):
                cut_frame = best_pace_frame
            elif best_stat_frame is not None:
                cut_frame = best_stat_frame
                seam = WindowSeam(
                    time_s=float(timestamps_s[cut_frame]),
                    kind="stationary_hold",
                    overlap_s=0.0,
                    requires_pose_continuation=req_pose,
                )
                windows.append(_build_window(win_idx, start_frame, cut_frame, prev_seam, seam))
                prev_seam = seam
                prev_cut_frame = cut_frame
                start_frame = cut_frame
                win_idx += 1
                continue
            else:
                # Pass 2: Fallback to overlap_walk seam at lowest curvature near max_win.
                eff_ov = overlap_s
                # Avoid leaving a tiny tail shorter than min_win when remaining duration fits in 2 windows.
                ideal_cut_t = t_cur + max_win
                if t_end_all - (ideal_cut_t - eff_ov) < min_win:
                    ideal_cut_t = max(t_cur + min_win, t_end_all - min_win + eff_ov)
                search_lo_t = max(t_cur + min_win, ideal_cut_t - min(1.5, 0.2 * max_win))
                search_hi_t = min(t_cur + max_win, ideal_cut_t)
                search_lo_f = _frame_index_nearest(
                    timestamps_s, search_lo_t, min_cut_frame, max_cut_frame
                )
                search_hi_f = _frame_index_le(timestamps_s, search_hi_t, search_lo_f)
                search_hi_f = min(search_hi_f, n - 2)

                best_walk_frame = search_hi_f
                best_walk_score = (True, math.inf)
                for f in range(search_lo_f, search_hi_f + 1):
                    # Penalize high curvature and portal/bottleneck cuts; favor near ideal_cut_t.
                    portal_pen = 5.0 if active_portal_ids[f] is not None else 0.0
                    bn_pen = 2.0 if bottleneck_ids[f] is not None else 0.0
                    dist_pen = 0.25 * abs(float(timestamps_s[f]) - ideal_cut_t)
                    short_edge = False
                    if act_boundaries:
                        next_frame, _ = _overlap_walk_next_start(f, start_frame)
                        short_edge = _has_short_edge_act(f, next_frame)
                    score = (short_edge, float(yaw_rates[f]) + portal_pen + bn_pen + dist_pen)
                    if score < best_walk_score:
                        best_walk_score = score
                        best_walk_frame = f

                cut_frame = max(start_frame + 1, min(best_walk_frame, n - 2))

        next_start_frame, actual_overlap_s = _overlap_walk_next_start(cut_frame, start_frame)
        seam = WindowSeam(
            time_s=float(timestamps_s[cut_frame]),
            kind="overlap_walk",
            overlap_s=actual_overlap_s,
            requires_pose_continuation=req_pose,
        )
        windows.append(_build_window(win_idx, start_frame, cut_frame, prev_seam, seam))
        prev_seam = seam
        prev_cut_frame = cut_frame
        start_frame = next_start_frame
        win_idx += 1

    return tuple(windows)
