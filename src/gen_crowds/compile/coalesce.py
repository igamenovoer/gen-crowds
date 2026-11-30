"""Hindsight Stage 1 BehaviorSpan coalescing into decisive structured MotionActs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from gen_crowds.motion.contracts import MotionAct
from gen_crowds.sim.trace import BehaviorSpan
from gen_crowds.sim.types import BehaviorMode, Gait

_PROTECTED_MODES: frozenset[str] = frozenset({"yield", "queue"})


@dataclass
class _DraftSpan:
    t_start_s: float
    t_end_s: float
    mode: BehaviorMode
    gait: Gait
    action_tag: str
    goal_id: str | None
    gaze_target_xyz: tuple[float, float, float] | None
    gaze_weight: float
    interaction_peer_id: str | None
    portal_id: str | None
    bottleneck_id: str | None

    @property
    def duration_s(self) -> float:
        return max(0.0, self.t_end_s - self.t_start_s)

    @property
    def is_protected(self) -> bool:
        return self.mode in _PROTECTED_MODES or self.portal_id is not None


def _gaze_distance(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return math.inf
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _merge_gaze(
    gaze_a: tuple[float, float, float] | None,
    weight_a: float,
    gaze_b: tuple[float, float, float] | None,
    weight_b: float,
) -> tuple[tuple[float, float, float] | None, float]:
    if gaze_a is None and gaze_b is None:
        return None, 0.0
    if gaze_a is None:
        return gaze_b, max(weight_b, 1e-6)
    if gaze_b is None:
        return gaze_a, max(weight_a, 1e-6)
    wa = max(weight_a, 1e-6)
    wb = max(weight_b, 1e-6)
    w = wa + wb
    return (
        (wa * gaze_a[0] + wb * gaze_b[0]) / w,
        (wa * gaze_a[1] + wb * gaze_b[1]) / w,
        (wa * gaze_a[2] + wb * gaze_b[2]) / w,
    ), w


def _semantic_key(span: _DraftSpan) -> tuple[object, ...]:
    return (
        span.mode,
        span.gait,
        span.action_tag,
        span.goal_id,
        span.interaction_peer_id,
        span.portal_id,
        span.bottleneck_id,
    )


def _merge_adjacent_same_key(drafts: list[_DraftSpan], gaze_merge_tolerance_m: float) -> list[_DraftSpan]:
    if len(drafts) <= 1:
        return drafts
    merged: list[_DraftSpan] = [drafts[0]]
    for cur in drafts[1:]:
        prev = merged[-1]
        same_semantic = _semantic_key(prev) == _semantic_key(cur)
        same_protected = (
            prev.is_protected
            and cur.is_protected
            and prev.mode == cur.mode
            and prev.portal_id == cur.portal_id
            and prev.bottleneck_id == cur.bottleneck_id
        )
        if same_semantic and _gaze_distance(prev.gaze_target_xyz, cur.gaze_target_xyz) <= (
            gaze_merge_tolerance_m + 1e-12
        ):
            gaze, w = _merge_gaze(
                prev.gaze_target_xyz, prev.gaze_weight, cur.gaze_target_xyz, cur.gaze_weight
            )
            prev.t_end_s = cur.t_end_s
            prev.gaze_target_xyz = gaze
            prev.gaze_weight = w
        elif same_protected:
            # Merge back-to-back safety/portal fragments sharing the same corridor/portal,
            # keeping the dominant fragment's metadata while stabilizing gaze.
            keep_cur = cur.duration_s > prev.duration_s
            gaze, w = _merge_gaze(
                prev.gaze_target_xyz, prev.gaze_weight, cur.gaze_target_xyz, cur.gaze_weight
            )
            prev.t_end_s = cur.t_end_s
            prev.gaze_target_xyz = gaze
            prev.gaze_weight = w
            if keep_cur:
                prev.gait = cur.gait
                prev.action_tag = cur.action_tag
                prev.goal_id = cur.goal_id
                prev.interaction_peer_id = cur.interaction_peer_id
        else:
            merged.append(cur)
    return merged


def _absorb_short_non_urgent(
    drafts: list[_DraftSpan],
    *,
    min_act_duration_s: float,
    gaze_merge_tolerance_m: float,
) -> list[_DraftSpan]:
    work = _merge_adjacent_same_key(drafts, gaze_merge_tolerance_m)
    while len(work) > 1:
        # Pick the shortest absorbable (non-protected) span below min_act_duration_s.
        cand_idx: int | None = None
        cand_dur = math.inf
        for i, sp in enumerate(work):
            if sp.is_protected:
                continue
            if sp.duration_s + 1e-9 >= min_act_duration_s:
                continue
            left_ok = i > 0 and not work[i - 1].is_protected
            right_ok = i + 1 < len(work) and not work[i + 1].is_protected
            if not (left_ok or right_ok):
                # Sandwiched exclusively between protected yield/queue/portal spans: keep intact.
                continue
            if sp.duration_s < cand_dur - 1e-12:
                cand_dur = sp.duration_s
                cand_idx = i
        if cand_idx is None:
            break

        sp = work[cand_idx]
        left_idx = cand_idx - 1 if (cand_idx > 0 and not work[cand_idx - 1].is_protected) else None
        right_idx = (
            cand_idx + 1
            if (cand_idx + 1 < len(work) and not work[cand_idx + 1].is_protected)
            else None
        )

        # Prefer neighbor sharing the same BehaviorMode, else the longer neighbor (ties -> left).
        if left_idx is not None and right_idx is not None:
            l_sp = work[left_idx]
            r_sp = work[right_idx]
            l_same = l_sp.mode == sp.mode
            r_same = r_sp.mode == sp.mode
            if l_same and not r_same:
                target_idx = left_idx
            elif r_same and not l_same:
                target_idx = right_idx
            elif r_sp.duration_s > l_sp.duration_s + 1e-12:
                target_idx = right_idx
            else:
                target_idx = left_idx
        elif left_idx is not None:
            target_idx = left_idx
        else:
            assert right_idx is not None
            target_idx = right_idx

        if target_idx < cand_idx:
            work[target_idx].t_end_s = sp.t_end_s
        else:
            work[target_idx].t_start_s = sp.t_start_s
        work.pop(cand_idx)
        work = _merge_adjacent_same_key(work, gaze_merge_tolerance_m)
    return work


def _speed_stats_for_interval(
    timestamps_s: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
    t_start_s: float,
    t_end_s: float,
) -> tuple[float, float]:
    mask = (timestamps_s >= t_start_s - 1e-9) & (timestamps_s <= t_end_s + 1e-9)
    if np.any(mask):
        seg = speeds_mps[mask]
    else:
        mid = 0.5 * (t_start_s + t_end_s)
        idx = int(np.argmin(np.abs(timestamps_s - mid)))
        seg = speeds_mps[idx : idx + 1]
    mean_spd = float(np.mean(seg)) if seg.size > 0 else 0.0
    peak_spd = float(np.max(seg)) if seg.size > 0 else 0.0
    mean_spd = max(0.0, mean_spd)
    peak_spd = max(mean_spd, peak_spd)
    return mean_spd, peak_spd


def _extract_portal_intervals(
    timestamps_s: NDArray[np.float64],
    active_portal_ids: Sequence[str | None],
) -> list[tuple[float, float, str]]:
    intervals: list[tuple[float, float, str]] = []
    n = len(active_portal_ids)
    i = 0
    while i < n:
        pid = active_portal_ids[i]
        if pid is None:
            i += 1
            continue
        j = i
        while j + 1 < n and active_portal_ids[j + 1] == pid:
            j += 1
        t0 = float(timestamps_s[i])
        t1 = float(timestamps_s[min(j + 1, n - 1)])
        if t1 > t0 + 1e-9:
            intervals.append((t0, t1, pid))
        i = j + 1
    return intervals


def _overlay_active_portals(
    drafts: list[_DraftSpan],
    portal_intervals: Sequence[tuple[float, float, str]],
) -> list[_DraftSpan]:
    if not portal_intervals:
        return drafts
    work = drafts
    for p_start, p_end, pid in portal_intervals:
        updated: list[_DraftSpan] = []
        for sp in work:
            if sp.portal_id is not None or sp.t_end_s <= p_start + 1e-9 or sp.t_start_s >= p_end - 1e-9:
                updated.append(sp)
                continue
            ov_start = max(sp.t_start_s, p_start)
            ov_end = min(sp.t_end_s, p_end)
            if ov_start > sp.t_start_s + 1e-6:
                updated.append(
                    _DraftSpan(
                        t_start_s=sp.t_start_s,
                        t_end_s=ov_start,
                        mode=sp.mode,
                        gait=sp.gait,
                        action_tag=sp.action_tag,
                        goal_id=sp.goal_id,
                        gaze_target_xyz=sp.gaze_target_xyz,
                        gaze_weight=max(ov_start - sp.t_start_s, 1e-6),
                        interaction_peer_id=sp.interaction_peer_id,
                        portal_id=None,
                        bottleneck_id=sp.bottleneck_id,
                    )
                )
            updated.append(
                _DraftSpan(
                    t_start_s=ov_start,
                    t_end_s=ov_end,
                    mode=sp.mode,
                    gait=sp.gait,
                    action_tag="traverse_portal" if sp.mode == "move" else sp.action_tag,
                    goal_id=sp.goal_id,
                    gaze_target_xyz=sp.gaze_target_xyz,
                    gaze_weight=max(ov_end - ov_start, 1e-6),
                    interaction_peer_id=sp.interaction_peer_id,
                    portal_id=pid,
                    bottleneck_id=sp.bottleneck_id,
                )
            )
            if sp.t_end_s > ov_end + 1e-6:
                updated.append(
                    _DraftSpan(
                        t_start_s=ov_end,
                        t_end_s=sp.t_end_s,
                        mode=sp.mode,
                        gait=sp.gait,
                        action_tag=sp.action_tag,
                        goal_id=sp.goal_id,
                        gaze_target_xyz=sp.gaze_target_xyz,
                        gaze_weight=max(sp.t_end_s - ov_end, 1e-6),
                        interaction_peer_id=sp.interaction_peer_id,
                        portal_id=None,
                        bottleneck_id=sp.bottleneck_id,
                    )
                )
        work = updated
    return work


def coalesce_behavior_spans(
    *,
    avatar_id: str,
    spans: Sequence[BehaviorSpan],
    timestamps_s: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
    min_act_duration_s: float = 1.5,
    gaze_merge_tolerance_m: float = 0.20,
    role: str = "visitor",
    extra_style_tags: Sequence[str] = (),
    active_portal_ids: Sequence[str | None] | None = None,
) -> tuple[MotionAct, ...]:
    """Coalesce Stage 1 BehaviorSpans with full-episode hindsight into contiguous MotionActs."""
    if timestamps_s.size == 0:
        raise ValueError("timestamps_s must contain at least 1 frame")
    t_ep_start = float(timestamps_s[0])
    t_ep_end = float(timestamps_s[-1])

    if not spans:
        mean_spd, peak_spd = _speed_stats_for_interval(
            timestamps_s, speeds_mps, t_ep_start, t_ep_end
        )
        mode: BehaviorMode = "move" if mean_spd > 0.08 else "hold"
        gait: Gait = "walk" if mode == "move" else "stand"
        action_tag = "walk_forward" if mode == "move" else "stand_idle"
        tags = tuple(dict.fromkeys([f"role:{role}", f"mode:{mode}", f"gait:{gait}", *extra_style_tags]))
        return (
            MotionAct(
                act_id=f"{avatar_id}-act-0",
                t_start_s=t_ep_start,
                t_end_s=t_ep_end,
                mode=mode,
                gait=gait,
                action_tag=action_tag,
                mean_speed_mps=mean_spd,
                peak_speed_mps=peak_spd,
                style_tags=tags,
            ),
        )

    drafts: list[_DraftSpan] = []
    for sp in spans:
        dur = max(0.0, float(sp.t_end_s) - float(sp.t_start_s))
        drafts.append(
            _DraftSpan(
                t_start_s=float(sp.t_start_s),
                t_end_s=float(sp.t_end_s),
                mode=sp.mode,
                gait=sp.gait,
                action_tag=sp.action_tag,
                goal_id=sp.goal_id,
                gaze_target_xyz=sp.gaze_target_xyz,
                gaze_weight=max(dur, 1e-6) if sp.gaze_target_xyz is not None else 0.0,
                interaction_peer_id=sp.interaction_peer_id,
                portal_id=sp.portal_id,
                bottleneck_id=sp.bottleneck_id,
            )
        )

    if active_portal_ids is not None and len(active_portal_ids) == timestamps_s.shape[0]:
        drafts = _overlay_active_portals(
            drafts, _extract_portal_intervals(timestamps_s, active_portal_ids)
        )

    drafts = _absorb_short_non_urgent(
        drafts,
        min_act_duration_s=float(min_act_duration_s),
        gaze_merge_tolerance_m=float(gaze_merge_tolerance_m),
    )

    # Ensure exact episode boundary coverage & contiguous non-overlapping times.
    drafts[0].t_start_s = t_ep_start
    drafts[-1].t_end_s = t_ep_end
    for i in range(len(drafts) - 1):
        drafts[i + 1].t_start_s = drafts[i].t_end_s

    acts: list[MotionAct] = []
    for idx, sp in enumerate(drafts):
        mean_spd, peak_spd = _speed_stats_for_interval(
            timestamps_s, speeds_mps, sp.t_start_s, sp.t_end_s
        )
        style_parts = [f"role:{role}", f"mode:{sp.mode}", f"gait:{sp.gait}"]
        if sp.portal_id is not None:
            style_parts.append("traversal:portal")
        if sp.bottleneck_id is not None:
            style_parts.append("corridor:bottleneck")
        if sp.interaction_peer_id is not None:
            style_parts.append("social:peer")
        style_parts.extend(extra_style_tags)
        acts.append(
            MotionAct(
                act_id=f"{avatar_id}-act-{idx}",
                t_start_s=sp.t_start_s,
                t_end_s=sp.t_end_s,
                mode=sp.mode,
                gait=sp.gait,
                action_tag=sp.action_tag,
                mean_speed_mps=mean_spd,
                peak_speed_mps=peak_spd,
                goal_id=sp.goal_id,
                gaze_target_xyz=sp.gaze_target_xyz,
                interaction_peer_id=sp.interaction_peer_id,
                portal_id=sp.portal_id,
                bottleneck_id=sp.bottleneck_id,
                style_tags=tuple(dict.fromkeys(style_parts)),
            )
        )
    return tuple(acts)


def refresh_act_speed_stats(
    acts: Sequence[MotionAct],
    timestamps_s: NDArray[np.float64],
    speeds_mps: NDArray[np.float64],
) -> tuple[MotionAct, ...]:
    """Recompute mean/peak speeds on coalesced MotionActs after trajectory fairing."""
    out: list[MotionAct] = []
    for act in acts:
        mean_spd, peak_spd = _speed_stats_for_interval(
            timestamps_s, speeds_mps, act.t_start_s, act.t_end_s
        )
        out.append(
            MotionAct(
                act_id=act.act_id,
                t_start_s=act.t_start_s,
                t_end_s=act.t_end_s,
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
    return tuple(out)
