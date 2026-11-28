"""Stage 1-to-Stage 2 trace structures, audit summaries, and deterministic fingerprinting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from .types import BehaviorMode, Gait, MindDecision


@dataclass(frozen=True, slots=True)
class BehaviorSpan:
    """Contiguous behavioral intent span covering [t_start_s, t_end_s]."""

    t_start_s: float
    t_end_s: float
    mode: BehaviorMode
    gait: Gait
    action_tag: str
    goal_id: str | None = None
    gaze_target_xyz: tuple[float, float, float] | None = None
    interaction_peer_id: str | None = None
    portal_id: str | None = None


@dataclass(frozen=True, slots=True)
class AvatarTrace:
    """Aligned per-frame trajectory, risk profile, and semantic spans for one avatar."""

    avatar_id: str
    positions_xyz: NDArray[np.float64]
    velocities_xyz: NDArray[np.float64]
    headings_rad: NDArray[np.float64]
    speeds_mps: NDArray[np.float64]
    surface_ids: tuple[str, ...]
    active_portal_ids: tuple[str | None, ...]
    wall_clearances_m: NDArray[np.float64]
    nearest_neighbor_dists_m: NDArray[np.float64]
    behavior_spans: tuple[BehaviorSpan, ...]


@dataclass(frozen=True, slots=True)
class ClosestPairRecord:
    """Minimum observed pairwise center distance between two avatars."""

    avatar_a: str
    avatar_b: str
    distance_m: float
    time_s: float


@dataclass(frozen=True, slots=True)
class Stage1Audit:
    """Safety and determinism summary computed over a completed SimulationTrace."""

    min_wall_clearance_m: float
    min_pairwise_distance_m: float | None
    closest_pair: ClosestPairRecord | None
    deadlock_warnings: tuple[str, ...]
    fingerprint: str


@dataclass(frozen=True, slots=True)
class SimulationTrace:
    """Lossless Stage 1 output handoff consumed by Stage 2 Motion-Act compilation."""

    seed: int
    dt_s: float
    timestamps_s: NDArray[np.float64]
    avatars: Mapping[str, AvatarTrace]
    audit: Stage1Audit


def compress_behavior_spans(
    timestamps_s: Sequence[float],
    decisions: Sequence[MindDecision],
) -> tuple[BehaviorSpan, ...]:
    """Compress per-frame MindDecisions into contiguous non-overlapping BehaviorSpans."""
    if not timestamps_s or not decisions:
        return ()
    if len(timestamps_s) != len(decisions):
        raise ValueError("timestamps_s and decisions must have equal length")

    def span_key(d: MindDecision) -> tuple[object, ...]:
        return (
            d.mode,
            d.gait,
            d.action_tag,
            d.goal_id,
            d.gaze_target_xyz,
            d.interaction_peer_id,
            d.portal_id,
        )

    spans: list[BehaviorSpan] = []
    start_idx = 0
    cur_key = span_key(decisions[0])

    for i in range(1, len(decisions)):
        key = span_key(decisions[i])
        if key != cur_key:
            d0 = decisions[start_idx]
            spans.append(
                BehaviorSpan(
                    t_start_s=float(timestamps_s[start_idx]),
                    t_end_s=float(timestamps_s[i]),
                    mode=d0.mode,
                    gait=d0.gait,
                    action_tag=d0.action_tag,
                    goal_id=d0.goal_id,
                    gaze_target_xyz=d0.gaze_target_xyz,
                    interaction_peer_id=d0.interaction_peer_id,
                    portal_id=d0.portal_id,
                )
            )
            start_idx = i
            cur_key = key

    d_last = decisions[start_idx]
    spans.append(
        BehaviorSpan(
            t_start_s=float(timestamps_s[start_idx]),
            t_end_s=float(timestamps_s[-1]),
            mode=d_last.mode,
            gait=d_last.gait,
            action_tag=d_last.action_tag,
            goal_id=d_last.goal_id,
            gaze_target_xyz=d_last.gaze_target_xyz,
            interaction_peer_id=d_last.interaction_peer_id,
            portal_id=d_last.portal_id,
        )
    )
    return tuple(spans)


def build_simulation_trace(
    *,
    seed: int,
    dt_s: float,
    timestamps_s: Sequence[float],
    avatar_traces: Mapping[str, AvatarTrace],
    vertical_tolerance_m: float,
    stall_speed_threshold_mps: float,
    stall_duration_s: float,
) -> SimulationTrace:
    """Assemble an immutable SimulationTrace with Stage1Audit and SHA-256 fingerprint."""
    ts = np.asarray(timestamps_s, dtype=np.float64)
    ts.setflags(write=False)

    min_wall = math.inf
    warnings: list[str] = []
    ordered_ids = list(avatar_traces.keys())

    for aid in ordered_ids:
        tr = avatar_traces[aid]
        if tr.wall_clearances_m.size > 0:
            min_wall = min(min_wall, float(np.min(tr.wall_clearances_m)))
        # Detect stalls during active movement spans.
        moving_stall_time = 0.0
        for span in tr.behavior_spans:
            if span.mode != "move":
                moving_stall_time = 0.0
                continue
            mask = (ts >= span.t_start_s - 1e-9) & (ts <= span.t_end_s + 1e-9)
            low_speed = tr.speeds_mps[mask] <= stall_speed_threshold_mps
            streak = 0
            for is_low in low_speed:
                if is_low:
                    streak += 1
                    moving_stall_time = streak * dt_s
                    if moving_stall_time >= stall_duration_s:
                        warnings.append(
                            f"Avatar {aid!r} stalled in move span [{span.t_start_s:.2f}, {span.t_end_s:.2f}]"
                        )
                        break
                else:
                    streak = 0
            if moving_stall_time >= stall_duration_s:
                break

    if not math.isfinite(min_wall):
        min_wall = 0.0

    closest_pair: ClosestPairRecord | None = None
    best_dist = math.inf
    if len(ordered_ids) >= 2 and ts.size > 0:
        for i in range(len(ordered_ids)):
            tr_a = avatar_traces[ordered_ids[i]]
            pos_a = tr_a.positions_xyz
            for j in range(i + 1, len(ordered_ids)):
                tr_b = avatar_traces[ordered_ids[j]]
                pos_b = tr_b.positions_xyz
                dz = np.abs(pos_a[:, 2] - pos_b[:, 2])
                compatible = dz < vertical_tolerance_m
                if not np.any(compatible):
                    continue
                d_xy = np.hypot(pos_a[:, 0] - pos_b[:, 0], pos_a[:, 1] - pos_b[:, 1])
                masked = np.where(compatible, d_xy, np.inf)
                idx = int(np.argmin(masked))
                cand = float(masked[idx])
                if cand < best_dist:
                    best_dist = cand
                    closest_pair = ClosestPairRecord(
                        avatar_a=ordered_ids[i],
                        avatar_b=ordered_ids[j],
                        distance_m=cand,
                        time_s=float(ts[idx]),
                    )

    min_pair = best_dist if closest_pair is not None and math.isfinite(best_dist) else None

    hasher = sha256()
    header = {
        "seed": int(seed),
        "dt_s": float(dt_s),
        "avatar_ids": ordered_ids,
        "num_frames": int(ts.size),
    }
    hasher.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    hasher.update(np.ascontiguousarray(ts, dtype="<f8").tobytes())
    for aid in ordered_ids:
        tr = avatar_traces[aid]
        hasher.update(aid.encode("utf-8"))
        for arr in (
            tr.positions_xyz,
            tr.velocities_xyz,
            tr.headings_rad,
            tr.speeds_mps,
            tr.wall_clearances_m,
        ):
            hasher.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
        spans_payload = [
            {
                "t0": s.t_start_s,
                "t1": s.t_end_s,
                "mode": s.mode,
                "gait": s.gait,
                "action": s.action_tag,
                "goal": s.goal_id,
                "gaze": list(s.gaze_target_xyz) if s.gaze_target_xyz is not None else None,
                "peer": s.interaction_peer_id,
                "portal": s.portal_id,
            }
            for s in tr.behavior_spans
        ]
        hasher.update(
            json.dumps(spans_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )

    audit = Stage1Audit(
        min_wall_clearance_m=float(min_wall),
        min_pairwise_distance_m=min_pair,
        closest_pair=closest_pair,
        deadlock_warnings=tuple(warnings),
        fingerprint=f"sha256:{hasher.hexdigest()}",
    )
    return SimulationTrace(
        seed=int(seed),
        dt_s=float(dt_s),
        timestamps_s=ts,
        avatars=MappingProxyType(dict(avatar_traces)),
        audit=audit,
    )
