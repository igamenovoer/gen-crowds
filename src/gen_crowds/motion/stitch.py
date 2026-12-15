"""Multi-window SkeletonTrack seam stitching with C1 cosine overlap blending and rotation SLERP."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .capabilities import ContinuationMode
from .contracts import RotationFormat, SkeletonTrack, _freeze_json_safe


@dataclass(frozen=True, slots=True)
class StitchResult:
    """Stitched episode-length SkeletonTrack plus per-window seam continuity diagnostics."""

    track: SkeletonTrack
    seam_root_gaps_m: tuple[float | None, ...]
    seam_max_joint_gaps_m: tuple[float | None, ...]
    seam_warnings: tuple[tuple[str, ...], ...]
    decisions: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class StitchDecision:
    """Overlap-local blend [begin, end) and first incoming sample for discrete channels."""

    begin: int
    end: int
    handoff: int
    evidence: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StitchJoin:
    """One immutable accumulated suffix and incoming prefix on a shared sample grid."""

    window: int
    start: int
    count: int
    accumulated: SkeletonTrack
    incoming: SkeletonTrack
    windows: tuple[SkeletonTrack, ...]
    decisions: tuple[Mapping[str, Any], ...]
    continuation_mode: ContinuationMode

    def weights(self, begin: int, end: int) -> NDArray[np.float64]:
        """Return one incoming weight per shared sample, including unblended margins."""
        if self.continuation_mode != "overlap_blend":
            if begin != self.count or end != self.count:
                raise ValueError("A non-blended join must retain its predecessor")
        elif self.count and begin == end:
            raise ValueError("A shared overlap must have a nonempty blend interval")
        return cosine_weights(self.count, begin, end)

    def preview(self, begin: int, end: int) -> SkeletonTrack:
        """Preview the entire shared region with the same interpolation used at assembly."""
        if not self.count:
            raise ValueError("No shared samples to preview")
        a, b = self.accumulated, self.incoming
        sa, sb = slice(self.start, self.start + self.count), slice(self.count)
        weights = self.weights(begin, end)
        joints, roots, headings, rotations, fmt, _ = _blend_overlap(
            a.joint_world_positions_xyz[sa], b.joint_world_positions_xyz[sb],
            a.root_positions_xyz[sa], b.root_positions_xyz[sb],
            a.root_headings_rad[sa], b.root_headings_rad[sb],
            a.local_joint_rotations[sa] if a.local_joint_rotations is not None else None,
            a.rotation_format,
            b.local_joint_rotations[sb] if b.local_joint_rotations is not None else None,
            b.rotation_format, weights,
        )
        return replace(
            a, timestamps_s=a.timestamps_s[sa], joint_world_positions_xyz=joints,
            root_positions_xyz=roots, root_headings_rad=headings,
            local_joint_rotations=rotations, rotation_format=fmt,
            artifact_refs={}, backend_metadata={},
        )


StitchSelector = Callable[[StitchJoin], StitchDecision]


def _indices(*values: int) -> bool:
    return all(isinstance(v, int) and not isinstance(v, bool) for v in values)


def cosine_weights(count: int, begin: int, end: int) -> NDArray[np.float64]:
    """Reconstruct the incoming overlap weights for an emitted stitch decision.

    A retained predecessor is represented by begin == end == count.
    """
    if not _indices(count, begin, end) or not 0 <= begin <= end <= count:
        raise ValueError("Blend interval must lie inside the shared samples")
    weights = np.zeros(count, dtype=np.float64)
    if begin == end:
        if end != count:
            raise ValueError("An empty blend must retain the entire predecessor")
        return weights
    idx = np.arange(end - begin, dtype=np.float64)
    weights[begin:end] = 0.5 * (1.0 - np.cos(math.pi * (idx + 0.5) / float(end - begin)))
    weights[end:] = 1.0
    return weights


def _wrap_angle(rad: NDArray[np.float64]) -> NDArray[np.float64]:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _normalize_quat_wxyz(q: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, norm, 1.0)
    out = q / safe
    # Replace degenerate zero-norm entries with identity quaternion [1, 0, 0, 0].
    deg = (norm[..., 0] <= 1e-12)
    if np.any(deg):
        out = out.copy()
        out[deg] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return out


def axis_angle_to_quat_wxyz(aa: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert axis-angle vectors (..., 3) in radians to unit quaternions (..., 4) in wxyz order."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * theta
    safe_theta = np.where(theta > 1e-8, theta, 1.0)
    scale = np.where(
        theta > 1e-8,
        np.sin(half) / safe_theta,
        0.5 - (theta * theta) / 48.0,
    )
    w = np.cos(half)
    xyz = aa * scale
    return _normalize_quat_wxyz(np.concatenate([w, xyz], axis=-1))


def quat_wxyz_to_axis_angle(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert unit quaternions (..., 4) in wxyz order to shortest-arc axis-angle vectors (..., 3)."""
    qn = _normalize_quat_wxyz(q)
    # Canonical positive-w hemisphere so angle lies in [0, pi].
    qn = np.where(qn[..., 0:1] < 0.0, -qn, qn)
    w = np.clip(qn[..., 0:1], -1.0, 1.0)
    xyz = qn[..., 1:4]
    sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True)
    theta = 2.0 * np.arctan2(sin_half, w)
    safe_sin = np.where(sin_half > 1e-8, sin_half, 1.0)
    scale = np.where(sin_half > 1e-8, theta / safe_sin, 2.0)
    return xyz * scale


def slerp_quat_wxyz(
    qa: NDArray[np.float64],
    qb: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized shortest-arc SLERP on unit quaternions (K, J, 4) with per-frame weights (K,)."""
    qa_n = _normalize_quat_wxyz(qa)
    qb_n = _normalize_quat_wxyz(qb)
    w = weights[:, None, None]

    dot = np.sum(qa_n * qb_n, axis=-1, keepdims=True)
    qb_adj = np.where(dot < 0.0, -qb_n, qb_n)
    dot_pos = np.clip(np.abs(dot), 0.0, 1.0)

    theta = np.arccos(dot_pos)
    sin_theta = np.sin(theta)
    safe_sin = np.where(sin_theta > 1e-6, sin_theta, 1.0)

    slerp_a = np.sin((1.0 - w) * theta) / safe_sin
    slerp_b = np.sin(w * theta) / safe_sin
    q_slerp = slerp_a * qa_n + slerp_b * qb_adj

    q_nlerp = _normalize_quat_wxyz((1.0 - w) * qa_n + w * qb_adj)
    use_nlerp = dot_pos > 0.99995
    return _normalize_quat_wxyz(np.where(use_nlerp, q_nlerp, q_slerp))


def _blend_local_rotations(
    rot_a: NDArray[np.float64] | None,
    fmt_a: RotationFormat | None,
    rot_b: NDArray[np.float64] | None,
    fmt_b: RotationFormat | None,
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64] | None, RotationFormat | None, list[str]]:
    if rot_a is None and rot_b is None:
        return None, None, []
    if rot_a is None or rot_b is None or fmt_a != fmt_b:
        return None, None, ["incompatible_local_rotations_dropped_at_seam"]
    if fmt_a == "quat_wxyz":
        return slerp_quat_wxyz(rot_a, rot_b, weights), "quat_wxyz", []
    if fmt_a == "axis_angle":
        qa = axis_angle_to_quat_wxyz(rot_a)
        qb = axis_angle_to_quat_wxyz(rot_b)
        q_blend = slerp_quat_wxyz(qa, qb, weights)
        return quat_wxyz_to_axis_angle(q_blend), "axis_angle", []
    # Fallback for "rotmat": clean midpoint boundary switch with explicit warning.
    switch = weights[:, None, None, None] >= 0.5
    return np.where(switch, rot_b, rot_a), "rotmat", ["rotmat_boundary_switch_at_seam"]


def _blend_overlap(
    joints_a: np.ndarray,
    joints_b: np.ndarray,
    roots_a: np.ndarray,
    roots_b: np.ndarray,
    heading_a: np.ndarray,
    heading_b: np.ndarray,
    rot_a: np.ndarray | None,
    fmt_a: RotationFormat | None,
    rot_b: np.ndarray | None,
    fmt_b: RotationFormat | None,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, RotationFormat | None, list[str]]:
    joints = (1.0 - weights[:, None, None]) * joints_a + weights[:, None, None] * joints_b
    roots = (1.0 - weights[:, None]) * roots_a + weights[:, None] * roots_b
    headings = _wrap_angle(heading_a + weights * _wrap_angle(heading_b - heading_a))
    rotations, fmt, warnings = _blend_local_rotations(rot_a, fmt_a, rot_b, fmt_b, weights)
    # Outside a narrowed interval retain the exact source representation, even for
    # angles differing by a full turn or equivalent quaternions of opposite sign.
    for mask, source_heading, source_rot in (
        (weights == 0, heading_a, rot_a), (weights == 1, heading_b, rot_b)
    ):
        headings[mask] = source_heading[mask]
        if rotations is not None and source_rot is not None:
            rotations[mask] = source_rot[mask]
    return joints, roots, headings, rotations, fmt, warnings


def stitch_window_tracks(
    window_tracks: Sequence[SkeletonTrack],
    *,
    continuation_mode: ContinuationMode = "overlap_blend",
    stitch_selector: StitchSelector | None = None,
) -> StitchResult:
    """Stitch ordered per-window SkeletonTracks into a continuous episode-length SkeletonTrack."""
    if not window_tracks:
        raise ValueError("stitch_window_tracks requires at least one SkeletonTrack")

    if stitch_selector is not None and not callable(stitch_selector):
        raise TypeError("stitch_selector must be callable")
    first = window_tracks[0]
    if len(window_tracks) == 1:
        if stitch_selector is not None:
            first = replace(first, backend_metadata={**first.backend_metadata, "stitch_decisions": ()})
        return StitchResult(
            track=first,
            seam_root_gaps_m=(None,),
            seam_max_joint_gaps_m=(None,),
            seam_warnings=((),),
        )

    for idx, wt in enumerate(window_tracks[1:], start=1):
        if wt.avatar_id != first.avatar_id:
            raise ValueError(
                f"Window {idx} avatar_id {wt.avatar_id!r} != window 0 avatar_id {first.avatar_id!r}"
            )
        if wt.joint_names != first.joint_names or wt.parent_indices != first.parent_indices:
            raise ValueError(
                f"Window {idx} skeleton topology does not match window 0 for avatar {first.avatar_id!r}"
            )
        if abs(wt.fps - first.fps) > 1e-4:
            raise ValueError(f"Window {idx} fps ({wt.fps}) != window 0 fps ({first.fps})")

    tol_dt = 0.55 / first.fps

    acc_ts = first.timestamps_s.copy()
    acc_joints = first.joint_world_positions_xyz.copy()
    acc_roots = first.root_positions_xyz.copy()
    acc_hdg = first.root_headings_rad.copy()
    acc_rot = first.local_joint_rotations.copy() if first.local_joint_rotations is not None else None
    acc_rot_fmt: RotationFormat | None = first.rotation_format
    acc_refs: dict[str, str] = dict(first.artifact_refs)
    acc_meta: dict[str, Any] = dict(first.backend_metadata)

    decisions: list[Mapping[str, Any]] = []
    root_gaps: list[float | None] = [None]
    joint_gaps: list[float | None] = [None]
    warnings_per_window: list[tuple[str, ...]] = [()]

    for win_idx, cur in enumerate(window_tracks[1:], start=1):
        win_warns: list[str] = []
        t_a_end = float(acc_ts[-1])
        t_b_start = float(cur.timestamps_s[0])

        # Locate overlapping or shared boundary frames between accumulated track and cur.
        if t_b_start <= t_a_end + tol_dt:
            a_start = int(np.searchsorted(acc_ts, t_b_start - tol_dt, side="left"))
            max_k = min(acc_ts.shape[0] - a_start, cur.num_frames)
            k = 0
            while k < max_k and abs(float(acc_ts[a_start + k] - cur.timestamps_s[k])) <= tol_dt:
                k += 1
        else:
            a_start = acc_ts.shape[0]
            k = 0

        if stitch_selector is not None:
            # A guided join must map the entire existing suffix exactly onto the
            # incoming prefix. The half-sample legacy tolerance is not a time warp.
            if (
                a_start + k != len(acc_ts)
                or k >= cur.num_frames
                or not np.allclose(acc_ts[a_start:], cur.timestamps_s[:k], atol=1e-7, rtol=0)
            ):
                raise ValueError(f"Window {win_idx} does not share the accumulated sample grid")
            accumulated = first if win_idx == 1 else replace(
                first, timestamps_s=acc_ts, joint_world_positions_xyz=acc_joints,
                root_positions_xyz=acc_roots, root_headings_rad=acc_hdg,
                local_joint_rotations=acc_rot, rotation_format=acc_rot_fmt, artifact_refs=acc_refs,
            )
            join = StitchJoin(
                win_idx, a_start, k, accumulated, cur, tuple(window_tracks[:win_idx + 1]),
                tuple(decisions), continuation_mode,
            )
            choice = stitch_selector(join)
            if not isinstance(choice, StitchDecision):
                raise TypeError("stitch_selector must return a StitchDecision")
            weights = join.weights(choice.begin, choice.end)
            if not _indices(choice.handoff) or not choice.begin <= choice.handoff <= choice.end:
                raise ValueError("Discrete handoff lies outside the selected interval")
            if not isinstance(choice.evidence, Mapping):
                raise TypeError("Stitch decision evidence must be a mapping")
            decisions.append(_freeze_json_safe({
                "window": win_idx, "start": a_start, "count": k,
                "begin": choice.begin, "end": choice.end, "handoff": choice.handoff,
                "weights": weights.tolist(), "evidence": choice.evidence,
            }, "stitch decision"))

        if k == 0:
            # Non-overlapping concatenation (measure gap across consecutive boundary frames).
            rgap = float(np.linalg.norm(cur.root_positions_xyz[0] - acc_roots[-1]))
            jgap = float(
                np.max(
                    np.linalg.norm(
                        cur.joint_world_positions_xyz[0] - acc_joints[-1], axis=-1
                    )
                )
            )
            root_gaps.append(rgap)
            joint_gaps.append(jgap)

            acc_ts = np.concatenate([acc_ts, cur.timestamps_s], axis=0)
            acc_joints = np.concatenate([acc_joints, cur.joint_world_positions_xyz], axis=0)
            acc_roots = np.concatenate([acc_roots, cur.root_positions_xyz], axis=0)
            acc_hdg = np.concatenate([acc_hdg, cur.root_headings_rad], axis=0)
            if acc_rot is not None and cur.local_joint_rotations is not None and acc_rot_fmt == cur.rotation_format:
                acc_rot = np.concatenate([acc_rot, cur.local_joint_rotations], axis=0)
            elif acc_rot is not None or cur.local_joint_rotations is not None:
                acc_rot = None
                acc_rot_fmt = None
                win_warns.append("incompatible_local_rotations_dropped_at_seam")
        else:
            ov_a_roots = acc_roots[a_start : a_start + k]
            ov_b_roots = cur.root_positions_xyz[:k]
            ov_a_joints = acc_joints[a_start : a_start + k]
            ov_b_joints = cur.joint_world_positions_xyz[:k]
            ov_a_hdg = acc_hdg[a_start : a_start + k]
            ov_b_hdg = cur.root_headings_rad[:k]

            rgap = float(np.max(np.linalg.norm(ov_b_roots - ov_a_roots, axis=-1)))
            jgap = float(np.max(np.linalg.norm(ov_b_joints - ov_a_joints, axis=-1)))
            root_gaps.append(rgap)
            joint_gaps.append(jgap)

            if continuation_mode == "overlap_blend":
                if stitch_selector is None:
                    weights = cosine_weights(k, 0, k)
                blend_joints, blend_roots, blend_hdg, blend_rot, new_fmt, rot_warns = _blend_overlap(
                    ov_a_joints, ov_b_joints, ov_a_roots, ov_b_roots, ov_a_hdg, ov_b_hdg,
                    acc_rot[a_start : a_start + k] if acc_rot is not None else None,
                    acc_rot_fmt,
                    cur.local_joint_rotations[:k] if cur.local_joint_rotations is not None else None,
                    cur.rotation_format, weights,
                )
                win_warns.extend(rot_warns)

                acc_ts = np.concatenate([acc_ts[:a_start], acc_ts[a_start : a_start + k], cur.timestamps_s[k:]], axis=0)
                acc_joints = np.concatenate([acc_joints[:a_start], blend_joints, cur.joint_world_positions_xyz[k:]], axis=0)
                acc_roots = np.concatenate([acc_roots[:a_start], blend_roots, cur.root_positions_xyz[k:]], axis=0)
                acc_hdg = np.concatenate([acc_hdg[:a_start], blend_hdg, cur.root_headings_rad[k:]], axis=0)
                if blend_rot is not None and acc_rot is not None and cur.local_joint_rotations is not None:
                    acc_rot = np.concatenate(
                        [acc_rot[:a_start], blend_rot, cur.local_joint_rotations[k:]], axis=0
                    )
                    acc_rot_fmt = new_fmt
                else:
                    acc_rot = None
                    acc_rot_fmt = None
            else:
                # "seed_keyframe" or "none": keep A through the overlap/shared seam frame,
                # append non-overlapping tail B[k:].
                acc_ts = np.concatenate([acc_ts, cur.timestamps_s[k:]], axis=0)
                acc_joints = np.concatenate(
                    [acc_joints, cur.joint_world_positions_xyz[k:]], axis=0
                )
                acc_roots = np.concatenate([acc_roots, cur.root_positions_xyz[k:]], axis=0)
                acc_hdg = np.concatenate([acc_hdg, cur.root_headings_rad[k:]], axis=0)
                if (
                    acc_rot is not None
                    and cur.local_joint_rotations is not None
                    and acc_rot_fmt == cur.rotation_format
                ):
                    acc_rot = np.concatenate([acc_rot, cur.local_joint_rotations[k:]], axis=0)
                elif acc_rot is not None or cur.local_joint_rotations is not None:
                    acc_rot = None
                    acc_rot_fmt = None
                    win_warns.append("incompatible_local_rotations_dropped_at_seam")

        # Namespace artifact_refs when merging multiple windows so nothing collides.
        for rk, rv in cur.artifact_refs.items():
            key = rk if rk not in acc_refs else f"w{win_idx}_{rk}"
            acc_refs[key] = rv
        warnings_per_window.append(tuple(win_warns))

    acc_meta["stitched_windows"] = len(window_tracks)
    if stitch_selector is not None:
        acc_meta["stitch_decisions"] = tuple(decisions)
    stitched = SkeletonTrack(
        avatar_id=first.avatar_id,
        fps=first.fps,
        timestamps_s=acc_ts,
        joint_names=first.joint_names,
        parent_indices=first.parent_indices,
        semantics=first.semantics,
        joint_world_positions_xyz=acc_joints,
        root_positions_xyz=acc_roots,
        root_headings_rad=acc_hdg,
        local_joint_rotations=acc_rot,
        rotation_format=acc_rot_fmt,
        rest_offsets_xyz=first.rest_offsets_xyz,
        artifact_refs=acc_refs,
        backend_metadata=acc_meta,
    )
    return StitchResult(
        track=stitched,
        seam_root_gaps_m=tuple(root_gaps),
        seam_max_joint_gaps_m=tuple(joint_gaps),
        seam_warnings=tuple(warnings_per_window),
        decisions=tuple(decisions),
    )
