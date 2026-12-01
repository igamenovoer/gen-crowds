"""Measure scene clearance, body separation, tracking drift, and foot contact."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np

from gen_crowds.compile import CrowdEpisode
from gen_crowds.ground.support import (
    foot_support,
    horizontal_speeds,
    sample_support,
    stance_foot_mask,
    validate_crowd_inputs,
)
from gen_crowds.motion import AnimatedCrowd, SkeletonTrack
from gen_crowds.scene import NavScene
from gen_crowds.scene.io import _norm_float

from .geometry import segment_segment_distance
from .types import AuditConfig, AuditViolation, AvatarAuditSummary, Stage5CrowdAudit


def _window_indices(timestamps, windows):
    """Attribute shared samples on either side of an overlap's midpoint."""
    if not windows:
        raise ValueError(
            "A generated track requires at least one compiled motion window"
        )
    boundaries = [(a.t_end_s + b.t_start_s) * 0.5 for a, b in zip(windows, windows[1:])]
    return np.array([w.window_index for w in windows])[
        np.searchsorted(boundaries, timestamps, side="right")
    ]


def _record_failures(
    records,
    kind,
    avatar,
    times,
    windows,
    values,
    excess,
    *,
    peer=None,
    peer_windows=None,
    frame_indices=None,
):
    """Record a contiguous run and its worst sample for each pair of owning windows."""
    indices = np.flatnonzero(excess > 0)
    if not len(indices):
        return 0.0
    split = (np.diff(indices) != 1) | (np.diff(windows[indices]) != 0)
    if peer_windows is not None:
        split |= np.diff(peer_windows[indices]) != 0
    for group in np.split(indices, np.flatnonzero(split) + 1):
        worst = group[np.argmax(excess[group])]
        records.append(
            AuditViolation(
                kind=kind,
                avatar_id=avatar,
                window_index=int(windows[worst]),
                frame_index=int(
                    worst if frame_indices is None else frame_indices[worst]
                ),
                time_s=_norm_float(times[worst]),
                value_m=_norm_float(values[worst]),
                severity=_norm_float(excess[worst]),
                failing_frame_count=len(group),
                peer_avatar_id=peer,
                peer_window_index=None
                if peer_windows is None
                else int(peer_windows[worst]),
            )
        )
    return float(np.sum(excess[indices]))


def _capsules(track):
    semantics = track.semantics
    return semantics.body_capsules or (
        (semantics.hips, semantics.head, semantics.torso_radius_m),
    )


def _wall_clearances(scene, track, support):
    gaps = np.full(track.num_frames, np.inf)
    for i, sid in enumerate(support.surface_ids):
        if support.portal_ids[i] is not None:
            continue
        # Use the support level for horizontal obstacle queries even when a joint
        # extends over a second storey. NavScene.segment_clearance also checks
        # boundary edges along the full projected bone between the joint samples.
        points = track.joint_world_positions_xyz[i].copy()
        points[:, 2] = support.elevation_z[i]
        hips_clearance = scene.query_clearance(
            points[track.semantics.hips], surface_id=sid
        )
        gap = hips_clearance.signed_clearance_m - track.semantics.torso_radius_m
        for start, end, radius in _capsules(track):
            clearance = scene.segment_clearance(
                points[start], points[end], surface_id=sid
            )
            gap = min(gap, clearance - radius)
        gaps[i] = gap
    return gaps


def _foot_contact(scene, track, support, config):
    foot_gaps = []
    slow_feet = []
    unsupported = ~support.supported
    for joint in (track.semantics.left_foot, track.semantics.right_foot):
        foot = track.joint_world_positions_xyz[:, joint]
        surface_z, supported = foot_support(
            scene,
            track,
            support,
            joint,
            vertical_tolerance_m=config.vertical_tolerance_m,
        )
        foot_gaps.append(foot[:, 2] - (surface_z + config.foot_sole_offset_m))
        speed = horizontal_speeds(foot, track.timestamps_s)
        slow_feet.append(speed <= config.stance_speed_threshold_mps)
        planted = stance_foot_mask(
            foot[:, 2],
            speed,
            support.elevation_z,
            sole_offset_m=config.foot_sole_offset_m,
            speed_threshold_mps=config.stance_speed_threshold_mps,
            height_threshold_m=config.stance_height_threshold_m,
        )
        unsupported |= planted & ~supported
    lowest = np.minimum(*foot_gaps)
    penetration = np.maximum(-lowest, 0.0)
    # A slow foot is a stance candidate when both feet float; a raised swing
    # foot alone does not represent a floor-contact failure.
    stance_gap = np.where(np.logical_or(*slow_feet), np.maximum(lowest, 0.0), 0.0)
    penetration_excess = penetration - config.max_foot_penetration_m
    stance_excess = stance_gap - config.max_stance_gap_m
    values = np.where(penetration_excess > stance_excess, -penetration, stance_gap)
    excess = np.maximum(penetration_excess, stance_excess)
    # A missing supporting surface fails even when height matches the fallback elevation.
    excess = np.where(unsupported, np.maximum(excess, 1e-3), excess)
    return penetration, stance_gap, values, excess, unsupported


def _audit_track(scene, episode, track, config, records):
    aid, times = track.avatar_id, track.timestamps_s
    compiled = episode.avatars[aid]
    support = sample_support(
        scene,
        track,
        compiled,
        episode.timestamps_s,
        vertical_tolerance_m=config.vertical_tolerance_m,
    )
    windows = _window_indices(times, compiled.windows)
    wall = _wall_clearances(scene, track, support)
    total = _record_failures(
        records,
        "wall_clearance",
        aid,
        times,
        windows,
        wall,
        config.min_wall_margin_m - wall,
    )
    drift = np.linalg.norm(
        track.root_positions_xyz[:, :2] - support.reference_xyz[:, :2], axis=1
    )
    if config.check_root_drift:
        limits = (
            np.interp(times, episode.timestamps_s, compiled.drift_budgets_m)
            + config.root_drift_slack_m
        )
        if config.max_root_drift_m is not None:
            limits = np.minimum(limits, config.max_root_drift_m)
        total += _record_failures(
            records, "root_drift", aid, times, windows, drift, drift - limits
        )

    penetration, stance_gap, values, excess, unsupported = _foot_contact(
        scene, track, support, config
    )
    if config.check_ground_contact:
        total += _record_failures(
            records, "ground_contact", aid, times, windows, values, excess
        )
    return AvatarAuditSummary(
        avatar_id=aid,
        min_wall_clearance_m=_norm_float(wall.min())
        if np.isfinite(wall).any()
        else None,
        min_pairwise_body_gap_m=None,
        max_root_drift_m=_norm_float(drift.max()),
        max_foot_penetration_m=_norm_float(penetration.max()),
        max_stance_gap_m=_norm_float(stance_gap.max()),
        unsupported_frames=int(np.count_nonzero(unsupported)),
    ), total


def _at_times(track: SkeletonTrack, times):
    joints = track.joint_world_positions_xyz
    source = track.timestamps_s
    if np.array_equal(source, times):
        return joints, track.root_positions_xyz, np.arange(len(times))
    # Independent generators may return different sub-frame timestamp offsets.
    # Evaluate both skeletons at each observed time before comparing their bones.
    lo = np.maximum(0, np.searchsorted(source, times, side="right") - 1)
    hi = np.minimum(lo + 1, len(source) - 1)
    dt = source[hi] - source[lo]
    weight = np.divide(times - source[lo], dt, out=np.zeros_like(times), where=dt > 0)
    roots = track.root_positions_xyz
    return (
        joints[lo] + weight[:, None, None] * (joints[hi] - joints[lo]),
        roots[lo] + weight[:, None] * (roots[hi] - roots[lo]),
        np.where(weight > 0.5, hi, lo),
    )


def _pair_gaps(a, b, times, config):
    a_joints, a_roots, indices = _at_times(a, times)
    b_joints, b_roots, _ = _at_times(b, times)
    a_caps, b_caps = _capsules(a), _capsules(b)
    hips_dz = np.abs(
        a_joints[:, a.semantics.hips, 2] - b_joints[:, b.semantics.hips, 2]
    )
    root_dist = np.linalg.norm(a_roots[:, :2] - b_roots[:, :2], axis=1)
    near = (hips_dz <= config.vertical_tolerance_m) & (
        root_dist <= config.broadphase_xy_radius_m
    )

    # Fixed torso cutoffs alone miss unusually long limbs. Box-to-box distance
    # bounds the exact minimum from below; distance between any two capsule
    # endpoints bounds it from above. Only prune samples that cannot violate the
    # threshold or improve the pair's measured worst clearance.
    box_delta = np.maximum(
        a_joints.min(axis=1) - b_joints.max(axis=1),
        b_joints.min(axis=1) - a_joints.max(axis=1),
    )
    lower = (
        np.linalg.norm(np.maximum(box_delta, 0), axis=1)
        - max(c[2] for c in a_caps)
        - max(c[2] for c in b_caps)
    )
    a0, _, ra = a_caps[0]
    b0, _, rb = b_caps[0]
    upper = np.linalg.norm(a_joints[:, a0] - b_joints[:, b0], axis=1).min() - ra - rb
    active = near | (lower <= max(config.min_pairwise_body_gap_m, upper) + 1e-12)
    a_active, b_active = a_joints[active], b_joints[active]
    gaps = np.full(len(a_active), np.inf)
    for ja0, ja1, radius_a in a_caps:
        for jb0, jb1, radius_b in b_caps:
            distance = segment_segment_distance(
                a_active[:, ja0], a_active[:, ja1], b_active[:, jb0], b_active[:, jb1]
            )
            gaps = np.minimum(gaps, distance - radius_a - radius_b)
    result = np.full(len(times), np.inf)
    result[active] = gaps
    return result, indices


def audit_animated_crowd(
    scene: NavScene,
    episode: CrowdEpisode,
    crowd: AnimatedCrowd,
    *,
    config: AuditConfig | None = None,
) -> Stage5CrowdAudit:
    """Audit realized skeleton tracks against the scene, compiled paths and each other."""
    validate_crowd_inputs(scene, episode, crowd)
    config = AuditConfig() if config is None else config
    if not isinstance(config, AuditConfig):
        raise TypeError("config must be an AuditConfig")
    summaries, records = {}, []
    total = 0.0
    for aid, track in crowd.tracks.items():
        summaries[aid], severity = _audit_track(scene, episode, track, config, records)
        total += severity
    for aid, bid in combinations(crowd.avatar_ids, 2):
        a, b = crowd.tracks[aid], crowd.tracks[bid]
        ts = np.union1d(a.timestamps_s, b.timestamps_s)
        ts = ts[
            (ts >= max(a.timestamps_s[0], b.timestamps_s[0]))
            & (ts <= min(a.timestamps_s[-1], b.timestamps_s[-1]))
        ]
        if not len(ts):
            continue
        gaps, indices = _pair_gaps(a, b, ts, config)
        minimum = _norm_float(gaps.min())
        for member in (aid, bid):
            prior = summaries[member].min_pairwise_body_gap_m
            if prior is None or minimum < prior:
                summaries[member] = replace(
                    summaries[member], min_pairwise_body_gap_m=minimum
                )
        total += _record_failures(
            records,
            "pairwise_collision",
            aid,
            ts,
            _window_indices(ts, episode.avatars[aid].windows),
            gaps,
            config.min_pairwise_body_gap_m - gaps,
            peer=bid,
            peer_windows=_window_indices(ts, episode.avatars[bid].windows),
            frame_indices=indices,
        )
    return Stage5CrowdAudit(
        scene.fingerprint,
        episode.fingerprint,
        crowd.fingerprint,
        summaries,
        tuple(records),
        _norm_float(total),
    )
