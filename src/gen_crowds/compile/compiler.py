"""Top-level Stage 2 Motion-Act Compiler entry point assembling CrowdEpisode bundles."""

from __future__ import annotations

from collections.abc import Mapping

from gen_crowds.motion.capabilities import MotionBackendCapabilities
from gen_crowds.scene import NavScene
from gen_crowds.sim.trace import SimulationTrace
from gen_crowds.sim.types import AvatarProfile

from .coalesce import coalesce_behavior_spans, refresh_act_speed_stats
from .constraints import build_avatar_constraints
from .fairing import fair_crowd_trajectories
from .types import (
    CompiledAvatarTrack,
    CompilerConfig,
    CrowdEpisode,
    Stage2Audit,
)
from .windowing import segment_avatar_windows


def compile_crowd_episode(
    scene: NavScene,
    trace: SimulationTrace,
    *,
    capabilities: MotionBackendCapabilities | None = None,
    config: CompilerConfig | None = None,
    avatar_profiles: Mapping[str, AvatarProfile] | None = None,
) -> CrowdEpisode:
    """Compile a Stage 1 SimulationTrace into a clearance-verified, capability-aware CrowdEpisode."""
    if not isinstance(scene, NavScene):
        raise TypeError("scene must be a compiled NavScene instance")
    if not isinstance(trace, SimulationTrace):
        raise TypeError("trace must be a Stage 1 SimulationTrace instance")

    caps = capabilities if capabilities is not None else MotionBackendCapabilities.default()
    cfg = config if config is not None else CompilerConfig()

    ordered_ids = sorted(trace.avatars.keys())
    ts = trace.timestamps_s

    body_radii: dict[str, float] = {}
    planning_radii: dict[str, float] = {}
    heights: dict[str, float] = {}
    roles: dict[str, str] = {}

    for aid in ordered_ids:
        prof = avatar_profiles[aid] if (avatar_profiles is not None and aid in avatar_profiles) else None
        if prof is not None:
            body_radii[aid] = float(prof.body_radius_m)
            planning_radii[aid] = float(prof.planning_radius_m)
            heights[aid] = float(prof.height_m)
            roles[aid] = str(prof.role)
        else:
            body_radii[aid] = float(cfg.default_body_radius_m)
            planning_radii[aid] = float(cfg.default_planning_radius_m)
            heights[aid] = float(cfg.default_height_m)
            roles[aid] = str(cfg.default_role)

    # Pass 1: Hindsight BehaviorSpan coalescing per avatar.
    raw_span_count = 0
    acts_by_avatar = {}
    for aid in ordered_ids:
        av = trace.avatars[aid]
        raw_span_count += len(av.behavior_spans)
        acts_by_avatar[aid] = coalesce_behavior_spans(
            avatar_id=aid,
            spans=av.behavior_spans,
            timestamps_s=ts,
            speeds_mps=av.speeds_mps,
            min_act_duration_s=caps.min_act_duration_s,
            gaze_merge_tolerance_m=cfg.gaze_merge_tolerance_m,
            role=roles[aid],
            active_portal_ids=av.active_portal_ids,
        )

    # Pass 2: Clearance-verified multi-avatar trajectory & heading fairing.
    fairing = fair_crowd_trajectories(
        scene=scene,
        trace=trace,
        acts_by_avatar=acts_by_avatar,
        capabilities=caps,
        config=cfg,
        body_radii_m=body_radii,
        planning_radii_m=planning_radii,
    )

    # Pass 3 & 4: Refresh act speed stats, build risk-adaptive constraints, and segment windows.
    compiled_avatars: dict[str, CompiledAvatarTrack] = {}
    compiled_act_count = 0
    window_count = 0
    stationary_seam_count = 0
    overlap_seam_count = 0
    warnings: list[str] = []

    for aid in ordered_ids:
        raw_av = trace.avatars[aid]
        faired = fairing.avatars[aid]
        acts = refresh_act_speed_stats(acts_by_avatar[aid], ts, faired.speeds_mps)
        compiled_act_count += len(acts)

        tiers, drift_budgets, constraints, constrain_hdg, bn_ids = build_avatar_constraints(
            scene=scene,
            timestamps_s=ts,
            positions_xyz=faired.positions_xyz,
            headings_rad=faired.headings_rad,
            speeds_mps=faired.speeds_mps,
            surface_ids=raw_av.surface_ids,
            active_portal_ids=raw_av.active_portal_ids,
            wall_clearances_m=faired.wall_clearances_m,
            nearest_neighbor_dists_m=faired.nearest_neighbor_dists_m,
            acts=acts,
            body_radius_m=body_radii[aid],
            capabilities=caps,
            config=cfg,
        )

        windows = segment_avatar_windows(
            timestamps_s=ts,
            positions_xyz=faired.positions_xyz,
            headings_rad=faired.headings_rad,
            speeds_mps=faired.speeds_mps,
            surface_ids=raw_av.surface_ids,
            active_portal_ids=raw_av.active_portal_ids,
            tightness_tiers=tiers,
            drift_budgets_m=drift_budgets,
            constrain_headings=constrain_hdg,
            bottleneck_ids=bn_ids,
            acts=acts,
            constraints=constraints,
            capabilities=caps,
            config=cfg,
        )
        window_count += len(windows)
        for w in windows:
            if w.exit_seam is not None:
                if w.exit_seam.kind == "stationary_hold":
                    stationary_seam_count += 1
                else:
                    overlap_seam_count += 1

        compiled_avatars[aid] = CompiledAvatarTrack(
            avatar_id=aid,
            positions_xyz=faired.positions_xyz,
            velocities_xyz=faired.velocities_xyz,
            headings_rad=faired.headings_rad,
            speeds_mps=faired.speeds_mps,
            surface_ids=raw_av.surface_ids,
            active_portal_ids=raw_av.active_portal_ids,
            wall_clearances_m=faired.wall_clearances_m,
            nearest_neighbor_dists_m=faired.nearest_neighbor_dists_m,
            tightness_tiers=tiers,
            drift_budgets_m=drift_budgets,
            acts=acts,
            constraints=constraints,
            windows=windows,
            body_radius_m=body_radii[aid],
            planning_radius_m=planning_radii[aid],
            height_m=heights[aid],
            role=roles[aid],
        )

    if fairing.fairing_rollbacks > 0:
        warnings.append(
            f"Local fairing rolled back {fairing.fairing_rollbacks} time(s) to preserve clearance floor"
        )
    if fairing.new_wall_breaches > 0:
        warnings.append(
            f"Detected {fairing.new_wall_breaches} wall-breach frame(s) after compilation"
        )

    audit = Stage2Audit(
        raw_span_count=raw_span_count,
        compiled_act_count=compiled_act_count,
        window_count=window_count,
        stationary_seam_count=stationary_seam_count,
        overlap_seam_count=overlap_seam_count,
        raw_min_wall_clearance_m=fairing.raw_min_wall_clearance_m,
        compiled_min_wall_clearance_m=fairing.compiled_min_wall_clearance_m,
        raw_min_pairwise_distance_m=fairing.raw_min_pairwise_distance_m,
        compiled_min_pairwise_distance_m=fairing.compiled_min_pairwise_distance_m,
        raw_peak_yaw_rate_rad_s=fairing.raw_peak_yaw_rate_rad_s,
        compiled_peak_yaw_rate_rad_s=fairing.compiled_peak_yaw_rate_rad_s,
        raw_peak_accel_mps2=fairing.raw_peak_accel_mps2,
        compiled_peak_accel_mps2=fairing.compiled_peak_accel_mps2,
        max_root_displacement_m=fairing.max_root_displacement_m,
        fairing_rollbacks=fairing.fairing_rollbacks,
        new_wall_breaches=fairing.new_wall_breaches,
        warnings=tuple(warnings),
    )

    return CrowdEpisode(
        scene_fingerprint=scene.fingerprint,
        trace_fingerprint=trace.audit.fingerprint,
        seed=int(trace.seed),
        dt_s=float(trace.dt_s),
        timestamps_s=ts,
        capabilities=caps,
        config=cfg,
        avatars=compiled_avatars,
        audit=audit,
    )
