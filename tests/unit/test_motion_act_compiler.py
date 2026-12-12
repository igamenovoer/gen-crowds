"""Unit tests for Stage 2 Motion-Act Compiler (coalescing, fairing, constraints, windowing, IO)."""

from __future__ import annotations

import json
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gen_crowds.compile import (
    CompilerConfig,
    MotionBackendCapabilities,
    coalesce_behavior_spans,
    compile_crowd_episode,
    crowd_episode_to_payload,
    fair_crowd_trajectories,
    load_crowd_episode,
    save_crowd_episode,
)
from gen_crowds.prep import bake_from_polygons
from gen_crowds.scene import NavScene, NavSceneBuilder
from gen_crowds.sim import (
    AvatarProfile,
    AvatarSpec,
    GoalQueueMind,
    GoToPlace,
    SimConfig,
    Simulation,
)
from gen_crowds.sim.trace import AvatarTrace, BehaviorSpan, build_simulation_trace


def _build_room_with_pillar_scene() -> NavScene:
    outer = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hole = [(4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0)]
    batch = bake_from_polygons("main", outer, [hole], elevation_z=0.0)
    return batch.to_nav_scene()


def _make_trace_from_positions(
    scene: NavScene,
    positions_by_id: dict[str, np.ndarray],
    spans_by_id: dict[str, tuple[BehaviorSpan, ...]],
    *,
    dt_s: float = 1.0 / 30.0,
    surface_id: str = "main",
    portal_ids_by_id: dict[str, tuple[str | None, ...]] | None = None,
) -> tuple[np.ndarray, object]:
    n = next(iter(positions_by_id.values())).shape[0]
    ts = np.arange(n, dtype=np.float64) * dt_s
    avatar_traces: dict[str, AvatarTrace] = {}
    ordered_ids = sorted(positions_by_id.keys())

    for aid in ordered_ids:
        pos = np.asarray(positions_by_id[aid], dtype=np.float64)
        vel = np.zeros_like(pos)
        if n > 1:
            vel[1:] = np.diff(pos, axis=0) / dt_s
            vel[0] = vel[1]
        spd = np.hypot(vel[:, 0], vel[:, 1])
        hdg = np.zeros(n, dtype=np.float64)
        last_h = 0.0
        for t in range(n):
            if spd[t] > 1e-4:
                last_h = math.atan2(float(vel[t, 1]), float(vel[t, 0]))
            hdg[t] = last_h
        wclr = np.array(
            [scene.query_clearance(pos[t], surface_id=surface_id).signed_clearance_m for t in range(n)],
            dtype=np.float64,
        )
        nn = np.full(n, np.inf, dtype=np.float64)
        for other in ordered_ids:
            if other == aid:
                continue
            opos = np.asarray(positions_by_id[other], dtype=np.float64)
            d = np.hypot(pos[:, 0] - opos[:, 0], pos[:, 1] - opos[:, 1])
            nn = np.minimum(nn, d)
        pids = (
            portal_ids_by_id[aid]
            if portal_ids_by_id is not None and aid in portal_ids_by_id
            else (None,) * n
        )
        for arr in (pos, vel, hdg, spd, wclr, nn):
            arr.setflags(write=False)
        avatar_traces[aid] = AvatarTrace(
            avatar_id=aid,
            positions_xyz=pos,
            velocities_xyz=vel,
            headings_rad=hdg,
            speeds_mps=spd,
            surface_ids=(surface_id,) * n,
            active_portal_ids=pids,
            wall_clearances_m=wclr,
            nearest_neighbor_dists_m=nn,
            behavior_spans=spans_by_id[aid],
        )

    trace = build_simulation_trace(
        seed=42,
        dt_s=dt_s,
        timestamps_s=ts,
        avatar_traces=avatar_traces,
        vertical_tolerance_m=1.75,
        stall_speed_threshold_mps=0.05,
        stall_duration_s=3.0,
    )
    return ts, trace


class MotionActCoalesceTests(unittest.TestCase):
    def test_coalesce_merges_gaze_jitter_converse_spans(self) -> None:
        dt = 1.0 / 30.0
        ts = np.arange(0, 61, dtype=np.float64) * dt
        speeds = np.zeros_like(ts)
        # 10 consecutive 0.2 s converse_with_peer spans with <= 0.06 m gaze jitter.
        spans = tuple(
            BehaviorSpan(
                t_start_s=i * 0.2,
                t_end_s=(i + 1) * 0.2,
                mode="interact",
                gait="stand",
                action_tag="converse_with_peer",
                goal_id="follow-leader",
                gaze_target_xyz=(2.0 + 0.02 * (i % 3), 3.0 - 0.01 * (i % 2), 1.6),
                interaction_peer_id="leader-01",
            )
            for i in range(10)
        )
        acts = coalesce_behavior_spans(
            avatar_id="pair-comp-05",
            spans=spans,
            timestamps_s=ts,
            speeds_mps=speeds,
            min_act_duration_s=1.5,
            gaze_merge_tolerance_m=0.20,
            role="visitor",
        )
        self.assertEqual(len(acts), 1)
        act = acts[0]
        self.assertEqual(act.act_id, "pair-comp-05-act-0")
        self.assertAlmostEqual(act.t_start_s, 0.0)
        self.assertAlmostEqual(act.t_end_s, 2.0)
        self.assertEqual(act.mode, "interact")
        self.assertEqual(act.action_tag, "converse_with_peer")
        self.assertEqual(act.interaction_peer_id, "leader-01")
        self.assertIsNotNone(act.gaze_target_xyz)
        assert act.gaze_target_xyz is not None
        self.assertAlmostEqual(act.gaze_target_xyz[0], 2.018, places=2)
        self.assertIn("social:peer", act.style_tags)

    def test_coalesce_absorbs_gait_flicker_preserves_yield_queue_and_portal(self) -> None:
        dt = 0.1
        ts = np.arange(0, 121, dtype=np.float64) * dt
        speeds = np.full_like(ts, 1.0)
        spans = (
            BehaviorSpan(0.0, 3.0, "move", "walk", "walk_to_place", goal_id="g0"),
            # Short 0.2 s non-urgent gait flicker inside a longer walk.
            BehaviorSpan(3.0, 3.2, "move", "brisk_walk", "walk_to_place", goal_id="g0"),
            BehaviorSpan(3.2, 6.0, "move", "walk", "walk_to_place", goal_id="g0"),
            # Protected short 1.4 s bottleneck yield (< min_act_duration_s=1.5).
            BehaviorSpan(6.0, 7.4, "yield", "stand", "yield_bottleneck", bottleneck_id="bn_0"),
            # Protected short 1.2 s place queue (< min_act_duration_s=1.5).
            BehaviorSpan(7.4, 8.6, "queue", "stand", "wait_in_queue", goal_id="place_0"),
            # Protected short 1.0 s portal traversal (< min_act_duration_s=1.5).
            BehaviorSpan(8.6, 9.6, "move", "walk", "traverse_portal", portal_id="stair_0"),
            BehaviorSpan(9.6, 12.0, "move", "walk", "walk_to_place", goal_id="g1"),
        )
        acts = coalesce_behavior_spans(
            avatar_id="guest-01",
            spans=spans,
            timestamps_s=ts,
            speeds_mps=speeds,
            min_act_duration_s=1.5,
            gaze_merge_tolerance_m=0.20,
        )
        # Expected: [0..6.0 walk, 6.0..7.4 yield, 7.4..8.6 queue, 8.6..9.6 portal, 9.6..12.0 walk]
        self.assertEqual(len(acts), 5)
        self.assertAlmostEqual(acts[0].t_start_s, 0.0)
        self.assertAlmostEqual(acts[0].t_end_s, 6.0)
        self.assertEqual(acts[0].gait, "walk")
        self.assertEqual(acts[1].mode, "yield")
        self.assertEqual(acts[1].bottleneck_id, "bn_0")
        self.assertEqual(acts[2].mode, "queue")
        self.assertEqual(acts[3].portal_id, "stair_0")
        self.assertIn("traversal:portal", acts[3].style_tags)
        self.assertEqual(acts[4].goal_id, "g1")


class TrajectoryFairingTests(unittest.TestCase):
    def test_frozen_motion_survives_fairing_and_episode_roundtrip(self) -> None:
        scene = _build_room_with_pillar_scene()
        n, dt = 121, 1 / 30
        x = np.linspace(1.0, 8.0, n)
        zigzag = 0.07 * np.sin(np.arange(n) * 2.0)
        source = np.column_stack((np.ones(n), 2.0 + zigzag, np.zeros(n)))
        live = np.column_stack((x, 8.0 + zigzag, np.zeros(n)))
        span = (BehaviorSpan(0.0, (n - 1) * dt, "move", "walk", "walk_path"),)
        _, trace = _make_trace_from_positions(
            scene, {"source": source, "live": live}, {"source": span, "live": span}, dt_s=dt
        )
        # Retain supplied channels even when they cannot be reconstructed from positions.
        recorded = replace(
            trace.avatars["source"],
            positions_xyz=np.round(source, 9),
            velocities_xyz=np.full((n, 3), 0.125),
            speeds_mps=np.full(n, 0.75),
            headings_rad=np.round(np.linspace(-3.0, 3.0, n), 9),
            nearest_neighbor_dists_m=np.full(n, 99.0),
        )
        trace = replace(trace, timestamps_s=np.round(trace.timestamps_s, 9),
                        avatars={**trace.avatars, "source": recorded})
        source_acts = coalesce_behavior_spans(
            avatar_id="source", spans=recorded.behavior_spans,
            timestamps_s=trace.timestamps_s, speeds_mps=recorded.speeds_mps,
        )
        source_acts = tuple(replace(act, act_id="retained-" + act.act_id) for act in source_acts)
        episode = compile_crowd_episode(
            scene, trace, frozen_actor_ids={"source"}, frozen_acts={"source": source_acts},
            config=CompilerConfig(fairing_sigma_s=0.3)
        )
        frozen = episode.avatars["source"]
        for channel in ("positions_xyz", "velocities_xyz", "speeds_mps", "headings_rad"):
            np.testing.assert_array_equal(getattr(frozen, channel), getattr(recorded, channel))
        self.assertEqual(frozen.surface_ids, recorded.surface_ids)
        self.assertEqual(frozen.active_portal_ids, recorded.active_portal_ids)
        self.assertEqual(tuple(act.act_id for act in frozen.acts), tuple(act.act_id for act in source_acts))
        self.assertFalse(np.array_equal(episode.avatars["live"].positions_xyz, live))
        self.assertLess(float(frozen.nearest_neighbor_dists_m.max()), 12.0)
        self.assertLessEqual(episode.audit.compiled_min_pairwise_distance_m,
                             episode.audit.raw_min_pairwise_distance_m + 0.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            save_crowd_episode(episode, path)
            reloaded = load_crowd_episode(path)
            for channel in ("positions_xyz", "velocities_xyz", "speeds_mps", "headings_rad"):
                np.testing.assert_array_equal(getattr(reloaded.avatars["source"], channel), getattr(recorded, channel))
            np.testing.assert_array_equal(reloaded.timestamps_s, trace.timestamps_s)

    def test_unknown_frozen_actor_is_rejected(self) -> None:
        scene = _build_room_with_pillar_scene()
        positions = np.array([[1.0, 2.0, 0.0], [1.1, 2.0, 0.0]])
        span = (BehaviorSpan(0.0, 1 / 30, "move", "walk", "walk_path"),)
        _, trace = _make_trace_from_positions(scene, {"live": positions}, {"live": span})
        with self.assertRaisesRegex(ValueError, "unknown frozen actor"):
            compile_crowd_episode(scene, trace, frozen_actor_ids={"missing"})
        with self.assertRaisesRegex(ValueError, "only reference frozen"):
            compile_crowd_episode(scene, trace, frozen_acts={"live": ()})
        fallback = compile_crowd_episode(scene, trace, frozen_actor_ids={"live"}, frozen_acts={"live": ()})
        self.assertTrue(fallback.avatars["live"].acts)

    def test_fairing_smooths_zigzag_obstacle_turn_preserving_clearance(self) -> None:
        scene = _build_room_with_pillar_scene()
        dt = 1.0 / 30.0
        n = 150
        # Walk along x from 1.5 -> 3.0 at y=2.5, turn up along x=3.0 -> y=8.0, with lateral zig-zag jitter.
        t_idx = np.arange(n, dtype=np.float64)
        base_x = np.where(t_idx < 60, 1.5 + (1.5 / 60.0) * t_idx, 3.0)
        base_y = np.where(t_idx < 60, 2.5, 2.5 + (5.5 / 89.0) * (t_idx - 60))
        # Add high-frequency zig-zag perturbation inside interior while maintaining >= 0.65 m clearance.
        envelope = np.sin(np.pi * t_idx / (n - 1)) ** 2
        zigzag = 0.06 * envelope * np.sin(2.0 * np.pi * t_idx / 5.0)
        pos = np.column_stack([base_x + zigzag, base_y - zigzag, np.zeros(n)])

        spans = (BehaviorSpan(0.0, (n - 1) * dt, "move", "walk", "walk_path"),)
        ts, trace = _make_trace_from_positions(scene, {"a1": pos}, {"a1": spans}, dt_s=dt)
        acts = {"a1": coalesce_behavior_spans(avatar_id="a1", spans=spans, timestamps_s=ts, speeds_mps=trace.avatars["a1"].speeds_mps)}

        caps = MotionBackendCapabilities.default()
        cfg = CompilerConfig(fairing_sigma_s=0.25)
        result = fair_crowd_trajectories(
            scene=scene,
            trace=trace,
            acts_by_avatar=acts,
            capabilities=caps,
            config=cfg,
            body_radii_m={"a1": 0.28},
            planning_radii_m={"a1": 0.35},
        )
        self.assertEqual(result.new_wall_breaches, 0)
        self.assertGreaterEqual(result.compiled_min_wall_clearance_m, 0.35 - 1e-3)
        self.assertLess(result.compiled_peak_yaw_rate_rad_s, result.raw_peak_yaw_rate_rad_s)
        self.assertLess(result.compiled_peak_accel_mps2, result.raw_peak_accel_mps2)
        self.assertGreater(result.max_root_displacement_m, 1e-3)

    def test_fairing_rolls_back_locally_on_wall_corner_and_peer_encroachment(self) -> None:
        scene = _build_room_with_pillar_scene()
        dt = 1.0 / 30.0
        n = 121
        # Sharp 90-degree turn tightly hugging the pillar corner (4.0, 4.0) at clearance ~0.36 m:
        # Leg 1: (3.64, 2.0) -> (3.64, 3.64) -> wait, pillar is [4,6]x[4,6], so (3.64, 3.64) has clearance sqrt(0.36^2+0.36^2)=0.509 m;
        # Hug closely along y=3.64 from x=6.0 -> x=3.64, then up x=3.64 from y=3.64 -> y=6.0.
        # Unconstrained large Gaussian smoothing cuts diagonally INSIDE the pillar [4,6]x[4,6]!
        half = n // 2
        x1 = np.linspace(6.0, 3.64, half + 1)
        y1 = np.full(half + 1, 3.64)
        x2 = np.full(n - half - 1, 3.64)
        y2 = np.linspace(3.64, 6.0, n - half)[1:]
        pos_a = np.column_stack([np.concatenate([x1, x2]), np.concatenate([y1, y2]), np.zeros(n)])

        # Second avatar standing stationary just inside the inner side of a bend on open floor,
        # positioned at (2.80, 2.20) while a curved path passes cleanly at 0.72 m separation.
        pos_b = np.column_stack([np.full(n, 3.0), np.full(n, 5.2), np.zeros(n)])

        spans_a = (BehaviorSpan(0.0, (n - 1) * dt, "move", "walk", "round_pillar"),)
        spans_b = (BehaviorSpan(0.0, (n - 1) * dt, "hold", "stand", "stand_idle"),)
        ts, trace = _make_trace_from_positions(
            scene,
            {"a1": pos_a, "b1": pos_b},
            {"a1": spans_a, "b1": spans_b},
            dt_s=dt,
        )
        acts = {
            aid: coalesce_behavior_spans(
                avatar_id=aid,
                spans=trace.avatars[aid].behavior_spans,
                timestamps_s=ts,
                speeds_mps=trace.avatars[aid].speeds_mps,
            )
            for aid in ("a1", "b1")
        }
        caps = MotionBackendCapabilities.default()
        # Aggressive fairing_sigma_s intentionally forces corner-cutting on the raw curve
        # so the BVH clearance guard must locally roll back.
        cfg = CompilerConfig(fairing_sigma_s=0.60, max_backoff_steps=4)
        result = fair_crowd_trajectories(
            scene=scene,
            trace=trace,
            acts_by_avatar=acts,
            capabilities=caps,
            config=cfg,
            body_radii_m={"a1": 0.28, "b1": 0.28},
            planning_radii_m={"a1": 0.35, "b1": 0.35},
        )
        self.assertGreater(result.fairing_rollbacks, 0)
        self.assertEqual(result.new_wall_breaches, 0)
        self.assertGreaterEqual(
            result.compiled_min_wall_clearance_m,
            result.raw_min_wall_clearance_m - cfg.clearance_tolerance_m,
        )
        assert result.raw_min_pairwise_distance_m is not None
        assert result.compiled_min_pairwise_distance_m is not None
        self.assertGreaterEqual(
            result.compiled_min_pairwise_distance_m,
            result.raw_min_pairwise_distance_m - cfg.clearance_tolerance_m,
        )

    def test_fairing_pairwise_only_rollback_on_open_floor(self) -> None:
        outer = [(0.0, 0.0), (14.0, 0.0), (14.0, 14.0), (0.0, 14.0)]
        scene = bake_from_polygons("plaza", outer, elevation_z=0.0).to_nav_scene()
        dt = 1.0 / 30.0
        n = 121
        # Avatar A detours tightly around stationary Avatar B at (7.0, 6.25).
        # Path goes (4.0, 7.0) -> (7.0, 7.0) -> (10.0, 7.0) with a triangular arc bumping up to y=7.0
        # while start/end sit at y=5.5, so aggressive smoothing pulls chord straight through B at (7.0, 6.25)!
        xs = np.linspace(4.0, 10.0, n)
        half = n // 2
        ys = np.concatenate(
            [np.linspace(5.5, 7.0, half + 1), np.linspace(7.0, 5.5, n - half)[1:]]
        )
        pos_a = np.column_stack([xs, ys, np.zeros(n)])
        pos_b = np.column_stack([np.full(n, 7.0), np.full(n, 6.25), np.zeros(n)])

        spans_a = (BehaviorSpan(0.0, (n - 1) * dt, "move", "walk", "detour"),)
        spans_b = (BehaviorSpan(0.0, (n - 1) * dt, "hold", "stand", "stand_idle"),)
        ts, trace = _make_trace_from_positions(
            scene,
            {"a1": pos_a, "b1": pos_b},
            {"a1": spans_a, "b1": spans_b},
            dt_s=dt,
            surface_id="plaza",
        )
        acts = {
            aid: coalesce_behavior_spans(
                avatar_id=aid,
                spans=trace.avatars[aid].behavior_spans,
                timestamps_s=ts,
                speeds_mps=trace.avatars[aid].speeds_mps,
            )
            for aid in ("a1", "b1")
        }
        cfg = CompilerConfig(fairing_sigma_s=0.80, max_backoff_steps=4)
        result = fair_crowd_trajectories(
            scene=scene,
            trace=trace,
            acts_by_avatar=acts,
            capabilities=MotionBackendCapabilities.default(),
            config=cfg,
            body_radii_m={"a1": 0.28, "b1": 0.28},
            planning_radii_m={"a1": 0.35, "b1": 0.35},
        )
        self.assertGreater(result.fairing_rollbacks, 0)
        assert result.raw_min_pairwise_distance_m is not None
        assert result.compiled_min_pairwise_distance_m is not None
        self.assertGreaterEqual(
            result.compiled_min_pairwise_distance_m,
            result.raw_min_pairwise_distance_m - cfg.clearance_tolerance_m,
        )


def _build_plaza_and_bottleneck_scene() -> NavScene:
    # Wide open room [0,8]x[0,8], narrow 1.20 m doorway [8,9]x[3.4,4.6], second room [9,15]x[0,8].
    ring = [
        (0.0, 0.0),
        (8.0, 0.0),
        (8.0, 3.4),
        (9.0, 3.4),
        (9.0, 0.0),
        (15.0, 0.0),
        (15.0, 8.0),
        (9.0, 8.0),
        (9.0, 4.6),
        (8.0, 4.6),
        (8.0, 8.0),
        (0.0, 8.0),
    ]
    batch = bake_from_polygons(
        "hall",
        ring,
        detect_bottlenecks_max_width_m=1.60,
        bottleneck_planning_radius_m=0.35,
    )
    builder = NavSceneBuilder()
    for s in batch.surfaces:
        builder.add_convex_surface(s.surface_id, s.vertices_xyz, s.polygons)
    for b in batch.bottlenecks:
        builder.add_bottleneck(
            b.bottleneck_id,
            surface_id=b.surface_id,
            cross_section_xyz=b.cross_section_xyz,
            width_m=b.width_m,
            kind=b.kind,
            lane_capacity=b.lane_capacity,
            staging_points_xyz=b.staging_points_xyz,
            allowed=b.allowed,
        )
    builder.add_place(
        "west_plaza",
        (2.5, 4.0, 0.0),
        radius_m=0.6,
        surface_id="hall",
        capacity=2,
        gaze_target_xyz=(2.5, 7.5, 1.5),
    )
    builder.add_place(
        "east_landmark",
        (12.5, 4.0, 0.0),
        radius_m=0.6,
        surface_id="hall",
        capacity=1,
        gaze_target_xyz=(14.5, 4.0, 1.6),
    )
    return builder.build()


class ConstraintsWindowingAndEpisodeTests(unittest.TestCase):
    def test_risk_adaptive_constraints_open_plaza_vs_bottleneck_and_dwell(self) -> None:
        scene = _build_plaza_and_bottleneck_scene()
        dt = 0.1
        # 0..6 s: straight walk across wide open plaza (2.0 -> 7.0, y=4.0, wall clearance >= 2.0 m)
        # 6..9 s: walk through narrow 1.20 m doorway (7.0 -> 10.0, y=4.0, clearance <= 0.60 m + bottleneck)
        # 9..11 s: walk to landmark (10.0 -> 12.5, y=4.0)
        # 11..14 s: stationary interact dwell facing (14.5, 4.0, 1.6)
        n = 141
        ts = np.arange(n, dtype=np.float64) * dt
        xs = np.empty(n, dtype=np.float64)
        for i, t in enumerate(ts):
            if t <= 6.0:
                xs[i] = 2.0 + (5.0 / 6.0) * t
            elif t <= 9.0:
                xs[i] = 7.0 + (3.0 / 3.0) * (t - 6.0)
            elif t <= 11.0:
                xs[i] = 10.0 + (2.5 / 2.0) * (t - 9.0)
            else:
                xs[i] = 12.5
        pos = np.column_stack([xs, np.full(n, 4.0), np.zeros(n)])
        spans = (
            BehaviorSpan(0.0, 11.0, "move", "walk", "walk_to_landmark", goal_id="east_landmark"),
            BehaviorSpan(
                11.0,
                14.0,
                "interact",
                "stand",
                "inspect_landmark",
                goal_id="east_landmark",
                gaze_target_xyz=(14.5, 4.0, 1.6),
            ),
        )
        _, trace = _make_trace_from_positions(scene, {"g1": pos}, {"g1": spans}, dt_s=dt, surface_id="hall")
        caps = MotionBackendCapabilities(max_window_duration_s=None, overlap_duration_s=0.0)
        ep = compile_crowd_episode(scene, trace, capabilities=caps)
        av = ep.avatars["g1"]

        open_samples = [c for c in av.constraints if 0.5 <= c.time_s <= 5.0]
        bn_samples = [c for c in av.constraints if 7.0 <= c.time_s <= 8.2]
        dwell_samples = [c for c in av.constraints if 11.2 <= c.time_s <= 13.8]

        self.assertTrue(open_samples)
        self.assertTrue(bn_samples)
        self.assertTrue(dwell_samples)

        self.assertTrue(all(c.tightness == "loose" for c in open_samples))
        self.assertTrue(all(c.tightness == "strict" for c in bn_samples))
        self.assertTrue(all(c.tightness == "strict" and c.constrain_heading for c in dwell_samples))
        self.assertTrue(any(c.bottleneck_id is not None for c in bn_samples))

        # Open plaza has larger inter-sample time spacing and larger drift budget than bottleneck.
        open_dt = float(np.mean(np.diff([c.time_s for c in open_samples])))
        bn_dt = float(np.mean(np.diff([c.time_s for c in bn_samples])))
        self.assertGreater(open_dt, bn_dt * 2.0)
        self.assertGreater(
            float(np.mean([c.drift_budget_m for c in open_samples])),
            float(np.mean([c.drift_budget_m for c in bn_samples])),
        )

    def test_windowing_prefers_stationary_hold_and_falls_back_to_overlap_walk(self) -> None:
        outer = [(0.0, 0.0), (30.0, 0.0), (30.0, 10.0), (0.0, 10.0)]
        scene = bake_from_polygons("corridor", outer, elevation_z=0.0).to_nav_scene()
        dt = 0.1

        # Case A: 24.0 s episode with a 3.5 s stationary interact dwell at [9.5, 13.0] under max_win=12.0.
        n_a = 241
        ts_a = np.arange(n_a, dtype=np.float64) * dt
        xs_a = np.where(
            ts_a < 9.5,
            2.0 + 1.0 * ts_a,
            np.where(ts_a <= 13.0, 11.5, 11.5 + 1.0 * (ts_a - 13.0)),
        )
        pos_a = np.column_stack([xs_a, np.full(n_a, 5.0), np.zeros(n_a)])
        spans_a = (
            BehaviorSpan(0.0, 9.5, "move", "walk", "walk_leg1"),
            BehaviorSpan(9.5, 13.0, "interact", "stand", "pause_interact", gaze_target_xyz=(11.5, 8.0, 1.5)),
            BehaviorSpan(13.0, 24.0, "move", "walk", "walk_leg2"),
        )
        _, trace_a = _make_trace_from_positions(
            scene, {"a1": pos_a}, {"a1": spans_a}, dt_s=dt, surface_id="corridor"
        )
        caps_a = MotionBackendCapabilities(
            max_window_duration_s=12.0,
            min_window_duration_s=2.0,
            continuation_mode="seed_keyframe",
            overlap_duration_s=0.0,
        )
        ep_a = compile_crowd_episode(scene, trace_a, capabilities=caps_a)
        wins_a = ep_a.avatars["a1"].windows
        self.assertGreaterEqual(len(wins_a), 2)
        for w in wins_a:
            self.assertLessEqual(w.duration_s, 12.0 + 1e-6)
            self.assertGreater(len(w.acts), 0)
            self.assertEqual(w.constraints[0].frame_index, 0)
            self.assertEqual(w.constraints[-1].frame_index, w.num_frames - 1)
        # First seam MUST be stationary_hold inside [9.5, 13.0].
        assert wins_a[0].exit_seam is not None
        self.assertEqual(wins_a[0].exit_seam.kind, "stationary_hold")
        self.assertGreaterEqual(wins_a[0].exit_seam.time_s, 9.5)
        self.assertLessEqual(wins_a[0].exit_seam.time_s, 13.0)
        self.assertTrue(wins_a[0].exit_seam.requires_pose_continuation)
        self.assertGreaterEqual(ep_a.audit.stationary_seam_count, 1)

        # Case B: 20.0 s continuous walk with no pause under max_win=10.0, overlap=0.5.
        n_b = 201
        ts_b = np.arange(n_b, dtype=np.float64) * dt
        pos_b = np.column_stack([2.0 + 1.1 * ts_b, np.full(n_b, 5.0), np.zeros(n_b)])
        spans_b = (BehaviorSpan(0.0, 20.0, "move", "walk", "long_walk"),)
        _, trace_b = _make_trace_from_positions(
            scene, {"b1": pos_b}, {"b1": spans_b}, dt_s=dt, surface_id="corridor"
        )
        caps_b = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            min_window_duration_s=2.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
        )
        ep_b = compile_crowd_episode(scene, trace_b, capabilities=caps_b)
        wins_b = ep_b.avatars["b1"].windows
        self.assertGreaterEqual(len(wins_b), 2)
        for w in wins_b:
            self.assertLessEqual(w.duration_s, 10.0 + 1e-6)
        for i in range(len(wins_b) - 1):
            seam = wins_b[i].exit_seam
            assert seam is not None
            self.assertEqual(seam.kind, "overlap_walk")
            self.assertAlmostEqual(seam.overlap_s, 0.5, places=3)
            self.assertAlmostEqual(wins_b[i].t_end_s - wins_b[i + 1].t_start_s, 0.5, places=3)
        self.assertEqual(ep_b.audit.overlap_seam_count, len(wins_b) - 1)

    def test_full_overlap_target_is_capped_at_short_windows(self) -> None:
        scene = _build_room_with_pillar_scene()
        caps = MotionBackendCapabilities(
            max_window_duration_s=2.0,
            overlap_duration_s=2.0,
        )
        config = CompilerConfig(min_stationary_seam_duration_s=None)
        self.assertEqual(CompilerConfig.from_dict(config.to_dict()), config)

        # The source clock places the last usable frame before the window limit
        # at 1.5 seconds. The overlap must still allow at least one new frame.
        dt = 0.75
        positions = np.tile((2.0, 3.0, 0.0), (7, 1))
        spans = (BehaviorSpan(0.0, 4.5, "hold", "stand", "wait"),)
        _, trace = _make_trace_from_positions(
            scene, {"a1": positions}, {"a1": spans}, dt_s=dt
        )
        episode = compile_crowd_episode(scene, trace, capabilities=caps, config=config)
        windows = episode.avatars["a1"].windows
        self.assertEqual(windows[0].start_frame, 0)
        self.assertEqual(windows[-1].end_frame, len(positions) - 1)
        self.assertGreater(len(windows), 1)
        for before, after in zip(windows, windows[1:]):
            self.assertGreater(after.start_frame, before.start_frame)
            self.assertGreater(after.end_frame, before.end_frame)
            seam = before.exit_seam
            assert seam is not None
            self.assertEqual(seam, after.entry_seam)
            self.assertEqual(seam.kind, "overlap_walk")
            self.assertEqual(seam.overlap_s, before.t_end_s - after.t_start_s)
            self.assertEqual(seam.overlap_s, before.duration_s - dt)
            self.assertLessEqual(seam.overlap_s, after.duration_s)

    def test_overlap_cut_avoids_one_frame_act_fragments_at_either_edge(self) -> None:
        outer = [(0.0, 0.0), (30.0, 0.0), (30.0, 10.0), (0.0, 10.0)]
        scene = bake_from_polygons("main", outer, elevation_z=0.0).to_nav_scene()
        caps = MotionBackendCapabilities(overlap_duration_s=2.0)
        dt = 1.0 / caps.output_fps
        times = np.arange(511) * dt
        positions = np.column_stack([2.0 + times, np.full(len(times), 5.0), np.zeros(len(times))])
        config = CompilerConfig(
            min_stationary_seam_duration_s=None,
            min_window_edge_act_duration_s=2 * dt,
        )
        self.assertEqual(CompilerConfig.from_dict(config.to_dict()), config)

        for transition_frame in (241, 299):
            with self.subTest(transition_frame=transition_frame):
                transition = float(times[transition_frame])
                spans = (
                    BehaviorSpan(0.0, transition, "move", "jog", "jog_forward"),
                    BehaviorSpan(transition, float(times[-1]), "move", "walk", "walk_forward"),
                )
                _, trace = _make_trace_from_positions(
                    scene, {"a1": positions}, {"a1": spans}, dt_s=dt
                )
                baseline = compile_crowd_episode(scene, trace, capabilities=caps)
                episode = compile_crowd_episode(scene, trace, capabilities=caps, config=config)
                track = episode.avatars["a1"]
                self.assertEqual(track.acts, baseline.avatars["a1"].acts)
                self.assertEqual(baseline.avatars["a1"].windows[0].end_frame, 300)
                before, after = track.windows
                self.assertEqual(before.end_frame, 299)
                self.assertEqual(before.end_frame - after.start_frame, 60)
                for window in track.windows:
                    for act in window.acts:
                        self.assertGreaterEqual(round(act.duration_s * caps.output_fps), 2)

    def test_compile_crowd_episode_end_to_end_determinism_and_json_roundtrip(self) -> None:
        scene = _build_plaza_and_bottleneck_scene()
        avatars = [
            AvatarSpec(
                avatar_id="visitor-a",
                start_xyz=(2.5, 4.0, 0.0),
                profile=AvatarProfile(role="visitor"),
                mind=GoalQueueMind([GoToPlace("east_landmark", dwell_s=3.0)]),
            ),
            AvatarSpec(
                avatar_id="visitor-b",
                start_xyz=(12.0, 5.5, 0.0),
                profile=AvatarProfile(role="staff"),
                mind=GoalQueueMind([GoToPlace("west_plaza", dwell_s=2.5)]),
            ),
        ]
        sim = Simulation(
            scene,
            avatars,
            seed=17,
            config=SimConfig(dt_s=1.0 / 30.0, steering="powerlaw"),
        )
        trace = sim.run(duration_s=14.0)
        caps = MotionBackendCapabilities(
            backend_name="test-service",
            max_window_duration_s=8.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
        )
        profiles = {spec.avatar_id: spec.profile for spec in avatars}
        ep1 = compile_crowd_episode(scene, trace, capabilities=caps, avatar_profiles=profiles)
        ep2 = compile_crowd_episode(scene, trace, capabilities=caps, avatar_profiles=profiles)

        self.assertEqual(ep1.fingerprint, ep2.fingerprint)
        self.assertEqual(ep1.scene_fingerprint, scene.fingerprint)
        self.assertEqual(ep1.trace_fingerprint, trace.audit.fingerprint)
        self.assertEqual(ep1.audit.new_wall_breaches, 0)
        self.assertGreaterEqual(
            ep1.audit.compiled_min_wall_clearance_m,
            ep1.audit.raw_min_wall_clearance_m - ep1.config.clearance_tolerance_m,
        )
        self.assertLessEqual(ep1.audit.compiled_act_count, ep1.audit.raw_span_count)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = save_crowd_episode(ep1, Path(tmp) / "episode.json")
            reloaded = load_crowd_episode(out_path)
            self.assertEqual(ep1.fingerprint, reloaded.fingerprint)
            self.assertEqual(ep1.avatar_ids, reloaded.avatar_ids)
            self.assertEqual(ep1.audit.window_count, reloaded.audit.window_count)
            self.assertEqual(ep1.audit.fairing_rollbacks, reloaded.audit.fairing_rollbacks)
            for aid in ep1.avatar_ids:
                np.testing.assert_allclose(
                    ep1.avatars[aid].positions_xyz, reloaded.avatars[aid].positions_xyz, atol=1e-9
                )
                self.assertEqual(len(ep1.avatars[aid].acts), len(reloaded.avatars[aid].acts))
                self.assertEqual(
                    len(ep1.avatars[aid].constraints), len(reloaded.avatars[aid].constraints)
                )
                self.assertEqual(len(ep1.avatars[aid].windows), len(reloaded.avatars[aid].windows))

            # Tampering any numeric field MUST raise ValueError under verify_fingerprint=True
            raw = json.loads(out_path.read_text(encoding="utf-8"))
            raw["avatars"]["visitor-a"]["positions_xyz"][0][0] += 0.25
            tampered = Path(tmp) / "episode_tampered.json"
            tampered.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                load_crowd_episode(tampered)
            loaded_tampered = load_crowd_episode(tampered, verify_fingerprint=False)
            self.assertNotEqual(loaded_tampered.fingerprint, ep1.fingerprint)

    def test_compiler_config_split_windows_on_pace_change_validation_and_fingerprint_parity(
        self,
    ) -> None:
        default_cfg = CompilerConfig()
        false_cfg = CompilerConfig(split_windows_on_pace_change=False)
        true_cfg = CompilerConfig(split_windows_on_pace_change=True)

        self.assertFalse(default_cfg.split_windows_on_pace_change)
        self.assertNotIn("split_windows_on_pace_change", default_cfg.to_dict())
        self.assertEqual(default_cfg.to_dict(), false_cfg.to_dict())
        self.assertIs(true_cfg.to_dict()["split_windows_on_pace_change"], True)

        self.assertEqual(CompilerConfig.from_dict(default_cfg.to_dict()), default_cfg)
        self.assertEqual(
            CompilerConfig.from_dict({**default_cfg.to_dict(), "split_windows_on_pace_change": False}),
            default_cfg,
        )
        self.assertEqual(CompilerConfig.from_dict(true_cfg.to_dict()), true_cfg)

        for bad in (1, 0, "true", None):
            with self.assertRaisesRegex(ValueError, "split_windows_on_pace_change"):
                CompilerConfig(split_windows_on_pace_change=bad)  # type: ignore[arg-type]
            with self.assertRaisesRegex(ValueError, "split_windows_on_pace_change"):
                CompilerConfig.from_dict({"split_windows_on_pace_change": bad})

        outer = [(0.0, 0.0), (30.0, 0.0), (30.0, 10.0), (0.0, 10.0)]
        scene = bake_from_polygons("corridor", outer, elevation_z=0.0).to_nav_scene()
        dt = 0.1
        n = 121
        ts = np.arange(n, dtype=np.float64) * dt
        xs = np.where(ts < 5.0, 2.0 + 0.7 * ts, 5.5 + 1.8 * (ts - 5.0))
        pos = np.column_stack([xs, np.full(n, 5.0), np.zeros(n)])
        spans = (
            BehaviorSpan(0.0, 5.0, "move", "stroll", "move_pace_slow"),
            BehaviorSpan(5.0, 12.0, "move", "jog", "move_pace_fast"),
        )
        _, trace = _make_trace_from_positions(
            scene, {"a1": pos}, {"a1": spans}, dt_s=dt, surface_id="corridor"
        )
        caps = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            min_window_duration_s=2.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
        )

        ep_default = compile_crowd_episode(scene, trace, capabilities=caps)
        ep_explicit_false = compile_crowd_episode(
            scene, trace, capabilities=caps, config=false_cfg
        )
        ep_enabled = compile_crowd_episode(scene, trace, capabilities=caps, config=true_cfg)

        self.assertEqual(ep_default.fingerprint, ep_explicit_false.fingerprint)
        self.assertNotEqual(ep_default.fingerprint, ep_enabled.fingerprint)
        self.assertNotIn("split_windows_on_pace_change", crowd_episode_to_payload(ep_default)["config"])
        self.assertIs(
            crowd_episode_to_payload(ep_enabled)["config"]["split_windows_on_pace_change"], True
        )

        with tempfile.TemporaryDirectory() as tmp:
            legacy_path = save_crowd_episode(ep_default, Path(tmp) / "legacy.json")
            legacy_raw = json.loads(legacy_path.read_text(encoding="utf-8"))
            self.assertNotIn("split_windows_on_pace_change", legacy_raw["config"])
            reloaded_legacy = load_crowd_episode(legacy_path, verify_fingerprint=True)
            self.assertFalse(reloaded_legacy.config.split_windows_on_pace_change)
            self.assertEqual(reloaded_legacy.fingerprint, ep_default.fingerprint)

            enabled_path = save_crowd_episode(ep_enabled, Path(tmp) / "enabled.json")
            enabled_raw = json.loads(enabled_path.read_text(encoding="utf-8"))
            self.assertIs(enabled_raw["config"]["split_windows_on_pace_change"], True)
            reloaded_enabled = load_crowd_episode(enabled_path, verify_fingerprint=True)
            self.assertTrue(reloaded_enabled.config.split_windows_on_pace_change)
            self.assertEqual(reloaded_enabled.fingerprint, ep_enabled.fingerprint)

    def test_windowing_pace_change_splitting_default_parity_and_multi_regime_cuts(self) -> None:
        outer = [(0.0, 0.0), (40.0, 0.0), (40.0, 10.0), (0.0, 10.0)]
        scene = bake_from_polygons("corridor", outer, elevation_z=0.0).to_nav_scene()
        dt = 0.1
        n = 161
        ts = np.arange(n, dtype=np.float64) * dt
        xs = np.empty(n, dtype=np.float64)
        for i, t in enumerate(ts):
            if t < 4.0:
                xs[i] = 2.0 + 0.7 * t
            elif t < 8.0:
                xs[i] = 4.8 + 1.1 * (t - 4.0)
            elif t < 12.0:
                xs[i] = 9.2 + 1.5 * (t - 8.0)
            else:
                xs[i] = 15.2 + 1.9 * (t - 12.0)
        pos = np.column_stack([xs, np.full(n, 5.0), np.zeros(n)])
        multi_spans = (
            BehaviorSpan(0.0, 4.0, "move", "stroll", "move_pace_slow"),
            BehaviorSpan(4.0, 8.0, "move", "walk", "move_pace_ordinary"),
            BehaviorSpan(8.0, 12.0, "move", "brisk_walk", "move_pace_brisk"),
            BehaviorSpan(12.0, 16.0, "move", "jog", "move_pace_fast"),
        )
        single_span = (BehaviorSpan(0.0, 16.0, "move", "walk", "move_pace_ordinary"),)
        _, trace_multi = _make_trace_from_positions(
            scene, {"a1": pos}, {"a1": multi_spans}, dt_s=dt, surface_id="corridor"
        )
        _, trace_single = _make_trace_from_positions(
            scene, {"a1": pos}, {"a1": single_span}, dt_s=dt, surface_id="corridor"
        )
        caps = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            min_window_duration_s=2.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
        )

        # Default config preserves exact existing window boundaries (identical to single-span trace).
        ep_default = compile_crowd_episode(scene, trace_multi, capabilities=caps)
        ep_baseline = compile_crowd_episode(scene, trace_single, capabilities=caps)
        wins_default = ep_default.avatars["a1"].windows
        wins_baseline = ep_baseline.avatars["a1"].windows
        self.assertEqual(
            [(w.start_frame, w.end_frame) for w in wins_default],
            [(w.start_frame, w.end_frame) for w in wins_baseline],
        )
        self.assertEqual(len(wins_default), 2)

        # Opt-in pace splitting places overlap_walk seams at 4.0, 8.0, and 12.0 s.
        ep_split = compile_crowd_episode(
            scene,
            trace_multi,
            capabilities=caps,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        wins_split = ep_split.avatars["a1"].windows
        self.assertEqual(len(wins_split), 4)
        self.assertEqual(ep_split.audit.overlap_seam_count, 3)
        self.assertEqual(ep_split.audit.stationary_seam_count, 0)
        expected_ranges = [(0.0, 4.0), (3.5, 8.0), (7.5, 12.0), (11.5, 16.0)]
        for idx, (win, (exp_t0, exp_t1)) in enumerate(
            zip(wins_split, expected_ranges, strict=True)
        ):
            self.assertAlmostEqual(win.t_start_s, exp_t0, places=6)
            self.assertAlmostEqual(win.t_end_s, exp_t1, places=6)
            self.assertGreaterEqual(win.duration_s, 2.0 - 1e-6)
            self.assertLessEqual(win.duration_s, 10.0 + 1e-6)
            self.assertEqual(win.constraints[0].frame_index, 0)
            self.assertEqual(win.constraints[-1].frame_index, win.num_frames - 1)
            if idx < len(wins_split) - 1:
                assert win.exit_seam is not None
                self.assertEqual(win.exit_seam.kind, "overlap_walk")
                self.assertAlmostEqual(win.exit_seam.time_s, exp_t1, places=6)
                self.assertAlmostEqual(win.exit_seam.overlap_s, 0.5, places=6)
                self.assertFalse(win.exit_seam.requires_pose_continuation)
                self.assertEqual(wins_split[idx + 1].entry_seam, win.exit_seam)

        # Episode shorter than max_window_duration_s still splits at eligible pace transitions when enabled.
        n_short = 91
        ts_short = np.arange(n_short, dtype=np.float64) * dt
        xs_short = np.where(ts_short < 4.5, 2.0 + 0.7 * ts_short, 5.15 + 1.8 * (ts_short - 4.5))
        pos_short = np.column_stack([xs_short, np.full(n_short, 5.0), np.zeros(n_short)])
        spans_short = (
            BehaviorSpan(0.0, 4.5, "move", "stroll", "move_pace_slow"),
            BehaviorSpan(4.5, 9.0, "move", "jog", "move_pace_fast"),
        )
        _, trace_short = _make_trace_from_positions(
            scene, {"a1": pos_short}, {"a1": spans_short}, dt_s=dt, surface_id="corridor"
        )
        ep_short_default = compile_crowd_episode(scene, trace_short, capabilities=caps)
        self.assertEqual(len(ep_short_default.avatars["a1"].windows), 1)

        ep_short_split = compile_crowd_episode(
            scene,
            trace_short,
            capabilities=caps,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        wins_short = ep_short_split.avatars["a1"].windows
        self.assertEqual(len(wins_short), 2)
        self.assertAlmostEqual(wins_short[0].t_start_s, 0.0, places=6)
        self.assertAlmostEqual(wins_short[0].t_end_s, 4.5, places=6)
        self.assertAlmostEqual(wins_short[1].t_start_s, 4.0, places=6)
        self.assertAlmostEqual(wins_short[1].t_end_s, 9.0, places=6)
        assert wins_short[0].exit_seam is not None
        self.assertEqual(wins_short[0].exit_seam.kind, "overlap_walk")
        self.assertAlmostEqual(wins_short[0].exit_seam.overlap_s, 0.5, places=6)

        # seed_keyframe continuation sets requires_pose_continuation=True and respects zero overlap.
        caps_seed = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            min_window_duration_s=2.0,
            continuation_mode="seed_keyframe",
            overlap_duration_s=0.0,
        )
        ep_seed = compile_crowd_episode(
            scene,
            trace_short,
            capabilities=caps_seed,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        wins_seed = ep_seed.avatars["a1"].windows
        self.assertEqual(len(wins_seed), 2)
        assert wins_seed[0].exit_seam is not None
        self.assertEqual(wins_seed[0].exit_seam.kind, "overlap_walk")
        self.assertTrue(wins_seed[0].exit_seam.requires_pose_continuation)
        self.assertAlmostEqual(wins_seed[0].exit_seam.overlap_s, 0.0, places=6)
        self.assertEqual([a.gait for a in wins_seed[0].acts], ["stroll"])
        self.assertEqual([a.gait for a in wins_seed[1].acts], ["jog"])

    def test_windowing_pace_change_splits_same_gait_distinct_move_pace_tags(self) -> None:
        outer = [(0.0, 0.0), (35.0, 0.0), (35.0, 10.0), (0.0, 10.0)]
        scene = bake_from_polygons("corridor", outer, elevation_z=0.0).to_nav_scene()
        dt = 0.1
        n = 151
        ts = np.arange(n, dtype=np.float64) * dt
        pos = np.column_stack([2.0 + 1.1 * ts, np.full(n, 5.0), np.zeros(n)])
        spans = (
            BehaviorSpan(0.0, 5.0, "move", "walk", "move_pace_easy_walk"),
            BehaviorSpan(5.0, 10.0, "move", "walk", "move_pace_steady_walk"),
            BehaviorSpan(10.0, 15.0, "move", "walk", "move_pace_power_walk"),
        )
        _, trace = _make_trace_from_positions(
            scene, {"a1": pos}, {"a1": spans}, dt_s=dt, surface_id="corridor"
        )
        caps = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            min_window_duration_s=2.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
        )
        ep = compile_crowd_episode(
            scene,
            trace,
            capabilities=caps,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        av = ep.avatars["a1"]
        self.assertEqual(
            [a.action_tag for a in av.acts],
            ["move_pace_easy_walk", "move_pace_steady_walk", "move_pace_power_walk"],
        )
        self.assertTrue(all(a.gait == "walk" for a in av.acts))
        self.assertEqual(len(av.windows), 3)
        self.assertEqual(
            [(round(w.t_start_s, 3), round(w.t_end_s, 3)) for w in av.windows],
            [(0.0, 5.0), (4.5, 10.0), (9.5, 15.0)],
        )
        for win in av.windows[:-1]:
            assert win.exit_seam is not None
            self.assertEqual(win.exit_seam.kind, "overlap_walk")
            self.assertAlmostEqual(win.exit_seam.overlap_s, 0.5, places=6)

    def test_windowing_pace_change_precedence_over_hold_portal_exclusion_and_bounds(self) -> None:
        outer = [(0.0, 0.0), (35.0, 0.0), (35.0, 10.0), (0.0, 10.0)]
        scene = bake_from_polygons("corridor", outer, elevation_z=0.0).to_nav_scene()
        dt = 0.1

        # Case A: Moving pace transition at 4.0 s precedes a later stationary hold at [8.0, 11.0].
        n_a = 181
        ts_a = np.arange(n_a, dtype=np.float64) * dt
        xs_a = np.empty(n_a, dtype=np.float64)
        for i, t in enumerate(ts_a):
            if t < 4.0:
                xs_a[i] = 2.0 + 0.7 * t
            elif t < 8.0:
                xs_a[i] = 4.8 + 1.8 * (t - 4.0)
            elif t <= 11.0:
                xs_a[i] = 12.0
            else:
                xs_a[i] = 12.0 + 1.1 * (t - 11.0)
        pos_a = np.column_stack([xs_a, np.full(n_a, 5.0), np.zeros(n_a)])
        spans_a = (
            BehaviorSpan(0.0, 4.0, "move", "stroll", "move_pace_slow"),
            BehaviorSpan(4.0, 8.0, "move", "jog", "move_pace_fast"),
            BehaviorSpan(
                8.0,
                11.0,
                "interact",
                "stand",
                "pause_interact",
                gaze_target_xyz=(12.0, 8.0, 1.5),
            ),
            BehaviorSpan(11.0, 18.0, "move", "walk", "move_pace_ordinary"),
        )
        _, trace_a = _make_trace_from_positions(
            scene, {"a1": pos_a}, {"a1": spans_a}, dt_s=dt, surface_id="corridor"
        )
        caps = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            min_window_duration_s=2.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
        )

        ep_a_default = compile_crowd_episode(scene, trace_a, capabilities=caps)
        wins_a_default = ep_a_default.avatars["a1"].windows
        self.assertEqual(len(wins_a_default), 2)
        assert wins_a_default[0].exit_seam is not None
        self.assertEqual(wins_a_default[0].exit_seam.kind, "stationary_hold")
        self.assertGreaterEqual(wins_a_default[0].exit_seam.time_s, 8.0)

        ep_a_split = compile_crowd_episode(
            scene,
            trace_a,
            capabilities=caps,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        wins_a_split = ep_a_split.avatars["a1"].windows
        self.assertEqual(len(wins_a_split), 3)
        assert wins_a_split[0].exit_seam is not None
        assert wins_a_split[1].exit_seam is not None
        self.assertEqual(wins_a_split[0].exit_seam.kind, "overlap_walk")
        self.assertAlmostEqual(wins_a_split[0].exit_seam.time_s, 4.0, places=6)
        self.assertAlmostEqual(wins_a_split[0].exit_seam.overlap_s, 0.5, places=6)
        self.assertEqual(wins_a_split[1].exit_seam.kind, "stationary_hold")
        self.assertGreaterEqual(wins_a_split[1].exit_seam.time_s, 8.0)
        self.assertLessEqual(wins_a_split[1].exit_seam.time_s, 11.0)
        for win in wins_a_split:
            self.assertGreaterEqual(win.duration_s, 2.0 - 1e-6)
            self.assertLessEqual(win.duration_s, 10.0 + 1e-6)

        # Case B: Active portals never receive pace-change seams, nor trigger spurious exit cuts.
        n_b = 101
        ts_b = np.arange(n_b, dtype=np.float64) * dt
        pos_b = np.column_stack([2.0 + 1.1 * ts_b, np.full(n_b, 5.0), np.zeros(n_b)])
        portal_ids_b = tuple("stair_0" if 35 <= i < 50 else None for i in range(n_b))
        spans_b = (BehaviorSpan(0.0, 10.0, "move", "walk", "move_pace_ordinary"),)
        _, trace_b = _make_trace_from_positions(
            scene,
            {"a1": pos_b},
            {"a1": spans_b},
            dt_s=dt,
            surface_id="corridor",
            portal_ids_by_id={"a1": portal_ids_b},
        )
        ep_b = compile_crowd_episode(
            scene,
            trace_b,
            capabilities=caps,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        self.assertEqual(len(ep_b.avatars["a1"].windows), 1)

        n_b2 = 141
        ts_b2 = np.arange(n_b2, dtype=np.float64) * dt
        pos_b2 = np.column_stack([2.0 + 1.1 * ts_b2, np.full(n_b2, 5.0), np.zeros(n_b2)])
        portal_ids_b2 = tuple("stair_0" if 45 <= i <= 55 else None for i in range(n_b2))
        spans_b2 = (
            BehaviorSpan(0.0, 5.0, "move", "stroll", "move_pace_slow"),
            BehaviorSpan(5.0, 14.0, "move", "jog", "move_pace_fast"),
        )
        _, trace_b2 = _make_trace_from_positions(
            scene,
            {"a1": pos_b2},
            {"a1": spans_b2},
            dt_s=dt,
            surface_id="corridor",
            portal_ids_by_id={"a1": portal_ids_b2},
        )
        ep_b2 = compile_crowd_episode(
            scene,
            trace_b2,
            capabilities=caps,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        for win in ep_b2.avatars["a1"].windows:
            self.assertGreaterEqual(win.duration_s, 2.0 - 1e-6)
            self.assertLessEqual(win.duration_s, 10.0 + 1e-6)
            if win.exit_seam is not None:
                self.assertIsNone(portal_ids_b2[win.end_frame])
                self.assertFalse(4.5 <= win.exit_seam.time_s <= 5.6)

        # Case C: Transitions violating min_window_duration_s or remaining-tail guard are skipped.
        n_c = 109
        ts_c = np.arange(n_c, dtype=np.float64) * dt
        pos_c = np.column_stack([2.0 + 1.1 * ts_c, np.full(n_c, 5.0), np.zeros(n_c)])
        spans_c = (
            BehaviorSpan(0.0, 2.0, "move", "stroll", "move_pace_slow"),
            BehaviorSpan(2.0, 9.0, "move", "walk", "move_pace_ordinary"),
            BehaviorSpan(9.0, 10.8, "move", "jog", "move_pace_fast"),
        )
        _, trace_c = _make_trace_from_positions(
            scene, {"a1": pos_c}, {"a1": spans_c}, dt_s=dt, surface_id="corridor"
        )
        caps_c = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            min_window_duration_s=2.5,
            min_act_duration_s=1.5,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
        )
        ep_c = compile_crowd_episode(
            scene,
            trace_c,
            capabilities=caps_c,
            config=CompilerConfig(split_windows_on_pace_change=True),
        )
        av_c = ep_c.avatars["a1"]
        self.assertEqual(len(av_c.acts), 3)
        self.assertEqual(len(av_c.windows), 2)
        for win in av_c.windows:
            self.assertGreaterEqual(win.duration_s, 2.5 - 1e-6)
            self.assertLessEqual(win.duration_s, 10.0 + 1e-6)
        assert av_c.windows[0].exit_seam is not None
        self.assertNotAlmostEqual(av_c.windows[0].exit_seam.time_s, 2.0, places=3)
        self.assertNotAlmostEqual(av_c.windows[0].exit_seam.time_s, 9.0, places=3)

        # Case D: Overlap rounding onto min_window_duration_s (or unbounded max_window_duration_s
        # with overlap >= min_window_duration_s) never re-cuts the same pace-transition frame.
        n_d = 101
        ts_d = np.arange(n_d, dtype=np.float64) * dt
        xs_d = np.where(ts_d < 4.0, 2.0 + 0.7 * ts_d, 4.8 + 1.8 * (ts_d - 4.0))
        pos_d = np.column_stack([xs_d, np.full(n_d, 5.0), np.zeros(n_d)])
        spans_d = (
            BehaviorSpan(0.0, 4.0, "move", "stroll", "move_pace_slow"),
            BehaviorSpan(4.0, 10.0, "move", "jog", "move_pace_fast"),
        )
        _, trace_d = _make_trace_from_positions(
            scene, {"a1": pos_d}, {"a1": spans_d}, dt_s=dt, surface_id="corridor"
        )
        for caps_d in (
            MotionBackendCapabilities(
                max_window_duration_s=10.0,
                min_window_duration_s=2.0,
                continuation_mode="overlap_blend",
                overlap_duration_s=1.99,
            ),
            MotionBackendCapabilities(
                max_window_duration_s=10.0,
                min_window_duration_s=2.0,
                continuation_mode="overlap_blend",
                overlap_duration_s=2.0,
            ),
            MotionBackendCapabilities(
                max_window_duration_s=None,
                min_window_duration_s=2.0,
                continuation_mode="overlap_blend",
                overlap_duration_s=2.0,
            ),
        ):
            ep_d = compile_crowd_episode(
                scene,
                trace_d,
                capabilities=caps_d,
                config=CompilerConfig(split_windows_on_pace_change=True),
            )
            wins_d = ep_d.avatars["a1"].windows
            self.assertEqual(len(wins_d), 2)
            self.assertEqual((wins_d[0].start_frame, wins_d[0].end_frame), (0, 40))
            self.assertEqual((wins_d[1].start_frame, wins_d[1].end_frame), (20, 100))
            assert wins_d[0].exit_seam is not None
            self.assertEqual(wins_d[0].exit_seam.kind, "overlap_walk")
            self.assertAlmostEqual(wins_d[0].exit_seam.time_s, 4.0, places=6)
            self.assertIsNone(wins_d[1].exit_seam)


if __name__ == "__main__":
    unittest.main()
