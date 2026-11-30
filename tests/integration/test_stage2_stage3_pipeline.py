"""End-to-end integration tests: Stage 1 -> Stage 2 -> Stage 3 across preview & 77-joint adapters."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

import gen_crowds as gc


def _build_multilevel_bottleneck_queue_scene() -> gc.NavScene:
    # Ground hall: west room [0,7]x[0,8], single-lane 1.20 m doorway [7,8]x[3.4,4.6], east room [8,16]x[0,8].
    ring = [
        (0.0, 0.0),
        (7.0, 0.0),
        (7.0, 3.4),
        (8.0, 3.4),
        (8.0, 0.0),
        (16.0, 0.0),
        (16.0, 8.0),
        (8.0, 8.0),
        (8.0, 4.6),
        (7.0, 4.6),
        (7.0, 8.0),
        (0.0, 8.0),
    ]
    batch = gc.bake_from_polygons(
        "main_hall",
        ring,
        detect_bottlenecks_max_width_m=1.60,
        bottleneck_planning_radius_m=0.35,
    )
    builder = gc.NavSceneBuilder()
    for surf in batch.surfaces:
        builder.add_convex_surface(surf.surface_id, surf.vertices_xyz, surf.polygons)
    for bn in batch.bottlenecks:
        builder.add_bottleneck(
            bn.bottleneck_id,
            surface_id=bn.surface_id,
            cross_section_xyz=bn.cross_section_xyz,
            width_m=bn.width_m,
            kind=bn.kind,
            lane_capacity=bn.lane_capacity,
            staging_points_xyz=bn.staging_points_xyz,
            allowed=bn.allowed,
        )
    builder.add_box_surface("mezzanine", 11.5, 1.0, 16.0, 7.0, z=1.20)
    builder.add_portal(
        "mezzanine_ramp",
        from_surface="main_hall",
        to_surface="mezzanine",
        from_point_xyz=(10.2, 4.0, 0.0),
        to_point_xyz=(12.0, 4.0, 1.20),
        kind="ramp",
        width_m=1.4,
        bidirectional=True,
        allowed=True,
        allowed_roles=("performer",),
    )
    builder.add_place(
        "espresso_bar",
        (3.5, 5.5, 0.0),
        radius_m=0.55,
        surface_id="main_hall",
        capacity=1,
        gaze_target_xyz=(1.5, 5.5, 1.6),
        queue_anchor_xyz=(4.5, 5.5, 0.0),
        queue_direction_xy=(1.0, 0.0),
        dwell_range_s=(2.5, 3.5),
        action_tags=("order_drink",),
    )
    builder.add_place(
        "gallery_wall",
        (13.8, 2.2, 0.0),
        radius_m=0.65,
        surface_id="main_hall",
        capacity=2,
        gaze_target_xyz=(15.5, 2.2, 1.6),
        dwell_range_s=(2.5, 3.5),
        action_tags=("inspect_art",),
    )
    builder.add_place(
        "mezzanine_deck",
        (14.0, 4.0, 1.20),
        radius_m=0.65,
        surface_id="mezzanine",
        capacity=1,
        gaze_target_xyz=(15.5, 4.0, 2.7),
        dwell_range_s=(2.5, 3.5),
        action_tags=("soundcheck",),
    )
    return builder.build()


def _run_stage1_fixture() -> tuple[gc.NavScene, list[gc.AvatarSpec], gc.SimulationTrace]:
    scene = _build_multilevel_bottleneck_queue_scene()
    avatars = [
        gc.AvatarSpec(
            avatar_id="performer-01",
            start_xyz=(5.2, 4.0, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.20, role="performer"),
            mind=gc.GoalQueueMind(
                [
                    gc.GoToPlace("mezzanine_deck", dwell_s=3.5),
                    gc.GoToPlace("espresso_bar", dwell_s=2.0),
                ]
            ),
        ),
        gc.AvatarSpec(
            avatar_id="queue-a",
            start_xyz=(3.5, 4.2, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.05, role="visitor"),
            mind=gc.GoalQueueMind(
                [
                    gc.GoToPlace("espresso_bar", dwell_s=4.0),
                    gc.GoToPlace("gallery_wall", dwell_s=2.5),
                ]
            ),
        ),
        gc.AvatarSpec(
            avatar_id="queue-b",
            start_xyz=(4.8, 6.2, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.10, role="visitor"),
            mind=gc.GoalQueueMind(
                [
                    gc.GoToPlace("espresso_bar", dwell_s=3.0),
                    gc.GoToPlace("gallery_wall", dwell_s=2.0),
                ]
            ),
        ),
        gc.AvatarSpec(
            avatar_id="roam-leader",
            start_xyz=(10.8, 4.0, 0.0),
            profile=gc.AvatarProfile(
                preferred_speed_mps=1.15,
                role="visitor",
                persona=gc.Persona(pace_scale=1.0, dwell_scale=1.0, patience_s=5.0),
            ),
            mind=gc.UtilityRoamMind(
                candidate_places=("espresso_bar", "gallery_wall"),
                dwell_range_s=(2.5, 3.5),
            ),
        ),
        gc.AvatarSpec(
            avatar_id="roam-comp",
            start_xyz=(11.6, 4.8, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.15, role="visitor"),
            mind=gc.CompanionMind(leader_id="roam-leader", side_offset_m=0.80, follow_distance_m=0.90),
        ),
    ]
    sim = gc.Simulation(
        scene,
        avatars,
        seed=2026,
        config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=5.0, steering="powerlaw"),
        portal_arbiter=gc.DeterministicPortalArbiter(scene),
    )
    trace = sim.run(duration_s=18.0)
    return scene, avatars, trace


class _MockExternal77JointAdapter:
    """Mock 3-worker external neural service adapter returning 77-joint Z-up SkeletonTracks."""

    NUM_JOINTS = 77
    JOINT_NAMES = tuple(f"RigJoint_{i:02d}" for i in range(NUM_JOINTS))
    PARENT_INDICES = tuple(-1 if i == 0 else (i - 1) // 2 for i in range(NUM_JOINTS))
    SEMANTICS = gc.SkeletonSemantics(
        hips=0,
        head=6,
        left_foot=21,
        right_foot=22,
        left_hand=45,
        right_hand=65,
        torso_radius_m=0.23,
        body_capsules=((0, 3, 0.22), (3, 6, 0.15), (0, 21, 0.10), (0, 22, 0.10)),
    )

    def __init__(
        self,
        *,
        continuation_mode: gc.ContinuationMode,
        max_window_duration_s: float = 8.0,
        overlap_duration_s: float = 0.5,
        max_concurrency: int = 3,
        delay_s: float = 0.0,
    ) -> None:
        self._caps = gc.MotionBackendCapabilities(
            backend_name=f"mock-77j-{continuation_mode}",
            max_window_duration_s=max_window_duration_s,
            min_window_duration_s=2.0,
            min_act_duration_s=1.5,
            output_fps=30.0,
            supported_constraints=(
                "root_2d_waypoints",
                "root_heading",
                "fullbody_keyframe",
                "structured_acts",
            ),
            continuation_mode=continuation_mode,
            overlap_duration_s=overlap_duration_s,
            expected_drift_margin_m=0.12,
            max_accel_mps2=1.2,
            max_decel_mps2=1.6,
            max_yaw_rate_rad_s=2.2,
            max_speed_mps=2.4,
            max_concurrency=max_concurrency,
            skeleton_profile="external-77j",
            supports_batch=False,
        )
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.calls: list[gc.MotionWindowRequest] = []
        self.active = 0
        self.peak_active = 0

    def capabilities(self) -> gc.MotionBackendCapabilities:
        return self._caps

    def generate_window(self, request: gc.MotionWindowRequest) -> gc.SkeletonTrack:
        with self._lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            self.calls.append(request)
        try:
            if self._delay_s > 0.0:
                time.sleep(self._delay_s * (1.0 + 0.25 * (request.seed % 4)))
            n = request.num_frames
            ts = request.timestamps_s
            roots = request.root_positions_xyz.copy()
            hdgs = request.root_headings_rad.copy()
            spds = request.root_speeds_mps
            rng = np.random.default_rng(int(request.seed))

            # Deterministic micro-variation attenuated under tightness_override="strict".
            jitter_amp = 0.015 if request.tightness_override == "strict" else 0.04
            u = np.linspace(0.0, 1.0, n, dtype=np.float64)
            env = np.sin(math.pi * u) ** 2
            offset = float(rng.uniform(-1.0, 1.0)) * jitter_amp * env
            roots[:, 0] += -np.sin(hdgs) * offset
            roots[:, 1] += np.cos(hdgs) * offset

            joints = np.empty((n, self.NUM_JOINTS, 3), dtype=np.float64)
            local_rot = np.zeros((n, self.NUM_JOINTS, 3), dtype=np.float64)
            rest_off = np.zeros((self.NUM_JOINTS, 3), dtype=np.float64)
            for j in range(self.NUM_JOINTS):
                z_off = 0.05 if j in (21, 22) else (0.94 if j == 0 else (1.66 if j == 6 else 0.02 * (j % 50) + 0.4))
                rest_off[j] = (0.0, 0.0, z_off)

            init_phase = 0.0
            if request.initial_pose is not None:
                init_phase = float(request.initial_pose.backend_state.get("phase", 0.0))

            phase = init_phase
            for t in range(n):
                if t > 0:
                    phase += 2.0 * math.pi * float(spds[t]) * float(ts[t] - ts[t - 1]) / 1.1
                rx, ry, rz = float(roots[t, 0]), float(roots[t, 1]), float(roots[t, 2])
                c, s = math.cos(float(hdgs[t])), math.sin(float(hdgs[t]))
                joints[t, :, 0] = rx
                joints[t, :, 1] = ry
                joints[t, :, 2] = rz + rest_off[:, 2]
                # Animate feet along root forward axis
                amp = min(1.0, float(spds[t]) / 1.0)
                swing = 0.25 * amp * math.sin(phase)
                joints[t, 21, 0] = rx + swing * c - 0.10 * s
                joints[t, 21, 1] = ry + swing * s + 0.10 * c
                joints[t, 22, 0] = rx - swing * c + 0.10 * s
                joints[t, 22, 1] = ry - swing * s - 0.10 * c
                local_rot[t, 0, 2] = float(hdgs[t])
                local_rot[t, 21, 1] = 0.4 * amp * math.sin(phase)
                local_rot[t, 22, 1] = -0.4 * amp * math.sin(phase)

            return gc.SkeletonTrack(
                avatar_id=request.avatar_id,
                fps=request.output_fps,
                timestamps_s=ts,
                joint_names=self.JOINT_NAMES,
                parent_indices=self.PARENT_INDICES,
                semantics=self.SEMANTICS,
                joint_world_positions_xyz=joints,
                root_positions_xyz=roots,
                root_headings_rad=hdgs,
                local_joint_rotations=local_rot,
                rotation_format="axis_angle",
                rest_offsets_xyz=rest_off,
                artifact_refs={
                    f"job_w{request.window_index}_r{request.retake_index}": f"remote://{request.avatar_id}/w{request.window_index}/r{request.retake_index}.npz"
                },
                backend_metadata={
                    "worker_pool": "mock-3gpu",
                    "tail_backend_state": {"phase": float(phase)},
                },
            )
        finally:
            with self._lock:
                self.active -= 1


class Stage2Stage3PipelineIntegrationTests(unittest.TestCase):
    def test_end_to_end_stage1_stage2_stage3_with_kinematic_preview(self) -> None:
        scene, avatars, trace = _run_stage1_fixture()
        profiles = {a.avatar_id: a.profile for a in avatars}

        # Confirm Stage 1 fixture genuinely exercised multi-level portal, bottleneck yield, and queue.
        perf_av = trace.avatars["performer-01"]
        self.assertIn("mezzanine_ramp", perf_av.active_portal_ids)
        self.assertGreater(float(np.max(perf_av.positions_xyz[:, 2])), 1.15)
        all_modes = {s.mode for av in trace.avatars.values() for s in av.behavior_spans}
        self.assertIn("queue", all_modes)
        self.assertIn("yield", all_modes)

        gen = gc.KinematicPreviewGenerator(
            max_window_duration_s=8.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
            max_concurrency=2,
            synthetic_drift_m=0.05,
        )
        episode = gc.compile_crowd_episode(
            scene,
            trace,
            capabilities=gen.capabilities(),
            avatar_profiles=profiles,
        )
        self.assertEqual(episode.audit.new_wall_breaches, 0)
        self.assertGreaterEqual(
            episode.audit.compiled_min_wall_clearance_m,
            episode.audit.raw_min_wall_clearance_m - episode.config.clearance_tolerance_m,
        )
        # Protected portal & queue acts MUST survive hindsight coalescing.
        self.assertTrue(
            any(a.portal_id == "mezzanine_ramp" for a in episode.avatars["performer-01"].acts)
        )
        compiled_modes = {a.mode for av in episode.avatars.values() for a in av.acts}
        self.assertIn("queue", compiled_modes)
        self.assertIn("yield", compiled_modes)
        self.assertGreater(episode.audit.window_count, len(avatars))

        crowd = gc.synthesize_crowd_motion(episode, gen, seed=2026, max_workers=2)
        self.assertEqual(crowd.avatar_ids, tuple(sorted(profiles.keys())))
        for aid in crowd.avatar_ids:
            tr = crowd.tracks[aid]
            self.assertEqual(tr.num_joints, 15)
            self.assertEqual(tr.num_frames, episode.num_frames)
            self.assertTrue(np.all(np.diff(tr.timestamps_s) > 0.0))

        # Performer climbs onto elevated mezzanine (z=1.20 m): feet rise to ~1.25 m on mezzanine!
        perf_track = crowd.tracks["performer-01"]
        mezz_mask = perf_track.root_positions_xyz[:, 2] >= 1.19
        self.assertTrue(np.any(mezz_mask))
        mezz_foot_z = perf_track.joint_world_positions_xyz[mezz_mask, perf_track.semantics.left_foot, 2]
        self.assertGreaterEqual(float(np.min(mezz_foot_z)), 1.20)

        # Single-window retake modifies ONLY targeted avatar and updates fingerprint cleanly.
        retaken = gc.synthesize_window_retake(
            crowd,
            episode,
            gen,
            avatar_id="performer-01",
            window_index=1,
            tightness_override="strict",
        )
        self.assertNotEqual(crowd.fingerprint, retaken.fingerprint)
        self.assertEqual(retaken.provenance["performer-01"][1].retake_index, 1)
        for other in ("queue-a", "queue-b", "roam-leader", "roam-comp"):
            np.testing.assert_array_equal(
                crowd.tracks[other].joint_world_positions_xyz,
                retaken.tracks[other].joint_world_positions_xyz,
            )

        # Full JSON v1 persistence round-trips for both Stage 2 CrowdEpisode and Stage 3 AnimatedCrowd.
        with tempfile.TemporaryDirectory() as tmp:
            ep_path = gc.save_crowd_episode(episode, Path(tmp) / "episode.json")
            ep_reloaded = gc.load_crowd_episode(ep_path)
            self.assertEqual(episode.fingerprint, ep_reloaded.fingerprint)

            crowd_path = gc.save_animated_crowd(retaken, Path(tmp) / "crowd.json")
            crowd_reloaded = gc.load_animated_crowd(crowd_path)
            self.assertEqual(retaken.fingerprint, crowd_reloaded.fingerprint)

    def test_end_to_end_mock_77joint_external_adapter_seed_keyframe_and_overlap_blend(self) -> None:
        scene, avatars, trace = _run_stage1_fixture()
        profiles = {a.avatar_id: a.profile for a in avatars}

        for mode, overlap_s in (("seed_keyframe", 0.0), ("overlap_blend", 0.5)):
            with self.subTest(continuation_mode=mode):
                adapter_seq = _MockExternal77JointAdapter(
                    continuation_mode=mode,  # type: ignore[arg-type]
                    max_window_duration_s=8.0,
                    overlap_duration_s=overlap_s,
                    max_concurrency=3,
                    delay_s=0.0,
                )
                adapter_par = _MockExternal77JointAdapter(
                    continuation_mode=mode,  # type: ignore[arg-type]
                    max_window_duration_s=8.0,
                    overlap_duration_s=overlap_s,
                    max_concurrency=3,
                    delay_s=0.005,
                )
                self.assertIsInstance(adapter_seq, gc.MotionGenerator)

                episode = gc.compile_crowd_episode(
                    scene,
                    trace,
                    capabilities=adapter_seq.capabilities(),
                    avatar_profiles=profiles,
                )
                crowd_1 = gc.synthesize_crowd_motion(episode, adapter_seq, seed=700, max_workers=1)
                crowd_3 = gc.synthesize_crowd_motion(episode, adapter_par, seed=700, max_workers=3)

                # Worker-count invariance: max_workers=1 and max_workers=3 match bit-for-bit!
                self.assertEqual(crowd_1.fingerprint, crowd_3.fingerprint)
                self.assertEqual(adapter_seq.peak_active, 1)
                self.assertGreaterEqual(adapter_par.peak_active, 2)
                self.assertLessEqual(adapter_par.peak_active, 3)

                for aid in crowd_3.avatar_ids:
                    tr = crowd_3.tracks[aid]
                    self.assertEqual(tr.num_joints, 77)
                    self.assertEqual(tr.rotation_format, "axis_angle")
                    self.assertIsNotNone(tr.local_joint_rotations)
                    self.assertTrue(len(tr.artifact_refs) >= len(episode.avatars[aid].windows))

                # Retake window 1 on queue-a and verify strict isolation.
                adapter_par.calls.clear()
                retaken = gc.synthesize_window_retake(
                    crowd_3,
                    episode,
                    adapter_par,
                    avatar_id="queue-a",
                    window_index=1,
                    tightness_override="strict",
                )
                self.assertNotEqual(crowd_3.fingerprint, retaken.fingerprint)
                if mode == "overlap_blend":
                    self.assertEqual(len(adapter_par.calls), 1)
                    self.assertEqual(adapter_par.calls[0].avatar_id, "queue-a")
                    self.assertEqual(adapter_par.calls[0].window_index, 1)
                else:
                    # seed_keyframe cascades only across remaining windows of queue-a.
                    self.assertTrue(all(c.avatar_id == "queue-a" for c in adapter_par.calls))
                    self.assertEqual(adapter_par.calls[0].window_index, 1)
                    self.assertIsNotNone(adapter_par.calls[0].initial_pose)

                for untouched in ("performer-01", "queue-b", "roam-leader", "roam-comp"):
                    np.testing.assert_array_equal(
                        crowd_3.tracks[untouched].joint_world_positions_xyz,
                        retaken.tracks[untouched].joint_world_positions_xyz,
                    )

                # Lossless JSON round-trip preserves 77-joint rotations, artifact_refs, and SHA-256.
                with tempfile.TemporaryDirectory() as tmp:
                    path = gc.save_animated_crowd(retaken, Path(tmp) / f"crowd77_{mode}.json")
                    reloaded = gc.load_animated_crowd(path)
                    self.assertEqual(retaken.fingerprint, reloaded.fingerprint)
                    self.assertEqual(
                        retaken.tracks["queue-a"].artifact_refs,
                        reloaded.tracks["queue-a"].artifact_refs,
                    )

    def test_stage2_and_stage3_core_modules_remain_strictly_model_blind(self) -> None:
        pkg_root = Path(gc.__file__).resolve().parent
        forbidden = ("kimodo", "soma", "torch", "cuda")
        for sub in ("compile", "motion"):
            sub_dir = pkg_root / sub
            py_files = sorted(sub_dir.glob("*.py"))
            self.assertTrue(py_files)
            for path in py_files:
                text = path.read_text(encoding="utf-8").lower()
                for token in forbidden:
                    self.assertNotIn(
                        token,
                        text,
                        msg=f"Model/GPU token {token!r} must not appear in model-blind module {path}",
                    )


if __name__ == "__main__":
    unittest.main()
