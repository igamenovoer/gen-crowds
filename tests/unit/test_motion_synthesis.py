"""Unit tests for Stage 3 seam stitching, synthesis orchestrator, retakes, and preview backend."""

from __future__ import annotations

from dataclasses import replace
import gc
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
import weakref

import numpy as np

from gen_crowds.compile import compile_crowd_episode
from gen_crowds.motion import (
    PREVIEW_JOINT_NAMES,
    PREVIEW_PARENT_INDICES,
    PREVIEW_SEMANTICS,
    KinematicPreviewGenerator,
    MotionBackendCapabilities,
    MotionWindowRequest,
    SkeletonTrack,
    axis_angle_to_quat_wxyz,
    compute_motion_window_request_fingerprint,
    compute_skeleton_track_fingerprint,
    iter_avatar_motion,
    prepare_motion_window,
    load_animated_crowd,
    quat_wxyz_to_axis_angle,
    save_animated_crowd,
    stitch_window_tracks,
    synthesize_crowd_motion,
    synthesize_window_retake,
)
from gen_crowds.prep import bake_from_polygons
from gen_crowds.sim.trace import AvatarTrace, BehaviorSpan, build_simulation_trace


def _make_simple_window_track(
    avatar_id: str,
    timestamps_s: np.ndarray,
    *,
    root_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    heading_rad: float = 0.0,
    rotation_format: str | None = "quat_wxyz",
    rot_angle_z: float = 0.0,
    negate_quat: bool = False,
) -> SkeletonTrack:
    n = timestamps_s.shape[0]
    j_count = len(PREVIEW_JOINT_NAMES)
    roots = np.column_stack(
        [
            timestamps_s * 1.0 + root_offset_xyz[0],
            np.full(n, root_offset_xyz[1]),
            np.full(n, root_offset_xyz[2]),
        ]
    )
    headings = np.full(n, heading_rad, dtype=np.float64)
    joints = np.zeros((n, j_count, 3), dtype=np.float64)
    for j in range(j_count):
        joints[:, j, :] = roots + np.array([0.0, 0.0, 0.1 * j])

    local_rot = None
    if rotation_format == "quat_wxyz":
        local_rot = np.zeros((n, j_count, 4), dtype=np.float64)
        local_rot[..., 0] = math.cos(0.5 * rot_angle_z)
        local_rot[..., 3] = math.sin(0.5 * rot_angle_z)
        if negate_quat:
            local_rot = -local_rot
    elif rotation_format == "axis_angle":
        local_rot = np.zeros((n, j_count, 3), dtype=np.float64)
        local_rot[..., 2] = rot_angle_z
    elif rotation_format == "rotmat":
        c, s = math.cos(rot_angle_z), math.sin(rot_angle_z)
        local_rot = np.broadcast_to(
            np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            (n, j_count, 3, 3),
        ).copy()

    return SkeletonTrack(
        avatar_id=avatar_id,
        fps=30.0,
        timestamps_s=timestamps_s,
        joint_names=PREVIEW_JOINT_NAMES,
        parent_indices=PREVIEW_PARENT_INDICES,
        semantics=PREVIEW_SEMANTICS,
        joint_world_positions_xyz=joints,
        root_positions_xyz=roots,
        root_headings_rad=headings,
        local_joint_rotations=local_rot,
        rotation_format=rotation_format,  # type: ignore[arg-type]
    )


def _make_multi_avatar_episode(
    num_avatars: int,
    duration_s: float,
    caps: MotionBackendCapabilities,
) -> tuple[object, object]:
    outer = [(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0)]
    scene = bake_from_polygons("plaza", outer, elevation_z=0.0).to_nav_scene()
    dt = 1.0 / 30.0
    n = int(round(duration_s / dt)) + 1
    ts = np.arange(n, dtype=np.float64) * dt

    traces: dict[str, AvatarTrace] = {}
    for idx in range(num_avatars):
        aid = f"guest-{idx + 1:02d}"
        y = 3.0 + 2.2 * idx
        x = 2.0 + 1.1 * ts
        pos = np.column_stack([x, np.full(n, y), np.zeros(n)])
        vel = np.column_stack([np.full(n, 1.1), np.zeros(n), np.zeros(n)])
        hdg = np.zeros(n, dtype=np.float64)
        spd = np.full(n, 1.1, dtype=np.float64)
        wclr = np.full(n, min(y, 20.0 - y, 2.0), dtype=np.float64)
        nn = np.full(n, 2.2 if num_avatars > 1 else math.inf, dtype=np.float64)
        for arr in (pos, vel, hdg, spd, wclr, nn):
            arr.setflags(write=False)
        traces[aid] = AvatarTrace(
            avatar_id=aid,
            positions_xyz=pos,
            velocities_xyz=vel,
            headings_rad=hdg,
            speeds_mps=spd,
            surface_ids=("plaza",) * n,
            active_portal_ids=(None,) * n,
            wall_clearances_m=wclr,
            nearest_neighbor_dists_m=nn,
            behavior_spans=(BehaviorSpan(0.0, float(ts[-1]), "move", "walk", "walk_across"),),
        )

    trace = build_simulation_trace(
        seed=123,
        dt_s=dt,
        timestamps_s=ts,
        avatar_traces=traces,
        vertical_tolerance_m=1.75,
        stall_speed_threshold_mps=0.05,
        stall_duration_s=3.0,
    )
    episode = compile_crowd_episode(scene, trace, capabilities=caps)
    return scene, episode


class _InstrumentedMockGenerator:
    """Thread-safe mock backend recording call history, active workers, and initial poses."""

    def __init__(
        self,
        *,
        continuation_mode: str = "overlap_blend",
        max_window_duration_s: float = 10.0,
        overlap_duration_s: float = 0.5,
        max_concurrency: int = 3,
        delay_s: float = 0.0,
        synthetic_drift_m: float = 0.08,
    ) -> None:
        self._inner = KinematicPreviewGenerator(
            max_window_duration_s=max_window_duration_s,
            continuation_mode=continuation_mode,  # type: ignore[arg-type]
            overlap_duration_s=overlap_duration_s,
            max_concurrency=max_concurrency,
            synthetic_drift_m=synthetic_drift_m,
        )
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.calls: list[MotionWindowRequest] = []
        self.active = 0
        self.peak_active = 0
        self.active_avatars: set[str] = set()
        self.same_avatar_overlap_detected = False

    def capabilities(self) -> MotionBackendCapabilities:
        return self._inner.capabilities()

    def generate_window(self, request: MotionWindowRequest) -> SkeletonTrack:
        with self._lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            if request.avatar_id in self.active_avatars:
                self.same_avatar_overlap_detected = True
            self.active_avatars.add(request.avatar_id)
            self.calls.append(request)
        try:
            if self._delay_s > 0.0:
                # Deterministic staggered sleep so worker completion order varies across threads.
                stagger = self._delay_s * (1.0 + 0.3 * ((request.seed % 5) / 5.0))
                time.sleep(stagger)
            return self._inner.generate_window(request)
        finally:
            with self._lock:
                self.active -= 1
                self.active_avatars.discard(request.avatar_id)


class SeamStitchingTests(unittest.TestCase):
    def test_overlap_blend_smooth_continuity_and_shortest_arc_heading(self) -> None:
        dt = 1.0 / 30.0
        # Window 0: [0.0 .. 10.0] (301 frames), Window 1: [9.5 .. 20.0] (316 frames) -> 16 overlapping frames
        ts0 = np.arange(0, 301, dtype=np.float64) * dt
        ts1 = np.arange(285, 601, dtype=np.float64) * dt
        w0 = _make_simple_window_track(
            "a1",
            ts0,
            root_offset_xyz=(0.0, 0.0, 0.0),
            heading_rad=3.05,
            rotation_format="quat_wxyz",
            rot_angle_z=0.2,
        )
        # Window 1 has a 0.24 m lateral offset + heading across the +pi/-pi wrap + antipodal -q
        w1 = _make_simple_window_track(
            "a1",
            ts1,
            root_offset_xyz=(0.0, 0.24, 0.0),
            heading_rad=-3.05,
            rotation_format="quat_wxyz",
            rot_angle_z=0.6,
            negate_quat=True,
        )

        res = stitch_window_tracks([w0, w1], continuation_mode="overlap_blend")
        st = res.track
        self.assertEqual(st.num_frames, 601)
        self.assertTrue(np.all(np.diff(st.timestamps_s) > 0.0))
        self.assertAlmostEqual(float(st.timestamps_s[0]), 0.0)
        self.assertAlmostEqual(float(st.timestamps_s[-1]), 20.0)

        # Seam gap diagnostics reflect the pre-blend 0.24 m jump.
        self.assertIsNone(res.seam_root_gaps_m[0])
        assert res.seam_root_gaps_m[1] is not None
        self.assertAlmostEqual(res.seam_root_gaps_m[1], 0.24, places=5)

        # Post-blend lateral step across the overlap region [284..301] is smooth (no 0.24 m step!).
        y_steps = np.abs(np.diff(st.root_positions_xyz[284:302, 1]))
        self.assertLess(float(np.max(y_steps)), 0.03)

        # Shortest-arc heading blend crosses +-pi cleanly (|heading| > 3.0 everywhere, never near 0!).
        self.assertTrue(np.all(np.abs(st.root_headings_rad[285:301]) > 3.0))

        # Quaternion SLERP with antipodal -q stayed unit-norm and interpolated smoothly to midpoint ~0.4 rad.
        assert st.local_joint_rotations is not None
        norms = np.linalg.norm(st.local_joint_rotations, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-9)
        mid_aa = quat_wxyz_to_axis_angle(st.local_joint_rotations[293, 0])
        self.assertAlmostEqual(float(mid_aa[2]), 0.4, places=1)

    def test_axis_angle_slerp_and_rotmat_warning_and_seed_keyframe_join(self) -> None:
        dt = 1.0 / 30.0
        ts0 = np.arange(0, 31, dtype=np.float64) * dt
        ts1 = np.arange(20, 51, dtype=np.float64) * dt
        a0 = _make_simple_window_track("a1", ts0, rotation_format="axis_angle", rot_angle_z=0.1)
        a1 = _make_simple_window_track("a1", ts1, rotation_format="axis_angle", rot_angle_z=0.9)
        res_aa = stitch_window_tracks([a0, a1], continuation_mode="overlap_blend")
        assert res_aa.track.local_joint_rotations is not None
        self.assertEqual(res_aa.track.rotation_format, "axis_angle")
        self.assertEqual(res_aa.seam_warnings[1], ())
        # Midpoint angle of 0.1 and 0.9 rad is 0.5 rad.
        self.assertAlmostEqual(float(res_aa.track.local_joint_rotations[25, 0, 2]), 0.5, places=2)

        # Check round-trip helper accuracy
        aa_in = np.array([[[0.2, -0.3, 0.5]]], dtype=np.float64)
        np.testing.assert_allclose(
            quat_wxyz_to_axis_angle(axis_angle_to_quat_wxyz(aa_in)), aa_in, atol=1e-9
        )

        # rotmat triggers boundary switch warning cleanly
        r0 = _make_simple_window_track("a1", ts0, rotation_format="rotmat", rot_angle_z=0.1)
        r1 = _make_simple_window_track("a1", ts1, rotation_format="rotmat", rot_angle_z=0.9)
        res_rm = stitch_window_tracks([r0, r1], continuation_mode="overlap_blend")
        self.assertIn("rotmat_boundary_switch_at_seam", res_rm.seam_warnings[1])

        # seed_keyframe deduplicates shared boundary frame cleanly
        ts_a = np.arange(0, 31, dtype=np.float64) * dt
        ts_b = np.arange(30, 61, dtype=np.float64) * dt
        k0 = _make_simple_window_track("a1", ts_a, rotation_format="quat_wxyz")
        k1 = _make_simple_window_track("a1", ts_b, rotation_format="quat_wxyz")
        res_kf = stitch_window_tracks([k0, k1], continuation_mode="seed_keyframe")
        self.assertEqual(res_kf.track.num_frames, 61)
        self.assertAlmostEqual(res_kf.seam_root_gaps_m[1] or 0.0, 0.0, places=9)


class OrchestratorAndRetakeTests(unittest.TestCase):
    def test_selected_actors_and_request_preview_match_full_synthesis(self) -> None:
        for mode in ("overlap_blend", "seed_keyframe"):
            with self.subTest(mode=mode):
                class BatchGenerator(_InstrumentedMockGenerator):
                    def capabilities(self):
                        return replace(super().capabilities(), output_fps=20.0, supports_batch=True)

                    def generate_batch(self, requests):
                        self.batch_called = True
                        return [self.generate_window(req) for req in requests]

                settings = dict(continuation_mode=mode, max_window_duration_s=3.0,
                                overlap_duration_s=0.5 if mode == "overlap_blend" else 0.0)
                reference = BatchGenerator(**settings)
                _, episode = _make_multi_avatar_episode(4, 6.0, reference.capabilities())
                full = synthesize_crowd_motion(episode, reference, max_workers=1)
                captures = {(r.avatar_id, r.window_index): r for r in reference.calls}
                selected = BatchGenerator(**settings, delay_s=0.001)
                ids = ("guest-03", "guest-01")
                observed = set()
                for result in iter_avatar_motion(episode, selected, avatar_ids=ids, max_workers=2):
                    aid, = result.avatar_ids
                    observed.add(aid)
                    self.assertEqual(result.episode_fingerprint, full.episode_fingerprint)
                    self.assertEqual(result.trace_fingerprint, full.trace_fingerprint)
                    self.assertEqual(result.scene_fingerprint, full.scene_fingerprint)
                    self.assertEqual(result.provenance[aid], full.provenance[aid])
                    self.assertEqual(compute_skeleton_track_fingerprint(result.tracks[aid]),
                                     compute_skeleton_track_fingerprint(full.tracks[aid]))
                self.assertEqual(observed, set(ids))
                self.assertEqual({r.avatar_id for r in selected.calls}, set(ids))
                self.assertLessEqual(selected.peak_active, 2)
                if mode == "overlap_blend":
                    self.assertTrue(reference.batch_called and selected.batch_called)
                for req in selected.calls:
                    captured = captures[(req.avatar_id, req.window_index)]
                    prepared = prepare_motion_window(episode, req.avatar_id, req.window_index,
                                                     selected.capabilities(), initial_pose=req.initial_pose)
                    expected = compute_motion_window_request_fingerprint(captured)
                    self.assertEqual(compute_motion_window_request_fingerprint(req), expected)
                    self.assertEqual(compute_motion_window_request_fingerprint(prepared), expected)
                    np.testing.assert_allclose(np.diff(prepared.timestamps_s), 1 / 20.0)
                    if mode == "seed_keyframe" and req.window_index:
                        preflight = prepare_motion_window(episode, req.avatar_id, req.window_index,
                                                          selected.capabilities())
                        self.assertNotEqual(compute_motion_window_request_fingerprint(preflight), expected)

    def test_selection_validates_all_ids_and_releases_consumed_tracks(self) -> None:
        generator = _InstrumentedMockGenerator()
        _, episode = _make_multi_avatar_episode(3, 3.0, generator.capabilities())
        for ids, error in ((("guest-01", "missing"), KeyError),
                           (("guest-01", "guest-01"), ValueError)):
            with self.assertRaises(error):
                list(iter_avatar_motion(episode, generator, avatar_ids=ids))
            self.assertEqual(generator.calls, [])
        iterator = iter_avatar_motion(episode, generator, max_workers=1)
        first = next(iterator)
        self.assertEqual({r.avatar_id for r in generator.calls}, {"guest-01"})
        previous = weakref.ref(first.tracks["guest-01"].joint_world_positions_xyz)
        del first
        second = next(iterator)
        self.assertEqual(second.avatar_ids, ("guest-02",))
        gc.collect()
        self.assertIsNone(previous())
        iterator.close()
        self.assertEqual({r.avatar_id for r in generator.calls}, {"guest-01", "guest-02"})

    def test_concurrent_max_workers_1_vs_3_bit_for_bit_identical(self) -> None:
        caps = MotionBackendCapabilities(
            backend_name="mock-multi-gpu",
            max_window_duration_s=10.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
            max_concurrency=3,
        )
        _, episode = _make_multi_avatar_episode(6, 18.0, caps)

        gen1 = _InstrumentedMockGenerator(
            continuation_mode="overlap_blend",
            max_window_duration_s=10.0,
            overlap_duration_s=0.5,
            max_concurrency=3,
            delay_s=0.0,
        )
        gen3 = _InstrumentedMockGenerator(
            continuation_mode="overlap_blend",
            max_window_duration_s=10.0,
            overlap_duration_s=0.5,
            max_concurrency=3,
            delay_s=0.008,
        )
        crowd1 = synthesize_crowd_motion(episode, gen1, seed=99, max_workers=1)
        crowd3 = synthesize_crowd_motion(episode, gen3, seed=99, max_workers=3)

        self.assertEqual(crowd1.fingerprint, crowd3.fingerprint)
        self.assertEqual(crowd1.avatar_ids, crowd3.avatar_ids)
        self.assertEqual(gen1.peak_active, 1)
        self.assertGreaterEqual(gen3.peak_active, 2)
        self.assertLessEqual(gen3.peak_active, 3)
        for aid in crowd1.avatar_ids:
            np.testing.assert_array_equal(
                crowd1.tracks[aid].joint_world_positions_xyz,
                crowd3.tracks[aid].joint_world_positions_xyz,
            )
            np.testing.assert_array_equal(
                crowd1.tracks[aid].root_positions_xyz,
                crowd3.tracks[aid].root_positions_xyz,
            )

    def test_seed_keyframe_passes_tail_pose_and_never_runs_same_avatar_in_parallel(self) -> None:
        caps = MotionBackendCapabilities(
            backend_name="mock-kf-gpu",
            max_window_duration_s=8.0,
            continuation_mode="seed_keyframe",
            overlap_duration_s=0.0,
            max_concurrency=3,
        )
        # 20 s / 8 s -> 3 windows per avatar across 4 avatars
        _, episode = _make_multi_avatar_episode(4, 20.0, caps)
        for aid in episode.avatar_ids:
            self.assertEqual(len(episode.avatars[aid].windows), 3)

        gen = _InstrumentedMockGenerator(
            continuation_mode="seed_keyframe",
            max_window_duration_s=8.0,
            overlap_duration_s=0.0,
            max_concurrency=3,
            delay_s=0.006,
        )
        crowd = synthesize_crowd_motion(episode, gen, seed=77, max_workers=3)

        self.assertFalse(gen.same_avatar_overlap_detected)
        self.assertGreaterEqual(gen.peak_active, 2)
        self.assertLessEqual(gen.peak_active, 3)

        # Verify Window 0 received initial_pose=None and Windows 1 & 2 received exact tail PoseSnapshots.
        by_avatar: dict[str, list[MotionWindowRequest]] = {}
        for req in gen.calls:
            by_avatar.setdefault(req.avatar_id, []).append(req)
        for aid, reqs in by_avatar.items():
            reqs_sorted = sorted(reqs, key=lambda r: r.window_index)
            self.assertEqual([r.window_index for r in reqs_sorted], [0, 1, 2])
            self.assertIsNone(reqs_sorted[0].initial_pose)
            self.assertIsNotNone(reqs_sorted[1].initial_pose)
            self.assertIsNotNone(reqs_sorted[2].initial_pose)
            assert reqs_sorted[1].initial_pose is not None
            assert reqs_sorted[2].initial_pose is not None
            w0_track = crowd.window_tracks[aid][0]
            w1_track = crowd.window_tracks[aid][1]
            np.testing.assert_allclose(
                reqs_sorted[1].initial_pose.joint_world_positions_xyz,
                w0_track.joint_world_positions_xyz[-1],
                atol=1e-9,
            )
            np.testing.assert_allclose(
                reqs_sorted[2].initial_pose.joint_world_positions_xyz,
                w1_track.joint_world_positions_xyz[-1],
                atol=1e-9,
            )

    def test_synthesize_window_retake_isolated_overlap_blend_and_seed_keyframe(self) -> None:
        # 1. overlap_blend: 6 avatars, 2+ windows each -> retake guest-03 window 1 ONLY.
        caps_ov = MotionBackendCapabilities(
            max_window_duration_s=10.0,
            continuation_mode="overlap_blend",
            overlap_duration_s=0.5,
            max_concurrency=3,
        )
        _, ep_ov = _make_multi_avatar_episode(6, 18.0, caps_ov)
        gen_ov = _InstrumentedMockGenerator(
            continuation_mode="overlap_blend",
            max_window_duration_s=10.0,
            overlap_duration_s=0.5,
            max_concurrency=3,
            synthetic_drift_m=0.12,
        )
        crowd = synthesize_crowd_motion(ep_ov, gen_ov, seed=55, max_workers=3)
        gen_ov.calls.clear()

        retaken = synthesize_window_retake(
            crowd,
            ep_ov,
            gen_ov,
            avatar_id="guest-03",
            window_index=1,
            tightness_override="strict",
        )
        self.assertEqual(len(gen_ov.calls), 1)
        call = gen_ov.calls[0]
        self.assertEqual(call.avatar_id, "guest-03")
        self.assertEqual(call.window_index, 1)
        self.assertEqual(call.retake_index, 1)
        self.assertEqual(call.tightness_override, "strict")
        self.assertTrue(all(c.tightness == "strict" for c in call.constraints))

        # All other 5 avatars remain byte-for-byte identical!
        for aid in crowd.avatar_ids:
            if aid == "guest-03":
                self.assertEqual(retaken.provenance[aid][1].retake_index, 1)
                self.assertEqual(retaken.provenance[aid][1].tightness_override, "strict")
                self.assertEqual(retaken.provenance[aid][0].retake_index, 0)
            else:
                np.testing.assert_array_equal(
                    crowd.tracks[aid].joint_world_positions_xyz,
                    retaken.tracks[aid].joint_world_positions_xyz,
                )
                self.assertEqual(crowd.provenance[aid], retaken.provenance[aid])
        self.assertNotEqual(crowd.fingerprint, retaken.fingerprint)

        # Also verify retake works after JSON save/load (without in-memory window_tracks cache).
        with tempfile.TemporaryDirectory() as tmp:
            reloaded = load_animated_crowd(save_animated_crowd(crowd, Path(tmp) / "c.json"))
            self.assertEqual(len(reloaded.window_tracks), 0)
            gen_ov.calls.clear()
            retaken_reloaded = synthesize_window_retake(
                reloaded,
                ep_ov,
                gen_ov,
                avatar_id="guest-03",
                window_index=1,
                tightness_override="strict",
            )
            self.assertEqual(len(gen_ov.calls), 1)
            self.assertEqual(retaken_reloaded.provenance["guest-03"][1].retake_index, 1)

        # 2. seed_keyframe: retaking window 1 of a 3-window avatar regenerates ONLY windows 1 & 2 of that avatar.
        caps_kf = MotionBackendCapabilities(
            max_window_duration_s=8.0,
            continuation_mode="seed_keyframe",
            overlap_duration_s=0.0,
            max_concurrency=2,
        )
        _, ep_kf = _make_multi_avatar_episode(3, 20.0, caps_kf)
        gen_kf = _InstrumentedMockGenerator(
            continuation_mode="seed_keyframe",
            max_window_duration_s=8.0,
            overlap_duration_s=0.0,
            max_concurrency=2,
        )
        crowd_kf = synthesize_crowd_motion(ep_kf, gen_kf, seed=11)
        gen_kf.calls.clear()
        retaken_kf = synthesize_window_retake(
            crowd_kf, ep_kf, gen_kf, avatar_id="guest-02", window_index=1
        )
        self.assertEqual([(c.avatar_id, c.window_index) for c in gen_kf.calls], [("guest-02", 1), ("guest-02", 2)])
        self.assertEqual(retaken_kf.provenance["guest-02"][0].retake_index, 0)
        self.assertEqual(retaken_kf.provenance["guest-02"][1].retake_index, 1)
        self.assertEqual(retaken_kf.provenance["guest-02"][2].retake_index, 1)
        for untouched in ("guest-01", "guest-03"):
            np.testing.assert_array_equal(
                crowd_kf.tracks[untouched].joint_world_positions_xyz,
                retaken_kf.tracks[untouched].joint_world_positions_xyz,
            )


class KinematicPreviewGeneratorTests(unittest.TestCase):
    def test_preview_stride_gaze_grounding_drift_determinism_and_json_roundtrip(self) -> None:
        outer = [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)]
        scene = bake_from_polygons("room", outer, elevation_z=0.5).to_nav_scene()
        dt = 1.0 / 30.0
        # 0..4 s walking (+x), 4..7 s stationary interact dwell gazing north (+y)
        n = 211
        ts = np.arange(n, dtype=np.float64) * dt
        x = np.where(ts <= 4.0, 2.0 + 1.2 * ts, 6.8)
        pos = np.column_stack([x, np.full(n, 5.0), np.full(n, 0.5)])
        vel = np.zeros_like(pos)
        vel[1:] = np.diff(pos, axis=0) / dt
        spd = np.hypot(vel[:, 0], vel[:, 1])
        hdg = np.zeros(n, dtype=np.float64)
        wclr = np.full(n, 2.0, dtype=np.float64)
        nn = np.full(n, math.inf, dtype=np.float64)
        for arr in (pos, vel, spd, hdg, wclr, nn):
            arr.setflags(write=False)
        av = AvatarTrace(
            avatar_id="walker",
            positions_xyz=pos,
            velocities_xyz=vel,
            headings_rad=hdg,
            speeds_mps=spd,
            surface_ids=("room",) * n,
            active_portal_ids=(None,) * n,
            wall_clearances_m=wclr,
            nearest_neighbor_dists_m=nn,
            behavior_spans=(
                BehaviorSpan(0.0, 4.0, "move", "walk", "walk_in"),
                BehaviorSpan(4.0, 7.0, "interact", "stand", "look_north", gaze_target_xyz=(6.8, 9.0, 2.0)),
            ),
        )
        trace = build_simulation_trace(
            seed=9,
            dt_s=dt,
            timestamps_s=ts,
            avatar_traces={"walker": av},
            vertical_tolerance_m=1.75,
            stall_speed_threshold_mps=0.05,
            stall_duration_s=3.0,
        )

        gen = KinematicPreviewGenerator(max_window_duration_s=5.0, overlap_duration_s=0.5)
        ep = compile_crowd_episode(scene, trace, capabilities=gen.capabilities())
        c1 = synthesize_crowd_motion(ep, gen, seed=9)
        c2 = synthesize_crowd_motion(ep, gen, seed=9)
        self.assertEqual(c1.fingerprint, c2.fingerprint)

        tr = c1.tracks["walker"]
        self.assertEqual(tr.num_joints, 15)
        self.assertEqual(tr.num_frames, n)

        # Walking segment [0.5 .. 3.5 s]: nonzero leg stride & arm counter-swing, grounded stance feet.
        walk_mask = (tr.timestamps_s >= 0.5) & (tr.timestamps_s <= 3.5)
        lf_rel_x = tr.joint_world_positions_xyz[walk_mask, tr.semantics.left_foot, 0] - tr.root_positions_xyz[walk_mask, 0]
        lh_rel_x = tr.joint_world_positions_xyz[walk_mask, tr.semantics.left_hand, 0] - tr.root_positions_xyz[walk_mask, 0]
        self.assertGreater(float(np.ptp(lf_rel_x)), 0.30)
        self.assertGreater(float(np.ptp(lh_rel_x)), 0.20)
        # Stance feet stay grounded near surface elevation z=0.5 (+0.05 m ankle height).
        min_foot_z = np.minimum(
            tr.joint_world_positions_xyz[walk_mask, tr.semantics.left_foot, 2],
            tr.joint_world_positions_xyz[walk_mask, tr.semantics.right_foot, 2],
        )
        self.assertLess(float(np.max(np.abs(min_foot_z - 0.55))), 0.02)

        # Stationary dwell [4.5 .. 6.8 s]: calm idle posture (feet static on ground).
        dwell_mask = (tr.timestamps_s >= 4.5) & (tr.timestamps_s <= 6.8)
        dwell_lf_z = tr.joint_world_positions_xyz[dwell_mask, tr.semantics.left_foot, 2]
        self.assertLess(float(np.ptp(dwell_lf_z)), 1e-4)
        self.assertAlmostEqual(float(np.mean(dwell_lf_z)), 0.55, places=3)

        # Head turns toward sideways gaze target when walking east while looking north.
        gaze_req = MotionWindowRequest(
            avatar_id="gazer",
            window_index=0,
            timestamps_s=np.arange(10, dtype=np.float64) * dt,
            root_positions_xyz=np.column_stack([np.linspace(0.0, 0.3, 10), np.zeros(10), np.zeros(10)]),
            root_headings_rad=np.zeros(10, dtype=np.float64),
            root_speeds_mps=np.full(10, 1.0, dtype=np.float64),
            acts=(
                ep.avatars["walker"].acts[0].__class__(
                    act_id="gazer-act-0",
                    t_start_s=0.0,
                    t_end_s=9.0 * dt,
                    mode="move",
                    gait="walk",
                    action_tag="look_left_while_walking",
                    mean_speed_mps=1.0,
                    peak_speed_mps=1.0,
                    gaze_target_xyz=(0.15, 5.0, 1.7),
                ),
            ),
        )
        gaze_track = gen.generate_window(gaze_req)
        assert gaze_track.local_joint_rotations is not None
        head_aa = quat_wxyz_to_axis_angle(gaze_track.local_joint_rotations[5, gaze_track.semantics.head])
        self.assertGreater(float(head_aa[2]), 0.8)  # positive Z yaw turning left toward +Y gaze

        # Synthetic drift test: nonzero lateral offset from episode trajectory.
        drift_gen = KinematicPreviewGenerator(max_window_duration_s=None, overlap_duration_s=0.0, synthetic_drift_m=0.25)
        ep_d = compile_crowd_episode(scene, trace, capabilities=drift_gen.capabilities())
        cd = synthesize_crowd_motion(ep_d, drift_gen, seed=9)
        max_lat = float(np.max(np.abs(cd.tracks["walker"].root_positions_xyz[:, 1] - ep_d.avatars["walker"].positions_xyz[:, 1])))
        self.assertGreater(max_lat, 0.20)

        # Schema-v1 JSON round-trip preserves fingerprint identically.
        with tempfile.TemporaryDirectory() as tmp:
            out = save_animated_crowd(c1, Path(tmp) / "preview_crowd.json")
            reloaded = load_animated_crowd(out)
            self.assertEqual(c1.fingerprint, reloaded.fingerprint)
            np.testing.assert_allclose(
                c1.tracks["walker"].joint_world_positions_xyz,
                reloaded.tracks["walker"].joint_world_positions_xyz,
                atol=1e-9,
            )


if __name__ == "__main__":
    unittest.main()
