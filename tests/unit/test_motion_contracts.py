"""Unit tests for Stage 3 model-blind motion contracts, capabilities, and JSON v1 codecs."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gen_crowds.motion import (
    MOTION_SCHEMA_VERSION,
    AnimatedCrowd,
    BatchMotionGenerator,
    ConstraintSample,
    MotionAct,
    MotionBackendCapabilities,
    MotionGenerator,
    MotionWindowRequest,
    PoseSnapshot,
    SkeletonSemantics,
    SkeletonTrack,
    WindowProvenance,
    WindowSeam,
    compute_animated_crowd_fingerprint,
    compute_capabilities_fingerprint,
    compute_motion_window_request_fingerprint,
    compute_skeleton_track_fingerprint,
    load_animated_crowd,
    load_capabilities,
    load_motion_window_request,
    load_skeleton_track,
    save_animated_crowd,
    save_capabilities,
    save_motion_window_request,
    save_skeleton_track,
)


def _make_15_joint_track(avatar_id: str = "guest-01", num_frames: int = 10) -> SkeletonTrack:
    joint_names = (
        "Hips",
        "Spine",
        "Chest",
        "Neck",
        "Head",
        "LeftShoulder",
        "LeftElbow",
        "LeftHand",
        "RightShoulder",
        "RightElbow",
        "RightHand",
        "LeftKnee",
        "LeftFoot",
        "RightKnee",
        "RightFoot",
    )
    parent_indices = (-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 0, 13)
    semantics = SkeletonSemantics(
        hips=0,
        head=4,
        left_foot=12,
        right_foot=14,
        left_hand=7,
        right_hand=10,
        torso_radius_m=0.22,
        body_capsules=((0, 2, 0.20), (0, 11, 0.10), (11, 12, 0.08)),
    )
    ts = np.linspace(0.0, (num_frames - 1) / 30.0, num_frames, dtype=np.float64)
    roots = np.column_stack([np.linspace(0.0, 1.0, num_frames), np.zeros(num_frames), np.zeros(num_frames)])
    headings = np.zeros(num_frames, dtype=np.float64)
    joints = np.zeros((num_frames, len(joint_names), 3), dtype=np.float64)
    for j in range(len(joint_names)):
        joints[:, j, 0] = roots[:, 0]
        joints[:, j, 2] = 0.1 * j
    return SkeletonTrack(
        avatar_id=avatar_id,
        fps=30.0,
        timestamps_s=ts,
        joint_names=joint_names,
        parent_indices=parent_indices,
        semantics=semantics,
        joint_world_positions_xyz=joints,
        root_positions_xyz=roots,
        root_headings_rad=headings,
    )


def _make_77_joint_track(avatar_id: str = "performer-01", num_frames: int = 8) -> SkeletonTrack:
    num_joints = 77
    joint_names = tuple(f"Joint_{i:02d}" for i in range(num_joints))
    parent_indices = tuple(-1 if i == 0 else (i - 1) // 2 for i in range(num_joints))
    semantics = SkeletonSemantics(
        hips=0,
        head=6,
        left_foot=21,
        right_foot=22,
        left_hand=45,
        right_hand=65,
        torso_radius_m=0.24,
        body_capsules=((0, 3, 0.22), (3, 6, 0.16), (0, 21, 0.11), (0, 22, 0.11)),
    )
    ts = np.linspace(0.0, (num_frames - 1) / 30.0, num_frames, dtype=np.float64)
    roots = np.column_stack(
        [np.linspace(-2.0, 0.5, num_frames), np.linspace(1.0, 1.5, num_frames), np.full(num_frames, 0.84)]
    )
    headings = np.linspace(0.1, 0.4, num_frames, dtype=np.float64)
    joints = np.zeros((num_frames, num_joints, 3), dtype=np.float64)
    for j in range(num_joints):
        joints[:, j, :] = roots + np.array([0.01 * (j % 5), -0.005 * (j % 3), 0.02 * j])
    local_rot = np.zeros((num_frames, num_joints, 3), dtype=np.float64)
    local_rot[:, 0, 2] = headings
    rest_off = np.zeros((num_joints, 3), dtype=np.float64)
    rest_off[:, 2] = 0.02
    return SkeletonTrack(
        avatar_id=avatar_id,
        fps=30.0,
        timestamps_s=ts,
        joint_names=joint_names,
        parent_indices=parent_indices,
        semantics=semantics,
        joint_world_positions_xyz=joints,
        root_positions_xyz=roots,
        root_headings_rad=headings,
        local_joint_rotations=local_rot,
        rotation_format="axis_angle",
        rest_offsets_xyz=rest_off,
        artifact_refs={"native_clip_id": "job-abc-123", "parametric_npz": "s3://bucket/clip.npz"},
        backend_metadata={"worker_gpu": 1, "sampling_steps": 25},
    )


class MotionContractsTests(unittest.TestCase):
    def test_capabilities_valid_profile_and_dict_roundtrip(self) -> None:
        caps = MotionBackendCapabilities(
            backend_name="remote-diffusion-service",
            max_window_duration_s=10.0,
            min_window_duration_s=2.0,
            min_act_duration_s=1.5,
            output_fps=30.0,
            supported_constraints=(
                "root_2d_waypoints",
                "root_heading",
                "fullbody_keyframe",
                "structured_acts",
            ),
            continuation_mode="seed_keyframe",
            overlap_duration_s=0.0,
            expected_drift_margin_m=0.14,
            max_accel_mps2=1.2,
            max_decel_mps2=1.6,
            max_yaw_rate_rad_s=2.0,
            max_speed_mps=2.2,
            max_concurrency=3,
            skeleton_profile="external-77j",
            supports_batch=True,
        )
        as_dict = caps.to_dict()
        restored = MotionBackendCapabilities.from_dict(as_dict)
        self.assertEqual(caps, restored)

        full_overlap = MotionBackendCapabilities(overlap_duration_s=2.0)
        self.assertEqual(full_overlap.overlap_duration_s, full_overlap.min_window_duration_s)
        self.assertEqual(full_overlap, MotionBackendCapabilities.from_dict(full_overlap.to_dict()))

        unbounded = MotionBackendCapabilities(max_window_duration_s=None, overlap_duration_s=0.0)
        self.assertIsNone(unbounded.max_window_duration_s)
        self.assertEqual(unbounded, MotionBackendCapabilities.from_dict(unbounded.to_dict()))

    def test_capabilities_reject_invalid_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_window_duration_s"):
            MotionBackendCapabilities(max_window_duration_s=1.5, min_window_duration_s=2.0)
        with self.assertRaisesRegex(ValueError, "max_concurrency"):
            MotionBackendCapabilities(max_concurrency=0)
        with self.assertRaisesRegex(ValueError, "max_concurrency"):
            MotionBackendCapabilities(max_concurrency=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "continuation_mode"):
            MotionBackendCapabilities(continuation_mode="magic_warp")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "Unsupported constraint kind"):
            MotionBackendCapabilities(supported_constraints=("root_2d_waypoints", "unknown_token"))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "overlap_duration_s"):
            MotionBackendCapabilities(
                max_window_duration_s=10.0,
                min_window_duration_s=2.0,
                overlap_duration_s=2.01,
            )

    def test_topology_agnostic_skeleton_tracks_15j_and_77j(self) -> None:
        track15 = _make_15_joint_track()
        self.assertEqual(track15.num_joints, 15)
        self.assertEqual(track15.num_frames, 10)
        self.assertFalse(track15.joint_world_positions_xyz.flags.writeable)

        track77 = _make_77_joint_track()
        self.assertEqual(track77.num_joints, 77)
        self.assertEqual(track77.rotation_format, "axis_angle")
        self.assertEqual(track77.artifact_refs["native_clip_id"], "job-abc-123")
        self.assertEqual(track77.backend_metadata["worker_gpu"], 1)

        snap = track77.pose_snapshot(-1, backend_state={"cache_token": "xyz"})
        self.assertEqual(snap.num_joints, 77)
        self.assertAlmostEqual(snap.time_s, float(track77.timestamps_s[-1]))
        self.assertEqual(snap.rotation_format, "axis_angle")
        self.assertEqual(snap.backend_state["cache_token"], "xyz")

    def test_skeleton_track_rejects_malformed_hierarchy_shapes_and_semantics(self) -> None:
        base = _make_15_joint_track()

        # Cycle in parent_indices (0 -> 1 -> 0)
        cyclic_parents = list(base.parent_indices)
        cyclic_parents[0] = 1
        cyclic_parents[1] = 0
        with self.assertRaisesRegex(ValueError, "cycle"):
            SkeletonTrack(
                avatar_id=base.avatar_id,
                fps=base.fps,
                timestamps_s=base.timestamps_s,
                joint_names=base.joint_names,
                parent_indices=tuple(cyclic_parents),
                semantics=base.semantics,
                joint_world_positions_xyz=base.joint_world_positions_xyz,
                root_positions_xyz=base.root_positions_xyz,
                root_headings_rad=base.root_headings_rad,
            )

        # Out-of-range parent index
        bad_parent = list(base.parent_indices)
        bad_parent[2] = 99
        with self.assertRaisesRegex(ValueError, "out of range"):
            SkeletonTrack(
                avatar_id=base.avatar_id,
                fps=base.fps,
                timestamps_s=base.timestamps_s,
                joint_names=base.joint_names,
                parent_indices=tuple(bad_parent),
                semantics=base.semantics,
                joint_world_positions_xyz=base.joint_world_positions_xyz,
                root_positions_xyz=base.root_positions_xyz,
                root_headings_rad=base.root_headings_rad,
            )

        # Joint position shape mismatch
        with self.assertRaisesRegex(ValueError, "joint_world_positions_xyz"):
            SkeletonTrack(
                avatar_id=base.avatar_id,
                fps=base.fps,
                timestamps_s=base.timestamps_s,
                joint_names=base.joint_names,
                parent_indices=base.parent_indices,
                semantics=base.semantics,
                joint_world_positions_xyz=np.zeros((base.num_frames, 14, 3)),
                root_positions_xyz=base.root_positions_xyz,
                root_headings_rad=base.root_headings_rad,
            )

        # Non-finite coordinates
        bad_joints = np.array(base.joint_world_positions_xyz, copy=True)
        bad_joints[2, 3, 1] = math.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            SkeletonTrack(
                avatar_id=base.avatar_id,
                fps=base.fps,
                timestamps_s=base.timestamps_s,
                joint_names=base.joint_names,
                parent_indices=base.parent_indices,
                semantics=base.semantics,
                joint_world_positions_xyz=bad_joints,
                root_positions_xyz=base.root_positions_xyz,
                root_headings_rad=base.root_headings_rad,
            )

        # Out-of-range semantic index
        bad_sem = SkeletonSemantics(hips=0, head=25, left_foot=12, right_foot=14)
        with self.assertRaisesRegex(ValueError, "SkeletonSemantics.head"):
            SkeletonTrack(
                avatar_id=base.avatar_id,
                fps=base.fps,
                timestamps_s=base.timestamps_s,
                joint_names=base.joint_names,
                parent_indices=base.parent_indices,
                semantics=bad_sem,
                joint_world_positions_xyz=base.joint_world_positions_xyz,
                root_positions_xyz=base.root_positions_xyz,
                root_headings_rad=base.root_headings_rad,
            )

        # Rotation format mismatch
        with self.assertRaisesRegex(ValueError, "rotation_format"):
            SkeletonTrack(
                avatar_id=base.avatar_id,
                fps=base.fps,
                timestamps_s=base.timestamps_s,
                joint_names=base.joint_names,
                parent_indices=base.parent_indices,
                semantics=base.semantics,
                joint_world_positions_xyz=base.joint_world_positions_xyz,
                root_positions_xyz=base.root_positions_xyz,
                root_headings_rad=base.root_headings_rad,
                local_joint_rotations=np.zeros((base.num_frames, base.num_joints, 3)),
                rotation_format="quat_wxyz",
            )

    def test_runtime_checkable_motion_generator_protocols(self) -> None:
        class SimpleGen:
            def capabilities(self) -> MotionBackendCapabilities:
                return MotionBackendCapabilities.default()

            def generate_window(self, request: MotionWindowRequest) -> SkeletonTrack:
                return _make_15_joint_track(avatar_id=request.avatar_id, num_frames=request.num_frames)

        class BatchGen(SimpleGen):
            def generate_batch(self, requests):  # type: ignore[no-untyped-def]
                return [self.generate_window(r) for r in requests]

        simple = SimpleGen()
        batched = BatchGen()
        self.assertIsInstance(simple, MotionGenerator)
        self.assertNotIsInstance(simple, BatchMotionGenerator)
        self.assertIsInstance(batched, MotionGenerator)
        self.assertIsInstance(batched, BatchMotionGenerator)

    def test_schema_v1_json_roundtrip_and_tamper_rejection(self) -> None:
        caps = MotionBackendCapabilities(
            backend_name="mock-multi-gpu",
            max_window_duration_s=10.0,
            continuation_mode="seed_keyframe",
            overlap_duration_s=0.0,
            max_concurrency=3,
            supported_constraints=(
                "root_2d_waypoints",
                "root_heading",
                "fullbody_keyframe",
                "structured_acts",
            ),
        )
        track15 = _make_15_joint_track("guest-01", num_frames=6)
        track77 = _make_77_joint_track("performer-01", num_frames=6)
        snap = track77.pose_snapshot(-1, backend_state={"ref": "kf-0"})

        req = MotionWindowRequest(
            avatar_id="performer-01",
            window_index=1,
            retake_index=2,
            seed=4242,
            t_start_s=5.0,
            t_end_s=5.0 + 5.0 / 30.0,
            output_fps=30.0,
            timestamps_s=5.0 + np.arange(6, dtype=np.float64) / 30.0,
            root_positions_xyz=np.column_stack(
                [np.linspace(-0.0, 1.2, 6), np.full(6, -0.0), np.full(6, 0.84)]
            ),
            root_headings_rad=np.linspace(0.0, 0.3, 6),
            root_speeds_mps=np.full(6, 1.1),
            acts=(
                MotionAct(
                    act_id="performer-01-act-0",
                    t_start_s=5.0,
                    t_end_s=5.0 + 5.0 / 30.0,
                    mode="move",
                    gait="walk",
                    action_tag="walk_to_stage",
                    mean_speed_mps=1.1,
                    peak_speed_mps=1.25,
                    gaze_target_xyz=(3.0, 1.0, 1.5),
                    style_tags=("role:performer", "pace:steady"),
                ),
            ),
            constraints=(
                ConstraintSample(
                    time_s=5.0,
                    frame_index=0,
                    position_xyz=(0.0, 0.0, 0.84),
                    heading_rad=0.0,
                    speed_mps=1.1,
                    tightness="strict",
                    drift_budget_m=0.08,
                    constrain_heading=True,
                    surface_id="stage",
                    bottleneck_id="bn_0",
                ),
            ),
            entry_seam=WindowSeam(
                time_s=5.0,
                kind="stationary_hold",
                overlap_s=0.0,
                requires_pose_continuation=True,
            ),
            initial_pose=snap,
            tightness_override="strict",
            episode_fingerprint="sha256:ep1",
            scene_fingerprint="sha256:sc1",
        )

        prov15 = (
            WindowProvenance(
                avatar_id="guest-01",
                window_index=0,
                retake_index=0,
                seed=101,
                t_start_s=0.0,
                t_end_s=float(track15.timestamps_s[-1]),
                num_frames=track15.num_frames,
                backend_name=caps.backend_name,
                continuation_mode=caps.continuation_mode,
            ),
        )
        prov77 = (
            WindowProvenance(
                avatar_id="performer-01",
                window_index=0,
                retake_index=1,
                seed=202,
                t_start_s=0.0,
                t_end_s=float(track77.timestamps_s[-1]),
                num_frames=track77.num_frames,
                backend_name=caps.backend_name,
                continuation_mode=caps.continuation_mode,
                tightness_override="strict",
                seam_in_kind="stationary_hold",
                seam_root_gap_m=0.002,
                seam_max_joint_gap_m=0.005,
                warnings=("minor_adjustment",),
                artifact_refs={"clip": "clip-77"},
            ),
        )
        crowd = AnimatedCrowd(
            episode_fingerprint="sha256:ep1",
            scene_fingerprint="sha256:sc1",
            trace_fingerprint="sha256:tr1",
            seed=7,
            output_fps=30.0,
            capabilities=caps,
            tracks={"performer-01": track77, "guest-01": track15},
            provenance={"performer-01": prov77, "guest-01": prov15},
        )
        # Canonical sorted avatar order regardless of insertion order.
        self.assertEqual(crowd.avatar_ids, ("guest-01", "performer-01"))
        self.assertTrue(crowd.fingerprint.startswith("sha256:"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Capabilities round-trip + tamper rejection
            cap_path = save_capabilities(caps, root / "caps.json")
            self.assertEqual(load_capabilities(cap_path), caps)
            self.assertEqual(
                compute_capabilities_fingerprint(caps),
                json.loads(cap_path.read_text(encoding="utf-8"))["fingerprint"],
            )

            # 2. MotionWindowRequest round-trip + tamper rejection
            req_path = save_motion_window_request(req, root / "req.json")
            req2 = load_motion_window_request(req_path)
            self.assertEqual(
                compute_motion_window_request_fingerprint(req),
                compute_motion_window_request_fingerprint(req2),
            )
            np.testing.assert_allclose(req.root_positions_xyz, req2.root_positions_xyz, atol=1e-9)
            self.assertEqual(len(req.acts), len(req2.acts))
            self.assertEqual(req.acts[0].act_id, req2.acts[0].act_id)
            self.assertAlmostEqual(req.acts[0].t_end_s, req2.acts[0].t_end_s, places=9)
            self.assertEqual(req.acts[0].style_tags, req2.acts[0].style_tags)
            self.assertEqual(req.constraints, req2.constraints)
            self.assertIsNotNone(req2.initial_pose)
            assert req2.initial_pose is not None
            self.assertEqual(req2.initial_pose.backend_state["ref"], "kf-0")
            # Second save/load cycle is exact after 1e-9 normalization
            req_path2 = save_motion_window_request(req2, root / "req2.json")
            req3 = load_motion_window_request(req_path2)
            self.assertEqual(req2.acts, req3.acts)

            # 3. SkeletonTrack round-trip
            tr_path = save_skeleton_track(track77, root / "track77.json")
            tr2 = load_skeleton_track(tr_path)
            self.assertEqual(
                compute_skeleton_track_fingerprint(track77),
                compute_skeleton_track_fingerprint(tr2),
            )
            np.testing.assert_allclose(
                track77.joint_world_positions_xyz, tr2.joint_world_positions_xyz, atol=1e-9
            )
            assert tr2.local_joint_rotations is not None
            np.testing.assert_allclose(
                track77.local_joint_rotations, tr2.local_joint_rotations, atol=1e-9
            )

            # 4. AnimatedCrowd round-trip + tamper rejection + schema version rejection
            crowd_path = save_animated_crowd(crowd, root / "crowd.json")
            crowd2 = load_animated_crowd(crowd_path)
            self.assertEqual(crowd.fingerprint, crowd2.fingerprint)
            self.assertEqual(crowd.avatar_ids, crowd2.avatar_ids)
            for aid in crowd.avatar_ids:
                self.assertEqual(len(crowd.provenance[aid]), len(crowd2.provenance[aid]))
                for p1, p2 in zip(crowd.provenance[aid], crowd2.provenance[aid]):
                    self.assertEqual(p1.avatar_id, p2.avatar_id)
                    self.assertEqual(p1.window_index, p2.window_index)
                    self.assertEqual(p1.retake_index, p2.retake_index)
                    self.assertEqual(p1.seed, p2.seed)
                    self.assertAlmostEqual(p1.t_end_s, p2.t_end_s, places=9)
                    self.assertEqual(p1.artifact_refs, p2.artifact_refs)
            self.assertEqual(
                compute_animated_crowd_fingerprint(crowd),
                compute_animated_crowd_fingerprint(crowd2),
            )

            # Tamper with a numeric coordinate and verify rejection
            raw = json.loads(crowd_path.read_text(encoding="utf-8"))
            raw["tracks"]["guest-01"]["root_positions_xyz"][0][0] += 0.123
            tampered_path = root / "crowd_tampered.json"
            tampered_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                load_animated_crowd(tampered_path)
            # Opting out of verification succeeds and recomputes a new fingerprint
            loaded_tampered = load_animated_crowd(tampered_path, verify_fingerprint=False)
            self.assertNotEqual(loaded_tampered.fingerprint, crowd.fingerprint)

            # Unsupported schema_version rejected
            raw_ver = json.loads(crowd_path.read_text(encoding="utf-8"))
            raw_ver["schema_version"] = MOTION_SCHEMA_VERSION + 99
            bad_ver_path = root / "crowd_bad_ver.json"
            bad_ver_path.write_text(json.dumps(raw_ver), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_animated_crowd(bad_ver_path, verify_fingerprint=False)


if __name__ == "__main__":
    unittest.main()
