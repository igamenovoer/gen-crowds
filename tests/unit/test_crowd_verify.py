"""Geometry, realized skeleton auditing, report persistence and selective recovery."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gen_crowds.ground import NavSceneVerticalGrounder, ground_animated_crowd
from gen_crowds.motion import KinematicPreviewGenerator, synthesize_crowd_motion
from gen_crowds.prep import bake_from_polygons
from gen_crowds.scene import NavSceneBuilder
from gen_crowds.verify.audit import audit_animated_crowd
from gen_crowds.verify.geometry import segment_segment_distance
from gen_crowds.verify.io import (
    compute_crowd_audit_fingerprint,
    load_crowd_audit,
    save_crowd_audit,
)
from gen_crowds.verify.retake import verify_and_recover_crowd
from gen_crowds.verify.types import AuditConfig, RetakeAttemptRecord, RetakeConfig, Stage5CrowdAudit

if __package__:
    from .test_motion_synthesis import _make_multi_avatar_episode
else:
    from test_motion_synthesis import _make_multi_avatar_episode


class CapsuleGeometryTests(unittest.TestCase):
    def test_parallel_intersecting_skew_and_degenerate_segments(self):
        p0 = np.zeros(3)
        p1 = (1, 0, 0)
        q0 = np.array([[0, 2, 0], [0.5, -1, 0], [0.5, -1, 3], [2, 0, 0], [3, 4, 0]])
        q1 = np.array([[1, 2, 0], [0.5, 1, 0], [0.5, 1, 3], [4, 0, 0], [3, 4, 0]])
        with np.errstate(divide="raise", invalid="raise"):
            distances = segment_segment_distance(p0, p1, q0, q1)
            self.assertEqual(segment_segment_distance(p0, p0, q0[-1], q0[-1]), 5)
        np.testing.assert_allclose(distances, [2, 0, 3, 1, np.sqrt(20)])
        np.testing.assert_allclose(segment_segment_distance(q1, q0, p1, p0), distances)

    def test_configuration_rejects_invalid_limits(self):
        for kwargs in (
            {"max_stance_gap_m": np.inf},
            {"max_root_drift_m": -0.1},
            {"vertical_tolerance_m": 0},
            {"root_drift_slack_m": True},
            {"check_ground_contact": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AuditConfig(**kwargs)
        for kwargs in (
            {"max_rounds": -1},
            {"max_total_retakes": 2.5},
            {"keep_best": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetakeConfig(**kwargs)


class CrowdAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generator = KinematicPreviewGenerator(output_fps=10, max_window_duration_s=3.5)
        cls.scene, cls.episode = _make_multi_avatar_episode(
            3, 6, generator.capabilities()
        )
        cls.crowd = synthesize_crowd_motion(cls.episode, generator)

    def with_tracks(self, **updates):
        return replace(
            self.crowd, tracks={**self.crowd.tracks, **updates}, fingerprint=""
        )

    def test_body_wall_graze_and_root_drift_attributed_to_second_window(self):
        aid = "guest-01"
        track = self.crowd.tracks[aid]
        joints, roots = (
            track.joint_world_positions_xyz.copy(),
            track.root_positions_xyz.copy(),
        )
        selection = (track.timestamps_s > 4.0) & (track.timestamps_s < 5.0)
        joints[selection, track.semantics.left_hand, 1] = 0.015
        roots[selection, 0] += 1.0
        changed = self.with_tracks(
            **{
                aid: replace(
                    track, joint_world_positions_xyz=joints, root_positions_xyz=roots
                )
            }
        )
        audit = audit_animated_crowd(
            self.scene, self.episode, changed, config=AuditConfig(max_root_drift_m=0.1)
        )
        self.assertFalse(audit.passed)
        for kind in ("wall_clearance", "root_drift"):
            failures = [v for v in audit.violations if v.kind == kind]
            self.assertEqual(len(failures), 1)
            self.assertEqual(
                (failures[0].avatar_id, failures[0].window_index), (aid, 1)
            )
            self.assertEqual(failures[0].failing_frame_count, int(selection.sum()))
        self.assertLess(audit.min_wall_clearance_m, 0)
        self.assertGreater(audit.max_root_drift_m, 0.9)

    def test_capsule_fallback_same_floor_collision_and_stacked_separation(self):
        scene = (
            NavSceneBuilder()
            .add_box_surface("plaza", 0, 0, 40, 20)
            .add_box_surface("upper", 0, 0, 40, 20, z=2.4)
            .build()
        )
        tracks = {}
        avatars = dict(self.episode.avatars)
        first = self.crowd.tracks["guest-01"]
        for aid, track in self.crowd.tracks.items():
            dz = 2.4 if aid == "guest-03" else 0.0
            offset = np.array([0, 0, dz])
            tracks[aid] = replace(
                track,
                semantics=replace(track.semantics, body_capsules=()),
                joint_world_positions_xyz=first.joint_world_positions_xyz + offset,
                root_positions_xyz=first.root_positions_xyz + offset,
            )
            compiled = avatars[aid]
            avatars[aid] = replace(
                compiled,
                positions_xyz=avatars["guest-01"].positions_xyz + offset,
                surface_ids=(("upper" if dz else "plaza"),) * compiled.num_frames,
            )
        episode = replace(
            self.episode,
            avatars=avatars,
            scene_fingerprint=scene.fingerprint,
            fingerprint="",
        )
        crowd = replace(
            self.crowd,
            tracks=tracks,
            scene_fingerprint=scene.fingerprint,
            episode_fingerprint=episode.fingerprint,
            fingerprint="",
        )
        audit = audit_animated_crowd(scene, episode, crowd)
        pairs = [v for v in audit.violations if v.kind == "pairwise_collision"]
        self.assertEqual(
            {(v.avatar_id, v.peer_avatar_id) for v in pairs}, {("guest-01", "guest-02")}
        )
        self.assertEqual(
            {(v.window_index, v.peer_window_index) for v in pairs}, {(0, 0), (1, 1)}
        )
        self.assertAlmostEqual(
            audit.min_pairwise_body_gap_m, -2 * first.semantics.torso_radius_m
        )
        self.assertGreater(
            audit.avatar_summaries["guest-03"].min_pairwise_body_gap_m, 0
        )

    def test_long_limbs_collide_outside_torso_broadphase(self):
        a, b = (self.crowd.tracks[k] for k in ("guest-01", "guest-03"))
        joints = a.joint_world_positions_xyz.copy()
        joints[:, a.semantics.left_hand] = b.joint_world_positions_xyz[
            :, b.semantics.hips
        ]
        changed = self.with_tracks(
            **{a.avatar_id: replace(a, joint_world_positions_xyz=joints)}
        )
        audit = audit_animated_crowd(self.scene, self.episode, changed)
        self.assertTrue(
            any(
                v.peer_avatar_id == b.avatar_id and v.avatar_id == a.avatar_id
                for v in audit.violations
                if v.kind == "pairwise_collision"
            )
        )

    def test_foot_penetration_floating_and_unsupported_frames(self):
        aid = "guest-01"
        track = self.crowd.tracks[aid]
        joints = track.joint_world_positions_xyz.copy()
        roots = track.root_positions_xyz.copy()
        for foot in (track.semantics.left_foot, track.semantics.right_foot):
            joints[:5, foot] = [2, 3, 0.30]
            joints[48:51, foot, 2] = -0.07
        roots[51:54, 1] = -1
        changed = self.with_tracks(
            **{
                aid: replace(
                    track, joint_world_positions_xyz=joints, root_positions_xyz=roots
                )
            }
        )
        audit = audit_animated_crowd(self.scene, self.episode, changed)
        self.assertEqual(
            {v.window_index for v in audit.violations if v.kind == "ground_contact"},
            {0, 1},
        )
        summary = audit.avatar_summaries[aid]
        self.assertAlmostEqual(summary.max_stance_gap_m, 0.25)
        self.assertAlmostEqual(summary.max_foot_penetration_m, 0.12)
        self.assertEqual(summary.unsupported_frames, 3)

    def test_planted_feet_over_hole_count_once_and_ignore_swing(self):
        aid = "guest-01"
        scene = bake_from_polygons(
            "plaza",
            [(0, 0), (40, 0), (40, 20), (0, 20)],
            holes_xy=[[(2.7, 2.1), (2.9, 2.1), (2.9, 2.3), (2.7, 2.3)]],
        ).to_nav_scene()
        track = self.crowd.tracks[aid]
        joints = track.joint_world_positions_xyz.copy()
        for foot in (track.semantics.left_foot, track.semantics.right_foot):
            joints[5:10, foot] = [2.8, 2.2, 0.05]
        joints[10:15, track.semantics.left_foot] = [2.8, 2.2, 0.4]
        changed = self.with_tracks(
            **{aid: replace(track, joint_world_positions_xyz=joints)}
        )
        episode = replace(
            self.episode, scene_fingerprint=scene.fingerprint, fingerprint=""
        )
        changed = replace(
            changed,
            scene_fingerprint=scene.fingerprint,
            episode_fingerprint=episode.fingerprint,
            fingerprint="",
        )
        audit = audit_animated_crowd(scene, episode, changed)
        # Frame 5 is the incoming swing. Both feet are then planted on frames
        # 6 through 9; after that only an elevated swing foot is over the hole.
        self.assertEqual(audit.avatar_summaries[aid].unsupported_frames, 4)
        failures = [
            v
            for v in audit.violations
            if v.avatar_id == aid and v.kind == "ground_contact"
        ]
        self.assertEqual(
            [(v.frame_index, v.failing_frame_count) for v in failures], [(6, 4)]
        )

    def test_report_roundtrip_and_numeric_tamper_detection(self):
        aid = "guest-01"
        track = self.crowd.tracks[aid]
        changed = self.with_tracks(
            **{
                aid: replace(
                    track, root_positions_xyz=track.root_positions_xyz + [1, 0, 0]
                )
            }
        )
        audit = audit_animated_crowd(
            self.scene, self.episode, changed, config=AuditConfig(max_root_drift_m=0.1)
        )
        self.assertTrue(audit.violations)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audit.json"
            save_crowd_audit(audit, path)
            self.assertEqual(audit, Stage5CrowdAudit.load(path))
            self.assertEqual(audit.save(path), path)
            self.assertEqual(load_crowd_audit(path), audit)
            self.assertEqual(audit.fingerprint, compute_crowd_audit_fingerprint(audit))
            data = json.loads(path.read_text())
            data["violations"][0]["severity"] += 1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                Stage5CrowdAudit.load(path)
            edited = Stage5CrowdAudit.load(path, verify_fingerprint=False)
            self.assertEqual(
                edited.violations[0].severity, data["violations"][0]["severity"]
            )

    def test_hand_edited_reports_still_validate_records(self):
        aid = "guest-01"
        track = self.crowd.tracks[aid]
        audit = audit_animated_crowd(
            self.scene,
            self.episode,
            self.with_tracks(
                **{
                    aid: replace(
                        track, root_positions_xyz=track.root_positions_xyz + [1, 0, 0]
                    )
                }
            ),
            config=AuditConfig(max_root_drift_m=0.1),
        )
        with tempfile.TemporaryDirectory() as temp:
            path = audit.save(Path(temp) / "audit.json")
            source = path.read_text()
            for section, key, field, value in (
                ("violations", 0, "kind", "unknown"),
                ("violations", 0, "failing_frame_count", -1),
                ("violations", 0, "severity", -0.1),
                ("violations", 0, "value_m", "1.5"),
                ("avatar_summaries", aid, "max_root_drift_m", -1),
                ("avatar_summaries", aid, "unsupported_frames", 1.5),
            ):
                with self.subTest(field=field):
                    data = json.loads(source)
                    data[section][key][field] = value
                    path.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, field):
                        Stage5CrowdAudit.load(path, verify_fingerprint=False)

            # Existing v1 reports can contain integral measurements and signed gaps.
            summaries = {
                **audit.avatar_summaries,
                aid: replace(
                    audit.avatar_summaries[aid],
                    min_pairwise_body_gap_m=-1,
                    min_wall_clearance_m=-0.25,
                    max_root_drift_m=1,
                ),
            }
            signed = replace(audit, avatar_summaries=summaries)
            self.assertEqual(Stage5CrowdAudit.load(signed.save(path)), signed)
            gap = json.loads(path.read_text())["avatar_summaries"][aid][
                "min_pairwise_body_gap_m"
            ]
            self.assertIs(type(gap), int)
            self.assertEqual(gap, -1)

    def test_retake_attempt_validates_reason_counts_and_severity(self):
        attempt = RetakeAttemptRecord(
            round_index=1,
            avatar_id="guest-01",
            window_index=0,
            reason="ground_contact",
            retake_index=1,
            seed=7,
            tightness_override="strict",
            before_violation_count=1,
            after_violation_count=0,
            before_severity=1.0,
            after_severity=0.0,
            accepted=True,
        )
        for field, value in (
            ("reason", "unknown"),
            ("tightness_override", "unknown"),
            ("window_index", -1),
            ("after_violation_count", -2),
            ("before_severity", -1),
            ("after_severity", float("nan")),
            ("accepted", 1),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replace(attempt, **{field: value})


class _DriftingGenerator(KinematicPreviewGenerator):
    """Shift avatars laterally in window 1, with controlled retake outcomes."""

    def __init__(self, offsets, mode="overlap_blend", peer_offsets=()):
        super().__init__(
            output_fps=10.0,
            max_window_duration_s=4.0,
            continuation_mode=mode,
            overlap_duration_s=0.2 if mode == "overlap_blend" else 0.0,
        )
        self.offsets = {"guest-02": offsets, "guest-01": peer_offsets}
        self.calls = []

    def generate_window(self, request):
        self.calls.append(request)
        track = super().generate_window(request)
        offsets = self.offsets.get(request.avatar_id, ())
        if request.window_index != 1 or not offsets:
            return track
        offset = offsets[min(request.retake_index, len(offsets) - 1)]
        displacement = np.zeros_like(track.root_positions_xyz)
        displacement[:, 1] = (
            offset * np.sin(np.linspace(0, np.pi, track.num_frames)) ** 2
        )
        return replace(
            track,
            root_positions_xyz=track.root_positions_xyz + displacement,
            joint_world_positions_xyz=track.joint_world_positions_xyz
            + displacement[:, None],
        )


class _RecordingGrounder(NavSceneVerticalGrounder):
    def __init__(self):
        self.avatars = []

    def ground_track(
        self, scene, track, avatar_episode, episode_timestamps_s, *, config
    ):
        self.avatars.append(track.avatar_id)
        return super().ground_track(
            scene, track, avatar_episode, episode_timestamps_s, config=config
        )


class SelectiveRetakeTests(unittest.TestCase):
    def make_crowd(
        self, offsets, *, mode="overlap_blend", duration=7.0, peer_offsets=()
    ):
        generator = _DriftingGenerator(offsets, mode, peer_offsets=peer_offsets)
        scene, episode = _make_multi_avatar_episode(
            2, duration, generator.capabilities()
        )
        crowd = synthesize_crowd_motion(episode, generator, seed=42)
        generator.calls.clear()
        return scene, episode, crowd, generator

    def test_passing_crowd_makes_no_generation_calls(self):
        scene, episode, crowd, generator = self.make_crowd([0.0])
        result = verify_and_recover_crowd(scene, episode, crowd, generator)
        self.assertTrue(result.passed)
        self.assertIs(result.initial_audit, result.final_audit)
        self.assertEqual(result.retake_history, ())
        self.assertEqual(generator.calls, [])

    def test_passing_crowd_rejects_invalid_generator(self):
        scene, episode, crowd, _ = self.make_crowd([0.0])
        with self.assertRaisesRegex(TypeError, "MotionGenerator"):
            verify_and_recover_crowd(scene, episode, crowd, object())

    def test_colliding_avatar_retries_after_rejecting_worse_candidate(self):
        scene, episode, crowd, generator = self.make_crowd([-1.9, -2.2, 0.0])
        other = ground_animated_crowd(scene, episode, crowd).crowd.tracks["guest-01"]
        backend = _RecordingGrounder()
        result = verify_and_recover_crowd(
            scene, episode, crowd, generator, grounding_backend=backend
        )
        self.assertTrue(result.passed)
        self.assertFalse(result.initial_audit.passed)
        self.assertEqual([r.accepted for r in result.retake_history], [False, True])
        first, second = result.retake_history
        self.assertGreaterEqual(first.after_severity, first.before_severity)
        self.assertEqual(first.before_severity, second.before_severity)
        self.assertEqual(first.reason, "pairwise_collision")
        self.assertEqual([r.round_index for r in result.retake_history], [1, 2])
        self.assertEqual(
            [
                (r.avatar_id, r.window_index, r.retake_index, r.tightness_override)
                for r in generator.calls
            ],
            [("guest-02", 1, 1, "strict"), ("guest-02", 1, 2, "strict")],
        )
        self.assertEqual([r.seed for r in generator.calls], [first.seed, second.seed])
        self.assertNotEqual(first.seed, second.seed)
        self.assertEqual(result.crowd.provenance["guest-02"][1].seed, second.seed)
        np.testing.assert_array_equal(
            other.joint_world_positions_xyz,
            result.crowd.tracks["guest-01"].joint_world_positions_xyz,
        )
        self.assertEqual(
            crowd.provenance["guest-01"], result.crowd.provenance["guest-01"]
        )
        self.assertEqual(
            backend.avatars, ["guest-01", "guest-02", "guest-02", "guest-02"]
        )

    def test_pairwise_collision_falls_back_to_peer_after_primary_window_exhaustion(self):
        # The larger drift persists on retake. Only the peer can open the gap.
        scene, episode, crowd, generator = self.make_crowd(
            [-1.55], peer_offsets=[0.45, 0.0]
        )
        result = verify_and_recover_crowd(
            scene,
            episode,
            crowd,
            generator,
            audit_config=AuditConfig(check_root_drift=False),
            retake_config=RetakeConfig(max_rounds=2, max_retakes_per_window=1),
        )
        self.assertEqual(
            {v.kind for v in result.initial_audit.violations}, {"pairwise_collision"}
        )
        self.assertEqual(
            [
                (r.round_index, r.avatar_id, r.window_index, r.reason)
                for r in result.retake_history
            ],
            [
                (1, "guest-02", 1, "pairwise_collision"),
                (2, "guest-01", 1, "pairwise_collision"),
            ],
        )
        self.assertEqual(
            [(r.avatar_id, r.window_index, r.retake_index) for r in generator.calls],
            [("guest-02", 1, 1), ("guest-01", 1, 1)],
        )
        primary, peer = result.retake_history
        self.assertGreater(primary.after_violation_count, 0)
        self.assertTrue(peer.accepted)
        self.assertTrue(result.passed)

    def test_failed_budget_returns_the_best_crowd_and_residual_violations(self):
        scene, episode, crowd, generator = self.make_crowd([-1.9, -2.2])
        cfg = RetakeConfig(auto_ground=False, max_total_retakes=1)
        result = verify_and_recover_crowd(
            scene, episode, crowd, generator, retake_config=cfg
        )
        self.assertFalse(result.passed)
        self.assertIs(result.crowd, crowd)
        self.assertEqual(
            result.initial_audit.fingerprint, result.final_audit.fingerprint
        )
        self.assertTrue(result.final_audit.violations)
        self.assertEqual(len(generator.calls), 1)
        self.assertFalse(result.retake_history[0].accepted)
        self.assertIsNone(result.grounding_report)

    def test_keyframe_cascade_respects_actual_window_generation_budget(self):
        scene, episode, crowd, generator = self.make_crowd(
            [-1.9, 0.0], mode="seed_keyframe", duration=10.0
        )
        remaining_windows = len(episode.avatars["guest-02"].windows) - 1
        self.assertGreater(remaining_windows, 1)
        cfg = RetakeConfig(max_total_retakes=remaining_windows - 1, auto_ground=False)
        result = verify_and_recover_crowd(
            scene, episode, crowd, generator, retake_config=cfg
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.retake_history, ())
        self.assertEqual(generator.calls, [])

        cfg = replace(cfg, max_total_retakes=remaining_windows)
        result = verify_and_recover_crowd(
            scene, episode, crowd, generator, retake_config=cfg
        )
        self.assertTrue(result.passed)
        self.assertEqual(
            [(c.avatar_id, c.window_index) for c in generator.calls],
            [("guest-02", i) for i in range(1, 1 + remaining_windows)],
        )
        self.assertIs(result.crowd.tracks["guest-01"], crowd.tracks["guest-01"])
