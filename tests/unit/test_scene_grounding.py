"""Verify vertical grounding on ramps, slopes and stacked floors."""

from dataclasses import replace
import math
import unittest

import numpy as np

import gen_crowds as gc
from gen_crowds.ground import (
    AvatarGroundingReport,
    GroundedTrackResult,
    GroundingBackend,
    GroundingConfig,
    NavSceneVerticalGrounder,
    ground_animated_crowd,
    ground_skeleton_track,
)


def _reference(positions, surface_ids, portal_ids=None):
    n = len(positions)
    return gc.CompiledAvatarTrack(
        avatar_id="guest",
        positions_xyz=positions,
        velocities_xyz=np.zeros((n, 3)),
        headings_rad=np.zeros(n),
        speeds_mps=np.zeros(n),
        surface_ids=tuple(surface_ids),
        active_portal_ids=tuple(portal_ids or [None] * n),
        wall_clearances_m=np.ones(n),
        nearest_neighbor_dists_m=np.full(n, np.inf),
        tightness_tiers=("loose",) * n,
        drift_budgets_m=np.full(n, 0.2),
        acts=(),
        constraints=(),
        windows=(),
    )


def _skeleton(ts, roots):
    # Each foot has a distinct immediate parent; only stance height is controlled here.
    offsets = np.array(
        [(0, 0, 0.9), (0, 0, 1.7), (-0.1, 0, 0.5), (0.1, 0, 0.5), (-0.1, 0, 0.05), (0.1, 0, 0.05)]
    )
    n = len(ts)
    return gc.SkeletonTrack(
        avatar_id="guest",
        fps=30,
        timestamps_s=ts,
        joint_names=("hips", "head", "knee-l", "knee-r", "foot-l", "foot-r"),
        parent_indices=(-1, 0, 0, 0, 2, 3),
        semantics=gc.SkeletonSemantics(hips=0, head=1, left_foot=4, right_foot=5),
        joint_world_positions_xyz=roots[:, None, :] + offsets,
        root_positions_xyz=roots,
        root_headings_rad=np.zeros(n),
        local_joint_rotations=np.ones((n, len(offsets), 3)),
        rotation_format="axis_angle",
        artifact_refs={"clip": "original"},
    )


class GroundingTests(unittest.TestCase):
    def test_empty_crowd_validates_grounding_options(self):
        scene = gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 4, 4).build()
        generator = gc.KinematicPreviewGenerator()
        trace = gc.Simulation(scene, [], seed=7).run(1.0)
        episode = gc.compile_crowd_episode(scene, trace, capabilities=generator.capabilities())
        crowd = gc.synthesize_crowd_motion(episode, generator)

        self.assertEqual(ground_animated_crowd(scene, episode, crowd).crowd.avatar_ids, ())
        for name in ("backend", "config"):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                ground_animated_crowd(scene, episode, crowd, **{name: object()})

    def test_protocol_and_config_validation(self):
        self.assertIsInstance(NavSceneVerticalGrounder(), GroundingBackend)
        self.assertIsNone(GroundingConfig(foot_sole_offset_m=None).foot_sole_offset_m)
        for options in (
            {"vertical_tolerance_m": -1},
            {"max_foot_adjust_m": np.nan},
            {"foot_sole_offset_m": True},
            {"adjust_slope_feet": 1},
            {"stance_speed_threshold_mps": np.inf},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                GroundingConfig(**options)

    def test_planar_motion_lifts_over_portal_on_finer_animation_clock(self):
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("floor", 0, 0, 2, 3)
            .add_box_surface("upper", 4, 0, 6, 3, z=1.2)
            .add_portal(
                "ramp",
                from_surface="floor",
                to_surface="upper",
                from_point_xyz=(2, 1.5, 0),
                to_point_xyz=(4, 1.5, 1.2),
                width_m=1.0,
            )
            .build()
        )
        ts = np.arange(121) / 30
        x = 1 + ts
        roots = np.column_stack((x, np.full(len(ts), 1.5), np.zeros(len(ts))))
        track = _skeleton(ts, roots)
        reference_ts = ts[::2]
        ref_xyz = roots[::2].copy()
        ref_xyz[:, 2] = np.clip((ref_xyz[:, 0] - 2) * 0.6, 0, 1.2)
        portal_ids = ["ramp" if 2 <= val <= 4 else None for val in ref_xyz[:, 0]]
        surface_ids = ["floor" if val <= 3 else "upper" for val in ref_xyz[:, 0]]
        result = ground_skeleton_track(
            scene, track, _reference(ref_xyz, surface_ids, portal_ids), reference_ts
        )
        z = np.clip((x - 2) * 0.6, 0, 1.2)
        np.testing.assert_allclose(result.track.root_positions_xyz[:, 2], z, atol=1e-7)
        np.testing.assert_array_equal(result.track.root_positions_xyz[:, :2], roots[:, :2])
        np.testing.assert_allclose(
            result.track.joint_world_positions_xyz[:, 4, 2], z + 0.05, atol=0.025
        )
        self.assertEqual(result.report.unsupported_frames, 0)
        self.assertGreater(result.report.max_vertical_lift_m, 1.15)

    def test_single_frame_grounded_pose_on_stacked_floor_is_stationary(self):
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("lower", 0, 0, 4, 4)
            .add_box_surface("upper", 0, 0, 4, 4, z=1.2)
            .build()
        )
        ts = np.array([0.0])
        roots = np.array([[2.0, 2.0, 1.2]])
        track = _skeleton(ts, roots)
        # A swing foot close to contact on flat terrain is still a swing foot.
        joints = track.joint_world_positions_xyz.copy()
        joints[:, 5, 2] += 0.02
        track = replace(track, joint_world_positions_xyz=joints)
        result = ground_skeleton_track(
            scene,
            track,
            _reference(roots, ["upper"]),
            ts,
            config=GroundingConfig(foot_sole_offset_m=None),
        )
        np.testing.assert_allclose(result.track.joint_world_positions_xyz, joints, atol=1e-12)
        np.testing.assert_allclose(result.track.root_positions_xyz, roots, atol=1e-12)
        np.testing.assert_array_equal(result.track.local_joint_rotations, track.local_joint_rotations)
        self.assertEqual(result.track.artifact_refs, track.artifact_refs)
        self.assertLess(result.report.max_foot_penetration_m, 1e-9)

    def test_vertically_drifted_tracks_are_corrected_in_both_directions(self):
        scene = gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 4, 4).build()
        ts = np.array([0.0, 0.1])
        reference = np.tile((2.0, 2.0, 0.0), (len(ts), 1))
        av = _reference(reference, ["floor"] * len(ts))
        for drift in (-0.3, 0.2):
            with self.subTest(drift=drift):
                track = _skeleton(ts, reference + [0.0, 0.0, drift])
                grounded = ground_skeleton_track(scene, track, av, ts)
                np.testing.assert_allclose(grounded.track.root_positions_xyz, reference)
                np.testing.assert_allclose(grounded.track.joint_world_positions_xyz[:, 4:, 2], 0.05)
                self.assertAlmostEqual(grounded.report.max_vertical_lift_m, abs(drift))

    def test_slope_feet_and_parents_receive_bounded_adjustments(self):
        gradient = math.tan(math.radians(12.0))
        corners = np.array([(0, 0, 0), (4, 0, 4 * gradient), (4, 4, 4 * gradient), (0, 4, 0)])
        scene = (
            gc.NavSceneBuilder()
            .add_convex_surface("ramp", corners, [gc.ConvexPolygon((0, 1, 2, 3))])
            .build()
        )
        ts = np.arange(5) / 30
        roots = np.tile((2.0, 2.0, 0.0), (len(ts), 1))
        track = _skeleton(ts, roots)
        reference = roots.copy()
        reference[:, 2] = 2 * gradient
        av = _reference(reference, ["ramp"] * len(ts))
        result = ground_skeleton_track(scene, track, av, ts)
        expected = np.array([1.9, 2.1]) * gradient + 0.05
        np.testing.assert_allclose(
            result.track.joint_world_positions_xyz[0, 4:, 2], expected, atol=0.002
        )
        expected_knees = 0.5 + 2 * gradient + 0.5 * np.array([-0.1, 0.1]) * gradient
        np.testing.assert_allclose(
            result.track.joint_world_positions_xyz[0, 2:4, 2], expected_knees, atol=0.002
        )
        regrounded = ground_skeleton_track(scene, result.track, av, ts)
        np.testing.assert_allclose(
            regrounded.track.joint_world_positions_xyz,
            result.track.joint_world_positions_xyz,
            atol=1e-9,
        )
        bounded = ground_skeleton_track(
            scene, track, av, ts, config=GroundingConfig(max_foot_adjust_m=0.005)
        )
        self.assertAlmostEqual(bounded.report.max_foot_adjust_m, 0.005)
        self.assertAlmostEqual(bounded.report.max_foot_penetration_m, 0.01)
        uniform = ground_skeleton_track(
            scene, track, av, ts, config=GroundingConfig(adjust_slope_feet=False)
        )
        self.assertEqual(uniform.report.max_foot_adjust_m, 0.0)
        np.testing.assert_allclose(
            uniform.track.joint_world_positions_xyz[:, 4:, 2], 0.05 + 2.1 * gradient - 0.01
        )

    def test_unsupported_drift_is_reported(self):
        scene = gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 3, 3).build()
        ts = np.array([0.0, 0.1])
        roots = np.array([(1.0, 1.0, 0.0), (4.0, 1.0, 0.0)])
        ref = _reference(np.tile(roots[0], (2, 1)), ["floor"] * 2)
        result = ground_skeleton_track(scene, _skeleton(ts, roots), ref, ts)
        self.assertEqual(result.report.unsupported_frames, 1)

    def test_custom_backend_sorted_order_fingerprint_and_mismatch_rejection(self):
        scene = gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10).build()
        avatars = [
            gc.AvatarSpec(
                avatar_id=aid,
                start_xyz=(x, 2, 0),
                profile=gc.AvatarProfile(),
                mind=gc.GoalQueueMind([gc.GoToPoint((x, 6, 0))]),
            )
            for aid, x in (("visitor-b", 2), ("visitor-a", 5))
        ]
        generator = gc.KinematicPreviewGenerator()
        episode = gc.compile_crowd_episode(
            scene, gc.Simulation(scene, avatars, seed=7).run(1.0), capabilities=generator.capabilities()
        )
        crowd = gc.synthesize_crowd_motion(episode, generator)

        class CustomGrounder:
            def __init__(self):
                self.calls = []
                self.mismatch = None

            def ground_track(self, scene, track, avatar_episode, *, config):
                self.calls.append(track.avatar_id)
                values = {"backend_metadata": {"custom_grounding": True}}
                if self.mismatch == "num_frames":
                    for name in (
                        "timestamps_s",
                        "joint_world_positions_xyz",
                        "root_positions_xyz",
                        "root_headings_rad",
                        "local_joint_rotations",
                    ):
                        original = getattr(track, name)
                        if original is not None:
                            values[name] = original[:-1]
                elif self.mismatch is not None:
                    values[self.mismatch] = {
                        "avatar_id": "other",
                        "joint_names": tuple(reversed(track.joint_names)),
                        "timestamps_s": track.timestamps_s + 0.001,
                    }[self.mismatch]
                return GroundedTrackResult(
                    replace(track, **values), AvatarGroundingReport(track.avatar_id)
                )

        custom = CustomGrounder()
        self.assertIsInstance(custom, GroundingBackend)
        result = ground_animated_crowd(scene, episode, crowd, backend=custom)
        self.assertEqual(custom.calls, list(crowd.avatar_ids))
        self.assertEqual(result.report.backend_name, "CustomGrounder")
        self.assertEqual(tuple(result.report.avatars), crowd.avatar_ids)
        self.assertNotEqual(crowd.fingerprint, result.crowd.fingerprint)
        self.assertEqual(result.crowd.fingerprint, gc.compute_animated_crowd_fingerprint(result.crowd))
        self.assertEqual(result.crowd.provenance, crowd.provenance)
        self.assertEqual(result.crowd.window_tracks, crowd.window_tracks)
        for name in ("avatar_id", "num_frames", "joint_names", "timestamps_s"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                custom.mismatch = name
                ground_animated_crowd(scene, episode, crowd, backend=custom)
