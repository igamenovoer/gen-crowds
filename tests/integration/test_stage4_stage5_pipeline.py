"""Exercise terrain contact and localized recovery through the five public stages."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import gen_crowds as gc


def gallery_scene():
    hall = [
        (0, 0),
        (5, 0),
        (5, 3.3),
        (6, 3.3),
        (6, 0),
        (12, 0),
        (12, 8),
        (6, 8),
        (6, 4.7),
        (5, 4.7),
        (5, 8),
        (0, 8),
    ]
    pillar = [(7, 1), (8, 1), (8, 2), (7, 2)]
    builder = gc.NavSceneBuilder()
    floor = gc.bake_from_polygons("hall", hall, [pillar]).surfaces[0]
    # Share the hall's east edge with the ramp, and the ramp's top edge with the deck.
    east_low, east_high = sorted(
        np.flatnonzero(floor.vertices_xyz[:, 0] == 12),
        key=lambda i: floor.vertices_xyz[i, 1],
    )
    top_low = len(floor.vertices_xyz)
    vertices = np.vstack(
        (floor.vertices_xyz, [(18, 0, 1.2), (18, 8, 1.2), (21, 0, 1.2), (21, 8, 1.2)])
    )
    ramp = gc.ConvexPolygon((int(east_low), top_low, top_low + 1, int(east_high)))
    deck = gc.ConvexPolygon((top_low, top_low + 2, top_low + 3, top_low + 1))
    builder.add_convex_surface("hall", vertices, (*floor.polygons, ramp, deck))
    builder.add_bottleneck(
        "door", surface_id="hall", cross_section_xyz=((5.5, 3.3, 0), (5.5, 4.7, 0))
    )
    return builder.build()


def animate(scene, avatars, generator, duration):
    trace = gc.Simulation(
        scene, avatars, seed=1, config=gc.SimConfig(dt_s=0.1, steering="stub")
    ).run(duration)
    episode = gc.compile_crowd_episode(
        scene,
        trace,
        capabilities=generator.capabilities(),
        avatar_profiles={a.avatar_id: a.profile for a in avatars},
    )
    return episode, gc.synthesize_crowd_motion(episode, generator, seed=1)


class PlanarRig(gc.KinematicPreviewGenerator):
    """Model a backend that animates a 77-joint rig on its own flat floor."""

    def generate_window(self, request):
        track = super().generate_window(request)
        roots = track.root_positions_xyz.copy()
        joints = track.joint_world_positions_xyz.copy()
        joints[:, :, 2] -= roots[:, None, 2]
        roots[:, 2] = 0
        extra_count = 77 - track.num_joints
        extra_joints = np.repeat(joints[:, :1], extra_count, axis=1)
        extra_rotations = np.repeat(
            track.local_joint_rotations[:, :1], extra_count, axis=1
        )
        return replace(
            track,
            root_positions_xyz=roots,
            joint_world_positions_xyz=np.concatenate((joints, extra_joints), axis=1),
            local_joint_rotations=np.concatenate(
                (track.local_joint_rotations, extra_rotations), axis=1
            ),
            parent_indices=track.parent_indices + (0,) * extra_count,
            joint_names=track.joint_names
            + tuple(f"extra_{i}" for i in range(extra_count)),
        )


class LocalizedDrift(gc.KinematicPreviewGenerator):
    """Exercise the preview backend's lateral drift on a single generated window."""

    def __init__(self):
        options = dict(output_fps=10, max_window_duration_s=3, overlap_duration_s=0.2)
        super().__init__(synthetic_drift_m=0.28, **options)
        self.clean = gc.KinematicPreviewGenerator(**options)
        self.calls = []

    def generate_window(self, request):
        self.calls.append(
            (request.avatar_id, request.window_index, request.tightness_override)
        )
        if (request.avatar_id, request.window_index) == ("walker", 1):
            return super().generate_window(request)
        return self.clean.generate_window(request)


class Stage4Stage5PipelineTests(unittest.TestCase):
    def test_planar_rig_climbs_ramp_and_passes_joint_audit(self):
        scene = gallery_scene()
        avatar = gc.AvatarSpec(
            "climber",
            (3.5, 4, 0),
            mind=gc.GoalQueueMind(
                [
                    gc.GoToPoint((19, 4, 1.2), surface_id="hall", dwell_s=2),
                ]
            ),
        )
        generator = PlanarRig(output_fps=10, max_window_duration_s=4)
        episode, crowd = animate(scene, [avatar], generator, 19)
        track = crowd.tracks["climber"]
        self.assertEqual(track.num_joints, 77)
        np.testing.assert_array_equal(track.root_positions_xyz[:, 2], 0)
        grounded = gc.ground_animated_crowd(scene, episode, crowd)
        lifted = grounded.crowd.tracks["climber"]
        np.testing.assert_array_equal(
            lifted.root_positions_xyz[:, :2], track.root_positions_xyz[:, :2]
        )
        np.testing.assert_array_equal(
            lifted.local_joint_rotations, track.local_joint_rotations
        )
        heights = lifted.root_positions_xyz[:, 2]
        self.assertTrue(np.any((heights > 0.1) & (heights < 1.1)))
        self.assertAlmostEqual(heights[-1], 1.2)
        expected_z = np.clip((lifted.root_positions_xyz[:, 0] - 12) * 0.2, 0, 1.2)
        np.testing.assert_allclose(heights, expected_z, atol=1e-6)
        self.assertLessEqual(
            grounded.report.avatars["climber"].max_foot_penetration_m,
            gc.GroundingConfig().max_penetration_m + 1e-8,
        )
        audit = gc.audit_animated_crowd(scene, episode, grounded.crowd)
        self.assertTrue(audit.passed, audit.violations)

    def test_pairwise_collision_recovery_regenerates_only_drifting_window(self):
        scene = gallery_scene()
        avatars = [
            gc.AvatarSpec(name, (2, y, 0), mind=gc.GoalQueueMind([gc.Hold(10)]))
            for name, y in (("walker", 2), ("peer", 2.77))
        ]
        generator = LocalizedDrift()
        episode, crowd = animate(scene, avatars, generator, 7)
        # A persisted Stage 3 crowd carries stitched tracks and provenance only.
        with TemporaryDirectory() as tmp:
            path = gc.save_animated_crowd(crowd, Path(tmp) / "crowd.json")
            crowd = gc.load_animated_crowd(path)
        grounded = gc.ground_animated_crowd(scene, episode, crowd)
        generator.calls.clear()
        result = gc.verify_and_recover_crowd(scene, episode, crowd, generator)
        self.assertIn(
            "pairwise_collision", {v.kind for v in result.initial_audit.violations}
        )
        self.assertTrue(result.passed, result.final_audit.violations)
        self.assertEqual(generator.calls, [("walker", 1, "strict")])
        self.assertTrue(result.retake_history[0].accepted)
        np.testing.assert_array_equal(
            result.crowd.tracks["peer"].joint_world_positions_xyz,
            grounded.crowd.tracks["peer"].joint_world_positions_xyz,
        )

    def test_post_generation_modules_are_model_independent(self):
        package = Path(gc.__file__).resolve().parent
        for name in ("ground", "verify"):
            sources = sorted((package / name).rglob("*.py"))
            self.assertTrue(sources)
            for path in sources:
                source = path.read_text().lower()
                for dependency in (
                    "torch",
                    "cuda",
                    "kimodo",
                    "soma",
                    "pymomentum",
                    "smplx",
                ):
                    self.assertNotIn(dependency, source, str(path))


if __name__ == "__main__":
    unittest.main()
