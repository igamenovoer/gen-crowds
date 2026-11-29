"""End-to-end integration tests for offline prep, canonical NavScene IO, and Simulation compatibility."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

import gen_crowds as gc


class CanonicalNavSceneIntegrationTests(unittest.TestCase):
    def test_island_prep_roundtrip_and_simulation(self) -> None:
        ext = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        holes = [[(4.0, 3.0), (8.0, 3.0), (8.0, 7.0), (4.0, 7.0)]]
        batch = gc.prep.bake_from_polygons("courtyard", ext, holes, elevation_z=0.0)

        builder = gc.NavSceneBuilder()
        batch.add_to_builder(builder)
        builder.add_place(
            "south_bench",
            (6.0, 1.5, 0.0),
            radius_m=0.5,
            gaze_target_xyz=(6.0, 5.0, 1.4),  # Statue inside the island hole
            dwell_range_s=(1.5, 3.0),
            action_tags=("observe_statue",),
        )
        scene = builder.build()

        with tempfile.TemporaryDirectory() as tmp:
            path = scene.save(Path(tmp) / "courtyard.navscene.json")
            reloaded = gc.NavScene.load(path)
            self.assertEqual(reloaded.fingerprint, scene.fingerprint)

            avatar = gc.AvatarSpec(
                avatar_id="visitor-1",
                start_xyz=(2.0, 1.5, 0.0),
                profile=gc.AvatarProfile(preferred_speed_mps=1.1, role="visitor"),
                mind=gc.GoalQueueMind([gc.GoToPlace("south_bench", dwell_s=1.0)]),
            )
            trace = gc.Simulation(reloaded, [avatar], seed=7).run(5.0)
            self.assertEqual(trace.avatars["visitor-1"].surface_ids[-1], "courtyard")
            self.assertGreater(float(trace.audit.min_wall_clearance_m), 1.0)

    def test_two_room_doorway_prep_bottleneck_roundtrip_and_simulation(self) -> None:
        two_room = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.4), (6.0, 2.4), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.0), (6.0, 6.0), (6.0, 3.6), (5.0, 3.6), (5.0, 6.0), (0.0, 6.0),
        ]
        batch = gc.prep.bake_from_polygons(
            "hall",
            two_room,
            detect_bottlenecks_max_width_m=1.60,
            bottleneck_planning_radius_m=0.35,
        )
        builder = gc.NavSceneBuilder()
        batch.add_to_builder(builder)
        builder.add_place("east_goal", (9.0, 3.0, 0.0), radius_m=0.5)
        scene = builder.build()

        with tempfile.TemporaryDirectory() as tmp:
            path = scene.save(Path(tmp) / "two_room.navscene.json")
            reloaded = gc.NavScene.load(path)
            self.assertEqual(reloaded.fingerprint, scene.fingerprint)
            self.assertEqual(len(reloaded.bottlenecks), 1)
            bn = reloaded.get_bottleneck(reloaded.bottleneck_ids[0])
            self.assertAlmostEqual(bn.width_m, 1.20, places=4)
            self.assertEqual(bn.lane_capacity, 1)

            avatar = gc.AvatarSpec(
                avatar_id="walker-1",
                start_xyz=(2.0, 3.0, 0.0),
                profile=gc.AvatarProfile(preferred_speed_mps=1.2),
                mind=gc.GoalQueueMind([gc.GoToPlace("east_goal", dwell_s=0.5)]),
            )
            trace = gc.Simulation(reloaded, [avatar], seed=19).run(8.0)
            self.assertGreater(float(trace.avatars["walker-1"].positions_xyz[-1, 0]), 8.0)
            self.assertGreater(float(trace.audit.min_wall_clearance_m), 0.55)

    def test_multi_patch_sloped_two_level_triangle_mesh_prep_and_simulation(self) -> None:
        # Synthetic two-level mesh:
        # Lower level: two unwelded patches with a T-junction at x=6 (z=0.0) + duplicate triangle.
        # Upper overlapping balcony directly above [0, 6] x [0, 6] at z=3.0.
        verts = np.array(
            [
                # Lower patch A: [0, 6] x [0, 6] @ z=0
                [0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [6.0, 6.0, 0.0], [0.0, 6.0, 0.0],
                # Lower patch B1: [6, 12] x [0, 3] @ z=0 (mildly sloped up to z=0.3 at x=12)
                [6.0, 0.0, 0.0], [12.0, 0.0, 0.3], [12.0, 3.0, 0.3], [6.0, 3.0, 0.0],
                # Lower patch B2: [6, 12] x [3, 6] @ z=0..0.3
                [6.0, 3.0, 0.0], [12.0, 3.0, 0.3], [12.0, 6.0, 0.3], [6.0, 6.0, 0.0],
                # Upper balcony directly overhead: [0, 6] x [0, 6] @ z=3.0
                [0.0, 0.0, 3.0], [6.0, 0.0, 3.0], [6.0, 6.0, 3.0], [0.0, 6.0, 3.0],
            ],
            dtype=np.float64,
        )
        tris = np.array(
            [
                [0, 1, 2], [0, 2, 3], [0, 1, 2],  # duplicate
                [4, 5, 6], [4, 6, 7],
                [8, 9, 10], [8, 10, 11],
                [12, 13, 14], [12, 14, 15],
            ],
            dtype=np.int32,
        )
        batch = gc.prep.bake_from_triangles("pavilion", verts, tris)
        self.assertEqual(len(batch.surfaces), 2)
        self.assertEqual(batch.report.duplicate_triangles_dropped, 1)
        self.assertGreaterEqual(batch.report.t_junction_splits, 1)

        lower_id = batch.surfaces[0].surface_id
        upper_id = batch.surfaces[1].surface_id

        builder = gc.NavSceneBuilder()
        batch.add_to_builder(builder)
        builder.add_portal(
            "stairs_link",
            from_surface=lower_id,
            to_surface=upper_id,
            from_point_xyz=(10.0, 3.0, 0.2),
            to_point_xyz=(5.0, 3.0, 3.0),
            kind="stairs",
            width_m=1.6,
            geometry_mode="off_mesh_link",
            lane_capacity=1,
        )
        builder.add_place(
            "balcony_view",
            (3.0, 3.0, 3.0),
            surface_id=upper_id,
            radius_m=0.6,
            queue_anchor_xyz=(4.0, 3.0, 3.0),
            queue_direction_xy=(1.0, 0.0),
            gaze_target_xyz=(15.0, 3.0, 2.0),
            dwell_range_s=(1.0, 2.0),
            action_tags=("view_plaza",),
        )
        scene = builder.build()

        with tempfile.TemporaryDirectory() as tmp:
            path = scene.save(Path(tmp) / "pavilion.navscene.json")
            reloaded = gc.NavScene.load(path)
            self.assertEqual(reloaded.fingerprint, scene.fingerprint)

            # Seam point (6, 3, 0) on lower surface must have ~3.0 m wall clearance (T-junction stitched).
            self.assertAlmostEqual(
                reloaded.query_clearance((6.0, 3.0, 0.0), surface_id=lower_id).signed_clearance_m,
                3.0,
                places=4,
            )

            avatar = gc.AvatarSpec(
                avatar_id="climber-1",
                start_xyz=(8.0, 3.0, 0.1),
                start_surface_id=lower_id,
                profile=gc.AvatarProfile(preferred_speed_mps=1.4),
                mind=gc.GoalQueueMind([gc.GoToPlace("balcony_view", dwell_s=1.0)]),
            )
            trace = gc.Simulation(reloaded, [avatar], seed=99).run(10.0)
            self.assertEqual(trace.avatars["climber-1"].surface_ids[0], lower_id)
            self.assertEqual(trace.avatars["climber-1"].surface_ids[-1], upper_id)
            self.assertAlmostEqual(float(trace.avatars["climber-1"].positions_xyz[-1, 2]), 3.0, places=3)

    def test_packaging_hygiene_no_cpp_headers_in_python_package(self) -> None:
        pkg_root = Path(gc.__file__).resolve().parent
        leaked = [
            p for p in pkg_root.rglob("*") if p.suffix in {".hpp", ".h", ".cpp", ".cc", ".cxx"}
        ]
        self.assertEqual(leaked, [])
