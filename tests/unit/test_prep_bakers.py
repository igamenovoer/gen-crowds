"""Unit tests for gen_crowds.prep offline triangle/polygon bakers and bottleneck detection."""

import unittest

import numpy as np

import gen_crowds as gc


class PrepBakersTests(unittest.TestCase):
    def test_compresses_densely_tessellated_unwelded_multi_patch_floor(self) -> None:
        # Build a 10x10 flat floor split into 100 unwelded quads (200 triangles, 400 raw vertices).
        verts: list[list[float]] = []
        tris: list[list[int]] = []
        for ix in range(10):
            for iy in range(10):
                base = len(verts)
                x0, x1 = float(ix), float(ix + 1)
                y0, y1 = float(iy), float(iy + 1)
                verts.extend(
                    [
                        [x0, y0, 0.0],
                        [x1, y0, 0.0],
                        [x1, y1, 0.0],
                        [x0, y1, 0.0],
                    ]
                )
                tris.append([base, base + 1, base + 2])
                tris.append([base, base + 2, base + 3])

        # Add one degenerate zero-area sliver triangle and one duplicate triangle.
        tris.append([0, 1, 2])
        tris.append([0, 0, 1])

        batch = gc.prep.bake_from_triangles(
            "plaza",
            np.asarray(verts, dtype=np.float64),
            np.asarray(tris, dtype=np.int32),
        )
        self.assertEqual(batch.report.input_triangles, 202)
        self.assertEqual(batch.report.welded_vertices, 121)  # 11x11 welded grid
        self.assertEqual(batch.report.dropped_degenerate_triangles, 1)
        self.assertEqual(batch.report.duplicate_triangles_dropped, 1)
        self.assertEqual(batch.report.output_surfaces, 1)
        self.assertLess(batch.report.output_polygons, 30)

        scene = batch.to_nav_scene()
        clr_center = scene.query_clearance((5.0, 5.0, 0.0), surface_id="plaza")
        self.assertTrue(clr_center.inside)
        self.assertAlmostEqual(clr_center.signed_clearance_m, 5.0, places=5)
        clr_edge = scene.query_clearance((1.5, 5.0, 0.0), surface_id="plaza")
        self.assertAlmostEqual(clr_edge.signed_clearance_m, 1.5, places=5)

    def test_t_junction_seam_stitching_and_toggle(self) -> None:
        raw_verts = np.array(
            [
                # Patch A: [0, 6] x [0, 6] (single edge at x=6)
                [0.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [6.0, 6.0, 0.0],
                [0.0, 6.0, 0.0],
                # Patch B1: [6, 12] x [0, 3]
                [6.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [12.0, 3.0, 0.0],
                [6.0, 3.0, 0.0],
                # Patch B2: [6, 12] x [3, 6]
                [6.0, 3.0, 0.0],
                [12.0, 3.0, 0.0],
                [12.0, 6.0, 0.0],
                [6.0, 6.0, 0.0],
            ],
            dtype=np.float64,
        )
        raw_tris = np.array(
            [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [8, 9, 10], [8, 10, 11]],
            dtype=np.int32,
        )
        batch_fixed = gc.bake_from_triangles("stitched", raw_verts, raw_tris)
        self.assertGreaterEqual(batch_fixed.report.t_junction_splits, 1)
        scene_fixed = batch_fixed.to_nav_scene()
        self.assertAlmostEqual(
            scene_fixed.query_clearance((6.0, 3.0, 0.0), surface_id="stitched").signed_clearance_m,
            3.0,
            places=5,
        )

        # With fix_t_junctions=False, no T-junction splits occur.
        batch_unfixed = gc.bake_from_triangles(
            "unfixed", raw_verts, raw_tris, config=gc.PrepConfig(fix_t_junctions=False)
        )
        self.assertEqual(batch_unfixed.report.t_junction_splits, 0)

    def test_vertically_stacked_floors_split_into_separate_25d_surfaces(self) -> None:
        verts = np.array(
            [
                [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 8.0, 0.0], [0.0, 8.0, 0.0],
                [0.0, 0.0, 3.0], [10.0, 0.0, 3.0], [10.0, 8.0, 3.0], [0.0, 8.0, 3.0],
            ],
            dtype=np.float64,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
        batch = gc.bake_from_triangles("deck", verts, tris)
        self.assertEqual(len(batch.surfaces), 2)
        self.assertEqual(batch.report.output_surfaces, 2)

        scene = batch.to_nav_scene()
        low = scene.locate_surface((5.0, 4.0, 0.2))
        high = scene.locate_surface((5.0, 4.0, 2.8))
        self.assertTrue(low.on_surface and high.on_surface)
        self.assertNotEqual(low.surface_id, high.surface_id)
        self.assertAlmostEqual(low.elevation_z, 0.0, places=6)
        self.assertAlmostEqual(high.elevation_z, 3.0, places=6)
        self.assertAlmostEqual(
            scene.query_clearance((5.0, 4.0, 0.0), surface_id=low.surface_id).signed_clearance_m,
            4.0,
            places=5,
        )

    def test_island_hole_baking_via_earcut_and_exact_clearance(self) -> None:
        ext = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        holes = [[(4.0, 3.0), (8.0, 3.0), (8.0, 7.0), (4.0, 7.0)]]
        batch = gc.bake_from_polygons("plaza_island", ext, holes, elevation_z=0.0)
        self.assertEqual(batch.report.input_rings, 2)
        self.assertEqual(batch.report.output_surfaces, 1)
        self.assertEqual(batch.report.boundary_edges, 8)
        self.assertLessEqual(batch.report.output_polygons, 6)

        scene = batch.to_nav_scene()
        inside_hole = scene.query_clearance((6.0, 5.0, 0.0), surface_id="plaza_island")
        self.assertFalse(inside_hole.inside)
        self.assertAlmostEqual(inside_hole.signed_clearance_m, -2.0, places=6)

        near_island = scene.query_clearance((3.2, 5.0, 0.0), surface_id="plaza_island")
        self.assertTrue(near_island.inside)
        self.assertAlmostEqual(near_island.signed_clearance_m, 0.8, places=6)

    def test_doorway_bottleneck_detection_passable_and_impassable(self) -> None:
        two_room = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.4), (6.0, 2.4), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.0), (6.0, 6.0), (6.0, 3.6), (5.0, 3.6), (5.0, 6.0), (0.0, 6.0),
        ]
        batch = gc.bake_from_polygons(
            "two_room",
            two_room,
            detect_bottlenecks_max_width_m=1.60,
            bottleneck_planning_radius_m=0.35,
        )
        self.assertEqual(len(batch.bottlenecks), 1)
        bn = batch.bottlenecks[0]
        self.assertAlmostEqual(bn.width_m, 1.20, places=4)
        self.assertEqual(bn.lane_capacity, 1)
        self.assertTrue(bn.allowed)
        self.assertIsNotNone(bn.staging_points_xyz)

        scene = batch.to_nav_scene()
        self.assertEqual(scene.bottleneck_ids, (bn.bottleneck_id,))
        assert bn.staging_points_xyz is not None
        self.assertTrue(scene.locate_surface(bn.staging_points_xyz[0], preferred_surface_id="two_room").on_surface)
        self.assertTrue(scene.locate_surface(bn.staging_points_xyz[1], preferred_surface_id="two_room").on_surface)

        # Narrow 0.60 m doorway at planning_radius=0.35 m -> impassable (lane_capacity == 0, allowed == False).
        narrow = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.7), (6.0, 2.7), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.0), (6.0, 6.0), (6.0, 3.3), (5.0, 3.3), (5.0, 6.0), (0.0, 6.0),
        ]
        narrow_batch = gc.bake_from_polygons(
            "narrow_room",
            narrow,
            detect_bottlenecks_max_width_m=1.60,
            bottleneck_planning_radius_m=0.35,
        )
        self.assertEqual(len(narrow_batch.bottlenecks), 1)
        self.assertAlmostEqual(narrow_batch.bottlenecks[0].width_m, 0.60, places=4)
        self.assertEqual(narrow_batch.bottlenecks[0].lane_capacity, 0)
        self.assertFalse(narrow_batch.bottlenecks[0].allowed)

    def test_rejects_invalid_rings_and_degenerate_only_meshes(self) -> None:
        # Self-intersecting bowtie ring.
        with self.assertRaises(ValueError):
            gc.bake_from_polygons("bowtie", [(0, 0), (4, 4), (4, 0), (0, 4)])

        # Hole outside exterior.
        with self.assertRaises(ValueError):
            gc.bake_from_polygons(
                "bad_hole",
                [(0, 0), (4, 0), (4, 4), (0, 4)],
                [[(10, 10), (12, 10), (12, 12), (10, 12)]],
            )

        # Degenerate-only triangle mesh.
        with self.assertRaises(ValueError):
            gc.bake_from_triangles(
                "deg_only",
                np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                np.array([[0, 1, 2]], dtype=np.int32),
            )

    def test_bottleneck_min_width_filter_and_dense_sliver_hardening(self) -> None:
        # Two passages: 1.20 m main doorway and 0.20 m narrow curb crevice.
        ext = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.2), (6.0, 2.2), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.2), (6.0, 6.2), (6.0, 5.8), (5.0, 5.8), (5.0, 6.2), (0.0, 6.2),
        ]
        pillar = [(5.0, 3.4), (6.0, 3.4), (6.0, 5.6), (5.0, 5.6)]
        batch_all = gc.bake_from_polygons(
            "crevice_test",
            ext,
            [pillar],
            detect_bottlenecks_max_width_m=1.60,
            detect_bottlenecks_min_width_m=0.0,
        )
        self.assertEqual(len(batch_all.bottlenecks), 2)

        batch_filtered = gc.bake_from_polygons(
            "crevice_filtered",
            ext,
            [pillar],
            detect_bottlenecks_max_width_m=1.60,
            detect_bottlenecks_min_width_m=0.40,
        )
        self.assertEqual(len(batch_filtered.bottlenecks), 1)
        self.assertAlmostEqual(batch_filtered.bottlenecks[0].width_m, 1.20, places=3)

        # Dense multi-hole ring with closely spaced near-collinear boundary vertices compiles cleanly.
        dense_ext = [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)]
        dense_holes = [
            [(2.0 + i * 2.2, 3.0), (3.5 + i * 2.2, 3.0), (3.5 + i * 2.2, 3.00001), (3.5 + i * 2.2, 6.0), (2.0 + i * 2.2, 6.0)]
            for i in range(6)
        ]
        dense_batch = gc.bake_from_polygons("dense_holes", dense_ext, dense_holes)
        scene = dense_batch.to_nav_scene()
        self.assertGreater(scene.surface_polygon_count("dense_holes"), 6)

    def test_collinear_split_edge_json_roundtrip(self) -> None:
        import tempfile
        from pathlib import Path

        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.001, 1e-9, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 3.0, 0.0],
                [0.0, 3.0, 0.0],
            ],
            dtype=np.float64,
        )
        scene = (
            gc.NavSceneBuilder()
            .add_convex_surface("split_edge", verts, [gc.ConvexPolygon((0, 1, 2, 3, 4, 5))])
            .build()
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.navscene.json"
            scene.save(path)
            reloaded = gc.NavScene.load(path)
            self.assertEqual(reloaded.fingerprint, scene.fingerprint)
