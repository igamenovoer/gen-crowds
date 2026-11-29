"""Unit tests for C++20 clearance-aware multi-surface A* and corner-offset funnel pathfinding."""

import math
import unittest

import numpy as np

import gen_crowds as gc


class NavMeshPathfindingTests(unittest.TestCase):
    def test_island_detour_and_sharp_corner_maintain_continuous_clearance(self) -> None:
        ext = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        holes = [[(4.0, 3.0), (8.0, 3.0), (8.0, 7.0), (4.0, 7.0)]]
        scene = gc.bake_from_polygons("courtyard", ext, holes, elevation_z=0.0).to_nav_scene()

        radius = 0.35
        detour = scene.find_path(
            (2.0, 5.0, 0.0), "courtyard", (10.0, 5.0, 0.0), "courtyard", planning_radius_m=radius
        )
        self.assertTrue(detour.found)
        self.assertGreaterEqual(len(detour.waypoints_xyz), 3)
        self.assertGreater(detour.total_cost, 8.0)
        for a, b in zip(detour.waypoints_xyz, detour.waypoints_xyz[1:], strict=False):
            clr = scene.segment_clearance(a, b, surface_id="courtyard")
            self.assertGreaterEqual(clr, radius - 2e-3)

        # Sharp 90-degree corner bend around (4, 3).
        bend = scene.find_path(
            (2.0, 5.0, 0.0), "courtyard", (6.0, 1.5, 0.0), "courtyard", planning_radius_m=radius
        )
        self.assertTrue(bend.found)
        for a, b in zip(bend.waypoints_xyz, bend.waypoints_xyz[1:], strict=False):
            clr = scene.segment_clearance(a, b, surface_id="courtyard")
            self.assertGreaterEqual(clr, radius - 2e-3)

        # Zero-radius topological query works and auto-resolves empty surface strings.
        topo = scene.find_path((2.0, 5.0, 0.0), "", (10.0, 5.0, 0.0), "", planning_radius_m=0.0)
        self.assertTrue(topo.found)
        self.assertGreaterEqual(len(topo.waypoints_xyz), 3)

    def test_doorway_aperture_filtering_selects_passable_and_rejects_narrow_gap(self) -> None:
        ext = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.2), (6.0, 2.2), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.4), (6.0, 6.4), (6.0, 6.0), (5.0, 6.0), (5.0, 6.4), (0.0, 6.4),
        ]
        pillar = [(5.0, 3.4), (6.0, 3.4), (6.0, 5.45), (5.0, 5.45)]
        scene = gc.bake_from_polygons(
            "two_rooms",
            ext,
            [pillar],
            detect_bottlenecks_max_width_m=1.60,
            bottleneck_planning_radius_m=0.35,
        ).to_nav_scene()

        # North-to-north query: r=0.35 m rejects 0.55 m north gap and uses 1.20 m south doorway.
        r35 = scene.find_path(
            (2.0, 5.7, 0.0), "two_rooms", (9.0, 5.7, 0.0), "two_rooms", planning_radius_m=0.35
        )
        self.assertTrue(r35.found)
        self.assertTrue(any(wp[1] < 4.0 for wp in r35.waypoints_xyz))
        self.assertGreaterEqual(len(r35.bottleneck_ids), 1)
        for a, b in zip(r35.waypoints_xyz, r35.waypoints_xyz[1:], strict=False):
            self.assertGreaterEqual(scene.segment_clearance(a, b, surface_id="two_rooms"), 0.35 - 2e-3)

        # Without bottleneck-impassable restriction, r=0.20 m fits the shorter 0.55 m north gap.
        open_scene = gc.bake_from_polygons("two_rooms", ext, [pillar]).to_nav_scene()
        r20 = open_scene.find_path(
            (2.0, 5.7, 0.0), "two_rooms", (9.0, 5.7, 0.0), "two_rooms", planning_radius_m=0.20
        )
        self.assertTrue(r20.found)
        self.assertTrue(all(wp[1] > 4.5 for wp in r20.waypoints_xyz))
        self.assertLess(r20.total_cost, r35.total_cost)

        # At r=0.65 m (> 1.20 / 2), both passages are impassable -> found=False.
        r65 = open_scene.find_path(
            (2.0, 5.7, 0.0), "two_rooms", (9.0, 5.7, 0.0), "two_rooms", planning_radius_m=0.65
        )
        self.assertFalse(r65.found)
        self.assertEqual(r65.waypoints_xyz, ())
        self.assertEqual(r65.total_cost, 0.0)

    def test_multi_surface_portal_cost_and_role_permissions(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("lower", 0.0, 0.0, 14.0, 8.0, z=0.0)
            .add_box_surface("upper", 0.0, 0.0, 14.0, 8.0, z=3.0)
            .add_portal(
                "staff_lift",
                from_surface="lower",
                to_surface="upper",
                from_point_xyz=(2.0, 4.0, 0.0),
                to_point_xyz=(2.0, 4.0, 3.0),
                width_m=1.2,
                allowed_roles=("staff",),
            )
            .add_portal(
                "public_stair",
                from_surface="lower",
                to_surface="upper",
                from_point_xyz=(12.0, 4.0, 0.0),
                to_point_xyz=(12.0, 4.0, 3.0),
                width_m=1.6,
            )
            .build()
        )

        staff = scene.find_path(
            (1.5, 4.0, 0.0), "lower", (2.5, 4.0, 3.0), "upper", role="staff", planning_radius_m=0.35
        )
        visitor = scene.find_path(
            (1.5, 4.0, 0.0), "lower", (2.5, 4.0, 3.0), "upper", role="visitor", planning_radius_m=0.35
        )
        self.assertTrue(staff.found and visitor.found)
        self.assertEqual(staff.portal_ids, ("staff_lift",))
        self.assertEqual(visitor.portal_ids, ("public_stair",))
        self.assertGreater(visitor.total_cost, staff.total_cost)

    def test_rejects_invalid_planning_radius_and_handles_unreachable_cleanly(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("a", 0.0, 0.0, 5.0, 5.0, z=0.0)
            .add_box_surface("b", 10.0, 0.0, 15.0, 5.0, z=0.0)
            .build()
        )
        with self.assertRaises(ValueError):
            scene.find_path((1.0, 1.0, 0.0), "a", (4.0, 4.0, 0.0), "a", planning_radius_m=-0.1)
        with self.assertRaises(ValueError):
            scene.find_path((1.0, 1.0, 0.0), "a", (4.0, 4.0, 0.0), "a", planning_radius_m=math.nan)

        unreach = scene.find_path((1.0, 1.0, 0.0), "a", (12.0, 2.0, 0.0), "b", planning_radius_m=0.35)
        self.assertFalse(unreach.found)
        self.assertEqual(unreach.waypoints_xyz, ())
        self.assertEqual(unreach.portal_ids, ())
        self.assertEqual(unreach.bottleneck_ids, ())
        self.assertEqual(unreach.total_cost, 0.0)

        # Off-surface goal returns found=False without raising.
        off = scene.find_path((1.0, 1.0, 0.0), "a", (99.0, 99.0, 0.0), "a", planning_radius_m=0.35)
        self.assertFalse(off.found)

    def test_sloped_ramp_path_grounds_waypoints_to_3d_surface(self) -> None:
        verts = np.array(
            [
                [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 6.0, 0.0], [0.0, 6.0, 0.0],
                [10.0, 1.0, 0.0], [16.0, 1.0, 1.8], [16.0, 5.0, 1.8], [10.0, 5.0, 0.0],
            ],
            dtype=np.float64,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
        scene = gc.bake_from_triangles("plaza_ramp", verts, tris).to_nav_scene()
        res = scene.find_path(
            (4.0, 3.0, 0.0), "plaza_ramp", (15.0, 3.0, 1.5), "plaza_ramp", planning_radius_m=0.35
        )
        self.assertTrue(res.found)
        self.assertGreaterEqual(len(res.waypoints_xyz), 3)
        for wp in res.waypoints_xyz:
            loc = scene.locate_surface(wp, preferred_surface_id="plaza_ramp")
            self.assertTrue(loc.on_surface)
            self.assertAlmostEqual(wp[2], loc.elevation_z, places=3)
