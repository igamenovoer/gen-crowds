"""Unit tests for SceneBuilder, Scene queries, and portal permissions."""

import math
import unittest

import numpy as np

import gen_crowds as gc


class SceneBuilderTests(unittest.TestCase):
    def _build_two_level_scene(self) -> gc.Scene:
        return (
            gc.SceneBuilder()
            .add_box_surface("plaza", 0.0, 0.0, 12.0, 10.0, z=0.0, tags={"level": "ground"})
            .add_box_surface("stage", 14.0, 2.0, 20.0, 8.0, z=0.85, tags={"level": "upper"})
            .add_portal(
                "ramp",
                from_surface="plaza",
                to_surface="stage",
                from_point_xyz=(12.0, 5.0, 0.0),
                to_point_xyz=(14.0, 5.0, 0.85),
                kind="ramp",
                width_m=1.8,
                bidirectional=True,
                allowed=True,
                allowed_roles=("performer",),
            )
            .add_portal(
                "stair",
                from_surface="plaza",
                to_surface="stage",
                from_point_xyz=(12.0, 3.0, 0.0),
                to_point_xyz=(14.0, 3.0, 0.85),
                kind="stairs",
                width_m=1.5,
                allowed=False,
            )
            .add_place(
                "kiosk",
                (4.0, 5.0, 0.0),
                radius_m=0.8,
                capacity=2,
                gaze_target_xyz=(4.0, 8.0, 1.2),
            )
            .add_place("bandstand", (17.0, 5.0, 0.85), radius_m=0.8, capacity=1)
            .build()
        )

    def test_multi_level_scene_queries_and_permissions(self) -> None:
        scene = self._build_two_level_scene()
        self.assertEqual(scene.surface_ids, ("plaza", "stage"))
        self.assertEqual(scene.portal_ids, ("ramp", "stair"))
        self.assertEqual(scene.get_place("kiosk").surface_id, "plaza")
        self.assertEqual(scene.get_place("bandstand").surface_id, "stage")

        self.assertTrue(scene.can_traverse_portal("ramp", "plaza", "stage", role="performer"))
        self.assertFalse(scene.can_traverse_portal("ramp", "plaza", "stage", role="visitor"))
        self.assertFalse(scene.can_traverse_portal("stair", "plaza", "stage", role="performer"))

        loc = scene.locate_surface((2.0, 3.0, 0.1))
        self.assertTrue(loc.on_surface)
        self.assertEqual(loc.surface_id, "plaza")
        self.assertAlmostEqual(loc.elevation_z, 0.0, places=6)

        clr_in = scene.query_clearance((2.0, 3.0, 0.0), surface_id="plaza")
        self.assertTrue(clr_in.inside)
        self.assertAlmostEqual(clr_in.signed_clearance_m, 2.0, places=6)

        clr_out = scene.query_clearance((-1.25, 5.0, 0.0), surface_id="plaza")
        self.assertFalse(clr_out.inside)
        self.assertAlmostEqual(clr_out.signed_clearance_m, -1.25, places=6)

        self.assertAlmostEqual(
            scene.segment_clearance((2.0, 2.0, 0.0), (10.0, 2.0, 0.0), surface_id="plaza"),
            2.0,
            places=6,
        )

    def test_rejects_malformed_geometry_and_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            gc.SceneBuilder().build()

        with self.assertRaises(ValueError):
            gc.SceneBuilder().add_surface(
                "nan_surf",
                np.array([[0.0, 0.0, math.nan], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                np.array([[0, 1, 2]], dtype=np.int32),
            )

        with self.assertRaises(ValueError):
            gc.SceneBuilder().add_surface(
                "oob",
                np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                np.array([[0, 1, 5]], dtype=np.int32),
            )

        with self.assertRaises(ValueError):
            (
                gc.SceneBuilder()
                .add_surface(
                    "deg",
                    np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                    np.array([[0, 1, 2]], dtype=np.int32),
                )
                .build()
            )

        with self.assertRaises(ValueError):
            (
                gc.SceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
            )

        with self.assertRaises(ValueError):
            (
                gc.SceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_portal(
                    "bad_portal",
                    from_surface="floor",
                    to_surface="missing_surface",
                    from_point_xyz=(5.0, 2.5, 0.0),
                    to_point_xyz=(6.0, 2.5, 0.0),
                )
                .build()
            )
