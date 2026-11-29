"""Unit tests for NavSceneBuilder, NavScene queries, bottlenecks, affordances, and JSON v1 IO."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import gen_crowds as gc


class NavSceneBuilderTests(unittest.TestCase):
    def _build_two_level_scene(self) -> gc.NavScene:
        return (
            gc.NavSceneBuilder()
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
                geometry_mode="off_mesh_link",
                lane_capacity=1,
                staging_points_xyz=((11.0, 5.0, 0.0), (15.0, 5.0, 0.85)),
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
            .add_bottleneck(
                "west_gate",
                surface_id="plaza",
                cross_section_xyz=((2.0, 4.4, 0.0), (2.0, 5.6, 0.0)),
                kind="doorway",
                lane_capacity=1,
                staging_points_xyz=((1.0, 5.0, 0.0), (3.0, 5.0, 0.0)),
            )
            .add_place(
                "kiosk",
                (4.0, 5.0, 0.0),
                radius_m=0.8,
                capacity=2,
                gaze_target_xyz=(4.0, 12.0, 1.5),  # off-mesh gaze target allowed!
                queue_anchor_xyz=(3.0, 5.0, 0.0),
                queue_direction_xy=(-1.0, 0.0),
                dwell_range_s=(3.0, 7.0),
                action_tags=("queue_service", "observe_kiosk"),
            )
            .add_place("bandstand", (17.0, 5.0, 0.85), radius_m=0.8, capacity=1)
            .build()
        )

    def test_multi_level_scene_queries_clearances_and_permissions(self) -> None:
        scene = self._build_two_level_scene()
        self.assertEqual(scene.surface_ids, ("plaza", "stage"))
        self.assertEqual(scene.portal_ids, ("ramp", "stair"))
        self.assertEqual(scene.bottleneck_ids, ("west_gate",))

        kiosk = scene.get_place("kiosk")
        self.assertEqual(kiosk.surface_id, "plaza")
        self.assertEqual(kiosk.gaze_target_xyz, (4.0, 12.0, 1.5))
        self.assertEqual(kiosk.queue_anchor_xyz, (3.0, 5.0, 0.0))
        self.assertEqual(kiosk.queue_direction_xy, (-1.0, 0.0))
        self.assertEqual(kiosk.dwell_range_s, (3.0, 7.0))
        self.assertEqual(kiosk.action_tags, ("queue_service", "observe_kiosk"))
        self.assertEqual(scene.get_place("bandstand").surface_id, "stage")

        bn = scene.get_bottleneck("west_gate")
        self.assertAlmostEqual(bn.width_m, 1.2, places=6)
        self.assertEqual(bn.lane_capacity, 1)

        self.assertTrue(scene.can_traverse_portal("ramp", "plaza", "stage", role="performer"))
        self.assertFalse(scene.can_traverse_portal("ramp", "plaza", "stage", role="visitor"))
        self.assertFalse(scene.can_traverse_portal("stair", "plaza", "stage", role="performer"))

        loc = scene.locate_surface((2.0, 3.0, 0.1))
        self.assertTrue(loc.on_surface)
        self.assertEqual(loc.surface_id, "plaza")
        self.assertEqual(loc.polygon_index, 0)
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

    def test_convex_surface_metadata_and_precomputed_edge_clearances(self) -> None:
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 1.2, 0.0],
                [0.0, 1.2, 0.0],
                [8.0, 0.0, 0.0],
                [8.0, 1.2, 0.0],
            ],
            dtype=np.float64,
        )
        scene = (
            gc.NavSceneBuilder()
            .add_convex_surface(
                "corridor",
                verts,
                [
                    gc.ConvexPolygon((0, 1, 2, 3), area_tag="hall", traversal_cost=1.1),
                    gc.ConvexPolygon((1, 4, 5, 2), area_tag="hall", traversal_cost=1.1),
                ],
            )
            .build()
        )
        self.assertEqual(scene.surface_polygon_count("corridor"), 2)
        self.assertEqual(scene.surface_boundary_edge_count("corridor"), 6)
        self.assertAlmostEqual(scene.surface_polygon_slope_deg("corridor", 0), 0.0, places=6)
        self.assertEqual(scene.surface_polygon_plane_normal("corridor", 0), (0.0, 0.0, 1.0))

        neighbors = scene.surface_polygon_neighbors("corridor", 0)
        edge_clrs = scene.surface_polygon_edge_clearances("corridor", 0)
        shared_idx = neighbors.index(1)
        self.assertAlmostEqual(edge_clrs[shared_idx], 0.6, places=6)
        self.assertEqual(scene.surface_vertex_clearances("corridor"), (0.0,) * 6)

    def test_rejects_malformed_geometry_and_strict_invariants(self) -> None:
        with self.assertRaises(ValueError):
            gc.NavSceneBuilder().build()

        with self.assertRaises(ValueError):
            gc.NavSceneBuilder().add_surface(
                "nan_surf",
                np.array([[0.0, 0.0, math.nan], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                np.array([[0, 1, 2]], dtype=np.int32),
            )

        with self.assertRaises(ValueError):
            gc.NavSceneBuilder().add_surface(
                "oob",
                np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                np.array([[0, 1, 5]], dtype=np.int32),
            )

        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_surface(
                    "deg",
                    np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                    np.array([[0, 1, 2]], dtype=np.int32),
                )
                .build()
            )

        # Concave polygon rejected.
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_convex_surface(
                    "concave",
                    np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [2, 1, 0], [0, 4, 0]], dtype=float),
                    [(0, 1, 2, 3, 4)],
                )
                .build()
            )

        # XY-overlapping polygons within one ConvexNavSurface rejected (ADR-0001).
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_convex_surface(
                    "stacked",
                    np.array(
                        [
                            [0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0],
                            [1, 1, 3], [5, 1, 3], [5, 5, 3], [1, 5, 3],
                        ],
                        dtype=float,
                    ),
                    [(0, 1, 2, 3), (4, 5, 6, 7)],
                )
                .build()
            )

        # Duplicate surface id rejected.
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
            )

        # Unknown portal surface rejected.
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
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

        # Identical-surface portal rejected (ADR-0002).
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_portal(
                    "self_portal",
                    from_surface="floor",
                    to_surface="floor",
                    from_point_xyz=(2.0, 2.5, 0.0),
                    to_point_xyz=(3.0, 2.5, 0.0),
                )
            )

        # Unknown bottleneck surface rejected.
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_bottleneck(
                    "bad_bn",
                    surface_id="missing",
                    cross_section_xyz=((2.0, 0.0, 0.0), (2.0, 1.2, 0.0)),
                )
                .build()
            )

        # Off-mesh Place position_xyz rejected.
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_place("off_mesh", (10.0, 10.0, 0.0))
                .build()
            )

        # Off-mesh Place queue_anchor_xyz rejected.
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_place("bad_q", (2.5, 2.5, 0.0), queue_anchor_xyz=(-1.0, 2.5, 0.0))
                .build()
            )

        # Inverted dwell_range_s rejected.
        with self.assertRaises(ValueError):
            (
                gc.NavSceneBuilder()
                .add_box_surface("floor", 0.0, 0.0, 5.0, 5.0)
                .add_place("bad_dwell", (2.5, 2.5, 0.0), dwell_range_s=(5.0, 2.0))
            )

    def test_json_v1_round_trip_and_fingerprint_verification(self) -> None:
        scene = self._build_two_level_scene()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two_level.navscene.json"
            scene.save(path)
            reloaded = gc.NavScene.load(path)

            self.assertEqual(reloaded.fingerprint, scene.fingerprint)
            self.assertTrue(reloaded.fingerprint.startswith("sha256:"))
            self.assertEqual(reloaded.surface_ids, scene.surface_ids)
            self.assertEqual(reloaded.portal_ids, scene.portal_ids)
            self.assertEqual(reloaded.bottleneck_ids, scene.bottleneck_ids)
            self.assertEqual(reloaded.place_ids, scene.place_ids)
            self.assertEqual(reloaded.get_place("kiosk"), scene.get_place("kiosk"))
            orig_bn = scene.get_bottleneck("west_gate")
            reloaded_bn = reloaded.get_bottleneck("west_gate")
            self.assertEqual(reloaded_bn.bottleneck_id, orig_bn.bottleneck_id)
            self.assertEqual(reloaded_bn.surface_id, orig_bn.surface_id)
            self.assertEqual(reloaded_bn.cross_section_xyz, orig_bn.cross_section_xyz)
            self.assertAlmostEqual(reloaded_bn.width_m, orig_bn.width_m, places=9)
            self.assertEqual(reloaded_bn.lane_capacity, orig_bn.lane_capacity)
            self.assertEqual(reloaded_bn.staging_points_xyz, orig_bn.staging_points_xyz)
            self.assertEqual(reloaded.get_portal("ramp"), scene.get_portal("ramp"))
            self.assertEqual(
                reloaded.locate_surface((2.0, 3.0, 0.1)),
                scene.locate_surface((2.0, 3.0, 0.1)),
            )
            self.assertAlmostEqual(
                reloaded.query_clearance((2.0, 3.0, 0.0), surface_id="plaza").signed_clearance_m,
                scene.query_clearance((2.0, 3.0, 0.0), surface_id="plaza").signed_clearance_m,
                places=9,
            )

            # Tamper with file -> default verify_fingerprint=True must fail fast.
            data = json.loads(path.read_text(encoding="utf-8"))
            data["portals"][0]["allowed"] = False
            tampered = Path(tmp) / "tampered.navscene.json"
            tampered.write_text(json.dumps(data, indent=2), encoding="utf-8")

            with self.assertRaises(ValueError):
                gc.NavScene.load(tampered)

            # Explicit opt-out verify_fingerprint=False allows loading hand-edited files and re-hashes cleanly.
            edited = gc.NavScene.load(tampered, verify_fingerprint=False)
            self.assertNotEqual(edited.fingerprint, scene.fingerprint)
            self.assertFalse(edited.get_portal("ramp").allowed)

            # Unsupported schema version rejected.
            bad_ver = dict(data)
            bad_ver["schema_version"] = 99
            bad_ver_path = Path(tmp) / "bad_ver.navscene.json"
            bad_ver_path.write_text(json.dumps(bad_ver), encoding="utf-8")
            with self.assertRaises(ValueError):
                gc.NavScene.load(bad_ver_path, verify_fingerprint=False)

            # Corrupted JSON rejected.
            corrupt = Path(tmp) / "corrupt.navscene.json"
            corrupt.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                gc.NavScene.load(corrupt)
