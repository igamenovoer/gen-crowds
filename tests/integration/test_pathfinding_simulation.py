"""End-to-end integration tests for clearance-aware Simulation waypoint following."""

import math
import unittest

import gen_crowds as gc


class PathfindingSimulationIntegrationTests(unittest.TestCase):
    def test_avatar_navigates_around_island_hole_without_entering_obstacle(self) -> None:
        ext = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        holes = [[(4.0, 3.0), (8.0, 3.0), (8.0, 7.0), (4.0, 7.0)]]
        batch = gc.bake_from_polygons("courtyard", ext, holes, elevation_z=0.0)
        builder = gc.NavSceneBuilder()
        batch.add_to_builder(builder)
        builder.add_place("east_goal", (10.0, 5.0, 0.0), radius_m=0.6)
        scene = builder.build()

        avatar = gc.AvatarSpec(
            avatar_id="island-walker",
            start_xyz=(2.0, 5.0, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.2, planning_radius_m=0.35),
            mind=gc.GoalQueueMind([gc.GoToPlace("east_goal", dwell_s=1.0)]),
        )
        trace = gc.Simulation(
            scene, [avatar], seed=101, config=gc.SimConfig(dt_s=1.0 / 30.0, steering="stub")
        ).run(14.0)
        tr = trace.avatars["island-walker"]

        # Must reach east_goal and stay strictly inside walkable courtyard (positive wall clearance) on every tick.
        end_pos = tr.positions_xyz[-1]
        self.assertLessEqual(math.hypot(end_pos[0] - 10.0, end_pos[1] - 5.0), 0.7)
        self.assertGreater(float(tr.wall_clearances_m.min()), 0.05)
        self.assertIn("interact", [sp.mode for sp in tr.behavior_spans])

    def test_avatar_detours_through_120m_doorway_instead_of_055m_gap(self) -> None:
        ext = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.2), (6.0, 2.2), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.4), (6.0, 6.4), (6.0, 6.0), (5.0, 6.0), (5.0, 6.4), (0.0, 6.4),
        ]
        pillar = [(5.0, 3.4), (6.0, 3.4), (6.0, 5.45), (5.0, 5.45)]
        batch = gc.bake_from_polygons(
            "two_rooms",
            ext,
            [pillar],
            detect_bottlenecks_max_width_m=1.60,
            bottleneck_planning_radius_m=0.35,
        )
        builder = gc.NavSceneBuilder()
        batch.add_to_builder(builder)
        builder.add_place("east_north", (9.2, 5.5, 0.0), radius_m=0.6)
        scene = builder.build()

        avatar = gc.AvatarSpec(
            avatar_id="door-walker",
            start_xyz=(2.0, 5.5, 0.0),
            profile=gc.AvatarProfile(
                preferred_speed_mps=1.15, planning_radius_m=0.35, max_yaw_rate_rad_s=3.5
            ),
            mind=gc.GoalQueueMind([gc.GoToPlace("east_north", dwell_s=1.0)]),
        )
        trace = gc.Simulation(
            scene, [avatar], seed=202, config=gc.SimConfig(dt_s=1.0 / 30.0, steering="stub")
        ).run(18.0)
        tr = trace.avatars["door-walker"]

        end_pos = tr.positions_xyz[-1]
        self.assertLessEqual(math.hypot(end_pos[0] - 9.2, end_pos[1] - 5.5), 0.7)
        # Must dip south through y in [2.2, 3.4] doorway rather than squeezing through y in [5.45, 6.0].
        self.assertLess(float(tr.positions_xyz[:, 1].min()), 3.6)
        self.assertGreater(float(tr.wall_clearances_m.min()), 0.0)

    def test_multi_level_portal_navigation_grounds_elevations_across_levels(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("ground", 0.0, 0.0, 12.0, 8.0, z=0.0)
            .add_box_surface("balcony", 2.0, 1.0, 10.0, 7.0, z=3.0)
            .add_portal(
                "public_stair",
                from_surface="ground",
                to_surface="balcony",
                from_point_xyz=(1.0, 4.0, 0.0),
                to_point_xyz=(3.0, 4.0, 3.0),
                kind="stairs",
                geometry_mode="off_mesh_link",
                width_m=1.6,
            )
            .add_place("balcony_view", (8.5, 4.0, 3.0), radius_m=0.6, surface_id="balcony")
            .build()
        )
        avatar = gc.AvatarSpec(
            avatar_id="climber",
            start_xyz=(6.0, 2.0, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.2, planning_radius_m=0.35),
            mind=gc.GoalQueueMind([gc.GoToPlace("balcony_view", dwell_s=1.0)]),
        )
        trace = gc.Simulation(
            scene, [avatar], seed=303, config=gc.SimConfig(dt_s=1.0 / 30.0, steering="stub")
        ).run(18.0)
        tr = trace.avatars["climber"]

        self.assertEqual(tr.surface_ids[0], "ground")
        self.assertEqual(tr.surface_ids[-1], "balcony")
        self.assertAlmostEqual(float(tr.positions_xyz[-1, 2]), 3.0, places=3)
        self.assertIn("public_stair", tr.active_portal_ids)
        self.assertIn("interact", [sp.mode for sp in tr.behavior_spans])

    def test_on_mesh_seam_handoff_preserves_intermediate_obstacle_waypoints(self) -> None:
        west_ext = [(0.0, 0.0), (8.0, 0.0), (8.0, 10.0), (0.0, 10.0)]
        east_ext = [(8.0, 0.0), (20.0, 0.0), (20.0, 10.0), (8.0, 10.0)]
        east_hole = [[(11.5, 3.0), (15.5, 3.0), (15.5, 7.0), (11.5, 7.0)]]
        west_batch = gc.bake_from_polygons("west_hall", west_ext, elevation_z=0.0)
        east_batch = gc.bake_from_polygons("east_hall", east_ext, east_hole, elevation_z=0.0)
        builder = gc.NavSceneBuilder()
        west_batch.add_to_builder(builder)
        east_batch.add_to_builder(builder)
        builder.add_portal(
            "hall_seam",
            from_surface="west_hall",
            to_surface="east_hall",
            from_point_xyz=(8.0, 5.0, 0.0),
            to_point_xyz=(8.0, 5.0, 0.0),
            kind="doorway",
            geometry_mode="on_mesh_seam",
            width_m=2.0,
        )
        builder.add_place("east_target", (18.0, 5.0, 0.0), radius_m=0.6, surface_id="east_hall")
        scene = builder.build()

        avatar = gc.AvatarSpec(
            avatar_id="seam-walker",
            start_xyz=(3.0, 5.0, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.2, planning_radius_m=0.35),
            mind=gc.GoalQueueMind([gc.GoToPlace("east_target", dwell_s=1.0)]),
        )
        trace = gc.Simulation(
            scene, [avatar], seed=404, config=gc.SimConfig(dt_s=1.0 / 30.0, steering="stub")
        ).run(20.0)
        tr = trace.avatars["seam-walker"]

        end_pos = tr.positions_xyz[-1]
        self.assertEqual(tr.surface_ids[0], "west_hall")
        self.assertEqual(tr.surface_ids[-1], "east_hall")
        self.assertLessEqual(math.hypot(end_pos[0] - 18.0, end_pos[1] - 5.0), 0.7)
        self.assertGreater(float(tr.wall_clearances_m.min()), 0.0)
        away_from_seam = [
            float(tr.wall_clearances_m[k])
            for k in range(len(tr.positions_xyz))
            if abs(float(tr.positions_xyz[k, 0]) - 8.0) > 0.5
        ]
        self.assertGreater(min(away_from_seam), 0.20)
        for pos in tr.positions_xyz:
            in_island = 11.5 < float(pos[0]) < 15.5 and 3.0 < float(pos[1]) < 7.0
            self.assertFalse(in_island)
        self.assertIn("interact", [sp.mode for sp in tr.behavior_spans])
