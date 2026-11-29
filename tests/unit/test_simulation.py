"""Unit tests for Simulation cached route following, deterministic replay, and portal blocking."""

import unittest

import numpy as np

import gen_crowds as gc


class SimulationPathFollowingTests(unittest.TestCase):
    def test_caches_route_without_replanning_every_tick_and_replays_deterministically(self) -> None:
        ext = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        holes = [[(4.0, 3.0), (8.0, 3.0), (8.0, 7.0), (4.0, 7.0)]]
        scene = gc.bake_from_polygons("courtyard", ext, holes, elevation_z=0.0).to_nav_scene()

        def make_sim() -> gc.Simulation:
            avatar = gc.AvatarSpec(
                avatar_id="walker-01",
                start_xyz=(2.0, 5.0, 0.0),
                profile=gc.AvatarProfile(preferred_speed_mps=1.2, planning_radius_m=0.35),
                mind=gc.GoalQueueMind([gc.GoToPoint((10.0, 5.0, 0.0), dwell_s=1.0)]),
            )
            return gc.Simulation(
                scene, [avatar], seed=42, config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=5.0)
            )

        sim_a = make_sim()
        trace_a = sim_a.run(12.0)
        sim_b = make_sim()
        trace_b = sim_b.run(12.0)

        # Route should be planned once for the single GoToPoint goal, not on all 360 ticks.
        self.assertEqual(sim_a._path_replan_counts[0], 1)
        self.assertEqual(trace_a.audit.fingerprint, trace_b.audit.fingerprint)
        np.testing.assert_array_equal(
            trace_a.avatars["walker-01"].positions_xyz,
            trace_b.avatars["walker-01"].positions_xyz,
        )

    def test_role_blocked_portal_emits_portal_blocked_and_stops_cleanly(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("lower", 0.0, 0.0, 8.0, 6.0, z=0.0)
            .add_box_surface("upper", 0.0, 0.0, 8.0, 6.0, z=3.0)
            .add_portal(
                "staff_only",
                from_surface="lower",
                to_surface="upper",
                from_point_xyz=(4.0, 3.0, 0.0),
                to_point_xyz=(4.0, 3.0, 3.0),
                width_m=1.2,
                allowed_roles=("staff",),
            )
            .add_place("office", (6.0, 3.0, 3.0), radius_m=0.6, surface_id="upper")
            .build()
        )
        visitor = gc.AvatarSpec(
            avatar_id="visitor-blocked",
            start_xyz=(2.0, 3.0, 0.0),
            profile=gc.AvatarProfile(role="visitor", preferred_speed_mps=1.1),
            mind=gc.GoalQueueMind([gc.GoToPlace("office", dwell_s=1.0)]),
        )
        trace = gc.Simulation(scene, [visitor], seed=7).run(2.0)
        tr = trace.avatars["visitor-blocked"]
        self.assertTrue(all(s == "lower" for s in tr.surface_ids))
        self.assertIn("wait_portal_blocked", [sp.action_tag for sp in tr.behavior_spans])
