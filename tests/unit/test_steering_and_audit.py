"""Unit tests for best-effort local steering backends, tight-corridor fallback, and Stage1Audit telemetry."""

import math
import unittest

import numpy as np

import gen_crowds as gc


class SteeringAndAuditTests(unittest.TestCase):
    def _narrow_only_scene(self) -> gc.NavScene:
        # Two rooms connected ONLY by a 0.55 m corridor (y in [2.725, 3.275]), narrower than 2*0.35 m = 0.70 m.
        ext = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.725), (6.0, 2.725), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.0), (6.0, 6.0), (6.0, 3.275), (5.0, 3.275), (5.0, 6.0), (0.0, 6.0),
        ]
        batch = gc.bake_from_polygons("narrow_rooms", ext, elevation_z=0.0)
        builder = gc.NavSceneBuilder()
        batch.add_to_builder(builder)
        builder.add_place("east_spot", (9.0, 3.0, 0.0), radius_m=0.5)
        return builder.build()

    def test_powerlaw_and_orca_head_on_avoidance_is_deterministic_and_zero_overlap(self) -> None:
        scene = gc.NavSceneBuilder().add_box_surface("arena", 0.0, 0.0, 20.0, 12.0, z=0.0).build()

        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                def run_once() -> gc.SimulationTrace:
                    avatars = [
                        gc.AvatarSpec(
                            avatar_id="west",
                            start_xyz=(3.0, 6.0, 0.0),
                            start_heading_rad=0.0,
                            profile=gc.AvatarProfile(preferred_speed_mps=1.2, planning_radius_m=0.35),
                            mind=gc.GoalQueueMind([gc.GoToPoint((17.0, 6.0, 0.0), dwell_s=0.5)]),
                        ),
                        gc.AvatarSpec(
                            avatar_id="east",
                            start_xyz=(17.0, 6.0, 0.0),
                            start_heading_rad=math.pi,
                            profile=gc.AvatarProfile(preferred_speed_mps=1.2, planning_radius_m=0.35),
                            mind=gc.GoalQueueMind([gc.GoToPoint((3.0, 6.0, 0.0), dwell_s=0.5)]),
                        ),
                    ]
                    return gc.Simulation(
                        scene,
                        avatars,
                        seed=17,
                        config=gc.SimConfig(dt_s=1.0 / 30.0, steering=backend),
                    ).run(16.0)

                trace_a = run_once()
                trace_b = run_once()
                self.assertEqual(trace_a.audit.fingerprint, trace_b.audit.fingerprint)
                self.assertEqual(trace_a.audit.pairwise_overlap_duration_s, 0.0)
                self.assertEqual(trace_a.audit.wall_breach_duration_s, 0.0)
                self.assertEqual(trace_a.audit.degraded_route_warnings, ())
                self.assertIsNotNone(trace_a.audit.min_pairwise_distance_m)
                assert trace_a.audit.min_pairwise_distance_m is not None
                self.assertGreaterEqual(trace_a.audit.min_pairwise_distance_m, 0.56)
                np.testing.assert_array_equal(
                    trace_a.avatars["west"].positions_xyz,
                    trace_b.avatars["west"].positions_xyz,
                )

    def test_stub_head_on_walkthrough_reports_positive_pairwise_overlap_duration(self) -> None:
        scene = gc.NavSceneBuilder().add_box_surface("arena", 0.0, 0.0, 20.0, 12.0, z=0.0).build()
        avatars = [
            gc.AvatarSpec(
                avatar_id="a",
                start_xyz=(4.0, 6.0, 0.0),
                start_heading_rad=0.0,
                mind=gc.GoalQueueMind([gc.GoToPoint((16.0, 6.0, 0.0))]),
            ),
            gc.AvatarSpec(
                avatar_id="b",
                start_xyz=(16.0, 6.0, 0.0),
                start_heading_rad=math.pi,
                mind=gc.GoalQueueMind([gc.GoToPoint((4.0, 6.0, 0.0))]),
            ),
        ]
        trace = gc.Simulation(scene, avatars, seed=1, config=gc.SimConfig(steering="stub")).run(12.0)
        self.assertGreater(trace.audit.pairwise_overlap_duration_s, 0.1)
        self.assertIsNotNone(trace.audit.min_pairwise_distance_m)
        assert trace.audit.min_pairwise_distance_m is not None
        self.assertLess(trace.audit.min_pairwise_distance_m, 0.20)

    def test_tight_corridor_fallback_vs_strict_and_role_enforcement(self) -> None:
        scene = self._narrow_only_scene()
        # Direct NavScene.find_path stays strict for planning_radius_m = 0.35 m.
        strict_q = scene.find_path((2.0, 3.0, 0.0), "narrow_rooms", (9.0, 3.0, 0.0), "narrow_rooms", planning_radius_m=0.35)
        self.assertFalse(strict_q.found)

        # Best-effort default (allow_tight_corridor_fallback=True): both powerlaw and orca squeeze
        # through cleanly with a degraded-route warning & honest wall telemetry.
        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatar_best = gc.AvatarSpec(
                    avatar_id="squeezer",
                    start_xyz=(2.0, 3.0, 0.0),
                    profile=gc.AvatarProfile(
                        preferred_speed_mps=1.0, body_radius_m=0.28, planning_radius_m=0.35
                    ),
                    mind=gc.GoalQueueMind([gc.GoToPlace("east_spot", dwell_s=0.5)]),
                )
                trace_best = gc.Simulation(
                    scene,
                    [avatar_best],
                    seed=5,
                    config=gc.SimConfig(steering=backend, allow_tight_corridor_fallback=True),
                ).run(14.0)
                end_pos = trace_best.avatars["squeezer"].positions_xyz[-1]
                self.assertLessEqual(math.hypot(end_pos[0] - 9.0, end_pos[1] - 3.0), 0.7)
                self.assertTrue(len(trace_best.audit.degraded_route_warnings) >= 1)
                self.assertGreater(trace_best.audit.wall_breach_duration_s, 0.0)
                self.assertGreaterEqual(trace_best.audit.min_wall_clearance_m, -1e-4)

        # Strict opt-out (allow_tight_corridor_fallback=False): stops cleanly with wait_portal_blocked.
        avatar_strict = gc.AvatarSpec(
            avatar_id="strict_walker",
            start_xyz=(2.0, 3.0, 0.0),
            profile=gc.AvatarProfile(preferred_speed_mps=1.0, body_radius_m=0.28, planning_radius_m=0.35),
            mind=gc.GoalQueueMind([gc.GoToPlace("east_spot", dwell_s=0.5)]),
        )
        trace_strict = gc.Simulation(
            scene,
            [avatar_strict],
            seed=5,
            config=gc.SimConfig(steering="powerlaw", allow_tight_corridor_fallback=False),
        ).run(2.0)
        self.assertIn(
            "wait_portal_blocked",
            [sp.action_tag for sp in trace_strict.avatars["strict_walker"].behavior_spans],
        )
        self.assertEqual(trace_strict.audit.degraded_route_warnings, ())

        # Role-restricted portals still stay blocked even when allow_tight_corridor_fallback=True.
        role_scene = (
            gc.NavSceneBuilder()
            .add_box_surface("a", 0.0, 0.0, 6.0, 6.0, z=0.0)
            .add_box_surface("b", 8.0, 0.0, 14.0, 6.0, z=0.0)
            .add_portal(
                "staff_gate",
                from_surface="a",
                to_surface="b",
                from_point_xyz=(6.0, 3.0, 0.0),
                to_point_xyz=(8.0, 3.0, 0.0),
                width_m=1.4,
                allowed_roles=("staff",),
            )
            .add_place("vip", (11.0, 3.0, 0.0), radius_m=0.5, surface_id="b")
            .build()
        )
        visitor = gc.AvatarSpec(
            avatar_id="guest",
            start_xyz=(2.0, 3.0, 0.0),
            profile=gc.AvatarProfile(role="visitor"),
            mind=gc.GoalQueueMind([gc.GoToPlace("vip")]),
        )
        role_trace = gc.Simulation(
            role_scene,
            [visitor],
            seed=9,
            config=gc.SimConfig(steering="orca", allow_tight_corridor_fallback=True),
        ).run(2.0)
        self.assertTrue(all(s == "a" for s in role_trace.avatars["guest"].surface_ids))
        self.assertEqual(role_trace.audit.degraded_route_warnings, ())
