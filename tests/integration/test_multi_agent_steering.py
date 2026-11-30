"""End-to-end integration tests for best-effort PowerLaw and ORCA multi-agent steering."""

import math
import unittest

import numpy as np

import gen_crowds as gc


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


class MultiAgentSteeringIntegrationTests(unittest.TestCase):
    def _assert_kinematic_bounds(
        self, trace: gc.SimulationTrace, profile: gc.AvatarProfile
    ) -> None:
        dt = trace.dt_s
        for aid, tr in trace.avatars.items():
            self.assertTrue(np.all(np.isfinite(tr.positions_xyz)), f"{aid} non-finite positions")
            self.assertTrue(np.all(np.isfinite(tr.velocities_xyz)), f"{aid} non-finite velocities")
            self.assertLessEqual(
                float(tr.speeds_mps.max()),
                profile.max_speed_mps + 1e-3,
                f"{aid} exceeded max_speed_mps",
            )
            # Check linear accel/decel & yaw-rate bounds on interior ticks where boundary slide did not clamp.
            for k in range(1, len(tr.speeds_mps)):
                if tr.wall_clearances_m[k] < 0.02:
                    continue
                dv = float(tr.speeds_mps[k] - tr.speeds_mps[k - 1])
                if dv > 0.0:
                    self.assertLessEqual(
                        dv / dt, profile.max_accel_mps2 + 0.05, f"{aid} accel exceeded at tick {k}"
                    )
                else:
                    self.assertLessEqual(
                        -dv / dt, profile.max_decel_mps2 + 0.05, f"{aid} decel exceeded at tick {k}"
                    )
                dyaw = abs(_wrap_angle(float(tr.headings_rad[k] - tr.headings_rad[k - 1])))
                self.assertLessEqual(
                    dyaw / dt, profile.max_yaw_rate_rad_s + 0.05, f"{aid} yaw rate exceeded at tick {k}"
                )

    def test_circle_swap_eight_avatars_under_powerlaw_and_orca(self) -> None:
        scene = gc.NavSceneBuilder().add_box_surface("plaza", 0.0, 0.0, 24.0, 24.0, z=0.0).build()
        profile = gc.AvatarProfile(
            body_radius_m=0.28,
            planning_radius_m=0.35,
            preferred_speed_mps=1.15,
            max_speed_mps=1.55,
            max_accel_mps2=1.4,
            max_decel_mps2=1.8,
            max_yaw_rate_rad_s=2.8,
        )

        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = []
                goals: dict[str, tuple[float, float]] = {}
                n_agents = 8
                rad = 6.5
                for i in range(n_agents):
                    ang = 2.0 * math.pi * i / n_agents
                    sx, sy = 12.0 + rad * math.cos(ang), 12.0 + rad * math.sin(ang)
                    gx, gy = 12.0 - rad * math.cos(ang), 12.0 - rad * math.sin(ang)
                    aid = f"agent-{i:02d}"
                    goals[aid] = (gx, gy)
                    avatars.append(
                        gc.AvatarSpec(
                            avatar_id=aid,
                            start_xyz=(sx, sy, 0.0),
                            start_heading_rad=_wrap_angle(ang + math.pi),
                            profile=profile,
                            mind=gc.GoalQueueMind([gc.GoToPoint((gx, gy, 0.0), dwell_s=0.5)]),
                        )
                    )
                trace = gc.Simulation(
                    scene,
                    avatars,
                    seed=100,
                    config=gc.SimConfig(dt_s=1.0 / 30.0, steering=backend),
                ).run(22.0)

                self._assert_kinematic_bounds(trace, profile)
                self.assertEqual(trace.audit.wall_breach_duration_s, 0.0)
                self.assertIsNotNone(trace.audit.min_pairwise_distance_m)
                assert trace.audit.min_pairwise_distance_m is not None
                self.assertGreaterEqual(trace.audit.min_pairwise_distance_m, 0.50)
                for aid, (gx, gy) in goals.items():
                    end_pos = trace.avatars[aid].positions_xyz[-1]
                    self.assertLessEqual(
                        math.hypot(float(end_pos[0]) - gx, float(end_pos[1]) - gy),
                        0.6,
                        f"{backend} {aid} did not reach antipodal goal",
                    )

    def test_multi_avatar_island_courtyard_counterflow(self) -> None:
        ext = [(0.0, 0.0), (14.0, 0.0), (14.0, 10.0), (0.0, 10.0)]
        holes = [[(5.0, 3.5), (9.0, 3.5), (9.0, 6.5), (5.0, 6.5)]]
        scene = gc.bake_from_polygons("courtyard", ext, holes, elevation_z=0.0).to_nav_scene()
        profile = gc.AvatarProfile(
            preferred_speed_mps=1.15,
            planning_radius_m=0.35,
            max_yaw_rate_rad_s=3.0,
        )

        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = [
                    gc.AvatarSpec(
                        "w1", (2.0, 4.2, 0.0), profile=profile,
                        mind=gc.GoalQueueMind([gc.GoToPoint((12.0, 4.2, 0.0), dwell_s=0.5)]),
                    ),
                    gc.AvatarSpec(
                        "e1", (12.0, 4.2, 0.0), start_heading_rad=math.pi, profile=profile,
                        mind=gc.GoalQueueMind([gc.GoToPoint((2.0, 4.2, 0.0), dwell_s=0.5)]),
                    ),
                    gc.AvatarSpec(
                        "w2", (2.0, 5.8, 0.0), profile=profile,
                        mind=gc.GoalQueueMind([gc.GoToPoint((12.0, 5.8, 0.0), dwell_s=0.5)]),
                    ),
                    gc.AvatarSpec(
                        "e2", (12.0, 5.8, 0.0), start_heading_rad=math.pi, profile=profile,
                        mind=gc.GoalQueueMind([gc.GoToPoint((2.0, 5.8, 0.0), dwell_s=0.5)]),
                    ),
                ]
                trace = gc.Simulation(
                    scene,
                    avatars,
                    seed=200,
                    config=gc.SimConfig(dt_s=1.0 / 30.0, steering=backend),
                ).run(20.0)

                self._assert_kinematic_bounds(trace, profile)
                self.assertGreaterEqual(trace.audit.min_wall_clearance_m, -1e-4)
                for aid, target_x in (("w1", 12.0), ("e1", 2.0), ("w2", 12.0), ("e2", 2.0)):
                    tr = trace.avatars[aid]
                    self.assertLessEqual(abs(float(tr.positions_xyz[-1, 0]) - target_x), 0.8)
                    for pos in tr.positions_xyz:
                        in_island = 5.0 < float(pos[0]) < 9.0 and 3.5 < float(pos[1]) < 6.5
                        self.assertFalse(in_island, f"{backend} {aid} entered island obstacle")

    def test_vertically_separated_levels_do_not_interfere(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("ground", 0.0, 0.0, 18.0, 10.0, z=0.0)
            .add_box_surface("balcony", 0.0, 0.0, 18.0, 10.0, z=3.0)
            .build()
        )
        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = [
                    gc.AvatarSpec(
                        "lower",
                        (3.0, 5.0, 0.0),
                        start_surface_id="ground",
                        mind=gc.GoalQueueMind([gc.GoToPoint((15.0, 5.0, 0.0), surface_id="ground")]),
                    ),
                    gc.AvatarSpec(
                        "upper",
                        (15.0, 5.0, 3.0),
                        start_heading_rad=math.pi,
                        start_surface_id="balcony",
                        mind=gc.GoalQueueMind([gc.GoToPoint((3.0, 5.0, 3.0), surface_id="balcony")]),
                    ),
                ]
                trace = gc.Simulation(
                    scene,
                    avatars,
                    seed=300,
                    config=gc.SimConfig(dt_s=1.0 / 30.0, steering=backend),
                ).run(12.0)
                self.assertIsNone(trace.audit.closest_pair)
                self.assertEqual(trace.audit.pairwise_overlap_duration_s, 0.0)
                self.assertLess(float(np.max(np.abs(trace.avatars["lower"].positions_xyz[:, 1] - 5.0))), 1e-3)
                self.assertLess(float(np.max(np.abs(trace.avatars["upper"].positions_xyz[:, 1] - 5.0))), 1e-3)

    def test_cramped_corridor_best_effort_squeeze_and_honest_audit(self) -> None:
        ext = [
            (0.0, 0.0), (4.0, 0.0), (4.0, 2.74), (5.2, 2.74), (5.2, 0.0), (9.2, 0.0),
            (9.2, 6.0), (5.2, 6.0), (5.2, 3.26), (4.0, 3.26), (4.0, 6.0), (0.0, 6.0),
        ]
        scene = gc.bake_from_polygons("pinch", ext, elevation_z=0.0).to_nav_scene()
        profile = gc.AvatarProfile(
            body_radius_m=0.28,
            planning_radius_m=0.35,
            preferred_speed_mps=1.0,
        )
        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatar = gc.AvatarSpec(
                    "passer",
                    (1.8, 3.0, 0.0),
                    profile=profile,
                    mind=gc.GoalQueueMind([gc.GoToPoint((7.4, 3.0, 0.0), dwell_s=0.5)]),
                )
                trace = gc.Simulation(
                    scene,
                    [avatar],
                    seed=400,
                    config=gc.SimConfig(
                        dt_s=1.0 / 30.0,
                        steering=backend,
                        allow_tight_corridor_fallback=True,
                    ),
                ).run(14.0)
                tr = trace.avatars["passer"]
                self.assertLessEqual(math.hypot(float(tr.positions_xyz[-1, 0]) - 7.4, float(tr.positions_xyz[-1, 1]) - 3.0), 0.6)
                self.assertGreaterEqual(trace.audit.min_wall_clearance_m, -1e-4)
                self.assertGreater(trace.audit.wall_breach_duration_s, 0.0)
                self.assertTrue(len(trace.audit.degraded_route_warnings) >= 1)
