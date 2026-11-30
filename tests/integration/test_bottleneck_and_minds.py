"""Integration tests for bottleneck/portal arbitration, place queuing, personas, and social pairs."""

import math
import unittest

import gen_crowds as gc


def _two_room_doorway_scene(door_width_m: float = 1.20, *, lane_capacity: int = 1) -> gc.NavScene:
    half_w = 0.5 * door_width_m
    y0 = 3.0 - half_w
    y1 = 3.0 + half_w
    # Two rooms (x in [0, 5.8] and [6.2, 12.0], y in [0, 6.0]) connected by a wall doorway at x in [5.8, 6.2].
    exterior = [
        (0.0, 0.0),
        (5.8, 0.0),
        (5.8, y0),
        (6.2, y0),
        (6.2, 0.0),
        (12.0, 0.0),
        (12.0, 6.0),
        (6.2, 6.0),
        (6.2, y1),
        (5.8, y1),
        (5.8, 6.0),
        (0.0, 6.0),
    ]
    batch = gc.bake_from_polygons("rooms", exterior, elevation_z=0.0)
    b = gc.NavSceneBuilder()
    batch.add_to_builder(b)
    b.add_bottleneck(
        "door_bn",
        surface_id="rooms",
        cross_section_xyz=((6.0, y0, 0.0), (6.0, y1, 0.0)),
        width_m=door_width_m,
        lane_capacity=lane_capacity,
        staging_points_xyz=((4.2, 2.5, 0.0), (7.8, 3.5, 0.0)),
    )
    return b.build()


class BottleneckArbitrationIntegrationTests(unittest.TestCase):
    def test_opposing_120m_single_lane_doorway_yields_cleanly_under_powerlaw_and_orca(self) -> None:
        scene = _two_room_doorway_scene(door_width_m=1.20, lane_capacity=1)

        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = [
                    gc.AvatarSpec(
                        "left_to_right",
                        (3.2, 3.0, 0.0),
                        profile=gc.AvatarProfile(preferred_speed_mps=1.1, planning_radius_m=0.35),
                        mind=gc.GoalQueueMind([gc.GoToPoint((9.5, 3.0, 0.0), dwell_s=1.0)]),
                    ),
                    gc.AvatarSpec(
                        "right_to_left",
                        (8.8, 3.0, 0.0),
                        profile=gc.AvatarProfile(preferred_speed_mps=1.1, planning_radius_m=0.35),
                        mind=gc.GoalQueueMind([gc.GoToPoint((2.5, 3.0, 0.0), dwell_s=1.0)]),
                    ),
                ]
                sim1 = gc.Simulation(scene, avatars, seed=71, config=gc.SimConfig(steering=backend))
                trace1 = sim1.run(14.0)
                sim2 = gc.Simulation(scene, avatars, seed=71, config=gc.SimConfig(steering=backend))
                trace2 = sim2.run(14.0)

                # Deterministic replay
                self.assertEqual(trace1.audit.fingerprint, trace2.audit.fingerprint)
                self.assertEqual(trace1.audit.deadlock_warnings, ())

                # Both avatars reach the opposite room cleanly
                p_lr = trace1.avatars["left_to_right"].positions_xyz[-1]
                p_rl = trace1.avatars["right_to_left"].positions_xyz[-1]
                self.assertGreater(float(p_lr[0]), 8.8)
                self.assertLess(float(p_rl[0]), 3.2)

                # At least one avatar recorded an explicit yield span referencing door_bn (not portal_id)
                all_yields = [
                    s
                    for av in trace1.avatars.values()
                    for s in av.behavior_spans
                    if s.mode == "yield"
                ]
                self.assertGreaterEqual(len(all_yields), 1)
                self.assertTrue(any(s.bottleneck_id == "door_bn" and s.portal_id is None for s in all_yields))
                self.assertGreaterEqual(trace1.audit.min_wall_clearance_m, -1e-4)

    def test_opposing_single_lane_multi_level_portal_arbitration(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("lower", 0.0, 0.0, 8.0, 6.0, z=0.0)
            .add_box_surface("upper", 10.0, 0.0, 18.0, 6.0, z=1.2)
            .add_portal(
                "stair_1lane",
                from_surface="lower",
                to_surface="upper",
                from_point_xyz=(7.6, 3.0, 0.0),
                to_point_xyz=(10.4, 3.0, 1.2),
                kind="stairs",
                geometry_mode="off_mesh_link",
                width_m=1.1,
                lane_capacity=1,
                staging_points_xyz=((6.2, 2.3, 0.0), (11.8, 3.7, 1.2)),
            )
            .build()
        )

        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = [
                    gc.AvatarSpec(
                        "climber",
                        (5.2, 3.0, 0.0),
                        start_surface_id="lower",
                        mind=gc.GoalQueueMind([gc.GoToPoint((14.5, 3.0, 1.2), surface_id="upper", dwell_s=1.0)]),
                    ),
                    gc.AvatarSpec(
                        "descender",
                        (12.8, 3.0, 1.2),
                        start_surface_id="upper",
                        mind=gc.GoalQueueMind([gc.GoToPoint((3.5, 3.0, 0.0), surface_id="lower", dwell_s=1.0)]),
                    ),
                ]
                trace = gc.Simulation(scene, avatars, seed=88, config=gc.SimConfig(steering=backend)).run(16.0)
                self.assertEqual(trace.audit.deadlock_warnings, ())
                self.assertEqual(trace.avatars["climber"].surface_ids[-1], "upper")
                self.assertEqual(trace.avatars["descender"].surface_ids[-1], "lower")

                # Never simultaneously traversing the single-lane portal on the same frame
                c_portals = trace.avatars["climber"].active_portal_ids
                d_portals = trace.avatars["descender"].active_portal_ids
                self.assertFalse(any(cp == "stair_1lane" and dp == "stair_1lane" for cp, dp in zip(c_portals, d_portals)))

                # At least one portal yield recorded with portal_id="stair_1lane" and bottleneck_id=None
                portal_yields = [
                    s
                    for av in trace.avatars.values()
                    for s in av.behavior_spans
                    if s.mode == "yield" and s.portal_id == "stair_1lane"
                ]
                self.assertGreaterEqual(len(portal_yields), 1)
                self.assertTrue(all(s.bottleneck_id is None for s in portal_yields))

    def test_multi_lane_capacity_2_allows_concurrent_opposing_and_yields_third(self) -> None:
        scene = _two_room_doorway_scene(door_width_m=2.40, lane_capacity=2)
        avatars = [
            gc.AvatarSpec("l1", (4.3, 2.5, 0.0), mind=gc.GoalQueueMind([gc.GoToPoint((9.5, 2.5, 0.0), dwell_s=1.0)])),
            gc.AvatarSpec("r1", (7.7, 3.5, 0.0), mind=gc.GoalQueueMind([gc.GoToPoint((2.5, 3.5, 0.0), dwell_s=1.0)])),
            gc.AvatarSpec("l2", (3.6, 2.5, 0.0), mind=gc.GoalQueueMind([gc.GoToPoint((9.5, 3.2, 0.0), dwell_s=1.0)])),
        ]
        trace = gc.Simulation(scene, avatars, seed=91, config=gc.SimConfig(steering="powerlaw")).run(14.0)
        self.assertEqual(trace.audit.deadlock_warnings, ())
        self.assertGreater(float(trace.avatars["l1"].positions_xyz[-1, 0]), 8.5)
        self.assertLess(float(trace.avatars["r1"].positions_xyz[-1, 0]), 3.5)
        self.assertGreater(float(trace.avatars["l2"].positions_xyz[-1, 0]), 8.5)
        # Third avatar yielded at door_bn while the first two crossed concurrently
        l2_yields = [s for s in trace.avatars["l2"].behavior_spans if s.mode == "yield" and s.bottleneck_id == "door_bn"]
        self.assertGreaterEqual(len(l2_yields), 1)

    def test_four_avatar_bidirectional_single_lane_fairness(self) -> None:
        scene = _two_room_doorway_scene(door_width_m=1.20, lane_capacity=1)
        avatars = [
            gc.AvatarSpec("l1", (3.8, 2.5, 0.0), mind=gc.GoalQueueMind([gc.GoToPoint((10.0, 2.0, 0.0), dwell_s=1.0)])),
            gc.AvatarSpec("l2", (2.6, 3.4, 0.0), mind=gc.GoalQueueMind([gc.GoToPoint((10.0, 4.0, 0.0), dwell_s=1.0)])),
            gc.AvatarSpec("r1", (8.2, 3.5, 0.0), mind=gc.GoalQueueMind([gc.GoToPoint((2.0, 4.0, 0.0), dwell_s=1.0)])),
            gc.AvatarSpec("r2", (9.4, 2.6, 0.0), mind=gc.GoalQueueMind([gc.GoToPoint((2.0, 2.0, 0.0), dwell_s=1.0)])),
        ]
        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                trace = gc.Simulation(scene, avatars, seed=105, config=gc.SimConfig(steering=backend)).run(26.0)
                self.assertEqual(trace.audit.deadlock_warnings, ())
                self.assertGreater(float(trace.avatars["l1"].positions_xyz[-1, 0]), 9.0)
                self.assertGreater(float(trace.avatars["l2"].positions_xyz[-1, 0]), 9.0)
                self.assertLess(float(trace.avatars["r1"].positions_xyz[-1, 0]), 3.0)
                self.assertLess(float(trace.avatars["r2"].positions_xyz[-1, 0]), 3.0)

    def test_companion_trailing_followthrough_at_single_lane_doorway(self) -> None:
        scene = _two_room_doorway_scene(door_width_m=1.20, lane_capacity=1)
        avatars = [
            gc.AvatarSpec(
                "leader",
                (4.6, 3.0, 0.0),
                mind=gc.GoalQueueMind([gc.GoToPoint((10.0, 3.0, 0.0), dwell_s=3.0)]),
            ),
            gc.AvatarSpec(
                "companion",
                (3.6, 2.7, 0.0),
                mind=gc.CompanionMind("leader", follow_distance_m=1.1),
            ),
            gc.AvatarSpec(
                "opposing",
                (8.6, 3.0, 0.0),
                mind=gc.GoalQueueMind([gc.GoToPoint((2.0, 3.0, 0.0), dwell_s=2.0)]),
            ),
        ]
        trace = gc.Simulation(scene, avatars, seed=112, config=gc.SimConfig(steering="powerlaw")).run(20.0)
        self.assertEqual(trace.audit.deadlock_warnings, ())
        # All three reach their destination rooms.
        self.assertGreater(float(trace.avatars["leader"].positions_xyz[-1, 0]), 9.2)
        self.assertGreater(float(trace.avatars["companion"].positions_xyz[-1, 0]), 8.2)
        self.assertLess(float(trace.avatars["opposing"].positions_xyz[-1, 0]), 2.8)

        # Companion crossed x = 6.0 before opposing crossed x = 6.0 (sequential same-side follow-through).
        comp_cross_t = next(
            float(trace.timestamps_s[k])
            for k, p in enumerate(trace.avatars["companion"].positions_xyz)
            if p[0] > 6.2
        )
        opp_cross_t = next(
            float(trace.timestamps_s[k])
            for k, p in enumerate(trace.avatars["opposing"].positions_xyz)
            if p[0] < 5.8
        )
        self.assertLess(comp_cross_t, opp_cross_t)

    def test_060m_impassable_doorway_negative_control_strict_vs_best_effort(self) -> None:
        # 0.60 m gap is narrower than 2 * planning_radius_m (0.70 m):
        # strict mode (allow_tight_corridor_fallback=False) rejects cleanly without wall clipping.
        scene = _two_room_doorway_scene(door_width_m=0.60, lane_capacity=1)
        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = [
                    gc.AvatarSpec(
                        "strict_av",
                        (3.0, 3.0, 0.0),
                        profile=gc.AvatarProfile(planning_radius_m=0.35),
                        mind=gc.GoalQueueMind([gc.GoToPoint((9.0, 3.0, 0.0))]),
                    )
                ]
                strict_trace = gc.Simulation(
                    scene,
                    avatars,
                    seed=120,
                    config=gc.SimConfig(steering=backend, allow_tight_corridor_fallback=False),
                ).run(4.0)
                # Strict mode does not squeeze through the 0.60 m gap.
                self.assertLess(float(strict_trace.avatars["strict_av"].positions_xyz[-1, 0]), 5.8)
                self.assertEqual(strict_trace.audit.degraded_route_warnings, ())

    def test_four_room_doorway_chain_bidirectional_flow(self) -> None:
        # 4 chained rooms: [0,5], [5.4,10.4], [10.8,15.8], [16.2,21.2], linked by 1.25 m doorways.
        y0, y1 = 2.375, 3.625
        exterior = [
            (0.0, 0.0),
            (5.0, 0.0), (5.0, y0), (5.4, y0), (5.4, 0.0),
            (10.4, 0.0), (10.4, y0), (10.8, y0), (10.8, 0.0),
            (15.8, 0.0), (15.8, y0), (16.2, y0), (16.2, 0.0),
            (21.2, 0.0),
            (21.2, 6.0),
            (16.2, 6.0), (16.2, y1), (15.8, y1), (15.8, 6.0),
            (10.8, 6.0), (10.8, y1), (10.4, y1), (10.4, 6.0),
            (5.4, 6.0), (5.4, y1), (5.0, y1), (5.0, 6.0),
            (0.0, 6.0),
        ]
        batch = gc.bake_from_polygons("chain", exterior, elevation_z=0.0)
        b = gc.NavSceneBuilder()
        batch.add_to_builder(b)
        for idx, x_mid in enumerate((5.2, 10.6, 16.0)):
            b.add_bottleneck(
                f"door_{idx}",
                surface_id="chain",
                cross_section_xyz=((x_mid, y0, 0.0), (x_mid, y1, 0.0)),
                width_m=1.25,
                lane_capacity=1,
                staging_points_xyz=((x_mid - 1.5, 2.5, 0.0), (x_mid + 1.5, 3.5, 0.0)),
            )
        scene = b.build()

        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = [
                    gc.AvatarSpec(
                        "eastbound",
                        (2.5, 3.0, 0.0),
                        mind=gc.GoalQueueMind([gc.GoToPoint((19.0, 3.0, 0.0), dwell_s=1.0)]),
                    ),
                    gc.AvatarSpec(
                        "westbound",
                        (18.7, 3.0, 0.0),
                        mind=gc.GoalQueueMind([gc.GoToPoint((2.2, 3.0, 0.0), dwell_s=1.0)]),
                    ),
                ]
                trace = gc.Simulation(scene, avatars, seed=131, config=gc.SimConfig(steering=backend)).run(26.0)
                self.assertEqual(trace.audit.deadlock_warnings, ())
                self.assertGreater(float(trace.avatars["eastbound"].positions_xyz[-1, 0]), 18.0)
                self.assertLess(float(trace.avatars["westbound"].positions_xyz[-1, 0]), 3.2)

    def test_place_queuing_gaze_impatient_rerouting_and_social_pair_under_powerlaw_and_orca(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("plaza", 0.0, 0.0, 18.0, 12.0, z=0.0)
            .add_place(
                "kiosk",
                (9.0, 6.0, 0.0),
                radius_m=0.65,
                capacity=1,
                gaze_target_xyz=(9.0, 10.5, 1.3),
                queue_anchor_xyz=(7.2, 6.0, 0.0),
                queue_direction_xy=(-1.0, 0.0),
                dwell_range_s=(2.0, 2.5),
                action_tags=("read_program",),
            )
            .add_place(
                "fountain",
                (14.5, 6.0, 0.0),
                radius_m=0.75,
                capacity=2,
                gaze_target_xyz=(16.5, 6.0, 1.2),
                dwell_range_s=(2.0, 2.5),
                action_tags=("watch_fountain",),
            )
            .build()
        )

        for backend in ("powerlaw", "orca"):
            with self.subTest(backend=backend):
                avatars = [
                    # Scripted occupant 1 dwells at kiosk then leaves for fountain.
                    gc.AvatarSpec(
                        "patron_1",
                        (8.9, 6.0, 0.0),
                        mind=gc.GoalQueueMind(
                            [gc.GoToPlace("kiosk", dwell_s=3.0), gc.GoToPlace("fountain", dwell_s=4.0)]
                        ),
                    ),
                    # Scripted patron 2 waits faithfully in queue at kiosk, then enters & gazes at kiosk.
                    gc.AvatarSpec(
                        "patron_2",
                        (7.1, 6.0, 0.0),
                        mind=gc.GoalQueueMind([gc.GoToPlace("kiosk", dwell_s=3.0)]),
                    ),
                    # Impatient roamer prefers kiosk, enters queue, then reroutes to fountain after patience_s=1.0s.
                    gc.AvatarSpec(
                        "impatient_roamer",
                        (6.0, 6.0, 0.0),
                        profile=gc.AvatarProfile(
                            persona=gc.Persona(
                                patience_s=1.0,
                                place_affinities={"kiosk": 4.0, "fountain": 0.0},
                            )
                        ),
                        mind=gc.UtilityRoamMind(candidate_places=("kiosk", "fountain")),
                    ),
                    # Social pair walks across plaza to fountain and mirrors dwell.
                    gc.AvatarSpec(
                        "pair_leader",
                        (3.0, 2.5, 0.0),
                        mind=gc.GoalQueueMind([gc.GoToPlace("fountain", dwell_s=4.0)]),
                    ),
                    gc.AvatarSpec(
                        "pair_friend",
                        (2.2, 2.0, 0.0),
                        mind=gc.CompanionMind("pair_leader"),
                    ),
                ]
                trace = gc.Simulation(scene, avatars, seed=145, config=gc.SimConfig(steering=backend)).run(18.0)
                self.assertEqual(trace.audit.deadlock_warnings, ())

                # Patron 2 queued then interacted at kiosk and converged heading toward +Y (pi/2).
                p2_spans = trace.avatars["patron_2"].behavior_spans
                self.assertTrue(any(s.mode == "queue" for s in p2_spans))
                p2_interact = [s for s in p2_spans if s.mode == "interact" and s.action_tag == "read_program"]
                self.assertGreaterEqual(len(p2_interact), 1)
                idx = min(
                    len(trace.avatars["patron_2"].headings_rad) - 1,
                    max(0, int(round(p2_interact[0].t_end_s / trace.dt_s)) - 1),
                )
                hdg = float(trace.avatars["patron_2"].headings_rad[idx])
                self.assertLess(abs(math.atan2(math.sin(hdg - math.pi / 2.0), math.cos(hdg - math.pi / 2.0))), 0.30)

                # Impatient roamer queued then rerouted to fountain.
                imp_spans = trace.avatars["impatient_roamer"].behavior_spans
                self.assertTrue(any(s.mode == "queue" for s in imp_spans))
                self.assertTrue(any(s.action_tag == "watch_fountain" for s in imp_spans))

                # Companion arrived near leader and mirrored dwell with leader peer tag.
                pf_spans = trace.avatars["pair_friend"].behavior_spans
                self.assertTrue(any(s.mode == "interact" and s.interaction_peer_id == "pair_leader" for s in pf_spans))


if __name__ == "__main__":
    unittest.main()
