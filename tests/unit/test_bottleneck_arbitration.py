"""Unit tests for staging/queue motion dispatch and DeterministicPortalArbiter."""

import math
import unittest

import gen_crowds as gc


def _angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


class StagingMotionTests(unittest.TestCase):
    def test_yield_and_queue_targets_navigate_halt_and_align_gaze_without_goal_reached(self) -> None:
        scene = gc.NavSceneBuilder().add_box_surface("floor", 0.0, 0.0, 12.0, 10.0, z=0.0).build()

        for mode in ("yield", "queue"):
            with self.subTest(mode=mode):
                seen_events: list[tuple[str, ...]] = []

                class StagingMind:
                    def decide(self, obs: gc.Observation, state: gc.MindState) -> gc.MindDecision:
                        del state
                        if obs.events:
                            seen_events.append(obs.events)
                        return gc.MindDecision(
                            mode=mode,  # type: ignore[arg-type]
                            target_xyz=(5.0, 5.0, 0.0),
                            target_surface_id="floor",
                            preferred_speed_mps=1.0,
                            gait="walk",
                            action_tag=f"stage_{mode}",
                            goal_id="g1",
                            gaze_target_xyz=(5.0, 9.0, 1.0),
                            bottleneck_id="bn_test" if mode == "yield" else None,
                        )

                sim = gc.Simulation(
                    scene,
                    [gc.AvatarSpec("a1", (2.0, 5.0, 0.0), start_heading_rad=0.0, mind=StagingMind())],
                    seed=10,
                    config=gc.SimConfig(steering="powerlaw"),
                    portal_arbiter=gc.PassthroughPortalArbiter(),
                )
                trace = sim.run(6.0)
                av = trace.avatars["a1"]
                final_pos = av.positions_xyz[-1]
                self.assertLessEqual(math.hypot(final_pos[0] - 5.0, final_pos[1] - 5.0), 0.30)
                self.assertLess(float(av.speeds_mps[-1]), 0.05)
                # Gaze target is directly +Y (pi/2) from (5, 5).
                self.assertLess(_angle_diff(float(av.headings_rad[-1]), math.pi / 2.0), 0.12)
                # Reaching a staging/queue mark must never emit goal_reached.
                self.assertFalse(any("goal_reached" in evs for evs in seen_events))
                self.assertEqual(trace.audit.deadlock_warnings, ())
                self.assertTrue(all(s.mode == mode for s in av.behavior_spans))
                if mode == "yield":
                    self.assertEqual(av.behavior_spans[0].bottleneck_id, "bn_test")
                    self.assertIsNone(av.behavior_spans[0].portal_id)
                    self.assertTrue(all(p is None for p in av.active_portal_ids))


class DeterministicPortalArbiterUnitTests(unittest.TestCase):
    def _doorway_scene(self, *, lane_capacity: int = 1) -> gc.NavScene:
        return (
            gc.NavSceneBuilder()
            .add_box_surface("rooms", 0.0, 0.0, 12.0, 6.0, z=0.0)
            .add_bottleneck(
                "door_bn",
                surface_id="rooms",
                cross_section_xyz=((6.0, 2.4, 0.0), (6.0, 3.6, 0.0)),
                width_m=1.2 if lane_capacity == 1 else 2.2,
                lane_capacity=lane_capacity,
                staging_points_xyz=((4.2, 3.0, 0.0), (7.8, 3.0, 0.0)),
            )
            .build()
        )

    def _obs(
        self,
        aid: str,
        pos: tuple[float, float, float],
        *,
        t: float = 0.0,
        surf: str = "rooms",
        active_portal: str | None = None,
    ) -> gc.Observation:
        return gc.Observation(
            time_s=t,
            avatar_id=aid,
            role="visitor",
            position_xyz=pos,
            velocity_xyz=(0.0, 0.0, 0.0),
            heading_rad=0.0,
            speed_mps=0.0,
            surface_id=surf,
            active_portal_id=active_portal,
            wall_clearance_m=1.0,
            nearest_neighbor_dist_m=5.0,
            preferred_speed_mps=1.0,
            neighbors=(),
            portals=(),
            places={},
        )

    def _move(
        self,
        target: tuple[float, float, float],
        *,
        surf: str = "rooms",
        priority: float = 0.0,
        peer: str | None = None,
    ) -> gc.MindDecision:
        return gc.MindDecision(
            mode="move",
            target_xyz=target,
            target_surface_id=surf,
            preferred_speed_mps=1.0,
            gait="walk",
            action_tag="move_walk",
            goal_id="g",
            priority=priority,
            interaction_peer_id=peer,
        )

    def test_single_lane_priority_staging_selection_and_distinct_bottleneck_id(self) -> None:
        scene = self._doorway_scene(lane_capacity=1)
        arb = gc.DeterministicPortalArbiter(scene)
        arb.set_route_context({}, {"a1": ("door_bn",), "a2": ("door_bn",)})

        obs = {
            "a1": self._obs("a1", (4.5, 3.0, 0.0), t=0.0),
            "a2": self._obs("a2", (7.5, 3.0, 0.0), t=0.0),
        }
        decs = {
            "a1": self._move((9.0, 3.0, 0.0), priority=0.0),
            "a2": self._move((3.0, 3.0, 0.0), priority=2.0),
        }
        res = arb.arbitrate(obs, decs)
        # Higher priority a2 wins right-of-way; a1 yields at left-side staging point (4.2, 3.0, 0.0).
        self.assertEqual(res["a2"].mode, "move")
        self.assertEqual(res["a1"].mode, "yield")
        self.assertEqual(res["a1"].bottleneck_id, "door_bn")
        self.assertIsNone(res["a1"].portal_id)
        self.assertEqual(res["a1"].target_xyz, (4.2, 3.0, 0.0))

        # Once a2 clears past exit margin on the left side (x <= 5.0), a1 is released.
        obs_clear = {
            "a1": self._obs("a1", (4.2, 3.0, 0.0), t=2.0),
            "a2": self._obs("a2", (4.8, 3.0, 0.0), t=2.0),
        }
        res2 = arb.arbitrate(obs_clear, decs)
        self.assertEqual(res2["a1"].mode, "move")

    def test_multi_lane_capacity_2_allows_two_opposing_and_yields_third(self) -> None:
        scene = self._doorway_scene(lane_capacity=2)
        arb = gc.DeterministicPortalArbiter(scene)
        arb.set_route_context({}, {"a1": ("door_bn",), "a2": ("door_bn",), "a3": ("door_bn",)})

        obs = {
            "a1": self._obs("a1", (4.6, 3.0, 0.0), t=0.0),
            "a2": self._obs("a2", (7.3, 3.0, 0.0), t=0.0),
            "a3": self._obs("a3", (4.1, 3.0, 0.0), t=0.0),
        }
        decs = {
            "a1": self._move((9.5, 3.0, 0.0)),
            "a2": self._move((2.5, 3.0, 0.0)),
            "a3": self._move((9.5, 3.0, 0.0)),
        }
        res = arb.arbitrate(obs, decs)
        modes = [res[k].mode for k in ("a1", "a2", "a3")]
        self.assertEqual(modes.count("move"), 2)
        self.assertEqual(modes.count("yield"), 1)
        # Opposing a2 and closer a1 proceed concurrently; farther a3 yields.
        self.assertEqual(res["a1"].mode, "move")
        self.assertEqual(res["a2"].mode, "move")
        self.assertEqual(res["a3"].mode, "yield")

    def test_companion_same_side_followthrough_and_anti_starvation_flip(self) -> None:
        scene = self._doorway_scene(lane_capacity=1)
        arb = gc.DeterministicPortalArbiter(scene, max_consecutive_same_side=2)
        arb.set_route_context(
            {},
            {
                "leader": ("door_bn",),
                "comp": ("door_bn",),
                "left3": ("door_bn",),
                "opp": ("door_bn",),
            },
            companion_leaders={"comp": "leader"},
        )

        # Leader enters first from left (closer), opp waits on right, comp trails leader on left.
        decs = {
            "leader": self._move((10.0, 3.0, 0.0)),
            "comp": self._move((10.0, 3.0, 0.0), peer="leader"),
            "left3": self._move((10.0, 3.0, 0.0)),
            "opp": self._move((2.0, 3.0, 0.0)),
        }
        r0 = arb.arbitrate(
            {
                "leader": self._obs("leader", (5.2, 3.0, 0.0), t=0.0),
                "comp": self._obs("comp", (4.0, 3.0, 0.0), t=0.0),
                "left3": self._obs("left3", (4.3, 3.0, 0.0), t=0.0),
                "opp": self._obs("opp", (6.8, 3.0, 0.0), t=0.0),
            },
            decs,
        )
        self.assertEqual(r0["leader"].mode, "move")
        self.assertEqual(r0["comp"].mode, "yield")
        self.assertEqual(r0["opp"].mode, "yield")

        # Leader exits to right (x=7.2 >= 6.75). Trailing companion gets follow-through even though opp is closer.
        r1 = arb.arbitrate(
            {
                "leader": self._obs("leader", (7.2, 3.0, 0.0), t=1.5),
                "comp": self._obs("comp", (4.2, 3.0, 0.0), t=1.5),
                "left3": self._obs("left3", (4.1, 3.0, 0.0), t=1.5),
                "opp": self._obs("opp", (6.8, 3.0, 0.0), t=1.5),
            },
            decs,
        )
        self.assertEqual(r1["comp"].mode, "move")
        self.assertEqual(r1["opp"].mode, "yield")

        # Companion exits to right (2 consecutive from left == max_consecutive_same_side):
        # anti-starvation now flips right-of-way to opp ahead of left3.
        r2 = arb.arbitrate(
            {
                "leader": self._obs("leader", (9.5, 3.0, 0.0), t=3.0),
                "comp": self._obs("comp", (7.2, 3.0, 0.0), t=3.0),
                "left3": self._obs("left3", (4.9, 3.0, 0.0), t=3.0),
                "opp": self._obs("opp", (7.8, 3.0, 0.0), t=3.0),
            },
            decs,
        )
        self.assertEqual(r2["opp"].mode, "move")
        self.assertEqual(r2["left3"].mode, "yield")

    def test_watchdog_timeout_releases_stalled_holder_and_logs_warning(self) -> None:
        scene = self._doorway_scene(lane_capacity=1)
        arb = gc.DeterministicPortalArbiter(scene, reservation_timeout_s=3.0)
        arb.set_route_context({}, {"a1": ("door_bn",), "a2": ("door_bn",)})
        decs = {"a1": self._move((9.0, 3.0, 0.0)), "a2": self._move((3.0, 3.0, 0.0))}

        # a1 wins at t=0.0 and never moves.
        r0 = arb.arbitrate(
            {"a1": self._obs("a1", (5.2, 3.0, 0.0), t=0.0), "a2": self._obs("a2", (7.4, 3.0, 0.0), t=0.0)},
            decs,
        )
        self.assertEqual(r0["a1"].mode, "move")
        self.assertEqual(r0["a2"].mode, "yield")

        # At t=3.5 (>= 3.0s watchdog), a1 is released with warning and a2 gets right-of-way.
        r1 = arb.arbitrate(
            {"a1": self._obs("a1", (5.2, 3.0, 0.0), t=3.5), "a2": self._obs("a2", (7.4, 3.0, 0.0), t=3.5)},
            decs,
        )
        self.assertEqual(r1["a2"].mode, "move")
        self.assertEqual(r1["a1"].mode, "yield")
        self.assertEqual(len(arb.watchdog_warnings), 1)
        self.assertIn("door_bn", arb.watchdog_warnings[0])

    def test_simulation_auto_selects_arbiter_by_steering_and_honors_override(self) -> None:
        scene = self._doorway_scene(lane_capacity=1)
        av = [gc.AvatarSpec("a1", (2.0, 3.0, 0.0))]

        sim_stub = gc.Simulation(scene, av, config=gc.SimConfig(steering="stub"))
        self.assertIsInstance(sim_stub.portal_arbiter, gc.PassthroughPortalArbiter)

        sim_pl = gc.Simulation(scene, av, config=gc.SimConfig(steering="powerlaw"))
        self.assertIsInstance(sim_pl.portal_arbiter, gc.DeterministicPortalArbiter)

        sim_orca = gc.Simulation(scene, av, config=gc.SimConfig(steering="orca"))
        self.assertIsInstance(sim_orca.portal_arbiter, gc.DeterministicPortalArbiter)

        custom = gc.PassthroughPortalArbiter()
        sim_override = gc.Simulation(
            scene, av, config=gc.SimConfig(steering="powerlaw"), portal_arbiter=custom
        )
        self.assertIs(sim_override.portal_arbiter, custom)


if __name__ == "__main__":
    unittest.main()
