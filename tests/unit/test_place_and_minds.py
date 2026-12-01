"""Unit tests for PlaceSlotAllocator, persona minds, hysteresis, and CompanionMind."""

from dataclasses import replace
import math
import unittest

import gen_crowds as gc
import numpy as np
from gen_crowds.sim.place_manager import PlaceSlotAllocator


class PlaceSlotAllocatorUnitTests(unittest.TestCase):
    def _scene_with_queued_place(self, *, capacity: int = 2) -> gc.NavScene:
        return (
            gc.NavSceneBuilder()
            .add_box_surface("floor", 0.0, 0.0, 14.0, 10.0, z=0.0)
            .add_place(
                "bar",
                (8.0, 5.0, 0.0),
                radius_m=0.8,
                capacity=capacity,
                gaze_target_xyz=(10.0, 5.0, 1.2),
                queue_anchor_xyz=(6.2, 5.0, 0.0),
                queue_direction_xy=(-1.0, 0.0),
                dwell_range_s=(2.0, 3.0),
                action_tags=("order_drink",),
            )
            .add_place(
                "corner_spot",
                (12.5, 5.0, 0.0),
                radius_m=0.6,
                capacity=1,
                gaze_target_xyz=(13.5, 5.0, 1.0),
            )
            .build()
        )

    def test_distinct_walkable_slots_fifo_queuing_release_and_promotion(self) -> None:
        scene = self._scene_with_queued_place(capacity=2)
        alloc = PlaceSlotAllocator(scene)
        slots = alloc.slot_positions("bar")
        self.assertEqual(len(slots), 2)
        # Distinct non-overlapping on-surface slots
        self.assertGreater(math.hypot(slots[0][0] - slots[1][0], slots[0][1] - slots[1][1]), 0.6)
        for s in slots:
            self.assertTrue(scene.locate_surface(s, preferred_surface_id="floor").on_surface)

        from gen_crowds import _core

        def mk_state(aid: str, pos: tuple[float, float, float]) -> _core.AgentState:
            st = _core.AgentState()
            st.id = aid
            st.position = pos
            st.surface_id = "floor"
            return st

        aids = ("a1", "a2", "a3", "a4")
        states = [
            mk_state("a1", (7.8, 5.2, 0.0)),
            mk_state("a2", (7.6, 4.8, 0.0)),
            mk_state("a3", (6.8, 5.0, 0.0)),
            mk_state("a4", (6.1, 5.0, 0.0)),
        ]
        decs = [
            gc.MindDecision(mode="move", target_place_id="bar", target_xyz=(8.0, 5.0, 0.0)),
            gc.MindDecision(mode="move", target_place_id="bar", target_xyz=(8.0, 5.0, 0.0)),
            gc.MindDecision(mode="move", target_place_id="bar", target_xyz=(8.0, 5.0, 0.0)),
            gc.MindDecision(mode="move", target_place_id="bar", target_xyz=(8.0, 5.0, 0.0)),
        ]
        alloc.update(aids, states, decs)

        # Closest two (a1, a2) get slots 0 and 1; a3 and a4 get FIFO queue ranks 0 and 1 along (-1, 0).
        self.assertEqual(set(alloc.slot_holders("bar").values()), {"a1", "a2"})
        self.assertEqual(alloc.queue_order("bar"), ("a3", "a4"))

        as_a3 = alloc.assignment_for("bar", "a3", (6.8, 5.0, 0.0))
        as_a4 = alloc.assignment_for("bar", "a4", (6.1, 5.0, 0.0))
        self.assertEqual(as_a3.assigned_queue_rank, 0)
        self.assertEqual(as_a4.assigned_queue_rank, 1)
        assert as_a3.assigned_queue_xyz is not None and as_a4.assigned_queue_xyz is not None
        self.assertAlmostEqual(as_a3.assigned_queue_xyz[0], 6.2, places=3)
        self.assertLess(as_a4.assigned_queue_xyz[0], as_a3.assigned_queue_xyz[0] - 0.8)

        # When a1 transitions to queue_complete (target_place_id=None), a1 releases slot and a3 is promoted!
        decs[0] = gc.MindDecision(mode="hold", gait="stand", action_tag="stand_idle", goal_id="queue_complete")
        alloc.update(aids, states, decs)
        self.assertEqual(set(alloc.slot_holders("bar").values()), {"a2", "a3"})
        self.assertEqual(alloc.queue_order("bar"), ("a4",))
        self.assertEqual(alloc.assignment_for("bar", "a4", (6.1, 5.0, 0.0)).assigned_queue_rank, 0)

    def test_perimeter_queue_fallback_and_companion_exclusion(self) -> None:
        scene = self._scene_with_queued_place(capacity=1)
        alloc = PlaceSlotAllocator(scene)
        from gen_crowds import _core

        def mk_state(aid: str, pos: tuple[float, float, float]) -> _core.AgentState:
            st = _core.AgentState()
            st.id = aid
            st.position = pos
            st.surface_id = "floor"
            return st

        # Companion (c1) is excluded from claiming a place slot or queue rank.
        aids = ("leader", "c1", "other")
        states = [
            mk_state("leader", (12.4, 5.0, 0.0)),
            mk_state("c1", (12.0, 5.4, 0.0)),
            mk_state("other", (11.2, 5.0, 0.0)),
        ]
        decs = [
            gc.MindDecision(mode="interact", target_place_id="corner_spot"),
            gc.MindDecision(mode="interact", target_place_id="corner_spot", interaction_peer_id="leader"),
            gc.MindDecision(mode="move", target_place_id="corner_spot", target_xyz=(12.5, 5.0, 0.0)),
        ]
        alloc.update(aids, states, decs, companion_ids={"c1"})
        self.assertEqual(set(alloc.slot_holders("corner_spot").values()), {"leader"})
        self.assertEqual(alloc.queue_order("corner_spot"), ("other",))
        as_c1 = alloc.assignment_for("corner_spot", "c1", (12.0, 5.4, 0.0))
        self.assertIsNone(as_c1.assigned_slot_xyz)
        self.assertIsNone(as_c1.assigned_queue_rank)
        # Fallback queue point for "other" lies strictly on-surface (opposite gaze target at x=13.5 -> x < 12.5).
        as_other = alloc.assignment_for("corner_spot", "other", (11.2, 5.0, 0.0))
        assert as_other.assigned_queue_xyz is not None
        self.assertTrue(scene.locate_surface(as_other.assigned_queue_xyz, preferred_surface_id="floor").on_surface)
        self.assertLess(as_other.assigned_queue_xyz[0], 12.0)


class StatefulMindsUnitTests(unittest.TestCase):
    def test_only_the_active_goal_consumes_arrival_and_named_surface_controls_dwell(self) -> None:
        here = (2.0, 2.0, 0.0)
        upstairs = (2.0, 2.0, 3.0)
        far = (9.0, 2.0, 3.0)
        mind = gc.GoalQueueMind([
            gc.GoToPoint((2.4, 2.0, 0.0), tolerance_m=0.1),
            gc.GoToPoint(here),
            gc.GoToPoint(upstairs, surface_id="upper", dwell_s=1.0),
            gc.GoToPoint(far, surface_id="upper"),
        ])
        state = gc.MindState(rng=np.random.default_rng(10))
        obs = gc.Observation(
            time_s=0.0, avatar_id="visitor", role="visitor", position_xyz=here,
            velocity_xyz=(0.0, 0.0, 0.0), heading_rad=0.0, speed_mps=0.0,
            surface_id="lower", active_portal_id=None, wall_clearance_m=1.0,
            nearest_neighbor_dist_m=4.0, preferred_speed_mps=1.0,
            neighbors=(), portals=(), places={}, events=("goal_reached",),
        )
        self.assertEqual(mind.decide(obs, state).target_xyz, upstairs)
        self.assertEqual(state.active_goal_index, 2)
        self.assertIsNone(state.dwell_until_s)
        self.assertEqual(mind.decide(obs, state).mode, "move")
        above = replace(obs, surface_id="upper", position_xyz=upstairs)
        self.assertEqual(mind.decide(above, state).mode, "hold")
        self.assertEqual(mind.decide(replace(above, time_s=0.5), state).mode, "hold")
        self.assertEqual(mind.decide(replace(above, time_s=1.0), state).target_xyz, far)

    def _two_place_scene(self) -> gc.NavScene:
        return (
            gc.NavSceneBuilder()
            .add_box_surface("floor", 0.0, 0.0, 16.0, 10.0, z=0.0)
            .add_place(
                "bar",
                (8.0, 5.0, 0.0),
                radius_m=0.6,
                capacity=1,
                gaze_target_xyz=(8.0, 9.0, 1.2),
                queue_anchor_xyz=(6.4, 5.0, 0.0),
                queue_direction_xy=(-1.0, 0.0),
                dwell_range_s=(2.0, 2.0),
                action_tags=("order_drink",),
            )
            .add_place(
                "lounge",
                (13.0, 5.0, 0.0),
                radius_m=0.6,
                capacity=2,
                gaze_target_xyz=(13.0, 9.0, 1.0),
                dwell_range_s=(2.0, 2.0),
                action_tags=("relax_lounge",),
            )
            .build()
        )

    def test_goal_queue_waits_faithfully_in_queue_advances_and_faces_gaze_target(self) -> None:
        scene = self._two_place_scene()
        avatars = [
            gc.AvatarSpec(
                "first",
                (8.0, 5.0, 0.0),
                start_heading_rad=0.0,
                mind=gc.GoalQueueMind(
                    [
                        gc.GoToPlace("bar", dwell_s=2.5),
                        gc.GoToPlace("lounge", dwell_s=2.0),
                    ]
                ),
            ),
            gc.AvatarSpec(
                "second",
                (6.4, 5.0, 0.0),
                start_heading_rad=0.0,
                # Short patience must NOT cause scripted GoalQueueMind to skip its assigned beat.
                profile=gc.AvatarProfile(persona=gc.Persona(patience_s=0.5)),
                mind=gc.GoalQueueMind([gc.GoToPlace("bar", dwell_s=3.0)]),
            ),
        ]
        trace = gc.Simulation(scene, avatars, seed=21, config=gc.SimConfig(steering="powerlaw")).run(10.0)
        av1 = trace.avatars["first"]
        av2 = trace.avatars["second"]

        # First uses place.action_tags[0] ("order_drink") and rotates toward +Y gaze target (pi/2).
        interact1 = [s for s in av1.behavior_spans if s.mode == "interact" and s.action_tag == "order_drink"]
        self.assertGreaterEqual(len(interact1), 1)

        # Second queued first, then promoted into "bar" slot and completed "order_drink" facing +Y!
        modes2 = [s.mode for s in av2.behavior_spans]
        self.assertIn("queue", modes2)
        self.assertIn("interact", modes2)
        self.assertLess(modes2.index("queue"), modes2.index("interact"))
        self.assertTrue(any(s.action_tag == "order_drink" for s in av2.behavior_spans if s.mode == "interact"))
        # Check heading converged toward +Y (pi/2) during interact dwell.
        interact2 = next(s for s in av2.behavior_spans if s.mode == "interact")
        end_idx = int(round(interact2.t_end_s / trace.dt_s)) - 1
        end_idx = max(0, min(end_idx, len(av2.headings_rad) - 1))
        ang_err = abs(math.atan2(math.sin(float(av2.headings_rad[end_idx]) - math.pi / 2.0), math.cos(float(av2.headings_rad[end_idx]) - math.pi / 2.0)))
        self.assertLess(ang_err, 0.25)

    def test_impatient_roaming_persona_reroutes_and_distinct_personas_vary_deterministically(self) -> None:
        scene = self._two_place_scene()
        # Blocker holds "bar" for the entire episode; impatient roamer prefers "bar" strongly
        # via affinity, queues briefly, then abandons after patience_s=1.0s to visit "lounge".
        blocker = gc.AvatarSpec(
            "blocker",
            (8.0, 5.0, 0.0),
            mind=gc.GoalQueueMind([gc.GoToPlace("bar", dwell_s=15.0)]),
        )
        impatient_persona = gc.Persona(
            pace_scale=1.15,
            dwell_scale=0.8,
            patience_s=1.0,
            place_affinities={"bar": 5.0, "lounge": 0.0},
        )
        roamer = gc.AvatarSpec(
            "impatient",
            (6.4, 5.0, 0.0),
            profile=gc.AvatarProfile(persona=impatient_persona),
            mind=gc.UtilityRoamMind(candidate_places=("bar", "lounge")),
        )
        t1 = gc.Simulation(scene, [blocker, roamer], seed=33, config=gc.SimConfig(steering="powerlaw")).run(12.0)
        t2 = gc.Simulation(scene, [blocker, roamer], seed=33, config=gc.SimConfig(steering="powerlaw")).run(12.0)
        self.assertEqual(t1.audit.fingerprint, t2.audit.fingerprint)
        spans = t1.avatars["impatient"].behavior_spans
        self.assertTrue(any(s.mode == "queue" for s in spans))
        self.assertTrue(any(s.action_tag == "relax_lounge" for s in spans))

        # Distinct pace personas produce measurably different travel speeds deterministically.
        slow = gc.AvatarSpec(
            "slow",
            (2.0, 2.0, 0.0),
            profile=gc.AvatarProfile(persona=gc.Persona(pace_scale=0.70, dwell_scale=1.5)),
            mind=gc.UtilityRoamMind(candidate_places=("lounge",), speed_range_mps=(1.0, 1.0)),
        )
        fast = gc.AvatarSpec(
            "fast",
            (2.0, 8.0, 0.0),
            profile=gc.AvatarProfile(persona=gc.Persona(pace_scale=1.35, dwell_scale=0.6)),
            mind=gc.UtilityRoamMind(candidate_places=("lounge",), speed_range_mps=(1.0, 1.0)),
        )
        tr_pace = gc.Simulation(scene, [slow, fast], seed=44, config=gc.SimConfig(steering="powerlaw")).run(6.0)
        self.assertGreater(
            float(tr_pace.avatars["fast"].speeds_mps.max()),
            float(tr_pace.avatars["slow"].speeds_mps.max()) + 0.35,
        )

    def test_hysteresis_holds_non_urgent_roam_gait_while_custom_mind_stays_unfiltered(self) -> None:
        scene = self._two_place_scene()

        class FlippingCustomMind:
            def decide(self, obs: gc.Observation, state: gc.MindState) -> gc.MindDecision:
                del state
                if obs.time_s < 0.45:
                    return gc.MindDecision(mode="move", target_xyz=(12.0, 2.0, 0.0), preferred_speed_mps=1.0, gait="walk", action_tag="phase_1")
                return gc.MindDecision(mode="hold", gait="stand", action_tag="phase_2")

        # Verify custom mind switches immediately at ~0.5s even with min_state_dwell_s=2.0s.
        tr_custom = gc.Simulation(
            scene,
            [gc.AvatarSpec("custom", (2.0, 2.0, 0.0), mind=FlippingCustomMind())],
            seed=55,
            config=gc.SimConfig(steering="powerlaw", min_state_dwell_s=2.0),
        ).run(1.5)
        tags = [s.action_tag for s in tr_custom.avatars["custom"].behavior_spans]
        self.assertEqual(tags, ["phase_1", "phase_2"])
        self.assertLess(tr_custom.avatars["custom"].behavior_spans[0].t_end_s, 0.8)

        # Verify UtilityRoamMind holds its committed gait when roam_speed_mps fluctuates within min_state_dwell_s.
        mind = gc.UtilityRoamMind(candidate_places=("lounge",), speed_range_mps=(1.0, 1.0))
        import numpy as np

        st = gc.MindState(rng=np.random.default_rng(1))
        pl_obs = {
            "lounge": gc.PlaceObs("lounge", (13.0, 5.0, 0.0), "floor", 0.6, 2, 0),
        }

        def mk_obs(t: float) -> gc.Observation:
            return gc.Observation(
                time_s=t,
                avatar_id="r",
                role="visitor",
                position_xyz=(2.0, 5.0, 0.0),
                velocity_xyz=(1.0, 0.0, 0.0),
                heading_rad=0.0,
                speed_mps=1.0,
                surface_id="floor",
                active_portal_id=None,
                wall_clearance_m=1.0,
                nearest_neighbor_dist_m=5.0,
                preferred_speed_mps=1.0,
                neighbors=(),
                portals=(),
                places=pl_obs,
                min_state_dwell_s=2.0,
            )

        d0 = mind.decide(mk_obs(0.0), st)
        self.assertEqual(d0.gait, "walk")
        st.roam_speed_mps = 0.65  # would normally map to "stroll"
        d_early = mind.decide(mk_obs(0.6), st)
        self.assertEqual(d_early.gait, "walk")  # held by 2.0s hysteresis
        d_after = mind.decide(mk_obs(2.2), st)
        self.assertEqual(d_after.gait, "stroll")  # allowed once min_state_dwell_s elapsed

    def test_companion_mind_trails_through_narrow_aisle_and_mirrors_single_capacity_dwell(self) -> None:
        # Open left room (x in [0, 5]), narrow 1.3m corridor (x in [5, 9], y in [2.35, 3.65]), open right room (x in [9, 15]).
        exterior = [
            (0.0, 0.0),
            (5.0, 0.0),
            (5.0, 2.35),
            (9.0, 2.35),
            (9.0, 0.0),
            (15.0, 0.0),
            (15.0, 6.0),
            (9.0, 6.0),
            (9.0, 3.65),
            (5.0, 3.65),
            (5.0, 6.0),
            (0.0, 6.0),
        ]
        batch = gc.bake_from_polygons("hall", exterior, elevation_z=0.0)
        b = gc.NavSceneBuilder()
        batch.add_to_builder(b)
        b.add_place(
            "exhibit",
            (12.5, 3.0, 0.0),
            radius_m=0.55,
            capacity=1,
            gaze_target_xyz=(14.5, 3.0, 1.4),
            action_tags=("view_exhibit",),
        )
        scene = b.build()

        avatars = [
            gc.AvatarSpec(
                "leader",
                (2.5, 3.0, 0.0),
                mind=gc.GoalQueueMind([gc.GoToPlace("exhibit", dwell_s=4.0)]),
            ),
            gc.AvatarSpec(
                "friend",
                (1.8, 2.2, 0.0),
                mind=gc.CompanionMind("leader", side_offset_m=0.78, follow_distance_m=1.1),
            ),
        ]
        trace = gc.Simulation(scene, avatars, seed=77, config=gc.SimConfig(steering="powerlaw")).run(16.0)
        self.assertEqual(trace.audit.deadlock_warnings, ())
        av_l = trace.avatars["leader"]
        av_f = trace.avatars["friend"]

        # Both reached the right room cleanly and stayed close without overlapping.
        self.assertGreater(float(av_l.positions_xyz[-1, 0]), 11.8)
        self.assertGreater(float(av_f.positions_xyz[-1, 0]), 11.0)
        end_dist = math.hypot(
            float(av_l.positions_xyz[-1, 0] - av_f.positions_xyz[-1, 0]),
            float(av_l.positions_xyz[-1, 1] - av_f.positions_xyz[-1, 1]),
        )
        self.assertLess(end_dist, 1.8)
        self.assertGreater(end_dist, 0.50)

        # Companion never queued behind its own leader at the capacity=1 place and mirrored dwell with peer tag.
        self.assertFalse(any(s.mode == "queue" for s in av_f.behavior_spans))
        self.assertTrue(
            any(
                s.mode == "interact" and s.interaction_peer_id == "leader"
                for s in av_f.behavior_spans
            )
        )
        self.assertTrue(all(s.interaction_peer_id == "leader" for s in av_f.behavior_spans))


if __name__ == "__main__":
    unittest.main()
