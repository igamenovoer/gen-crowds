"""Unit tests for Simulation validation, minds, tactical cadence, and steering backend checks."""

import unittest

import gen_crowds as gc


class CountingCustomMind:
    def __init__(self, target_xyz: tuple[float, float, float]) -> None:
        self.target_xyz = target_xyz
        self.call_count = 0
        self.observed_neighbor_ids: list[tuple[str, ...]] = []

    def decide(self, obs: gc.Observation, state: gc.MindState) -> gc.MindDecision:
        del state
        self.call_count += 1
        self.observed_neighbor_ids.append(tuple(n.avatar_id for n in obs.neighbors))
        return gc.MindDecision(
            mode="move",
            target_xyz=self.target_xyz,
            preferred_speed_mps=1.0,
            gait="walk",
            action_tag="custom_walk",
            goal_id="custom",
        )


class MindsAndConfigTests(unittest.TestCase):
    def _flat_scene(self) -> gc.NavScene:
        return (
            gc.NavSceneBuilder()
            .add_box_surface("floor", 0.0, 0.0, 20.0, 20.0, z=0.0)
            .add_box_surface("balcony", 0.0, 0.0, 20.0, 20.0, z=3.0)
            .add_place("p1", (4.0, 10.0, 0.0), radius_m=0.5)
            .add_place("p2", (16.0, 10.0, 0.0), radius_m=0.5)
            .build()
        )

    def test_validation_rejects_bad_profiles_and_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            gc.AvatarProfile(body_radius_m=0.35, planning_radius_m=0.25)
        with self.assertRaises(ValueError):
            gc.AvatarProfile(body_radius_m=0.0)
        with self.assertRaises(ValueError):
            gc.SimConfig(dt_s=0.0)

        scene = self._flat_scene()
        with self.assertRaises(ValueError):
            gc.Simulation(
                scene,
                [
                    gc.AvatarSpec("dup", (2.0, 2.0, 0.0)),
                    gc.AvatarSpec("dup", (4.0, 2.0, 0.0)),
                ],
            )

    def test_explicit_steering_backend_selection_and_invalid_rejection(self) -> None:
        scene = self._flat_scene()
        avatar = gc.AvatarSpec("a1", (2.0, 2.0, 0.0))
        for backend in ("stub", "powerlaw", "orca"):
            with self.subTest(backend=backend):
                sim = gc.Simulation(scene, [avatar], config=gc.SimConfig(steering=backend))
                trace = sim.run(0.2)
                self.assertEqual(len(trace.timestamps_s), 7)

        with self.assertRaises(ValueError):
            gc.SimConfig(steering="unimplemented_backend")  # type: ignore[arg-type]

    def test_tactical_mind_cadence_and_vertical_neighbor_exclusion(self) -> None:
        scene = self._flat_scene()
        mind_ground = CountingCustomMind((18.0, 10.0, 0.0))
        mind_balcony = CountingCustomMind((18.0, 10.0, 3.0))
        sim = gc.Simulation(
            scene,
            [
                gc.AvatarSpec("ground_a", (2.0, 10.0, 0.0), mind=mind_ground, start_surface_id="floor"),
                gc.AvatarSpec("balcony_b", (2.2, 10.0, 3.0), mind=mind_balcony, start_surface_id="balcony"),
            ],
            seed=42,
            config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=5.0, vertical_tolerance_m=1.75),
        )
        trace = sim.run(1.0)
        # 30 locomotion ticks -> 5 Hz tactical ticks (tick 0, 6, 12, 18, 24, 30) = 6 calls.
        self.assertEqual(len(trace.timestamps_s), 31)
        self.assertEqual(mind_ground.call_count, 6)
        self.assertTrue(all(ids == () for ids in mind_ground.observed_neighbor_ids))
        self.assertTrue(all(ids == () for ids in mind_balcony.observed_neighbor_ids))
        self.assertIsNone(trace.audit.closest_pair)

    def test_persona_hysteresis_and_distinct_bottleneck_span_hashing(self) -> None:
        import numpy as np
        from gen_crowds.sim.trace import build_simulation_trace, compress_behavior_spans

        # Persona defaults, sampling determinism, and validation
        p_default = gc.Persona()
        self.assertEqual(p_default.pace_scale, 1.0)
        self.assertEqual(p_default.dwell_scale, 1.0)
        self.assertEqual(p_default.patience_s, 6.0)
        self.assertEqual(dict(p_default.place_affinities), {})

        p1 = gc.Persona.sample(np.random.default_rng(7), place_ids=("b", "a"))
        p2 = gc.Persona.sample(np.random.default_rng(7), place_ids=("a", "b"))
        self.assertEqual(p1, p2)
        self.assertEqual(tuple(p1.place_affinities.keys()), ("a", "b"))

        with self.assertRaises(ValueError):
            gc.Persona(pace_scale=0.0)
        with self.assertRaises(ValueError):
            gc.Persona(dwell_scale=-1.0)
        with self.assertRaises(ValueError):
            gc.Persona(patience_s=-0.5)
        with self.assertRaises(ValueError):
            gc.Persona(place_affinities={"a": float("nan")})
        with self.assertRaises(ValueError):
            gc.AvatarProfile(persona="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gc.SimConfig(min_state_dwell_s=-0.1)

        cfg = gc.SimConfig()
        self.assertEqual(cfg.min_state_dwell_s, 1.5)
        prof = gc.AvatarProfile(persona=p1)
        self.assertEqual(prof.persona, p1)

        # Distinct portal_id vs bottleneck_id on MindDecision, BehaviorSpan, and trace fingerprint
        ts = [0.0, 0.5, 1.0]
        d_bn = [
            gc.MindDecision(mode="yield", action_tag="yield_passage", bottleneck_id="bn-1"),
            gc.MindDecision(mode="yield", action_tag="yield_passage", bottleneck_id="bn-1"),
            gc.MindDecision(mode="move", action_tag="move_walk"),
        ]
        d_pt = [
            gc.MindDecision(mode="yield", action_tag="yield_passage", portal_id="pt-1"),
            gc.MindDecision(mode="yield", action_tag="yield_passage", portal_id="pt-1"),
            gc.MindDecision(mode="move", action_tag="move_walk"),
        ]
        spans_bn = compress_behavior_spans(ts, d_bn)
        spans_pt = compress_behavior_spans(ts, d_pt)
        self.assertEqual(spans_bn[0].bottleneck_id, "bn-1")
        self.assertIsNone(spans_bn[0].portal_id)
        self.assertEqual(spans_pt[0].portal_id, "pt-1")
        self.assertIsNone(spans_pt[0].bottleneck_id)

        zeros3 = np.zeros((3, 3), dtype=np.float64)
        zeros1 = np.zeros(3, dtype=np.float64)
        tr_bn = gc.AvatarTrace("a", zeros3, zeros3, zeros1, zeros1, ("s",) * 3, (None,) * 3, zeros1, zeros1, spans_bn)
        tr_pt = gc.AvatarTrace("a", zeros3, zeros3, zeros1, zeros1, ("s",) * 3, (None,) * 3, zeros1, zeros1, spans_pt)
        sim_bn = build_simulation_trace(seed=1, dt_s=0.5, timestamps_s=ts, avatar_traces={"a": tr_bn}, vertical_tolerance_m=1.75, stall_speed_threshold_mps=0.05, stall_duration_s=3.0)
        sim_pt = build_simulation_trace(seed=1, dt_s=0.5, timestamps_s=ts, avatar_traces={"a": tr_pt}, vertical_tolerance_m=1.75, stall_speed_threshold_mps=0.05, stall_duration_s=3.0)
        self.assertNotEqual(sim_bn.audit.fingerprint, sim_pt.audit.fingerprint)

    def test_observation_exposes_bottlenecks_peers_persona_and_place_affordances(self) -> None:
        captured: list[gc.Observation] = []

        class CaptureMind:
            def decide(self, obs: gc.Observation, state: gc.MindState) -> gc.MindDecision:
                del state
                captured.append(obs)
                return gc.MindDecision(mode="hold", gait="stand", action_tag="stand_idle")

        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("room", 0.0, 0.0, 10.0, 10.0, z=0.0)
            .add_bottleneck(
                "door_bn",
                surface_id="room",
                cross_section_xyz=((5.0, 4.4, 0.0), (5.0, 5.6, 0.0)),
                width_m=1.2,
                lane_capacity=1,
            )
            .add_place(
                "counter",
                (8.0, 5.0, 0.0),
                radius_m=0.6,
                capacity=2,
                gaze_target_xyz=(9.5, 5.0, 1.2),
                dwell_range_s=(2.0, 4.0),
                action_tags=("browse_counter",),
            )
            .build()
        )
        persona = gc.Persona(pace_scale=1.1, dwell_scale=0.8, patience_s=4.5)
        sim = gc.Simulation(
            scene,
            [
                gc.AvatarSpec("a1", (2.0, 5.0, 0.0), profile=gc.AvatarProfile(persona=persona), mind=CaptureMind()),
                gc.AvatarSpec("a2", (8.0, 5.0, 0.0), mind=gc.GoalQueueMind(())),
            ],
            config=gc.SimConfig(steering="stub", min_state_dwell_s=2.25),
        )
        sim.run(0.1)
        self.assertGreaterEqual(len(captured), 1)
        obs = captured[0]
        self.assertEqual(len(obs.bottlenecks), 1)
        self.assertEqual(obs.bottlenecks[0].bottleneck_id, "door_bn")
        self.assertEqual(obs.bottlenecks[0].lane_capacity, 1)
        self.assertTrue(obs.bottlenecks[0].allowed_for_self)
        self.assertIn("a2", obs.peers)
        self.assertEqual(obs.peers["a2"].surface_id, "room")
        self.assertEqual(obs.persona, persona)
        self.assertEqual(obs.min_state_dwell_s, 2.25)
        pl = obs.places["counter"]
        self.assertEqual(pl.occupant_count, 1)
        self.assertEqual(pl.dwell_range_s, (2.0, 4.0))
        self.assertEqual(pl.action_tags, ("browse_counter",))
