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

    def test_gait_for_speed_exports_and_validation(self) -> None:
        from gen_crowds import sim as gc_sim
        from gen_crowds.sim import mind as gc_mind

        self.assertIs(gc.gait_for_speed, gc_sim.gait_for_speed)
        self.assertIs(gc_mind._gait_for_speed, gc.gait_for_speed)
        for name in (
            "DwellDistributionKind",
            "PaceRegime",
            "PaceDwellDistribution",
            "PacePolicy",
            "PaceAwareMind",
            "gait_for_speed",
        ):
            self.assertTrue(hasattr(gc, name), name)
            self.assertTrue(hasattr(gc_sim, name), name)

        self.assertEqual(gc.gait_for_speed(0.0), "stand")
        self.assertEqual(gc.gait_for_speed(0.1), "stand")
        self.assertEqual(gc.gait_for_speed(0.65), "stroll")
        self.assertEqual(gc.gait_for_speed(0.89), "stroll")
        self.assertEqual(gc.gait_for_speed(0.9), "walk")
        self.assertEqual(gc.gait_for_speed(1.29), "walk")
        self.assertEqual(gc.gait_for_speed(1.3), "brisk_walk")
        self.assertEqual(gc.gait_for_speed(1.59), "brisk_walk")
        self.assertEqual(gc.gait_for_speed(1.6), "jog")
        self.assertEqual(gc.gait_for_speed(2.2), "jog")

        with self.assertRaises(ValueError):
            gc.gait_for_speed(float("nan"))
        with self.assertRaises(ValueError):
            gc.gait_for_speed(float("inf"))
        with self.assertRaises(ValueError):
            gc.gait_for_speed(True)  # type: ignore[arg-type]

    def test_pace_types_validation_and_dwell_sampling(self) -> None:
        import numpy as np

        # Valid dwell distributions and deterministic sampling bounds.
        d_fixed = gc.PaceDwellDistribution(kind="fixed", min_s=3.5)
        d_unif = gc.PaceDwellDistribution(kind="uniform", min_s=2.0, max_s=5.0)
        d_exp = gc.PaceDwellDistribution(kind="exponential", min_s=2.5, mean_extra_s=1.5)
        d_exp_cap = gc.PaceDwellDistribution(
            kind="exponential", min_s=2.5, max_s=6.0, mean_extra_s=3.0
        )

        rng_a = np.random.default_rng(11)
        rng_b = np.random.default_rng(11)
        self.assertEqual(d_fixed.sample(rng_a), 3.5)
        unif_draws = [d_unif.sample(rng_a) for _ in range(30)]
        self.assertTrue(all(2.0 <= x <= 5.0 for x in unif_draws))
        self.assertEqual(d_fixed.sample(rng_b), 3.5)
        self.assertEqual(unif_draws, [d_unif.sample(rng_b) for _ in range(30)])
        exp_draws = [d_exp.sample(rng_a) for _ in range(30)]
        self.assertTrue(all(x >= 2.5 for x in exp_draws))
        cap_draws = [d_exp_cap.sample(rng_a) for _ in range(50)]
        self.assertTrue(all(2.5 <= x <= 6.0 for x in cap_draws))

        # Invalid dwell distributions.
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="gamma", min_s=2.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="fixed", min_s=0.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="fixed", min_s=-1.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="fixed", min_s=3.0, max_s=5.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="fixed", min_s=3.0, mean_extra_s=1.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="uniform", min_s=3.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="uniform", min_s=5.0, max_s=3.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="uniform", min_s=2.0, max_s=4.0, mean_extra_s=1.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="exponential", min_s=2.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="exponential", min_s=2.0, mean_extra_s=0.0)
        with self.assertRaises(ValueError):
            gc.PaceDwellDistribution(kind="exponential", min_s=5.0, max_s=3.0, mean_extra_s=1.0)

        # Valid PaceRegimes (auto-derived moving gaits + explicit override + bounds).
        r_stroll = gc.PaceRegime("slow", 0.65, bounds_mps=(0.45, 0.85))
        r_walk = gc.PaceRegime("ordinary", 1.15, bounds_mps=(0.95, 1.40))
        r_brisk = gc.PaceRegime("brisk", 1.45)
        r_jog = gc.PaceRegime("fast", 1.85, bounds_mps=(1.60, 2.20), min_dwell_s=2.5, max_dwell_s=4.5)
        r_override = gc.PaceRegime("gentle_walk", 0.85, gait="walk")
        self.assertEqual(r_stroll.gait, "stroll")
        self.assertEqual(r_walk.gait, "walk")
        self.assertEqual(r_brisk.gait, "brisk_walk")
        self.assertEqual(r_jog.gait, "jog")
        self.assertEqual(r_override.gait, "walk")

        # Invalid PaceRegimes.
        with self.assertRaises(ValueError):
            gc.PaceRegime("", 1.0)
        with self.assertRaises(ValueError):
            gc.PaceRegime("   ", 1.0)
        with self.assertRaises(ValueError):
            gc.PaceRegime("zero", 0.0)
        with self.assertRaises(ValueError):
            gc.PaceRegime("neg", -0.8)
        with self.assertRaises(ValueError):
            gc.PaceRegime("stand_explicit", 1.0, gait="stand")
        with self.assertRaises(ValueError):
            gc.PaceRegime("stand_derived", 0.05)
        with self.assertRaises(ValueError):
            gc.PaceRegime("inverted_dwell", 1.0, min_dwell_s=5.0, max_dwell_s=2.0)
        with self.assertRaises(ValueError):
            gc.PaceRegime("inverted_bounds", 1.0, bounds_mps=(1.5, 0.8))
        with self.assertRaises(ValueError):
            gc.PaceRegime("outside_bounds", 1.8, bounds_mps=(0.8, 1.4))

        # Valid PacePolicy (including partial rows, omitted transition rows, and budget).
        policy = gc.PacePolicy(
            regimes=(r_stroll, r_walk, r_brisk, r_jog),
            dwell=d_unif,
            initial_weights={"slow": 1.0, "ordinary": 2.0},
            transition_matrix={"slow": {"ordinary": 0.7, "fast": 0.3}},
            eta_bias_strength=1.5,
            urgency_override=True,
            pace_budget_seconds={"slow": 4.0, "fast": 4.0},
            sustained_seconds=3.0,
            post_midpoint_change_s=15.0,
        )
        self.assertEqual(policy.action_tag_for("slow"), "move_pace_slow")
        self.assertEqual(policy.effective_dwell("fast").min_s, 2.5)
        self.assertEqual(policy.effective_dwell("fast").max_s, 4.5)
        self.assertEqual(policy.effective_dwell("slow"), d_unif)

        # Collision-free move_pace_<slug> disambiguation for punctuation-colliding names.
        p_collide = gc.PacePolicy(
            regimes=(gc.PaceRegime("walk-1", 1.0), gc.PaceRegime("walk_1", 1.2)),
            dwell=d_fixed,
        )
        self.assertEqual(p_collide.action_tag_for("walk-1"), "move_pace_walk_1")
        self.assertEqual(p_collide.action_tag_for("walk_1"), "move_pace_walk_1_2")

        # Invalid PacePolicies.
        with self.assertRaises(ValueError):
            gc.PacePolicy(regimes=(), dwell=d_fixed)
        with self.assertRaises(ValueError):
            gc.PacePolicy(regimes=(gc.PaceRegime("a", 1.0), gc.PaceRegime("a", 1.2)), dwell=d_fixed)
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(gc.PaceRegime("a", 1.0, min_dwell_s=6.0),),
                dwell=gc.PaceDwellDistribution(kind="uniform", min_s=2.0, max_s=4.0),
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(regimes=(r_stroll, r_walk), dwell=d_fixed, initial_weights={})
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                initial_weights={"slow": 0.0, "ordinary": 0.0},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                initial_weights={"slow": -0.5, "ordinary": 1.0},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                initial_weights={"ghost": 1.0},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                transition_matrix={"ghost": {"slow": 1.0}},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                transition_matrix={"slow": {"ghost": 1.0}},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                transition_matrix={"slow": {"slow": -0.1, "ordinary": 1.0}},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                transition_matrix={"slow": {"slow": 0.0, "ordinary": 0.0}},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                transition_matrix={"slow": {}},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                pace_budget_seconds={"ghost": 3.0},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                pace_budget_seconds={"slow": -1.0},
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(regimes=(r_stroll, r_walk), dwell=d_fixed, eta_bias_strength=-0.1)
        with self.assertRaises(ValueError):
            gc.PacePolicy(
                regimes=(r_stroll, r_walk),
                dwell=d_fixed,
                urgency_override="yes",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            gc.PacePolicy(regimes=(r_stroll, r_walk), dwell=d_fixed, sustained_seconds=-0.5)
        with self.assertRaises(ValueError):
            gc.PacePolicy(regimes=(r_stroll, r_walk), dwell=d_fixed, post_midpoint_change_s=-1.0)

    def test_pace_aware_mind_preserves_non_moving_states_and_modulates_eta_and_budgets(self) -> None:
        from types import MappingProxyType
        import numpy as np

        def make_obs(
            time_s: float,
            pos_x: float = 0.0,
            speed_mps: float = 0.0,
        ) -> gc.Observation:
            return gc.Observation(
                time_s=time_s,
                avatar_id="a1",
                role="visitor",
                position_xyz=(pos_x, 0.0, 0.0),
                velocity_xyz=(speed_mps, 0.0, 0.0),
                heading_rad=0.0,
                speed_mps=speed_mps,
                surface_id="floor",
                active_portal_id=None,
                wall_clearance_m=2.0,
                nearest_neighbor_dist_m=5.0,
                preferred_speed_mps=1.1,
                neighbors=(),
                portals=(),
                places=MappingProxyType({}),
                events=(),
            )

        # 1) Preserves non-moving decisions (hold, interact, queue, yield) unchanged.
        scripted_decisions = [
            gc.MindDecision(mode="hold", gait="stand", action_tag="initial_hold", goal_id="g0"),
            gc.MindDecision(
                mode="move",
                target_xyz=(20.0, 0.0, 0.0),
                preferred_speed_mps=1.1,
                gait="walk",
                action_tag="move_walk",
                goal_id="g1",
            ),
            gc.MindDecision(
                mode="queue",
                target_xyz=(5.0, 0.0, 0.0),
                target_place_id="p1",
                preferred_speed_mps=0.8,
                gait="walk",
                action_tag="queue_place",
                goal_id="g1",
            ),
            gc.MindDecision(
                mode="interact",
                target_place_id="p1",
                gait="stand",
                action_tag="browse",
                goal_id="g1",
            ),
            gc.MindDecision(
                mode="yield",
                target_xyz=(6.0, 0.0, 0.0),
                preferred_speed_mps=0.5,
                gait="stand",
                action_tag="yield_passage",
                goal_id="g1",
                bottleneck_id="bn-1",
            ),
        ]

        class ScriptedMind:
            def __init__(self, seq: list[gc.MindDecision]) -> None:
                self._seq = seq
                self._idx = 0

            def decide(self, obs: gc.Observation, state: gc.MindState) -> gc.MindDecision:
                del obs, state
                dec = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                return dec

        r_slow = gc.PaceRegime("slow", 0.65, bounds_mps=(0.45, 0.85))
        r_fast = gc.PaceRegime("fast", 1.85, bounds_mps=(1.60, 2.20))
        policy_basic = gc.PacePolicy(
            regimes=(r_slow, r_fast),
            dwell=gc.PaceDwellDistribution(kind="fixed", min_s=3.0),
            initial_weights={"slow": 1.0},
            eta_bias_strength=0.0,
            urgency_override=False,
        )
        mind_pass = gc.PaceAwareMind(ScriptedMind(scripted_decisions), policy_basic)
        st = gc.MindState(rng=np.random.default_rng(1))
        self.assertEqual(mind_pass.decide(make_obs(0.0), st), scripted_decisions[0])
        move_dec = mind_pass.decide(make_obs(1.0), st)
        self.assertEqual(move_dec.mode, "move")
        self.assertEqual(move_dec.gait, "stroll")
        self.assertEqual(move_dec.preferred_speed_mps, 0.65)
        self.assertEqual(move_dec.action_tag, "move_pace_slow")
        self.assertEqual(mind_pass.decide(make_obs(2.0), st), scripted_decisions[2])
        self.assertEqual(mind_pass.decide(make_obs(3.0), st), scripted_decisions[3])
        self.assertEqual(mind_pass.decide(make_obs(4.0), st), scripted_decisions[4])

        # 2) Urgency guard respects min_dwell_s before switching even when next_switch_s is much later,
        #    and rescues even if the Markov transition row gives 0 weight to the fast regime.
        policy_urgent = gc.PacePolicy(
            regimes=(r_slow, r_fast),
            dwell=gc.PaceDwellDistribution(kind="uniform", min_s=2.0, max_s=10.0),
            initial_weights={"slow": 1.0},
            transition_matrix={"slow": {"slow": 1.0, "fast": 0.0}, "fast": {"fast": 1.0}},
            eta_bias_strength=0.0,
            urgency_override=True,
        )
        goals = [gc.GoToPoint((30.0, 0.0, 0.0), dwell_s=1.0)]
        mind_urgent = gc.PaceAwareMind(
            gc.GoalQueueMind(goals),
            policy_urgent,
            leg_deadlines_s={"goal-0": 18.0},
        )
        st_u = gc.MindState(rng=np.random.default_rng(3))
        # At t=0, enters leg; d_rem=30, t_rem=18 -> slow (30/0.65=46.15 > 1.15*18=20.7) is infeasible,
        # so urgency guard already promotes to fast on leg entry!
        dec0 = mind_urgent.decide(make_obs(0.0, pos_x=0.0), st_u)
        self.assertEqual(dec0.gait, "jog")

        # Now start feasible with a long sampled next_switch_s (uniform [2.0, 10.0]), then fall behind schedule.
        # Verify urgency NEVER fires before min_s=2.0, and DOES fire at t=2.0 even though next_switch_s > 5.0.
        goals_short = [gc.GoToPoint((10.0, 0.0, 0.0), dwell_s=1.0)]
        rng_probe = np.random.default_rng(4)
        _ = rng_probe.random()  # regime draw
        expected_dwell = float(rng_probe.uniform(2.0, 10.0))
        self.assertGreater(expected_dwell, 5.0)
        mind_late = gc.PaceAwareMind(
            goals_short,  # also exercises Sequence[Goal] convenience wrapping over GoalQueueMind
            gc.PacePolicy(
                regimes=(r_slow, r_fast),
                dwell=gc.PaceDwellDistribution(kind="uniform", min_s=2.0, max_s=10.0),
                initial_weights={"slow": 1.0},
                transition_matrix={"slow": {"slow": 1.0, "fast": 0.0}, "fast": {"fast": 1.0}},
                eta_bias_strength=0.0,
                urgency_override=True,
            ),
            leg_deadlines_s={"goal-0": 15.0},
        )
        self.assertEqual(len(mind_late.goals), 1)
        st_l = gc.MindState(rng=np.random.default_rng(4))
        self.assertEqual(mind_late.decide(make_obs(0.0, pos_x=0.0), st_l).gait, "stroll")
        # Stalled at x=0.0 -> by t=1.5, 10/0.65=15.38 <= 1.15*13.5=15.52; at t=1.8 (< min_s=2.0),
        # 10/0.65=15.38 > 1.15*13.2=15.18 is already infeasible, yet MUST hold stroll until min_s=2.0!
        self.assertEqual(mind_late.decide(make_obs(1.8, pos_x=0.0), st_l).gait, "stroll")
        # At t=2.0 (>= min_s=2.0 and well before next_switch_s > 5.0), urgency fires and switches to jog!
        self.assertEqual(mind_late.decide(make_obs(2.0, pos_x=0.0), st_l).gait, "jog")

        # 3) Post-midpoint self-transition suppression forces a switch after post_midpoint_change_s
        #    (both mid-leg and when resuming a moving leg after a Hold).
        policy_mid = gc.PacePolicy(
            regimes=(r_slow, r_fast),
            dwell=gc.PaceDwellDistribution(kind="fixed", min_s=2.0),
            initial_weights={"slow": 0.9999, "fast": 0.0001},
            transition_matrix={
                "slow": {"slow": 0.9999, "fast": 0.0001},
                "fast": {"slow": 0.0001, "fast": 0.9999},
            },
            eta_bias_strength=0.0,
            urgency_override=False,
            post_midpoint_change_s=6.0,
        )
        mind_mid = gc.PaceAwareMind(
            gc.GoalQueueMind([gc.GoToPoint((50.0, 0.0, 0.0))]),
            policy_mid,
        )
        st_m = gc.MindState(rng=np.random.default_rng(7))
        self.assertEqual(mind_mid.decide(make_obs(0.0, 0.0), st_m).action_tag, "move_pace_slow")
        self.assertEqual(mind_mid.decide(make_obs(2.0, 1.3), st_m).action_tag, "move_pace_slow")
        self.assertEqual(mind_mid.decide(make_obs(4.0, 2.6), st_m).action_tag, "move_pace_slow")
        # At t=6.0 (>= post_midpoint_change_s=6.0), self-transition to slow is suppressed -> switches to fast!
        self.assertEqual(mind_mid.decide(make_obs(6.0, 3.9), st_m).action_tag, "move_pace_fast")

        # Across-hold post-midpoint leg entry also suppresses repeating the prior committed regime.
        mind_mid_hold = gc.PaceAwareMind(
            gc.GoalQueueMind(
                [
                    gc.GoToPoint((2.0, 0.0, 0.0), tolerance_m=0.5, dwell_s=4.0),
                    gc.GoToPoint((30.0, 0.0, 0.0)),
                ]
            ),
            policy_mid,
        )
        st_mh = gc.MindState(rng=np.random.default_rng(7))
        self.assertEqual(mind_mid_hold.decide(make_obs(0.0, 0.0), st_mh).action_tag, "move_pace_slow")
        # Arrive at t=2.5 -> hold until t=6.5.
        self.assertEqual(mind_mid_hold.decide(make_obs(2.5, 2.0), st_mh).mode, "hold")
        # At t=6.5 (>= post_midpoint_change_s=6.0), enters second leg -> suppresses slow -> picks fast!
        self.assertEqual(mind_mid_hold.decide(make_obs(6.5, 2.0), st_mh).action_tag, "move_pace_fast")

        # 4) Pace-budget + sustained_seconds pressure boosts deficient regime after realized credit.
        policy_budget = gc.PacePolicy(
            regimes=(r_slow, r_fast),
            dwell=gc.PaceDwellDistribution(kind="fixed", min_s=2.0),
            initial_weights={"slow": 1.0},
            transition_matrix={
                "slow": {"slow": 0.5, "fast": 0.5},
                "fast": {"slow": 0.5, "fast": 0.5},
            },
            eta_bias_strength=20.0,
            urgency_override=False,
            pace_budget_seconds={"slow": 2.0, "fast": 4.0},
            sustained_seconds=2.0,
        )
        mind_budget = gc.PaceAwareMind(
            gc.GoalQueueMind([gc.GoToPoint((80.0, 0.0, 0.0))]),
            policy_budget,
        )
        fast_picks = 0
        for seed in range(25):
            st_b = gc.MindState(rng=np.random.default_rng(seed))
            # Enter slow at t=0.0 and realize 2.0s in slow's speed band so only fast has remaining deficit.
            self.assertEqual(mind_budget.decide(make_obs(0.0, 0.0, speed_mps=0.65), st_b).action_tag, "move_pace_slow")
            self.assertEqual(mind_budget.decide(make_obs(1.0, 0.65, speed_mps=0.65), st_b).action_tag, "move_pace_slow")
            dec_after = mind_budget.decide(make_obs(2.0, 1.3, speed_mps=0.65), st_b)
            if dec_after.action_tag == "move_pace_fast":
                fast_picks += 1
        self.assertGreaterEqual(fast_picks, 23)

        # 5) Realized-speed bounds_mps prevents ramp-up ticks from exhausting budget prematurely,
        #    and sustained_seconds keeps deficit positive when total budget was split across short bursts.
        policy_sustained = gc.PacePolicy(
            regimes=(r_slow, r_fast),
            dwell=gc.PaceDwellDistribution(kind="fixed", min_s=2.0),
            initial_weights={"slow": 1.0},
            transition_matrix={
                "slow": {"slow": 0.5, "fast": 0.5},
                "fast": {"slow": 0.5, "fast": 0.5},
            },
            eta_bias_strength=20.0,
            urgency_override=False,
            pace_budget_seconds={"slow": 2.0, "fast": 0.0},
            sustained_seconds=2.0,
        )
        mind_sustained = gc.PaceAwareMind(
            gc.GoalQueueMind([gc.GoToPoint((80.0, 0.0, 0.0))]),
            policy_sustained,
        )
        stay_slow_ramp = 0
        stay_slow_credited = 0
        for seed in range(40):
            st_r = gc.MindState(rng=np.random.default_rng(seed))
            self.assertEqual(
                mind_sustained.decide(make_obs(0.0, 0.0, speed_mps=0.0), st_r).action_tag,
                "move_pace_slow",
            )
            # At t=1.0, speed=0.2 (below slow's bounds_mps=(0.45, 0.85)): ramp-up does NOT credit slow.
            self.assertEqual(
                mind_sustained.decide(make_obs(1.0, 0.2, speed_mps=0.2), st_r).action_tag,
                "move_pace_slow",
            )
            # At t=2.0, speed=0.65 credits only 1.0s (< 2.0s budget & sustained_seconds) -> slow stays boosted.
            if (
                mind_sustained.decide(make_obs(2.0, 0.85, speed_mps=0.65), st_r).action_tag
                == "move_pace_slow"
            ):
                stay_slow_ramp += 1

            st_c = gc.MindState(rng=np.random.default_rng(seed))
            self.assertEqual(
                mind_sustained.decide(make_obs(0.0, 0.0, speed_mps=0.65), st_c).action_tag,
                "move_pace_slow",
            )
            self.assertEqual(
                mind_sustained.decide(make_obs(1.0, 0.65, speed_mps=0.65), st_c).action_tag,
                "move_pace_slow",
            )
            if (
                mind_sustained.decide(make_obs(2.0, 1.3, speed_mps=0.65), st_c).action_tag
                == "move_pace_slow"
            ):
                stay_slow_credited += 1
        self.assertGreaterEqual(stay_slow_ramp, 32)
        self.assertGreater(stay_slow_ramp, stay_slow_credited + 8)

        # Invalid PaceAwareMind constructor arguments.
        with self.assertRaises(TypeError):
            gc.PaceAwareMind("not_a_mind", policy_basic)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            gc.PaceAwareMind(gc.GoalQueueMind(()), "not_a_policy")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gc.PaceAwareMind(gc.GoalQueueMind(()), policy_basic, leg_deadlines_s={"goal-0": -1.0})
        with self.assertRaises(ValueError):
            gc.PaceAwareMind(gc.GoalQueueMind(()), policy_basic, leg_deadlines_s={"": 5.0})
