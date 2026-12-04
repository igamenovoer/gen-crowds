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

    def test_pace_aware_mind_determinism_dwell_floor_and_distribution_sensitivity(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("corridor", 0.0, 0.0, 60.0, 10.0, z=0.0)
            .build()
        )
        regimes = (
            gc.PaceRegime("stroll_band", 0.65, bounds_mps=(0.45, 0.85)),
            gc.PaceRegime("walk_band", 1.15, bounds_mps=(0.95, 1.40)),
            gc.PaceRegime("brisk_band", 1.45),
            gc.PaceRegime("jog_band", 1.85, bounds_mps=(1.60, 2.20)),
        )
        policy_mix = gc.PacePolicy(
            regimes=regimes,
            dwell=gc.PaceDwellDistribution(kind="uniform", min_s=2.5, max_s=4.5),
            initial_weights={
                "stroll_band": 0.25,
                "walk_band": 0.25,
                "brisk_band": 0.25,
                "jog_band": 0.25,
            },
            transition_matrix={
                "stroll_band": {"walk_band": 0.5, "brisk_band": 0.5},
                "walk_band": {"brisk_band": 0.5, "jog_band": 0.5},
                "brisk_band": {"jog_band": 0.5, "stroll_band": 0.5},
                "jog_band": {"stroll_band": 0.5, "walk_band": 0.5},
            },
            eta_bias_strength=0.0,
            urgency_override=False,
        )
        goals = [
            gc.GoToPoint((55.0, 5.0, 0.0), dwell_s=1.0),
            gc.GoToPoint((5.0, 5.0, 0.0), dwell_s=1.0),
        ]
        # Reusing the exact same PaceAwareMind instance across two identical runs must replay identically.
        shared_mind = gc.PaceAwareMind(gc.GoalQueueMind(goals), policy_mix)
        profile = gc.AvatarProfile(preferred_speed_mps=1.1, max_speed_mps=2.2)

        def run_with(mind: gc.Mind, seed: int) -> gc.SimulationTrace:
            avatar = gc.AvatarSpec("walker-pace", (3.0, 5.0, 0.0), profile=profile, mind=mind)
            return gc.Simulation(
                scene,
                [avatar],
                seed=seed,
                config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=2.0, steering="orca"),
            ).run(22.0)

        trace_a = run_with(shared_mind, seed=101)
        trace_b = run_with(shared_mind, seed=101)
        self.assertEqual(trace_a.audit.fingerprint, trace_b.audit.fingerprint)
        np.testing.assert_array_equal(
            trace_a.avatars["walker-pace"].positions_xyz,
            trace_b.avatars["walker-pace"].positions_xyz,
        )
        spans_a = trace_a.avatars["walker-pace"].behavior_spans
        self.assertEqual(spans_a, trace_b.avatars["walker-pace"].behavior_spans)

        # Every non-terminal moving regime span must persist for at least min_s = 2.5 s.
        move_spans = [sp for sp in spans_a if sp.mode == "move"]
        self.assertGreaterEqual(len(move_spans), 4)
        for sp in move_spans[:-1]:
            if sp.t_end_s < trace_a.timestamps_s[-1] - 1e-6:
                self.assertGreaterEqual(sp.t_end_s - sp.t_start_s, 2.5 - 1e-6)
        self.assertTrue(all(sp.action_tag.startswith("move_pace_") for sp in move_spans))

        # Different seed alters realized regime sequence.
        trace_other_seed = run_with(shared_mind, seed=202)
        seq_a = [(sp.gait, sp.action_tag, round(sp.t_start_s, 3)) for sp in move_spans]
        seq_other = [
            (sp.gait, sp.action_tag, round(sp.t_start_s, 3))
            for sp in trace_other_seed.avatars["walker-pace"].behavior_spans
            if sp.mode == "move"
        ]
        self.assertNotEqual(seq_a, seq_other)

        # Different caller transition distribution (shifted exponential biased toward jog) alters distribution.
        policy_jog_heavy = gc.PacePolicy(
            regimes=regimes,
            dwell=gc.PaceDwellDistribution(
                kind="exponential", min_s=2.0, max_s=5.0, mean_extra_s=1.0
            ),
            initial_weights={"jog_band": 1.0},
            transition_matrix={
                r.name: {"jog_band": 0.95, "brisk_band": 0.05} for r in regimes
            },
            eta_bias_strength=0.0,
            urgency_override=False,
        )
        trace_jog = run_with(gc.PaceAwareMind(gc.GoalQueueMind(goals), policy_jog_heavy), seed=101)
        jog_spans = [
            sp for sp in trace_jog.avatars["walker-pace"].behavior_spans if sp.mode == "move"
        ]
        jog_time = sum(sp.t_end_s - sp.t_start_s for sp in jog_spans if sp.gait == "jog")
        mix_jog_time = sum(sp.t_end_s - sp.t_start_s for sp in move_spans if sp.gait == "jog")
        self.assertGreater(jog_time, mix_jog_time)

    def test_pace_aware_mind_compiles_four_gaits_and_same_gait_distinct_regimes(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("track", 0.0, 0.0, 80.0, 10.0, z=0.0)
            .build()
        )
        # 1) Deterministic cycle through all four moving gaits -> 4 distinct MotionActs with true gaits.
        four_regimes = (
            gc.PaceRegime("slow", 0.65),
            gc.PaceRegime("normal", 1.10),
            gc.PaceRegime("brisk", 1.45),
            gc.PaceRegime("fast", 1.85),
        )
        policy_cycle = gc.PacePolicy(
            regimes=four_regimes,
            dwell=gc.PaceDwellDistribution(kind="fixed", min_s=2.5),
            initial_weights={"slow": 1.0},
            transition_matrix={
                "slow": {"normal": 1.0},
                "normal": {"brisk": 1.0},
                "brisk": {"fast": 1.0},
                "fast": {"slow": 1.0},
            },
            eta_bias_strength=0.0,
            urgency_override=False,
        )
        profile = gc.AvatarProfile(preferred_speed_mps=1.1, max_speed_mps=2.2)
        avatar = gc.AvatarSpec(
            "runner",
            (2.0, 5.0, 0.0),
            profile=profile,
            mind=gc.PaceAwareMind(
                gc.GoalQueueMind([gc.GoToPoint((75.0, 5.0, 0.0), dwell_s=1.0)]),
                policy_cycle,
            ),
        )
        trace = gc.Simulation(
            scene,
            [avatar],
            seed=7,
            config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=2.0, steering="orca"),
        ).run(10.5)
        ep = gc.compile_crowd_episode(scene, trace, avatar_profiles={"runner": profile})
        move_acts = [a for a in ep.avatars["runner"].acts if a.mode == "move"]
        self.assertEqual(
            [a.gait for a in move_acts[:4]],
            ["stroll", "walk", "brisk_walk", "jog"],
        )
        self.assertEqual(
            [a.action_tag for a in move_acts[:4]],
            ["move_pace_slow", "move_pace_normal", "move_pace_brisk", "move_pace_fast"],
        )

        # 2) Two distinct regimes sharing gait="walk" still compile into separate MotionActs.
        same_gait_policy = gc.PacePolicy(
            regimes=(
                gc.PaceRegime("walk_easy", 0.95),
                gc.PaceRegime("walk_firm", 1.25),
            ),
            dwell=gc.PaceDwellDistribution(kind="fixed", min_s=2.5),
            initial_weights={"walk_easy": 1.0},
            transition_matrix={
                "walk_easy": {"walk_firm": 1.0},
                "walk_firm": {"walk_easy": 1.0},
            },
            eta_bias_strength=0.0,
            urgency_override=False,
        )
        avatar2 = gc.AvatarSpec(
            "walker-bands",
            (2.0, 5.0, 0.0),
            profile=profile,
            mind=gc.PaceAwareMind(
                gc.GoalQueueMind([gc.GoToPoint((60.0, 5.0, 0.0), dwell_s=1.0)]),
                same_gait_policy,
            ),
        )
        trace2 = gc.Simulation(
            scene,
            [avatar2],
            seed=7,
            config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=2.0, steering="orca"),
        ).run(6.0)
        ep2 = gc.compile_crowd_episode(scene, trace2, avatar_profiles={"walker-bands": profile})
        move_acts2 = [a for a in ep2.avatars["walker-bands"].acts if a.mode == "move"]
        self.assertGreaterEqual(len(move_acts2), 2)
        self.assertEqual(move_acts2[0].gait, "walk")
        self.assertEqual(move_acts2[1].gait, "walk")
        self.assertEqual(move_acts2[0].action_tag, "move_pace_walk_easy")
        self.assertEqual(move_acts2[1].action_tag, "move_pace_walk_firm")

    def test_pace_aware_mind_eta_adaptation_and_non_moving_place_queue_semantics(self) -> None:
        scene = (
            gc.NavSceneBuilder()
            .add_box_surface("hall", 0.0, 0.0, 40.0, 12.0, z=0.0)
            .add_place("desk", (34.0, 6.0, 0.0), radius_m=0.6, capacity=1)
            .build()
        )
        regimes = (
            gc.PaceRegime("slow", 0.65),
            gc.PaceRegime("normal", 1.15),
            gc.PaceRegime("fast", 1.85),
        )
        policy_eta = gc.PacePolicy(
            regimes=regimes,
            dwell=gc.PaceDwellDistribution(kind="fixed", min_s=2.0),
            initial_weights={"slow": 0.5, "normal": 0.25, "fast": 0.25},
            transition_matrix={
                "slow": {"slow": 0.4, "normal": 0.3, "fast": 0.3},
                "normal": {"slow": 0.3, "normal": 0.4, "fast": 0.3},
                "fast": {"slow": 0.3, "normal": 0.3, "fast": 0.4},
            },
            eta_bias_strength=2.5,
            urgency_override=True,
        )
        profile = gc.AvatarProfile(preferred_speed_mps=1.1, max_speed_mps=2.2)

        # Tight deadline (~20s for 32m -> ~1.6 m/s needed) vs relaxed deadline (~60s -> ~0.53 m/s needed).
        def run_eta(deadline_s: float) -> gc.SimulationTrace:
            mind = gc.PaceAwareMind(
                gc.GoalQueueMind([gc.GoToPlace("desk", dwell_s=2.0)]),
                policy_eta,
                leg_deadlines_s={"goal-0": deadline_s},
            )
            av = gc.AvatarSpec("traveler", (2.0, 6.0, 0.0), profile=profile, mind=mind)
            return gc.Simulation(
                scene,
                [av],
                seed=19,
                config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=2.0, steering="orca"),
            ).run(24.0)

        trace_tight = run_eta(20.0)
        trace_relaxed = run_eta(60.0)
        tr_tight = trace_tight.avatars["traveler"]
        tr_relaxed = trace_relaxed.avatars["traveler"]

        # Tight deadline reaches desk and interacts; relaxed deadline travels slower.
        self.assertIn("interact", [sp.mode for sp in tr_tight.behavior_spans])
        tight_move_spans = [sp for sp in tr_tight.behavior_spans if sp.mode == "move"]
        relaxed_move_spans = [sp for sp in tr_relaxed.behavior_spans if sp.mode == "move"]
        self.assertTrue(any(sp.gait == "jog" for sp in tight_move_spans))
        self.assertGreater(
            float(np.mean(tr_tight.speeds_mps[:300])),
            float(np.mean(tr_relaxed.speeds_mps[:300])),
        )
        # Non-terminal moving spans still stay steady for at least min_s = 2.0 s (no per-tick jitter).
        for sp in tight_move_spans[:-1]:
            self.assertGreaterEqual(sp.t_end_s - sp.t_start_s, 2.0 - 1e-6)

        # Place capacity-1 FIFO queuing and Hold/interact preservation under PaceAwareMind.
        occupier = gc.AvatarSpec(
            "occupier",
            (34.0, 6.0, 0.0),
            profile=profile,
            mind=gc.GoalQueueMind(
                [gc.GoToPlace("desk", dwell_s=8.0), gc.GoToPoint((18.0, 6.0, 0.0), dwell_s=2.0)]
            ),
        )
        queuer = gc.AvatarSpec(
            "queuer",
            (31.0, 6.0, 0.0),
            profile=profile,
            mind=gc.PaceAwareMind(
                gc.GoalQueueMind(
                    [gc.Hold(1.0, action_tag="wait_start"), gc.GoToPlace("desk", dwell_s=2.0)]
                ),
                policy_eta,
            ),
        )
        trace_q = gc.Simulation(
            scene,
            [occupier, queuer],
            seed=5,
            config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=2.0, steering="orca"),
        ).run(16.0)
        q_modes = [sp.mode for sp in trace_q.avatars["queuer"].behavior_spans]
        q_tags = [sp.action_tag for sp in trace_q.avatars["queuer"].behavior_spans]
        self.assertIn("hold", q_modes)
        self.assertIn("wait_start", q_tags)
        self.assertIn("queue", q_modes)
        self.assertIn("interact", q_modes)
