"""End-to-end integration tests for the Stage 1 autonomous crowd simulator stub."""

import math
import unittest

import numpy as np

import gen_crowds as gc


class PatrolCustomMind:
    """Caller-defined custom mind alternating between two points."""

    def __init__(self, point_a: tuple[float, float, float], point_b: tuple[float, float, float]) -> None:
        self._points = (point_a, point_b)

    def decide(self, obs: gc.Observation, state: gc.MindState) -> gc.MindDecision:
        idx = int(state.custom.get("idx", 0))
        target = self._points[idx]
        if math.hypot(target[0] - obs.position_xyz[0], target[1] - obs.position_xyz[1]) <= 0.4:
            idx = 1 - idx
            state.custom["idx"] = idx
            target = self._points[idx]
        return gc.MindDecision(
            mode="move",
            target_xyz=target,
            preferred_speed_mps=1.0,
            gait="walk",
            action_tag="patrol_walk",
            goal_id=f"patrol-{idx}",
        )


class Stage1StubSimulationTests(unittest.TestCase):
    def _build_scene(self) -> gc.NavScene:
        return (
            gc.NavSceneBuilder()
            .add_box_surface("plaza", 0.0, 0.0, 16.0, 12.0, z=0.0)
            .add_box_surface("stage", 18.0, 3.0, 24.0, 9.0, z=0.85)
            .add_portal(
                "ramp",
                from_surface="plaza",
                to_surface="stage",
                from_point_xyz=(16.0, 6.0, 0.0),
                to_point_xyz=(18.0, 6.0, 0.85),
                kind="ramp",
                width_m=1.8,
                bidirectional=True,
                allowed=True,
                allowed_roles=("performer",),
            )
            .add_place(
                "fountain",
                (6.0, 6.0, 0.0),
                radius_m=0.8,
                capacity=2,
                gaze_target_xyz=(6.0, 9.0, 1.2),
            )
            .add_place(
                "kiosk",
                (10.0, 3.0, 0.0),
                radius_m=0.8,
                capacity=2,
                gaze_target_xyz=(10.0, 1.0, 1.0),
            )
            .add_place(
                "bandstand",
                (20.5, 6.0, 0.85),
                radius_m=0.8,
                capacity=1,
                gaze_target_xyz=(16.0, 6.0, 1.2),
            )
            .build()
        )

    def _make_avatars(self) -> list[gc.AvatarSpec]:
        return [
            gc.AvatarSpec(
                avatar_id="performer-02",
                start_xyz=(13.0, 6.0, 0.0),
                profile=gc.AvatarProfile(preferred_speed_mps=1.2, role="performer"),
                mind=gc.GoalQueueMind([gc.GoToPlace("bandstand", dwell_s=3.0, gait="walk")]),
            ),
            gc.AvatarSpec(
                avatar_id="visitor-01",
                start_xyz=(2.5, 6.0, 0.0),
                profile=gc.AvatarProfile(preferred_speed_mps=1.1, role="visitor"),
                mind=gc.GoalQueueMind(
                    [
                        gc.GoToPlace("fountain", dwell_s=2.5, gait="walk"),
                        gc.Hold(1.0, action_tag="check_schedule"),
                    ]
                ),
            ),
            gc.AvatarSpec(
                avatar_id="roamer-03",
                start_xyz=(4.0, 2.5, 0.0),
                profile=gc.AvatarProfile(preferred_speed_mps=1.05, role="visitor"),
                mind=gc.UtilityRoamMind(
                    candidate_places=("fountain", "kiosk"),
                    dwell_range_s=(1.5, 2.5),
                    speed_range_mps=(0.85, 1.25),
                ),
            ),
            gc.AvatarSpec(
                avatar_id="guard-04",
                start_xyz=(8.0, 9.5, 0.0),
                profile=gc.AvatarProfile(preferred_speed_mps=1.0, role="visitor"),
                mind=PatrolCustomMind((4.0, 9.5, 0.0), (12.0, 9.5, 0.0)),
            ),
        ]

    def test_mixed_minds_multi_level_trace_spans_and_audit(self) -> None:
        scene = self._build_scene()
        cfg = gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=5.0, steering="stub")
        trace = gc.Simulation(scene, self._make_avatars(), seed=801, config=cfg).run(12.0)

        self.assertEqual(len(trace.timestamps_s), 361)
        self.assertAlmostEqual(float(trace.timestamps_s[0]), 0.0)
        self.assertAlmostEqual(float(trace.timestamps_s[-1]), 12.0, places=6)
        self.assertEqual(set(trace.avatars.keys()), {"performer-02", "visitor-01", "roamer-03", "guard-04"})

        for aid, tr in trace.avatars.items():
            self.assertEqual(tr.positions_xyz.shape, (361, 3), msg=aid)
            self.assertEqual(tr.velocities_xyz.shape, (361, 3), msg=aid)
            self.assertEqual(tr.headings_rad.shape, (361,), msg=aid)
            self.assertEqual(tr.speeds_mps.shape, (361,), msg=aid)
            self.assertEqual(len(tr.surface_ids), 361, msg=aid)
            self.assertEqual(len(tr.active_portal_ids), 361, msg=aid)
            self.assertTrue(np.isfinite(tr.positions_xyz).all(), msg=aid)
            self.assertTrue(np.isfinite(tr.velocities_xyz).all(), msg=aid)
            self.assertTrue(np.isfinite(tr.wall_clearances_m).all(), msg=aid)
            self.assertGreaterEqual(len(tr.behavior_spans), 1, msg=aid)
            # Spans must be contiguous and cover [0.0, 12.0].
            self.assertAlmostEqual(tr.behavior_spans[0].t_start_s, 0.0, places=6)
            self.assertAlmostEqual(tr.behavior_spans[-1].t_end_s, 12.0, places=6)
            for left, right in zip(tr.behavior_spans, tr.behavior_spans[1:]):
                self.assertAlmostEqual(left.t_end_s, right.t_start_s, places=9)

        # Performer crosses the ramp onto the elevated stage.
        perf = trace.avatars["performer-02"]
        self.assertEqual(perf.surface_ids[0], "plaza")
        self.assertEqual(perf.surface_ids[-1], "stage")
        self.assertAlmostEqual(float(perf.positions_xyz[-1, 2]), 0.85, places=3)

        # Visitor moves to fountain then transitions contiguously to an interact span with gaze preserved.
        vis = trace.avatars["visitor-01"]
        modes = [s.mode for s in vis.behavior_spans]
        self.assertIn("move", modes)
        self.assertIn("interact", modes)
        interact_span = next(s for s in vis.behavior_spans if s.mode == "interact")
        self.assertEqual(interact_span.gaze_target_xyz, (6.0, 9.0, 1.2))

        # Audit reports finite pairwise distance, closest pair, wall clearance, and sha256 fingerprint.
        self.assertIsNotNone(trace.audit.min_pairwise_distance_m)
        self.assertIsNotNone(trace.audit.closest_pair)
        self.assertTrue(math.isfinite(trace.audit.min_wall_clearance_m))
        self.assertTrue(trace.audit.fingerprint.startswith("sha256:"))

    def test_bit_for_bit_determinism_and_step_equals_run(self) -> None:
        scene = self._build_scene()
        cfg = gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=5.0, steering="stub")

        trace_a = gc.Simulation(scene, self._make_avatars(), seed=801, config=cfg).run(6.0)
        trace_b = gc.Simulation(scene, self._make_avatars(), seed=801, config=cfg).run(6.0)
        self.assertEqual(trace_a.audit.fingerprint, trace_b.audit.fingerprint)
        for aid in trace_a.avatars:
            np.testing.assert_array_equal(
                trace_a.avatars[aid].positions_xyz, trace_b.avatars[aid].positions_xyz
            )
            self.assertEqual(trace_a.avatars[aid].behavior_spans, trace_b.avatars[aid].behavior_spans)

        # Manual step() loop for 180 ticks must equal run(6.0).
        manual_sim = gc.Simulation(scene, self._make_avatars(), seed=801, config=cfg)
        last_snap = None
        for _ in range(180):
            last_snap = manual_sim.step()
        assert last_snap is not None
        self.assertAlmostEqual(last_snap.time_s, 6.0, places=6)
        manual_trace = manual_sim.build_trace()
        self.assertEqual(manual_trace.audit.fingerprint, trace_a.audit.fingerprint)
