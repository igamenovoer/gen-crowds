"""Public clock and arrival wake-ups preserve ordinary mind evaluation."""

import math
import unittest

import gen_crowds as gc


class ClockMind:
    def __init__(self, times):
        self.times = list(times)
        self.calls = []

    def next_decision_time_s(self, state):
        return self.times[0] if self.times else None

    def decide(self, obs, state):
        self.calls.append(obs.time_s)
        while self.times and self.times[0] <= obs.time_s:
            self.times.pop(0)
        return gc.MindDecision(mode="hold")


class RadiusMind:
    def __init__(self, radius=None):
        self.radius = radius
        self.arrivals = []

    def decide(self, obs, state):
        if self.arrivals:
            return gc.MindDecision(mode="hold")
        if "goal_reached" in obs.events:
            self.arrivals.append((obs.time_s, obs.position_xyz))
            return gc.MindDecision(mode="hold")
        return gc.MindDecision(
            mode="move", target_xyz=(4.0, 2.0, 0.0),
            target_surface_id="floor", preferred_speed_mps=1.0,
            gait="walk", arrival_radius_m=self.radius,
        )


class ScheduledMindTests(unittest.TestCase):
    def setUp(self):
        self.scene = gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10).build()

    def simulation(self, mind, **config):
        avatar = gc.AvatarSpec("walker", (2.0, 2.0, 0.0), mind=mind, start_surface_id="floor")
        return gc.Simulation(self.scene, [avatar], config=gc.SimConfig(dt_s=0.1, mind_hz=1, **config))

    def test_scheduled_time_wakes_between_tactical_updates(self):
        mind = ClockMind([0.25, 0.6])
        self.assertIsInstance(mind, gc.ScheduledMind)
        self.simulation(mind).run(1.0)
        self.assertEqual(len(mind.calls), 4)
        for actual, expected in zip(mind.calls, [0.0, 0.3, 0.6, 1.0]):
            self.assertAlmostEqual(actual, expected)

    def test_due_event_at_tactical_tick_is_delivered_once(self):
        mind = ClockMind([1.0])
        self.simulation(mind).run(1.0)
        self.assertEqual(mind.calls, [0.0, 1.0])

    def test_wakeup_does_not_evaluate_another_actors_mind(self):
        first, second = ClockMind([0.25]), ClockMind([0.65])
        avatars = [
            gc.AvatarSpec("first", (2.0, 2.0, 0.0), mind=first, start_surface_id="floor"),
            gc.AvatarSpec("second", (4.0, 4.0, 0.0), mind=second, start_surface_id="floor"),
        ]
        gc.Simulation(self.scene, avatars, config=gc.SimConfig(dt_s=0.1, mind_hz=1)).run(0.8)
        self.assertEqual(len(first.calls), 2)
        self.assertEqual(len(second.calls), 2)
        self.assertAlmostEqual(first.calls[1], 0.3)
        self.assertAlmostEqual(second.calls[1], 0.7)

    def test_unscheduled_mind_retains_original_cadence(self):
        class OrdinaryMind:
            def __init__(self):
                self.calls = []

            def decide(self, obs, state):
                self.calls.append(obs.time_s)
                return gc.MindDecision(mode="hold")

        mind = OrdinaryMind()
        self.simulation(mind).run(1.0)
        self.assertEqual(mind.calls, [0.0, 1.0])

    def test_radius_wakes_at_first_qualifying_sample(self):
        mind = RadiusMind(0.8)
        trace = self.simulation(mind).run(3.0)
        self.assertEqual(len(mind.arrivals), 1)
        time, position = mind.arrivals[0]
        self.assertNotEqual(time, math.floor(time))
        self.assertLessEqual(math.dist(position[:2], (4.0, 2.0)), 0.8)
        actor = trace.avatars["walker"]
        index = next(i for i, t in enumerate(trace.timestamps_s) if t == time)
        self.assertGreater(math.dist(actor.positions_xyz[index - 1, :2], (4.0, 2.0)), 0.8)

    def test_omitted_radius_uses_existing_simulator_tolerance(self):
        mind = RadiusMind()
        self.simulation(mind, goal_tolerance_m=0.8).run(3.0)
        self.assertEqual(len(mind.arrivals), 1)
        explicit = RadiusMind(0.8)
        self.simulation(explicit).run(3.0)
        self.assertEqual(mind.arrivals, explicit.arrivals)

    def test_radius_does_not_credit_other_surface(self):
        class WrongSurfaceMind(RadiusMind):
            def decide(self, obs, state):
                if "goal_reached" in obs.events:
                    self.arrivals.append(obs.time_s)
                return gc.MindDecision(mode="move", target_xyz=(2.0, 2.0, 3.0),
                                       target_surface_id="balcony", arrival_radius_m=2.0)

        scene = (gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10)
                 .add_box_surface("balcony", 0, 0, 10, 10, z=3).build())
        mind = WrongSurfaceMind()
        avatar = gc.AvatarSpec("walker", (2.0, 2.0, 0.0), mind=mind, start_surface_id="floor")
        gc.Simulation(scene, [avatar]).run(0.5)
        self.assertEqual(mind.arrivals, [])

    def test_invalid_optional_values_fail_explicitly(self):
        for radius in [0.0, -1.0, float("nan"), float("inf"), True]:
            with self.subTest(radius=radius), self.assertRaisesRegex(ValueError, "arrival_radius_m"):
                gc.MindDecision(mode="move", arrival_radius_m=radius)
        for time in [-1.0, float("nan"), float("inf"), True, "1"]:
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "next_decision_time_s"):
                self.simulation(ClockMind([time]))


if __name__ == "__main__":
    unittest.main()
