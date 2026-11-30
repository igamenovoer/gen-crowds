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
