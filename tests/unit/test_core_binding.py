"""Unit checks for the compiled C++ core Python bindings."""

import math
import unittest

import numpy as np

import gen_crowds
from gen_crowds import _core


class CoreBindingTests(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(gen_crowds.core_version(), "0.1.0")
        self.assertEqual(gen_crowds.__version__, "0.1.0")

    def test_cpp_standard_is_cpp20_or_newer(self) -> None:
        self.assertGreaterEqual(gen_crowds.cpp_standard(), 202002)

    def test_nav_world_and_stepper_bindings(self) -> None:
        world = _core.NavWorld()
        verts = np.array(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]],
            dtype=np.float64,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        world.add_surface("floor", verts, tris)
        self.assertEqual(world.surface_count, 1)

        clr = world.query_clearance((2.0, 3.0, 0.0), "floor")
        self.assertTrue(clr.inside)
        self.assertAlmostEqual(clr.signed_clearance_m, 2.0, places=6)

        state = _core.AgentState()
        state.id = "a1"
        state.position = (2.0, 5.0, 0.0)
        state.surface_id = "floor"
        params = _core.AgentParams()
        params.max_speed_mps = 1.2
        params.max_accel_mps2 = 1.0

        stepper = _core.WorldStepper(world, [state], [params], _core.SteeringKind.STUB)
        cmd = _core.SteeringCommand()
        cmd.active_move = True
        cmd.target_xyz = (8.0, 5.0, 0.0)
        cmd.preferred_speed_mps = 1.2
        stepper.step([cmd], 0.1)
        next_state = stepper.states()[0]
        self.assertGreater(next_state.position[0], 2.0)
        self.assertAlmostEqual(next_state.speed_mps, 0.1, places=6)
        self.assertTrue(math.isinf(next_state.nearest_neighbor_dist_m))

        with self.assertRaises(NotImplementedError):
            _core.WorldStepper(world, [state], [params], _core.SteeringKind.POWERLAW)
