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

        state2 = _core.AgentState()
        state2.id = "a2"
        state2.position = (3.5, 5.0, 0.0)
        state2.surface_id = "floor"
        params2 = _core.AgentParams()
        params2.planning_radius_m = 0.41
        for kind in (_core.SteeringKind.POWERLAW, _core.SteeringKind.ORCA):
            s = _core.WorldStepper(world, [state, state2], [params, params2], kind)
            nbs = s.query_neighbors(0, 6.0)
            self.assertEqual(len(nbs), 1)
            self.assertAlmostEqual(nbs[0].planning_radius_m, 0.41, places=6)
            s.step([cmd, _core.SteeringCommand()], 0.1)
            self.assertGreater(s.states()[0].position[0], 2.0)

    def test_convex_surface_bottleneck_and_prep_bindings(self) -> None:
        ext = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
        holes = [[(4.0, 3.0), (8.0, 3.0), (8.0, 7.0), (4.0, 7.0)]]
        batch = _core.bake_from_polygons("island", ext, holes, 0.0)
        self.assertEqual(batch.report.output_surfaces, 1)
        self.assertLessEqual(batch.report.output_polygons, 6)

        surf = batch.surfaces[0]
        world = _core.NavWorld()
        world.add_convex_surface(
            surf.surface_id,
            np.asarray(surf.vertices, dtype=np.float64),
            surf.polygon_indices,
            surf.area_tags,
            surf.traversal_costs,
        )
        self.assertEqual(world.surface_polygon_count("island"), len(surf.polygon_indices))
        self.assertEqual(world.surface_boundary_edge_count("island"), 8)
        loc = world.locate_surface((2.0, 5.0, 0.0), "island")
        self.assertTrue(loc.on_surface)
        self.assertGreaterEqual(loc.polygon_index, 0)
        self.assertAlmostEqual(world.query_clearance((6.0, 5.0, 0.0), "island").signed_clearance_m, -2.0, places=6)

        two_room = [
            (0.0, 0.0), (5.0, 0.0), (5.0, 2.4), (6.0, 2.4), (6.0, 0.0), (11.0, 0.0),
            (11.0, 6.0), (6.0, 6.0), (6.0, 3.6), (5.0, 3.6), (5.0, 6.0), (0.0, 6.0),
        ]
        door_batch = _core.bake_from_polygons("rooms", two_room, [], 0.0)
        ds = door_batch.surfaces[0]
        world.add_convex_surface(
            ds.surface_id,
            np.asarray(ds.vertices, dtype=np.float64),
            ds.polygon_indices,
            ds.area_tags,
            ds.traversal_costs,
        )
        bns = _core.detect_bottlenecks(world, "rooms", 1.60, 0.35)
        self.assertEqual(len(bns), 1)
        self.assertAlmostEqual(bns[0].width_m, 1.20, places=4)
        self.assertEqual(bns[0].lane_capacity, 1)
        world.add_bottleneck(
            bns[0].id,
            bns[0].surface_id,
            bns[0].kind,
            bns[0].cross_section,
            bns[0].width_m,
            bns[0].lane_capacity,
            bns[0].staging_points,
            bns[0].allowed,
            bns[0].allowed_roles,
        )
        self.assertEqual(world.bottleneck_count, 1)
