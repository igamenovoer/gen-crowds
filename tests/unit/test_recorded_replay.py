"""Exact replay remains fixed while participating in the live simulation world."""
import numpy as np
import pytest

import gen_crowds as gc
from gen_crowds.sim.place_manager import PlaceSlotAllocator


def recording(clock=None, **changes):
    clock = np.linspace(10, 12, 21) if clock is None else np.asarray(clock)
    n = len(clock)
    data = dict(
        avatar_id="recorded", timestamps_s=clock,
        positions_xyz=np.column_stack((np.linspace(6, 4, n), np.full(n, 5.0), np.full(n, 0.0123456789))),
        velocities_xyz=np.tile((-1.0, 0.0, 0.2), (n, 1)),
        headings_rad=np.linspace(-3.1, 3.1, n), speeds_mps=np.full(n, 7.0),
        surface_ids=("floor",) * n, active_portal_ids=(None,) * n,
    )
    return gc.RecordedTrajectory(**(data | changes))


def scene():
    return gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10).build()


class Observer:
    def __init__(self):
        self.observations = []

    def decide(self, obs, state):
        self.observations.append(obs)
        return gc.MindDecision(mode="hold")


def test_exact_replay_preserves_all_channels_and_observations():
    record = recording()
    observer = Observer()
    live = gc.AvatarSpec("live", (3, 5, 0), mind=observer)
    sim = gc.Simulation(scene(), [live], config=gc.SimConfig(dt_s=0.1, mind_hz=10, steering="orca"), replay_trajectories=[record])
    assert sim.time_s == 10
    trace = sim.run(2)
    np.testing.assert_array_equal(trace.timestamps_s, record.timestamps_s)
    replay = trace.avatars["recorded"]
    for field in ("positions_xyz", "velocities_xyz", "headings_rad", "speeds_mps"):
        np.testing.assert_array_equal(getattr(replay, field), getattr(record, field))
    assert replay.surface_ids == record.surface_ids
    assert replay.active_portal_ids == record.active_portal_ids
    assert sim._minds[-1] is None and sim._mind_states[-1] is None
    first = observer.observations[0]
    assert first.time_s == 10
    assert first.peers["recorded"].is_replay
    assert first.peers["recorded"].velocity_xyz == (-1.0, 0.0, 0.2)
    assert first.neighbors[0].is_replay
    with pytest.raises(ValueError, match="clock end"):
        sim.step()


def test_clock_only_supports_full_cast_revision_and_partial_run():
    clock = np.array([1.2, 1.3, 1.4, 1.5])
    sim = gc.Simulation(scene(), [gc.AvatarSpec("live", (3, 5, 0))], timestamps_s=clock, config=gc.SimConfig(dt_s=0.1))
    sim.run(0.1)
    trace = sim.run(0.2)
    np.testing.assert_array_equal(trace.timestamps_s, clock)


@pytest.mark.parametrize("change", [
    {"timestamps_s": [0, 1, 1]}, {"timestamps_s": [0, 1, 3]},
    {"headings_rad": [0]}, {"surface_ids": [None] * 21},
    {"speeds_mps": [-1] * 21},
])
def test_recording_rejects_invalid_samples(change):
    with pytest.raises((ValueError, TypeError)):
        recording(**change)


def test_recorded_array_does_not_alias_mutable_input():
    xyz = np.zeros((21, 3))
    record = recording(positions_xyz=xyz)
    xyz[:] = 7
    assert not record.positions_xyz.any()
    assert not record.positions_xyz.flags.writeable


def test_clock_rate_coverage_and_actor_identity_are_validated():
    record = recording()
    with pytest.raises(ValueError, match="rate"):
        gc.Simulation(scene(), [], replay_trajectories=[record])
    with pytest.raises(ValueError, match="disjoint"):
        gc.Simulation(scene(), [gc.AvatarSpec("recorded", (1, 1, 0))], replay_trajectories=[record], config=gc.SimConfig(dt_s=0.1))
    with pytest.raises(ValueError, match="Duplicate"):
        gc.Simulation(scene(), [], replay_trajectories=[record, record], config=gc.SimConfig(dt_s=0.1))
    with pytest.raises(ValueError, match="same clock"):
        gc.Simulation(scene(), [], replay_trajectories=[record], timestamps_s=record.timestamps_s + 1, config=gc.SimConfig(dt_s=0.1))
    sim = gc.Simulation(scene(), [], replay_trajectories=[record], config=gc.SimConfig(dt_s=0.1))
    with pytest.raises(ValueError, match="conflicts"):
        sim.step(0.2)
    with pytest.raises(ValueError, match="covered"):
        sim.run(3)
    with pytest.raises(ValueError, match="covered"):
        sim.run(0.15)


def test_recorded_portal_and_surface_transition_is_exact():
    world = (gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10)
             .add_box_surface("upper", 12, 0, 20, 10, z=2)
             .add_portal("ramp", from_surface="floor", to_surface="upper",
                         from_point_xyz=(9, 5, 0), to_point_xyz=(13, 5, 2),
                         kind="ramp", width_m=1.5, geometry_mode="off_mesh_link").build())
    record = recording(clock=[0, .1, .2], positions_xyz=[[9, 5, 0], [11, 5, 1.123], [13, 5, 2]],
                       surface_ids=["floor", "floor", "upper"], active_portal_ids=[None, "ramp", None])
    trace = gc.Simulation(world, [], replay_trajectories=[record], config=gc.SimConfig(dt_s=.1)).run(.2)
    np.testing.assert_array_equal(trace.avatars["recorded"].positions_xyz, record.positions_xyz)
    assert trace.avatars["recorded"].surface_ids == ("floor", "floor", "upper")
    assert trace.avatars["recorded"].active_portal_ids == (None, "ramp", None)


def test_recorded_place_occupant_reserves_capacity_without_queueing():
    world = gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10).add_place(
        "seat", position_xyz=(5, 5, 0), surface_id="floor", radius_m=1, capacity=1).build()
    allocator = PlaceSlotAllocator(world)
    fixed, live = gc._core.AgentState(), gc._core.AgentState()
    fixed.id, fixed.position, fixed.surface_id = "fixed", (5, 5, 0), "floor"
    live.id, live.position, live.surface_id = "live", (5.5, 5, 0), "floor"
    decisions = [gc.MindDecision(mode="hold"), gc.MindDecision(mode="move", target_place_id="seat")]
    allocator.update(["fixed", "live"], [fixed, live], decisions, fixed_actor_ids={"fixed"})
    assert list(allocator.slot_holders("seat").values()) == ["fixed"]
    assert allocator.queue_order("seat") == ("live",)
    fixed.position = (9, 9, 0)
    allocator.update(["fixed", "live"], [fixed, live], decisions, fixed_actor_ids={"fixed"})
    assert list(allocator.slot_holders("seat").values()) == ["live"]
    assert allocator.queue_order("seat") == ()


@pytest.mark.parametrize("backend", ["orca", "powerlaw"])
def test_moving_replay_neighbor_is_avoided_without_moving_recording(backend):
    clock = np.arange(151) / 30
    record = recording(clock=clock,
                       positions_xyz=np.column_stack((8 - clock, np.full(len(clock), 5), np.zeros(len(clock)))),
                       velocities_xyz=np.tile((-1, 0, 0), (len(clock), 1)),
                       headings_rad=np.full(len(clock), np.pi), speeds_mps=np.ones(len(clock)))
    live = gc.AvatarSpec("live", (3, 5, 0), mind=gc.GoalQueueMind([gc.GoToPoint((10, 5, 0))]))
    trace = gc.Simulation(scene(), [live], replay_trajectories=[record], config=gc.SimConfig(steering=backend)).run(5)
    assert trace.audit.min_pairwise_distance_m > 0.56
    assert np.max(np.abs(trace.avatars["live"].positions_xyz[:, 1] - 5)) > 0.15
    np.testing.assert_array_equal(trace.avatars["recorded"].positions_xyz, record.positions_xyz)


def test_recorded_bottleneck_occupancy_blocks_and_releases_live_entry():
    exterior = [(0, 0), (4.8, 0), (4.8, 4.4), (5.2, 4.4), (5.2, 0),
                (10, 0), (10, 10), (5.2, 10), (5.2, 5.6), (4.8, 5.6), (4.8, 10), (0, 10)]
    builder = gc.NavSceneBuilder()
    gc.bake_from_polygons("floor", exterior).add_to_builder(builder)
    world = builder.add_bottleneck("door", surface_id="floor", cross_section_xyz=((5, 4.4, 0), (5, 5.6, 0)),
                                  width_m=1.2, lane_capacity=1, staging_points_xyz=((3, 5, 0), (7, 5, 0))).build()
    xyz = np.tile((5, 5, 0), (21, 1)).astype(float)
    xyz[10:, 0] = 8
    record = recording(clock=np.arange(21) / 10, positions_xyz=xyz,
                       velocities_xyz=np.zeros((21, 3)), speeds_mps=np.zeros(21))
    live = gc.AvatarSpec("live", (3, 5, 0), mind=gc.GoalQueueMind([gc.GoToPoint((9, 5, 0))]))
    sim = gc.Simulation(world, [live], replay_trajectories=[record], config=gc.SimConfig(dt_s=.1, mind_hz=10, steering="orca"))
    assert sim._active_decisions[0].mode == "yield"
    assert sim.portal_arbiter.get_passage_counts()[1]["door"] == (1, 1)
    assert "recorded" not in sim.portal_arbiter._bottleneck_states["door"].holders
    sim.run(1)
    assert sim._active_decisions[0].mode == "move"
    assert sim.portal_arbiter.get_passage_counts()[1]["door"] == (1, 0)
    assert "recorded" not in sim.portal_arbiter._bottleneck_states["door"].holders


def test_recorded_portal_occupancy_blocks_live_entry_and_releases():
    world = (gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10)
             .add_box_surface("upper", 12, 0, 20, 10, z=2)
             .add_portal("ramp", from_surface="floor", to_surface="upper",
                         from_point_xyz=(9, 5, 0), to_point_xyz=(13, 5, 2),
                         kind="ramp", width_m=1.2, lane_capacity=1,
                         staging_points_xyz=((7, 5, 0), (15, 5, 2)),
                         geometry_mode="off_mesh_link").build())
    record = recording(clock=[0, .1, .2], positions_xyz=[[11, 5, 1], [11.5, 5, 1.5], [14, 5, 2]],
                       surface_ids=["floor", "floor", "upper"], active_portal_ids=["ramp", "ramp", None])
    live = gc.AvatarSpec("live", (7.5, 5, 0), start_surface_id="floor",
                         mind=gc.GoalQueueMind([gc.GoToPoint((16, 5, 2), surface_id="upper")]))
    sim = gc.Simulation(world, [live], replay_trajectories=[record], config=gc.SimConfig(dt_s=.1, mind_hz=10, steering="orca"))
    assert sim._active_decisions[0].mode == "yield"
    assert sim.portal_arbiter.get_passage_counts()[0]["ramp"] == (1, 1)
    assert "recorded" not in sim.portal_arbiter._portal_states["ramp"].holders
    sim.run(.2)
    assert sim._active_decisions[0].mode == "move"
    assert sim.portal_arbiter.get_passage_counts()[0]["ramp"] == (1, 0)
