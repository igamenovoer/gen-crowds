# Stage 1 Autonomous Crowd Simulator API

Stage 1 provides a deterministic, library-first Python and C++20 interface for constructing general 3D navigable scenes, attaching assigned or observation-driven stateful avatar minds, advancing simulations step-by-step or over fixed durations, and exporting lossless `SimulationTrace` records for Stage 2 Motion-Act compilation.

## Quickstart

```python
import gen_crowds as gc

scene = (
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
        allowed=True,
        allowed_roles=("performer",),
    )
    .add_place("fountain", (6.0, 6.0, 0.0), radius_m=0.8, capacity=2, gaze_target_xyz=(6.0, 9.0, 1.0))
    .add_place("bandstand", (21.0, 6.0, 0.85), radius_m=0.8, capacity=1)
    .build()
)

avatars = [
    gc.AvatarSpec(
        avatar_id="performer-02",
        start_xyz=(12.0, 6.0, 0.0),
        profile=gc.AvatarProfile(preferred_speed_mps=1.15, role="performer"),
        mind=gc.GoalQueueMind([gc.GoToPlace("bandstand", dwell_s=3.0)]),
    ),
    gc.AvatarSpec(
        avatar_id="visitor-01",
        start_xyz=(2.0, 4.0, 0.0),
        profile=gc.AvatarProfile(preferred_speed_mps=1.05, role="visitor"),
        mind=gc.UtilityRoamMind(candidate_places=("fountain",), dwell_range_s=(2.0, 4.0)),
    ),
]

sim = gc.Simulation(
    scene,
    avatars,
    seed=801,
    config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=5.0, steering="powerlaw"),
)
trace = sim.run(duration_s=12.0)
print(
    trace.audit.fingerprint,
    trace.audit.min_wall_clearance_m,
    trace.audit.pairwise_overlap_duration_s,
    trace.audit.wall_breach_duration_s,
)
```

## Core building blocks

- **Canonical navigable 3D scene (`NavSceneBuilder`, `NavScene`, `ConvexNavSurface`, `gen_crowds.prep`):** Prepare external triangle meshes or 2D polygons with holes offline via `gen_crowds.prep`, register canonical strictly 2.5D convex surfaces (`add_convex_surface`, `add_surface`, `add_box_surface`), explicit cross-surface `Portal`s, same-surface `Bottleneck`s, and walkable `Place` affordances, and persist scenes with `NavScene.save` / `NavScene.load`. `build()` compiles a BVH-accelerated C++20 `NavWorld` with precomputed vertex and shared-edge boundary clearances. [Canonical NavScene & Prep](canonical-navscene.md)
- **Best-effort steering backends (`SimConfig.steering`):** Select `"powerlaw"` (Karamouzas time-to-collision anticipatory energy gradient plus local wall repulsion for smooth human avoidance arcs), `"orca"` (2D reciprocal velocity obstacle half-planes with RVO2 minimum-violation LP3 fallback), or `"stub"` (non-avoiding kinematic baseline along planned waypoints). All three run natively in C++20 over 2.5D `SpatialHash` neighbors and `ConvexNavSurface` boundary BVHs without silent fallback; unsupported backend names raise `ValueError`.
- **Bottleneck and portal right-of-way arbitration (`DeterministicPortalArbiter`, `PassthroughPortalArbiter`):** When `portal_arbiter` is omitted in `Simulation`, `"powerlaw"` and `"orca"` automatically enable `DeterministicPortalArbiter(scene)` while `"stub"` preserves `PassthroughPortalArbiter()` (any explicit `portal_arbiter` argument always wins). The arbiter enforces direction-exclusive passage on `lane_capacity = 1` doorways/portals, caps concurrent bidirectional traffic at `lane_capacity` on multi-lane passages, directs yielding avatars to approach-side `staging_points_xyz` in `"yield"` mode (recording distinct `portal_id` vs. `bottleneck_id`), grants sequential same-side follow-through to trailing companions, prevents opposing-side starvation, and surfaces safety watchdog timeouts in `Stage1Audit.deadlock_warnings`.
- **Stateful minds, place queuing, personas, social pairs & hysteresis (`Mind`, `GoalQueueMind`, `UtilityRoamMind`, `CompanionMind`, `Persona`):** Implement custom policies with `decide(obs: Observation, state: MindState) -> MindDecision`, or combine scripted `GoalQueueMind`, occupancy- and queue-aware `UtilityRoamMind`, and 2-avatar social pairing via `CompanionMind` (side-by-side formation in wide areas with single-file narrow-aisle fallback and adjacent non-slot dwell mirroring). `Place` affordances (`capacity`, `queue_anchor_xyz`, `queue_direction_xy`, `gaze_target_xyz`, `dwell_range_s`, `action_tags`) allocate distinct non-overlapping standing slots and FIFO queues (`"queue"` mode), `Persona` (or `Persona.sample(rng)`) varies pace, dwell duration, place affinities, and queue patience (`UtilityRoamMind` reroutes on `patience_s`, while `GoalQueueMind` waits faithfully for scripted beats), and `SimConfig.min_state_dwell_s` suppresses non-urgent gait flicker inside built-in autonomous minds while leaving custom `Mind`s unfiltered.
- **Stage 1 trace output (`SimulationTrace`, `AvatarTrace`, `BehaviorSpan`, `Stage1Audit`):** Captures aligned per-frame 3D positions, velocities, yaw headings, speeds, surface and active portal IDs, wall clearances, nearest-neighbor center distances, contiguous behavioral intent spans (including distinct `portal_id` and `bottleneck_id` references plus `interaction_peer_id` and `gaze_target_xyz`), closest-pair separation metrics, explicit best-effort breach telemetry (`pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`), and a canonical SHA-256 fingerprint.

## Scheduled decisions and arrival wake-ups

A custom mind can implement the optional `ScheduledMind.next_decision_time_s(state)` method. Return a finite nonnegative absolute scene time, or `None` for no extra wake-up. The simulator evaluates that mind at the first simulation sample at or after the requested time, independently of the ordinary `mind_hz` cadence. A scheduled time coinciding with an ordinary update produces one normal evaluation. The mind remains responsible for consuming events and making repeated same-time calls idempotent when shared place allocation refreshes observations.

Set `MindDecision.arrival_radius_m` to a finite positive radius when a custom target needs arrival wake-up using a radius different from `SimConfig.goal_tolerance_m`. The simulator uses the requested target surface and this radius when emitting `goal_reached`; an omitted radius preserves the existing place and global-tolerance rules. An event is a wake-up opportunity: a controller must still check its active target, surface and occurrence before crediting an arrival. Existing minds without these optional settings retain their normal evaluation schedule.

## Best-effort avoidance and current operating limits

Stage 1 intentionally treats collision avoidance as **best-effort** rather than a brittle hard geometric constraint because real scenes can contain narrow passages, dense crowds, or wall-adjacent landmarks where full planning or body separation is physically infeasible:

- **Smooth degradation with surface-valid boundary sliding:** Under `"powerlaw"` and `"orca"`, steering softly targets `planning_radius_m` when space permits and compresses gracefully toward `body_radius_m` (or closer) in cramped spaces while keeping non-portal motion grounded on walkable polygons (`wall_clearance >= 0.0` m) without hard positional snap-back jitter. By default (`SimConfig.allow_tight_corridor_fallback=True`), `Simulation` prefers strict `planning_radius_m` corridors and falls back to tighter radii (`body_radius_m`, then `0.0`) only if no wider corridor exists, logging every fallback in `Stage1Audit.degraded_route_warnings` while keeping direct `NavScene.find_path` strict.
- **Honest post-run audit separation:** `Stage1Audit` never hides tight passes, overlaps, or forced arbiter watchdog releases—callers and downstream Stage 2/5 stages inspect `min_wall_clearance_m`, `min_pairwise_distance_m`, `pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`, and `deadlock_warnings` to decide strict vs. degraded acceptance.
- **Stage 1 completion boundary:** Stage 1 delivers deterministic CPU crowd simulation traces (`SimulationTrace`); editorial Motion-Act compilation (Stage 2), pluggable neural skeleton synthesis such as Kimodo (Stage 3), 3D contact grounding (Stage 4), and joint 3D skeleton audit/retake loops (Stage 5) build cleanly atop `SimulationTrace` in subsequent stages.

## Exact recorded traffic

`Simulation(..., replay_trajectories=[...], timestamps_s=...)` combines live `AvatarSpec` actors with immutable `RecordedTrajectory` actors. A recording supplies `avatar_id`, `timestamps_s`, `positions_xyz`, `velocities_xyz`, `headings_rad`, `speeds_mps`, `surface_ids`, `active_portal_ids`, and an optional physical `profile` and `behavior_spans`. The recorded arrays must be finite, aligned and use one strictly increasing uniform clock. Every replay actor uses exactly the same clock; live and replay IDs must be distinct. The clock is inferred from recordings when `timestamps_s` is omitted. Supply it explicitly for an all-live revision with a nonzero start time.

Recorded motion bypasses native integration, yaw/acceleration limits, navigation projection and live mind evaluation. Replay actors appear in peers, neighbors, place capacity and passage occupancy. `NeighborObs.is_replay` and `PeerObs.is_replay` identify them. ORCA assigns live actors full avoidance responsibility around recorded traffic; PowerLaw applies its unilateral response to recorded position and velocity. Both remain best-effort: fixed traffic or an impossible space can still produce a measured collision. The `stub` backend does not avoid collisions. Recorded actors never enter live queues or yield to a new reservation.

The simulation `dt_s` must match the recorded rate. `run(duration_s)` advances an elapsed duration ending on a covered source sample, preserving absolute timestamps, and `step()` consumes the next recorded sample. Conflicting step durations, off-grid run endpoints and running past the recording raise `ValueError`. Subset selection and source-plan integrity are caller responsibilities; the simulator does not interpolate or extrapolate.

```python
import numpy as np
import gen_crowds as gc

scene = gc.NavSceneBuilder().add_box_surface("floor", 0, 0, 10, 10).build()
clock = np.array([10.0, 10.1, 10.2])
positions = np.array([[5.0, 5.0, 0.0], [5.1, 5.0, 0.0], [5.2, 5.0, 0.0]])
recorded = gc.RecordedTrajectory(
    "recorded", clock, positions, np.tile((1.0, 0.0, 0.0), (3, 1)),
    np.zeros(3), np.ones(3), ("floor",) * 3, (None,) * 3,
)
live = gc.AvatarSpec("newcomer", (2.0, 2.0, 0.0))
sim = gc.Simulation(
    scene, [live], replay_trajectories=[recorded],
    config=gc.SimConfig(dt_s=0.1, steering="orca"),
)
trace = sim.run(0.2)
np.testing.assert_array_equal(trace.timestamps_s, clock)
np.testing.assert_array_equal(trace.avatars["recorded"].positions_xyz, positions)
```

The native boundary exposes `AgentParams.is_replay` (default false) and `WorldStepper.step(commands, dt_s, prescribed_states=[])`. Provide exactly one complete prescribed state per replay actor each step. Unknown, duplicate or missing IDs and invalid kinematic or scene identities fail before changing state. Derived clearance and proximity values are recomputed; they are not part of the prescribed motion.
