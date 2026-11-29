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

sim = gc.Simulation(scene, avatars, seed=801, config=gc.SimConfig(dt_s=1.0 / 30.0, mind_hz=5.0))
trace = sim.run(duration_s=12.0)
print(trace.audit.fingerprint, trace.audit.min_wall_clearance_m)
```

## Core building blocks

- **Canonical navigable 3D scene (`NavSceneBuilder`, `NavScene`, `ConvexNavSurface`, `gen_crowds.prep`):** Prepare external triangle meshes or 2D polygons with holes offline via `gen_crowds.prep`, register canonical strictly 2.5D convex surfaces (`add_convex_surface`, `add_surface`, `add_box_surface`), explicit cross-surface `Portal`s, same-surface `Bottleneck`s, and walkable `Place` affordances, and persist scenes with `NavScene.save` / `NavScene.load`. `build()` compiles a BVH-accelerated C++20 `NavWorld` with precomputed vertex and shared-edge boundary clearances. [Canonical NavScene & Prep](canonical-navscene.md)
- **Stateful minds (`Mind`, `GoalQueueMind`, `UtilityRoamMind`):** Implement custom policies with `decide(obs: Observation, state: MindState) -> MindDecision`, or use the built-in goal-queue and occupancy-aware utility roaming minds. Minds tick at `SimConfig.mind_hz` (plus immediate `goal_reached` and `portal_blocked` events) while the native locomotion stepper runs at `SimConfig.dt_s`.
- **Stage 1 trace output (`SimulationTrace`, `AvatarTrace`, `BehaviorSpan`, `Stage1Audit`):** Captures aligned per-frame 3D positions, velocities, yaw headings, speeds, surface and active portal IDs, wall clearances, nearest-neighbor center distances, contiguous behavioral intent spans, closest-pair separation metrics, and a canonical SHA-256 fingerprint.

## Stub-mode operating limits

The current Stage 1 implementation ships `SimConfig(steering="stub")` backed by the C++20 `NavMeshPathfinder` (clearance-aware multi-surface A* + corner-offset Simple Stupid Funnel) and `WorldStepper` baseline kinematic integrator:

- **Obstacle-safe single-agent routing with cached waypoints:** Under `steering="stub"`, `Simulation` plans clearance-aware multi-waypoint routes around interior holes, through passable doorways (`width >= 2 * planning_radius_m`), and across permitted cross-surface portals, advancing smoothly under speed, acceleration, deceleration, and yaw-rate bounds while computing exact BVH-accelerated wall and pairwise clearance audits every tick.
- **No multi-agent local collision avoidance yet:** The `"stub"` kernel does not steer around neighboring avatars or apply hard per-tick clearance projection; requesting `steering="powerlaw"` or `steering="orca"` raises `NotImplementedError` rather than falling back to `"stub"`.
- **Local avoidance and doorway arbitration follow next:** PowerLaw/ORCA anticipatory steering with hard clearance projection (Slice 3) and active `PortalArbiter` yielding over `Portal` and `Bottleneck` constraints (Slice 4) build directly on the canonical `NavScene` and Slice 2 pathfinding layers.
