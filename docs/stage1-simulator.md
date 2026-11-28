# Stage 1 Autonomous Crowd Simulator API

Stage 1 provides a deterministic, library-first Python and C++20 interface for constructing general 3D navigable scenes, attaching assigned or observation-driven stateful avatar minds, advancing simulations step-by-step or over fixed durations, and exporting lossless `SimulationTrace` records for Stage 2 Motion-Act compilation.

## Quickstart

```python
import gen_crowds as gc

scene = (
    gc.SceneBuilder()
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

- **Navigable 3D scene (`SceneBuilder`, `Scene`):** Register 3D triangle surfaces (`add_surface` or `add_box_surface`), directed or bidirectional crossing portals (`add_portal`) with `allowed` flags and optional `allowed_roles`, and semantic activity places (`add_place`). `build()` compiles a native C++20 `NavWorld` supporting surface elevation lookup, exact boundary-edge clearance queries, and portal-aware routing.
- **Stateful minds (`Mind`, `GoalQueueMind`, `UtilityRoamMind`):** Implement custom policies with `decide(obs: Observation, state: MindState) -> MindDecision`, or use the built-in goal-queue and occupancy-aware utility roaming minds. Minds tick at `SimConfig.mind_hz` (plus immediate `goal_reached` and `portal_blocked` events) while the native locomotion stepper runs at `SimConfig.dt_s`.
- **Stage 1 trace output (`SimulationTrace`, `AvatarTrace`, `BehaviorSpan`, `Stage1Audit`):** Captures aligned per-frame 3D positions, velocities, yaw headings, speeds, surface and active portal IDs, wall clearances, nearest-neighbor center distances, contiguous behavioral intent spans, closest-pair separation metrics, and a canonical SHA-256 fingerprint.

## Stub-mode operating limits

The current Stage 1 implementation ships `SimConfig(steering="stub")` backed by the C++20 `WorldStepper` baseline kinematic integrator:

- **No obstacle or multi-agent collision avoidance yet:** The `"stub"` kernel steers smoothly toward active targets under speed, acceleration, deceleration, and yaw-rate bounds, routes across allowed portals, and computes exact wall and pairwise clearance audits, but does not steer around interior holes or neighboring avatars.
- **Explicit errors for unimplemented kernels:** Requesting `steering="powerlaw"` or `steering="orca"` raises `NotImplementedError` rather than falling back to `"stub"`.
- **Flat-triangle fixtures only:** `SceneBuilder.add_box_surface` covers rectangular surfaces; general polygon-with-holes Constrained Delaunay Triangulation and NavMesh A*/Funnel pathfinding arrive in subsequent Stage 1 changes.
