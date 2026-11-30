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
- **Stateful minds (`Mind`, `GoalQueueMind`, `UtilityRoamMind`):** Implement custom policies with `decide(obs: Observation, state: MindState) -> MindDecision`, or use the built-in goal-queue and occupancy-aware utility roaming minds. Minds tick at `SimConfig.mind_hz` (plus immediate `goal_reached` and `portal_blocked` events) while the native locomotion stepper runs at `SimConfig.dt_s`.
- **Stage 1 trace output (`SimulationTrace`, `AvatarTrace`, `BehaviorSpan`, `Stage1Audit`):** Captures aligned per-frame 3D positions, velocities, yaw headings, speeds, surface and active portal IDs, wall clearances, nearest-neighbor center distances, contiguous behavioral intent spans, closest-pair separation metrics, explicit best-effort breach telemetry (`pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`), and a canonical SHA-256 fingerprint.

## Best-effort avoidance and current operating limits

Stage 1 intentionally treats collision avoidance as **best-effort** rather than a brittle hard geometric constraint because real scenes can contain narrow passages, dense crowds, or wall-adjacent landmarks where full planning or body separation is physically infeasible:

- **Smooth degradation with surface-valid boundary sliding:** Under `"powerlaw"` and `"orca"`, steering softly targets `planning_radius_m` when space permits and compresses gracefully toward `body_radius_m` (or closer) in cramped spaces while keeping non-portal motion grounded on walkable polygons (`wall_clearance >= 0.0` m) without hard positional snap-back jitter. By default (`SimConfig.allow_tight_corridor_fallback=True`), `Simulation` prefers strict `planning_radius_m` corridors and falls back to tighter radii (`body_radius_m`, then `0.0`) only if no wider corridor exists, logging every fallback in `Stage1Audit.degraded_route_warnings` while keeping direct `NavScene.find_path` strict.
- **Honest post-run audit separation:** `Stage1Audit` never hides tight passes or overlaps—callers and downstream Stage 2/5 stages inspect `min_wall_clearance_m`, `min_pairwise_distance_m`, `pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`, and `deadlock_warnings` to decide strict vs. degraded acceptance.
- **Single-lane doorway arbitration follows in Slice 4:** Without an active `PortalArbiter`, two opposing avatars entering a narrow `1.20 m` single-lane doorway simultaneously may still stall or brush past each other under local steering alone; tactical doorway yielding/queuing over `Portal` and `Bottleneck` staging points and richer persona/place-affordance minds follow in Slice 4.
