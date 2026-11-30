# Proposal

## Why

With Slice 2 complete, `gen-crowds` routes individual avatars around obstacles and across multi-level portals, but `StubSteeringKernel` still ignores neighboring avatars (`steering="powerlaw"` and `"orca"` raise `NotImplementedError`), so multiple avatars walk straight through one another and can step outside walkable polygon edges under yaw overshoot. At the same time, real scenes (such as Bandstand Rehearsal Square and narrow interior rooms from prior DSGen campaigns) contain tight pinches and wall-adjacent landmarks where hard geometric collision constraints cause oscillation, deadlock, or false infeasibility; multi-agent avoidance therefore needs to be **best-effort**, kinematically smooth, and paired with honest post-run clearance auditing.

## What Changes

- Implement two native C++20 best-effort local collision avoidance steering kernels behind `SimConfig.steering`: `"powerlaw"` (Karamouzas time-to-collision anticipatory energy gradient plus smooth local wall repulsion for natural human arcs) and `"orca"` (2D reciprocal velocity obstacle half-planes with RVO2 minimum-violation LP3 fallback for deterministic comparison).
- Propagate `planning_radius_m` alongside `body_radius_m` in C++20 `NeighborInfo` so local steerers softly target the full planning clearance envelope (`planning_radius_m`) when space exists while smoothly compressing toward `body_radius_m` (or closer) when tight scene geometry or dense crowds leave no wider gap.
- Add smooth surface-validity boundary sliding inside `WorldStepper::step` so non-portal motion stays grounded on valid walkable polygons (`wall_clearance >= 0.0` m) without hard body-radius snap-back or pairwise teleportation, while keeping `"off_mesh_link"` portal elevation/clearance semantics and 2.5D vertical neighbor exclusion intact.
- Add best-effort tight-corridor route fallback in `Simulation` (configurable via `SimConfig.allow_tight_corridor_fallback: bool = True`): `Simulation` always plans first with `planning_radius_m` (keeping direct `NavScene.find_path` strict), and only when a cramped scene has no corridor wide enough for `2 * planning_radius_m` falls back to `body_radius_m` (then topological `0.0`) while recording a degraded-corridor warning.
- Extend `Stage1Audit` in `SimulationTrace` with honest best-effort clearance telemetry (`pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`) so downstream Stage 2/5 compilers and callers can distinguish strict collision-free runs from degraded tight passes without breaking execution.
- Update Stage 1 unit, integration, and C++ CTest suites (head-on swap, 4-way crossing, circle swap, island multi-agent flow, cramped-corridor best-effort degradation, and real Bandstand multi-avatar roaming) and update `docs/stage1-simulator.md`.

## Capabilities

### New Capabilities
- `local-collision-avoidance`: Best-effort multi-agent anticipatory local collision avoidance (`"powerlaw"` and `"orca"`), smooth local wall avoidance, surface-validity boundary sliding, and graceful degradation when scene geometry or crowd density cannot guarantee full clearance.

### Modified Capabilities
- `autonomous-crowd-simulation`: Activate `"powerlaw"` and `"orca"` alongside `"stub"` in explicit steering-backend selection (removing the unimplemented-backend failure for those two backends while rejecting unsupported names) and add best-effort tight-corridor route fallback in `Simulation`.
- `simulation-trace-output`: Extend `Stage1Audit` with explicit best-effort breach and overlap telemetry (`pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`) while preserving all existing audit fields and deterministic SHA-256 trace fingerprinting.

## Impact

- **C++20 Core (`cpp/`):** `include/gen_crowds/sim/types.hpp`, `include/gen_crowds/sim/steering.hpp`, `src/sim/spatial_hash.cpp`, `src/sim/steering.cpp`, `src/sim/kinematics.cpp`, `src/sim/world_stepper.cpp`, `bindings/module.cpp`, and `tests/cpp/test_nav_and_sim.cpp`. Zero new third-party C++ dependencies (all algorithms implemented natively in Apache-2.0 C++20 over existing `Bvh2D` and `SpatialHash`).
- **Python Simulator & Trace (`src/gen_crowds/`):** `_core.pyi`, `sim/types.py` (`SimConfig.allow_tight_corridor_fallback`), `sim/simulation.py` (best-effort route fallback & audit warning collection), `sim/trace.py` (`Stage1Audit` telemetry fields, backward-compatible defaults), `docs/stage1-simulator.md`.
- **Tests (`tests/`):** Update `tests/unit/test_minds_and_config.py`, add C++ tests in `tests/cpp/test_nav_and_sim.cpp`, add Python unit/integration multi-agent steering and degradation benchmarks in `tests/unit/test_steering_and_audit.py` and `tests/integration/test_multi_agent_steering.py`, and run a read-only multi-avatar Bandstand verification check.
- **Deferred (unchanged):** Active doorway right-of-way arbitration (`PortalArbiter` yielding/queuing in narrow 1.20 m opposing doorways) and richer persona/affordance minds remain scoped for Slice 4; DSGen adapters and Stages 2–5 remain untouched.
