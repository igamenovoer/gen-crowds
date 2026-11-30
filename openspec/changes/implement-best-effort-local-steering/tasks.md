# Tasks

## 1. C++20 Best-Effort Local Steering Kernels (`PowerLaw` & `ORCA`) and Boundary Sliding

- [x] 1.1 Extend `NeighborInfo` with `planning_radius_m` in `cpp/include/gen_crowds/sim/types.hpp`, `cpp/src/sim/spatial_hash.cpp`, `cpp/bindings/module.cpp`, and `src/gen_crowds/_core.pyi`, pass `dt_s` into `SteeringKernel::compute`, and implement `PowerLawSteeringKernel` (Karamouzas TTC energy gradient, adaptive `planning_radius_m` -> `body_radius_m` separation, deterministic right-hand head-on symmetry bias, and `boundary_bvh` soft wall repulsion) in `cpp/include/gen_crowds/sim/steering.hpp` and `cpp/src/sim/steering.cpp`; verify with CTest cases in `tests/cpp/test_nav_and_sim.cpp` covering head-on pass, 4-way crossing, vertical-level non-interference, and bounded cramped-space behavior.
- [x] 1.2 Implement `OrcaSteeringKernel` (2D reciprocal ORCA half-planes with stationary-neighbor full responsibility, `boundary_bvh` soft obstacle half-planes, deterministic collinear nudge, and RVO2 `linearProgram1`/`2`/`3` best-effort minimum-violation fallback) in `cpp/include/gen_crowds/sim/steering.hpp` and `cpp/src/sim/steering.cpp`, and wire `make_steering_kernel` to construct `PowerLawSteeringKernel` and `OrcaSteeringKernel`; verify with CTest cases in `tests/cpp/test_nav_and_sim.cpp` covering head-on swap, circle swap, over-constrained LP3 fallback without NaNs, and deterministic repeatability.
- [x] 1.3 Add smooth surface-validity boundary sliding (`wall_clearance >= 0.0` m without hard body-radius or pairwise positional snap) inside `WorldStepper::step` (`cpp/src/sim/world_stepper.cpp`), checking destination-surface and `"on_mesh_seam"` / `"off_mesh_link"` portal handoffs before clamping, and verify with CTest assertions in `tests/cpp/test_nav_and_sim.cpp` confirming non-portal motion stays grounded on walkable polygons while `"off_mesh_link"` bridges and `"on_mesh_seam"` transitions remain unimpeded.

## 2. Best-Effort Tight-Corridor Fallback, Honest `Stage1Audit`, and Simulator Docs

- [x] 2.1 Add `allow_tight_corridor_fallback: bool = True` to `SimConfig` (`src/gen_crowds/sim/types.py`), implement best-effort fallback planning (`planning_radius_m` -> `body_radius_m` -> `0.0`, recording deduplicated warnings) in `Simulation._plan_route` (`src/gen_crowds/sim/simulation.py`), and extend `Stage1Audit` and `build_simulation_trace` (`src/gen_crowds/sim/trace.py`) with `pairwise_overlap_duration_s`, `wall_breach_duration_s`, and `degraded_route_warnings`; verify by updating `tests/unit/test_minds_and_config.py` and adding `tests/unit/test_steering_and_audit.py` covering explicit backend selection, deterministic replay, tight-corridor fallback vs. strict rejection, and audit overlap/breach telemetry.
- [x] 2.2 Add multi-agent integration tests in `tests/integration/test_multi_agent_steering.py` verifying both `steering="powerlaw"` and `steering="orca"` on head-on swap, 8-avatar circle swap, multi-avatar island courtyard flow, multi-level vertical separation, and a cramped sub-`2 * planning_radius_m` corridor best-effort squeeze (confirming kinematic bounds, smooth non-oscillatory completion, and accurate `Stage1Audit` reporting), and update `docs/stage1-simulator.md` to document `"powerlaw"`, `"orca"`, best-effort semantics, `Stage1Audit` breach telemetry, and remaining Slice 4 doorway-arbitration scope while verifying the documented quickstart runs cleanly.

## 3. Cross-Cutting Build and Real Bandstand Multi-Avatar Verification

- [x] 3.1 Run `pixi run --locked rebuild` and `pixi run --locked test` (`test-cpp` and `test-python`) inside `realworks/main/extern/tracked/gen-crowds` and verify all C++ CTest and Python suites pass with zero regressions.
- [x] 3.2 Run a read-only multi-avatar simulation check against the real `0022-bandstand-rehearsal-square` baked `NavScene` (`12,247` polygons, `N = 8` roaming avatars under both `steering="powerlaw"` and `steering="orca"` for `15 s`), verifying fast CPU execution, finite grounded 3D trajectories, bit-for-bit seed determinism, and accurate `Stage1Audit` telemetry.

## Workflow follow-up

- Review and approve the completed implementation before archiving with `/openspec-archive-change`.
- Commit and push `gen-crowds`, pin the updated submodule revision in `realworks/main`, and update the `metaproj` gitlink once verified.
