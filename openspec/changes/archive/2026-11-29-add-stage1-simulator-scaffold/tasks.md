# Tasks

## 1. Packaging and Dependency Setup

- [x] 1.1 Add `numpy>=2.0` to `[project].dependencies`, configure `[tool.scikit-build.sdist]` exclusions for dev-only directories (`openspec`, `pixi.lock`, `AGENTS.md`, `scripts`, `models`, `datasets`, `env.example`), add empty `src/gen_crowds/py.typed`, and regenerate `pixi.lock` with `pixi lock`; verify `pixi install --locked` succeeds across the locked environment.

## 2. C++20 Navigable Scene and Clearance Core

- [x] 2.1 Implement C++20 geometry primitives (`cpp/include/gen_crowds/math/vec.hpp`), multi-surface `NavMesh` with boundary-edge extraction and portal storage (`cpp/include/gen_crowds/nav/nav_mesh.hpp`, `cpp/src/nav/nav_mesh.cpp`), surface lookup and exact boundary-edge clearance queries (`cpp/include/gen_crowds/nav/clearance.hpp`, `cpp/src/nav/clearance.cpp`), and baseline `Pathfinder` stub (`cpp/include/gen_crowds/nav/pathfinder.hpp`, `cpp/src/nav/pathfinder.cpp`), registering sources in `CMakeLists.txt`; verify compilation via `pixi run --locked build-cpp`.
- [x] 2.2 Add C++ unit tests in `tests/cpp/test_nav_and_sim.cpp` (registered in `tests/cpp/CMakeLists.txt`) covering multi-surface construction, portal permission queries, elevation lookup, positive interior boundary clearance, and non-positive outside-surface clearance; verify `pixi run --locked test-cpp` passes all tests.

## 3. C++20 Stub Stepper and `nanobind` Bindings

- [x] 3.1 Implement C++20 simulation types (`cpp/include/gen_crowds/sim/types.hpp`), 2.5D neighbor spatial query (`cpp/include/gen_crowds/sim/spatial_hash.hpp`, `cpp/src/sim/spatial_hash.cpp`), pluggable `SteeringKernel` interface with `"stub"` implementation (`cpp/include/gen_crowds/sim/steering.hpp`, `cpp/src/sim/steering.cpp`), non-holonomic human kinematic integrator (`cpp/include/gen_crowds/sim/kinematics.hpp`, `cpp/src/sim/kinematics.cpp`), and deterministic `WorldStepper` (`cpp/include/gen_crowds/sim/world_stepper.hpp`, `cpp/src/sim/world_stepper.cpp`), adding C++ tests in `tests/cpp/test_nav_and_sim.cpp` for speed/accel/yaw limits and vertical neighbor filtering; verify `pixi run --locked test-cpp` passes.
- [x] 3.2 Expose `NavWorld`, `WorldStepper`, and query/step types through `cpp/bindings/module.cpp` using `nanobind` with contiguous NumPy array validation, update `src/gen_crowds/_core.pyi`, rebuild via `pixi run --locked rebuild`, and extend `tests/unit/test_core_binding.py` to exercise native scene compilation, clearance queries, and single-tick stepping from Python; verify `pixi run --locked test-python` passes.

## 4. Python Scene API, Stateful Minds, Simulation Loop, and Trace Output

- [x] 4.1 Implement `src/gen_crowds/scene/{__init__.py,models.py,builder.py}` (`SurfaceMesh`, `Portal`, `Place`, `Scene`, `SceneBuilder` including `add_surface`, `add_box_surface`, `add_portal`, `add_place`, validation, and `NavWorld` compilation) and add unit tests in `tests/unit/test_scene_builder.py` covering valid multi-level scenes, portal permission queries, malformed geometry/duplicate ID errors, and clearance queries; verify `pixi run --locked test-python` passes.
- [x] 4.2 Implement `src/gen_crowds/sim/{__init__.py,types.py,observation.py,mind.py,portal_arbitration.py,simulation.py,trace.py}` and top-level exports in `src/gen_crowds/__init__.py` covering `AvatarProfile`, `AvatarSpec`, `Goal` types (`GoToPlace`, `GoToPoint`, `FollowWaypoints`, `RoamPlaces`, `Hold`), `Observation`, `Mind` protocol, `GoalQueueMind`, `UtilityRoamMind`, `PortalArbiter` stub, `SimConfig` (raising `NotImplementedError` for `"powerlaw"`/`"orca"`), decoupled `dt_s`/`mind_hz` clocks, per-avatar deterministic RNG, `.step()` / `.run()`, and `SimulationTrace` / `AvatarTrace` / `BehaviorSpan` / `Stage1Audit` with SHA-256 fingerprinting; add unit tests in `tests/unit/test_minds_and_config.py` verifying validation errors, tactical tick cadence, vertical neighbor exclusion, custom mind plug-ins, and explicit `NotImplementedError` on unimplemented steering kernels; verify `pixi run --locked test-python` passes.
- [x] 4.3 Document the Stage 1 library API and stub-mode operating limits in `docs/stage1-simulator.md` and link it from `docs/README.md` and `README.md`; verify the documented quickstart snippet executes cleanly under `pixi run --locked python`.

## 5. End-to-End Integration and Packaging Verification

- [x] 5.1 Add integration tests in `tests/integration/test_stage1_stub_simulation.py` covering multi-avatar runs with mixed `GoalQueueMind`, `UtilityRoamMind`, and custom minds across multi-surface scenes, bit-for-bit determinism across repeated runs, equivalence of manual `.step()` vs. `.run()`, contiguous `BehaviorSpan` transitions on goal arrival/dwell, and `Stage1Audit` closest-pair and wall-clearance metrics; verify `pixi run --locked test` passes both C++ and Python suites.
- [x] 5.2 Verify clean packaging and wheel hygiene by inspecting the built editable installation and confirming `tests/integration/test_package.py` passes alongside `pixi run --locked test` and no `.cpp`/`.hpp` files are placed under `src/gen_crowds/`.
