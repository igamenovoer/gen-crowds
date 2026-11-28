# Design

## Context

`gen-crowds` is a standalone Apache-2.0 Python 3.13 + C++20 project managed by Pixi (`scikit-build-core` + `nanobind` + `CMake`/`Ninja`). Currently it builds only a smoke-test C++ library (`cpp/src/version.cpp`) and a minimal Python binding (`gen_crowds._core`) exposing `core_version()` and `cpp_standard()`. See `proposal.md` for motivation and capability boundaries, and `specs/` for the behavioral requirements of `navigable-scene-model`, `autonomous-crowd-simulation`, and `simulation-trace-output`.

This design establishes the Stage 1 library-first architecture and a clean runnable **stub implementation** so programmers (and downstream DSGen adapters) can author 3D scenes, plug in autonomous or assigned minds, run deterministic simulations, and inspect Stage 1-to-Stage 2 traces before full C++ NavMesh A*/Funnel pathfinding, PowerLaw/ORCA collision avoidance, and hard clearance projection are implemented in follow-up changes.

## Goals / Non-Goals

**Goals:**
- Deliver the complete, stable Stage 1 public Python API and modular C++20 core layout (`math`, `nav`, `sim`) connected through `nanobind` with zero-copy or typed NumPy array exchange.
- Keep `cpp/` at the repository root alongside `src/gen_crowds/` so binary PyPI wheels remain free of C++ source files while PyPI `sdist` packages stay lean via explicit `[tool.scikit-build.sdist]` exclusions.
- Make the stub implementation genuinely executable and deterministic end-to-end: validates 3D scenes, performs exact baseline surface/boundary-edge queries and pairwise neighbor sensing, integrates non-holonomic human speed/yaw kinematics toward commanded targets, records lossless `SimulationTrace` + `Stage1Audit` outputs, and passes both C++ CTest and Python unit/integration tests.
- Define clean C++ extension seams (`Pathfinder`, `SteeringKernel`, `ClearanceProjector`) and Python extension seams (`Mind`, `PortalArbiter`) so real algorithms plug in later without breaking public signatures.

**Non-Goals:**
- Full multi-polygon NavMesh A* + Simple Stupid Funnel pathfinding, Constrained Delaunay Triangulation of arbitrary polygons with holes, or raw 3D triangle-soup voxelization (deferred to subsequent Stage 1 algorithm changes).
- Full anticipatory local collision avoidance (`PowerLaw`, `ORCA`), full multi-agent doorway deadlock resolution, or hard continuous wall/pair projection (requested `"powerlaw"` / `"orca"` backends raise `NotImplementedError` in this change).
- Stages 2–5 (`Motion-Act Compiler`, `Kimodo` backend, 3D skeleton grounding, joint 3D skeleton audit) and DSGen `CompiledSceneBundle` adapters.

## Decisions

### 1. Package layout: top-level `cpp/` alongside `src/gen_crowds/`
- **Decision:** Keep C++20 headers/sources under `cpp/include/gen_crowds/{math,nav,sim}/`, `cpp/src/`, and `cpp/bindings/module.cpp`, with Python modules under `src/gen_crowds/{scene,sim}/`, adding `src/gen_crowds/py.typed` and `[tool.scikit-build.sdist]` dev-directory exclusions (`openspec`, `pixi.lock`, `AGENTS.md`, `scripts`, `models`, `datasets`, `env.example`).
- **Rationale:** `wheel.packages = ["src/gen_crowds"]` automatically excludes raw `.cpp`/`.hpp` files from binary wheels while `scikit-build-core` includes git-tracked `cpp/` and `CMakeLists.txt` in `sdist` tarballs. Top-level `cpp/` also keeps standalone CMake/CTest builds clean for C++ consumers.
- **Alternatives considered:** Placing C++ inside `src/gen_crowds/_cpp/` (rejected because `wheel.packages` leaks C++ sources into binary wheels unless filtered); placing C++ under `src/cpp/` (viable, but top-level `cpp/` matches the existing scaffold and common hybrid Python/C++ conventions).

### 2. C++20 vs. Python ownership boundary and `nanobind` bridge
- **Decision:** Put geometry primitives (`math/vec.hpp`), 3D walkable surface storage & boundary-edge extraction (`nav/nav_mesh.hpp`, `nav/clearance.hpp`), pathfinder stub (`nav/pathfinder.hpp`), spatial neighbor lookup (`sim/spatial_hash.hpp`), steering interface (`sim/steering.hpp`), non-holonomic kinematic integrator (`sim/kinematics.hpp`), and per-tick stepper (`sim/world_stepper.hpp`) in `gen_crowds_core` (C++20, zero external C++ dependencies). Keep `SceneBuilder`, `AvatarSpec`, `Goal` types, `Observation`, `Mind` policies, `PortalArbiter`, `Simulation` orchestration, and `SimulationTrace` recording in Python (`numpy>=2.0` as the sole Python runtime dependency).
- **Rationale:** Programmers write and customize agent minds and scenarios in ergonomic Python, while spatial queries, neighbor lookups, kinematic stepping, and clearance math run natively in C++20 and establish the exact native interfaces needed when PowerLaw/ORCA and Funnel pathfinding land.
- **Alternatives considered:** Pure-Python stub first (rejected because postponing the C++/`nanobind` data layout risks redesigning array and handle ownership once C++ kernels arrive); implementing minds in C++ (rejected because library users need to plug custom Python `Mind` objects without recompiling C++).

### 3. General 3D multi-surface world model with lightweight fixture helper
- **Decision:** Represent scenes as named 3D `SurfaceMesh` triangle meshes (`(V, 3)` float64 vertices, `(T, 3)` int32 indices, right-handed Z-up metres) linked by directed/bidirectional `Portal` definitions and annotated with `Place` zones. Provide `SceneBuilder.add_box_surface(...)` (two triangles forming a rectangle at elevation `z`) for concise test fixtures without adding a polygon triangulation dependency in v0.1.
- **Rationale:** Directly supports elevated stages, ramps, slopes, and overlapping multi-level floors from Day 1 while staying strictly `numpy`-only. Each surface extracts its boundary edges (triangle edges with count == 1) in C++ at build time so `NavWorld` can compute exact point-to-boundary distances and normals immediately in the stub.
- **Alternatives considered:** Flat 2D polygon-first API backed by Shapely (rejected to avoid locking the general 3D core to 2D geometry or forcing a Shapely/GEOS dependency on `gen-crowds` users).

### 4. Decoupled clocks and semantic `MindDecision` contract
- **Decision:** `Simulation` ticks the C++ `WorldStepper` at `dt_s` (default `1/30` s) and invokes Python `Mind.decide(obs, state)` at `mind_hz` (default `5.0` Hz, every `max(1, round(1 / (mind_hz * dt_s)))` ticks) plus immediate event triggers (`goal_reached`, `portal_blocked`). `Mind.decide()` returns a semantic `MindDecision` (`mode`, `target_xyz` or `target_place_id`, `preferred_speed_mps`, `gait`, `action_tag`, `gaze_target_xyz`, `priority`) rather than raw velocities.
- **Rationale:** Matches human reaction cadence (~200 ms), reduces Python callback overhead by ~6x, keeps custom minds simple and decoupled from steering math, and directly yields clean `BehaviorSpan` transitions for Stage 2.
- **Alternatives considered:** Calling Python minds at 30 Hz (rejected as unnecessary overhead that encourages tick-level state chatter).

### 5. Honest baseline stub semantics and explicit `NotImplementedError`
- **Decision:** `SimConfig.steering` defaults to `"stub"` in this change. The `"stub"` C++ `WorldStepper` performs direct-to-target heading and speed integration respecting `max_speed_mps`, `max_accel_mps2`, `max_decel_mps2`, and `max_yaw_rate_rad_s`, projects vertical position `z` onto the active surface triangle (switching surfaces cleanly when crossing an allowed portal endpoint), and computes exact wall boundary clearance and 2.5D neighbor distances (filtering pairs with `|z_a - z_b| >= avatar_height_m`). Requesting `steering="powerlaw"` or `steering="orca"` raises `NotImplementedError` during `Simulation` initialization.
- **Rationale:** Gives users an immediately runnable, deterministic, kinematically smooth stub to test APIs, custom minds, and trace schemas while making unimplemented collision-avoidance capabilities completely explicit.
- **Alternatives considered:** Silently mapping `"powerlaw"`/`"orca"` to `"stub"` (rejected because silent fallbacks hide missing safety guarantees).

### 6. Deterministic per-avatar RNG and canonical trace fingerprinting
- **Decision:** Derive each avatar's `numpy.random.Generator` deterministically from `SHA-256(f"{seed}:{avatar_id}")` rather than consuming a shared global RNG in iteration order. Compute `Stage1Audit.fingerprint` as `sha256:` over canonicalized deterministic trace metadata and rounded/IEEE-754 little-endian array bytes.
- **Rationale:** Adding or reordering unrelated avatars does not scramble another avatar's random draws, and `SimulationTrace` outputs remain auditable and regression-testable across runs.

### 7. Module scaffold
```text
cpp/
  include/gen_crowds/
    version.hpp
    math/vec.hpp
    nav/{nav_mesh.hpp, pathfinder.hpp, clearance.hpp}
    sim/{types.hpp, spatial_hash.hpp, steering.hpp, kinematics.hpp, world_stepper.hpp}
  src/
    version.cpp
    nav/{nav_mesh.cpp, pathfinder.cpp, clearance.cpp}
    sim/{spatial_hash.cpp, steering.cpp, kinematics.cpp, world_stepper.cpp}
  bindings/module.cpp
src/gen_crowds/
  __init__.py, _core.pyi, py.typed
  scene/{__init__.py, models.py, builder.py}
  sim/{__init__.py, types.py, observation.py, mind.py, portal_arbitration.py, simulation.py, trace.py}
tests/
  cpp/{CMakeLists.txt, test_core.cpp, test_nav_and_sim.cpp}
  unit/{test_core_binding.py, test_scene_builder.py, test_minds_and_config.py}
  integration/{test_package.py, test_stage1_stub_simulation.py}
```

## Risks / Trade-offs

- **Stub trajectories do not yet avoid interior obstacles or neighbors** → Explicitly document `"stub"` as a non-avoiding baseline in docstrings and `SimConfig`, raise `NotImplementedError` for `"powerlaw"`/`"orca"`, and always compute exact `wall_clearance_m` and `min_pairwise_distance_m` in `Stage1Audit` so violations are visible rather than hidden.
- **Naive O(T) surface triangle scan and O(N²) pairwise checks in the stub** → Acceptable for v0.1 stub fixtures (tens of triangles, 1–50 avatars); isolate behind `NavMesh` and `SpatialHash` C++ interfaces so BVH and uniform-grid acceleration drop in without API changes.
- **Adding `numpy>=2.0` changes `pixi.lock`** → Re-lock across all five platforms (`linux-64`, `linux-aarch64`, `osx-64`, `osx-arm64`, `win-64`) via `pixi lock` and verify `pixi install --locked` and `pixi run --locked test`.
- **`nanobind` NumPy array marshaling across C++ and Python** → Use standard `nanobind/ndarray.h` with contiguous `double`/`int32` views and verify shapes/contiguity at the binding boundary to prevent UB on non-contiguous user arrays.
