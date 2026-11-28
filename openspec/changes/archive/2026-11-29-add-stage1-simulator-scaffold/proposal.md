# Proposal

## Why

Gen Crowds currently contains only a version-reporting C++/Python smoke scaffold (`core_version` / `cpp_standard`) with no scene representation, autonomous simulation API, or trace contract. Establishing the full Stage 1 library-first Python/C++20 API scaffold and a runnable deterministic stub implementation first locks down the programming interface, C++/Python `nanobind` boundary, PyPI-clean package layout, and Stage 1-to-Stage 2 trace handoff before implementing full NavMesh pathfinding, anticipatory collision avoidance, and hard clearance projection.

## What Changes

- Introduce the general 3D navigable scene construction API (`SceneBuilder`, `SurfaceMesh`, `Portal`, `Place`, `Scene`) in Python backed by a C++20 `NavWorld` structure exposed through `gen_crowds._core`, including a `add_box_surface` convenience helper for fast test fixtures alongside raw 3D triangle surfaces.
- Introduce the library-first Stage 1 autonomous crowd simulation API (`AvatarProfile`, `AvatarSpec`, `Goal` types, `Observation`, `Mind` protocol, built-in `GoalQueueMind` and `UtilityRoamMind`, `PortalArbiter` hook, `SimConfig`, and `Simulation` with both `.step()` and `.run()`) backed by a C++20 `WorldStepper` baseline stub implementation.
- Enforce decoupled tactical (`mind_hz`) and locomotion (`dt_s`) clocks, deterministic per-avatar RNG streams derived from `(world_seed, avatar_id)`, and explicit `NotImplementedError` diagnostics when requesting unimplemented steering backends (`"powerlaw"`, `"orca"`) rather than silently substituting the stub stepper.
- Introduce the Stage 1-to-Stage 2 trace contract (`SimulationTrace`, `AvatarTrace`, `BehaviorSpan`, `Stage1Audit`) retaining per-frame 3D positions, velocities, headings, speeds, surface and portal IDs, wall and nearest-neighbor clearance metrics, behavioral intent spans, and deterministic fingerprints.
- Organize C++20 modules cleanly under top-level `cpp/include/gen_crowds/{math,nav,sim}/` and `cpp/src/`, keep Python modules under `src/gen_crowds/{scene,sim}/`, add `numpy>=2.0` as the sole Python runtime dependency, add `src/gen_crowds/py.typed`, and add `[tool.scikit-build.sdist]` dev-file exclusions for clean PyPI source and wheel builds.
- Add C++ CTest and Python unit/integration test suites covering scene validation, C++/Python binding interop, custom and built-in minds, determinism, decoupled clock ticking, and end-to-end stub simulation traces.

## Capabilities

### New Capabilities

- `navigable-scene-model`: General 3D multi-surface navigable world definition, portal/crossing connectivity with traversal permissions, semantic activity places, validation, and C++20 `NavWorld` spatial query bindings.
- `autonomous-crowd-simulation`: Library-first deterministic crowd simulator with pluggable Python `Mind` decision policies, assigned and autonomous roaming goals, decoupled tactical/locomotion clocks, explicit steering-kernel selection, and C++20 `WorldStepper` stub execution.
- `simulation-trace-output`: Structured, deterministic Stage 1 simulation trace and audit output (`SimulationTrace`, `AvatarTrace`, `BehaviorSpan`, `Stage1Audit`) carrying full spatial, clearance, and behavioral-intent metadata for downstream Stage 2 Motion-Act compilation.

### Modified Capabilities

## Impact

- **C++20 core & bindings (`cpp/`, `CMakeLists.txt`):** Expands `gen_crowds_core` from a single `version.cpp` to modular `math`, `nav`, and `sim` headers/sources and updates `cpp/bindings/module.cpp` and `src/gen_crowds/_core.pyi`.
- **Python package (`src/gen_crowds/`):** Adds `scene/` and `sim/` subpackages, `py.typed`, and public top-level re-exports in `src/gen_crowds/__init__.py`.
- **Dependencies & packaging (`pyproject.toml`, `pixi.lock`):** Adds `numpy>=2.0` to `[project].dependencies` (and updates `pixi.lock`), configures `[tool.scikit-build.sdist]` exclusions, and preserves zero external C++ library dependencies.
- **Tests & documentation (`tests/cpp/`, `tests/unit/`, `tests/integration/`, `docs/`):** Adds C++ and Python tests for the Stage 1 scaffold and stub simulation; updates getting-started/API docs.
- **Downstream systems:** No changes to `datagen-aigc-render` runtime code or dependencies in this change; DSGen integration remains a separate downstream step once `gen-crowds` Stage 1 functionality matures.
