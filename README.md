# Gen Crowds

Gen Crowds is an open-source Python and C++ project for generating living, animated 3D crowds in navigable 3D scenes. Given a navigable 3D environment and avatar goals, it combines **stateful autonomous crowd simulation** with **pluggable neural motion generation models (such as Kimodo)** to produce collision-safe, goal-driven, skeleton-animated avatars.

## Central mission

Most existing tools solve only one half of crowd creation: pedestrian simulators move point-mass disks without human locomotion kinematics or expressive motion synthesis, while generative motion models synthesize isolated single-character clips with no awareness of walls, doorways, or neighboring avatars. Gen Crowds owns the full end-to-end crowd generation pipeline bridging a navigable 3D scene to animated 3D crowd skeletons across two core pillars:

1. **Stateful autonomous avatars in navigable 3D scenes.** Avatars perceive nearby people, obstacles, bottlenecks, and activity places; act on assigned or randomized goals through stateful decision-making (yielding, queuing, pacing, inspecting, conversing); and move along continuously clearance-safe, non-holonomic human locomotion trajectories across multi-level 3D surfaces.
2. **Neural skeleton motion generation and verification.** Pluggable motion-generation backends (starting with Kimodo) synthesize per-avatar skeletal motion directly from each avatar's simulated trajectory and semantic action timeline, followed by terrain/surface contact grounding and post-generation 3D skeleton verification against obstacles and neighboring bodies.

## Architecture

Gen Crowds keeps its CPU-only simulation core cleanly separated from heavy neural motion runtimes through three internal layers:

```text
  Navigable 3D Scene + Assigned / Randomized Goals
                         |
                         v
+-------------------------------------------------------------+
| 1. Crowd Mind & Simulation Core (C++20 + Python, CPU-only)  |
|    - Navigable 3D world (surfaces, holes, portals/ramps,    |
|      slopes, named activity places & affordances)           |
|    - Stateful autonomous minds (personas, perception,       |
|      assigned & randomized goals, yielding, queuing, dwell) |
|    - Continuous navigation + anticipatory local avoidance   |
|      + non-holonomic human locomotion kinematics            |
|    -> CrowdEpisode (3D trajectories, headings, support      |
|       surfaces, hysteresis-stabilized action timelines)     |
+-------------------------------------------------------------+
                         |
                         v
+-------------------------------------------------------------+
| 2. Skeleton Motion Generation Layer (Pluggable Backends)    |
|    - Model-agnostic MotionGenerator contract:               |
|      (CrowdEpisode + skeleton spec + seed) -> SkeletonTrack |
|    - Action/kinematics conditioning compiler, windowing,    |
|      and deterministic seed/cache provenance                |
|    - v0.1: Kimodo client/adapter backend + no-GPU preview   |
+-------------------------------------------------------------+
                         |
                         v
+-------------------------------------------------------------+
| 3. Grounding & 3D Crowd Verification Layer                  |
|    - Surface/ramp contact grounding                         |
|    - Post-generation 3D skeleton audit (scene clearance,    |
|      pairwise body separation, root tracking fidelity)      |
|    - Targeted re-seed/retry on stochastic generation drift  |
|    -> Verified AnimatedCrowd (neutral skeleton tracks)      |
+-------------------------------------------------------------+
```

## Non-goals

- **Not a renderer or 3D scene editor:** Mesh rendering, lighting, avatar appearance/cloth, and Blender/Unreal UI tooling stay outside Gen Crowds; host applications integrate via thin scene-in / animated-crowd-out adapters.
- **Not a motion-model training framework:** Gen Crowds consumes motion generation models through pluggable backends rather than training diffusion or RL weights.
- **Not a civil-engineering evacuation compliance tool:** The simulator optimizes for believable, deadlock-free, animation-trackable crowds rather than egress throughput regulations.

## First-version scope (v0.1 — DSGen support)

Version `0.1` keeps every core abstraction general for 3D scenes while implementing the minimal vertical slice required by `datagen-aigc-render` (DSGen):

- **Scene input:** Consume pre-triangulated walkable 3D surfaces, interior holes, multi-level crossing portals (such as authorized ramps versus blocked stairs), and named activity places (deferring raw triangle-soup navmesh baking to later versions).
- **Goals and stateful minds:** Support both explicitly assigned goals and randomized autonomous multi-goal roaming with varied speeds, bottleneck yielding, queuing, and dwell/observation activities under a deterministic `step(dt)` clock.
- **Motion generation backend:** Define the pluggable `MotionGenerator` interface and ship a Kimodo client/adapter backend (connecting to a configured remote Kimodo service or injected callable without adding PyTorch/CUDA to the default Pixi environment), alongside a deterministic no-GPU kinematic preview backend for fast CI.
- **3D skeleton verification:** Guarantee continuous clearance during simulation and audit generated 3D skeletons (starting with SOMA) for scene containment, pairwise body separation, root tracking, and terrain contact grounding.

## Local setup

The setup guide covers the locked Pixi install, C++ extension build, and Python/C++ test commands. [Getting started](docs/README.md)

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/gen_crowds/` | Python API, stateful mind layer, pluggable motion-generation backends, verification, and compiled `_core` extension package. |
| `cpp/` | C++20 simulation and geometry core (`include/`, `src/`) and `nanobind` Python bindings (`bindings/`). |
| `CMakeLists.txt` | CMake build configuration shared by `scikit-build-core` and standalone C++ builds. |
| `tests/` | C++ (`cpp/`) and Python (`unit/`, `integration/`, `acceptance/`, `instructional/`, `manual/`) verification suites. [Test suites](tests/README.md) |
| `scripts/` | Functional commands and runnable experiments. |
| `docs/` | Usage, APIs, formats, and requirements. |
| `configs/` | Functional configuration. |
| `models/` and `datasets/` | Acquisition instructions and manifests for external resources. |
| `extern/tracked/` | Pinned source dependencies. |
| `openspec/` | Gen Crowds specifications, proposed changes, and archived changes. |
| `pyproject.toml` and `pixi.lock` | Package metadata, build configuration, Pixi environments, tasks, and lockfile. |
| `env.example` | Template for runtime environment settings. |

Contributor guidance lives in [AGENTS.md](AGENTS.md).

Licensed under the Apache License, Version 2.0. [License text](LICENSE)
