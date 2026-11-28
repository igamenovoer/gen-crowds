# Gen Crowds

Gen Crowds is an open-source Python and C++ library for autonomous, stateful crowd simulation in general 3D scenes. Avatars observe their surroundings, select goals and activities from internal state, navigate multi-level geometry, avoid obstacles and neighbors continuously, and emit smooth locomotion trajectories alongside semantic action timelines.

## Goals

- **General 3D scenes.** Represent navigable multi-level surfaces, interior obstacles, ramps, doorways, and named activity places without flat-grid state explosion.
- **Stateful autonomous minds.** Model observation-driven goal selection, randomized personas, yielding, queuing, and multi-step activities instead of static point-to-point scripts.
- **Continuous safe kinematics.** Couple global navigation, anticipatory local collision avoidance, and non-holonomic human locomotion constraints inside the simulation loop so paths are smooth and clearance-safe by construction.
- **Animation-ready outputs.** Produce deterministic 3D trajectories, headings, speeds, and intent-aligned action spans suitable for downstream motion generators.

## First-version scope (v0.1 — DSGen support)

The initial version focuses strictly on the features needed to support `datagen-aigc-render` (DSGen) crowd motion workflows:

- Ingest compiled walkable geometry, interior holes, crossing permissions (such as ramps versus blocked stairs), and activity places from DSGen scene bundles.
- Provide deterministic multi-agent routing, bottleneck yielding, continuous obstacle and pairwise clearance, and non-holonomic human locomotion filtering at the scene clock.
- Support randomized goal and activity selection with varied speeds and explicit semantic state spans compatible with Kimodo path and prompt conditioning.

Broader general-3D features—such as arbitrary raw triangle-soup navmesh baking, large-scale multi-floor dynamic obstacles, or closed-loop physics controllers—are deferred to later versions.

## Local setup

The setup guide covers the locked Pixi install, C++ extension build, and Python/C++ test commands. [Getting started](docs/README.md)

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/gen_crowds/` | Python API, high-level simulation/mind layer, and compiled `_core` extension package. |
| `cpp/` | C++20 simulation core (`include/`, `src/`) and `nanobind` Python bindings (`bindings/`). |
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
