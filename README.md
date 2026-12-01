# Gen Crowds

Gen Crowds is an open-source Python and C++ project for generating living, animated 3D crowds in navigable 3D scenes. Given a navigable 3D environment and avatar goals, it combines **stateful autonomous crowd simulation** with **pluggable neural motion generation models (such as Kimodo)** to produce collision-safe, goal-driven, skeleton-animated avatars.

## Central mission

Gen Crowds owns the full end-to-end crowd generation pipeline bridging a navigable 3D scene to verified, skeleton-animated 3D crowds across two core pillars:

1. **Stateful autonomous avatars in navigable 3D scenes.** Avatars perceive nearby people, obstacles, bottlenecks, and activity places; act on assigned or randomized goals through stateful decision-making (yielding, queuing, pacing, inspecting, conversing); and move along continuously clearance-safe, human-plausible trajectories across multi-level 3D surfaces.
2. **Neural skeleton motion generation and verification.** Pluggable motion-generation backends (starting with Kimodo) synthesize per-avatar skeletal motion from each avatar's compiled trajectory and semantic action timeline, followed by 3D surface contact grounding and joint post-generation 3D skeleton verification across all avatars.

## Why another crowd simulation library?

Stateful autonomous crowd simulation by itself is not new. Existing ecosystems already solve pieces of the problem, yet leave the central integration gap untouched:

- **Pedestrian dynamics simulators (`JuPedSim`, `Vadere`, `UMANS`)** model 2D point-mass disks for civil-engineering flow and evacuation metrics. They do not target non-holonomic human turning kinematics, multi-level 3D animation, expressive behavioral acts, or neural motion-model conditioning.
- **Game-engine crowd stacks (`Recast/DetourCrowd`, Unreal Mass)** optimize for 16 ms real-time gameplay tightly coupled to monolithic game engines and mocap clip blend-trees. Real-time steering reacts tick-by-tick without hindsight, producing micro-hesitations and frame-to-frame velocity shifts that clash with multi-second generative motion priors.
- **Generative human motion models (`Kimodo`, `MDM`, `DiP`)** synthesize natural single-character 3D skeletons from root paths and prompts, but have no awareness of scene walls, narrow doorways, or other independently generated avatars—so stochastic root drift can easily turn a safe planned path into a 3D collision.

**Gen Crowds exists to solve the seam between crowd simulation and neural motion generation.** Because synthetic data, film previsualization, and offline 3D scene population do not require real-time 16 ms decisions, Gen Crowds separates generation into explicit offline stages: simulating reactive autonomous behavior first, then using full-episode hindsight to compile raw traces into decisive human **Motion Acts** inside the generator's feasible kinematic manifold, matching conditioning tightness to local obstacle/neighbor risk, grounding synthesized skeletons to 3D surfaces, and running joint 3D crowd audits with localized per-avatar retakes when stochastic drift causes a conflict.

## Architecture

Gen Crowds keeps its CPU-only simulation and compilation core cleanly separated from heavy neural motion runtimes through five explicit offline stages:

```text
  Navigable 3D Scene + Assigned / Randomized Goals
                         |
                         v
+-------------------------------------------------------------+
| Stage 1: Stateful Autonomous Crowd Simulation (C++20+Python)|
|    - Navigable 3D world (surfaces, holes, portals/ramps,    |
|      slopes, named activity places & affordances)           |
|    - Stateful autonomous minds (personas, perception,       |
|      assigned & randomized goals, yielding, queuing, dwell) |
|    - Continuous navigation + anticipatory local avoidance   |
|    -> Raw multi-agent world history & interaction events    |
+-------------------------------------------------------------+
                         |
                         v
+-------------------------------------------------------------+
| Stage 2: Motion-Act Compiler (Offline Editorial Bridge)     |
|    - Full-episode hindsight collapses reactive micro-jitter |
|      into decisive multi-second human Motion Acts           |
|    - Projects onto generator's feasible kinematic manifold  |
|      while re-verifying continuous obstacle/pair clearance  |
|    - Risk-adaptive conditioning tightness (looser in open   |
|      space, tighter at doors/corners) & natural seam splits |
|    -> CrowdEpisode (3D trajectories + semantic Motion Acts) |
+-------------------------------------------------------------+
                         |
                         v
+-------------------------------------------------------------+
| Stage 3: Pluggable Skeleton Motion Synthesis                |
|    - Model-agnostic MotionGenerator contract:               |
|      (CrowdEpisode + skeleton spec + seed) -> SkeletonTrack |
|    - v0.1: Kimodo client/adapter backend + no-GPU preview   |
+-------------------------------------------------------------+
                         |
                         v
+-------------------------------------------------------------+
| Stage 4: 3D Scene Grounding & Contact Adaptation            |
|    - Lifts planar/horizontal generated skeletons onto       |
|      actual 3D support faces (plazas, ramps, slopes)        |
+-------------------------------------------------------------+
                         |
                         v
+-------------------------------------------------------------+
| Stage 5: Joint 3D Crowd Audit & Selective Retake Loop       |
|    - Audits actual generated 3D skeletons jointly across    |
|      all N avatars (walls, pairwise bodies, root tracking)  |
|    - Re-seeds or tightens ONLY the failing avatar/window    |
|    -> Verified AnimatedCrowd (neutral skeleton tracks)      |
+-------------------------------------------------------------+
```

## Non-goals

- **Not a renderer or 3D scene editor:** Mesh rendering, lighting, avatar appearance/cloth, and Blender/Unreal UI tooling stay outside Gen Crowds; host applications integrate via thin scene-in / animated-crowd-out adapters.
- **Not a motion-model training framework:** Gen Crowds consumes motion generation models through pluggable backends rather than training diffusion or RL weights.
- **Not a civil-engineering evacuation compliance tool or real-time 60 FPS game-engine runtime:** The architecture prioritizes believable, deadlock-free, animation-trackable crowds through staged offline compilation and verification rather than evacuation throughput laws or zero-lookahead 16 ms steering.

## First-version scope (v0.1 — DSGen support)

Version `0.1` keeps every core abstraction general for 3D scenes while implementing the minimal vertical slice required by `datagen-aigc-render` (DSGen):

- **Canonical scene standard & offline prep:** Prepare external walkable triangle meshes or 2D polygons with interior holes offline through `gen_crowds.prep` into strictly 2.5D convex-polygon `NavScene` artifacts with cross-surface `Portal`s, same-surface `Bottleneck`s, walkable `Place` affordances, and portable schema-v1 JSON persistence (deferring raw non-walkable 3D architectural mesh voxelization to later versions).
- **Goals and stateful minds:** Support both explicitly assigned goals and randomized autonomous multi-goal roaming with varied speeds, bottleneck yielding, queuing, and dwell/observation activities under a deterministic `step(dt)` clock.
- **Motion-Act compilation & motion backend:** Compile simulated traces into generator-friendly Motion Acts with risk-adaptive conditioning, define the pluggable `MotionGenerator` interface, and ship a Kimodo client/adapter backend (connecting to a configured remote Kimodo service or injected callable without adding PyTorch/CUDA to the default Pixi environment) alongside a deterministic no-GPU kinematic preview backend for fast CI.
- **3D skeleton grounding & verification:** Ground generated 3D skeletons (starting with SOMA) onto scene surfaces and audit actual generated 3D body clearance against obstacles and all avatar pairs with localized re-seed recovery.

## Local setup

The setup guide covers the locked Pixi install, C++ extension build, and Python/C++ test commands. [Getting started](docs/README.md) · [Canonical NavScene & Prep](docs/canonical-navscene.md) · [Stage 1 simulator API](docs/stage1-simulator.md) · [Stage 2 & Stage 3 motion pipeline](docs/stage2-stage3-motion.md) · [Ground and verify an animated crowd](docs/stage4-stage5-grounding-verify.md)

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/gen_crowds/` | Python API, stateful mind layer, Motion-Act compiler, pluggable motion-generation backends, verification, and compiled `_core` extension package. |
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
