# Getting started with Gen Crowds

## Install

With Pixi installed, run this command from the Gen Crowds repository root.

```bash
pixi install --locked
```

Pixi provisions Python 3.13, a C++20 compiler, CMake, Ninja, `scikit-build-core`, and `nanobind` from `pixi.lock`, compiles the `gen_crowds._core` extension, and installs `gen_crowds` in editable mode. Python edits under `src/gen_crowds/` take effect immediately; after editing C++ sources under `cpp/`, run `pixi run --locked rebuild`. [Project manifest](../pyproject.toml)

## Verify

Run both the standalone C++ CTest suite and the Python verification suites in the locked environment.

```bash
pixi run --locked test
```

You can also run each language suite independently:

```bash
pixi run --locked test-cpp
pixi run --locked test-python
```

The current suites verify the C++20 core library build, the compiled `nanobind` Python binding (`gen_crowds._core`), canonical `NavScene` validation and JSON v1 round-trips, `gen_crowds.prep` bakers and bottleneck detection, stateful minds, deterministic Stage 1 simulation traces, Stage 2 Motion-Act compilation, Stage 3 model-blind synthesis contracts/orchestration/preview, package import, and installed distribution metadata. [Canonical NavScene & Prep](canonical-navscene.md) · [Stage 1 simulator API](stage1-simulator.md) · [Stage 2 & Stage 3 motion pipeline](stage2-stage3-motion.md) · [Test layout](../tests/README.md)

## First-version scope

Version `0.1` targets the end-to-end capabilities needed to support `datagen-aigc-render` (DSGen): stateful autonomous crowd simulation over compiled 3D walkable surfaces, portals, and activity places; pluggable skeleton motion generation via a Kimodo client/adapter backend (plus a no-GPU preview backend); and post-generation 3D skeleton grounding and clearance verification. Core abstractions remain general for 3D scenes and independent of DSGen internals. [Project overview](../README.md)
