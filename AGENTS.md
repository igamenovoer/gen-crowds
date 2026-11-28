# Gen Crowds development guide

This checkout owns the Python package, C++20 core library, Python/C++ bindings, build metadata, Pixi environment, and functional verification.

- Put public Python interfaces, scene adapters, and behavioral/mind logic under `src/gen_crowds/`. Put performance-critical spatial, steering, and kinematic kernels in C++20 under `cpp/include/gen_crowds/` and `cpp/src/`, with `nanobind` bindings in `cpp/bindings/`.
- Keep C++ unit tests under `tests/cpp/` and Python test suites, helpers, and fixtures under `tests/`. [Test layout](tests/README.md)
- Keep runnable experiments in `scripts/`, usage and API references in `docs/`, and functional settings in `configs/`.
- Use `models/` and `datasets/` for acquisition instructions and manifests. Record required source submodules under `extern/tracked/`.
- Document runtime settings in `env.example` when a feature introduces them. Keep local values in the ignored `.env`.
- Update `pixi.lock` with `pixi lock` when changing dependency declarations in `pyproject.toml`. Rebuild the editable native extension with `pixi run rebuild` after editing C++ sources.
- Use the globally installed OpenSpec skills for spec-driven work. Run OpenSpec from this checkout's root and keep specifications and change records under `openspec/`.

## Third-party libraries and licensing policy

`gen-crowds` is published under **Apache-2.0**, and its distributed Python package, C++20 extension, and wheels must remain Apache-2.0-compatible and buildable without network fetches during CMake configuration. Evaluate third-party libraries using three rules:

1. **Broadly or fully useful and Apache-2.0-compatible:** integrate as a dependency (or vendor a small self-contained library under `cpp/third_party/` with its upstream license preserved). Examples include `nanobind` (BSD-3-Clause), `numpy` (BSD-3-Clause), `mapbox/earcut.hpp` (ISC), and future candidates such as `Clipper2` (BSL-1.0) for 2D polygon booleans/offsetting or `recastnavigation` (zlib) if raw 3D triangle-soup voxelization is added.
2. **Only a small subset is useful (or tight coupling to `gen-crowds` data structures wins):** learn the algorithms and design patterns and reimplement them cleanly against `gen-crowds`'s own flat C++20 or Python structures (for example flat-array AABB BVHs, 3D vertex welding, Hertel-Mehlhorn convex merging, clearance-aware A* + Simple Stupid Funnel, and ORCA/PowerLaw local steering).
3. **License-incompatible (such as GPL, LGPL, or non-commercial — e.g., CGAL algorithmic packages, JuPedSim, GEOS/Shapely, or Shewchuk's Triangle):** never link, vendor, or translate source code line-by-line into `gen-crowds`. When such a library addresses an important problem, study its underlying published algorithms, math, and architectural ideas and write an independent Apache-2.0 implementation adapted to `gen-crowds`.

Run the setup and verification commands from this checkout's root. [Getting started](docs/README.md)
