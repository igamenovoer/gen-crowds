# Gen Crowds development guide

This checkout owns the Python package, C++20 core library, Python/C++ bindings, build metadata, Pixi environment, and functional verification.

- Put public Python interfaces, scene adapters, and behavioral/mind logic under `src/gen_crowds/`. Put performance-critical spatial, steering, and kinematic kernels in C++20 under `cpp/include/gen_crowds/` and `cpp/src/`, with `nanobind` bindings in `cpp/bindings/`.
- Keep C++ unit tests under `tests/cpp/` and Python test suites, helpers, and fixtures under `tests/`. [Test layout](tests/README.md)
- Keep runnable experiments in `scripts/`, usage and API references in `docs/`, and functional settings in `configs/`.
- Use `models/` and `datasets/` for acquisition instructions and manifests. Record required source submodules under `extern/tracked/`.
- Document runtime settings in `env.example` when a feature introduces them. Keep local values in the ignored `.env`.
- Update `pixi.lock` with `pixi lock` when changing dependency declarations in `pyproject.toml`. Rebuild the editable native extension with `pixi run rebuild` after editing C++ sources.
- Use the globally installed OpenSpec skills for spec-driven work. Run OpenSpec from this checkout's root and keep specifications and change records under `openspec/`.

Run the setup and verification commands from this checkout's root. [Getting started](docs/README.md)
