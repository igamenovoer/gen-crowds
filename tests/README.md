# Verification

From the repository root, run the fast C++ and Python suites in the locked Pixi environment.

```bash
pixi run --locked test
```

| Directory | Scope |
| --- | --- |
| `cpp/` | Standalone C++20 unit tests built with CMake/Ninja and executed via `ctest` (`pixi run --locked test-cpp`). |
| `unit/` | Isolated Python checks of bindings, mind logic, and simulation invariants. |
| `integration/` | Checks of installed package behavior and workflows spanning Python and C++ components. |
| `instructional/` | Definitions for agent-driven verification. |
| `acceptance/` | End-to-end scenarios run with their documented prerequisites. |
| `manual/` | Verification procedures performed by an operator. |

`pixi run --locked test-python` discovers `unit/` and `integration/`. Use the commands documented by each acceptance, instructional, or manual case when those cases are added.
