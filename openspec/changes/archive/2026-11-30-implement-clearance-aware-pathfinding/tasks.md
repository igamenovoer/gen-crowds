# Tasks

## 1. Bandstand Numerical Hardening in NavMesh and Scene Prep

- [x] 1.1 Update `NavMesh::add_convex_surface` in `cpp/src/nav/nav_mesh.cpp` to apply the sub-micrometre collinearity rounding tolerance (`std::max(1e-8 * len1 * len2, 1e-7 * std::max(len1, len2))`) on short split edges while still rejecting genuine concave notches, and verify with a C++ unit test in `tests/cpp/test_nav_and_sim.cpp` covering a short collinear T-junction split edge perturbed by `1e-9` m alongside a real concave rejection test.
- [x] 1.2 Filter ultra-thin degenerate `earcut` needle slivers (`area <= min_triangle_area_m2` or minimum altitude `<= 1e-6` m) in `bake_from_polygons` (`cpp/src/nav/prep.cpp`), add `min_width_m` (default `0.0`, validated `0.0 <= min_width_m <= max_width_m`) to `detect_bottlenecks` in `cpp/include/gen_crowds/nav/prep.hpp`, `cpp/src/nav/prep.cpp`, `cpp/bindings/module.cpp`, `src/gen_crowds/_core.pyi`, and `src/gen_crowds/prep/bakers.py`, and verify with CTest and `tests/unit/test_prep_bakers.py` (covering dense multi-hole needle sliver cleanup, `min_width_m` crevice filtering, and `NavScene.save`/`load` round-trip).

## 2. C++20 Clearance-Aware Multi-Surface A* and Corner-Offset Funnel

- [x] 2.1 Extend `PathResult` (`found`, `waypoints`, `portal_ids`, `bottleneck_ids`, `total_cost`) and `Pathfinder::find_path` (adding `double planning_radius_m = 0.0` with finite non-negative validation) in `cpp/include/gen_crowds/nav/pathfinder.hpp`, and implement `NavMeshPathfinder` unified multi-surface A* in `cpp/src/nav/pathfinder.cpp` with shared-edge aperture pruning, `Bottleneck` passability and tagging, permitted `Portal` transitions, 3D distance + `traversal_cost` + slope weighting, and deterministic tie-breaking; verify with CTest cases in `tests/cpp/test_nav_and_sim.cpp` covering interior holes, `1.20 m` vs. `0.55 m` doorways, unreachable/role-blocked portals, and lowest-cost multi-portal selection.
- [x] 2.2 Implement per-surface clearance-inset Simple Stupid Funnel string-pulling, bounded reflex-corner bevel refinement (`segment_clearance >= target_r - 1e-3`), exact 3D elevation grounding, and ramp slope breakpoints inside `cpp/src/nav/pathfinder.cpp`, and verify with CTest assertions in `tests/cpp/test_nav_and_sim.cpp` confirming `segment_clearance >= 0.35 m` around sharp 90-degree island corners, valid `planning_radius_m = 0.0` topological queries, and grounded 3D ramp waypoints.
- [x] 2.3 Wire `NavMeshPathfinder` as the default pathfinder in `NavWorld::find_path` (retaining `find_stub_path` as a forwarding alias) in `cpp/bindings/module.cpp`, update `src/gen_crowds/_core.pyi` and `src/gen_crowds/scene/models.py` (`PathQuery.total_cost`, `PathQuery.bottleneck_ids`, `NavScene.find_path(..., planning_radius_m=0.0)`), add Python unit tests in `tests/unit/test_pathfinding.py`, and document the pathfinding API in `docs/canonical-navscene.md` while verifying the documented code snippet runs cleanly.

## 3. Simulation Multi-Waypoint Path Following

- [x] 3.1 Replace direct single-target steering in `Simulation` (`src/gen_crowds/sim/simulation.py`) with a per-avatar cached `_ActiveRoute` planner/follower using `NavScene.find_path(..., role=spec.profile.role, planning_radius_m=spec.profile.planning_radius_m)`, intermediate waypoint progression, explicit `"off_mesh_link"` vs. `"on_mesh_seam"` portal handoff, automatic replanning on goal/surface divergence, and clean `"portal_blocked"` stop handling when unreachable; verify with unit tests in `tests/unit/test_simulation.py` covering deterministic replay, cached path reuse, and portal/role blocking.
- [x] 3.2 Add obstacle- and doorway-navigation integration tests in `tests/integration/test_pathfinding_simulation.py` verifying that `Simulation(..., config=SimConfig(steering="stub"))` guides avatars cleanly around an interior island hole, through a `1.20 m` doorway while avoiding a `0.55 m` gap, and across multi-level portals with grounded 3D elevations and positive wall clearances, and update `docs/stage1-simulator.md` to reflect Slice 2 pathfinding support and remaining Slice 3/4 operating limits.

## 4. Cross-Cutting Build and End-to-End Verification

- [x] 4.1 Run `pixi run --locked rebuild` and `pixi run --locked test` (`test-cpp` and `test-python`) inside `realworks/main/extern/tracked/gen-crowds` and verify all C++ CTest and Python suites pass with zero regressions.
- [x] 4.2 Run a read-only verification check against the real `0022-bandstand-rehearsal-square` scene confirming `bake_from_triangles` -> `NavScene.save` -> `NavScene.load` round-trips cleanly with matching SHA-256 fingerprint and `NavScene.find_path(..., planning_radius_m=0.35)` succeeds cleanly across the plaza in milliseconds.

## Workflow follow-up

- Review and approve the completed implementation before archiving the change with `/openspec-archive-change`.
- Commit and push `gen-crowds`, pin the updated submodule revision in `realworks/main`, and update `metaproj` gitlink once verified.
