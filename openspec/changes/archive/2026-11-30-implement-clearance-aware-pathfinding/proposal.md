# Proposal

## Why

With Slice 1's canonical strictly 2.5D convex-polygon `NavScene`, AABB BVHs, and precomputed vertex/edge clearances in place, `NavScene.find_path` and `Simulation` still rely on `StubPathfinder`, which returns straight-line segments that cut directly through interior holes and walls and traverses cross-surface portals via unweighted hop-count BFS. Implementing Stage 1 Slice 2—clearance-aware multi-polygon A* with corner-offset Simple Stupid Funnel pathfinding and simulation waypoint following, together with two numerical robustness fixes surfaced by live Bandstand (`0022-bandstand-rehearsal-square`) testing—enables continuously clearance-safe single-agent navigation around complex obstacles, narrow doorways, and multi-level scenes without space-time grid explosion or post-hoc spline corner cutting.

## What Changes

- Replace `StubPathfinder` as the default `NavWorld` pathfinder with a dependency-free C++20 `NavMeshPathfinder` combining: (1) unified multi-surface clearance-aware A* over the convex-polygon manifold graph and allowed cross-surface `Portal`s (pruning internal edges, `Bottleneck`s, and `Portal`s narrower than `2 * planning_radius_m` or disallowed for the agent's `role`, and weighting edges by 3D distance, `traversal_cost`, and slope penalty); and (2) corner-offset Simple Stupid Funnel string-pulling per surface segment that offsets reflex boundary corners outward by `planning_radius_m` and verifies continuous boundary clearance (`segment_clearance >= planning_radius_m - eps` when topologically feasible).
- Extend `NavScene.find_path(...)` and `PathQuery` with optional `planning_radius_m: float = 0.0` (supporting both exact topological centerline queries and agent-radius-aware clearance-offset routing), `total_cost: float`, and `bottleneck_ids: tuple[str, ...]`, keeping existing call sites backward-compatible.
- Upgrade `Simulation` waypoint following so moving avatars query and cache clearance-aware multi-waypoint paths (using `spec.profile.planning_radius_m` and `spec.profile.role`), advance smoothly across intermediate funnel waypoints and multi-surface portals (`off_mesh_link` and `on_mesh_seam`), and automatically replan when targets change or an avatar diverges from its corridor—while preserving `steering="stub"` and explicit `NotImplementedError` for unimplemented `"powerlaw"`/`"orca"` kernels.
- Harden Slice 1 geometry validation and offline prep against two real-scene numerical edge cases found on `0022-bandstand-rehearsal-square`: (1) scale `NavMesh::add_convex_surface` near-collinear convexity tolerance against `1e-9` m JSON v1 coordinate rounding on short T-junction split edges so large baked scenes round-trip cleanly through `NavScene.save` / `NavScene.load`; (2) filter ultra-thin degenerate `earcut` needle slivers in `bake_from_polygons`; and (3) add an optional `min_width_m: float = 0.0` lower bound to `detect_bottlenecks` so callers can exclude sub-threshold raw mesh curb cracks.
- Add C++20 CTest and Python unit/integration tests covering interior-hole detours (island bend), narrow-doorway selection vs. impassable gap rejection (`1.20 m` vs. `0.55 m`), multi-level portal cost selection and role gating, continuous waypoint clearance preservation, `Simulation` obstacle-safe walking, and Bandstand-scale JSON round-trip / sliver hardening.

## Capabilities

### New Capabilities

- `navmesh-pathfinding`: Clearance-aware global pathfinding over compiled 2.5D convex-polygon `NavScene` surfaces and cross-surface `Portal`s using C++20 weighted A* and corner-offset Simple Stupid Funnel path generation with continuous boundary-clearance verification.

### Modified Capabilities

- `autonomous-crowd-simulation`: Upgrades `Simulation` locomotion command dispatch from straight-line target steering to cached clearance-aware multi-waypoint path following and replanning across obstacles and multi-surface portals while retaining explicit steering-backend selection.
- `navigable-scene-model`: Extends `NavScene.find_path` / `PathQuery` with clearance-aware routing (`planning_radius_m`, `total_cost`, `bottleneck_ids`) and hardens canonical convexity validation against `1e-9` m JSON v1 rounding on short collinear split edges.
- `scene-preparation`: Hardens `bake_from_polygons` against ultra-thin degenerate `earcut` slivers and adds an optional `min_width_m` lower-bound filter to `detect_bottlenecks`.

## Impact

- **C++20 core & bindings (`cpp/include/gen_crowds/nav/pathfinder.hpp`, `cpp/src/nav/{pathfinder,nav_mesh,prep}.cpp`, `cpp/bindings/module.cpp`):** Adds `NavMeshPathfinder` (multi-surface A* + corner-offset Simple Stupid Funnel + continuous clearance check), extends `PathResult` and `NavWorld::find_path`, refines collinearity rounding tolerance in `NavMesh::add_convex_surface`, filters needle slivers in `bake_from_polygons`, and adds `min_width_m` to `detect_bottlenecks`.
- **Python package (`src/gen_crowds/scene/models.py`, `src/gen_crowds/prep/bakers.py`, `src/gen_crowds/sim/simulation.py`, `src/gen_crowds/_core.pyi`):** Exposes updated `PathQuery` / `NavScene.find_path(..., planning_radius_m=0.0)`, `detect_bottlenecks(..., min_width_m=0.0)`, and per-avatar cached path tracking inside `Simulation`.
- **Dependencies:** Zero new third-party dependencies; all pathfinding and funnel algorithms are implemented natively in Apache-2.0 C++20.
- **Downstream systems:** `datagen-aigc-render` runtime code is unchanged; the standalone `meta_web/demo/gen-crowds-navscene` visualizer automatically benefits from `NavScene.find_path` once the updated `gen_crowds` core is rebuilt.
