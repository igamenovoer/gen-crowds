# Design

## Context

`gen-crowds` currently implements the archived Stage 1 stub (`add-stage1-simulator-scaffold`), where `NavMesh` stores raw unindexed triangles and scans them linearly in `O(T)` for surface lookup and boundary clearance. Real external scenes (such as Bandstand's `25,684` exported walkable triangles across `27` unwelded patches) show why the simulation core must not consume raw external render meshes directly. See `proposal.md` for motivation and `specs/` for the modified `navigable-scene-model` and new `scene-preparation` requirements.

## Goals / Non-Goals

**Goals:**
- Establish Option 1's strict boundary with explicit navigation domain types: `gen_crowds.scene` (`NavScene` / `NavSceneBuilder` / `ConvexNavSurface` / `SurfaceQuery.polygon_index`) accepts only validated canonical convex-polygon surfaces, manifold shared-edge adjacency, portals/bottlenecks, and semantic places; `gen_crowds.prep` owns offline conversion of external raw triangle meshes and 2D polygons with holes into that canonical standard.
- Accelerate `locate_surface`, `query_clearance`, and `segment_clearance` in C++20 using flat-array AABB BVHs over both convex polygons and boundary edges, and precompute internal shared-edge and vertex boundary clearances to prepare directly for Slice 2's clearance-aware A* + Funnel pathfinder.
- Provide deterministic, self-contained canonical scene serialization (`NavScene.save` / `NavScene.load`, schema version 1 JSON + SHA-256 fingerprint) so prepared scenes (including external benchmark scenes like Bandstand) can be baked once and reused instantaneously.
- Keep `numpy>=2.0` as the sole Python runtime dependency and keep C++ third-party usage strictly Apache-2.0-compatible, offline-buildable, and proportional to reuse (vendoring only the single-header ISC `mapbox/earcut.hpp` under `cpp/third_party/mapbox/`).

**Non-Goals:**
- Implementing multi-polygon A* + corner-offset Simple Stupid Funnel pathfinding (Slice 2), PowerLaw/ORCA steering and hard projection (Slice 3), or active `PortalArbiter` yielding (Slice 4).
- Raw 3D triangle-soup voxelization (e.g., Recast-style baking from non-walkable architectural meshes); `gen_crowds.prep` converts walkable triangle meshes and 2D polygons with holes in this change.
- Modifying `datagen-aigc-render` runtime code or adding DSGen-specific imports inside `gen-crowds`.

## Decisions

### 1. Strict Option 1 boundary & explicit canonical vocabulary: `gen_crowds.scene` vs. `gen_crowds.prep`
- **Decision:** Use explicit, unified navigation-domain types (`NavScene`, `NavSceneBuilder`, `ConvexNavSurface`, `ConvexPolygon`, and `SurfaceQuery.polygon_index`, replacing the pre-release stub names `Scene`, `SceneBuilder`, `SurfaceMesh`, and `triangle_index`) and keep canonical construction strict: polygons inside each `ConvexNavSurface` must be finite, non-degenerate, strictly convex in XY (CCW-normalized internally), manifold (every undirected edge shared by at most 2 polygons), and strictly 2.5D non-overlapping in XY (ADR-0001). Put raw-mesh welding, vertical-layer splitting, degenerate/sliver removal, Hertel-Mehlhorn convex merging, 2D polygon-with-holes triangulation, and bottleneck auto-detection in `gen_crowds.prep`.
- **Rationale:** Keeps the C++ simulation core fast, predictable, and free of heuristic repair code, guarantees exact `Bvh2D` containment and boundary clearance per surface without Z-band filtering, distinguishes canonical navigation scenes clearly from external 3D render scenes, eliminates triangle-vs-convex union types, and gives external pipelines a clean, auditable preparation stage with explicit `PrepReport` diagnostics.
- **Ergonomic helpers:** Clean manifold non-overlapping triangle meshes remain valid 3-vertex convex polygons, so `NavSceneBuilder.add_surface(...)` and `NavSceneBuilder.add_box_surface(...)` construct `ConvexNavSurface` instances directly alongside `NavSceneBuilder.add_convex_surface(...)`.
- **Alternatives considered:** Auto-welding and auto-merging inside `NavSceneBuilder.build()` (Option 2; rejected because it hides external geometry defects inside runtime initialization and blurs preparation vs. simulation); allowing 3D vertically overlapping layers inside a single surface via Z-filtered BVH (rejected in ADR-0001 due to Z-band clearance leaks under low ceilings/ramps); keeping generic `Scene`/`SurfaceMesh` names alongside a second `ConvexSurfaceMesh` class (rejected to avoid ambiguous terminology and permanent union types in pre-release v0.1).

### 2. Convex-polygon `NavMesh` representation and manifold adjacency in C++20
- **Decision:** Upgrade `SurfaceData` in `cpp/include/gen_crowds/nav/nav_mesh.hpp` to store:
  - `vertices`: welded `std::vector<math::Vec3>`
  - `polygons`: `std::vector<ConvexPolygon>` where each polygon holds `vertex_indices` (CCW in XY, size >= 3), `neighbors` (parallel edge array: adjacent polygon index or `-1` for boundary edge), `edge_clearances_m` (precomputed minimum distance from each edge to any boundary edge), `bbox_min`/`bbox_max`, `plane_normal`, `slope_deg`, `area_tag`, and `traversal_cost` (`> 0`).
  - `vertex_clearances_m`: precomputed exact distance from every vertex to the nearest boundary edge on the surface.
  - `boundary_edges`: extracted once from every polygon edge with `neighbor == -1`, with guaranteed outward 2D normals.
- **Point-in-convex-polygon & elevation:** Test containment by fan-triangulating `(v[0], v[i], v[i+1])` with `triangle_barycentric_2d`, which handles both containment and exact 3D elevation interpolation consistently for triangles and general convex N-gons.
- **Rationale:** Directly supports Slice 2's portal-edge A* + Simple Stupid Funnel and Slice 3's fast local wall-segment queries with zero redundant conversions.

### 3. Flat-array AABB BVH (`cpp/include/gen_crowds/nav/bvh.hpp`)
- **Decision:** Implement a compact, header-only C++20 2D/3D AABB BVH (`Bvh2D`) using median split along the longest XY axis (`leaf_size = 4`) stored in a contiguous `std::vector<Node>`. Build two BVHs per surface at compile time: one over convex polygons and one over boundary edges.
  - `locate_surface`: traverses the polygon BVH pruning branches whose XY AABB is farther than current best horizontal distance (or misses the query point when searching for containment).
  - `query_clearance` & `segment_clearance`: branch-and-bound nearest-edge search on the boundary-edge BVH sorted by child AABB distance squared, pruning subtrees with `aabb_dist_sq >= best_dist_sq`.
- **Rationale:** Cuts `O(P)` and `O(E)` linear scans to `O(log P)` and `O(log E)` in ~150 lines of clean dependency-free C++20, making queries on large prepared scenes sub-50 µs.
- **Alternatives considered:** Uniform 2D grid index (rejected because scenes with large empty plazas and dense architectural corners cause uneven cell occupancy; BVH adapts naturally to varying polygon sizes).

### 4. Offline C++20 baking kernels (`cpp/include/gen_crowds/nav/prep.hpp`)
- **Decision:** Implement two core geometry bakers in C++20 (exposed to Python via `gen_crowds._core` and wrapped by `gen_crowds.prep`):
  1. **`bake_from_triangles(vertices, triangles, config)` -> `PreparedSurfaceBatch` (`surfaces: tuple[PreparedNavSurface, ...]`, `report: PrepReport`):**
     - **3D spatial vertex welding:** Quantize coordinates onto a 3D cell grid of size `weld_eps_m` (default `1e-4` m) with neighbor-bucket lookup to weld vertices within Euclidean 3D distance `<= weld_eps_m`, guaranteeing vertically stacked levels never weld together.
     - **Degenerate/sliver, duplicate, & slope filtering:** Drop triangles with duplicate welded indices, 2D XY area `<= min_triangle_area_m2` (default `1e-6`), duplicate unordered vertex-index sets, or slope exceeding `max_slope_deg` (optional filter, default `60.0` deg), recording exact drop counts (`dropped_degenerate_triangles`, `duplicate_triangles_dropped`) in `PrepReport`. Normalize remaining triangles to CCW winding in XY.
     - **Deterministic T-junction edge splitting:** When `PrepConfig.fix_t_junctions` is enabled (default `True`, tolerance `t_junction_eps_m = 1e-4` m), detect welded vertices lying strictly on the interior of another triangle's open 3D edge within `t_junction_eps_m` and split that triangle along the inserted vertex (ordered by edge parameter `t`) before manifold checks and convex merging, recording exact `t_junction_splits` in `PrepReport`.
     - **2.5D vertical-layer partitioning:** Extract edge-connected components and partition any XY-overlapping components (such as stacked floors at `z = 0.0` m and `z = 3.0` m) into separate non-overlapping 2.5D layers so every output `PreparedNavSurface` obeys ADR-0001 (non-overlapping single-layer meshes such as Bandstand yield a single surface).
     - **Hertel-Mehlhorn greedy convex merging:** Repeatedly inspect shared internal edges between adjacent polygons within each layer; merge two polygons when (a) their plane normals satisfy `dot(n1, n2) >= cos(max_merge_angle_deg)` (default `2.0` deg), (b) the merged vertex count stays `<= max_polygon_vertices` (default `12`), (c) no non-manifold edge conflict arises, and (d) all interior angles of the merged polygon in XY are strictly convex (`cross_z >= 0` with `<= 180 - eps` and no collinear zero-length duplicate vertices). Prefer merging along longest shared edges first to produce well-shaped convex polygons.
  2. **`bake_from_polygons(exterior_xy, holes_xy, z, config)`:**
     - Simplify duplicate/collinear consecutive ring vertices within `1e-7 m`, validate non-zero signed area and ring non-self-intersection (plus hole containment/non-overlap checks), and auto-orient rings (CCW exterior, CW holes), raising a clear `ValueError` on malformed rings.
     - Triangulate the exterior ring plus all interior holes using vendored **`mapbox/earcut.hpp`** (**ISC**, stored under `cpp/third_party/mapbox/earcut.hpp` with its upstream `LICENSE`), which handles hole-bridging, Z-order hashing, and degenerate recovery reliably with zero transitive dependencies.
     - Pass the resulting triangles through the same Hertel-Mehlhorn convex merger to emit minimal canonical convex polygons.
- **Rationale:** Follows `gen-crowds`'s three-rule dependency policy (`AGENTS.md`): vendor a compact Apache-2.0-compatible library when we use 100% of its purpose (`mapbox/earcut.hpp`, ISC), implement compact hot-path and tightly coupled geometry kernels natively in C++20 (flat BVH, 3D welding, Hertel-Mehlhorn merging, bottleneck detection), and avoid license-incompatible GPL/LGPL libraries (such as CGAL algorithm packages, GEOS/Shapely, or Shewchuk's Triangle) while keeping cross-platform offline builds self-contained across all five Pixi platforms.

### 5. Explicit `Portal` vs. `Bottleneck` entities and semantic `Place` affordances (ADR-0002)
- **Decision:**
  - Keep **`Portal`** strictly for cross-surface transitions (`from_surface_id != to_surface_id`), adding `geometry_mode: Literal["off_mesh_link", "on_mesh_seam"] = "off_mesh_link"`, `lane_capacity: int = 1`, and `staging_points_xyz: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None`. Reject `from_surface_id == to_surface_id` in `NavSceneBuilder.add_portal` and C++ `NavMesh::add_portal`. Update `WorldStepper` so only `"off_mesh_link"` portals trigger synthetic Z/corridor-clearance interpolation; `"on_mesh_seam"` portals use the true surface BVH.
  - Introduce **`Bottleneck`** as an explicit first-class entity (`bottleneck_id`, `surface_id`, `kind = "doorway"`, `cross_section_xyz: tuple[Vec3, Vec3]`, `width_m`, `lane_capacity`, `staging_points_xyz: tuple[Vec3, Vec3] | None`, `allowed`, `allowed_roles`) stored under `NavScene.bottlenecks` and `NavMesh::bottlenecks()`.
  - Add `detect_bottlenecks(surface, max_width_m, planning_radius_m)` in `gen_crowds.prep`: inspects internal shared polygon edges whose endpoints both lie on distinct boundary walls (or have low vertex clearance) and whose length is `<= max_width_m`, clusters adjacent constricted edges into one `Bottleneck`, computes `lane_capacity = max(1, floor(width / (2 * planning_radius_m)))` (or `0` when impassable `< 2 * planning_radius_m`), and derives symmetric `staging_points_xyz` perpendicular to `cross_section_xyz`.
  - Extend `Place` with optional `queue_anchor_xyz`, `queue_direction_xy`, `dwell_range_s`, and `action_tags: tuple[str, ...] = ()`. Require both `position_xyz` and `queue_anchor_xyz` (when provided) to lie on a registered `ConvexNavSurface` in `NavSceneBuilder.build()` (snapping Z to `located.elevation_z` and matching explicit `surface_id` if set; raising `ValueError` if off-mesh), while allowing `gaze_target_xyz` anywhere in finite 3D space and keeping `NavScene` avatar-radius-agnostic (no hardcoded clearance threshold on `Place`).
- **Rationale:** Eliminates overloaded fields and `from_surface == to_surface` ambiguity, ensures `WorldStepper` never applies synthetic bridge interpolation to an on-mesh doorway, and gives Slice 4's `PortalArbiter` and Stage 2's Motion-Act Compiler explicit, clean topological and semantic labels.

### 6. Portable canonical JSON serialization (schema version 1, ADR-0003)
- **Decision:** Implement `NavScene.save(path)` and `NavScene.load(path, verify_fingerprint=True)` (plus `NavScene.fingerprint` SHA-256 property) in `src/gen_crowds/scene/io.py` writing pretty-printed JSON containing minimal canonical inputs only (`schema_version: 1`, `units: "meters"`, `frame: "right-handed-z-up"`, `surfaces`, `portals`, `bottlenecks`, `places`, `fingerprint`) and recomputing BVHs, manifold adjacency, normals, and edge/vertex clearances deterministically via `NavSceneBuilder` on load. Compute `fingerprint` as SHA-256 over sorted-key compact UTF-8 JSON of the canonical payload (excluding `fingerprint`) with floats normalized (`-0.0 -> 0.0`, rounded to `1e-9` m); fail fast on fingerprint mismatch when `verify_fingerprint=True` (default) while permitting `verify_fingerprint=False` for hand-edited files.
- **Rationale:** Convex-merged scenes contain hundreds rather than tens of thousands of polygons, keeping files compact (tens to low hundreds of KB), human-inspectable, diffable, immune to stale derived caches, cross-platform deterministic in SHA-256, and completely safe (no pickle).

### 7. Module layout
```text
cpp/
  third_party/mapbox/
    earcut.hpp        # Vendored mapbox/earcut.hpp (ISC) for 2D polygon-with-holes triangulation
    LICENSE           # Upstream ISC license notice
  include/gen_crowds/nav/
    bvh.hpp           # Flat-array AABB BVH for polygons and boundary edges
    nav_mesh.hpp      # Upgraded convex-polygon SurfaceData + manifold adjacency + clearances
    clearance.hpp     # BVH-accelerated locate_surface, query_clearance, segment_clearance
    prep.hpp          # Welding, Hertel-Mehlhorn convex merge, 2D polygon-with-holes baker
  src/nav/
    nav_mesh.cpp, clearance.cpp, pathfinder.cpp, prep.cpp
  bindings/module.cpp # Exposes add_convex_surface, clearance metadata, prep bakers
src/gen_crowds/
  scene/{__init__.py, models.py, builder.py, io.py}
  prep/{__init__.py, models.py, bakers.py}
tests/
  cpp/test_nav_and_sim.cpp           # Extended for BVH, convex polys, welding, Hertel-Mehlhorn, holes
  unit/test_scene_builder.py         # Extended for convex surfaces, bottlenecks, affordances, save/load
  unit/test_prep_bakers.py           # Triangle mesh compression, island hole, doorway bottleneck detection
  integration/test_canonical_navscene.py  # Prepared multi-level + island + doorway fixtures with Simulation
```

## Risks / Trade-offs

- **Non-manifold raw external meshes (an edge shared by 3+ triangles in an exported mesh)** → `bake_from_triangles` detects edges with `> 2` incident faces, records a warning in `PrepReport`, and splits/keeps only the best-aligned walkable manifold pair (or drops sliver fin triangles) so the output always satisfies the canonical manifold invariant.
- **Malformed or self-intersecting 2D input rings** → `mapbox/earcut.hpp` is permissive by design and will attempt best-effort triangulation on self-intersecting inputs; `bake_from_polygons` therefore simplifies near-duplicate vertices (`1e-7 m`) and runs explicit ring-intersection and signed-area validation *before* calling `earcut`, raising a clear `ValueError` on malformed rings instead of silently accepting broken geometry.
- **Convex-polygon merge tolerance on gently curved ramps** → Default `max_merge_angle_deg = 2.0` merges flat plaza triangles aggressively while preserving ramp/slope geometry fidelity; callers can tune `PrepConfig.max_merge_angle_deg` per surface.
- **Keeping `Simulation` stub compatible during upgrade** → `NavMesh` keeps triangle-indexed `add_surface` working (wrapping each triangle as a 3-vertex convex polygon) and preserves all existing `locate_surface` / `query_clearance` / `segment_clearance` signatures so existing `Simulation` unit and integration tests continue passing unchanged.
