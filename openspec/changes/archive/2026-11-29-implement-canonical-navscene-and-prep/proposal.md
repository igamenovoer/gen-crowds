# Proposal

## Why

The Stage 1 stub currently stores raw unindexed triangles and scans them linearly in `O(T)` per query, which does not scale to realistic 3D scenes with tens of thousands of exported triangles or unwelded patch seams, and it lacks first-class bottleneck/queue/action labels needed for deadlock-free crowd simulation and Stage 2 Motion-Act compilation. Defining `gen-crowds`'s own strict canonical convex-polygon `NavScene` standard alongside a separate `gen_crowds.prep` preparation layer (Option 1) decouples the simulation core from external scene formats, compresses raw meshes into fast convex navigation graphs indexed by C++20 AABB BVHs, and establishes portable, self-contained scene artifacts.

## What Changes

- Upgrade `gen-crowds`'s canonical navigable scene model to explicit, unified navigation types—**`NavScene`**, **`NavSceneBuilder`**, **`ConvexNavSurface`** (3..N-vertex strictly convex `ConvexPolygon` faces with manifold shared-edge adjacency, per-polygon `area_tag`, `traversal_cost`, and slope metadata), and **`SurfaceQuery.polygon_index`** (replacing the pre-release stub names `Scene`, `SceneBuilder`, `SurfaceMesh`, and `triangle_index`)—backed by C++20 AABB BVHs over both polygons and boundary edges and precomputed edge/corner clearance metadata.
- Extend **`Portal`** for explicit cross-surface transitions (`from_surface_id != to_surface_id`) with `geometry_mode` (`"off_mesh_link"` vs. `"on_mesh_seam"`), `lane_capacity`, and optional `staging_points_xyz`, and introduce **`Bottleneck`** as an explicit first-class same-surface constriction entity (`surface_id`, `cross_section_xyz`, `width_m`, `lane_capacity`, `staging_points_xyz`, permissions).
- Extend `Place` with crowd and animation affordances (`queue_anchor_xyz`, `queue_direction_xy`, `dwell_range_s`, `action_tags`) while preserving existing fields (`position_xyz`, `radius_m`, `capacity`, `gaze_target_xyz`).
- Add portable, deterministic `NavScene` serialization (`nav_scene.save(path)` / `NavScene.load(path)`) using a self-contained versioned JSON format with canonical SHA-256 fingerprinting.
- Introduce a dedicated `gen_crowds.prep` offline preparation module using vendored single-header `mapbox/earcut.hpp` (ISC) for 2D polygon-with-holes triangulation and dependency-free C++20 for all other geometry kernels: `bake_from_triangles` (3D spatial vertex welding, degenerate/sliver filtering, and Hertel-Mehlhorn coplanar convex-polygon merging), `bake_from_polygons` (ring validation, `earcut.hpp` triangulation, and convex merging), bottleneck candidate detection, and structured `PrepReport` diagnostics.
- Add C++20 CTest and Python unit/integration tests verifying convex polygon validation, BVH query equivalence and speedup, canonical serialization round-trips, polygon-with-holes island/doorway baking, and large raw-mesh compression.

## Capabilities

### New Capabilities

- `scene-preparation`: Offline preparation and baking (`gen_crowds.prep`) that converts raw external 3D triangle meshes or 2D polygons with interior holes into validated canonical `NavScene` artifacts with structured diagnostics (`PrepReport`), without coupling the core simulator to external scene formats.

### Modified Capabilities

- `navigable-scene-model`: Upgrades the canonical scene contract from raw triangles to validated manifold convex-polygon surfaces backed by C++20 AABB BVHs and precomputed edge/corner clearances, extends portals to cover narrow bottlenecks with lane capacity and yielding staging offsets, enriches places with queue/dwell/action affordances, and adds deterministic canonical save/load serialization.

## Impact

- **C++20 core & bindings (`cpp/include/gen_crowds/nav/`, `cpp/src/nav/`, `cpp/third_party/mapbox/`, `cpp/bindings/module.cpp`):** Adds AABB BVH (`nav/bvh.hpp`), vendors single-header `mapbox/earcut.hpp` (ISC, with upstream license), upgrades `NavMesh` from triangle-only storage to convex polygons with manifold adjacency, edge/corner clearance precomputation, and BVH-accelerated `locate_surface` / `query_clearance` / `segment_clearance`, plus C++20 welding + Hertel-Mehlhorn + polygon-with-holes baking kernels exposed through `gen_crowds._core`.
- **Python package (`src/gen_crowds/scene/`, `src/gen_crowds/prep/`, `src/gen_crowds/__init__.py`):** Renames `Scene`/`SceneBuilder`/`SurfaceMesh` to explicit `NavScene`/`NavSceneBuilder`/`ConvexNavSurface` (with `SurfaceQuery.polygon_index`), extends `Portal` (`geometry_mode`, `lane_capacity`, `staging_points_xyz`), adds first-class `Bottleneck`, extends `Place`, adds `NavScene.save` / `NavScene.load`, and adds the `gen_crowds.prep` subpackage (`bake_from_triangles`, `bake_from_polygons`, `detect_bottlenecks`, `PrepConfig`, `PrepReport`).
- **Existing `Simulation` stub (`src/gen_crowds/sim/`):** Updated to accept `NavScene` cleanly while keeping `add_box_surface`, `add_surface` (for clean manifold triangles converted into 3-vertex `ConvexNavSurface`), and `Simulation` stepping behavior intact.
- **Dependencies:** Vendors `mapbox/earcut.hpp` (ISC, single C++ header under `cpp/third_party/mapbox/` with zero transitive dependencies and no build-time network fetch); `numpy>=2.0` remains the sole Python runtime dependency.
- **DSGen (`datagen-aigc-render`):** Unchanged in this proposal; external scenes such as Bandstand remain test/benchmark inputs fed through `gen_crowds.prep`.
