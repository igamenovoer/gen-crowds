# Canonical NavScene Standard and Scene Preparation

Gen Crowds separates **offline scene preparation** (`gen_crowds.prep`) from **strict canonical navigation worlds** (`gen_crowds.scene`). External 3D scenes—whether exported multi-patch triangle meshes or 2D walkable footprints with interior obstacle holes—are prepared offline into Gen Crowds's canonical `NavScene` standard, serialized to portable `.navscene.json` artifacts, and compiled into BVH-indexed C++20 navigation meshes at runtime.

## Canonical `NavScene` Data Model

Every `NavScene` uses right-handed Z-up metre coordinates (`units: "meters"`, `frame: "right-handed-z-up"`) and consists of four explicit collections:

- **`ConvexNavSurface` (`nav_scene.surfaces`):** A named, manifold, strictly 2.5D non-overlapping walkable surface partitioned into CCW convex `ConvexPolygon` faces (3..N vertices, `area_tag`, positive `traversal_cost`, derived 3D `plane_normal` and `slope_deg`). Concave polygons, non-manifold edges (> 2 incident polygons), and XY-overlapping polygons inside a single surface are rejected at compile time so flat-array 2D AABB BVHs (`Bvh2D`) over polygons and boundary edges remain exact without Z-band clearance heuristics. Every vertex and shared internal edge midpoint carries a precomputed exact boundary clearance.
- **`Portal` (`nav_scene.portals`):** A cross-surface traversal connector strictly linking two distinct `ConvexNavSurface` instances (`from_surface_id != to_surface_id`), with explicit `kind` (`"ramp"`, `"stairs"`, `"bridge"`, `"flat-link"`), `geometry_mode` (`"off_mesh_link"` for synthetic bridges without underlying polygons vs. `"on_mesh_seam"` for mesh-backed surface transitions), `from_point_xyz`, `to_point_xyz`, `width_m`, `bidirectional`, `allowed`, `allowed_roles`, `lane_capacity`, and optional `staging_points_xyz`. `WorldStepper` applies synthetic elevation and corridor-clearance interpolation only to `"off_mesh_link"` portals.
- **`Bottleneck` (`nav_scene.bottlenecks`):** A same-surface walkable constriction on a single `ConvexNavSurface`, defined by `surface_id`, wall-to-wall `cross_section_xyz`, measured `width_m`, `lane_capacity`, approach `staging_points_xyz`, and traversal permissions (`allowed`, `allowed_roles`). Elevation and wall clearance remain governed by the underlying `ConvexNavSurface` BVH.
- **`Place` (`nav_scene.places`):** A named semantic activity goal or waiting region carrying `position_xyz`, `radius_m`, `surface_id`, `capacity`, optional off-mesh-capable `gaze_target_xyz`, and crowd/animation affordances (`queue_anchor_xyz`, `queue_direction_xy`, `dwell_range_s`, `action_tags`). `NavSceneBuilder.build()` requires `position_xyz` and any `queue_anchor_xyz` to lie on a registered `ConvexNavSurface` (snapping Z to surface elevation), while leaving `gaze_target_xyz` unrestricted in finite 3D space and keeping `NavScene` independent of avatar body radius.

## Offline Preparation (`gen_crowds.prep`)

Use `gen_crowds.prep` to bake raw external geometry into validated canonical surfaces and bottleneck candidates with structured `PrepReport` diagnostics:

- **`bake_from_triangles(surface_id, vertices_xyz, triangles, config=PrepConfig())`:** Runs 3D spatial vertex welding (`weld_eps_m`), degenerate/duplicate/slope filtering, deterministic T-junction edge splitting (`fix_t_junctions=True`, `t_junction_eps_m=1e-4`), non-manifold cleanup, automatic 2.5D vertical-layer partitioning for vertically stacked overlapping floors, and Hertel-Mehlhorn greedy coplanar convex merging. Returns a `PreparedSurfaceBatch` (`surfaces`, `report`, optional `bottlenecks`).
- **`bake_from_polygons(surface_id, exterior_xy, holes_xy=(), elevation_z=0.0, config=PrepConfig())`:** Simplifies near-duplicate vertices, validates simple non-intersecting exterior and hole rings, triangulates via vendored single-header `mapbox/earcut.hpp` (ISC), and runs Hertel-Mehlhorn convex merging.
- **`detect_bottlenecks(target, max_width_m=1.60, min_width_m=0.0, planning_radius_m=0.35)`:** Identifies narrow wall-to-wall constrictions between `min_width_m` and `max_width_m` on a `NavScene`, `PreparedNavSurface`, or `ConvexNavSurface`, refines diagonal tunnel edges to orthogonal wall-to-wall cross-sections, clusters adjacent constricted edges, computes `lane_capacity` (`0` when impassable `< 2 * planning_radius_m`), and derives walkable approach `staging_points_xyz`.

## Clearance-Aware Global Pathfinding (`NavScene.find_path`)

`NavScene.find_path(start_xyz, start_surface="", goal_xyz=..., goal_surface="", *, role="", planning_radius_m=0.0)` runs C++20 unified multi-surface A* across convex polygons and permitted `Portal`s followed by corner-offset Simple Stupid Funnel path smoothing and continuous `segment_clearance` verification. Passing `planning_radius_m > 0` prunes doorways, gaps, and portals narrower than `2 * planning_radius_m`, offsets reflex obstacle corners outward to prevent corner cutting, inserts 3D slope breakpoints along ramps, and returns a `PathQuery` (`found`, grounded 3D `waypoints_xyz`, traversed `portal_ids`, traversed `bottleneck_ids`, and `total_cost`).

## Portable JSON Schema v1 and SHA-256 Fingerprinting

`NavScene.save(path)` writes pretty-printed UTF-8 JSON (`schema_version: 1`) containing minimal canonical inputs only (`surfaces`, `portals`, `bottlenecks`, `places`, and `fingerprint`). `NavScene.load(path, verify_fingerprint=True)` verifies the canonical SHA-256 fingerprint (computed over sorted-key compact UTF-8 JSON with floats normalized to `1e-9` m and `-0.0` mapped to `0.0`), then recompiles BVHs, manifold adjacency, normals, and edge/vertex clearances deterministically through `NavSceneBuilder`. Pass `verify_fingerprint=False` only when loading a manually edited scene file to re-save it with a refreshed fingerprint.

## Example: Bake, Detect Doorways, Save, and Reload

```python
from pathlib import Path
import tempfile
import gen_crowds as gc

two_room = [
    (0.0, 0.0), (5.0, 0.0), (5.0, 2.4), (6.0, 2.4), (6.0, 0.0), (11.0, 0.0),
    (11.0, 6.0), (6.0, 6.0), (6.0, 3.6), (5.0, 3.6), (5.0, 6.0), (0.0, 6.0),
]

batch = gc.prep.bake_from_polygons(
    "hall",
    two_room,
    elevation_z=0.0,
    detect_bottlenecks_max_width_m=1.60,
    bottleneck_planning_radius_m=0.35,
)

builder = gc.NavSceneBuilder()
batch.add_to_builder(builder)
builder.add_place(
    "west_kiosk",
    (2.5, 3.0, 0.0),
    radius_m=0.6,
    capacity=2,
    gaze_target_xyz=(0.0, 3.0, 1.5),
    queue_anchor_xyz=(3.5, 3.0, 0.0),
    queue_direction_xy=(1.0, 0.0),
    dwell_range_s=(2.0, 5.0),
    action_tags=("observe_kiosk",),
)
nav_scene = builder.build()

with tempfile.TemporaryDirectory() as tmp:
    artifact = nav_scene.save(Path(tmp) / "hall.navscene.json")
    reloaded = gc.NavScene.load(artifact)
    assert reloaded.fingerprint == nav_scene.fingerprint
    assert len(reloaded.bottlenecks) == 1
    assert reloaded.locate_surface((5.5, 3.0, 0.0)).on_surface
    route = reloaded.find_path((2.5, 3.0, 0.0), "hall", (8.5, 3.0, 0.0), "hall", planning_radius_m=0.35)
    assert route.found and len(route.bottleneck_ids) == 1
    print(reloaded.fingerprint, batch.report.output_polygons, reloaded.get_bottleneck("bottleneck_0").width_m, round(route.total_cost, 2))
```
