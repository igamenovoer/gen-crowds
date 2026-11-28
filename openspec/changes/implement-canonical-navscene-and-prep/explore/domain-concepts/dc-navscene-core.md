# Navigable Scene Core

Canonical domain language for `gen-crowds`'s compiled navigation world, ensuring explicit navigation-specific terminology distinct from external 3D render scenes or raw triangle soups.

## Language

**NavScene**:
An immutable, compiled 3D navigable world composed of validated `ConvexNavSurface` surfaces, traversal portals, and semantic activity places backed by the C++20 `NavMesh` core.
_Avoid_: `Scene`, raw mesh scene

**NavSceneBuilder**:
The strict builder interface that validates and compiles canonical `ConvexNavSurface` surfaces, portals, and places into a `NavScene`.
_Avoid_: `SceneBuilder`

**ConvexNavSurface**:
A named, manifold, strictly 2.5D (no XY-overlapping polygons) 3D walkable navigation surface partitioned into strictly convex 3..N-vertex polygons (`ConvexPolygon`) with shared-edge adjacency and 2D AABB BVH-indexed boundary edges.
_Avoid_: `SurfaceMesh`, `ConvexSurfaceMesh`, `NavSurface`, raw triangle surface

**ConvexPolygon**:
A single strictly convex, CCW-ordered 3..N-vertex walkable face inside a `ConvexNavSurface` carrying adjacency, slope, `area_tag`, and `traversal_cost` metadata.
_Avoid_: triangle face (when referring to canonical surfaces)

**polygon_index**:
The zero-based index of a `ConvexPolygon` inside a `ConvexNavSurface` returned by `SurfaceQuery` / `SurfaceQueryResult`.
_Avoid_: `triangle_index`

**Portal**:
A cross-surface traversal connector linking two distinct `ConvexNavSurface` instances (`from_surface_id != to_surface_id`) with explicit `geometry_mode` (`"off_mesh_link"` or `"on_mesh_seam"`), permissions, `lane_capacity`, and optional `staging_points_xyz`.
_Avoid_: same-surface portal, bottleneck portal

**Bottleneck**:
A narrow walkable constriction on a single `ConvexNavSurface` defined by its wall-to-wall `cross_section_xyz`, measured `width_m`, `lane_capacity`, approach `staging_points_xyz`, and traversal permissions.
_Avoid_: doorway portal, same-surface portal

## Relationships

- A **NavScene** owns one or more **ConvexNavSurface** instances, zero or more cross-surface **Portal** connectors, zero or more same-surface **Bottleneck** constrictions, and zero or more named places.
- A **ConvexNavSurface** contains one or more manifold **ConvexPolygon** faces whose shared internal edges define walkable connectivity and whose single-incident edges define walkable boundaries.
- A **Portal** always links two distinct **ConvexNavSurface** instances; a **Bottleneck** always belongs to a single **ConvexNavSurface**.
- Raw external meshes or 2D polygons with holes are converted offline by `gen_crowds.prep` into **ConvexNavSurface** and **Bottleneck** artifacts before being compiled by **NavSceneBuilder**.

## Flagged Ambiguities

- Generic `Scene` and `SurfaceMesh` previously blurred the distinction between external 3D render scenes/triangle meshes and `gen-crowds`'s strict canonical convex-polygon navigation representation; always use `NavScene` and `ConvexNavSurface`.
- `SurfaceQuery.triangle_index` previously assumed triangle-only storage; use `polygon_index` uniformly across C++20 and Python.
- Same-surface doorways were previously grouped under `Portal` with `from_surface_id == to_surface_id`; always model cross-surface links as **Portal** and same-surface chokes as **Bottleneck** (ADR-0002).
