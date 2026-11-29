# scene-preparation Specification

## Purpose

Defines the offline scene-preparation and baking layer (`gen_crowds.prep`) that converts raw external 3D walkable triangle meshes or 2D polygons with interior holes into validated canonical `NavScene` surfaces and bottleneck labels with structured diagnostics, keeping external geometry formats decoupled from the simulation core.

## Requirements

### Requirement: Bake raw walkable 3D triangle meshes into canonical convex surfaces
The preparation layer SHALL convert raw external 3D triangle meshes into validated canonical 2.5D `ConvexNavSurface` outputs via 3D vertex welding, duplicate-face and degenerate filtering, configurable T-junction splitting (`fix_t_junctions=True`), vertical-layer partitioning, and coplanar convex-polygon merging without merging vertically separated levels.

#### Scenario: Compress a densely tessellated multi-patch floor with unwelded seams and T-junctions
- **WHEN** a caller passes a multi-patch flat floor mesh with duplicated seam vertices, a multi-patch T-junction seam, duplicate faces, and hundreds of triangles to `bake_from_triangles`
- **THEN** the baker welds coincident vertices within the configured tolerance, deduplicates identical triangles, splits T-junction edges along the seam, eliminates false interior seam boundaries, merges coplanar adjacent triangles into strictly fewer valid convex polygons, and produces a canonical surface whose boundary clearance matches the true outer boundary

#### Scenario: Keep vertically stacked levels separate during welding and baking
- **WHEN** a raw mesh contains two overlapping floors at `z = 0.0` m and `z = 3.0` m sharing identical XY coordinates
- **THEN** 3D vertex welding keeps the two elevation layers distinct and `bake_from_triangles` splits the vertically overlapping layers into separate validated 2.5D `ConvexNavSurface` outputs with exact per-surface boundary clearances

### Requirement: Bake 2D polygons with interior holes into canonical convex surfaces
The preparation layer SHALL convert a 2D exterior polygon ring with zero or more interior obstacle hole rings at a specified elevation into a validated canonical convex-polygon surface without requiring external Python geometry packages or build-time network downloads, filtering ultra-thin degenerate triangulation slivers cleanly.

#### Scenario: Bake a rectangular floor with an interior island obstacle
- **WHEN** a caller passes a `[0, 12] x [0, 10]` m exterior ring with a `[4, 8] x [3, 7]` m interior hole ring at `z = 0.0` to `bake_from_polygons`
- **THEN** the baker produces a validated canonical convex-polygon surface where points inside the island report negative clearance, points on the surrounding floor report exact distance to the nearest outer or island edge, and zero false internal boundaries appear

#### Scenario: Filter degenerate needle slivers on dense multi-hole polygons
- **WHEN** a caller passes a complex 2D polygon containing many closely spaced interior hole vertices to `bake_from_polygons`
- **THEN** the baker discards ultra-thin degenerate triangulation slivers before merging and emits a validated canonical `ConvexNavSurface` without tripping 180-degree edge-reversal errors

### Requirement: Detect narrow bottleneck candidates during scene preparation
The preparation layer SHALL support detecting narrow walkable constrictions between an optional minimum width (`min_width_m`, defaulting to `0.0`) and a configured maximum width threshold on prepared convex surfaces and emitting candidate same-surface `Bottleneck` definitions with `surface_id`, `cross_section_xyz`, measured `width_m`, `lane_capacity`, and yielding `staging_points_xyz`.

#### Scenario: Detect a 1.20 m doorway bottleneck between two rooms
- **WHEN** a caller prepares a two-room floor connected by a 1.20 m doorway and enables bottleneck detection with a 1.60 m threshold and 0.35 m planning radius
- **THEN** preparation reports a `Bottleneck` candidate centered on the doorway with measured width near 1.20 m, lane capacity 1, and valid approach `staging_points_xyz` on both sides

#### Scenario: Exclude micro-cracks below an explicit minimum width threshold
- **WHEN** a caller invokes `detect_bottlenecks` with `min_width_m = 0.40` m on a surface containing both a 0.15 m mesh crevice and a 1.20 m doorway
- **THEN** preparation omits the 0.15 m crevice and reports only bottlenecks with measured width `>= 0.40` m and `<= max_width_m`

### Requirement: Report preparation diagnostics and reject unrecoverable raw inputs
Every preparation call SHALL return a structured `PrepReport` recording input triangle or ring counts, welded vertex counts, dropped degenerate counts, dropped duplicate-triangle counts, T-junction split counts, output convex polygon counts, boundary edge counts, and warnings, and SHALL raise a descriptive error when raw inputs are malformed or yield no valid walkable surface.

#### Scenario: Report compression metrics on a raw mesh with degenerate slivers
- **WHEN** preparation succeeds on a raw mesh containing degenerate slivers and coplanar flat triangles
- **THEN** `PrepReport` records the exact input triangle count, welded vertex count, dropped degenerate count, output convex polygon count, and boundary edge count

#### Scenario: Reject self-intersecting rings or degenerate-only meshes
- **WHEN** a caller passes a self-intersecting 2D polygon ring or a raw triangle mesh containing only degenerate zero-area triangles
- **THEN** preparation raises a descriptive validation error without returning a partial surface
