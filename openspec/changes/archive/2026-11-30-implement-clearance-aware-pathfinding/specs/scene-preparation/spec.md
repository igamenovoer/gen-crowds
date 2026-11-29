# Spec Delta

## MODIFIED Requirements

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
