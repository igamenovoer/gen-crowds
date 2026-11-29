# Spec Delta

## MODIFIED Requirements

### Requirement: Construct multi-surface 3D navigable scenes
The system SHALL allow callers to register one or more named 3D walkable surfaces defined by finite right-handed Z-up metre vertices and either manifold triangle arrays or strictly convex polygons (3 or more vertices per polygon) with optional area tags and traversal costs, plus an axis-aligned box helper, and compile them into an immutable canonical navigable scene whose convexity check tolerates sub-micrometre rounding on collinear split edges.

#### Scenario: Compile a multi-level scene with surfaces, portal, and places
- **WHEN** a caller registers two distinct walkable surfaces (such as a ground plaza and an elevated stage), adds an allowed ramp portal connecting them, registers named activity places with capacities and optional gaze targets, and builds the scene
- **THEN** the compiled scene exposes all surfaces, portals, and places by identifier and provides deterministic spatial queries backed by the native C++ core

#### Scenario: Compile a canonical convex-polygon surface with area metadata
- **WHEN** a caller registers a walkable surface composed of manifold strictly convex polygons (such as quads and pentagons) with area tags and positive traversal costs
- **THEN** the compiled scene stores the convex polygons with shared-edge neighbor adjacency, extracts all exterior and interior hole boundary segments, and exposes polygon counts and metadata

#### Scenario: Reject malformed surface geometry or duplicate identifiers
- **WHEN** a caller supplies non-finite coordinates, out-of-range triangle indices, degenerate zero-area triangles, an empty triangle set, or a duplicate surface, portal, or place identifier
- **THEN** scene construction fails with a descriptive validation error identifying the invalid entity

#### Scenario: Reject concave, non-manifold, or XY-overlapping polygon geometry
- **WHEN** a caller supplies a concave polygon, an edge shared by more than two polygons, or two polygons whose XY projections overlap with positive area inside a single `ConvexNavSurface`
- **THEN** scene construction fails with a descriptive validation error identifying the invalid polygon or edge

#### Scenario: Accept short collinear split edges perturbed only by canonical JSON rounding
- **WHEN** a canonical convex surface containing a short split edge produced by T-junction stitching is saved to schema-v1 JSON (`1e-9` m float normalization) and reloaded via `NavScene.load`
- **THEN** convexity validation accepts sub-micrometre rounding drift on the collinear vertex while continuing to reject genuine concave polygons

### Requirement: Provide deterministic surface lookup and boundary clearance queries
The compiled scene SHALL provide BVH-accelerated queries for surface containment and elevation, exact distance and outward normal to the nearest walkable boundary edge, straight-line segment boundary clearance, precomputed boundary clearances at surface vertices and shared internal polygon edges, and clearance-aware multi-surface path queries.

#### Scenario: Query surface elevation and boundary clearance on an open rectangular floor
- **WHEN** a caller queries an interior point on a compiled `[0, 12] x [0, 10]` m surface at `z = 0.0`
- **THEN** the scene reports the containing surface identifier, finite surface elevation `0.0`, positive boundary clearance equal to the distance to the nearest outer boundary edge within floating-point tolerance, and an outward boundary normal

#### Scenario: Report non-positive clearance for a point outside walkable boundaries
- **WHEN** a caller queries a point lying outside the walkable polygons of its surface
- **THEN** the scene reports that the point is outside the surface and returns non-positive signed clearance

#### Scenario: Query precomputed internal edge clearance on a constricted corridor
- **WHEN** a caller inspects shared internal polygon edges across a 1.20 m wide corridor on a compiled convex-polygon surface
- **THEN** the scene exposes the precomputed boundary clearance of each shared edge and vertex matching exact boundary-edge distance within floating-point tolerance

#### Scenario: Query a clearance-aware path with optional planning radius
- **WHEN** a caller invokes `NavScene.find_path` with start/goal coordinates, surface identifiers, an optional role, and an optional `planning_radius_m`
- **THEN** the scene returns a `PathQuery` containing `found`, grounded 3D `waypoints_xyz`, traversed `portal_ids`, traversed `bottleneck_ids`, and `total_cost`
