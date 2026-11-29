# navigable-scene-model Specification

## Purpose

Defines how callers construct, validate, and query a general 3D multi-surface navigable world—including walkable triangle surfaces, directed or bidirectional crossing portals with traversal permissions, and named semantic activity places—for autonomous crowd simulation.

## Requirements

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

### Requirement: Model crossing portals with traversal permissions
The system SHALL allow callers to define cross-surface `Portal` connectors linking two distinct registered surfaces (`from_surface_id != to_surface_id`) with explicit `kind`, `geometry_mode` (`"off_mesh_link"` or `"on_mesh_seam"`), centerline endpoints, width, directionality, allowed/blocked state, optional allowed avatar roles, `lane_capacity`, and optional `staging_points_xyz`, and SHALL reject portals referencing unknown or identical surfaces.

#### Scenario: Enforce portal availability and role permissions during queries
- **WHEN** a portal is marked blocked or restricted to a specific avatar role
- **THEN** scene portal queries report the portal as unavailable to unauthorized avatars while allowing authorized avatars to traverse permitted directions

#### Scenario: Reject a portal referencing an unregistered surface
- **WHEN** a caller registers a portal whose source or destination surface identifier does not exist when building the scene
- **THEN** scene compilation raises a validation error naming the missing surface identifier

#### Scenario: Reject a portal connecting identical surfaces
- **WHEN** a caller registers a `Portal` whose `from_surface_id` equals its `to_surface_id`
- **THEN** scene compilation raises a validation error directing callers to register same-surface constrictions as `Bottleneck` instances

#### Scenario: Apply synthetic bridge elevation only to off-mesh portals
- **WHEN** a scene defines an `"off_mesh_link"` portal bridging two disconnected surfaces and an `"on_mesh_seam"` portal marking a mesh-backed transition
- **THEN** the runtime preserves the explicit `geometry_mode` and applies synthetic bridge elevation and corridor clearance interpolation only to `"off_mesh_link"` portals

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

### Requirement: Model same-surface bottlenecks with cross-sections and yielding staging points
The system SHALL allow callers to register explicit `Bottleneck` constrictions on a single registered `ConvexNavSurface`, each specifying its `surface_id`, wall-to-wall `cross_section_xyz`, positive `width_m`, `lane_capacity`, approach `staging_points_xyz`, and traversal permissions (`allowed`, `allowed_roles`), and SHALL reject bottlenecks referencing unknown surfaces or invalid geometry.

#### Scenario: Define a narrow same-surface doorway bottleneck with lane capacity and staging points
- **WHEN** a caller registers a `Bottleneck` on a single `ConvexNavSurface` with a 1.20 m `cross_section_xyz`, `lane_capacity` 1, and approach `staging_points_xyz` on both sides
- **THEN** the compiled `NavScene` stores and exposes the `Bottleneck` under `nav_scene.bottlenecks` while keeping elevation and wall clearance governed by the underlying `ConvexNavSurface` BVH

#### Scenario: Reject a bottleneck referencing an unregistered surface
- **WHEN** a caller registers a `Bottleneck` whose `surface_id` does not exist when building the `NavScene`
- **THEN** scene compilation raises a validation error naming the missing surface identifier

### Requirement: Enrich semantic places with crowd and animation affordances
The system SHALL allow callers to attach optional crowd and animation affordances (`queue_anchor_xyz`, `queue_direction_xy`, `dwell_range_s`, `action_tags`) to each named `Place`, SHALL require `position_xyz` and any `queue_anchor_xyz` to lie on a registered `ConvexNavSurface` while allowing `gaze_target_xyz` anywhere in finite 3D space, and SHALL reject off-mesh standing/queue points or invalid dwell ranges.

#### Scenario: Register a place with queuing, dwell, gaze, and action affordances
- **WHEN** a caller registers a kiosk place with a walkable `position_xyz`, a walkable `queue_anchor_xyz`, a `queue_direction_xy`, a dwell range `(3.0, 7.0)` seconds, an off-mesh `gaze_target_xyz`, and action tags `("queue_service", "observe_kiosk")`
- **THEN** the compiled `NavScene` grounds `position_xyz` and `queue_anchor_xyz` to surface elevation, preserves the off-mesh `gaze_target_xyz` and all affordance fields, and rejects off-mesh `position_xyz` / `queue_anchor_xyz` or negative/inverted dwell ranges with a descriptive validation error

### Requirement: Serialize and load canonical NavScene artifacts
The system SHALL allow saving a canonical `NavScene` to versioned JSON containing minimal canonical inputs (`schema_version`, `units`, `frame`, `surfaces`, `portals`, `bottlenecks`, `places`, canonical SHA-256 `fingerprint`), recomputing BVHs, adjacency, and clearances on `NavScene.load`, and verifying `fingerprint` by default (`verify_fingerprint=True`).

#### Scenario: Round-trip a multi-surface canonical scene through disk
- **WHEN** a caller saves a compiled multi-surface `NavScene` containing `ConvexNavSurface` surfaces, portals, bottlenecks, and places with `save(path)` and reloads it with `NavScene.load(path)`
- **THEN** the reloaded `NavScene` has the exact same cross-platform canonical SHA-256 fingerprint (hashed over sorted-key compact UTF-8 JSON with floats normalized to `1e-9` m and `-0.0` mapped to `0.0`), topology counts, portal permissions, place affordances, and surface/clearance query results (including `polygon_index`) as the original scene

#### Scenario: Reject unsupported schema versions, fingerprint mismatches, or corrupted scene files
- **WHEN** a caller attempts to load a scene file with an unsupported schema version, a mismatched `fingerprint` (under default `verify_fingerprint=True`), or malformed polygon data
- **THEN** loading raises a descriptive validation error without constructing a partial scene, while passing `verify_fingerprint=False` allows loading and re-fingerprinting a valid hand-edited file
