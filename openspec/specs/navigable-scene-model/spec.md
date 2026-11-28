# navigable-scene-model Specification

## Purpose

Defines how callers construct, validate, and query a general 3D multi-surface navigable world—including walkable triangle surfaces, directed or bidirectional crossing portals with traversal permissions, and named semantic activity places—for autonomous crowd simulation.

## Requirements

### Requirement: Construct multi-surface 3D navigable scenes
The system SHALL allow callers to register one or more named 3D walkable surfaces defined by finite right-handed Z-up metre vertex coordinates and triangle index arrays, plus a convenience helper for axis-aligned rectangular surfaces, and compile them into an immutable navigable scene.

#### Scenario: Compile a multi-level scene with surfaces, portal, and places
- **WHEN** a caller registers two distinct walkable surfaces (such as a ground plaza and an elevated stage), adds an allowed ramp portal connecting them, registers named activity places with capacities and optional gaze targets, and builds the scene
- **THEN** the compiled scene exposes all surfaces, portals, and places by identifier and provides deterministic spatial queries backed by the native C++ core

#### Scenario: Reject malformed surface geometry or duplicate identifiers
- **WHEN** a caller supplies non-finite coordinates, out-of-range triangle indices, degenerate zero-area triangles, an empty triangle set, or a duplicate surface, portal, or place identifier
- **THEN** scene construction fails with a descriptive validation error identifying the invalid entity

### Requirement: Model crossing portals with traversal permissions
The system SHALL allow callers to define portals connecting two registered surfaces with an explicit kind, directionality, allowed/blocked state, and optional allowed avatar roles, and SHALL reject portals referencing unknown surfaces.

#### Scenario: Enforce portal availability and role permissions during queries
- **WHEN** a portal is marked blocked or restricted to a specific avatar role
- **THEN** scene portal queries report the portal as unavailable to unauthorized avatars while allowing authorized avatars to traverse permitted directions

#### Scenario: Reject a portal referencing an unregistered surface
- **WHEN** a caller registers a portal whose source or destination surface identifier does not exist when building the scene
- **THEN** scene compilation raises a validation error naming the missing surface identifier

### Requirement: Provide deterministic surface lookup and boundary clearance queries
The compiled scene SHALL support querying which walkable surface and elevation contain or lie closest to a 3D point, querying the distance and outward direction from a 3D point to the nearest walkable boundary edge on its surface, and checking straight-line boundary clearance along a segment.

#### Scenario: Query surface elevation and boundary clearance on an open rectangular floor
- **WHEN** a caller queries an interior point on a compiled `[0, 12] x [0, 10]` m surface at `z = 0.0`
- **THEN** the scene reports the containing surface identifier, finite surface elevation `0.0`, positive boundary clearance equal to the distance to the nearest outer boundary edge within floating-point tolerance, and an inward/outward boundary normal

#### Scenario: Report non-positive clearance for a point outside walkable boundaries
- **WHEN** a caller queries a point lying outside the walkable triangles of its surface
- **THEN** the scene reports that the point is outside the surface and returns non-positive signed clearance
