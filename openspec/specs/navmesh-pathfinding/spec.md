# navmesh-pathfinding Specification

## Purpose

Defines clearance-aware global pathfinding across compiled multi-surface convex navigation worlds and cross-surface portals, producing continuous obstacle-safe 3D waypoint routes for single-agent queries and crowd simulation locomotion.

## Requirements

### Requirement: Plan clearance-aware shortest-cost corridors across convex polygons and portals
The system SHALL compute globally optimal navigable corridors across convex-polygon surfaces and permitted cross-surface portals given start and goal positions, optional surface hints, an optional agent role, and a non-negative planning radius, weighting traversal by 3D distance, polygon traversal cost, and slope while pruning edges, bottlenecks, and portals that are blocked, unauthorized for the role, or narrower than twice the planning radius.

#### Scenario: Route around an interior obstacle hole instead of cutting through it
- **WHEN** a caller queries a path between two walkable points on opposite sides of an interior obstacle hole with a positive planning radius
- **THEN** the pathfinder returns a found route whose waypoints remain strictly on the walkable surface and maintain continuous boundary clearance of at least the planning radius (within floating-point tolerance) around the obstacle

#### Scenario: Prefer a passable doorway and reject an impassable narrow gap
- **WHEN** two rooms are connected by both a 1.20 m doorway and a 0.55 m narrow service passage and a caller queries a path with `planning_radius_m = 0.35` m
- **THEN** the pathfinder routes through the 1.20 m doorway and rejects the 0.55 m passage, while a query with `planning_radius_m = 0.20` m may use the shorter 0.55 m passage and a query whose only connection is narrower than twice the planning radius returns `found = False`

#### Scenario: Select the lowest-cost permitted multi-surface portal route
- **WHEN** two surfaces are connected by two portals with different 3D path lengths or role restrictions and a caller queries a path with a specific agent role
- **THEN** the pathfinder ignores blocked or unauthorized portals, chooses the lowest total-cost permitted route across surfaces, and reports the ordered traversed `portal_ids`, traversed `bottleneck_ids`, and finite positive `total_cost`

### Requirement: Generate corner-offset continuous 3D waypoint paths without corner cutting
For each contiguous surface segment of a planned corridor, the pathfinder SHALL produce a string-pulled 3D waypoint polyline that offsets reflex boundary corners outward by the requested planning radius, interpolates elevations onto the underlying walkable surface, and verifies continuous segment boundary clearance.

#### Scenario: Preserve continuous wall clearance around a sharp 90-degree island corner
- **WHEN** a caller queries a path bending around a sharp rectangular island corner with `planning_radius_m = 0.35` m
- **THEN** every consecutive waypoint segment on that surface satisfies `segment_clearance >= 0.35` m (within floating-point tolerance) and all waypoints lie on the walkable surface with grounded 3D elevations

#### Scenario: Support zero-radius topological centerline queries
- **WHEN** a caller queries a path with the default `planning_radius_m = 0.0`
- **THEN** the pathfinder returns the tightest obstacle-avoiding topological polyline through the polygon corridor without failing on narrow passable polygons

### Requirement: Handle off-surface endpoints, invalid radii, and unreachable goals cleanly
The pathfinder SHALL reject negative or non-finite planning radii with a validation error and SHALL return an empty unfound result (`found = False`) when start or goal points cannot be located on a valid walkable surface or when no permitted clearance-safe corridor connects them.

#### Scenario: Reject negative or non-finite planning radius
- **WHEN** a caller passes `planning_radius_m = -0.1` or `NaN` to a path query
- **THEN** the path query raises a descriptive validation error

#### Scenario: Return unfound cleanly when no permitted route exists
- **WHEN** a caller queries a path between disconnected surfaces or across a role-restricted portal using an unauthorized role
- **THEN** the path query returns `found = False` with empty waypoints, empty portal and bottleneck lists, and zero cost without raising an exception
