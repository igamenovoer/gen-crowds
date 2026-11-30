# Spec Delta

## MODIFIED Requirements

### Requirement: Enforce explicit steering-kernel selection without silent fallback
The simulation configuration SHALL declare an explicit steering backend (`"stub"`, `"powerlaw"`, or `"orca"`), SHALL run the exact requested native C++20 kernel along cached multi-waypoint routes without silent fallback, SHALL reject unsupported backend names explicitly, and SHALL support configurable best-effort tight-corridor route fallback (`allow_tight_corridor_fallback=True` by default) when strict `planning_radius_m` finds no corridor in cramped scenes.

#### Scenario: Baseline stub stepper advances avatars under kinematic speed and yaw bounds
- **WHEN** a simulation runs with `steering="stub"` and an avatar holds a movement decision toward a target point on its surface
- **THEN** the native stepper advances the avatar smoothly along the planned waypoint route toward the target while respecting configured maximum speed, linear acceleration/deceleration limits, and yaw-rate limits, and updates surface elevation and clearance measurements every tick

#### Scenario: Unimplemented steering backend fails explicitly
- **WHEN** a caller configures a simulation with an unimplemented or unknown steering backend outside `"stub"`, `"powerlaw"`, and `"orca"`
- **THEN** configuration validation raises a descriptive `ValueError` naming the unsupported steering backend rather than silently falling back

#### Scenario: Avatar navigates around an interior obstacle and through a doorway using cached waypoints
- **WHEN** an avatar in `Simulation` with `steering="stub"`, `"powerlaw"`, or `"orca"` and `planning_radius_m = 0.35` m is assigned a goal behind an interior obstacle hole or across a 1.20 m doorway between two rooms
- **THEN** the simulation plans a clearance-aware multi-waypoint path once per goal (replanning only on goal, surface, or corridor invalidation), advances smoothly through intermediate waypoints to reach the goal, and keeps the avatar on the walkable surface around the obstacle without crossing the hole or walls

#### Scenario: Best-effort tight-corridor fallback keeps avatars moving in cramped scenes
- **WHEN** an avatar in `Simulation` with `allow_tight_corridor_fallback=True` is assigned a goal reachable only through a passage narrower than `2 * planning_radius_m` while remaining topologically connected and permitted by role
- **THEN** `Simulation` prefers strict `planning_radius_m` whenever a wider path exists, falls back to a relaxed clearance radius (`body_radius_m`, then `0.0`) only when strict planning fails, records a degraded-route warning in `Stage1Audit`, and allows strict failure (`"portal_blocked"`) when `allow_tight_corridor_fallback=False`
