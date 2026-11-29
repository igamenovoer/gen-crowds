# Spec Delta

## MODIFIED Requirements

### Requirement: Enforce explicit steering-kernel selection without silent fallback
The simulation configuration SHALL declare an explicit steering backend (`"stub"` implemented in this change; `"powerlaw"` and `"orca"` reserved for subsequent steering implementations) and SHALL advance moving avatars along cached clearance-aware multi-waypoint paths under the native C++20 baseline kinematic stub stepper when `"stub"` is selected while raising `NotImplementedError` for unimplemented backends.

#### Scenario: Baseline stub stepper advances avatars under kinematic speed and yaw bounds
- **WHEN** a simulation runs with `steering="stub"` and an avatar holds a movement decision toward a target point on its surface
- **THEN** the native stepper advances the avatar smoothly along the planned waypoint route toward the target while respecting configured maximum speed, linear acceleration/deceleration limits, and yaw-rate limits, and updates surface elevation and clearance measurements every tick

#### Scenario: Unimplemented steering backend fails explicitly
- **WHEN** a caller configures a simulation with `steering="powerlaw"` or `steering="orca"` before those kernels are implemented
- **THEN** simulation initialization raises `NotImplementedError` naming the requested steering backend rather than silently falling back to `"stub"`

#### Scenario: Avatar navigates around an interior obstacle and through a doorway using cached waypoints
- **WHEN** an avatar in `Simulation` with `steering="stub"` and `planning_radius_m = 0.35` m is assigned a goal behind an interior obstacle hole or across a 1.20 m doorway between two rooms
- **THEN** the simulation plans a clearance-aware multi-waypoint path once per goal (replanning only on goal, surface, or corridor invalidation), advances smoothly through intermediate waypoints to reach the goal, and keeps the avatar on the walkable surface around the obstacle without crossing the hole or walls
