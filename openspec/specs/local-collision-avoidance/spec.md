# local-collision-avoidance Specification

## Purpose

Defines best-effort local multi-agent collision avoidance and surface-valid boundary sliding inside the Stage 1 locomotion stepper, enabling smooth anticipatory avoidance across `"powerlaw"` and `"orca"` backends while degrading gracefully when real scene geometry or crowd density cannot guarantee full separation.

## Requirements

### Requirement: Steer avatars with best-effort anticipatory neighbor avoidance
When `steering="powerlaw"` or `steering="orca"` is selected, the locomotion stepper SHALL compute deterministic best-effort avoidance velocities from local same-level neighbors and nearby walkable boundary edges, preferring separation at each avatar's `planning_radius_m` when room exists while keeping movement smooth and deterministic.

#### Scenario: Opposing and crossing avatars avoid each other under powerlaw and orca
- **WHEN** two or more avatars on the same walkable level walk along opposing or crossing paths in open space under `steering="powerlaw"` or `steering="orca"`
- **THEN** the avatars curve smoothly past one another without head-on body penetration, reach their assigned goals, and reproduce bit-for-bit identical trajectories across repeated runs with the same seed

#### Scenario: Vertically separated avatars do not trigger horizontal avoidance
- **WHEN** two avatars share overlapping XY paths on surfaces separated vertically by at least `vertical_tolerance_m` under `steering="powerlaw"` or `steering="orca"`
- **THEN** neither avatar deflects from its route due to the other avatar

### Requirement: Degrade gracefully without hard-projection jitter in cramped geometry
Because real scenes cannot always guarantee room for full body or planning separation, local avoidance SHALL never fail, teleport, or oscillate violently when corridors or crowds are over-constrained; non-portal motion SHALL stay grounded on walkable polygons via smooth boundary sliding (`wall_clearance >= 0.0` m) while preserving `"off_mesh_link"` portal transitions.

#### Scenario: Dense crowd or cramped passage degrades smoothly without crashing or off-mesh ejection
- **WHEN** avatars navigate a narrow corridor or densely packed goal area whose physical width cannot simultaneously accommodate `2 * planning_radius_m` or full pairwise separation
- **THEN** both `"powerlaw"` and `"orca"` continue advancing smoothly with finite velocities, remain grounded on valid walkable surface polygons without hard body-radius snap-back jitter, and allow the trace audit to record any tight clearance or overlap honestly

#### Scenario: Off-mesh portal traversal preserves bridge elevation and corridor clearance
- **WHEN** an avatar traverses an `"off_mesh_link"` portal connecting two disconnected surfaces under `steering="powerlaw"` or `steering="orca"`
- **THEN** boundary sliding does not block entry or exit of the bridge link and the stepper preserves interpolated portal elevation and destination surface handoff

### Requirement: Respect human kinematic limits during local avoidance
Avoidance velocities emitted by `"powerlaw"` and `"orca"` SHALL pass through the non-holonomic human locomotion integrator so resulting trajectories respect each avatar's configured maximum speed, linear acceleration, linear deceleration, and yaw-rate bounds.

#### Scenario: Avoidance maneuvers obey speed, acceleration, and yaw bounds
- **WHEN** multiple avatars perform anticipatory evasion maneuvers in a multi-agent crossing under `steering="powerlaw"` or `steering="orca"`
- **THEN** every avatar's per-tick speed, linear acceleration/deceleration, and heading turn rate remain within configured `AvatarProfile` bounds (within floating-point tolerance)
