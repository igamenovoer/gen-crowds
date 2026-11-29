# autonomous-crowd-simulation Specification

## Purpose

Defines the library-first Stage 1 autonomous crowd simulation interface, including avatar profiles and goals, observation snapshots, pluggable stateful decision minds, decoupled tactical and locomotion clocks, deterministic execution, and explicit steering-backend selection with a runnable baseline stub stepper.

## Requirements

### Requirement: Configure avatars with physical profiles, goals, and pluggable minds
The system SHALL allow programmers to instantiate a simulation from a compiled navigable scene, a list of uniquely identified avatars with physical and locomotion profiles, a seed, and a simulation configuration, where each avatar carries either a built-in decision policy (assigned goal queue or autonomous utility roaming) or a user-supplied custom decision policy.

#### Scenario: Run a simulation with mixed built-in and custom avatar minds
- **WHEN** a caller creates a simulation containing one avatar driven by an assigned goal queue, one avatar driven by autonomous place roaming, and one avatar driven by a caller-implemented custom mind returning structured tactical decisions
- **THEN** the simulation executes all avatars together without requiring the custom mind to compute collision-avoidance vectors or integrate positions directly

#### Scenario: Reject invalid avatar definitions or duplicate identifiers
- **WHEN** a caller supplies duplicate avatar identifiers, non-positive body or planning radii, a planning radius smaller than the body radius, invalid speed or acceleration bounds, or an invalid timestep
- **THEN** simulation initialization raises a validation error explaining the violated constraint

### Requirement: Support step-by-step and full-episode deterministic execution
The system SHALL expose both single-step advancement (`step`) and fixed-duration episode execution (`run`) using deterministic per-avatar pseudo-random streams derived from the world seed and avatar identifier.

#### Scenario: Identical seeds reproduce bit-for-bit identical simulation trajectories
- **WHEN** the same scene, avatar specifications, configuration, and world seed are executed twice via `run` or equivalent `step` calls
- **THEN** both executions produce identical per-frame positions, velocities, headings, speeds, behavioral state spans, and deterministic trace fingerprints

#### Scenario: Manual stepping matches one-shot episode execution
- **WHEN** a caller advances a simulation tick-by-tick for `N` steps using `step` and compares against a fresh simulation run for `N * dt_s` seconds using `run`
- **THEN** both runs reach the same final avatar states and timestamps

### Requirement: Decouple tactical mind ticks from locomotion stepping
The simulation SHALL execute the native locomotion stepper at the configured locomotion timestep (`dt_s`, defaulting to `1/30` s) while invoking each avatar's decision mind at the configured tactical frequency (`mind_hz`) plus immediate event triggers (such as reaching a goal or encountering an unavailable portal).

#### Scenario: Mind decisions run at tactical cadence while locomotion steps at frame rate
- **WHEN** a simulation is configured with `dt_s = 1/30` s and `mind_hz = 5.0` Hz over a 1.0 s episode with no mid-interval events
- **THEN** the locomotion stepper advances 30 ticks while each avatar's mind decision callback is invoked on the tactical cadence (approximately 5–6 times) rather than on every locomotion frame

### Requirement: Provide observation snapshots to stateful minds
Before invoking a mind's decision callback, the simulator SHALL assemble a read-only observation containing the avatar's current 3D state (position, velocity, heading, speed, surface identifier, wall clearance), nearby visible neighbors within sensing range respecting vertical separation, relevant portal states, and semantic place occupancy counts.

#### Scenario: Neighbors on vertically separated levels are excluded from horizontal sensing
- **WHEN** two avatars share similar XY coordinates on surfaces separated vertically by more than the configured avatar height tolerance
- **THEN** neither avatar's local neighbor observation lists the other as an immediate horizontal collision neighbor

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
