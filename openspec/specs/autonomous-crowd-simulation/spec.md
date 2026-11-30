# autonomous-crowd-simulation Specification

## Purpose

Defines the library-first Stage 1 autonomous crowd simulation interface, including avatar profiles and goals, observation snapshots, pluggable stateful decision minds, decoupled tactical and locomotion clocks, deterministic execution, and explicit steering-backend selection with a runnable baseline stub stepper.

## Requirements

### Requirement: Configure avatars with physical profiles, goals, and pluggable minds
The system SHALL allow programmers to instantiate a simulation from a compiled navigable scene, a list of uniquely identified avatars with physical, locomotion, and optional `Persona` profiles, a seed, and a simulation configuration (including optional `min_state_dwell_s` hysteresis), where each avatar carries either a built-in decision policy (assigned goal queue, autonomous utility roaming, or social companion pairing) or a user-supplied custom decision policy.

#### Scenario: Run a simulation with mixed built-in and custom avatar minds
- **WHEN** a caller creates a simulation containing one avatar driven by an assigned goal queue, one avatar driven by autonomous place roaming, and one avatar driven by a caller-implemented custom mind returning structured tactical decisions
- **THEN** the simulation executes all avatars together without requiring the custom mind to compute collision-avoidance vectors or integrate positions directly

#### Scenario: Reject invalid avatar definitions or duplicate identifiers
- **WHEN** a caller supplies duplicate avatar identifiers, non-positive body or planning radii, a planning radius smaller than the body radius, invalid speed or acceleration bounds, an invalid persona parameter, or an invalid timestep
- **THEN** simulation initialization raises a validation error explaining the violated constraint

#### Scenario: Configure optional persona and hysteresis defaults with backward compatibility
- **WHEN** a caller instantiates `AvatarProfile`, `SimConfig`, and `Simulation` using only existing Slice 1–3 arguments without passing a `Persona` or `min_state_dwell_s`
- **THEN** initialization succeeds with valid defaults and existing stub simulations preserve backward-compatible behavior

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
Before invoking a mind's decision callback, the simulator SHALL assemble a read-only observation containing the avatar's current 3D state (position, velocity, heading, speed, surface identifier, wall clearance), nearby visible neighbors within sensing range respecting vertical separation, relevant portal and bottleneck congestion states, and semantic place occupancy, slot, and queue counts.

#### Scenario: Neighbors on vertically separated levels are excluded from horizontal sensing
- **WHEN** two avatars share similar XY coordinates on surfaces separated vertically by more than the configured avatar height tolerance
- **THEN** neither avatar's local neighbor observation lists the other as an immediate horizontal collision neighbor

#### Scenario: Observation exposes bottleneck congestion and place queue status
- **WHEN** a scene registers bottlenecks and places with finite capacity and multiple avatars approach or occupy them
- **THEN** each avatar's `Observation` reports current `bottlenecks` occupancy/lane-capacity snapshots alongside `places` occupant and queue counts and any assigned standing or queue position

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

### Requirement: Activate default bottleneck arbitration on active steering backends
When `portal_arbiter` is omitted in `Simulation`, the simulator SHALL automatically attach `DeterministicPortalArbiter` for `steering="powerlaw"` and `steering="orca"`, SHALL preserve `PassthroughPortalArbiter` as the default for `steering="stub"`, and SHALL always honor an explicitly supplied `PortalArbiter` instance on any steering backend.

#### Scenario: Default arbiter selection matches steering backend and respects explicit overrides
- **WHEN** a caller constructs `Simulation` without `portal_arbiter` under `"powerlaw"`, `"orca"`, and `"stub"`, or supplies an explicit `PassthroughPortalArbiter()` under `"powerlaw"`
- **THEN** `"powerlaw"` and `"orca"` activate `DeterministicPortalArbiter` by default, `"stub"` defaults to `PassthroughPortalArbiter`, and an explicit `portal_arbiter` argument overrides the default

### Requirement: Navigate to staging and queue marks during yield and queue modes
When an avatar's active `MindDecision` has `mode="yield"` or `mode="queue"` and specifies a finite `target_xyz` with positive `preferred_speed_mps`, `Simulation` SHALL guide the avatar smoothly to that staging or queue coordinate using clearance-aware routing and then hold and align heading toward `gaze_target_xyz` once within arrival tolerance.

#### Scenario: Yielding or queuing avatar walks to its staging mark and stops cleanly
- **WHEN** an arbiter or place queue manager emits `mode="yield"` or `mode="queue"` with a staging or queue `target_xyz` located away from the avatar's current position
- **THEN** the stepper navigates the avatar smoothly to the staging or queue coordinate, decelerates to a halt upon arrival, and holds orientation toward `gaze_target_xyz` while remaining in `"yield"` or `"queue"` mode
