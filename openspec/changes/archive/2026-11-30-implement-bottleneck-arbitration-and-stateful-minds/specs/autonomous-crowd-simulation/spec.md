# Spec Delta

## MODIFIED Requirements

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

### Requirement: Provide observation snapshots to stateful minds
Before invoking a mind's decision callback, the simulator SHALL assemble a read-only observation containing the avatar's current 3D state (position, velocity, heading, speed, surface identifier, wall clearance), nearby visible neighbors within sensing range respecting vertical separation, relevant portal and bottleneck congestion states, and semantic place occupancy, slot, and queue counts.

#### Scenario: Neighbors on vertically separated levels are excluded from horizontal sensing
- **WHEN** two avatars share similar XY coordinates on surfaces separated vertically by more than the configured avatar height tolerance
- **THEN** neither avatar's local neighbor observation lists the other as an immediate horizontal collision neighbor

#### Scenario: Observation exposes bottleneck congestion and place queue status
- **WHEN** a scene registers bottlenecks and places with finite capacity and multiple avatars approach or occupy them
- **THEN** each avatar's `Observation` reports current `bottlenecks` occupancy/lane-capacity snapshots alongside `places` occupant and queue counts and any assigned standing or queue position

## ADDED Requirements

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
