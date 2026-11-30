# simulation-trace-output Specification

## Purpose

Defines the lossless Stage 1-to-Stage 2 simulation trace and safety-audit output contract that captures per-frame 3D kinematics, surface/portal membership, obstacle and neighbor clearance profiles, behavioral state spans, and deterministic identity fingerprints for downstream Motion-Act compilation.

## Requirements

### Requirement: Emit per-avatar continuous trajectories and local risk profiles
Running a Stage 1 simulation SHALL return a `SimulationTrace` containing synchronized episode timestamps and one `AvatarTrace` per avatar with aligned per-frame NumPy arrays for 3D positions `(T, 3)`, 3D velocities `(T, 3)`, yaw headings `(T,)`, horizontal speeds `(T,)`, surface identifiers `(T,)`, active portal identifiers `(T,)`, wall clearances `(T,)`, and nearest-neighbor center distances `(T,)`.

#### Scenario: All per-avatar trace arrays align with the shared episode clock
- **WHEN** a simulation runs for `duration_s` at timestep `dt_s` with `N` avatars
- **THEN** the returned `SimulationTrace` contains `N` avatar traces whose array lengths all equal `len(trace.timestamps_s)`, contain only finite numerical values, and include the initial state at `t = 0.0`

### Requirement: Record contiguous semantic behavioral spans per avatar
Each `AvatarTrace` SHALL include an ordered, non-overlapping sequence of `BehaviorSpan` records covering `[t_start, t_end]` across the episode with the active behavioral mode (`"move"`, `"yield"`, `"queue"`, `"hold"`, `"interact"`), gait label, semantic action tag, goal identifier, optional gaze target, optional peer reference, and distinct optional `portal_id` (cross-surface `Portal`) and `bottleneck_id` (same-surface `Bottleneck`) references.

#### Scenario: Goal arrival transitions a movement span into a dwell span
- **WHEN** an avatar driven by a goal queue moves to a target place and holds there for a configured dwell duration
- **THEN** its `AvatarTrace` records a movement `BehaviorSpan` followed contiguously by a hold/interact `BehaviorSpan` covering the dwell period with the place's gaze target preserved when defined

#### Scenario: Yielding spans distinguish same-surface bottlenecks from cross-surface portals
- **WHEN** an avatar yields at a same-surface `Bottleneck` versus a cross-surface `Portal`
- **THEN** the resulting `"yield"` `BehaviorSpan` sets `bottleneck_id` (with `portal_id=None`) for the bottleneck and `portal_id` (with `bottleneck_id=None`) for the portal, and both fields participate in the deterministic trace SHA-256 fingerprint

### Requirement: Compute a Stage 1 safety audit and deterministic trace fingerprint
Every `SimulationTrace` SHALL include a `Stage1Audit` summarizing minimum wall clearance across all avatars and ticks, minimum pairwise center distance across all avatar pairs (identifying the closest pair and timestamp when `N >= 2`), best-effort breach telemetry (`pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`), any deadlock or stall warnings, and a canonical SHA-256 fingerprint derived deterministically from the trace payload.

#### Scenario: Audit identifies closest pairwise separation and deterministic fingerprint
- **WHEN** a simulation runs with two or more avatars on the same walkable level
- **THEN** `trace.audit` reports the finite minimum pairwise center distance, the exact pair of avatar identifiers and timestamp where it occurred, the minimum wall clearance, and a stable SHA-256 fingerprint that matches across repeated runs with the same seed

#### Scenario: Audit records best-effort overlap, wall breach, and degraded-route telemetry
- **WHEN** a simulation completes an episode containing either a clean multi-agent pass or a cramped best-effort tight passage where wall clearance dips below `body_radius_m`, two same-level avatars overlap below `body_radius_a + body_radius_b`, or tight-corridor fallback is invoked
- **THEN** `trace.audit` reports `pairwise_overlap_duration_s` and `wall_breach_duration_s` as `0.0` on clean passes and positive finite durations on tight/overlapping ticks, alongside explicit `degraded_route_warnings` whenever fallback routing occurred
