# stateful-crowd-minds Specification

## Purpose

Defines stateful Stage 1 avatar mind behaviors over semantic places, including deterministic slot allocation and queuing, gaze-aligned dwell interactions, randomized personas with patience rerouting, social companion pairing, and behavioral-state hysteresis.

## Requirements

### Requirement: Allocate distinct place slots, orderly queues, and gaze-aligned dwells
When avatars target a named `Place`, the simulation and built-in minds SHALL assign non-overlapping walkable standing slots up to `place.capacity`, direct overflow avatars to orderly queue positions in `"queue"` mode along `queue_anchor_xyz` and `queue_direction_xy` (or a safe perimeter fallback), honor `place.dwell_range_s` and `place.action_tags` when unspecified by the goal, and orient stationary avatars toward `place.gaze_target_xyz`.

#### Scenario: Excess avatars form an orderly queue and advance as place slots free
- **WHEN** more avatars than `place.capacity` are assigned to a `Place` that defines `queue_anchor_xyz` and `queue_direction_xy`
- **THEN** up to `place.capacity` avatars enter distinct non-overlapping standing slots in `"interact"` mode while excess avatars wait in `"queue"` mode along the queue line and automatically advance into freed slots when occupants depart

#### Scenario: Stationary avatar rotates smoothly to face the place gaze target
- **WHEN** an avatar arrives at a `Place` with a configured `gaze_target_xyz` and dwells in `"interact"` or `"hold"` mode
- **THEN** the avatar's heading converges toward the horizontal bearing to `gaze_target_xyz` within `AvatarProfile.max_yaw_rate_rad_s` while remaining stationary at its slot

### Requirement: Differentiate autonomous behavior through deterministic personas
The system SHALL provide an optional `Persona` profile attached to `AvatarProfile` (or sampled deterministically from a seed) controlling pace preference, dwell duration scaling, patience threshold before rerouting away from congested places, and preferred action/place affinities, while preserving deterministic reproducibility.

#### Scenario: Impatient roaming persona reroutes away from a full queued place
- **WHEN** an autonomous roaming avatar configured with a short `patience_s` waits in `"queue"` mode at a full `Place` longer than its patience threshold while an alternative candidate place is available
- **THEN** the mind deterministically abandons the queue and selects an alternate reachable place without deadlocking

#### Scenario: Distinct personas produce varied speeds and dwell durations deterministically
- **WHEN** two roaming avatars are configured with distinct `Persona` pace multipliers and dwell scales and simulated twice with the same seed
- **THEN** their trajectories reflect their respective pace and dwell tendencies and reproduce bit-for-bit identically across repeated runs

### Requirement: Coordinate social companion pairs across navigation and dwells
The system SHALL support social companion pairing via `CompanionMind`, enabling a companion avatar to walk beside or closely trail a designated leader avatar across multi-surface routes, mirror stationary dwells at a validated adjacent walkable spot without consuming a `Place` slot or queuing behind its leader, and tag coordinated spans with `interaction_peer_id`.

#### Scenario: Companion follows a leader across a room and mirrors dwell at a single-capacity place
- **WHEN** a leader avatar driven by `GoalQueueMind` or `UtilityRoamMind` and a paired companion driven by `CompanionMind` traverse a scene to a `capacity = 1` place where the leader dwells
- **THEN** the companion maintains close non-overlapping proximity along the route, stands at an adjacent walkable spot near the leader in `"interact"` mode without entering the place queue, and records the leader's identifier in `BehaviorSpan.interaction_peer_id`

### Requirement: Stabilize behavioral spans with non-urgent state hysteresis
Built-in autonomous minds (`UtilityRoamMind`, `CompanionMind`) SHALL enforce `Observation.min_state_dwell_s` (configured via `SimConfig.min_state_dwell_s`) so non-urgent roaming target or gait switches do not flicker across adjacent tactical ticks, while permitting immediate preemption for urgent transitions (`"yield"`, `"goal_reached"`, `"portal_blocked"`, slot promotion, patience expiry) and leaving custom user `Mind` implementations unfiltered.

#### Scenario: Non-urgent roaming state does not flicker while urgent yield preempts immediately
- **WHEN** an autonomous roaming avatar runs with `min_state_dwell_s = 2.0` s and encounters minor speed or neighbor fluctuations versus an immediate single-lane doorway yield conflict
- **THEN** non-urgent gait or target switches respect the minimum commitment duration while doorway right-of-way `"yield"` preemption activates immediately on the triggering tick

#### Scenario: Custom user minds retain direct control without silent hysteresis suppression
- **WHEN** a caller runs a custom `Mind` returning an intentional mode change after `0.5` s under default `min_state_dwell_s = 1.5` s
- **THEN** `Simulation` honors the custom `Mind`'s returned `MindDecision` immediately while exposing `obs.min_state_dwell_s` for opt-in use
