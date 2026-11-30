# bottleneck-arbitration Specification

## Purpose

Defines deterministic right-of-way arbitration across narrow cross-surface portals and same-surface bottlenecks, preventing head-on doorway stalls by reserving lane capacity and directing yielding avatars to staging points.

## Requirements

### Requirement: Arbitrate right-of-way at narrow portals and same-surface bottlenecks
The system SHALL provide a deterministic `DeterministicPortalArbiter` that tracks occupancy and reservations across `NavScene` portals and same-surface bottlenecks, enforcing direction-exclusive passage on `lane_capacity = 1` constrictions and bidirectional concurrency caps (`<= lane_capacity`) on `lane_capacity >= 2` passages, holding overflow approaches until space clears and surfacing any safety watchdog expiration in `Stage1Audit.deadlock_warnings`.

#### Scenario: Opposing avatars cross a 1.20 m single-lane doorway sequentially without stalling
- **WHEN** two avatars walk in opposite directions through a single-lane (`lane_capacity = 1`, `width_m = 1.20` m) doorway bottleneck under `steering="powerlaw"` or `steering="orca"`
- **THEN** the arbiter grants deterministic right-of-way to one avatar while holding the opposing avatar outside the doorway in `"yield"` mode, then releases the yielding avatar once the passage clears so both reach their destinations with zero deadlock warnings

#### Scenario: Opposing avatars share a single-lane multi-level portal without collision
- **WHEN** two role-authorized avatars approach opposite ends of a `lane_capacity = 1` cross-surface portal simultaneously under `steering="powerlaw"` or `steering="orca"`
- **THEN** only one avatar traverses the portal at a time while the other yields at the portal approach until the first clears the exit landing, and repeated runs with the same seed reproduce identical pass order and trajectories

#### Scenario: Multi-lane passage allows bidirectional flow up to lane capacity and yields overflow
- **WHEN** three avatars approach a `lane_capacity = 2` passage from opposing sides simultaneously under `steering="powerlaw"` or `steering="orca"`
- **THEN** two avatars proceed concurrently while the third yields until one holder exits, without blocking the second opposing avatar unnecessarily

### Requirement: Direct yielding avatars to safe staging points and preserve fair progress
When an avatar yields at a congested `Portal` or `Bottleneck`, `DeterministicPortalArbiter` SHALL assign an approach-side staging point (using declared `staging_points_xyz` when available or a deterministic on-surface fallback offset clear of the opening), set `mode="yield"` with `portal_id` (for a `Portal`) or `bottleneck_id` (for a `Bottleneck`), and prevent indefinite starvation when multiple avatars queue from opposite sides.

#### Scenario: Yielding avatar waits at its approach-side staging mark and faces the passage
- **WHEN** an avatar loses right-of-way at a bottleneck or portal that defines `staging_points_xyz`
- **THEN** the arbitrated `MindDecision` sets `mode="yield"`, targets the approach-side staging coordinate on the avatar's current side, sets `gaze_target_xyz` toward the passage, and records `bottleneck_id` (for a bottleneck) or `portal_id` (for a portal) on the resulting `BehaviorSpan`

#### Scenario: Multi-avatar opposing flow avoids indefinite starvation
- **WHEN** multiple avatars queue on both sides of a single-lane doorway bottleneck
- **THEN** the arbiter releases waiting avatars deterministically across sides without starving either direction so all avatars eventually complete traversal

#### Scenario: Trailing companion receives sequential same-side doorway follow-through
- **WHEN** a leader and its paired `CompanionMind` companion approach a `lane_capacity = 1` doorway from the same side while an opposing avatar approaches from the far side
- **THEN** the companion trails sequentially behind the leader through the doorway on the same side before direction flips to the opposing avatar, without side-by-side entry inside the single-lane constriction
