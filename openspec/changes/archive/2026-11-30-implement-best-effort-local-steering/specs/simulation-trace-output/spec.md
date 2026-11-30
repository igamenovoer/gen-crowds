# Spec Delta

## MODIFIED Requirements

### Requirement: Compute a Stage 1 safety audit and deterministic trace fingerprint
Every `SimulationTrace` SHALL include a `Stage1Audit` summarizing minimum wall clearance across all avatars and ticks, minimum pairwise center distance across all avatar pairs (identifying the closest pair and timestamp when `N >= 2`), best-effort breach telemetry (`pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`), any deadlock or stall warnings, and a canonical SHA-256 fingerprint derived deterministically from the trace payload.

#### Scenario: Audit identifies closest pairwise separation and deterministic fingerprint
- **WHEN** a simulation runs with two or more avatars on the same walkable level
- **THEN** `trace.audit` reports the finite minimum pairwise center distance, the exact pair of avatar identifiers and timestamp where it occurred, the minimum wall clearance, and a stable SHA-256 fingerprint that matches across repeated runs with the same seed

#### Scenario: Audit records best-effort overlap, wall breach, and degraded-route telemetry
- **WHEN** a simulation completes an episode containing either a clean multi-agent pass or a cramped best-effort tight passage where wall clearance dips below `body_radius_m`, two same-level avatars overlap below `body_radius_a + body_radius_b`, or tight-corridor fallback is invoked
- **THEN** `trace.audit` reports `pairwise_overlap_duration_s` and `wall_breach_duration_s` as `0.0` on clean passes and positive finite durations on tight/overlapping ticks, alongside explicit `degraded_route_warnings` whenever fallback routing occurred
