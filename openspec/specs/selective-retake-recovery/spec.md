# selective-retake-recovery Specification

## Purpose

Defines Stage 5 bounded selective retake recovery (`verify_and_recover_crowd`), closing the offline feedback loop by localizing failing `(avatar_id, window_index)` targets from `Stage5CrowdAudit`, regenerating and re-grounding only the failing windows without touching unaffected avatars, and reporting complete retake provenance and honest convergence status.

## Requirements

### Requirement: Recover localized 3D violations through bounded selective window retakes
The system SHALL provide `verify_and_recover_crowd(scene, episode, crowd, generator, ...)` that grounds the crowd when enabled, audits it with `audit_animated_crowd`, and iteratively invokes `synthesize_window_retake` (with `tightness_override="strict"` and deterministic re-seeding) plus per-avatar re-grounding ONLY on failing `(avatar_id, window_index)` targets within `retake_config.max_rounds` and `max_total_retakes`.

#### Scenario: Resolve synthetic-drift wall and pairwise collisions without touching unaffected avatars
- **WHEN** a multi-avatar `AnimatedCrowd` synthesized with `KinematicPreviewGenerator(synthetic_drift_m=0.28)` exhibits a localized 3D wall or pairwise collision on one avatar's Window `1`, and `verify_and_recover_crowd` runs with `max_rounds=3`
- **THEN** the loop invokes the generator only for the offending avatar's Window `1` with `tightness_override="strict"`, leaves all unaffected avatars' `SkeletonTrack` arrays byte-for-byte identical, converges to `result.passed=True`, and records the accepted attempt in `result.retake_history`

#### Scenario: Pass-through immediately with zero retakes when initial audit passes
- **WHEN** `verify_and_recover_crowd` runs on a crowd whose initial grounded audit already satisfies every `AuditConfig` threshold
- **THEN** `generator.generate_window` is called zero times, `result.retake_history` is empty, and `result.passed` is `True`

### Requirement: Select deterministic culprits, preserve monotonic best state, and report unresolvable conflicts honestly
On pairwise 3D collisions, `verify_and_recover_crowd` SHALL deterministically prioritize the avatar with larger Stage 2 root-tracking drift (breaking ties by `avatar_id`), SHALL retain only retake candidates that pass or strictly reduce violation severity when `keep_best=True`, and SHALL return `passed=False` with complete `initial_audit`, `final_audit`, and `retake_history` if conflicts persist after exhausting the retake budget.

#### Scenario: Pairwise conflict retakes the drifting culprit first and never worsens the crowd
- **WHEN** Avatar A stays on its Stage 2 path while Avatar B drifts `0.25 m` into Avatar A during Window `1`, and a mock generator returns a worse clip on Retake 1 before returning a clean clip on Retake 2
- **THEN** Round 1 selects Avatar B Window `1` first, rejects the worse candidate while recording `accepted=False` in `retake_history`, and Round 2 accepts the clean candidate to reach `result.passed=True` while leaving Avatar A untouched

#### Scenario: Exhausted retake budget returns passed=False with honest residual audit
- **WHEN** a pathological generator always emits a wall-penetrating pose regardless of seed or `tightness_override`
- **THEN** `verify_and_recover_crowd` stops once `max_rounds` or `max_total_retakes` is reached, returns `result.passed=False`, preserves all `RetakeAttemptRecord` entries, and exposes the remaining violations in `result.final_audit`
