# crowd-3d-audit Specification

## Purpose

Defines Stage 5 joint 3D crowd auditing over actual synthesized and grounded `AnimatedCrowd` skeletons across all `N` avatars, verifying 3D scene wall clearance, all-pairs 3D body-capsule separation, Stage 2 root-tracking fidelity, and 3D ground contact quality purely from `SkeletonTrack` world joints and `SkeletonSemantics` with canonical schema-v1 JSON reporting.

## Requirements

### Requirement: Audit 3D scene wall and obstacle clearance across avatar body geometry
`audit_animated_crowd(scene, episode, crowd, *, config=None)` SHALL evaluate every non-portal frame of every avatar against `NavScene` boundary clearance using each track's `SkeletonSemantics` (`torso_radius_m`, `hips`, and `body_capsules` horizontal projections), recording wall-clearance margins and emitting window-attributed `"wall_clearance"` `AuditViolation` records whenever effective clearance falls below `config.min_wall_margin_m`.

#### Scenario: Detect a 3D body-capsule wall graze caused by stochastic root drift
- **WHEN** an avatar in an `AnimatedCrowd` drifts laterally toward an interior obstacle wall so that a torso or limb capsule penetrates within `config.min_wall_margin_m` of the boundary on Window `1`
- **THEN** `audit_animated_crowd` marks `passed=False`, emits a `"wall_clearance"` `AuditViolation` naming `(avatar_id, window_index=1, frame_index, time_s)` and negative effective clearance, and records the minimum wall clearance in `Stage5CrowdAudit`

### Requirement: Audit all-pairs 3D body-capsule separation across all N avatars
`audit_animated_crowd` SHALL compute exact 3D segment-to-segment capsule clearance across all `N * (N - 1) / 2` avatar pairs (falling back to a vertical `[hips, head, torso_radius_m]` capsule when `body_capsules` is empty), respecting 3D vertical separation on stacked levels and emitting window-attributed `"pairwise_collision"` `AuditViolation` records whenever signed 3D capsule gap falls below `config.min_pairwise_body_gap_m`.

#### Scenario: Flag a 3D pairwise collision on the same floor while ignoring vertically stacked levels
- **WHEN** two avatars on the same floor pass with overlapping 3D torso/limb capsules while a third avatar stands directly above them on a raised mezzanine `2.4 m` higher
- **THEN** `audit_animated_crowd` emits a `"pairwise_collision"` `AuditViolation` for the colliding same-floor pair with exact negative `gap_m` and owning window indices, and reports zero collision with the mezzanine avatar above

### Requirement: Audit root tracking fidelity and 3D ground contact quality
`audit_animated_crowd` SHALL compare each avatar's realized `SkeletonTrack` horizontal root positions against Stage 2's compiled `CompiledAvatarTrack` positions and per-frame `drift_budgets_m`, and SHALL measure stance-foot penetration, stance height gap, and unsupported surface frames against `NavScene` and portal bridge elevations, emitting window-attributed `"root_drift"` and `"ground_contact"` violations when configured tolerances are exceeded.

#### Scenario: Detect excessive root tracking drift and floating feet on specific windows
- **WHEN** one avatar exceeds `drift_budgets_m[t] + config.root_drift_slack_m` on Window `1` and another avatar floats `0.25 m` above the walkable floor on Window `0`
- **THEN** `audit_animated_crowd` emits a `"root_drift"` violation attributed to Window `1` of the drifting avatar and a `"ground_contact"` violation attributed to Window `0` of the floating avatar

### Requirement: Produce deterministic Stage5CrowdAudit reports with schema-v1 JSON persistence
`audit_animated_crowd` SHALL return an immutable `Stage5CrowdAudit` containing scene, episode, and crowd fingerprints, pass/fail status, per-avatar summaries, worst-case clearance/drift/contact metrics, ordered window-attributed `AuditViolation`s, and a canonical SHA-256 fingerprint, supporting lossless schema-v1 JSON `save_crowd_audit` / `load_crowd_audit` round-trips with default tamper rejection.

#### Scenario: Round-trip Stage5CrowdAudit through schema-v1 JSON and reject tampered fields
- **WHEN** a caller saves a `Stage5CrowdAudit` with `save_crowd_audit(audit, path)` and reloads it with `load_crowd_audit(path)`
- **THEN** the reloaded audit preserves identical `fingerprint`, `passed`, numeric metrics, and `AuditViolation` records, and modifying any numeric metric in the JSON file raises `ValueError` under default `verify_fingerprint=True`
