# motion-act-compilation Specification

## Purpose

Defines the Stage 2 Motion-Act Compiler that transforms raw Stage 1 `SimulationTrace` trajectories and `BehaviorSpan` timelines into clearance-verified, capability-aware, model-agnostic `CrowdEpisode` bundles ready for Stage 3 skeleton motion synthesis.

## Requirements

### Requirement: Coalesce raw behavioral spans into decisive multi-second Motion Acts
The Stage 2 compiler SHALL coalesce each avatar's Stage 1 `BehaviorSpan` timeline with full-episode hindsight into contiguous, non-overlapping structured `MotionAct` records without emitting model-specific text prompts, absorbing sub-threshold micro-chatter and minor gaze-target jitter while preserving safety yields, place queues, and cross-surface portal transitions.

#### Scenario: Merge fragmented peer-conversation spans caused by minor gaze drift
- **WHEN** an avatar trace contains consecutive `"interact"` spans with identical `action_tag="converse_with_peer"` and `interaction_peer_id` split every `0.2 s` solely because `gaze_target_xyz` shifted by less than `gaze_merge_tolerance_m`
- **THEN** `compile_crowd_episode` merges those spans into a single contiguous `MotionAct` covering the full dwell interval with a stabilized representative `gaze_target_xyz` and computed speed statistics

#### Scenario: Absorb brief non-urgent gait flickers while preserving safety yields and portals
- **WHEN** an avatar trace contains a short `0.2 s` gait flicker sandwiched inside a longer walk alongside a `1.4 s` `"yield"` span at a single-lane `Bottleneck` and a cross-surface `Portal` traversal
- **THEN** the compiler absorbs the brief non-urgent gait flicker into the surrounding movement `MotionAct` while preserving the `"yield"` act (with its `bottleneck_id`) and portal transition (with its `portal_id`) intact

### Requirement: Fair trajectories within the kinematic envelope while preserving clearance
The compiler SHALL fair each avatar's 3D root trajectory, velocities, and yaw headings toward the target `MotionBackendCapabilities` kinematic limits with stationary dwell locking and `NavScene` elevation grounding, and SHALL re-verify wall and pairwise clearance across all `N` avatars—attenuating or locally rolling back fairing wherever smoothing would degrade clearance below the Stage 1 floor.

#### Scenario: Fair a zig-zagged obstacle turn without cutting into wall clearance
- **WHEN** `compile_crowd_episode` compiles a Stage 1 trace rounding an interior obstacle corner with `>= 0.35 m` wall clearance
- **THEN** the compiled trajectory reduces peak angular jitter relative to the raw trace while maintaining `min_wall_clearance_m >= 0.35 m` (within `1e-3 m` numerical tolerance) and zero new wall breaches

#### Scenario: Roll back local fairing when aggressive smoothing would encroach on a neighbor or wall
- **WHEN** unconstrained fairing of an avatar around a narrow doorway or close peer pass would reduce wall clearance or pairwise separation below the Stage 1 floor
- **THEN** the compiler locally attenuates or reverts the conflicting span to the safe Stage 1 trajectory, preserves or improves clearance, and records the rollback count in `Stage2Audit.fairing_rollbacks`

### Requirement: Generate risk-adaptive neutral trajectory constraint schedules
The compiler SHALL classify each compiled frame into a neutral tightness tier (`"loose"`, `"moderate"`, `"strict"`) with a finite non-negative `drift_budget_m` derived from local wall clearance, neighbor proximity, choke/portal proximity, and dwell anchors, and SHALL emit Z-up `ConstraintSample` records sampled sparsely in open space and densely at tight or turning spans.

#### Scenario: Sparse constraints in an open plaza and dense heading-locked constraints in a narrow doorway
- **WHEN** an avatar walks across a wide open plaza (`wall_clearance > 1.5 m`, no nearby peers), passes through a narrow `1.20 m` single-lane bottleneck, and stops to face a landmark gaze target
- **THEN** the compiled `ConstraintSample` list has larger inter-sample time spacing (`tightness="loose"`) across the open plaza, dense `"strict"` samples with smaller `drift_budget_m` through the bottleneck, and `"strict"` samples with `constrain_heading=True` at the stationary landmark dwell

### Requirement: Segment long episodes into capability-bounded motion windows at natural seams
The compiler SHALL partition each avatar's compiled timeline into ordered `MotionWindow` records whose durations do not exceed `capabilities.max_window_duration_s` (when finite). A numeric `min_stationary_seam_duration_s` SHALL preserve the preference for low-velocity stationary cuts (`seam_kind="stationary_hold"`). When this option is `null` and the overlap-blend target is positive, the compiler SHALL use overlapping cuts throughout the timeline.

#### Scenario: Prefer cutting a 24-second multi-goal episode at a stationary dwell seam
- **WHEN** an avatar executes a `24.0 s` episode containing a `3.5 s` stationary `"interact"` dwell around `t = 11 s` under a backend profile with `max_window_duration_s = 12.0`
- **THEN** the compiler splits the timeline inside the stationary dwell with `seam_kind="stationary_hold"`, produces windows all `<= 12.0 s`, and aligns each window's `MotionAct` and `ConstraintSample` bounds to `[t_start_s, t_end_s]`

#### Scenario: Fall back to overlap_walk seams during a long continuous walk
- **WHEN** an avatar walks continuously for `20.0 s` with no stationary pause under a backend profile with `max_window_duration_s = 10.0` and `overlap_duration_s = 0.5`
- **THEN** the compiler partitions the timeline into overlapping `<= 10.0 s` windows connected by `seam_kind="overlap_walk"` seams with `overlap_s = 0.5`

#### Scenario: Cap an overlap when a short window has less time available
- **WHEN** the configured overlap equals the minimum window duration and a frame-aligned cut leaves less time available
- **THEN** the compiler records the overlap that both windows cover on the frame grid and advances the window start and end along the timeline

#### Scenario: Select an overlap cut that avoids a short motion act fragment
- **WHEN** a positive `min_window_edge_act_duration_s` is configured and candidates for an overlap cut include edges with motion act fragments shorter than that duration
- **THEN** the compiler prefers eligible candidates whose outgoing window end and incoming window start avoid those fragments

### Requirement: Compute a Stage 2 editorial audit and canonical JSON v1 CrowdEpisode persistence
Compiling an episode SHALL return an immutable `CrowdEpisode` containing source scene and trace fingerprints, the applied `MotionBackendCapabilities`, per-avatar compiled tracks, `MotionAct`s, `ConstraintSample`s, `MotionWindow`s, a `Stage2Audit` summary, and a canonical SHA-256 fingerprint, and SHALL support lossless schema-v1 JSON `save`/`load` round-trips with default fingerprint verification.

#### Scenario: Round-trip a compiled CrowdEpisode through schema-v1 JSON with identical SHA-256 fingerprint
- **WHEN** a caller compiles a multi-avatar Stage 1 trace into a `CrowdEpisode`, saves it with `save_crowd_episode(path)`, and reloads it with `load_crowd_episode(path)`
- **THEN** the reloaded `CrowdEpisode` matches the original `fingerprint`, `Stage2Audit` metrics, compiled trajectories, `MotionAct` sequences, `ConstraintSample` schedules, and `MotionWindow` seams exactly, and tampering with any numeric field raises a fingerprint validation error under default `verify_fingerprint=True`
