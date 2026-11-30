# crowd-motion-synthesis Specification

## Purpose

Defines the Stage 3 multi-avatar motion synthesis orchestrator—covering deterministic per-window seeding, bounded concurrent execution, multi-window seam stitching, targeted single-window retakes, and the built-in zero-GPU `KinematicPreviewGenerator` reference backend.

## Requirements

### Requirement: Orchestrate multi-avatar multi-window synthesis with deterministic seeding and bounded concurrency
The system SHALL provide `synthesize_crowd_motion(episode, generator, *, seed=None, max_workers=None) -> AnimatedCrowd` that derives deterministic per-`(avatar_id, window_index, retake_index)` seeds via SHA-256, enforces per-avatar window ordering under `"seed_keyframe"`, dispatches independent requests up to `min(max_workers or caps.max_concurrency, caps.max_concurrency)`, and yields identical `AnimatedCrowd` fingerprints regardless of worker count.

#### Scenario: Concurrent multi-avatar synthesis matches single-threaded output bit-for-bit
- **WHEN** `synthesize_crowd_motion` runs on a multi-avatar `CrowdEpisode` with a mock multi-worker backend (`max_concurrency=3`) under `max_workers=1` and `max_workers=3` using the same seed
- **THEN** both runs return `AnimatedCrowd` objects with identical `fingerprint`, identical per-avatar `SkeletonTrack` arrays, and complete `WindowProvenance` records in canonical avatar order

#### Scenario: Sequential keyframe continuation passes tail PoseSnapshot between windows
- **WHEN** `synthesize_crowd_motion` runs with a generator declaring `continuation_mode="seed_keyframe"` on an avatar split into 3 windows
- **THEN** Window `0` receives `initial_pose=None`, Window `1` receives Window `0`'s final-frame `PoseSnapshot` as `initial_pose`, Window `2` receives Window `1`'s final-frame `PoseSnapshot`, and concurrent workers only execute distinct avatars in parallel

### Requirement: Stitch multi-window skeleton tracks smoothly across seam boundaries
The orchestrator SHALL stitch per-window `SkeletonTrack` outputs into a single continuous episode-length `SkeletonTrack` per avatar aligned to the episode clock, blending overlapping windows with C1 cosine weights on world joints, roots, shortest-arc yaw headings, and compatible local rotations under `"overlap_blend"`, joining tail-seeded windows cleanly under `"seed_keyframe"`, and recording seam continuity metrics in `WindowProvenance`.

#### Scenario: Overlap-blended multi-window track eliminates abrupt seam jumps
- **WHEN** an avatar's `20.0 s` episode is split into two `overlap_walk` windows sharing a `0.5 s` overlap and synthesized under `continuation_mode="overlap_blend"`
- **THEN** the stitched `SkeletonTrack` has strictly increasing timestamps covering `[0.0, 20.0]`, exact frame count matching the output clock, smooth root and joint continuity across the overlap region, and recorded seam metrics in `WindowProvenance`

### Requirement: Support targeted single-window retakes without regenerating unaffected avatars
The system SHALL provide `synthesize_window_retake(crowd, episode, generator, *, avatar_id, window_index, retake_seed=None, tightness_override=None) -> AnimatedCrowd` that regenerates only the targeted avatar's requested window (and dependent trailing windows of that avatar under `"seed_keyframe"`), leaves all other `N - 1` avatars untouched, increments `retake_index`, and recomputes the `AnimatedCrowd` SHA-256 fingerprint.

#### Scenario: Retaking one window on one avatar invokes the generator only for that avatar's affected window
- **WHEN** a caller invokes `synthesize_window_retake` for `avatar_id="guest-03"`, `window_index=1` with `tightness_override="strict"` on an `overlap_blend` 6-avatar `AnimatedCrowd`
- **THEN** `generator.generate_window` is called exactly once (with `avatar_id="guest-03"`, `window_index=1`, `retake_index=1`, `tightness_override="strict"`), all other 5 avatars' `SkeletonTrack` arrays remain byte-for-byte identical, and `crowd.fingerprint` updates deterministically

### Requirement: Provide a deterministic zero-GPU KinematicPreviewGenerator reference backend
The system SHALL ship a CPU-only, NumPy-backed `KinematicPreviewGenerator` implementing `MotionGenerator` that synthesizes a deterministic articulated humanoid `SkeletonTrack` with valid `SkeletonSemantics` and body capsules—animating speed-coupled locomotion strides, gaze-aligned head orientation, grounded stance feet, stationary dwell postures, and optional controlled `synthetic_drift_m` for downstream verification tests.

#### Scenario: End-to-end Stage 1 -> Stage 2 -> Stage 3 pipeline runs deterministically on CPU with zero GPU dependencies
- **WHEN** a caller runs Stage 1 `Simulation` on a multi-avatar `NavScene`, compiles the trace with `compile_crowd_episode(..., capabilities=gen.capabilities())`, and synthesizes the crowd with `synthesize_crowd_motion(episode, KinematicPreviewGenerator())`
- **THEN** synthesis completes deterministically on CPU, produces valid episode-length articulated `SkeletonTrack`s for every avatar with feet grounded near surface elevation, nonzero leg/arm stride motion during walks, calm idle posture during holds/yields/queues, and passes canonical `AnimatedCrowd` JSON save/load verification
