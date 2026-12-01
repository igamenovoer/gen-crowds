# skeleton-scene-grounding Specification

## Purpose

Defines Stage 4 model-blind 3D scene grounding and stance-foot contact adaptation, lifting planar or vertically drifted `SkeletonTrack` trajectories onto 3D `NavScene` walkable surfaces, slopes, and portal ramps through a pluggable `GroundingBackend` protocol and a built-in CPU-only `NavSceneVerticalGrounder`.

## Requirements

### Requirement: Expose a pluggable model-blind GroundingBackend protocol and crowd grounding entry points
The system SHALL provide a runtime-checkable `GroundingBackend` protocol (`ground_track(scene, track, avatar_episode, *, config) -> GroundedTrackResult`) together with `ground_skeleton_track` and `ground_animated_crowd` orchestrators that validate grounded outputs, preserve optional native rotations and `artifact_refs`, recompute the canonical `AnimatedCrowd` SHA-256 fingerprint, and return a `GroundingResult` pairing the grounded `AnimatedCrowd` with a `Stage4GroundingReport`.

#### Scenario: Custom external GroundingBackend plugs into ground_animated_crowd without changing core contracts
- **WHEN** a caller supplies a custom object implementing `GroundingBackend` to `ground_animated_crowd(scene, episode, crowd, backend=custom_grounder)`
- **THEN** `ground_animated_crowd` invokes `custom_grounder.ground_track` for every avatar in canonical sorted order, preserves each avatar's `WindowProvenance` and passthrough `artifact_refs`, updates `AnimatedCrowd.fingerprint`, and records the custom backend name in `Stage4GroundingReport`

#### Scenario: Reject grounding backends that return malformed or misaligned SkeletonTracks
- **WHEN** a custom `GroundingBackend` returns a `SkeletonTrack` whose `avatar_id`, `num_frames`, or `joint_names` mismatch the input track
- **THEN** `ground_animated_crowd` raises `ValueError` identifying the offending avatar and mismatch

### Requirement: Lift planar and drifted skeletons smoothly onto 3D NavScene surfaces and portal ramps
The built-in CPU `NavSceneVerticalGrounder` SHALL resolve per-frame 3D ground support from `NavScene.locate_surface` on walkable surfaces and from the Stage 2 `CompiledAvatarTrack` elevation on active off-mesh `Portal` bridge frames, lift world joints and roots smoothly onto the support surface without altering horizontal root paths, and leave already-grounded tracks as an exact stationary point within numerical tolerance.

#### Scenario: Lift a flat-ground z=0 skeleton smoothly up a sloped ramp onto a raised mezzanine
- **WHEN** `ground_animated_crowd` runs `NavSceneVerticalGrounder` on a planar `SkeletonTrack` (`root_z = 0.0`, stance feet at `z = 0.05 m`) traversing a ground floor (`z = 0.0 m`), an off-mesh ramp portal, and an elevated mezzanine (`z = 1.20 m`)
- **THEN** the grounded track's horizontal root XY coordinates remain unchanged, root elevation tracks the `0.0 -> 1.20 m` ramp smoothly, stance feet land near `z_support + foot_sole_offset_m` across both levels, and `Stage4GroundingReport` records positive `max_vertical_lift_m >= 1.15 m`

#### Scenario: Already-grounded motion on a flat surface remains unperturbed
- **WHEN** `NavSceneVerticalGrounder` grounds a `SkeletonTrack` whose stance feet already sit at `z_support + foot_sole_offset_m` on a flat surface
- **THEN** world joint positions change by less than `1e-3 m`, foot penetration remains `<= 1e-3 m`, and all optional `local_joint_rotations` and `artifact_refs` remain intact

### Requirement: Adapt stance feet on sloped surfaces and report grounding residuals honestly
On sloped walkable surfaces where left and right foot support elevations differ, `NavSceneVerticalGrounder` SHALL optionally apply bounded slope foot-differential adjustment using `SkeletonSemantics` (`left_foot`, `right_foot`) and `parent_indices` without stretching limb geometry past `max_foot_adjust_m`, and SHALL record per-avatar vertical lift, stance gap, foot penetration, and unsupported frame counts in `Stage4GroundingReport`.

#### Scenario: Ground stance feet cleanly on a sloped ramp and report unsupported off-mesh drift
- **WHEN** `NavSceneVerticalGrounder` processes one avatar walking along a `12 deg` sloped `ConvexNavSurface` and another avatar with frames drifted outside walkable surface bounds
- **THEN** the sloped avatar's stance feet match their respective foot-XY surface elevations within `0.02 m`, and `Stage4GroundingReport` explicitly reports the off-surface avatar's nonzero `unsupported_frames` count without crashing
