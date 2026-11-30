# motion-synthesis-contract Specification

## Purpose

Defines the model-blind Stage 3 motion synthesis contract—including backend capability declarations, neutral Z-up window generation requests, topology-agnostic `SkeletonTrack` and `AnimatedCrowd` representations, the pluggable `MotionGenerator` protocol, and canonical schema-v1 JSON interchange codecs—so external neural or procedural motion services integrate without coupling `gen-crowds` core to any specific model or skeleton rig.

## Requirements

### Requirement: Declare motion generator capabilities as pure model-agnostic data
The system SHALL provide an immutable, JSON-serializable `MotionBackendCapabilities` dataclass declaring backend window bounds, minimum act duration, output FPS, supported neutral constraint kinds, continuation mode (`"none"`, `"overlap_blend"`, or `"seed_keyframe"`), overlap duration, drift margin, kinematic limits, concurrency limit, and skeleton profile, rejecting invalid bounds or unsupported tokens with `ValueError`.

#### Scenario: Validate a multi-GPU neural service capability profile without model-specific fields
- **WHEN** an external adapter constructs `MotionBackendCapabilities` declaring `max_window_duration_s=10.0`, `min_act_duration_s=1.5`, `output_fps=30.0`, `continuation_mode="seed_keyframe"`, `max_concurrency=3`, and supported constraints `("root_2d_waypoints", "root_heading", "fullbody_keyframe", "structured_acts")`
- **THEN** validation succeeds, `to_dict()` / `from_dict()` round-trip losslessly, and no model-specific fields (such as prompt templates or rig joint tables) are required by `gen-crowds`

#### Scenario: Reject invalid capability bounds or unknown continuation modes
- **WHEN** a caller constructs `MotionBackendCapabilities` with `max_window_duration_s < min_window_duration_s`, `max_concurrency < 1`, or an unsupported `continuation_mode`
- **THEN** construction raises `ValueError` identifying the invalid field

### Requirement: Define model-blind window generation requests and neutral skeleton tracks
The system SHALL define immutable right-handed Z-up contract records (`PoseSnapshot`, `MotionWindowRequest`, `SkeletonSemantics`, `SkeletonTrack`, `WindowProvenance`, `AnimatedCrowd`) requiring finite 3D world joint positions `(T, J, 3)`, root positions/headings, acyclic `parent_indices`, and valid `SkeletonSemantics` indices alongside optional native rotation and metadata passthrough fields.

#### Scenario: Validate topology-agnostic SkeletonTrack across arbitrary joint counts
- **WHEN** one backend produces a 15-joint preview `SkeletonTrack` and an external adapter produces a 77-joint `SkeletonTrack` with optional `local_joint_rotations` (`rotation_format="axis_angle"`) and opaque `artifact_refs`
- **THEN** both tracks pass identical `SkeletonTrack` validation (finite values, matching `(T, J, 3)` shape, acyclic `parent_indices`, valid `SkeletonSemantics` joint indices) without `gen-crowds` knowing either rig's forward kinematics

#### Scenario: Reject malformed skeleton hierarchy or out-of-range semantic joint indices
- **WHEN** a caller constructs a `SkeletonTrack` whose `parent_indices` contain a cycle or out-of-range index, whose `joint_world_positions_xyz` shape mismatches `(len(timestamps_s), len(joint_names), 3)`, or whose `SkeletonSemantics` references an invalid joint index
- **THEN** construction raises `ValueError` describing the structural violation

### Requirement: Define a pluggable MotionGenerator protocol with canonical JSON v1 interchange
The system SHALL expose a runtime-checkable `MotionGenerator` protocol requiring `capabilities() -> MotionBackendCapabilities` and `generate_window(request: MotionWindowRequest) -> SkeletonTrack` (plus an optional `generate_batch` hook), and SHALL provide canonical schema-v1 JSON `save`/`load` codecs with SHA-256 verification for `MotionWindowRequest`, `SkeletonTrack`, and `AnimatedCrowd`.

#### Scenario: Round-trip MotionWindowRequest and AnimatedCrowd across canonical schema-v1 JSON
- **WHEN** a caller serializes a `MotionWindowRequest` and an `AnimatedCrowd` to schema-v1 JSON and reloads them from disk
- **THEN** all numeric arrays, semantic spans, `SkeletonSemantics`, `WindowProvenance`, optional passthrough metadata, and canonical SHA-256 fingerprints match identically, and corrupted fingerprints or unsupported schema versions are rejected by default
