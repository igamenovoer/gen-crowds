# Proposal

## Why

Stages 1–3 of `gen-crowds` now simulate multi-agent crowds, compile hindsight-coalesced `CrowdEpisode` bundles, and synthesize multi-window `AnimatedCrowd` skeletons behind a model-blind `MotionGenerator` contract, yet two essential offline guarantees remain unimplemented: (1) planar neural motion generators produce flat-ground skeletons (`z ~= 0`) that float or sink on 3D slopes, ramps, and multi-level portals until lifted and grounded onto `NavScene` surfaces, and (2) independent per-avatar stochastic generation can introduce 3D body-capsule wall grazes, inter-avatar collisions, or root drift that only a joint all-`N` 3D skeleton audit paired with localized single-window retake recovery can catch and repair without regenerating unaffected avatars. Completing Stages 4 and 5 finishes `gen-crowds` v0.1's end-to-end 5-stage offline architecture before wiring external GPU services such as DSGen's multi-GPU Kimodo service.

## What Changes

- Introduce **Stage 4: 3D Scene Grounding & Contact Adaptation** (`gen_crowds.ground`):
  - Define a pluggable, model-blind `GroundingBackend` protocol (`ground_track(...)`) and top-level `ground_animated_crowd()` / `ground_skeleton_track()` orchestrators so host applications (such as DSGen's SOMA sequence-IK fitter) can plug in rig-specific IK while `gen-crowds` core stays 100% rig- and FK-agnostic.
  - Ship a deterministic, CPU-only default `NavSceneVerticalGrounder` that lifts planar or vertically drifted `SkeletonTrack`s onto exact 3D `NavScene` polygon elevations and off-mesh `Portal` bridge ramps, aligns stance feet smoothly (preserving already-grounded tracks as an exact stationary point), applies optional bounded slope foot-differential adjustment along `parent_indices`, preserves optional native rotations/artifact refs losslessly, and emits a `Stage4GroundingReport` plus recomputed `AnimatedCrowd` SHA-256 fingerprint.
- Introduce **Stage 5: Joint 3D Crowd Audit & Selective Retake Loop** (`gen_crowds.verify`):
  - Provide `audit_animated_crowd(scene, episode, crowd, *, config=None) -> Stage5CrowdAudit` auditing the actual grounded 3D skeletons jointly across all `N` avatars purely via `joint_world_positions_xyz` and `SkeletonSemantics` (`hips`, `head`, `left_foot`, `right_foot`, `torso_radius_m`, `body_capsules`): 3D wall/obstacle clearance against `NavScene` BVH, exact 3D segment-to-segment capsule clearance across all `N*(N-1)/2` avatar pairs, root tracking error against Stage 2 `drift_budgets_m`, and ground contact fidelity, attributing every violation back to its exact `(avatar_id, window_index)`.
  - Provide canonical schema-v1 JSON persistence (`save_crowd_audit` / `load_crowd_audit`) with SHA-256 verification for `Stage5CrowdAudit`.
  - Provide `verify_and_recover_crowd(scene, episode, crowd, generator, ...)` executing a deterministic, bounded `ground -> audit -> localize -> retake -> re-ground -> re-audit` loop that invokes `synthesize_window_retake` only on failing `(avatar_id, window_index)` targets (escalating to `tightness_override="strict"` and deterministic re-seeding, choosing the drifting culprit first on pairwise conflicts, keeping monotonic best-effort improvements, leaving unaffected `N - 1` avatars untouched, and reporting honest pass/fail outcomes with full `RetakeAttemptRecord` provenance).
- Export all Stage 4 and Stage 5 public APIs additively from `src/gen_crowds/__init__.py`, document the complete 5-stage pipeline and grounding/audit contracts in `docs/stage4-stage5-grounding-verify.md`, and add comprehensive unit and end-to-end integration tests (including planar ramp lifting, synthetic-drift 3D collision detection, and automated selective retake convergence on CPU).

## Capabilities

### New Capabilities
- `skeleton-scene-grounding`: Model-blind Stage 4 3D scene grounding and stance-foot contact adaptation lifting planar or drifted `SkeletonTrack`s onto 3D `NavScene` surfaces and portal ramps via a pluggable `GroundingBackend` protocol and built-in CPU `NavSceneVerticalGrounder`, with `Stage4GroundingReport` diagnostics.
- `crowd-3d-audit`: Joint Stage 5 all-`N` 3D skeleton auditing over `SkeletonSemantics` and body capsules covering 3D scene wall/obstacle clearance, all-pairs 3D capsule separation, Stage 2 root-tracking drift, and ground contact quality with window-attributed violations and canonical schema-v1 JSON persistence.
- `selective-retake-recovery`: Bounded deterministic Stage 5 recovery loop (`verify_and_recover_crowd`) that localizes failing `(avatar_id, window_index)` windows from `Stage5CrowdAudit`, invokes `synthesize_window_retake` and selective re-grounding without regenerating unaffected avatars, and returns a verified or honestly diagnosed `VerifiedCrowdResult`.

### Modified Capabilities
<!-- No Stage 1, Stage 2, or Stage 3 requirement changes; all existing APIs and fingerprints remain backwards-compatible. -->

## Impact

- **New Python packages inside `gen-crowds`:** `src/gen_crowds/ground/` (Stage 4 grounding protocol, `NavSceneVerticalGrounder`, `GroundingConfig`, `Stage4GroundingReport`, `GroundingResult`) and `src/gen_crowds/verify/` (Stage 5 capsule geometry, `audit_animated_crowd`, `Stage5CrowdAudit`, JSON v1 audit IO, `verify_and_recover_crowd`, `VerifiedCrowdResult`).
- **Top-level exports:** Additive exports in `src/gen_crowds/__init__.py`; zero breaking changes to Stages 1–3.
- **Dependencies:** Zero new runtime dependencies (`numpy` + Python stdlib + compiled C++20 `NavScene` BVH queries only); `gen-crowds` remains Apache-2.0, CPU-only, and strictly free of PyTorch, CUDA, Kimodo, SOMA, or PyMomentum.
- **Downstream DSGen readiness:** Completes all 5 stages of `gen-crowds` v0.1 so DSGen's upcoming Kimodo adapter (`18.184-jump`) flows immediately through grounded 3D ramp adaptation and automated 3D body-capsule collision retakes, with an explicit `GroundingBackend` hook for optional SOMA-78 sequence-IK integration.
