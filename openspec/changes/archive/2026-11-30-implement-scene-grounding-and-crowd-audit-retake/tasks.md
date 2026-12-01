# Tasks

## 1. Stage 4 3D Scene Grounding & Contact Adaptation (`gen_crowds.ground`)

- [x] 1.1 Implement Stage 4 grounding dataclasses (`GroundingConfig`, `AvatarGroundingReport`, `GroundedTrackResult`, `Stage4GroundingReport`, `GroundingResult`) and runtime-checkable `GroundingBackend` protocol under `src/gen_crowds/ground/` with strict parameter validation; verify config validation and custom `GroundingBackend` protocol conformance in `tests/unit/test_scene_grounding.py`
- [x] 1.2 Implement `NavSceneVerticalGrounder` (`src/gen_crowds/ground/vertical.py`) and `ground_skeleton_track()` / `ground_animated_crowd()` orchestrators (`src/gen_crowds/ground/grounder.py`) supporting walkable `NavScene.locate_surface` elevation, active off-mesh `Portal` bridge elevation, stance-floor vertical lifting (stationary point on already-grounded tracks), bounded slope foot-differential adjustment along `parent_indices`, passthrough preservation of native rotations/`artifact_refs`, and recomputed `AnimatedCrowd` SHA-256 fingerprints; verify planar ramp lift (`z=0 -> 1.20 m`), sloped surface foot contact, stationary-point invariance, unsupported-frame reporting, and custom backend rejection on mismatched tracks with `pixi run --locked python -I -m unittest discover -s tests/unit -p test_scene_grounding.py -v`

## 2. Stage 5 Joint 3D Crowd Audit (`gen_crowds.verify`)

- [x] 2.1 Implement vectorized 3D segment-to-segment capsule distance geometry (`src/gen_crowds/verify/geometry.py`) handling general skew, parallel, intersecting, and degenerate zero-length segments without division-by-zero, plus Stage 5 audit/retake dataclasses (`AuditConfig`, `RetakeConfig`, `AuditViolation`, `AvatarAuditSummary`, `Stage5CrowdAudit`, `RetakeAttemptRecord`, `VerifiedCrowdResult`) in `src/gen_crowds/verify/types.py`; verify exact analytic segment/capsule distances and invalid config rejections in `tests/unit/test_crowd_verify.py`
- [x] 2.2 Implement `audit_animated_crowd()` (`src/gen_crowds/verify/audit.py`) auditing 3D scene wall/obstacle clearance over `SkeletonSemantics` (`hips` + `body_capsules`), all-pairs `N * (N - 1) / 2` 3D body-capsule separation with vertical broad-phase isolation, Stage 2 root-tracking drift against `drift_budgets_m`, and 3D ground contact quality with exact `(avatar_id, window_index)` violation attribution; verify wall graze detection, same-level collision vs. stacked-mezzanine separation, root drift, floating/penetrating feet, and window attribution in `tests/unit/test_crowd_verify.py`
- [x] 2.3 Implement canonical schema-v1 JSON persistence and SHA-256 verification (`src/gen_crowds/verify/io.py`: `save_crowd_audit` / `load_crowd_audit` / `compute_crowd_audit_fingerprint`) reusing `scene/io.py`'s `1e-9` float-normalization convention; verify lossless round-trips and numeric tamper rejection in `tests/unit/test_crowd_verify.py`

## 3. Stage 5 Selective Retake Recovery, Exports & Documentation

- [x] 3.1 Implement `verify_and_recover_crowd()` (`src/gen_crowds/verify/retake.py`) running bounded `ground -> audit -> localize -> synthesize_window_retake -> re-ground -> re-audit` rounds with deterministic drift-based pairwise culprit selection, `tightness_override="strict"` escalation, monotonic `keep_best` acceptance, strict isolation of unaffected `N - 1` avatars, and honest `passed=False` reporting on budget exhaustion; verify zero-retake pass-through, culprit prioritization, worse-candidate rejection, single-avatar retake isolation, and budget exhaustion with `pixi run --locked python -I -m unittest discover -s tests/unit -p test_crowd_verify.py -v`
- [x] 3.2 Export all public Stage 4 and Stage 5 APIs additively from `src/gen_crowds/__init__.py` and document the Stage 4 grounding protocol and Stage 5 joint 3D audit/retake loop in `docs/stage4-stage5-grounding-verify.md` (linked from `docs/README.md` and `README.md`); verify the documented 5-stage quickstart runs cleanly under `pixi run --locked python`

## 4. End-to-End 5-Stage Integration & Full Suite Verification

- [x] 4.1 Add integration suite `tests/integration/test_stage4_stage5_pipeline.py` exercising the complete 5-stage pipeline (`Simulation` -> `compile_crowd_episode` -> `synthesize_crowd_motion` -> `ground_animated_crowd` -> `audit_animated_crowd` & `verify_and_recover_crowd`) across a sloped multi-level ramp + narrow bottleneck + obstacle scene using (a) a planar `z=0` mock 77-joint backend lifted onto 3D ramps/mezzanines, (b) `KinematicPreviewGenerator(synthetic_drift_m=...)` injecting a localized 3D collision resolved automatically via selective retake without touching unaffected avatars, and (c) a zero-model-leakage source guard confirming `ground/` and `verify/` contain no model/GPU/FK-library references; verify with `pixi run --locked python -I -m unittest discover -s tests/integration -p test_stage4_stage5_pipeline.py -v`
- [x] 4.2 Run the full C++ and Python verification suites (`pixi run --locked test`) and confirm all C++ CTest and Stage 1–5 Python unit and integration tests pass with zero regressions and zero new external runtime dependencies

## Workflow follow-up

- Review and apply this change once ready (`openspec-apply-change`).
- Sync delta specs and archive this change after implementation and verification complete (`openspec-archive-change`).
- Build the thin DSGen Kimodo adapter in `realworks/main` targeting `18.184-jump` (GPUs `0, 1, 2`) against the completed 5-stage `gen-crowds` v0.1 pipeline and run empirical `KQ-2` verification.
