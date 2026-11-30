# Tasks

## 1. Stage 3 Model-Blind Contracts & Capabilities Foundation

- [x] 1.1 Implement `MotionBackendCapabilities` and neutral contract dataclasses (`PoseSnapshot`, `MotionWindowRequest`, `SkeletonSemantics`, `SkeletonTrack`, `WindowProvenance`, `AnimatedCrowd`, `MotionGenerator` Protocol) under `src/gen_crowds/motion/` with strict shape, finiteness, hierarchy-acyclicity, and enum validation; verify with `pixi run --locked python -I -m unittest discover -s tests/unit -p test_motion_contracts.py -v` covering both 15-joint and 77-joint topologies plus invalid input rejections
- [x] 1.2 Implement canonical schema-v1 JSON codecs and SHA-256 fingerprinting (`src/gen_crowds/motion/io.py`) for `MotionBackendCapabilities`, `MotionWindowRequest`, `SkeletonTrack`, and `AnimatedCrowd` (reusing the `1e-9` float-normalization convention from `scene/io.py`), and verify lossless round-trip and tamper-rejection unit tests in `tests/unit/test_motion_contracts.py`

## 2. Stage 2 Motion-Act Compiler (`gen_crowds.compile`)

- [x] 2.1 Implement Stage 2 episode dataclasses (`CompilerConfig`, `MotionAct`, `ConstraintSample`, `WindowSeam`, `MotionWindow`, `CompiledAvatarTrack`, `Stage2Audit`, `CrowdEpisode`) and hindsight span coalescing (`src/gen_crowds/compile/coalesce.py`) that merges sub-threshold gaze-jitter splits and non-urgent gait flickers while preserving `"yield"`, `"queue"`, and cross-surface portal spans; verify with unit tests in `tests/unit/test_motion_act_compiler.py`
- [x] 2.2 Implement clearance-verified trajectory & heading fairing (`src/gen_crowds/compile/fairing.py`) with stationary anchoring, portal isolation, kinematic accel/decel/yaw bounds, and `NavScene` BVH + all-pairs binary-backoff rollback; verify in `tests/unit/test_motion_act_compiler.py` that zig-zagged obstacle turns become smoother without reducing wall or pairwise clearance below the Stage 1 floor and that forced encroachments trigger local rollback counted in `Stage2Audit.fairing_rollbacks`
- [x] 2.3 Implement risk-adaptive neutral constraint sampling (`src/gen_crowds/compile/constraints.py`) and seam-aware window segmentation (`src/gen_crowds/compile/windowing.py`) supporting `"loose"`/`"moderate"`/`"strict"` tiers, `stationary_hold` preference, and `overlap_walk` fallback; verify sparse open-space vs. dense bottleneck/dwell sampling and `<= max_window_duration_s` windowing in `tests/unit/test_motion_act_compiler.py`
- [x] 2.4 Assemble `compile_crowd_episode()` (`src/gen_crowds/compile/compiler.py`) and canonical schema-v1 JSON persistence (`src/gen_crowds/compile/io.py`: `save_crowd_episode` / `load_crowd_episode` with SHA-256 verification), and verify end-to-end Stage 2 compilation, audit metrics, determinism, and JSON round-trip / tamper rejection in `tests/unit/test_motion_act_compiler.py`

## 3. Stage 3 Synthesis Orchestrator, Stitching & Zero-GPU Preview Backend

- [x] 3.1 Implement multi-window seam stitching (`src/gen_crowds/motion/stitch.py`) supporting C1 cosine overlap blending on joint world positions, root positions, shortest-arc yaw headings, and compatible `"quat_wxyz"`/`"axis_angle"` local rotations, plus `"seed_keyframe"` / `"none"` concatenation and seam continuity diagnostics; verify smooth overlap continuity and rotation interpolation in `tests/unit/test_motion_synthesis.py`
- [x] 3.2 Implement `synthesize_crowd_motion()` and `synthesize_window_retake()` (`src/gen_crowds/motion/orchestrator.py`) with deterministic SHA-256 per-window seeds, bounded `ThreadPoolExecutor` concurrency (`max_concurrency`), sequential per-avatar `"seed_keyframe"` handoff, and isolated single-window retakes; verify in `tests/unit/test_motion_synthesis.py` that `max_workers=1` and `max_workers=3` match bit-for-bit, `seed_keyframe` forwards tail `PoseSnapshot`s, and retakes invoke the generator only for the targeted avatar/window
- [x] 3.3 Implement deterministic zero-GPU `KinematicPreviewGenerator` (`src/gen_crowds/motion/preview.py`) producing an articulated 15-joint Z-up humanoid with `SkeletonSemantics`, stride/arm-swing cycles, gaze-aligned head rotation, grounded stance feet, and optional `synthetic_drift_m`; verify stride kinematics, determinism, and JSON round-trips in `tests/unit/test_motion_synthesis.py`
- [x] 3.4 Export public Stage 2 and Stage 3 APIs from `src/gen_crowds/__init__.py` and document the Stage 2 compiler, Stage 3 model-blind synthesis contract, and external adapter boundary in `docs/stage2-stage3-motion.md` (linked from `docs/README.md` and `README.md`); verify documented quickstart code runs cleanly under `pixi run --locked python`

## 4. End-to-End Integration & Full Suite Verification

- [x] 4.1 Add integration suite `tests/integration/test_stage2_stage3_pipeline.py` exercising Stage 1 (`powerlaw` + `DeterministicPortalArbiter` + `GoalQueueMind`/`UtilityRoamMind`/`CompanionMind`) -> Stage 2 (`compile_crowd_episode`) -> Stage 3 (`synthesize_crowd_motion` + `synthesize_window_retake`) across multi-level portal, narrow bottleneck, and capacity-1 queue fixtures using both `KinematicPreviewGenerator` and a mock 77-joint multi-worker (`max_concurrency=3`, `seed_keyframe` & `overlap_blend`) external service adapter; verify with `pixi run --locked python -I -m unittest discover -s tests/integration -p test_stage2_stage3_pipeline.py -v`
- [x] 4.2 Run full C++ and Python test suites (`pixi run --locked test`) and confirm all Stage 1, Stage 2, and Stage 3 unit, integration, and C++ CTest checks pass with zero regressions and zero new external runtime dependencies

## Workflow follow-up

- Review and apply this change once ready (`openspec-apply-change`).
- Sync delta specs and archive this change after implementation and verification complete (`openspec-archive-change`).
- Build the thin DSGen Kimodo adapter in `realworks/main` targeting `18.184-jump` (GPUs 0, 1, 2) against the frozen Stage 3 `MotionGenerator` contract in a subsequent DSGen-side change.
