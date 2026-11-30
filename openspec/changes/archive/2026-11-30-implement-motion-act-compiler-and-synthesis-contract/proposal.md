# Proposal

## Why

Stage 1 of `gen-crowds` now produces fast, deterministic, multi-agent `SimulationTrace` trajectories across complex 3D `NavScene` worlds, but forwarding raw reactive traces directly into neural skeleton motion models fails due to short reactive span fragmentation (such as `0.2 s` micro-splits on gaze or doorway boundaries), steering curvature jitter, uniform over-constraining in open space, and multi-second episode horizon limits. Bridging Stage 1 to skeleton animation requires designing **Stage 2 (Motion-Act Compiler)** and **Stage 3 (Model-Blind Motion Synthesis Contract & Orchestrator)** together so that `CrowdEpisode`, `MotionBackendCapabilities`, `MotionGenerator`, and `SkeletonTrack` form one coherent, model-agnostic contract—allowing external services (such as DSGen's multi-GPU Kimodo service) to plug in via thin adapters without `gen-crowds` ever knowing the underlying motion model or skeleton forward kinematics.

## What Changes

- Introduce a **Stage 2 Motion-Act Compiler** (`gen_crowds.compile`) that transforms a Stage 1 `SimulationTrace`, its `NavScene`, and a declarative `MotionBackendCapabilities` profile into a generator-ready, Z-up `CrowdEpisode` containing:
  - Hindsight-coalesced semantic `MotionAct` records that absorb sub-threshold micro-chatter and tiny gaze-position jitter into decisive multi-second acts without emitting model-specific prompt prose.
  - Clearance-verified kinematic fairing that smooths acceleration, braking, heading rates, and speed-coupled curvature while re-verifying continuous obstacle and all-pairs separation against `NavScene`, rolling back locally wherever fairing would degrade clearance.
  - Risk-adaptive neutral `ConstraintSample` schedules (`"loose"`, `"moderate"`, `"strict"`) paired with explicit `drift_budget_m` values derived from local wall clearance, nearest-neighbor proximity, bottleneck/portal proximity, and stationary dwell marks.
  - Seam-aware `MotionWindow` segmentation preferring low-velocity stationary holds (`"stationary_hold"`) and falling back to steady-walk overlaps (`"overlap_walk"`) whenever an episode exceeds `capabilities.max_window_duration_s`.
  - A `Stage2Audit` report comparing pre- vs. post-compilation clearance and kinematic compliance, plus canonical schema-v1 JSON serialization (`save_crowd_episode` / `load_crowd_episode`) with SHA-256 fingerprinting.
- Introduce a **Stage 3 Model-Blind Motion Synthesis Contract** (`gen_crowds.motion`) defining pure-data serializable contracts and a Python `Protocol` with canonical schema-v1 JSON codecs:
  - `MotionBackendCapabilities` (pure data declaring window bounds, minimum act duration, supported neutral constraints, kinematic envelope, continuation mode, drift margin, concurrency limit, and output FPS).
  - `MotionWindowRequest`, `PoseSnapshot`, `SkeletonSemantics`, `SkeletonTrack`, `WindowProvenance`, and `AnimatedCrowd` keeping `gen-crowds` strictly in Z-up metres while carrying optional native rotation/metadata passthrough for external skinning/renderers.
  - `MotionGenerator` Protocol (`capabilities() -> MotionBackendCapabilities`, `generate_window(request: MotionWindowRequest) -> SkeletonTrack`, optional batch/concurrent execution).
- Introduce a **Stage 3 Synthesis Orchestrator & Built-In Zero-GPU Preview Backend** (`synthesize_crowd_motion`, `synthesize_window_retake`, `KinematicPreviewGenerator`):
  - Orchestrates per-avatar window execution across sequential `"seed_keyframe"` continuation or parallel `"overlap_blend"` / `"none"` modes with bounded worker concurrency (`max_concurrency`), deterministic per-window seed derivation, window stitching, and targeted single-window replacement hooks ready for Stage 5 selective retakes.
  - Ships a deterministic, CPU-only, zero-GPU `KinematicPreviewGenerator` that synthesizes a lightweight articulated humanoid `SkeletonTrack` (with `SkeletonSemantics` for hips, head, shoulders, hands, knees, and feet) directly from `MotionWindowRequest` for fast CI, contract conformance tests, and 3D skeleton visualization.
- Update public exports in `src/gen_crowds/__init__.py`, add comprehensive unit and integration tests (including end-to-end Vinyl/Bandstand Stage 1 -> Stage 2 -> Stage 3 tests and mock external-service adapter contract tests), and document the Stage 2/3 APIs and external adapter contract.

## Capabilities

### New Capabilities
- `motion-act-compilation`: Offline Stage 2 editorial compilation of Stage 1 `SimulationTrace` records into clearance-verified, capability-aware `CrowdEpisode` bundles with coalesced `MotionAct`s, risk-adaptive neutral constraints, seam-aware windows, `Stage2Audit`, and canonical JSON v1 persistence.
- `motion-synthesis-contract`: Model-blind Stage 3 contract types (`MotionBackendCapabilities`, `MotionWindowRequest`, `PoseSnapshot`, `SkeletonSemantics`, `SkeletonTrack`, `AnimatedCrowd`, `MotionGenerator` Protocol) and canonical schema-v1 JSON codecs with SHA-256 provenance independent of any specific neural motion model or skeleton FK library.
- `crowd-motion-synthesis`: Stage 3 multi-avatar motion synthesis orchestrator supporting bounded concurrent dispatch, multi-window seam stitching (`seed_keyframe` and `overlap_blend`), targeted single-window retakes, and a deterministic zero-GPU `KinematicPreviewGenerator` reference backend.

### Modified Capabilities
<!-- No Stage 1 requirement changes; all existing Stage 1 specs and trace fingerprints remain backwards-compatible. -->

## Impact

- **New Python packages inside `gen-crowds`:** `src/gen_crowds/compile/` (Stage 2 compiler, fairing, risk-adaptive constraints, windowing, JSON v1 IO) and `src/gen_crowds/motion/` (Stage 3 contracts, `MotionGenerator` Protocol, orchestrator, stitching, `KinematicPreviewGenerator`, JSON v1 IO).
- **Top-level exports:** Additive exports in `src/gen_crowds/__init__.py`; zero breaking changes to Stage 1 APIs or trace fingerprints.
- **Dependencies:** Zero new runtime dependencies (`numpy` + Python stdlib only); `gen-crowds` remains Apache-2.0, CPU-only, and completely free of PyTorch, CUDA, Kimodo, SOMA, or HTTP-server dependencies.
- **Downstream DSGen integration readiness:** External adapters in `realworks/main` (such as a thin Kimodo adapter targeting the existing `18.184-jump` GPU `0,1,2` service) can implement `gen_crowds.MotionGenerator` directly against these frozen contracts in a subsequent DSGen-side change.
