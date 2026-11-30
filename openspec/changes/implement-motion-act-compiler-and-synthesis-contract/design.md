# Design

## Context

Stage 1 (`gen_crowds.scene`, `gen_crowds.prep`, `gen_crowds.sim`) is complete and produces deterministic `SimulationTrace` records backed by a C++20 `NavWorld` BVH and `WorldStepper`. As outlined in `proposal.md`, Stage 2 (Motion-Act Compiler) and Stage 3 (Model-Blind Motion Synthesis Contract & Orchestrator) are designed together so the compiler output (`CrowdEpisode`) and synthesis input/output (`MotionWindowRequest`, `SkeletonTrack`, `AnimatedCrowd`) share one coherent, strictly model-agnostic contract.

Key repository constraints that shape this design:
- `gen-crowds` must remain Apache-2.0, CPU-only, and lightweight (`numpy` + Python stdlib only for Python layers; no PyTorch, CUDA, Kimodo, SOMA, or HTTP-server dependencies).
- Coordinate convention across every Stage 1, Stage 2, and Stage 3 core type is strictly right-handed Z-up metres (`NAVSCENE_FRAME = "right-handed-z-up"`, `NAVSCENE_UNITS = "meters"`).
- Canonical JSON v1 persistence (`1e-9` float rounding, `-0.0 -> 0.0`, sorted keys, compact UTF-8, SHA-256 `fingerprint`) established in `src/gen_crowds/scene/io.py` is reused for `CrowdEpisode`, `MotionBackendCapabilities`, `MotionWindowRequest`, `SkeletonTrack`, and `AnimatedCrowd`.
- External motion services (including DSGen's existing multi-GPU Kimodo service on `18.184-jump` with 3 concurrent GPU workers) sit strictly outside `gen-crowds` behind the `MotionGenerator` protocol and canonical JSON contract.

## Goals / Non-Goals

**Goals:**
- Provide an end-to-end deterministic `Stage 1 (SimulationTrace) -> Stage 2 (CrowdEpisode) -> Stage 3 (AnimatedCrowd)` pipeline runnable entirely on CPU with zero GPU dependencies.
- Keep `gen-crowds` 100% blind to specific motion models, text prompt templates, Y-up/Z-up backend quirks, and rig-specific forward kinematics (SOMA-77, SMPL-X, Mixamo).
- Guarantee that Stage 2 editorial fairing never degrades continuous wall clearance or same-level pairwise separation below the Stage 1 clearance floor.
- Support both parallel multi-worker synthesis (`overlap_blend` / independent avatars up to `max_concurrency`) and sequential pose-seeded window continuation (`seed_keyframe`) with bit-for-bit deterministic output regardless of thread scheduling.
- Expose a first-class targeted single-window retake primitive (`synthesize_window_retake`) ready for Stage 5 joint 3D skeleton verification without changing Stage 2/3 contracts later.

**Non-Goals:**
- Implementing a Kimodo HTTP client, SOMA-77 joint tables, or prompt text templates inside `gen-crowds` (those belong in a thin DSGen adapter inside `realworks/main`).
- Implementing Stage 4 3D terrain contact/IK adaptation or Stage 5 joint 3D skeleton collision auditing and automatic retake loops (this design provides the exact `SkeletonTrack`, `SkeletonSemantics`, and `synthesize_window_retake` primitives they build on).
- Adding C++ extensions for Stage 2/3 (NumPy array operations + existing C++ `NavScene` BVH queries run in a few milliseconds per 24 s crowd episode and keep implementation simple).

## Architecture Overview

```text
  SimulationTrace + NavScene + MotionBackendCapabilities
                          |
                          v
+-----------------------------------------------------------------------+
| src/gen_crowds/compile/  (Stage 2: Motion-Act Compiler)               |
|  1. coalesce.py    : Hindsight span cleanup -> MotionAct[]            |
|  2. fairing.py     : Clearance-verified trajectory & heading fairing  |
|  3. constraints.py : Risk tiers (loose/moderate/strict) & subsampling |
|  4. windowing.py   : Stationary-hold / overlap-walk window splitting  |
|  5. compiler.py    : compile_crowd_episode() + Stage2Audit            |
|  6. io.py          : CrowdEpisode schema-v1 JSON + SHA-256            |
+-----------------------------------------------------------------------+
                          |
                          v  CrowdEpisode (pure Z-up neutral contract)
+-----------------------------------------------------------------------+
| src/gen_crowds/motion/   (Stage 3: Model-Blind Synthesis & Preview)   |
|  1. capabilities.py: MotionBackendCapabilities (pure data)            |
|  2. contracts.py   : MotionWindowRequest, PoseSnapshot,               |
|                      SkeletonSemantics, SkeletonTrack,                |
|                      WindowProvenance, AnimatedCrowd                  |
|  3. protocol.py    : runtime_checkable MotionGenerator Protocol       |
|  4. stitch.py      : C1 cosine overlap blend & keyframe stitching     |
|  5. orchestrator.py: synthesize_crowd_motion() +                      |
|                      synthesize_window_retake() (bounded concurrency) |
|  6. preview.py     : KinematicPreviewGenerator (15-joint CPU rig)     |
|  7. io.py          : Contract schema-v1 JSON + SHA-256                |
+-----------------------------------------------------------------------+
                          |
                          v  AnimatedCrowd (ready for Stage 4 & Stage 5)
```

## Decisions

### Decision 1: Capability-driven, model-blind contract (`MotionBackendCapabilities`)

Stage 2 takes a pure-data `MotionBackendCapabilities` object (with a sensible generic default `MotionBackendCapabilities.default()` when compiling standalone). Every generator-dependent choice in Stage 2—window length (`max_window_duration_s`, `min_window_duration_s`), minimum act duration (`min_act_duration_s`), kinematic bounds (`max_accel_mps2`, `max_decel_mps2`, `max_yaw_rate_rad_s`), expected root drift buffer (`expected_drift_margin_m`), seam overlap (`overlap_duration_s`), and continuation capability (`continuation_mode`)—is read from this object.

*Alternatives considered:* Hardcoding Kimodo-specific defaults or taking a `backend="kimodo"` enum in Stage 2. Rejected because it would couple `gen-crowds` to one model's current limits and break modularity when swapping motion services.

### Decision 2: Hindsight span coalescing rules (`compile/coalesce.py`)

Stage 1 traces on real scenes (such as `0004-vinyl-listening-bar` and `0022-bandstand-rehearsal-square`) exhibit two real fragmentation patterns: (a) consecutive `"interact"` spans split every `0.2 s` when `gaze_target_xyz` drifts by millimetres while a companion's leader settles, and (b) brief `0.2–0.6 s` non-urgent gait flickers or transitional `"hold"` ticks.

Coalescing runs three deterministic passes per avatar:
1. **Gaze-jitter normalization & adjacent merge:** Two consecutive spans with matching `(mode, gait, action_tag, goal_id, interaction_peer_id, portal_id, bottleneck_id)` whose `gaze_target_xyz` differ by `<= gaze_merge_tolerance_m` (default `0.20 m`) merge into one span with the duration-weighted average gaze target.
2. **Short non-urgent absorption:** Any span shorter than `min_act_duration_s` whose mode is not protected (`"yield"`, `"queue"`, or non-null `portal_id`) is absorbed into its most compatible neighbor (preferring same `mode`, else longer adjacent neighbor). Protected safety/portal spans are merged only with an immediately adjacent span sharing the same `(mode, portal_id, bottleneck_id)`.
3. **MotionAct summary emission:** Each final span becomes a `MotionAct` with deterministic `act_id` (`f"{avatar_id}-act-{idx}"`), `mean_speed_mps`, `peak_speed_mps` computed over the compiled trajectory window, and structured `style_tags` (no English prompt prose).

*Alternatives considered:* Dropping short `"yield"` spans below `1.5 s`. Rejected because doorway right-of-way yields are safety-critical and must remain visible to motion adapters and auditors; only same-bottleneck adjacent yield fragments merge.

### Decision 3: Clearance-verified trajectory fairing with local rollback (`compile/fairing.py`)

DSGen's earlier obstacle-blind cubic B-spline smoother violated obstacle clearance around corners. To guarantee clearance safety without introducing heavy nonlinear optimization dependencies:
1. **Stationary anchoring:** Frames inside stationary acts (`"hold"`, `"interact"`, `"queue"`, `"yield"` with mean speed `< 0.08 m/s`) lock XY position smoothly onto their dwell anchor while allowing yaw heading to rotate cleanly toward `gaze_target_xyz` (bounded by `max_yaw_rate_rad_s`).
2. **Portal-segment isolation:** Frames inside `"off_mesh_link"` portals (`active_portal_ids[t] is not None`) keep their exact interpolated bridge trajectory and are never horizontally displaced off the bridge.
3. **Iterative Savitzky-Golay / zero-phase moving-window Gaussian fairing + kinematic velocity/yaw clamp:** On each contiguous free-locomotion segment on a single `ConvexNavSurface`, apply a small zero-phase Gaussian smoothing kernel (`sigma_s` configurable, default `0.20 s`, endpoints pinned) followed by forward-backward speed/accel/decel clamping against `capabilities.max_accel_mps2` / `max_decel_mps2` and heading slew-rate clamping (`max_yaw_rate_rad_s`). Ground every faired XY point back onto `NavScene.locate_surface` for exact elevation `z` and exact `wall_clearance_m`.
4. **Per-segment clearance verification & binary-backoff rollback:** For every smoothed segment, verify:
   - Exact `NavScene` point and sub-segment wall clearance at every frame `t` satisfies `new_wall_clr[t] >= min(raw_wall_clr[t], target_wall_clr) - 1e-3` (and stays strictly on-surface `>= 0.0`).
   - Across all avatar pairs `(a, b)` within `vertical_tolerance_m`, pairwise center distance satisfies `new_pair_dist[t] >= min(raw_pair_dist[t], r_plan_a + r_plan_b) - 1e-3`.
   - If any frame in a local conflict window fails, attenuate smoothing weight `alpha` in that window by `0.5` (`alpha = 0.5 -> 0.25 -> 0.0`) up to `max_backoff_steps = 4` (guaranteeing exact safe fallback at `alpha = 0.0`) and increment `Stage2Audit.fairing_rollbacks`.

*Alternatives considered:* Global QP / spline optimization with linear obstacle half-planes. Rejected for v0.1 because zero-phase fairing with local `NavScene` BVH binary-backoff rollback guarantees exact non-convex boundary safety, requires zero external QP solvers (`p3`), preserves exact deterministic runtime (`< 15 ms`), and strictly improves or preserves Stage 1 clearance everywhere.

### Decision 4: Risk-adaptive neutral constraint sampling (`compile/constraints.py`)

For each frame `t` of avatar `a` (with `body_radius_m`, `expected_drift = capabilities.expected_drift_margin_m`):
- Compute available radial margin `slack_wall = wall_clearance[t] - body_radius_m` and `slack_pair = 0.5 * (nearest_neighbor[t] - 2 * body_radius_m)` (where finite), yielding `local_slack = min(slack_wall, slack_pair)`.
- Classify tightness tier:
  - **`"strict"`**: `local_slack <= expected_drift + 0.12 m`, OR active `portal_id` / `bottleneck_id`, OR stationary `"interact"`/`"yield"`/`"queue"` anchor, OR high turn curvature (`|yaw_rate| > 0.75 rad/s`). Sampling interval: `strict_stride_s` (default `0.25 s`), `drift_budget_m = max(0.0, min(expected_drift, local_slack))`, `constrain_heading = True`.
  - **`"moderate"`**: `expected_drift + 0.12 m < local_slack <= expected_drift + 0.45 m`. Sampling interval: `moderate_stride_s` (default `0.60 s`), `drift_budget_m = min(0.20, local_slack)`, `constrain_heading = False` (unless gazing).
  - **`"loose"`**: `local_slack > expected_drift + 0.45 m` in open walking space. Sampling interval: `loose_stride_s` (default `1.20 s`), `drift_budget_m = min(0.35, local_slack)`, `constrain_heading = False`.
- Always include exact window start/end frames and act-transition frames so every window is bounded cleanly. External adapters (like DSGen's Kimodo adapter) directly translate `ConstraintSample` arrays into sparse/dense `root2d` `frame_indices`, `smooth_root_2d`, and `global_root_heading` without Stage 2 knowing Kimodo's JSON format.

### Decision 5: Seam-aware window segmentation (`compile/windowing.py`)

Given `max_win = capabilities.max_window_duration_s` and `min_win = capabilities.min_window_duration_s`:
- If `max_win is None` or `episode_duration_s <= max_win`, emit a single `MotionWindow` covering `[0, T-1]` with `entry_seam = None`, `exit_seam = None`.
- Otherwise, advance greedily from `cursor_s`:
  - Search inside `[cursor_s + min_win, cursor_s + max_win]` for the best **stationary hold midpoint** (inside an `"interact"`, `"hold"`, `"queue"`, or `"yield"` act with duration `>= 1.0 s`, prioritizing longest remaining slack closest to `0.75 * max_win`, avoiding leaving a tail shorter than `min_win`). If found, cut cleanly at that midpoint with `WindowSeam(kind="stationary_hold", overlap_s=0.0, requires_pose_continuation=(capabilities.continuation_mode == "seed_keyframe"))`.
  - If no stationary hold exists in range, pick the lowest-curvature walking frame near `cursor_s + max_win - overlap_s` and cut with `WindowSeam(kind="overlap_walk", overlap_s=capabilities.overlap_duration_s, requires_pose_continuation=(capabilities.continuation_mode == "seed_keyframe"))`, so the next window starts at `cut_s - overlap_s` (or at `cut_s` with `initial_pose` when `continuation_mode == "seed_keyframe"` and `overlap_duration_s == 0.0`).

### Decision 6: Topology-agnostic `SkeletonTrack` with required 3D world joints (`motion/contracts.py`)

Every `SkeletonTrack` requires:
- `joint_world_positions_xyz`: immutable `float64` array of shape `(T, J, 3)` in right-handed Z-up metres.
- `root_positions_xyz`: `(T, 3)` and `root_headings_rad`: `(T,)` in Z-up metres/radians.
- `joint_names: tuple[str, ...]`, `parent_indices: tuple[int, ...]` (`-1` for root; validated acyclic), and `semantics: SkeletonSemantics` (`hips`, `head`, `left_foot`, `right_foot`, optional `left_hand`, `right_hand`, `torso_radius_m`, `body_capsules: tuple[tuple[int, int, float], ...]`).
- Optional lossless passthrough fields: `local_joint_rotations: NDArray[np.float64] | None`, `rotation_format: Literal["axis_angle", "quat_wxyz", "rotmat"] | None`, `rest_offsets_xyz: NDArray[np.float64] | None`, `artifact_refs: Mapping[str, str]`, and `backend_metadata: Mapping[str, Any]`.

*Rationale:* Downstream Stage 4 (foot/pelvis terrain grounding) and Stage 5 (joint 3D wall & pairwise body-capsule collision auditing) operate purely on `joint_world_positions_xyz` + `SkeletonSemantics` without `gen-crowds` ever needing SOMA-77 or SMPL-X forward kinematics, while external renderers (e.g., Blender SOMA skinning) retain full native rotations and artifact UUIDs losslessly.

### Decision 7: Deterministic orchestration, concurrency, stitching & single-window retakes (`motion/orchestrator.py`, `motion/stitch.py`)

- **Deterministic seed derivation:** `seed(avatar_id, window_index, retake_index)` uses SHA-256 over `f"{base_seed}:{avatar_id}:w{window_index}:r{retake_index}"` (matching Stage 1's `_derive_avatar_rng` convention).
- **Execution graph & bounded concurrency:**
  - Under `"overlap_blend"` or `"none"`, all `(avatar_id, window_index)` requests across all avatars are independent and submitted to a `concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers)` (or executed directly when `effective_workers == 1`). If the generator implements optional `generate_batch`, independent waves may invoke it.
  - Under `"seed_keyframe"`, windows within a single avatar execute sequentially (extracting `PoseSnapshot` from frame `-1` of Window `k` to populate `initial_pose` of Window `k+1`), while distinct avatars run concurrently up to `effective_workers` (saturating multi-GPU services such as 3x RTX 3090 cleanly!).
  - Results are always collected and reassembled in canonical sorted `avatar_id` and `window_index` order so `AnimatedCrowd.fingerprint` is bit-for-bit invariant to worker count and completion timing.
- **Window stitching (`motion/stitch.py`):**
  - On overlapping frames `[0 .. K-1]`, blend with smooth C1 cosine weight `w(i) = 0.5 * (1 - cos(pi * (i + 0.5) / K))` across `joint_world_positions_xyz`, `root_positions_xyz`, and shortest-arc `root_headings_rad`. If both adjacent tracks supply compatible `local_joint_rotations` (`"quat_wxyz"` or `"axis_angle"`), interpolate rotations cleanly via shortest-arc quaternion SLERP (`quat_wxyz` or axis-angle -> quat -> SLERP -> axis-angle); otherwise fall back cleanly to boundary switch with a warning in `WindowProvenance`.
  - Compute per-seam diagnostics (`seam_root_gap_m`, `seam_max_joint_gap_m`) and store them on `WindowProvenance`.
- **Retake isolation (`synthesize_window_retake`):**
  - Stores per-window raw/cached window outputs or window slices cleanly inside `AnimatedCrowd.window_tracks` (or internal immutable provenance + window cache) so replacing `(avatar_id, window_index)` re-stitches ONLY `avatar_id` (and cascades to `window_index + 1..` of `avatar_id` only under `"seed_keyframe"`), without ever re-invoking the generator for any other avatar.

### Decision 8: Zero-GPU `KinematicPreviewGenerator` (`motion/preview.py`)

Ships a deterministic 15-joint Z-up humanoid (`Hips`, `Spine`, `Chest`, `Neck`, `Head`, `LeftShoulder`, `LeftElbow`, `LeftHand`, `RightShoulder`, `RightElbow`, `RightHand`, `LeftKnee`, `LeftFoot`, `RightKnee`, `RightFoot`) with explicit `SkeletonSemantics` and `body_capsules` (torso, upper/lower limbs). Driven directly by `MotionWindowRequest.root_positions_xyz`, `root_headings_rad`, `acts`, and `seed`:
- Advances gait phase `phi` continuously by `ds / stride_length(speed, gait)` so feet swing forward/back and lift cleanly during swing phase while staying grounded near `z = root_z` during stance and stationary dwells (`hold`/`interact`/`queue`/`yield`).
- Counter-swings arms naturally opposite legs; turns `Head` smoothly toward active `MotionAct.gaze_target_xyz` when set.
- Supports optional `synthetic_drift_m: float = 0.0` (deterministic seed-driven smooth lateral offset) so Stage 5 tests can inject controlled drift later without needing a GPU.

## Risks / Trade-offs

- **Local fairing rollback can leave tight-corridor traces close to raw Stage 1 geometry** -> Mitigation: This is intentional safety-first behavior; `Stage2Audit.fairing_rollbacks` and `max_root_displacement_m` surface exactly where narrow geometry constrained smoothing so callers never see silent corner cutting.
- **External services without world-joint FK output** -> Mitigation: Real neural backends (including DSGen's Kimodo service, which already returns NPZ joint positions alongside SOMA rotations) compute world positions inside their own adapter layer; `SkeletonTrack` validates `(T, J, 3)` world positions at the boundary so `gen-crowds` never silently accepts un-auditable tracks.
- **Caching per-window tracks on `AnimatedCrowd` for fast `synthesize_window_retake` adds modest memory** -> Mitigation: Only the window slice arrays (or lightweight window tracks) are retained in memory; JSON serialization persists the stitched per-avatar `SkeletonTrack` plus `WindowProvenance` cleanly, and `synthesize_window_retake` can re-stitch seamlessly from cached window tracks or by slicing unaffected window ranges from the stitched track.
- **Empirical Kimodo envelope values (`KQ-2`) remain external measurements** -> Mitigation: Because all thresholds live in `MotionBackendCapabilities` and `CompilerConfig`, empirical tuning from `18.184-jump` adjusts only the DSGen adapter's capability profile without changing any Stage 2 or Stage 3 specification or code inside `gen-crowds`.

## Migration Plan

All additions are strictly additive under two new subpackages (`src/gen_crowds/compile/` and `src/gen_crowds/motion/`) and additive exports in `src/gen_crowds/__init__.py`. Existing Stage 1 APIs, C++20 bindings, and `SimulationTrace` fingerprints remain unchanged. Rollback requires only removing the new subpackages and exports.
