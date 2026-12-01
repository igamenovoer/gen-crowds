# Design

## Context

Stages 1–3 of `gen-crowds` (`gen_crowds.scene`, `gen_crowds.prep`, `gen_crowds.sim`, `gen_crowds.compile`, `gen_crowds.motion`) are implemented and verified. As explained in `proposal.md`, Stages 4 and 5 complete the 5-stage offline architecture by grounding synthesized 3D skeletons onto `NavScene` terrain/ramps and running joint all-`N` 3D collision/contact auditing with localized single-window retake recovery.

Key repository constraints shaping this design:
- `gen-crowds` remains strictly Apache-2.0, CPU-only (`numpy` + Python stdlib + compiled C++20 `NavScene` queries), right-handed Z-up metres (`NAVSCENE_FRAME = "right-handed-z-up"`, `NAVSCENE_UNITS = "meters"`), and 100% blind to specific motion models, skeleton FK libraries, PyTorch, CUDA, Kimodo, SOMA, or PyMomentum.
- Stages 4 and 5 operate exclusively on the neutral Stage 3 contracts (`SkeletonTrack.joint_world_positions_xyz`, `root_positions_xyz`, `parent_indices`, `SkeletonSemantics`, `AnimatedCrowd`, `synthesize_window_retake`) plus Stage 2 `CrowdEpisode` and `NavScene`.
- Canonical schema-v1 JSON persistence (`1e-9` float rounding, `-0.0 -> 0.0`, sorted keys, SHA-256 `fingerprint`) established in `scene/io.py`, `compile/io.py`, and `motion/io.py` is reused for `Stage5CrowdAudit`.

## Goals / Non-Goals

**Goals:**
- Provide a pluggable `GroundingBackend` protocol plus a fast, deterministic CPU default (`NavSceneVerticalGrounder`) that lifts planar (`z ~= 0`) or vertically drifted tracks onto 3D `NavScene` slopes, ramps, and multi-level portals while keeping already-grounded motion as an exact stationary point.
- Audit the actual grounded 3D skeletons jointly across all `N` avatars (3D scene wall/obstacle clearance, all-pairs 3D capsule separation, Stage 2 root-tracking drift, and 3D ground contact quality) with exact `(avatar_id, window_index)` attribution.
- Close the offline verification loop (`verify_and_recover_crowd`) using Stage 3's `synthesize_window_retake` so localized stochastic drift fixes ONLY failing avatar windows without regenerating unaffected avatars.
- Keep `AnimatedCrowd` as the uniform currency across Stages 3 -> 4 -> 5 with canonical SHA-256 fingerprints at every stage boundary.

**Non-Goals:**
- Implementing rig-specific full-body sequence-IK, USD skeleton skinning, or PyMomentum solvers inside `gen-crowds` (host applications like DSGen can plug `soma_contact_fitting` in externally via `GroundingBackend`).
- Implementing C++20 extensions for Stage 4/5 (vectorized NumPy 3D segment-to-segment distance + existing C++20 `NavScene` BVH queries run in a few milliseconds per 24 s crowd episode and keep implementation minimal).
- Modifying Stage 1 simulation, Stage 2 compiler outputs, or Stage 3 `MotionGenerator` protocols.

## Architecture Overview

```text
  NavScene + CrowdEpisode + AnimatedCrowd (Stage 3 output)
                          |
                          v
+-----------------------------------------------------------------------+
| src/gen_crowds/ground/  (Stage 4: 3D Scene Grounding & Contact)       |
|  1. types.py    : GroundingConfig, AvatarGroundingReport,             |
|                   GroundedTrackResult, Stage4GroundingReport,         |
|                   GroundingResult                                     |
|  2. protocol.py : runtime_checkable GroundingBackend Protocol         |
|  3. vertical.py : NavSceneVerticalGrounder (default CPU grounder)     |
|  4. grounder.py : ground_skeleton_track(), ground_animated_crowd()    |
+-----------------------------------------------------------------------+
                          |
                          v  GroundingResult(crowd=AnimatedCrowd, report)
+-----------------------------------------------------------------------+
| src/gen_crowds/verify/  (Stage 5: Joint 3D Audit & Selective Retake)  |
|  1. geometry.py : Vectorized 3D segment-to-segment capsule distance   |
|  2. types.py    : AuditConfig, RetakeConfig, AuditViolation,          |
|                   AvatarAuditSummary, Stage5CrowdAudit,               |
|                   RetakeAttemptRecord, VerifiedCrowdResult            |
|  3. audit.py    : audit_animated_crowd() (wall, all-pairs capsules,   |
|                   root drift, ground contact, window attribution)     |
|  4. io.py       : Stage5CrowdAudit schema-v1 JSON + SHA-256           |
|  5. retake.py   : verify_and_recover_crowd() (bounded selective loop) |
+-----------------------------------------------------------------------+
                          |
                          v  VerifiedCrowdResult(crowd, audits, history)
```

## Decisions

### Decision 1: Pluggable `GroundingBackend` protocol returning updated `AnimatedCrowd` (`ground/`)

`ground_animated_crowd(scene, episode, crowd, *, backend=None, config=None) -> GroundingResult` keeps `AnimatedCrowd` as the single canonical track container across Stages 3 -> 4 -> 5 rather than inventing a parallel `GroundedCrowd` track class. `GroundingResult` pairs the newly fingerprinted `crowd: AnimatedCrowd` (preserving `window_tracks`, `provenance`, `artifact_refs`, and optional `local_joint_rotations`) with a structured `report: Stage4GroundingReport`.

Host applications with rig-specific IK (such as DSGen's SOMA-78 sequence-IK fitter) implement the single-method `@runtime_checkable` `GroundingBackend` protocol:
```python
def ground_track(
    self,
    scene: NavScene,
    track: SkeletonTrack,
    avatar_episode: CompiledAvatarTrack,
    episode_timestamps_s: NDArray[np.float64],
    *,
    config: GroundingConfig,
) -> GroundedTrackResult: ...
```

*Alternatives considered:* Introducing a separate `GroundedSkeletonTrack` type or baking SOMA-specific ankle/ball IK inside `gen-crowds`. Rejected to keep Stage 3/4/5 contracts uniform (`p1`), avoid rig leakage, and let `verify_and_recover_crowd` seamlessly re-ground single retaken avatars via the same backend.

### Decision 2: Reference-floor vertical lifting with stationary-point preservation (`ground/vertical.py`)

`NavSceneVerticalGrounder` handles flat-ground neural generators (`root_z ~= 0`), already-grounded preview tracks (`root_z == z_surf`), floating/sunken clips, sloped walkable surfaces, and off-mesh `Portal` bridge ramps with one unified formulation:

1. **Support elevation resolution per frame `t`:**
   - Map track timestamp `ts[t]` to the Stage 2 reference (`ref_pos[t]`, `ref_sid[t]`, `ref_portal[t]`) via linear interpolation on `episode_timestamps_s` / nearest discrete index.
   - If `ref_portal[t] is not None`: off-mesh portal bridge frame — use `z_surf[t] = ref_pos[t, 2]` (exact interpolated ramp/stair bridge elevation, `supported[t] = True`).
   - Otherwise: query `scene.locate_surface((root_x[t], root_y[t], ref_pos[t, 2]), preferred_surface_id=ref_sid[t], vertical_tolerance_m=config.vertical_tolerance_m)`. If `loc.on_surface`, set `z_surf[t] = loc.elevation_z`, `supported[t] = True`; else set `z_surf[t] = ref_pos[t, 2]`, `supported[t] = False` (counted in `AvatarGroundingReport.unsupported_frames`).
2. **Stance-floor vertical shift `dz[t]`:**
   - Let `foot_sole_offset_m = config.foot_sole_offset_m` (default `0.05 m`, representing ankle-joint height above sole; configurable or `"auto"` estimated from the 5th percentile of `min(lf_z, rf_z) - root_z` clamped to `[0.0, 0.12 m]` when `config.foot_sole_offset_m is None`).
   - Per frame, the lowest ankle implies raw sole floor `raw_floor_z[t] = min(lf_z[t], rf_z[t]) - foot_sole_offset_m`.
   - Raw target shift `raw_dz[t] = z_surf[t] - raw_floor_z[t]`. Notice:
     - Flat-ground clip on a `1.20 m` mezzanine (`raw_floor_z = 0.0`, `z_surf = 1.20`) yields `raw_dz = +1.20 m`.
     - Already-grounded preview clip (`raw_floor_z = 1.20`, `z_surf = 1.20`) yields `raw_dz = 0.0 m` (exact stationary point!).
   - Smooth `dz[t]` with a light zero-phase Gaussian filter (`config.vertical_smoothing_sigma_s`, default `0.08 s`; bypassed when `max(|raw_dz|) < 1e-4` so stationary points stay exact) and clamp downward penetration so `min(lf_z, rf_z) + dz[t] - foot_sole_offset_m >= z_surf[t] - config.max_penetration_m`.
   - Apply `joints[:, :, 2] += dz[:, None]` and set `roots[:, 2] = z_surf` (horizontal XY coordinates stay strictly invariant!).
3. **Optional bounded slope foot-differential adjustment (`config.adjust_slope_feet = True`):**
   - For each foot (`left_foot`, `right_foot`), detect stance frames where horizontal foot speed `<= config.stance_speed_threshold_mps` AND `foot_z - (z_surf + foot_sole_offset_m) <= config.stance_height_threshold_m` (`0.04 m`).
   - Query `scene.locate_surface((foot_x, foot_y, z_surf[t]), preferred_surface_id=...)` to get exact local foot support `z_foot_surf[t]`.
   - Compute bounded adjustment `delta = clip((z_foot_surf + foot_sole_offset_m) - foot_z, -config.max_foot_adjust_m, config.max_foot_adjust_m)` (default `max_foot_adjust_m = 0.12 m`), smooth lightly across stance/swing edges, add `delta` to `foot` Z, and propagate `0.5 * delta` to the foot's immediate parent joint (`parent_indices[foot]`, e.g., knee/shin) when `parent_indices[foot] != hips` and `parent_indices[foot] >= 0`.
   - Leave `local_joint_rotations` and `artifact_refs` preserved verbatim and record `grounding_backend`, `max_vertical_lift_m`, and `max_foot_adjust_m` in `backend_metadata`.

*Alternatives considered:* Full analytical 2-bone leg IK mutating `local_joint_rotations`. Rejected for the neutral default because `gen-crowds` intentionally does not assume a fixed leg-bone naming convention or rest-pose axis frame across arbitrary 15-joint/77-joint rigs; rig-aware IK plugs into `GroundingBackend`.

### Decision 3: Pure-world-joint 3D capsule auditing (`verify/geometry.py`, `verify/audit.py`)

Stage 5 audits actual synthesized 3D skeletons purely from `SkeletonTrack.joint_world_positions_xyz` and `SkeletonSemantics`:
- **Capsule list per avatar:** Use `track.semantics.body_capsules` when non-empty; otherwise fall back automatically to a single vertical torso capsule `((semantics.hips, semantics.head, semantics.torso_radius_m),)`.
- **3D Scene Wall Clearance:** On every non-portal frame `t` (skipping off-mesh portal bridge frames where the avatar is crossing a gap between surfaces):
  - Evaluate `NavScene.query_clearance` at `hips` XY (subtracting `torso_radius_m`) and at the endpoints (and midpoint for capsules longer than `0.35 m`) of every `body_capsules` segment (subtracting `capsule_radius_m`), reusing `preferred_surface_id = ref_sid[t]`.
  - If `not cq.inside` or `effective_clr = cq.signed_clearance_m - radius < config.min_wall_margin_m` (default `0.0 m`): flag a `"wall_clearance"` violation with `severity = config.min_wall_margin_m - effective_clr`.
- **All-Pairs 3D Body-Capsule Separation (`N * (N - 1) / 2`):**
  - Broad-phase frame mask: `|hips_z_a - hips_z_b| < config.vertical_tolerance_m` AND `hypot(root_xy_a - root_xy_b) < config.broadphase_xy_radius_m` (default `2.2 m`). Pairs outside the broad-phase mask on frame `t` are skipped in `O(1)` vectorized NumPy!
  - Narrow-phase exact 3D segment-to-segment distance (`verify/geometry.py`: closed-form clamped parameter `(s, u)` solver for `(P0 + s*d1, Q0 + u*d2)`, handling parallel and degenerate zero-length segments cleanly with zero divisions by zero) across all capsule pairs `(cap_a, cap_b)` of avatars `a` and `b` on active broad-phase frames.
  - Signed body gap `gap = dist_3d - (r_a + r_b)`. Whenever `gap < config.min_pairwise_body_gap_m` (default `0.0 m`): flag `"pairwise_collision"` with `severity = config.min_pairwise_body_gap_m - gap`.
- **Root Tracking Drift:** Compare `hypot(track.root_xy[t] - ref_pos_xy[t])` against `ref_drift_budget[t] + config.root_drift_slack_m` (default `0.05 m`, or hard cap `config.max_root_drift_m` when set). Flag `"root_drift"` when exceeded.
- **Ground Contact Quality:** On non-portal frames, check `penetration = (z_surf[t] + foot_sole_offset_m) - min(lf_z[t], rf_z[t])` against `config.max_foot_penetration_m` (`0.04 m`), stance height gap `min(lf_z[t], rf_z[t]) - (z_surf[t] + foot_sole_offset_m)` on low-speed stance frames against `config.max_stance_gap_m` (`0.08 m`), and unsupported frames (`not loc.on_surface`). Flag `"ground_contact"` when exceeded.
- **Window attribution & aggregation:** Map every failing frame `t` to its owning `window_index` in `episode.avatars[aid].windows` (picking the window whose `[t_start_s, t_end_s]` contains `ts[t]`, preferring the later window at an overlap midpoint). Aggregate contiguous failing frames per `(kind, avatar_id, peer_avatar_id, window_index)` into compact `AuditViolation` records holding worst frame/time/value/severity plus failing frame count so reports stay concise and actionable!

### Decision 4: Bounded selective retake loop with deterministic culprit selection & monotonic acceptance (`verify/retake.py`)

`verify_and_recover_crowd(...)` executes:
1. Optional initial grounding via `ground_animated_crowd` when `retake_config.auto_ground` is `True` (default `True`).
2. Compute `initial_audit = audit_animated_crowd(...)`. If `initial_audit.passed`, return immediately with `0` generator calls.
3. For `round_idx` in `1 .. retake_config.max_rounds` (default `3`):
   - Group active violations by priority: `"wall_clearance"` / `"pairwise_collision"` / `"root_drift"` / `"ground_contact"`.
   - Build deterministic retake target list `targets: list[tuple[str, int, str]]` (`(avatar_id, window_index, reason)`):
     - Single-avatar violations target `(v.avatar_id, v.window_index)` directly.
     - Pairwise violations `(a, wa)` vs `(b, wb)`: compare each avatar's max root drift inside its conflicting window against Stage 2; select the larger-drifting avatar first (ties broken by lexicographical `avatar_id`). If that culprit has already been retaken `>= 1` time for this pair in a prior round without resolving the collision, also allow selecting the peer in the next round.
   - Filter out any `(avatar_id, window_index)` that already reached `retake_config.max_retakes_per_window` (default `2`), and cap total generator retakes across the entire run at `retake_config.max_total_retakes` (default `12`).
   - For each target `(aid, win_idx, reason)`:
     - Call `cand_crowd = synthesize_window_retake(cur_crowd, episode, generator, avatar_id=aid, window_index=win_idx, tightness_override="strict")`.
     - If `auto_ground`: re-ground **ONLY** `aid` via `ground_skeleton_track` (leaving all other `N - 1` tracks untouched!) and update `cand_crowd` (and `cur_grounding_report` if accepted).
     - Run `cand_audit = audit_animated_crowd(scene, episode, cand_crowd, config=audit_config)`.
     - Acceptance rule (`keep_best=True`): accept if `cand_audit.passed` OR `(cand_audit.total_violation_severity < cur_audit.total_violation_severity - 1e-6)` OR `(not retake_config.keep_best)`.
     - Append `RetakeAttemptRecord(...)` with before/after counts, severities, `retake_index`, `tightness_override="strict"`, and `accepted`.
     - If `cur_audit.passed`: stop early and return `VerifiedCrowdResult(..., passed=True)`!
4. If the budget finishes with `not cur_audit.passed`, return `VerifiedCrowdResult(..., passed=False)` honestly with full `initial_audit`, `final_audit`, `grounding_report`, and `retake_history`.

*Alternatives considered:* Re-running Stage 2 trajectory compilation inside Stage 5 automatically on every failure. Deferred as an optional caller-driven outer retry because re-compiling Stage 2 alters the global `CrowdEpisode` fingerprint and affects all windows of an avatar, whereas `synthesize_window_retake(..., tightness_override="strict")` isolates regeneration strictly to the failing `(avatar_id, window_index)`.

## Risks / Trade-offs

- **Default `NavSceneVerticalGrounder` adjusts world joint Z without re-solving rig-specific `local_joint_rotations` on steep slopes** -> Mitigation: On flat surfaces and uniform vertical ramp lifting, world translation does not invalidate local rotations; on steep slopes with `adjust_slope_feet=True`, world joint positions reflect grounded foot/knee contact accurately for Stage 5 auditing, while external SOMA/SMPL-X renderers can plug their full-body IK solver into `GroundingBackend` cleanly (explicitly documented in `docs/stage4-stage5-grounding-verify.md`).
- **Overly conservative `AuditConfig` margins could trigger unnecessary retakes in cramped corridors where Stage 1 itself used best-effort fallback** -> Mitigation: Default `min_wall_margin_m = 0.0` and `min_pairwise_body_gap_m = 0.0` flag actual physical penetrations by default while exposing configurable positive safety margins and `audit_config.check_ground_contact` / `check_root_drift` toggles.
- **Multiple avatars retaken sequentially in one round** -> Mitigation: Retaking targets one at a time with monotonic `keep_best` acceptance and re-auditing after each target guarantees determinism, prevents oscillation, and stops immediately once `passed=True`.

## Migration Plan

All additions are strictly additive under two new subpackages (`src/gen_crowds/ground/` and `src/gen_crowds/verify/`) and additive exports in `src/gen_crowds/__init__.py`. Existing Stages 1–3 APIs, C++20 bindings, and fingerprints remain untouched. Rollback requires only removing the new subpackages and exports.
