# Stage 2 Motion-Act Compiler & Stage 3 Model-Blind Motion Synthesis

Stage 2 (`gen_crowds.compile`) and Stage 3 (`gen_crowds.motion`) bridge raw Stage 1 `SimulationTrace` trajectories to articulated 3D skeleton animations (`AnimatedCrowd`) through a strictly model-blind, CPU-only, right-handed Z-up contract. External neural motion services (such as multi-GPU diffusion backends) plug in cleanly behind `MotionGenerator` without coupling `gen-crowds` core to any specific model architecture, text prompt template, or skeleton forward-kinematics library.

## Quickstart (Stage 1 -> Stage 2 -> Stage 3 on CPU)

```python
import gen_crowds as gc

scene = (
    gc.NavSceneBuilder()
    .add_box_surface("plaza", 0.0, 0.0, 18.0, 10.0, z=0.0)
    .add_place("west_kiosk", (3.0, 5.0, 0.0), radius_m=0.6, capacity=2, gaze_target_xyz=(1.0, 5.0, 1.6))
    .add_place("east_stage", (15.0, 5.0, 0.0), radius_m=0.6, capacity=1, gaze_target_xyz=(17.0, 5.0, 1.6))
    .build()
)

avatars = [
    gc.AvatarSpec(
        avatar_id="guest-01",
        start_xyz=(3.0, 3.5, 0.0),
        profile=gc.AvatarProfile(role="visitor"),
        mind=gc.GoalQueueMind([gc.GoToPlace("east_stage", dwell_s=3.5), gc.GoToPlace("west_kiosk", dwell_s=2.0)]),
    ),
    gc.AvatarSpec(
        avatar_id="guest-02",
        start_xyz=(14.5, 6.5, 0.0),
        profile=gc.AvatarProfile(role="visitor"),
        mind=gc.GoalQueueMind([gc.GoToPlace("west_kiosk", dwell_s=3.0), gc.GoToPlace("east_stage", dwell_s=2.0)]),
    ),
]

sim = gc.Simulation(scene, avatars, seed=42, config=gc.SimConfig(dt_s=1.0 / 30.0, steering="powerlaw"))
trace = sim.run(duration_s=16.0)

generator = gc.KinematicPreviewGenerator(max_window_duration_s=10.0, overlap_duration_s=0.5)
episode = gc.compile_crowd_episode(
    scene,
    trace,
    capabilities=generator.capabilities(),
    avatar_profiles={a.avatar_id: a.profile for a in avatars},
)
crowd = gc.synthesize_crowd_motion(episode, generator, seed=42, max_workers=1)

# Targeted single-window retake affecting only guest-01 window 1.
retaken = gc.synthesize_window_retake(
    crowd,
    episode,
    generator,
    avatar_id="guest-01",
    window_index=1,
    tightness_override="strict",
)
print(
    episode.audit.raw_span_count,
    episode.audit.compiled_act_count,
    episode.audit.fairing_rollbacks,
    crowd.fingerprint,
    retaken.fingerprint,
)
```

## Prepare a window and generate selected actors

Use the full compiled episode for both operations. Window preparation consumes no model resources. It derives the window seed from the episode by default. Pass `seed=` to override the final window seed. For a later pose-seeded window, pass the predecessor's `initial_pose` to obtain the effective request and fingerprint.

```python
request = gc.prepare_motion_window(episode, "guest-01", 0, generator.capabilities())
request_id = gc.compute_motion_window_request_fingerprint(request)

for actor in gc.iter_avatar_motion(
    episode, generator, avatar_ids=["guest-01", "guest-02"], max_workers=2
):
    actor_id, = actor.avatar_ids
    actor.save(f"{actor_id}.json")
```

Each result contains one actor's stitched track, window provenance and the original scene, trace and episode fingerprints. The iterator accepts a base seed override using the same convention as `synthesize_crowd_motion`. With one worker, the iterator processes one actor at a time and releases consumed tracks. With multiple workers, overlap blending can parallelize windows within an actor. Pose-seeded chains can parallelize across actors and yield in completion order. Use actor IDs to assemble the result index.

## Select an interval inside each shared window

Pass the same optional `stitch_selector` callable to `gc.stitch_window_tracks`, `gc.synthesize_crowd_motion`, `gc.iter_avatar_motion` or `gc.synthesize_window_retake`. The last three also accept a generator exposing a callable `stitch_selector` attribute. An explicit callable takes precedence. With neither, assembly retains its full-width cosine and prior fingerprints.

```python
def choose(join: gc.StitchJoin) -> gc.StitchDecision:
    n = join.count
    if n == 0 or join.continuation_mode != "overlap_blend":
        return gc.StitchDecision(n, n, n)
    first, stop = n // 4, n - n // 4
    preview = join.preview(first, stop)
    return gc.StitchDecision(
        first, stop, n // 2, evidence={"shared_samples": preview.num_frames}
    )

selected = gc.synthesize_crowd_motion(episode, generator, stitch_selector=choose)
mapping = selected.tracks["guest-01"].backend_metadata["stitch_decisions"]
```

The callback runs once per join in window order. Different actors may run concurrently. Use only immutable inputs to keep results independent of worker completion order. Raise an exception if no choice is valid. The library propagates the failure without choosing another interval or regenerating windows.

| Index | Meaning |
| --- | --- |
| `join.window` | Zero-based incoming window index. `join.windows` holds original tracks through this window. |
| `join.start` | First shared frame in the accumulated track, or its length if disjoint. |
| `join.count` | Number of shared timestamps. Incoming index `i` matches accumulated index `join.start + i` for `0 <= i < join.count`. |
| `begin`, `end` | Half-open interval inside those shared samples. Before `begin` keep the accumulated pose. From `end` onward keep the incoming pose. |
| `handoff` | First incoming sample for discrete data, with `begin <= handoff <= end`. Use the predecessor up to this boundary and the incoming source thereafter. The caller owns any discrete labels. |

`join.accumulated` contains the result of all earlier joins. `join.incoming` is the original incoming track. For a nonempty overlap, `join.preview(begin, end)` returns a track of exactly `join.count` samples using the same pose, shortest-arc heading and rotation interpolation as final assembly. `join.weights(begin, end)` gives the incoming coefficient at each shared sample, including the margins. A one-sample blended endpoint has weight 0.5 and appears once. For seeded continuation or mode `none`, keep the predecessor through all shared samples by returning `(count, count, count)` as the three decision indices. Disjoint windows use `(0, 0, 0)` and have no preview. A single window requires no callback.

`StitchResult.decisions` and the selected track's `backend_metadata["stitch_decisions"]` preserve each mapping with `window`, `start`, `count`, `begin`, `end`, `handoff`, `weights` and caller-supplied JSON `evidence`. The callback sees earlier mappings in `join.decisions`. For auxiliary continuous data, blend each incoming prefix against the already assembled suffix with the recorded weights, then append the unshared tail. To reproduce double-precision weights after JSON rounding, use `gen_crowds.motion.stitch.cosine_weights(count, begin, end)`.

Selected retakes require original tracks before generation. A generator can provide `original_window_tracks(crowd, episode, avatar_id)`, returning every original for that actor in window order. This hook runs even when a cache exists so it can check provider-specific provenance. Otherwise the library requires a complete `crowd.window_tracks` cache. The library checks the episode, actor, artifacts, continuation and sample clocks. A saved crowd without originals requires the supplier. Seeded retakes use the preceding original tail and regenerate dependent successors. If Stage 5 rejects a replacement, the next attempt advances the seed and still verifies the last accepted source. Other actors retain their tracks and provenance.

## Stage 2 Motion-Act Compiler (`gen_crowds.compile`)

`compile_crowd_episode(scene, trace, *, capabilities=None, config=None, avatar_profiles=None) -> CrowdEpisode` performs four deterministic offline passes using full-episode hindsight:

- **Hindsight `MotionAct` coalescing (`coalesce_behavior_spans`):** Merges consecutive spans sharing identical semantic keys whose `gaze_target_xyz` differs by at most `CompilerConfig.gaze_merge_tolerance_m` (`0.20 m` default) into a single duration-weighted gaze target, and absorbs sub-`min_act_duration_s` non-urgent gait flickers into neighboring acts. Safety-critical `"yield"`, `"queue"`, and cross-surface `portal_id` spans remain protected and never silently disappear.
- **Clearance-verified kinematic fairing (`fair_crowd_trajectories`):** Anchors low-speed stationary dwells cleanly while rotating headings toward active gaze targets, isolates off-mesh `Portal` bridge trajectories untouched, smooths free-locomotion segments via chord-residual zero-phase Gaussian fairing with in-place acceleration/deceleration relaxation and slew-rate-clamped yaw headings, grounds moved points onto `NavScene.locate_surface`, and verifies both exact BVH wall/segment clearance and all-pairs avatar separation—attenuating or rolling back locally via binary backoff (`Stage2Audit.fairing_rollbacks`) whenever fairing would degrade clearance below the Stage 1 floor.
- **Risk-adaptive neutral constraint scheduling (`build_avatar_constraints`):** Classifies every frame into `"loose"`, `"moderate"`, or `"strict"` with a finite non-negative `drift_budget_m` derived from local wall slack, nearest-neighbor slack, bottleneck/portal proximity, dwell anchors, and turn rate, sampling `ConstraintSample` records sparsely in open areas (`1.20 s` default) and densely with heading locks (`0.25 s`, `constrain_heading=True`) through narrow corridors and landmark dwells.
- **Seam-aware window segmentation (`segment_avatar_windows`)** partitions each avatar timeline into `MotionWindow` records bounded by `capabilities.max_window_duration_s`. A numeric `min_stationary_seam_duration_s` prefers low-velocity stationary cuts (`seam_kind="stationary_hold"`). Set it to `null` to use overlapping cuts throughout the timeline when the overlap-blend target is positive. Each overlapping cut (`seam_kind="overlap_walk"`) rounds its overlap target to the frame grid and caps it at the available shared time while keeping the windows advancing. A positive `min_window_edge_act_duration_s` prefers overlap cuts that avoid leaving shorter motion-act fragments at either window edge.
- **Editorial audit & schema-v1 JSON persistence (`Stage2Audit`, `save_crowd_episode`, `load_crowd_episode`):** Summarizes pre- vs. post-compilation clearance, yaw-rate/acceleration reductions, rollback counts, and seam counts, and persists canonical schema-v1 JSON with `1e-9` float normalization and embedded SHA-256 verification.

## Stage 3 Model-Blind Contract & Orchestrator (`gen_crowds.motion`)

Stage 3 cleanly separates crowd orchestration from any underlying neural motion model or skeleton rig:

- **Pure-data capabilities (`MotionBackendCapabilities`):** Declares window duration bounds, `min_act_duration_s`, `output_fps`, supported neutral constraints (`"root_2d_waypoints"`, `"root_3d_waypoints"`, `"root_heading"`, `"fullbody_keyframe"`, `"structured_acts"`), `continuation_mode` (`"none"`, `"overlap_blend"`, `"seed_keyframe"`), `overlap_duration_s`, `expected_drift_margin_m`, kinematic limits, and `max_concurrency`.
- **Topology-agnostic neutral tracks (`SkeletonTrack`, `SkeletonSemantics`, `PoseSnapshot`, `MotionWindowRequest`, `AnimatedCrowd`):** Every core track requires right-handed Z-up `joint_world_positions_xyz` `(T, J, 3)`, `root_positions_xyz` `(T, 3)`, `root_headings_rad` `(T,)`, acyclic `parent_indices`, and valid `SkeletonSemantics` landmark/capsule indices, while carrying optional `local_joint_rotations` (`"axis_angle"`, `"quat_wxyz"`, `"rotmat"`), `rest_offsets_xyz`, opaque `artifact_refs`, and JSON-safe `backend_metadata` for lossless downstream rendering.
- **Deterministic orchestration & stitching (`synthesize_crowd_motion`, `stitch_window_tracks`):** Derives deterministic cross-platform 31-bit per-`(avatar_id, window_index, retake_index)` seeds via SHA-256 (`derive_window_seed`), dispatches independent work up to `min(max_workers or caps.max_concurrency, caps.max_concurrency)` via bounded thread pools, enforces sequential per-avatar tail `PoseSnapshot` handoff under `"seed_keyframe"` while running distinct avatars concurrently, and blends overlapping windows with C1 cosine weights on world joints, roots, shortest-arc yaw headings, and shortest-arc quaternion SLERP (`"quat_wxyz"` / `"axis_angle"`). Output `AnimatedCrowd.fingerprint` is bit-for-bit identical across worker counts.
- **Isolated single-window retakes (`synthesize_window_retake`):** Regenerates only the targeted `(avatar_id, window_index)` (plus dependent trailing windows of that avatar under `"seed_keyframe"`), leaving all other `N - 1` avatars byte-for-byte untouched and supporting optional `tightness_override="strict"` for Stage 5 recovery loops.
- **Zero-GPU preview backend (`KinematicPreviewGenerator`):** Ships a CPU-only NumPy `MotionGenerator` producing a 15-joint articulated Z-up humanoid with speed-coupled gait stride, counter-swinging arms, grounded stance feet, gaze-aligned head yaw, calm dwell postures, and optional `synthetic_drift_m` for CI and visualization.

## Preserve recorded trajectories during compilation

`compile_crowd_episode(scene, trace, frozen_actor_ids={"recorded-actor"})` preserves the named actors' input positions, velocities, headings, speeds, surface IDs and portal IDs. The same optional argument is available on `fair_crowd_trajectories`. Unknown actor IDs are rejected. Omitting the argument preserves ordinary compilation behavior.

Frozen actors remain present in joint clearance checks while other actors are faired. Their nearest-neighbor distances, constraints and windows are recomputed for the resulting crowd, so those derived values can change even when recorded motion stays exact. Pass `frozen_acts={"recorded-actor": source_acts}` to retain source act identities and timing; nonempty supplied acts must cover the selected clock contiguously. An empty tuple uses the ordinary behavior-span fallback. Compilation does not infer an earlier actor's decisions from its geometric path.

The input clock passes through compilation unchanged. Saved source episodes use the episode format's canonical numeric representation; replay consumes those saved values. This contract preserves planning trajectories and does not guarantee that a subsequent motion generator reproduces every root or skeleton sample exactly.

## Implementing an External Motion Service Adapter

Host applications integrate remote or local neural motion services outside `gen-crowds` by implementing the `MotionGenerator` protocol:

```text
  CrowdEpisode (Z-up neutral acts + constraints + windows)
                         |
                         v  gen_crowds.synthesize_crowd_motion(...)
             MotionWindowRequest (Z-up metres, seed, initial_pose)
                         |
                         v  External Adapter (outside gen-crowds)
           - Map MotionAct tags -> model prompt / conditioning tokens
           - Convert Z-up ConstraintSample -> backend frame (e.g. Y-up root2d)
           - Convert initial_pose -> backend keyframe seed (if seed_keyframe)
           - Call GPU service (up to capabilities.max_concurrency workers)
           - Run rig FK / extract world joints -> right-handed Z-up metres
                         |
                         v  SkeletonTrack (world joints + optional native rotations/refs)
             stitch_window_tracks() -> AnimatedCrowd (verified SHA-256)
```

Because `gen-crowds` validates `SkeletonTrack` shapes, finiteness, hierarchy acyclicity, and `SkeletonSemantics` indices at the contract boundary, any 15-joint, 24-joint, 77-joint, or custom rig plugs in identically without modifying `gen-crowds` core.

## Operating Limits & Downstream Scope

- **Local fairing vs. global optimization:** Stage 2 fairing prioritizes exact BVH clearance preservation and fast deterministic CPU runtime (`O(T)`) using chord-residual Gaussian fairing plus local binary-backoff rollback rather than a global nonlinear QP solver; in very tight corridors, local rollbacks intentionally retain Stage 1's safe geometry and report the count in `Stage2Audit.fairing_rollbacks`.
- **Rotation blending on `"rotmat"`:** C1 SLERP blending supports `"quat_wxyz"` and `"axis_angle"` natively; `"rotmat"` tracks fall back cleanly to a midpoint boundary switch with a warning recorded on `WindowProvenance.warnings`.
- Stage 4 and Stage 5 use the stitched tracks and per-window retake API for terrain contact and joint crowd verification. [Ground and verify an animated crowd](stage4-stage5-grounding-verify.md)
