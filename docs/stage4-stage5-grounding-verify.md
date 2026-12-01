# Ground and verify an animated crowd

After motion synthesis, Stage 4 fits world-space skeletons to the terrain. Stage 5 measures the resulting bodies against the scene, the other avatars and their planned paths. The recovery API returns the retained animation, the initial and final audits, and the history of attempted retakes.

## Five-stage CPU quickstart

```python
import gen_crowds as gc

scene = gc.NavSceneBuilder().add_box_surface("plaza", 0, 0, 12, 8).build()
avatars = [
    gc.AvatarSpec("visitor", (2, 3, 0), mind=gc.GoalQueueMind([
        gc.GoToPoint((8, 3, 0), dwell_s=1),
    ])),
    gc.AvatarSpec("observer", (5, 6, 0), mind=gc.GoalQueueMind([gc.Hold(8)])),
]
generator = gc.KinematicPreviewGenerator(output_fps=15)
trace = gc.Simulation(scene, avatars, seed=7).run(duration_s=8)
episode = gc.compile_crowd_episode(scene, trace, capabilities=generator.capabilities())
animated = gc.synthesize_crowd_motion(episode, generator, seed=7)
result = gc.verify_and_recover_crowd(scene, episode, animated, generator)
print(result.passed, len(result.retake_history), result.final_audit.fingerprint)
assert result.passed
```

## Grounding

For a grounding-only pass, call `ground_animated_crowd(scene, episode, animated)`. Its `crowd` field is an `AnimatedCrowd` and its `report` field contains per-avatar diagnostics, including maximum vertical lift, residual foot penetration and unsupported frame counts. The CPU grounder looks up the walkable polygon below the generated horizontal position using the planned surface as a level hint. During an off-mesh ramp crossing it follows the compiled bridge elevation. On a slope it can adjust each planted foot and its parent by a bounded amount. All positions use right-handed Z-up metres.

The default operates on world joint positions and passes through native joint rotations. If a renderer reconstructs the feet from rotations, use a rig-specific `GroundingBackend` for pose-consistent slope adjustments. Implement `ground_track(scene, track, avatar_episode, episode_timestamps_s, *, config)` and return a `GroundedTrackResult` with the adjusted track and an `AvatarGroundingReport`. Supply the backend through `ground_animated_crowd(..., backend=...)` or `verify_and_recover_crowd(..., grounding_backend=...)`.

## Audit and selective retakes

Use `audit_animated_crowd(scene, episode, grounded.crowd)` to inspect an animation without invoking a generator. It measures wall and obstacle clearance on the walkable surface, 3D separation between body capsules, horizontal root drift against the episode budget, and ground contact. Wall tests check projected body capsules against the boundaries and holes of the current walkable surface. The audit skips wall clearance during off-mesh portal crossings. Inter-avatar tests measure segment-to-segment distances in 3D, so two avatars sharing a floor-plan position on different levels can pass. Violations identify the avatar, window and worst frame. Save a schema-v1 report with `audit.save(path)` and reload it with `Stage5CrowdAudit.load(path)`. The equivalent functions are `save_crowd_audit(audit, path)` and `load_crowd_audit(path)`. Loading verifies the SHA-256 fingerprint by default. With `verify_fingerprint=False`, hand-edited reports still undergo field validation.

`verify_and_recover_crowd` grounds and audits first. A passing crowd incurs zero generator calls. When a pair collides, the loop prioritizes the avatar that drifted farther from its plan in the conflicting window. It retries with a deterministic seed and strict conditioning, re-grounds that avatar, and rechecks the entire crowd. With keyframe continuation, changing a window also regenerates the dependent tail of that avatar's motion. Each regenerated window counts toward the retry budget. Independent and overlap-blended windows can be regenerated individually.

`AuditConfig` sets the clearance, drift and contact tolerances. `RetakeConfig` limits rounds, attempts per window and total retakes. By default, the loop retains candidates that pass or reduce total violation severity. On exhaustion, inspect `result.final_audit.violations` and `result.retake_history` before using the animation.
