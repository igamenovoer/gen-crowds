# Separate `bottleneck_id` from `portal_id` on `MindDecision` and `BehaviorSpan`

Status: accepted

Slice 1 (`navigable-scene-model`) separates cross-surface `Portal` connectors (`NavScene.portals`) from same-surface `Bottleneck` constrictions (`NavScene.bottlenecks`), and `Simulation._build_steering_command` forwards `MindDecision.portal_id` directly to C++ `SteeringCommand.active_portal_id` and `AvatarTrace.active_portal_ids`. Adding an explicit optional `bottleneck_id: str | None = None` field to `MindDecision` and `BehaviorSpan` (included in trace SHA-256 fingerprinting) prevents `active_portal_ids` pollution and preserves unambiguous `scene.portals` vs. `scene.bottlenecks` lookups for Stage 2 compilers and visualizers.

## Considered Options

- Overloading `MindDecision.portal_id` / `BehaviorSpan.portal_id` with bottleneck IDs and filtering before C++ dispatch (rejected: breaks `scene.get_portal(span.portal_id)` and risks ID collisions across namespaces).
- Prefixing bottleneck strings inside `portal_id` such as `"bottleneck:<id>"` (rejected: stringly-typed convention inconsistent with `PathQuery.portal_ids` / `PathQuery.bottleneck_ids`).

## Consequences

- Requires a small `simulation-trace-output` spec delta documenting `BehaviorSpan.bottleneck_id` and updating `compress_behavior_spans` and SHA-256 hashing.
- Preserves 100% backward compatibility via `bottleneck_id: str | None = None` defaults.
