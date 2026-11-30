# Spec Delta

## MODIFIED Requirements

### Requirement: Record contiguous semantic behavioral spans per avatar
Each `AvatarTrace` SHALL include an ordered, non-overlapping sequence of `BehaviorSpan` records covering `[t_start, t_end]` across the episode with the active behavioral mode (`"move"`, `"yield"`, `"queue"`, `"hold"`, `"interact"`), gait label, semantic action tag, goal identifier, optional gaze target, optional peer reference, and distinct optional `portal_id` (cross-surface `Portal`) and `bottleneck_id` (same-surface `Bottleneck`) references.

#### Scenario: Goal arrival transitions a movement span into a dwell span
- **WHEN** an avatar driven by a goal queue moves to a target place and holds there for a configured dwell duration
- **THEN** its `AvatarTrace` records a movement `BehaviorSpan` followed contiguously by a hold/interact `BehaviorSpan` covering the dwell period with the place's gaze target preserved when defined

#### Scenario: Yielding spans distinguish same-surface bottlenecks from cross-surface portals
- **WHEN** an avatar yields at a same-surface `Bottleneck` versus a cross-surface `Portal`
- **THEN** the resulting `"yield"` `BehaviorSpan` sets `bottleneck_id` (with `portal_id=None`) for the bottleneck and `portal_id` (with `bottleneck_id=None`) for the portal, and both fields participate in the deterministic trace SHA-256 fingerprint
