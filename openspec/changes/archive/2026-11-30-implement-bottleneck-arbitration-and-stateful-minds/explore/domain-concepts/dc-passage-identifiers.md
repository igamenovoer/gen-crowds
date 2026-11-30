# Passage Identifiers

Canonical terminology separating cross-surface connectors from same-surface constrictions across `NavScene`, `MindDecision`, and `BehaviorSpan`.

## Language

**Portal**:
An explicit cross-surface traversal connector linking two distinct walkable surfaces (`from_surface_id != to_surface_id`), referenced by `portal_id` in `NavScene.portals`, `PathQuery.portal_ids`, `MindDecision.portal_id`, and `BehaviorSpan.portal_id`.
_Avoid_: Using `portal_id` to refer to a same-surface doorway or aisle constriction.

**Bottleneck**:
An explicit same-surface walkable constriction on a single `ConvexNavSurface` defined by a wall-to-wall cross-section, referenced by `bottleneck_id` in `NavScene.bottlenecks`, `PathQuery.bottleneck_ids`, `MindDecision.bottleneck_id`, and `BehaviorSpan.bottleneck_id`.
_Avoid_: Same-surface portal, overloaded `portal_id`.

## Relationships

- `DeterministicPortalArbiter` arbitrates right-of-way over both **Portals** and **Bottlenecks**, emitting `portal_id` for a **Portal** yield and `bottleneck_id` for a **Bottleneck** yield.
- `AvatarTrace.active_portal_ids` tracks only active cross-surface **Portals**, never **Bottlenecks**.

## Flagged Ambiguities

- Initial Slice 4 planning briefly overloaded `BehaviorSpan.portal_id` for same-surface **Bottleneck** yields; resolved by introducing distinct `bottleneck_id` fields across `MindDecision` and `BehaviorSpan`.
