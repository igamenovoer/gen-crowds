# Enforce strict 2.5D non-overlapping invariant per ConvexNavSurface

Status: accepted

Each `ConvexNavSurface` in a `NavScene` must be single-valued in XY (no two convex polygons within the same surface may overlap in 2D XY projection), so `Bvh2D` containment and boundary-edge clearance queries are exact without Z-band heuristics. When `gen_crowds.prep.bake_from_triangles` receives a raw mesh containing vertically stacked overlapping levels (such as a balcony at `z = 3.0` m above a plaza at `z = 0.0` m), it automatically partitions vertically overlapping components into separate `PreparedNavSurface` surfaces that callers can connect via portals.

## Considered Options

- **Allow 3D vertically overlapping polygons inside one `ConvexNavSurface` with a 3D Z-filtered BVH:** Rejected because Z-band tolerance heuristics can leak boundary edges across low ceilings or steep ramps under balconies and blur floor identity for places and spatial hashing.
- **Reject XY-overlapping raw meshes in `bake_from_triangles`:** Rejected because external multi-floor meshes would require manual pre-splitting before preparation.

## Consequences

- `NavSceneBuilder` and C++20 `NavMesh` reject XY-overlapping polygons within a single `ConvexNavSurface`.
- `bake_from_triangles` returns a collection of prepared surfaces (`PreparedSurfaceBatch` containing one or more `PreparedNavSurface` items) rather than assuming every raw mesh produces a single surface; non-overlapping scenes (such as Bandstand) produce a single-element batch.
- Self-overlapping continuous structures (such as a 360-degree spiral ramp) are represented as multiple non-overlapping `ConvexNavSurface` segments linked by portals.
