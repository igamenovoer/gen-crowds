# Separate Portal and Bottleneck as explicit first-class NavScene entities

Status: accepted

`NavScene` models cross-surface transitions and intra-surface constrictions as two distinct first-class entities rather than overloading `Portal` with `from_surface_id == to_surface_id`:

- **`Portal`** strictly connects two distinct `ConvexNavSurface` instances (`from_surface_id != to_surface_id`) and declares an explicit `geometry_mode` (`"off_mesh_link"` for synthetic bridges/ramps with no underlying mesh vs. `"on_mesh_seam"` for mesh-backed surface transitions), along with `from_point_xyz`, `to_point_xyz`, `width_m`, `bidirectional`, `allowed`, `allowed_roles`, `lane_capacity`, and optional `staging_points_xyz`.
- **`Bottleneck`** strictly marks a narrow constriction on a single `ConvexNavSurface` (`surface_id`, `cross_section_xyz`, `width_m`, `lane_capacity`, `staging_points_xyz`, `allowed`, `allowed_roles`).

`WorldStepper` applies synthetic elevation and corridor-clearance interpolation only to `Portal` instances with `geometry_mode == "off_mesh_link"`; `"on_mesh_seam"` portals and all `Bottleneck` instances always read true elevation and wall clearance from the underlying `ConvexNavSurface` BVH.

## Considered Options

- **Unified `Portal` entity with `from_surface_id == to_surface_id` for bottlenecks:** Rejected because it overloads fields (`from_point`/`to_point` vs. `cross_section_xyz` and `staging_points_xyz`) and risks runtime confusion between synthetic bridges and on-mesh doorways.
- **Eliminate `"off_mesh_link"` portals entirely:** Rejected because lightweight logical links (such as stairs, elevators, or synthetic test bridges) are useful without forcing synthetic ramp triangles.

## Consequences

- `NavScene` and canonical JSON schema v1 expose four explicit collections: `surfaces`, `portals`, `bottlenecks`, and `places`.
- `NavSceneBuilder.add_portal` rejects `from_surface == to_surface`; callers register same-surface chokes via `NavSceneBuilder.add_bottleneck`.
- `gen_crowds.prep.detect_bottlenecks` emits `Bottleneck` definitions directly.
- Slice 4's `PortalArbiter` arbitrates yielding over both narrow `Portal`s and `Bottleneck`s through their shared `lane_capacity`, permission, and `staging_points_xyz` fields.
