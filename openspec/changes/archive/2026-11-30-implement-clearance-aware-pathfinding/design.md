# Design

## Context

`gen-crowds` has completed Stage 1 Slice 0 (simulator API scaffold and trace contract) and Slice 1 (canonical strictly 2.5D convex-polygon `NavScene`, C++20 AABB BVHs, precomputed vertex and shared-edge boundary clearances, `Portal`/`Bottleneck` entities, and `gen_crowds.prep`). However, `NavWorld::find_stub_path` still executes `StubPathfinder`, which returns a direct two-point segment on same-surface queries and an unweighted hop-count BFS across portals on multi-surface queries, causing avatars to walk through interior holes and walls. See `proposal.md` for motivation and `specs/` for the new `navmesh-pathfinding` and modified capability contracts.

## Goals / Non-Goals

**Goals:**
- Implement a fast, deterministic, dependency-free C++20 `NavMeshPathfinder` combining unified multi-surface clearance-aware A* and corner-offset Simple Stupid Funnel string-pulling with continuous segment-clearance verification.
- Keep `NavScene.find_path` backward-compatible (`planning_radius_m: float = 0.0` default) while extending `PathQuery` with `total_cost` and `bottleneck_ids` and exposing the full pathfinder to both direct queries and `Simulation`.
- Upgrade `Simulation` to cache and follow multi-waypoint paths using each avatar's `planning_radius_m` and `role`, advancing cleanly through intermediate waypoints and both `"off_mesh_link"` and `"on_mesh_seam"` portals.
- Eliminate the two numerical edge cases uncovered during live `0022-bandstand-rehearsal-square` testing (JSON v1 round-trip collinearity tolerance on short T-junction split edges and ultra-thin `earcut` slivers in `bake_from_polygons`) and add `min_width_m` filtering to `detect_bottlenecks`.

**Non-Goals:**
- Multi-agent local collision avoidance (`steering="powerlaw"` / `"orca"`, hard pairwise separation projection) — deferred to Slice 3.
- Dynamic bottleneck queuing or opposing-doorway priority arbitration (`PortalArbiter` implementation) — deferred to Slice 4.
- Automatic `on_mesh_seam` portal synthesis between auto-split 2.5D layers during `bake_from_triangles` — remains explicit authoring/adapter responsibility unless requested separately.
- Modifying `datagen-aigc-render` runtime code or adding external C++/Python dependencies.

## Decisions

### 1. Unified multi-surface clearance-aware A* over convex polygons and portals
- **Decision:** Implement `NavMeshPathfinder` in `cpp/src/nav/pathfinder.cpp` searching a single unified graph whose nodes are every convex polygon `(surface_idx, poly_idx)` across all surfaces in `NavMesh` (indexed densely by `surface_poly_offset[s] + p`).
  - **Entry/exit anchoring:** Resolve start and goal polygons with `locate_surface(point, surface_hint)`. When `start_surface` or `goal_surface` is empty, use the located surface; if either point is off-mesh (outside all walkable polygons on its target surface), return `found = false`.
  - **Intra-surface edge aperture check (critical for doorways):** Do NOT prune shared edge `e = (va, vb)` solely on `edge_clearances_m[e] < r`, because valid doorway cross-section edges touch opposite boundary walls (`vertex_clearance == 0`, `edge_clearance == 0`). Instead, for `r = planning_radius_m > 0`:
    1. Compute edge length `L = dist2D(va, vb)`, endpoint clearances `ca = vertex_clearances_m[va]`, `cb = vertex_clearances_m[vb]`, and safe parameter interval `t_min = max(0.0, (r - ca) / L)` and `t_max = min(1.0, 1.0 - (r - cb) / L)`.
    2. Reject the edge if `t_min > t_max + 1e-6` (meaning `L + ca + cb < 2 * r`, immediately pruning a `0.55 m` gap for `r = 0.35 m` while accepting a `1.20 m` doorway).
    3. Verify the safe midpoint `p_mid = lerp(va, vb, 0.5 * (t_min + t_max))` via `query_clearance` (`signed_clearance_m >= r - 1e-3`) to reject edges pinched closely by an adjacent third wall.
    4. Also check registered `Bottleneck` entities on `surface_id`: if the edge crosses or lies within `0.15 m` of a `Bottleneck`'s `cross_section_xyz` that is disallowed (`!allowed`, `!role_permitted(role)`, or `width_m < 2 * r - 1e-3`), prune the edge; otherwise tag the corridor transition with `bottleneck_id` so `PathResult.bottleneck_ids` records traversed bottlenecks.
  - **Cross-surface portal transitions:** Precompute each portal's endpoint polygon indices `(from_poly, to_poly)` during query setup (or cache on `NavMesh`). Add directed transitions between `from_poly` and `to_poly` whenever `portal.can_traverse(src, dst, role)` and (`r == 0.0` or `portal.width_m >= 2 * r - 1e-3`).
  - **Cost model & admissibility:** Track per-node representative 3D entry point (start point for `start_poly`, safe edge midpoint `p_mid` for intra-surface transitions, portal arrival point for portal transitions). Transition cost is `dist3D(entry_u, entry_v) * 0.5 * (cost_u + cost_v) * (1.0 + 0.02 * max(0.0, slope_v))`, plus a small fixed tie-break (`0.05 m`) for `off_mesh_link` transitions. Heuristic is `dist3D(entry_v, goal) * min_surface_traversal_cost`, guaranteeing admissibility and deterministic tie-breaking on `(f_cost, global_poly_id)`.
- **Rationale:** Searching polygons and portals in one A* pass selects the true lowest-cost multi-surface route (rather than fewest portal hops) and avoids centroid zig-zagging on large asymmetric Hertel-Mehlhorn polygons.
- **Alternatives considered:** Two-level surface-graph BFS followed by per-surface A* (rejected because shortest portal hop count can pick a far detoured portal over a nearby two-portal or single-portal lower-cost path); inflating the 2D geometry with Minkowski offset polygons per radius (rejected because `NavScene` is intentionally avatar-radius-agnostic so multiple radii share one compiled scene).

### 2. Corner-offset Simple Stupid Funnel with continuous clearance verification
- **Decision:** Split the A* polygon corridor at every cross-surface `Portal` transition into contiguous single-surface polygon chains `[P_0, ..., P_m]` from `seg_start` to `seg_goal`, then run a two-phase funnel per surface chain:
  1. **Clearance-inset Simple Stupid Funnel:** For each shared portal edge `(va, vb)` between `P_i` and `P_{i+1}`, orient `(left_i, right_i)` consistently using CCW winding of `P_i` (when exiting edge `e = (va -> vb)` of a CCW polygon, `va` is on the right and `vb` is on the left; verify sign via cross product). Shrink `left_i` inward by `max(0.0, r - vc(left_i))` and `right_i` inward by `max(0.0, r - vc(right_i))` (clamping to the max-clearance midpoint if they meet), then run standard 2D Simple Stupid Funnel string-pulling from `seg_start` to `seg_goal`.
  2. **Reflex-corner bevel refinement (`segment_clearance` verification):** Pure portal-endpoint shrinking still under-clears sharp 90-degree corners by `r * (1 - 1/sqrt(2))` (`~0.10 m` at `r = 0.35 m`) because the straight chord between the two inset points cuts across the corner's circular clearance zone. Therefore, when `r > 0`, run a bounded post-funnel verification pass (up to `8` iterations, max `64` inserted points per surface segment) over each consecutive waypoint segment `(w_k, w_{k+1})`:
     - Compute the minimum boundary clearance along `(w_k, w_{k+1})` and locate the closest violating sample point `q` (sampling densely + boundary-edge closest points). If both endpoints themselves start within `r` of a wall, target `target_r = min(r, min(clr(w_k), clr(w_{k+1})))`; otherwise `target_r = r`.
     - If `segment_clearance(w_k, w_{k+1}) < target_r - 1e-3`, query `query_clearance(q)` to obtain the nearest boundary point `b` and inward push direction `d = normalize(q - b)` (or `-outward_normal_xy` if `q` hit/crossed the boundary), construct a candidate waypoint `w_new = b + (target_r + 0.015) * d` validated on the surface (clamping push distance via bisection if an opposite narrow wall is within `2 * r`), and insert `w_new` between `w_k` and `w_{k+1}`.
  3. **3D surface grounding & ramp slope breakpoints:** Lift every surviving 2D waypoint onto exact 3D elevation `z` via `locate_surface`, and insert intermediate 3D points where the path crosses a polygon edge with a slope change `> 2.0 deg` so 3D paths hug ramps without floating or dipping through the floor.
- **Rationale:** Guarantees continuous `segment_clearance >= planning_radius_m` around sharp corners (directly eliminating the island corner-cutting failure seen with post-hoc B-splines) while remaining fast (`< 1 ms` per query even on large scenes), deterministic, and radius-parametric at query time.
- **Alternatives considered:** Post-hoc spline fairing (rejected—proven to violate obstacle clearance); pre-eroded shrunk navmeshes per radius (rejected—breaks multi-radius crowds and duplicates BVH memory).

### 3. Backward-compatible `NavScene.find_path` and `PathQuery` contract
- **Decision:** Keep `NavScene.find_path(start_xyz, start_surface, goal_xyz, goal_surface, *, role="", planning_radius_m=0.0)` backward-compatible while allowing `start_surface` and `goal_surface` to be empty strings (auto-resolved via `locate_surface`) and extending `PathQuery` with `bottleneck_ids: tuple[str, ...] = ()` and `total_cost: float = 0.0`. Rename the internal `_core.NavWorld` method to `find_path` (retaining `find_stub_path` as a thin alias or removing only unused internal names if external callers use `NavScene.find_path`; keep `find_stub_path` forwarding to `find_path` with `planning_radius_m=0.0` for safe binding compatibility).
- **Rationale:** Existing unit tests and callers (`meta_web/demo/gen-crowds-navscene`) continue working seamlessly while gaining clearance-aware funnel routing immediately.

### 4. Cached multi-waypoint path following inside `Simulation`
- **Decision:** Add a private per-avatar `_ActiveRoute` cache inside `Simulation` (`src/gen_crowds/sim/simulation.py`) storing the goal target `(target_xyz, target_surface_id)`, planned `waypoints_xyz`, `portal_ids`, and current `waypoint_index`.
  - Plan once when a move decision begins or changes target/surface (passing `role=spec.profile.role` and `planning_radius_m=spec.profile.planning_radius_m`).
  - Advance `waypoint_index` when within `max(0.22, 0.75 * config.goal_tolerance_m)` of an intermediate waypoint (or on passing its segment projection while remaining close), steering `WorldStepper` toward the current active waypoint.
  - Detect portal segments explicitly by matching `(entry_pt, exit_pt)` against the route's `portal_ids`, engaging `active_portal_id` only while traversing from `entry_pt` to `exit_pt` so `WorldStepper` preserves exact `"off_mesh_link"` vs. `"on_mesh_seam"` elevation/clearance behavior.
  - Replan automatically if the avatar ends up on a surface different from the expected route segment. If `find_path` returns `found=False`, record `"portal_blocked"` in `_pending_events[index]` and command a clean stop (`active_move=False`).
- **Rationale:** Avoids running A* on every 30 Hz tick while letting `steering="stub"` avatars navigate around interior holes, through narrow doorways, and across multi-level portals cleanly—and directly sets up Slice 3 steering kernels to track the same lookahead waypoint target.

### 5. Targeted Bandstand numerical hardening in `NavMesh` and `gen_crowds.prep`
- **Decision:**
  1. **Collinear split-edge tolerance (`cpp/src/nav/nav_mesh.cpp`):** Replace `cz < -1e-8 * len1 * len2` in `NavMesh::add_convex_surface` with `cz < -std::max(1e-8 * len1 * len2, 1e-7 * std::max(len1, len2))` so a `1e-9 m` JSON v1 coordinate rounding step on a millimetre-scale T-junction split edge cannot trip a false concavity error, while any genuine concave notch (`> 0.1 µm` inward deviation) is still rejected.
  2. **Needle sliver filtering (`cpp/src/nav/prep.cpp`):** Inside `bake_from_polygons`, drop post-`earcut` triangles whose 2D area `<= config.min_triangle_area_m2` OR whose minimum altitude `2 * area / max_edge_len <= 1e-6` m, incrementing `PrepReport.dropped_degenerate_triangles`.
  3. **Minimum bottleneck width (`cpp/include/gen_crowds/nav/prep.hpp`, `cpp/src/nav/prep.cpp`, `src/gen_crowds/prep/bakers.py`):** Add `double min_width_m = 0.0` (validated `0.0 <= min_width_m <= max_width_m`) to `detect_bottlenecks` and optional `detect_bottlenecks_min_width_m: float = 0.0` to `bake_from_triangles` / `bake_from_polygons`.
- **Rationale:** Resolves the exact real-world edge cases discovered on Bandstand (`12,247` polygons, `315`-hole union, sub-`0.25 m` curb cracks) cleanly inside the owning C++20/Python boundaries with zero behavioral regressions on existing fixtures.

## Risks / Trade-offs

- **Start or goal positioned closer than `planning_radius_m` to a wall (e.g., an authored `Place` near a kiosk counter)** → The pathfinder must not falsely declare the query unreachable just because `start` or `goal` has clearance `< r`; edge aperture pruning still blocks genuinely impassable corridors while the corner-bevel pass tapers the clearance target gracefully at start/goal segments (`min(r, endpoint_clearance)`).
- **Tight 1.20 m doorway with `r = 0.35 m` leaves a `0.50 m` legal center band (`±0.25 m` around centerline)** → Clamping bevel push distance via bisection when opposite walls are close ensures the refinement pass centers the waypoint cleanly inside the doorway instead of oscillating between the two jamb walls.
- **Performance on large meshes (`12,247` polygons on Bandstand)** → A* uses flat `std::vector` arrays indexed by `global_poly_id` (no hash maps in the inner loop) and a binary min-heap (`std::priority_queue`), keeping Bandstand path queries within a few milliseconds.
- **Relaxing concavity tolerance too far could admit visibly concave polygons** → Bounding the absolute perpendicular deviation at `1e-7 m` (`0.1 µm`) is three orders of magnitude smaller than any physical geometry feature (`1e-4 m` weld tolerance) while comfortably exceeding `1e-9 m` JSON rounding noise.
