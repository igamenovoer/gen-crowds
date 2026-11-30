# Design

## Context

`gen-crowds` has completed Stage 1 Slice 0 (API scaffold, `WorldStepper`, `SimulationTrace`), Slice 1 (canonical 2.5D `ConvexNavSurface`, BVHs, `gen_crowds.prep`, JSON persistence), and Slice 2 (C++20 `NavMeshPathfinder` clearance-aware A* + corner-offset funnel and cached multi-waypoint following in `Simulation`). However, `StubSteeringKernel` ignores both neighboring avatars and local walkable boundaries, and `SimConfig(steering="powerlaw" | "orca")` currently raises `NotImplementedError`. See `proposal.md` for motivation and `specs/` for the `local-collision-avoidance`, `autonomous-crowd-simulation`, and `simulation-trace-output` contracts.

Real scenes inspected in DSGen campaigns (such as `0022-bandstand-rehearsal-square` and narrow interior rooms) contain physical passages narrower than `2 * planning_radius_m` and authored landmarks positioned closer than `body_radius_m` to walls. Therefore, this design treats collision avoidance as **best-effort and kinematically smooth**, separates locomotion execution from safety certification, and pairs graceful degradation with honest post-run clearance auditing rather than hard positional projection.

## Goals / Non-Goals

**Goals:**
- Implement dependency-free Apache-2.0 C++20 `PowerLawSteeringKernel` (`steering="powerlaw"`) and `OrcaSteeringKernel` (`steering="orca"`) over existing `SpatialHash` neighbors and `SurfaceData::boundary_bvh` edges, preserving bit-for-bit determinism.
- Smoothly prefer `planning_radius_m` separation when space permits while degrading gracefully toward `body_radius_m` (or closer) in cramped corridors or dense crowds without throwing, stalling unnecessarily, or oscillating.
- Add surface-validity boundary sliding (`wall_clearance >= 0.0` m) inside `WorldStepper::step` for non-portal motion so avatars remain grounded on valid walkable polygons without hard body-radius or pairwise snap-back jitter.
- Add opt-out best-effort tight-corridor fallback in `Simulation` (`SimConfig.allow_tight_corridor_fallback = True`) while keeping direct `NavScene.find_path` strict by default.
- Extend `Stage1Audit` with transparent breach and overlap durations (`pairwise_overlap_duration_s`, `wall_breach_duration_s`, `degraded_route_warnings`) without breaking existing `Stage1Audit` fields or deterministic trace fingerprints.

**Non-Goals:**
- Hard positional `ClearanceProjector` snapping avatars out of walls by `body_radius_m` or forcing pairwise `>= 2 * body_radius_m` teleports (explicitly rejected due to jitter and infeasibility in cramped real scenes).
- Active single-lane doorway/bottleneck right-of-way arbitration (`PortalArbiter` yielding and queuing in opposing `1.20 m` doorways) or persona/place-affordance minds — deferred to Slice 4.
- Stages 2–5 (`Motion-Act` compiler, Kimodo synthesis, 3D skeleton grounding, joint 3D audit) and DSGen `CompiledSceneBundle` adapters.

## Decisions

### 1. Best-effort `PowerLawSteeringKernel` (Karamouzas TTC energy gradient + soft wall potential)
- **Decision:** Implement `PowerLawSteeringKernel` in `cpp/src/sim/steering.cpp` following Karamouzas, Skinner, and Guy's time-to-collision (TTC) interaction energy `E(tau) = (k / tau^2) * exp(-tau / tau_0)` combined with goal-tracking relaxation and smooth local boundary repulsion:
  - **Preferred velocity:** Compute braking-capped `v_pref` toward `command.target_xyz` (shared helper with `StubSteeringKernel` and `OrcaSteeringKernel`). When `command.active_move == false`, `v_pref = (0, 0)`.
  - **Neighbor avoidance:** Extend `NeighborInfo` (`cpp/include/gen_crowds/sim/types.hpp` and `cpp/src/sim/spatial_hash.cpp`) to include `planning_radius_m`. For each same-level neighbor `j` within `sensing_radius_m`, set adaptive target radius `R_eff = clamp(dist_ij - 0.02, R_body, R_plan)` when `dist_ij < R_plan + 0.02` and `R_plan` otherwise (`R_plan = r_plan_i + r_plan_j`, `R_body = r_body_i + r_body_j`). Compute positive TTC `tau` in `(0, tau_max]` (`tau_max = 3.0 s`) and analytical force `-grad_v E(tau)`, capped smoothly (`F_pair_max = 6.0 m/s^2`). When `dist_ij < R_body`, add a smooth bounded separation acceleration pushing along `(p_i - p_j) / dist_ij` so overlapping avatars drift apart cleanly without velocity spikes.
  - **Deterministic symmetry breaking:** When an approaching neighbor is nearly collinear head-on (`dot(rel_p, rel_v) > 0` and `|cross(rel_p, rel_v)| < 0.08 * |rel_p| * |rel_v|`), add a small consistent right-hand perpendicular bias relative to `v_pref` so symmetric head-on pairs pass smoothly right-to-right instead of stalling.
  - **Local wall repulsion:** Skip wall forces while actively crossing an `"off_mesh_link"` portal. Otherwise query `surf.boundary_bvh.query_aabb` within `max(1.5, 3.0 * r_plan_i)` and apply a smooth bounded inward acceleration for edges closer than `r_plan_i + 0.30 m` (attenuated gently when an avatar is already dwelling/holding near a wall-adjacent place).
  - **Velocity integration & heading stability:** Pass `dt_s` into `SteeringKernel::compute(..., double dt_s)`, compute `v_des = clamp_speed(v_cur + clamp_norm(f_total, F_max) * dt_eff, params.max_speed_mps)` (with `dt_eff = max(dt_s, 0.12)` for responsive steering at 30 Hz before non-holonomic integration), and update `desired_heading_rad = atan2(v_des.y, v_des.x)` only when `|v_des| > 0.08 m/s` so slow/yielding avatars avoid heading chatter.
- **Rationale:** PowerLaw is naturally unconstrained and smooth—it produces anticipatory human avoidance arcs in open space (ideal for downstream Kimodo tracking) and gracefully compresses into tight corridors without infeasibility switches.
- **Alternatives considered:** Helbing Social Force Model (rejected—purely distance-based repulsion reacts too late on head-on approaches and oscillates more heavily in tight corridors); hard velocity clipping (rejected—induces abrupt stop-go jerks).

### 2. Best-effort `OrcaSteeringKernel` (2D ORCA half-planes with RVO2 LP3 minimum-violation fallback)
- **Decision:** Implement standard 2D ORCA (`OrcaSteeringKernel` in `cpp/src/sim/steering.cpp`) over the same `SpatialHash` neighbors and `SurfaceData::boundary_bvh` edges:
  - **Obstacle half-planes:** For nearby boundary edges within `tau_obs * max_speed + r_plan_i` (`tau_obs = 1.2 s`, skipping `"off_mesh_link"` portals), build soft wall-avoidance half-planes using adaptive wall margin `min(r_plan_i, max(0.02, dist_edge - 0.01))` so avatars already near an authored wall-adjacent place are prevented from crossing *out* of the wall without being violently expelled from their mark.
  - **Agent ORCA half-planes:** For each same-level neighbor `j` within `sensing_radius_m`, construct the truncated velocity-obstacle half-plane (`tau_agent = 2.5 s`) using adaptive combined radius `min(R_plan, max(R_body, 0.98 * dist_ij))`, reciprocal responsibility `0.5` when both agents are moving, and `1.0` when neighbor `j` is nearly stationary (`|v_j| < 0.05 m/s`) so walkers steer cleanly around standing/dwelling avatars. Apply a tiny deterministic right-hand nudge (`0.02 rad`) to `v_pref` only when directly collinear with an approaching neighbor to break exact 180-degree geometric symmetry.
  - **Best-effort LP solver (`linearProgram1` / `linearProgram2` / `linearProgram3`):** Solve for the velocity inside `|v| <= max_speed` closest to `v_pref` satisfying all half-planes; when over-constrained in tight passages or crowd crushes, run RVO2's `linearProgram3` projection to find the deterministic velocity minimizing worst-case constraint violation.
- **Rationale:** Gives `gen-crowds` a second, fast, mathematically well-understood steering backend directly behind the already-declared `SimConfig(steering="orca")` API for A/B benchmarking against `"powerlaw"` while honoring best-effort degradation via LP3.
- **Alternatives considered:** Linking external `RVO2` (rejected—unneeded dependency when `gen-crowds` already owns `Bvh2D`, `SpatialHash`, and `Vec2`, and custom C++20 lets us share adaptive radii and non-holonomic integration cleanly).

### 3. Surface-validity boundary sliding inside `WorldStepper::step` (no hard body-radius projection)
- **Decision:** After `integrate_human_kinematics(next, param, desired, dt_s)` in `cpp/src/sim/world_stepper.cpp`, when `next` is neither actively crossing an `"off_mesh_link"` portal nor stepping onto a valid `cmd.target_surface_id`:
  - Check `locate_surface(*nav_mesh_, next.position, next.surface_id)`.
  - If `!loc.on_surface`, run a smooth **boundary slide** using `query_clearance(*nav_mesh_, next.position, next.surface_id)`: project the attempted horizontal step `(next.xy - current.xy)` onto the boundary tangent, clamp onto `nearest_boundary_xy - outward_normal_xy * 1e-3` (re-verifying `on_surface` and falling back to `current.position` if an acute corner prevents sliding), and reconcile `next.velocity` and `next.speed_mps` with the realized displacement.
  - Do NOT force `wall_clearance >= body_radius_m` or push pairs apart by `>= 2 * body_radius_m` positionally.
- **Rationale:** Keeps every non-portal avatar on valid walkable polygons (`wall_clearance >= 0.0` m, valid 3D `z` elevation) while eliminating the wall-vs-neighbor ping-pong jitter caused by hard body-radius projection in narrow real scenes.
- **Alternatives considered:** Hard iterative `ClearanceProjector` enforcing `>= body_radius_m` wall and `>= 2 * body_radius_m` pairwise separation (rejected per project best-effort requirement—impossible to satisfy when scene geometry is narrower than the combined diameters and causes kinematic jitter).

### 4. Best-effort tight-corridor route fallback in `Simulation`
- **Decision:** Add `allow_tight_corridor_fallback: bool = True` to `SimConfig` (`src/gen_crowds/sim/types.py`). Keep `NavScene.find_path` strictly honoring its `planning_radius_m` argument. Inside `Simulation._plan_route` (`src/gen_crowds/sim/simulation.py`):
  1. Attempt `self._scene.find_path(..., role=role, planning_radius_m=spec.profile.planning_radius_m)`.
  2. If `not path.found` and `self._config.allow_tight_corridor_fallback` and `spec.profile.planning_radius_m > 0.0`, retry once with `spec.profile.body_radius_m` (when strictly smaller than `planning_radius_m`), and if still unfound retry once with `0.0` (still enforcing portal `allowed` and `role` permissions).
  3. Whenever a fallback succeeds, append a deterministic warning string to `self._degraded_route_warnings` (deduplicated per `(avatar_id, target_surface, used_radius)`) so `Stage1Audit.degraded_route_warnings` surfaces the tight squeeze explicitly.
- **Rationale:** Preserves Slice 2's exact geometric passability contract on direct `NavScene.find_path` calls and always prefers wide `>= 2 * planning_radius_m` corridors whenever available, while preventing avatars in cramped real scenes from getting stranded when only a narrow physical passage exists.
- **Alternatives considered:** Replacing A* edge pruning with soft costs inside `NavMeshPathfinder` (rejected—breaks existing Slice 2 spec contract where exclusively narrow `0.55 m` passages return `found = False` for `r = 0.35 m`).

### 5. Honest best-effort breach and overlap telemetry in `Stage1Audit`
- **Decision:** Extend `Stage1Audit` (`src/gen_crowds/sim/trace.py`) with three backward-compatible fields (with safe defaults):
  - `pairwise_overlap_duration_s: float = 0.0`: sum over all compatible same-level avatar pairs `(i < j)` of `(overlapping_tick_count * dt_s)` where horizontal center distance `< body_radius_i + body_radius_j - 1e-6`.
  - `wall_breach_duration_s: float = 0.0`: sum over all avatars of `(breaching_tick_count * dt_s)` where `wall_clearance_m < body_radius_m - 1e-6`.
  - `degraded_route_warnings: tuple[str, ...] = ()`: ordered warnings collected whenever `Simulation` invoked tight-corridor fallback.
  Pass `body_radii_m: Mapping[str, float] | None = None` and `degraded_route_warnings: Sequence[str] = ()` as optional keyword arguments to `build_simulation_trace(...)` (wired automatically from `Simulation.build_trace()`).
- **Rationale:** Mirrors `realworks/main`'s separation between best-effort planning and honest post-run certification (`assessment.py`), giving downstream Stage 2/5 stages exact quantitative metrics to decide strict vs. degraded acceptance without altering the canonical trace fingerprint schema.
- **Alternatives considered:** Raising runtime exceptions on overlap or wall-margin dips (rejected—contradicts best-effort simulation in cramped real scenes).

## Risks / Trade-offs

- **Head-on deadlock in narrow single-lane doorways (`1.20 m` wide) without Slice 4 `PortalArbiter`** → Under best-effort local steering alone, two opposing avatars entering a `1.20 m` corridor simultaneously may either slow down/stall (flagged by `deadlock_warnings`) or squeeze past with temporary body-margin overlap (flagged by `pairwise_overlap_duration_s` / `wall_breach_duration_s`). Document this honestly in `docs/stage1-simulator.md` as the Slice 4 scope boundary, while verifying clean zero-overlap passes in open spaces, crossings, circle swaps, and wider corridors.
- **Parameter sensitivity between PowerLaw and ORCA under non-holonomic yaw limits** → Because `integrate_human_kinematics` caps yaw turn rate (`max_yaw_rate_rad_s`) and scales speed by `cos(heading_error)`, aggressive instantaneous velocity changes from ORCA or PowerLaw could cause excessive braking if `tau` is too short. Using anticipatory horizons (`tau_agent = 2.5–3.0 s`) and heading-stability thresholding (`|v_des| > 0.08 m/s`) produces gentle, continuous steering curves validated directly by kinematic-bounds tests and multi-agent crossing benchmarks.
- **Boundary sliding across `"on_mesh_seam"` portals** → If an avatar is actively crossing an `"on_mesh_seam"` portal (`!cmd.active_portal_id.empty()`), clamping back to the *source* surface's edge would prevent it from stepping across the seam into the destination surface! Therefore, `WorldStepper::step` checks destination-surface containment (`cmd.target_surface_id` / portal destination) *before* applying boundary sliding to the source surface.
- **Existing test expecting `NotImplementedError` for `"powerlaw"` / `"orca"`** → `tests/unit/test_minds_and_config.py::test_unimplemented_steering_backends_raise_not_implemented` explicitly asserts the old Slice 0 stub error; update it to verify that unsupported backend names raise `ValueError` while `"stub"`, `"powerlaw"`, and `"orca"` all initialize and run explicitly.
