# Design

## Context

Stage 1 Slices 1–3 established the canonical `NavScene` model (`ConvexNavSurface`, `Portal`, `Bottleneck`, `Place`), clearance-aware `NavMeshPathfinder` returning both `portal_ids` and `bottleneck_ids`, C++20 best-effort `"powerlaw"` and `"orca"` steering with smooth boundary sliding and stationary gaze alignment (`apply_gaze_if_needed`), and the lossless `SimulationTrace` / `BehaviorSpan` / `Stage1Audit` contract.

Codebase inspection highlights four existing hooks that directly shape Slice 4:

- `Simulation.__init__` accepts an optional `portal_arbiter: PortalArbiter | None = None`, currently defaulting to `PassthroughPortalArbiter()`.
- `NavScene` already validates and serializes `Portal.lane_capacity`, `Portal.staging_points_xyz`, `Bottleneck.cross_section_xyz`, `Bottleneck.lane_capacity`, `Bottleneck.staging_points_xyz`, and `Place.{capacity, gaze_target_xyz, queue_anchor_xyz, queue_direction_xy, dwell_range_s, action_tags}`—none of which are consumed during simulation stepping yet.
- `Simulation._build_steering_command` currently disables motion (`active_move = False`) for any `decision.mode != "move"`, meaning `"yield"` and `"queue"` decisions with a staging/queue `target_xyz` cannot walk to their waiting mark unless command dispatch is extended.
- C++20 `WorldStepper` and `integrate_human_kinematics` already turn stationary avatars smoothly toward `SteeringCommand.gaze_target_xyz` within `max_yaw_rate_rad_s`, so gaze-aligned dwells and doorway/queue facing require zero C++ ABI changes.

## Goals / Non-Goals

**Goals:**
- Resolve opposing traffic cleanly at narrow `lane_capacity == 1` portals and same-surface bottlenecks (`1.20 m` single-lane doorways, stairs, ramps) with deterministic right-of-way, staging-point yielding, and anti-starvation fairness.
- Activate `DeterministicPortalArbiter` automatically for `"powerlaw"` and `"orca"` simulations while preserving 100% backward compatibility with existing `"stub"` tests and explicit `portal_arbiter` overrides.
- Consume `Place` capacity, queue geometry, dwell ranges, action tags, and gaze targets so crowds occupy distinct slots, line up cleanly when places are full, and face landmarks during dwells.
- Support deterministic `Persona` variation, patience-driven queue rerouting, social companion pairs (`CompanionMind`), and configurable non-urgent behavioral-state hysteresis (`SimConfig.min_state_dwell_s`) to produce Stage 2-friendly `BehaviorSpan` timelines.
- Preserve bit-for-bit determinism across repeated runs with identical seeds and keep zero new third-party dependencies.

**Non-Goals:**
- Stage 2 Motion-Act editorial compilation, Stage 3 neural skeleton generation (Kimodo), Stage 4 3D contact grounding, or Stage 5 joint 3D skeleton retakes.
- Hard collision-projection snap-back (avoidance remains best-effort with surface-valid boundary sliding).
- Large crowd flocking / multi-agent formation planning beyond 2-avatar social pairs.
- DSGen (`datagen-aigc-render`) runtime adapter wiring.

## Decisions

### 1. Unified `DeterministicPortalArbiter` over `Portal`s and `Bottleneck`s

**Decision:** Implement `DeterministicPortalArbiter(scene: NavScene, ...)` in `src/gen_crowds/sim/portal_arbitration.py`, conforming to the existing `PortalArbiter` protocol (`arbitrate(observations, decisions)`) while also supporting an optional route-context injection hook (`set_route_context(...)`) called by `Simulation` immediately before `arbitrate(...)`.

**Rationale:**
- Keeping `arbitrate(observations, decisions)` unchanged preserves 100% compatibility with user-authored custom `PortalArbiter` classes.
- Injecting planned route metadata (`portal_ids`, `bottleneck_ids`, upcoming waypoints) lets the arbiter know accurately which avatars intend to traverse a bottleneck or portal even before they step onto its cross-section, without re-running `find_path` inside the arbiter.
- Unifying `Portal` and `Bottleneck` handling under one internal passage descriptor (`passage_id`, `lane_capacity`, side classification, entry/exit points, `staging_points_xyz`) eliminates duplicate reservation logic.

**Passage reservation & fairness rules:**
1. **Eligibility & lane-capacity semantics:** Any `Portal` or `Bottleneck` with `allowed=True` and `lane_capacity >= 1` is tracked. Passages with `lane_capacity == 1` enforce direction-exclusive single-avatar reservation; passages with `lane_capacity >= 2` allow concurrent bidirectional flow up to `lane_capacity` holders and yield only overflow approaches beyond `lane_capacity`.
2. **Side classification & approach detection:**
   - For a `Bottleneck` with cross-section `(A, B)`, midpoint `M = (A + B) / 2`, and unit normal `N = rot90(normalize(B - A))`, side is `0` if `dot(pos - M, N) >= 0` else `1`. An avatar is approaching when on `bottleneck.surface_id`, within `approach_radius_m` (default `2.2 m`) of segment `(A, B)`, and either its planned route lists `bottleneck_id` or its active move target lies on the opposite side of `(A, B)`.
   - For a `Portal`, side `0` is `from_surface_id` (approaching `from_point_xyz`) and side `1` is `to_surface_id` (approaching `to_point_xyz`). An avatar is committed when `obs.active_portal_id == portal_id` or its route crosses `portal_id` within `approach_radius_m`.
3. **Reservation grant, watchdog telemetry & anti-starvation:**
   - Existing active holders retain their reservation until they clear the far side by `exit_clear_margin_m` (`0.75 m`), change goal away from the passage, or exceed a safety watchdog timeout (`reservation_timeout_s = 8.0 s`) so no stalled avatar permanently locks a doorway; any watchdog-forced release records a descriptive warning surfaced in `Stage1Audit.deadlock_warnings`.
   - When `len(holders) < lane_capacity` (strictly `len(holders) == 0` for `lane_capacity == 1`, or any free slot for `lane_capacity >= 2`), waiting avatars are ranked deterministically by: (a) cohesive same-side companion follow-through (a `CompanionMind` avatar trailing immediately behind a leader who just traversed the same passage gets sequential single-file priority on that side before flipping direction, subject to the anti-starvation cap), (b) anti-starvation side flip (after `max_consecutive_same_side = 2` releases on side `S` while side `1 - S` is waiting, side `1 - S` wins next), (c) higher `MindDecision.priority`, (d) earlier queue arrival timestamp, (e) shorter horizontal distance to the entrance, and (f) lexicographical `avatar_id`.
4. **Staging position selection:**
   - Use the matching approach-side point from `staging_points_xyz` when declared on the `Bottleneck` or `Portal`.
   - When `staging_points_xyz` is omitted, project a deterministic fallback `1.25 m` back along the approach normal (offset `0.30 m` to the right-hand side) and validate it with `scene.locate_surface`; if off-mesh, shrink the offset or hold at the avatar's current valid position.
   - When `k >= 1` avatars wait on the same side, stagger rank `k` backward by `0.85 m` along the approach vector (clamped on-surface) to prevent waiting avatars from stacking onto one coordinate.
   - Emit `MindDecision(mode="yield", target_xyz=stage_pt, target_surface_id=obs.surface_id, preferred_speed_mps=min(obs.preferred_speed_mps, 0.9), gait=..., action_tag="yield_passage", goal_id=dec.goal_id, gaze_target_xyz=passage_mid, portal_id=portal_id, bottleneck_id=bottleneck_id, priority=dec.priority)` where `portal_id` is set only for cross-surface `Portal` passages and `bottleneck_id` is set only for same-surface `Bottleneck` passages (both preserved as distinct optional fields on `BehaviorSpan` and included in the deterministic trace SHA-256 fingerprint).

**Default selection in `Simulation`:**
- When `portal_arbiter is None`: attach `DeterministicPortalArbiter(scene)` if `config.steering in ("powerlaw", "orca")`; otherwise attach `PassthroughPortalArbiter()` for `"stub"`.
- Always use the caller's `portal_arbiter` verbatim whenever explicitly provided (including `PassthroughPortalArbiter()` to opt out under `"powerlaw"`/`"orca"`).

### 2. Staging & Queue Target Motion inside `Simulation`

**Decision:** Extend `Simulation._build_steering_command` so `decision.mode in ("move", "yield", "queue")` with a non-null `target_xyz` and `preferred_speed_mps > 0` routes and moves smoothly to `target_xyz`, then halts (`active_move = False`) once within `staging_tolerance_m = 0.25 m` on the target surface while preserving `gaze_target_xyz`.

**Rationale:**
- Yielding avatars need to step clear of a doorway mouth onto their staging mark rather than freezing inside the threshold, and queuing avatars need to walk up to their assigned queue mark and advance forward one slot as the line moves.
- Critically, `"goal_reached"` events remain gated strictly on `decision.mode == "move"`, so reaching a staging point or queue mark never prematurely completes the avatar's underlying goal or advances `GoalQueueMind`.
- In `trace.py`, deadlock stall detection already checks `span.mode == "move"`, so intentional waiting in `"yield"` or `"queue"` modes will not raise false stall warnings.

### 3. Deterministic `PlaceSlotAllocator` & Place Queuing

**Decision:** Add an internal `PlaceSlotAllocator` module (`src/gen_crowds/sim/place_manager.py`) owned by `Simulation` that assigns standing slots and FIFO queue slots across all `NavScene.places` before `_evaluate_minds`.

**Slot & queue geometry:**
- **Standing slots (`capacity`):** For `capacity == 1`, slot `0` is `place.position_xyz`. For `capacity > 1`, distribute slots evenly on a circle of radius `r = min(max(0.40, 0.65 * place.radius_m), max(0.0, place.radius_m - 0.12))` anchored toward `gaze_target_xyz` (when set), validating every slot with `scene.locate_surface(..., preferred_surface_id=place.surface_id)` and retaining valid on-surface coordinates (falling back to `place.position_xyz` if a tight place cannot fit distinct ring slots).
- **Queue marks (rank `k = 0, 1, ...`):** If `place.queue_anchor_xyz` is set, start at `queue_anchor_xyz` and step by `k * 0.90 m` along `place.queue_direction_xy` (or the unit vector from `place.position_xyz` toward `queue_anchor_xyz` when `queue_direction_xy` is `None`). If `queue_anchor_xyz` is `None`, start at `place.radius_m + 0.90 m` opposite the gaze bearing (or toward the arriving avatar) and step by `k * 0.90 m`. Each mark is validated on `place.surface_id` (clamping to the last valid on-surface step along the line).
- **Lifecycle:** An avatar claims a slot (or enters the FIFO queue if full) when its active decision targets `place_id` and it is within `place.radius_m + 2.5 m` (or already dwelling/queuing there), and releases its slot/queue entry immediately as soon as its active decision no longer targets `place_id` (including upon transitioning to `queue_complete` idle hold).
- **Observation & Mind integration:** Extend `PlaceObs` with backward-compatible default fields (`queue_count`, `assigned_slot_xyz`, `assigned_queue_rank`, `assigned_queue_xyz`, `dwell_range_s`, `action_tags`) and add `BottleneckObs` to `Observation.bottlenecks`. `GoalQueueMind` and `UtilityRoamMind` move to `assigned_slot_xyz` when slotted, emit `mode="queue"` targeting `assigned_queue_xyz` when queued, and fall back to `place.dwell_range_s` / `place.action_tags[0]` when not explicitly overridden. `GoalQueueMind` waits faithfully in `"queue"` until promoted (honoring scripted director beats), whereas `UtilityRoamMind` applies `Persona.patience_s` to abandon long queues for alternate reachable places.

### 4. `Persona`, Patience Rerouting, and `CompanionMind`

**Decision:** Add a frozen `Persona` dataclass in `src/gen_crowds/sim/types.py` attached optionally to `AvatarProfile.persona: Persona | None = None` (plus `Persona.sample(rng)` deterministic factory) and a `CompanionMind` policy in `src/gen_crowds/sim/mind.py`.

- **`Persona` fields (all validated, backward-compatible defaults):**
  - `pace_scale: float = 1.0` (`> 0`, clamps effective speed into `[profile.min_speed_mps, profile.max_speed_mps]`)
  - `dwell_scale: float = 1.0` (`> 0`, scales roaming dwell durations)
  - `patience_s: float = 6.0` (`>= 0`, maximum continuous queue wait before `UtilityRoamMind` abandons a full place for an alternative reachable place)
  - `place_affinities: Mapping[str, float]` (optional additive utility weights by `place_id`)
- **`CompanionMind(leader_id, side_offset_m=0.75, follow_distance_m=1.15, ...)`:**
  - `Simulation` exposes a compact `peers: Mapping[str, PeerObs]` (position, velocity, heading, surface, active mode, active place, gaze target) on `Observation` for referenced companion leaders (or all avatars' minimal read-only state via `PeerObs`), allowing `CompanionMind` to stay coordinated across corners or multi-level portals even when momentarily outside `sensing_radius_m`.
  - When leader is moving: computes a side-by-side target (`leader_pos + right_vec * side_offset_m - fwd_vec * 0.20`) if it lies on leader's surface with boundary clearance `>= body_radius_m`; otherwise falls back smoothly to a single-file trailing point `follow_distance_m` behind leader so pairs file cleanly through narrow aisles and doorways!
  - When leader is dwelling (`mode in ("hold", "interact")`): navigates to a validated adjacent walkable stand point near leader without consuming a `Place` slot or entering the place's FIFO queue (keeping pairs together even at `capacity = 1` landmarks), rotates toward leader or leader's `gaze_target_xyz`, and emits `mode="interact"` with `interaction_peer_id=leader_id`.

### 5. Behavioral-State Hysteresis (`SimConfig.min_state_dwell_s`)

**Decision:** Add `min_state_dwell_s: float = 1.5` (validated `>= 0.0`) to `SimConfig`, exposed read-only via `Observation.min_state_dwell_s` and enforced inside built-in autonomous minds (`UtilityRoamMind`, `CompanionMind`) using `MindState.last_state_change_s` / `MindState.last_mode` / `MindState.last_gait`, while leaving `Simulation` transparent for custom `Mind` implementations and explicit `GoalQueueMind` goal steps.

- Non-urgent transitions inside built-in autonomous minds (e.g., changing roaming speed/gait class mid-walk or prematurely swapping roaming place targets) are held until `obs.time_s - state.last_state_change_s >= obs.min_state_dwell_s`.
- Urgent transitions bypass hysteresis immediately: arbiter `"yield"` preemption, `"goal_reached"`, `"portal_blocked"`, queue-to-slot promotion, patience expiration, and explicit `GoalQueueMind` goal advancement.
- Keeping `Simulation` transparent preserves exact tick-level control for caller-authored custom `Mind` implementations (which can opt into hysteresis by reading `obs.min_state_dwell_s`), while `min_state_dwell_s = 1.5 s` keeps short 2–5 s episodes snappy and suppresses 5 Hz tactical-tick span chatter.

## Risks / Trade-offs

- **Risk: Changing default arbiter on `"powerlaw"`/`"orca"` alters Slice 3 trajectories on scenes with bottlenecks.**
  - *Mitigation:* Existing Slice 3 multi-agent open-space tests (`circle_swap`, `head_on`, `island_courtyard`) contain no narrow bottlenecks or portals, so they remain unchanged; scenes WITH bottlenecks (e.g., narrow doorways, Vinyl, Bandstand) strictly *improve* (eliminating head-on doorway stalls), and callers can always pass `portal_arbiter=PassthroughPortalArbiter()` to compare raw local steering vs. arbitrated flow.
- **Risk: Overly aggressive bottleneck approach radius could cause avatars walking *past* (not *through*) a doorway to yield unnecessarily.**
  - *Mitigation:* Gate bottleneck participation on planned route membership (`bottleneck_id in route.bottleneck_ids`) whenever a route is active, falling back to cross-plane target geometry only for direct/custom mind moves without cached routes.
- **Risk: Two avatars in a narrow `1.20 m` corridor holding at staging points could still interact with `PowerLaw`/`ORCA` local wall repulsion.**
  - *Mitigation:* Choose staging points at least `1.25 m` clear of the constriction mouth (preferring authored `staging_points_xyz`), verify on-surface clearance, and test explicitly across both `"powerlaw"` and `"orca"` on the frozen `1.20 m` doorway and 8-room chain benchmarks.
- **Risk: Queue overflow in cramped indoor rooms (e.g., Vinyl) where straight-line queue points hit a wall.**
  - *Mitigation:* Validate every queue mark against `scene.locate_surface` and clamp along the last valid on-surface point (with lateral fallback), keeping queue placement strictly best-effort and grounded on walkable polygons.
