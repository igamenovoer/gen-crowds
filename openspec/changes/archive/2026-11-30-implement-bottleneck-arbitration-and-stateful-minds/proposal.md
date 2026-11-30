# Proposal

## Why

With Slices 1–3 complete, `gen-crowds` bakes canonical 3D `NavScene` worlds, plans clearance-aware multi-surface routes, and runs best-effort C++20 `"powerlaw"` and `"orca"` local steering, yet two Stage 1 gaps still limit crowd realism and downstream motion quality: (1) `Simulation` still defaults to `PassthroughPortalArbiter`, so opposing avatars meeting at narrow `1.20 m` single-lane doorways or staircases can deadlock or brush past each other without right-of-way yielding; and (2) built-in minds ignore `Place` affordances (`capacity` slots, `queue_anchor_xyz`, `queue_direction_xy`, `dwell_range_s`, `action_tags`), lack persona diversity and social pair coordination, and have no behavioral-state hysteresis to prevent rapid span flickering before Stage 2 Motion-Act compilation. Completing Stage 1 Slice 4 closes the CPU autonomous crowd simulation pillar cleanly before moving on to Stage 2–5 neural motion integration.

## What Changes

- Implement a deterministic active right-of-way arbiter (`DeterministicPortalArbiter`) over both cross-surface `Portal`s and same-surface `Bottleneck`s, enforcing `lane_capacity` reservations, prioritizing avatars already committed inside or closer to the constriction, directing yielding avatars cleanly to `staging_points_xyz` (or safe fallback approach spots) in `"yield"` / `"queue"` modes, and preventing head-on doorway stalls and indefinite starvation.
- Auto-enable `DeterministicPortalArbiter` in `Simulation` by default when `config.steering` is `"powerlaw"` or `"orca"` and no explicit `portal_arbiter` is passed, while preserving `PassthroughPortalArbiter` as the default for `"stub"` (and honoring any caller-supplied `PortalArbiter` override) so existing stub tests and custom arbiters remain 100% backward compatible.
- Extend `Simulation` steering-command dispatch so `"yield"` and `"queue"` decisions carrying a staging or queue `target_xyz` advance smoothly to their waiting mark (and hold/orient there once reached) instead of halting mid-corridor, and enrich `Observation` with structured bottleneck/portal congestion and place slot/queue snapshots.
- Add deterministic `Place` affordance management (`PlaceSlotAllocator` / place queuing) so avatars assigned to or roaming toward a `Place` stand on distinct non-overlapping walkable slots within `place.radius_m`, form orderly lines along `queue_anchor_xyz` and `queue_direction_xy` in `"queue"` mode when `capacity` is full, respect `dwell_range_s` / `action_tags`, and face `gaze_target_xyz` during `"interact"` / `"hold"` dwells.
- Introduce deterministic `Persona` profiles (pace/gait multiplier, dwell preference, patience threshold for rerouting when queued/blocked) and social companion pairing (`CompanionMind` / paired goal coordination where a companion walks beside or closely follows a leader, shares dwells/gaze, and records `interaction_peer_id` on `BehaviorSpan`s).
- Add behavioral-state hysteresis (`min_state_dwell_s` configurable via `SimConfig`, defaulting to a clean multi-second floor for non-urgent roaming/pace transitions while allowing immediate preemption for safety `"yield"`, `"goal_reached"`, and `"portal_blocked"` events) so `SimulationTrace.behavior_spans` remain stable for Stage 2 Motion-Act compilation.
- Add comprehensive unit, integration, and real-scene benchmark tests (opposing `1.20 m` single-lane doorway, `0.60 m` impassable negative control, multi-room chain, place queuing + gaze orientation, social pair navigation, behavioral hysteresis stability, and multi-persona Vinyl / Bandstand runs) and update `docs/stage1-simulator.md`.

## Capabilities

### New Capabilities
- `bottleneck-arbitration`: Deterministic right-of-way reservation, priority arbitration, staging-point yielding, and deadlock/starvation prevention across narrow cross-surface `Portal`s and same-surface `Bottleneck`s.
- `stateful-crowd-minds`: Deterministic place slot allocation and queuing, gaze-oriented dwell interactions, randomized `Persona` profiles with patience-based rerouting, social companion pairing, and behavioral-state hysteresis for clean multi-second intent spans.

### Modified Capabilities
- `autonomous-crowd-simulation`: Auto-select `DeterministicPortalArbiter` for `"powerlaw"`/`"orca"` (preserving `PassthroughPortalArbiter` for `"stub"` and explicit overrides), allow `"yield"` and `"queue"` decisions with staging/queue targets to move smoothly to their waiting positions, extend `Observation` with bottleneck/portal congestion and place-queue state, and accept optional `Persona` and hysteresis parameters on `AvatarProfile`/`SimConfig`.
- `simulation-trace-output`: Add optional `bottleneck_id: str | None = None` alongside `portal_id` on `BehaviorSpan` (and `MindDecision`) so same-surface bottleneck yields and cross-surface portal traversals preserve distinct `NavScene` namespaces cleanly.

## Impact

- **Python Simulator (`src/gen_crowds/sim/`):** Updates `portal_arbitration.py` (add `DeterministicPortalArbiter`), `types.py` (add `Persona`, `SimConfig.min_state_dwell_s` / arbitration knobs), `observation.py` (add `BottleneckObs`, extend `PortalObs` and `PlaceObs`), `mind.py` (add slot/queue awareness, persona traits, patience rerouting, behavioral hysteresis, and `CompanionMind`), `simulation.py` (auto-arbiter selection, place slot/queue coordination, staging-target motion in `"yield"`/`"queue"` modes, route-to-bottleneck awareness), and `__init__.py` public exports.
- **C++20 Core (`cpp/`):** No mandatory ABI break; existing C++20 `WorldStepper`, `PowerLaw`, `ORCA`, `NavMeshPathfinder`, and `apply_gaze_if_needed` already support smooth gaze alignment and boundary sliding (targeted minor tuning only if doorway staging tests expose edge-case clearance issues).
- **Dependencies:** Zero new Python or C++ dependencies (`numpy>=2.0` remains sole runtime dependency).
- **Tests & Docs (`tests/`, `docs/`):** Adds dedicated unit/integration suites for bottleneck arbitration, place queuing, personas, social pairs, and behavioral hysteresis; updates `docs/stage1-simulator.md`.
- **Downstream systems:** Closes Stage 1 cleanly inside `gen-crowds`; Stage 2 Motion-Act Compiler, Kimodo backend, and DSGen adapters remain separate follow-up changes.
