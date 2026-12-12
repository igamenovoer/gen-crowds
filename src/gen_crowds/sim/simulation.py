"""Deterministic Stage 1 crowd simulation engine with step() and run() APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import math
from types import MappingProxyType

import numpy as np

from gen_crowds import _core
from gen_crowds.scene import NavScene

from .mind import GoalQueueMind, Mind, MindState
from .observation import BottleneckObs, NeighborObs, Observation, PeerObs, PlaceObs, PortalObs
from .place_manager import PlaceSlotAllocator
from .replay import RecordedTrajectory, sample_clock
from .portal_arbitration import (
    DeterministicPortalArbiter,
    PassthroughPortalArbiter,
    PortalArbiter,
)
from .trace import AvatarTrace, SimulationTrace, build_simulation_trace, compress_behavior_spans
from .types import AvatarSpec, MindDecision, SimConfig, SteeringBackend


@dataclass(frozen=True, slots=True)
class AvatarFrame:
    """Single-tick kinematic and surface snapshot for one avatar."""

    avatar_id: str
    position_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    heading_rad: float
    speed_mps: float
    surface_id: str
    active_portal_id: str | None
    wall_clearance_m: float
    nearest_neighbor_dist_m: float


@dataclass(frozen=True, slots=True)
class StepSnapshot:
    """Immutable snapshot returned after advancing one simulation tick."""

    step_index: int
    time_s: float
    frames: Mapping[str, AvatarFrame]
    decisions: Mapping[str, MindDecision]


@dataclass
class _ActiveRoute:
    """Cached multi-waypoint route state for one avatar."""

    goal_xyz: tuple[float, float, float]
    goal_surface_id: str
    waypoints_xyz: tuple[tuple[float, float, float], ...]
    waypoint_surfaces: tuple[str, ...]
    waypoint_portals: tuple[str | None, ...]
    waypoint_index: int
    found: bool
    portal_ids: tuple[str, ...] = ()
    bottleneck_ids: tuple[str, ...] = ()


def _steering_enum(name: SteeringBackend) -> _core.SteeringKind:
    if name == "stub":
        return _core.SteeringKind.STUB
    if name == "powerlaw":
        return _core.SteeringKind.POWERLAW
    if name == "orca":
        return _core.SteeringKind.ORCA
    raise ValueError(f"Unsupported steering backend: {name!r}")


def _derive_avatar_rng(world_seed: int, avatar_id: str) -> np.random.Generator:
    digest = sha256(f"{world_seed}:{avatar_id}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:16], byteorder="little", signed=False)
    return np.random.default_rng(seed_int)


def _frame_from_core(state: _core.AgentState) -> AvatarFrame:
    return AvatarFrame(
        avatar_id=state.id,
        position_xyz=(float(state.position[0]), float(state.position[1]), float(state.position[2])),
        velocity_xyz=(float(state.velocity[0]), float(state.velocity[1]), float(state.velocity[2])),
        heading_rad=float(state.heading_rad),
        speed_mps=float(state.speed_mps),
        surface_id=str(state.surface_id),
        active_portal_id=state.active_portal_id or None,
        wall_clearance_m=float(state.wall_clearance_m),
        nearest_neighbor_dist_m=float(state.nearest_neighbor_dist_m),
    )


class Simulation:
    """Deterministic, steppable Stage 1 crowd simulation backed by C++20 WorldStepper."""

    def __init__(
        self,
        scene: NavScene,
        avatars: Sequence[AvatarSpec],
        *,
        seed: int = 0,
        config: SimConfig | None = None,
        portal_arbiter: PortalArbiter | None = None,
        replay_trajectories: Sequence[RecordedTrajectory] = (),
        timestamps_s: Sequence[float] | None = None,
    ) -> None:
        if not isinstance(scene, NavScene):
            raise TypeError("scene must be a compiled NavScene instance")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        self._scene = scene
        self._seed = int(seed)
        self._config = config if config is not None else SimConfig()
        recordings = tuple(replay_trajectories)
        if any(not isinstance(r, RecordedTrajectory) for r in recordings):
            raise TypeError("replay_trajectories must contain RecordedTrajectory")
        self._replay = {r.avatar_id: r for r in recordings}
        if len(self._replay) != len(recordings):
            raise ValueError("Duplicate recorded avatar_id")
        self._clock = sample_clock(timestamps_s) if timestamps_s is not None else (
            recordings[0].timestamps_s if recordings else None
        )
        if self._clock is not None:
            if not math.isclose(float(self._clock[1] - self._clock[0]), self._config.dt_s, rel_tol=0, abs_tol=min(1e-8, self._config.dt_s / 4)):
                raise ValueError("Recorded clock rate differs from simulation dt_s")
            if any(not np.array_equal(r.timestamps_s, self._clock) for r in recordings):
                raise ValueError("Recorded trajectories must have the exact same clock")
        for recording in recordings:
            if set(recording.surface_ids) - set(scene.surfaces):
                raise ValueError(f"{recording.avatar_id}: unknown recorded surface")
            if {p for p in recording.active_portal_ids if p is not None} - set(scene.portals):
                raise ValueError(f"{recording.avatar_id}: unknown recorded portal")
        if portal_arbiter is not None:
            self._portal_arbiter: PortalArbiter = portal_arbiter
        elif self._config.steering in ("powerlaw", "orca"):
            self._portal_arbiter = DeterministicPortalArbiter(scene)
        else:
            self._portal_arbiter = PassthroughPortalArbiter()
        self._mind_interval_ticks = max(
            1, round(1.0 / (self._config.mind_hz * self._config.dt_s))
        )

        seen_ids: set[str] = set()
        self._specs: list[AvatarSpec] = []
        self._minds: list[Mind | None] = []
        self._mind_states: list[MindState | None] = []
        initial_core_states: list[_core.AgentState] = []
        core_params: list[_core.AgentParams] = []

        if {s.avatar_id for s in avatars} & set(self._replay):
            raise ValueError("Replay and simulated actor IDs must be disjoint")
        all_specs = [*avatars, *(AvatarSpec(r.avatar_id, tuple(r.positions_xyz[0]), profile=r.profile,
                                          start_heading_rad=float(r.headings_rad[0]),
                                          start_surface_id=r.surface_ids[0]) for r in recordings)]
        for spec in all_specs:
            if spec.avatar_id in seen_ids:
                raise ValueError(f"Duplicate avatar_id: {spec.avatar_id!r}")
            seen_ids.add(spec.avatar_id)
            if spec.start_surface_id is not None and spec.start_surface_id not in scene.surfaces:
                raise ValueError(
                    f"Avatar {spec.avatar_id!r} references unknown start_surface_id {spec.start_surface_id!r}"
                )
            self._specs.append(spec)
            recording = self._replay.get(spec.avatar_id)
            mind = None if recording is not None else (spec.mind if spec.mind is not None else GoalQueueMind(()))
            if hasattr(mind, "_bind_scene"):
                mind._bind_scene(scene)  # type: ignore[attr-defined]
            self._minds.append(mind)
            self._mind_states.append(None if recording is not None else MindState(rng=_derive_avatar_rng(self._seed, spec.avatar_id)))

            st = _core.AgentState()
            st.id = spec.avatar_id
            st.position = spec.start_xyz
            st.heading_rad = float(spec.start_heading_rad)
            st.surface_id = spec.start_surface_id or ""
            initial_core_states.append(recording.state(0) if recording is not None else st)

            pr = _core.AgentParams()
            pr.is_replay = recording is not None
            pr.body_radius_m = spec.profile.body_radius_m
            pr.planning_radius_m = spec.profile.planning_radius_m
            pr.height_m = spec.profile.height_m
            pr.max_speed_mps = spec.profile.max_speed_mps
            pr.max_accel_mps2 = spec.profile.max_accel_mps2
            pr.max_decel_mps2 = spec.profile.max_decel_mps2
            pr.max_yaw_rate_rad_s = spec.profile.max_yaw_rate_rad_s
            pr.sensing_radius_m = spec.profile.sensing_radius_m
            pr.role = spec.profile.role
            core_params.append(pr)

        self._stepper = _core.WorldStepper(
            scene.nav_world,
            initial_core_states,
            core_params,
            _steering_enum(self._config.steering),
            self._config.vertical_tolerance_m,
        )

        self._step_index = 0
        self._time_s = float(self._clock[0]) if self._clock is not None else 0.0
        self._avatar_ids: tuple[str, ...] = tuple(spec.avatar_id for spec in self._specs)
        self._companion_ids: frozenset[str] = frozenset(
            spec.avatar_id
            for spec, mind in zip(self._specs, self._minds)
            if isinstance(getattr(mind, "leader_id", None), str)
            and bool(getattr(mind, "leader_id", None))
        )
        self._place_allocator = PlaceSlotAllocator(scene)
        self._mind_decisions: list[MindDecision] = [
            MindDecision(mode="hold", gait="stand", action_tag="stand_idle")
            for _ in self._specs
        ]
        self._active_decisions: list[MindDecision] = [
            MindDecision(mode="hold", gait="stand", action_tag="stand_idle")
            for _ in self._specs
        ]
        self._pending_events: list[list[str]] = [[] for _ in self._specs]
        self._intent_routes: list[_ActiveRoute | None] = [None for _ in self._specs]
        self._active_routes: list[_ActiveRoute | None] = [None for _ in self._specs]
        self._path_replan_counts: list[int] = [0 for _ in self._specs]
        self._degraded_route_warnings: list[str] = []
        self._degraded_warning_keys: set[tuple[str, str, float]] = set()

        # Trace recording buffers (frame 0 recorded at t = 0.0).
        self._timestamps_s: list[float] = []
        self._recorded_frames: list[list[AvatarFrame]] = [[] for _ in self._specs]
        self._recorded_decisions: list[list[MindDecision]] = [[] for _ in self._specs]

        self._evaluate_minds(force_all=True)
        self._record_current_tick()

    @property
    def scene(self) -> NavScene:
        return self._scene

    @property
    def portal_arbiter(self) -> PortalArbiter:
        return self._portal_arbiter

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def config(self) -> SimConfig:
        return self._config

    @property
    def time_s(self) -> float:
        return self._time_s

    @property
    def step_index(self) -> int:
        return self._step_index

    def _compute_place_occupancy(self, states: Sequence[_core.AgentState]) -> dict[str, int]:
        counts = {pid: 0 for pid in self._scene.place_ids}
        for st in states:
            for pid, place in self._scene.places.items():
                if st.surface_id != place.surface_id:
                    continue
                if math.hypot(st.position[0] - place.position_xyz[0], st.position[1] - place.position_xyz[1]) <= place.radius_m:
                    counts[pid] += 1
        return counts

    def _passage_occupancy(self, states: Sequence[_core.AgentState]) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
        """Return (portal_counts, bottleneck_counts) mapping id -> (active_count, waiting_count)."""
        if hasattr(self._portal_arbiter, "get_passage_counts"):
            return self._portal_arbiter.get_passage_counts()  # type: ignore[no-any-return]
        portal_counts: dict[str, list[int]] = {pid: [0, 0] for pid in self._scene.portal_ids}
        bn_counts: dict[str, list[int]] = {bid: [0, 0] for bid in self._scene.bottleneck_ids}
        for i, st in enumerate(states):
            if st.active_portal_id and st.active_portal_id in portal_counts:
                portal_counts[st.active_portal_id][0] += 1
            dec = self._active_decisions[i]
            if dec.mode == "yield":
                if dec.portal_id and dec.portal_id in portal_counts:
                    portal_counts[dec.portal_id][1] += 1
                if dec.bottleneck_id and dec.bottleneck_id in bn_counts:
                    bn_counts[dec.bottleneck_id][1] += 1
        return (
            {k: (v[0], v[1]) for k, v in portal_counts.items()},
            {k: (v[0], v[1]) for k, v in bn_counts.items()},
        )

    def _build_peers_map(self, states: Sequence[_core.AgentState]) -> Mapping[str, PeerObs]:
        peers: dict[str, PeerObs] = {}
        for i, spec in enumerate(self._specs):
            st = states[i]
            dec = self._active_decisions[i]
            peers[spec.avatar_id] = PeerObs(
                avatar_id=spec.avatar_id,
                position_xyz=(float(st.position[0]), float(st.position[1]), float(st.position[2])),
                velocity_xyz=(float(st.velocity[0]), float(st.velocity[1]), float(st.velocity[2])),
                heading_rad=float(st.heading_rad),
                speed_mps=float(st.speed_mps),
                surface_id=str(st.surface_id),
                mode=dec.mode,
                target_place_id=dec.target_place_id,
                gaze_target_xyz=dec.gaze_target_xyz,
                is_replay=spec.avatar_id in self._replay,
            )
        return MappingProxyType(peers)

    def _build_observation(
        self,
        index: int,
        states: Sequence[_core.AgentState],
        place_counts: Mapping[str, int],
        events: tuple[str, ...],
        *,
        portal_counts: Mapping[str, tuple[int, int]] | None = None,
        bottleneck_counts: Mapping[str, tuple[int, int]] | None = None,
        peers_map: Mapping[str, PeerObs] | None = None,
    ) -> Observation:
        spec = self._specs[index]
        st = states[index]
        raw_neighbors = self._stepper.query_neighbors(index, spec.profile.sensing_radius_m)
        neighbors = tuple(
            NeighborObs(
                avatar_id=n.id,
                position_xyz=(float(n.position[0]), float(n.position[1]), float(n.position[2])),
                velocity_xyz=(float(n.velocity[0]), float(n.velocity[1]), float(n.velocity[2])),
                heading_rad=float(n.heading_rad),
                distance_m=float(n.distance_m),
                body_radius_m=float(n.body_radius_m),
                is_replay=bool(n.is_replay),
            )
            for n in raw_neighbors
        )
        p_counts = portal_counts or {}
        b_counts = bottleneck_counts or {}
        portals = tuple(
            PortalObs(
                portal_id=p.portal_id,
                kind=p.kind,
                from_surface_id=p.from_surface_id,
                to_surface_id=p.to_surface_id,
                allowed_for_self=(
                    self._scene.can_traverse_portal(
                        p.portal_id, p.from_surface_id, p.to_surface_id, role=spec.profile.role
                    )
                    or self._scene.can_traverse_portal(
                        p.portal_id, p.to_surface_id, p.from_surface_id, role=spec.profile.role
                    )
                ),
                bidirectional=p.bidirectional,
                width_m=p.width_m,
                lane_capacity=p.lane_capacity,
                active_count=p_counts.get(p.portal_id, (0, 0))[0],
                waiting_count=p_counts.get(p.portal_id, (0, 0))[1],
            )
            for p in self._scene.portals.values()
        )
        bottlenecks = tuple(
            BottleneckObs(
                bottleneck_id=b.bottleneck_id,
                surface_id=b.surface_id,
                kind=b.kind,
                width_m=b.width_m,
                lane_capacity=b.lane_capacity,
                active_count=b_counts.get(b.bottleneck_id, (0, 0))[0],
                waiting_count=b_counts.get(b.bottleneck_id, (0, 0))[1],
                allowed_for_self=bool(
                    b.allowed and (not b.allowed_roles or spec.profile.role in b.allowed_roles)
                ),
            )
            for b in self._scene.bottlenecks.values()
        )
        places_dict: dict[str, PlaceObs] = {}
        pos_xyz = (float(st.position[0]), float(st.position[1]), float(st.position[2]))
        for pid, p in self._scene.places.items():
            assign = self._place_allocator.assignment_for(pid, spec.avatar_id, pos_xyz)
            places_dict[pid] = PlaceObs(
                place_id=p.place_id,
                position_xyz=p.position_xyz,
                surface_id=p.surface_id,
                radius_m=p.radius_m,
                capacity=p.capacity,
                occupant_count=max(place_counts.get(pid, 0), assign.slot_holder_count),
                gaze_target_xyz=p.gaze_target_xyz,
                queue_count=assign.queue_count,
                assigned_slot_xyz=assign.assigned_slot_xyz,
                assigned_queue_rank=assign.assigned_queue_rank,
                assigned_queue_xyz=assign.assigned_queue_xyz,
                dwell_range_s=p.dwell_range_s,
                action_tags=p.action_tags,
            )
        places = MappingProxyType(places_dict)
        return Observation(
            time_s=self._time_s,
            avatar_id=spec.avatar_id,
            role=spec.profile.role,
            position_xyz=(float(st.position[0]), float(st.position[1]), float(st.position[2])),
            velocity_xyz=(float(st.velocity[0]), float(st.velocity[1]), float(st.velocity[2])),
            heading_rad=float(st.heading_rad),
            speed_mps=float(st.speed_mps),
            surface_id=str(st.surface_id),
            active_portal_id=st.active_portal_id or None,
            wall_clearance_m=float(st.wall_clearance_m),
            nearest_neighbor_dist_m=float(st.nearest_neighbor_dist_m),
            preferred_speed_mps=spec.profile.preferred_speed_mps,
            neighbors=neighbors,
            portals=portals,
            places=places,
            events=events,
            bottlenecks=bottlenecks,
            peers=peers_map if peers_map is not None else MappingProxyType({}),
            persona=spec.profile.persona,
            min_state_dwell_s=self._config.min_state_dwell_s,
        )

    def _ensure_intent_route(
        self, index: int, state: _core.AgentState, decision: MindDecision
    ) -> _ActiveRoute | None:
        if decision.mode != "move" or decision.target_xyz is None:
            self._intent_routes[index] = None
            return None
        target_xyz = decision.target_xyz
        target_surface = decision.target_surface_id or ""
        if not target_surface:
            target_surface = self._scene.locate_surface(target_xyz).surface_id
        route = self._intent_routes[index]
        needs_replan = (
            route is None
            or route.goal_surface_id != target_surface
            or math.dist(route.goal_xyz, target_xyz) > 1e-4
        )
        if not needs_replan and route is not None and route.found:
            idx = min(route.waypoint_index, len(route.waypoints_xyz) - 1)
            active_portal = route.waypoint_portals[idx]
            valid_surfaces = {route.waypoint_surfaces[idx]}
            if active_portal is not None and idx > 0:
                valid_surfaces.add(route.waypoint_surfaces[idx - 1])
            if state.surface_id and state.surface_id not in valid_surfaces:
                needs_replan = True
        if needs_replan:
            route = self._plan_route(index, state, target_xyz, target_surface)
            self._intent_routes[index] = route
        return route

    def _evaluate_minds(self, *, force_all: bool) -> None:
        states = self._stepper.states()
        for i, spec in enumerate(self._specs):
            if spec.avatar_id in self._replay:
                decision = self._replay[spec.avatar_id].decision(self._step_index)
                self._mind_decisions[i] = self._active_decisions[i] = decision
        if hasattr(self._portal_arbiter, "set_fixed_occupancy"):
            self._portal_arbiter.set_fixed_occupancy({s.id: s for s in states if s.id in self._replay})
        tactical_tick = force_all or (self._step_index % self._mind_interval_ticks == 0)
        any_pending = any(bool(ev) for ev in self._pending_events)
        scheduled_due: set[int] = set()
        for i, mind in enumerate(self._minds):
            next_time = getattr(mind, "next_decision_time_s", None)
            if next_time is None:
                continue
            due_s = next_time(self._mind_states[i])
            if due_s is None:
                continue
            if isinstance(due_s, bool) or not isinstance(due_s, (int, float)):
                raise ValueError("next_decision_time_s must return a finite nonnegative time or None")
            if not math.isfinite(due_s) or due_s < 0:
                raise ValueError("next_decision_time_s must return a finite nonnegative time or None")
            if self._time_s >= due_s:
                scheduled_due.add(i)
        if not tactical_tick and not any_pending and not scheduled_due:
            return

        place_counts = self._compute_place_occupancy(states)
        portal_counts, bottleneck_counts = self._passage_occupancy(states)
        peers_map = self._build_peers_map(states)
        self._place_allocator.update(
            self._avatar_ids,
            states,
            self._mind_decisions,
            companion_ids=self._companion_ids,
            fixed_actor_ids=frozenset(self._replay),
        )
        observations: dict[str, Observation] = {}
        proposed: dict[str, MindDecision] = {}
        prev_target_places = [d.target_place_id for d in self._mind_decisions]

        for i, spec in enumerate(self._specs):
            events = tuple(self._pending_events[i])
            self._pending_events[i].clear()
            obs = self._build_observation(
                i,
                states,
                place_counts,
                events,
                portal_counts=portal_counts,
                bottleneck_counts=bottleneck_counts,
                peers_map=peers_map,
            )
            observations[spec.avatar_id] = obs
            if spec.avatar_id not in self._replay and (tactical_tick or events or i in scheduled_due):
                dec = self._minds[i].decide(obs, self._mind_states[i])
                self._mind_decisions[i] = dec
            proposed[spec.avatar_id] = self._mind_decisions[i]

        # If any avatar changed target_place_id (e.g., initial goal claim or queue_complete release),
        # immediately sync PlaceSlotAllocator and refresh decisions for avatars whose place assignment changed.
        if any(
            self._mind_decisions[i].target_place_id != prev_target_places[i]
            for i in range(len(self._specs))
        ):
            self._place_allocator.update(
                self._avatar_ids,
                states,
                self._mind_decisions,
                companion_ids=self._companion_ids,
                fixed_actor_ids=frozenset(self._replay),
            )
            for i, spec in enumerate(self._specs):
                if spec.avatar_id in self._replay:
                    continue
                pid = self._mind_decisions[i].target_place_id
                if not pid or pid not in self._scene.places:
                    continue
                old_pl = observations[spec.avatar_id].places[pid]
                pos_xyz = (
                    float(states[i].position[0]),
                    float(states[i].position[1]),
                    float(states[i].position[2]),
                )
                new_assign = self._place_allocator.assignment_for(pid, spec.avatar_id, pos_xyz)
                if (
                    new_assign.assigned_slot_xyz != old_pl.assigned_slot_xyz
                    or new_assign.assigned_queue_rank != old_pl.assigned_queue_rank
                    or new_assign.assigned_queue_xyz != old_pl.assigned_queue_xyz
                ):
                    obs_refreshed = self._build_observation(
                        i,
                        states,
                        place_counts,
                        (),
                        portal_counts=portal_counts,
                        bottleneck_counts=bottleneck_counts,
                        peers_map=peers_map,
                    )
                    observations[spec.avatar_id] = obs_refreshed
                    dec = self._minds[i].decide(obs_refreshed, self._mind_states[i])
                    self._mind_decisions[i] = dec
                    proposed[spec.avatar_id] = dec

        if hasattr(self._portal_arbiter, "set_route_context"):
            route_portals: dict[str, tuple[str, ...]] = {}
            route_bottlenecks: dict[str, tuple[str, ...]] = {}
            companion_leaders: dict[str, str] = {}
            for i, spec in enumerate(self._specs):
                if spec.avatar_id in self._replay:
                    continue
                dec = proposed[spec.avatar_id]
                route = self._ensure_intent_route(i, states[i], dec)
                if route is not None and route.found:
                    route_portals[spec.avatar_id] = route.portal_ids
                    route_bottlenecks[spec.avatar_id] = route.bottleneck_ids
                leader = getattr(self._minds[i], "leader_id", None)
                if isinstance(leader, str) and leader:
                    companion_leaders[spec.avatar_id] = leader
            self._portal_arbiter.set_route_context(  # type: ignore[attr-defined]
                route_portals, route_bottlenecks, companion_leaders
            )

        arbitrated = self._portal_arbiter.arbitrate(
            {a: o for a, o in observations.items() if a not in self._replay},
            {a: d for a, d in proposed.items() if a not in self._replay},
        )
        for i, spec in enumerate(self._specs):
            dec = proposed[spec.avatar_id] if spec.avatar_id in self._replay else arbitrated[spec.avatar_id]
            self._active_decisions[i] = dec
            if dec.mode == "move" and self._intent_routes[i] is not None:
                self._active_routes[i] = self._intent_routes[i]

    def _plan_route(
        self,
        index: int,
        state: _core.AgentState,
        target_xyz: tuple[float, float, float],
        target_surface: str,
    ) -> _ActiveRoute:
        spec = self._specs[index]
        self._path_replan_counts[index] += 1
        path = self._scene.find_path(
            state.position,
            state.surface_id,
            target_xyz,
            target_surface,
            role=spec.profile.role,
            planning_radius_m=spec.profile.planning_radius_m,
        )
        if (
            (not path.found or not path.waypoints_xyz)
            and self._config.allow_tight_corridor_fallback
            and spec.profile.planning_radius_m > 0.0
        ):
            fallback_radii: list[float] = []
            if spec.profile.body_radius_m < spec.profile.planning_radius_m - 1e-6:
                fallback_radii.append(spec.profile.body_radius_m)
            fallback_radii.append(0.0)
            for fallback_r in fallback_radii:
                cand = self._scene.find_path(
                    state.position,
                    state.surface_id,
                    target_xyz,
                    target_surface,
                    role=spec.profile.role,
                    planning_radius_m=fallback_r,
                )
                if cand.found and cand.waypoints_xyz:
                    path = cand
                    warn_key = (spec.avatar_id, target_surface, round(fallback_r, 4))
                    if warn_key not in self._degraded_warning_keys:
                        self._degraded_warning_keys.add(warn_key)
                        self._degraded_route_warnings.append(
                            f"Avatar {spec.avatar_id!r} used tight-corridor fallback "
                            f"(r={fallback_r:.2f}m < planning_radius_m={spec.profile.planning_radius_m:.2f}m) "
                            f"toward {target_surface!r}"
                        )
                    break
        if not path.found or not path.waypoints_xyz:
            return _ActiveRoute(
                goal_xyz=target_xyz,
                goal_surface_id=target_surface,
                waypoints_xyz=(),
                waypoint_surfaces=(),
                waypoint_portals=(),
                waypoint_index=0,
                found=False,
            )

        waypoints = path.waypoints_xyz
        wp_surfaces: list[str] = [state.surface_id]
        wp_portals: list[str | None] = [None]
        cur_surf = state.surface_id
        portal_cursor = 0

        for k in range(1, len(waypoints)):
            prev_wp = waypoints[k - 1]
            cur_wp = waypoints[k]
            matched_portal: str | None = None
            if portal_cursor < len(path.portal_ids):
                portal = self._scene.get_portal(path.portal_ids[portal_cursor])
                forward = cur_surf == portal.from_surface_id
                enter_pt = portal.from_point_xyz if forward else portal.to_point_xyz
                exit_pt = portal.to_point_xyz if forward else portal.from_point_xyz
                dest_surf = portal.to_surface_id if forward else portal.from_surface_id
                d_prev_enter = math.dist(prev_wp, enter_pt)
                d_cur_exit = math.dist(cur_wp, exit_pt)
                d_enter_exit = math.dist(enter_pt, exit_pt)
                if (d_prev_enter <= 1e-2 and (d_cur_exit <= 1e-2 or d_enter_exit <= 1e-2)) or (
                    k == len(waypoints) - 1 and d_cur_exit <= 1e-2 and d_enter_exit <= 1e-2
                ):
                    matched_portal = portal.portal_id
                    cur_surf = dest_surf
                    portal_cursor += 1
            wp_surfaces.append(cur_surf)
            wp_portals.append(matched_portal)

        start_wp_idx = 1 if len(waypoints) > 1 else 0
        return _ActiveRoute(
            goal_xyz=target_xyz,
            goal_surface_id=target_surface,
            waypoints_xyz=waypoints,
            waypoint_surfaces=tuple(wp_surfaces),
            waypoint_portals=tuple(wp_portals),
            waypoint_index=start_wp_idx,
            found=True,
            portal_ids=path.portal_ids,
            bottleneck_ids=path.bottleneck_ids,
        )

    def _build_steering_command(
        self, index: int, state: _core.AgentState, decision: MindDecision
    ) -> _core.SteeringCommand:
        cmd = _core.SteeringCommand()

        if decision.gaze_target_xyz is not None:
            cmd.has_gaze_target = True
            cmd.gaze_target_xyz = decision.gaze_target_xyz

        if (
            decision.mode not in ("move", "yield", "queue")
            or decision.target_xyz is None
            or decision.preferred_speed_mps <= 0.0
        ):
            if decision.mode not in ("yield", "queue"):
                self._active_routes[index] = None
            cmd.active_move = False
            cmd.preferred_speed_mps = 0.0
            return cmd

        target_xyz = decision.target_xyz
        target_surface = decision.target_surface_id or ""
        if not target_surface:
            loc = self._scene.locate_surface(target_xyz)
            target_surface = loc.surface_id

        # Yielding and queuing avatars walk to their staging/queue mark and then hold + face gaze target.
        if decision.mode in ("yield", "queue"):
            staging_tol = min(0.25, self._config.goal_tolerance_m)
            d_stage = math.hypot(target_xyz[0] - state.position[0], target_xyz[1] - state.position[1])
            if (not target_surface or state.surface_id == target_surface) and d_stage <= staging_tol:
                cmd.active_move = False
                cmd.preferred_speed_mps = 0.0
                return cmd

        route = self._active_routes[index]
        needs_replan = (
            route is None
            or route.goal_surface_id != target_surface
            or math.dist(route.goal_xyz, target_xyz) > 1e-4
        )
        if not needs_replan and route is not None and route.found:
            idx = min(route.waypoint_index, len(route.waypoints_xyz) - 1)
            active_portal = route.waypoint_portals[idx]
            valid_surfaces = {route.waypoint_surfaces[idx]}
            if active_portal is not None and idx > 0:
                valid_surfaces.add(route.waypoint_surfaces[idx - 1])
            if state.surface_id and state.surface_id not in valid_surfaces:
                needs_replan = True

        if needs_replan:
            route = self._plan_route(index, state, target_xyz, target_surface)
            self._active_routes[index] = route

        assert route is not None
        if not route.found or not route.waypoints_xyz:
            if decision.mode == "move":
                self._pending_events[index].append("portal_blocked")
            cmd.active_move = False
            cmd.preferred_speed_mps = 0.0
            return cmd

        # Advance intermediate waypoints cleanly (respecting portal entry/exit handoffs).
        intermediate_tol = max(0.22, min(0.45, 0.85 * self._config.goal_tolerance_m))
        portal_entry_tol = min(0.20, self._config.goal_tolerance_m)
        while route.waypoint_index + 1 < len(route.waypoints_xyz):
            idx = route.waypoint_index
            wp = route.waypoints_xyz[idx]
            next_is_portal = route.waypoint_portals[idx + 1] is not None
            tol = portal_entry_tol if next_is_portal else intermediate_tol
            d_xy = math.hypot(wp[0] - state.position[0], wp[1] - state.position[1])

            if d_xy <= tol and (not state.surface_id or state.surface_id == route.waypoint_surfaces[idx]):
                route.waypoint_index += 1
                continue
            break

        idx = min(route.waypoint_index, len(route.waypoints_xyz) - 1)
        move_target = route.waypoints_xyz[idx]
        wp_target_surface = route.waypoint_surfaces[idx] or target_surface
        wp_portal = route.waypoint_portals[idx]
        if (
            decision.mode == "move"
            and decision.portal_id
            and decision.portal_id in self._scene.portals
        ):
            active_portal_id = decision.portal_id
        elif wp_portal and state.surface_id != wp_target_surface:
            active_portal_id = wp_portal
        else:
            active_portal_id = ""

        cmd.active_move = True
        cmd.target_xyz = move_target
        cmd.preferred_speed_mps = float(decision.preferred_speed_mps)
        cmd.target_surface_id = wp_target_surface
        cmd.active_portal_id = active_portal_id
        return cmd

    def _record_current_tick(self) -> None:
        states = self._stepper.states()
        self._timestamps_s.append(self._time_s)
        for i, st in enumerate(states):
            self._recorded_frames[i].append(_frame_from_core(st))
            self._recorded_decisions[i].append(self._active_decisions[i])

    def step(self, dt_s: float | None = None) -> StepSnapshot:
        """Advance the simulation by one locomotion tick."""
        step_dt = self._config.dt_s if dt_s is None else float(dt_s)
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError(f"dt_s must be positive and finite, got {step_dt!r}")

        if self._clock is not None:
            if self._step_index + 1 >= len(self._clock):
                raise ValueError("Simulation has reached the recorded clock end")
            expected_dt = float(self._clock[self._step_index + 1] - self._clock[self._step_index])
            if dt_s is not None and not math.isclose(step_dt, expected_dt, rel_tol=0, abs_tol=min(1e-8, expected_dt / 4)):
                raise ValueError("step dt_s conflicts with the recorded clock")
            step_dt = expected_dt
        states_before = self._stepper.states()
        commands = [
            _core.SteeringCommand() if self._specs[i].avatar_id in self._replay else
            self._build_steering_command(i, states_before[i], self._active_decisions[i])
            for i in range(len(self._specs))
        ]
        self._stepper.step(commands, step_dt, [r.state(self._step_index + 1) for r in self._replay.values()])
        self._step_index += 1
        self._time_s = float(self._clock[self._step_index]) if self._clock is not None else self._step_index * step_dt

        states_after = self._stepper.states()
        for i, st in enumerate(states_after):
            dec = self._active_decisions[i]
            if dec.mode == "move" and dec.target_xyz is not None:
                tol = dec.arrival_radius_m if dec.arrival_radius_m is not None else self._config.goal_tolerance_m
                if dec.arrival_radius_m is None and dec.target_place_id and dec.target_place_id in self._scene.places:
                    pl = self._scene.places[dec.target_place_id]
                    if pl.capacity > 1 and math.hypot(
                        dec.target_xyz[0] - pl.position_xyz[0],
                        dec.target_xyz[1] - pl.position_xyz[1],
                    ) > 1e-3:
                        tol = max(tol, 0.30)
                    else:
                        tol = max(tol, pl.radius_m)
                target_surf = dec.target_surface_id or st.surface_id
                if st.surface_id == target_surf:
                    d_xy = math.hypot(
                        dec.target_xyz[0] - st.position[0], dec.target_xyz[1] - st.position[1]
                    )
                    if d_xy <= tol:
                        self._pending_events[i].append("goal_reached")

        self._evaluate_minds(force_all=False)
        self._record_current_tick()

        frames = MappingProxyType(
            {spec.avatar_id: self._recorded_frames[i][-1] for i, spec in enumerate(self._specs)}
        )
        decisions = MappingProxyType(
            {spec.avatar_id: self._active_decisions[i] for i, spec in enumerate(self._specs)}
        )
        return StepSnapshot(
            step_index=self._step_index,
            time_s=self._time_s,
            frames=frames,
            decisions=decisions,
        )

    def run(self, duration_s: float) -> SimulationTrace:
        """Advance the simulation for duration_s seconds and return a SimulationTrace."""
        dur = float(duration_s)
        if not math.isfinite(dur) or dur < 0.0:
            raise ValueError(f"duration_s must be non-negative and finite, got {duration_s!r}")
        if self._clock is not None:
            target = self._time_s + dur
            index = int(np.argmin(np.abs(self._clock - target)))
            if not math.isclose(float(self._clock[index]), target, rel_tol=0, abs_tol=min(1e-8, self._config.dt_s / 4)):
                raise ValueError("Run duration must end on a covered recorded sample")
            steps = index - self._step_index
        else:
            steps = int(round(dur / self._config.dt_s))
        for _ in range(steps):
            self.step()
        return self.build_trace()

    def build_trace(self) -> SimulationTrace:
        """Build an immutable SimulationTrace from all frames recorded so far."""
        avatar_traces: dict[str, AvatarTrace] = {}
        for i, spec in enumerate(self._specs):
            frames = self._recorded_frames[i]
            decisions = self._recorded_decisions[i]

            pos = np.array([f.position_xyz for f in frames], dtype=np.float64)
            vel = np.array([f.velocity_xyz for f in frames], dtype=np.float64)
            hdg = np.array([f.heading_rad for f in frames], dtype=np.float64)
            spd = np.array([f.speed_mps for f in frames], dtype=np.float64)
            clr = np.array([f.wall_clearance_m for f in frames], dtype=np.float64)
            nnd = np.array([f.nearest_neighbor_dist_m for f in frames], dtype=np.float64)
            for arr in (pos, vel, hdg, spd, clr, nnd):
                arr.setflags(write=False)

            avatar_traces[spec.avatar_id] = AvatarTrace(
                avatar_id=spec.avatar_id,
                positions_xyz=pos,
                velocities_xyz=vel,
                headings_rad=hdg,
                speeds_mps=spd,
                surface_ids=tuple(f.surface_id for f in frames),
                active_portal_ids=tuple(f.active_portal_id for f in frames),
                wall_clearances_m=clr,
                nearest_neighbor_dists_m=nnd,
                behavior_spans=compress_behavior_spans(self._timestamps_s, decisions),
            )

        extra_deadlocks: tuple[str, ...] = ()
        if hasattr(self._portal_arbiter, "watchdog_warnings"):
            extra_deadlocks = tuple(self._portal_arbiter.watchdog_warnings)  # type: ignore[attr-defined]

        return build_simulation_trace(
            seed=self._seed,
            dt_s=self._config.dt_s,
            timestamps_s=self._timestamps_s,
            avatar_traces=avatar_traces,
            vertical_tolerance_m=self._config.vertical_tolerance_m,
            stall_speed_threshold_mps=self._config.stall_speed_threshold_mps,
            stall_duration_s=self._config.stall_duration_s,
            body_radii_m={spec.avatar_id: spec.profile.body_radius_m for spec in self._specs},
            degraded_route_warnings=self._degraded_route_warnings,
            extra_deadlock_warnings=extra_deadlocks,
        )
