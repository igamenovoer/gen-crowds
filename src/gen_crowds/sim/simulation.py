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
from .observation import NeighborObs, Observation, PlaceObs, PortalObs
from .portal_arbitration import PassthroughPortalArbiter, PortalArbiter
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
    ) -> None:
        if not isinstance(scene, NavScene):
            raise TypeError("scene must be a compiled NavScene instance")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        self._scene = scene
        self._seed = int(seed)
        self._config = config if config is not None else SimConfig()
        self._portal_arbiter: PortalArbiter = (
            portal_arbiter if portal_arbiter is not None else PassthroughPortalArbiter()
        )
        self._mind_interval_ticks = max(
            1, round(1.0 / (self._config.mind_hz * self._config.dt_s))
        )

        seen_ids: set[str] = set()
        self._specs: list[AvatarSpec] = []
        self._minds: list[Mind] = []
        self._mind_states: list[MindState] = []
        initial_core_states: list[_core.AgentState] = []
        core_params: list[_core.AgentParams] = []

        for spec in avatars:
            if spec.avatar_id in seen_ids:
                raise ValueError(f"Duplicate avatar_id: {spec.avatar_id!r}")
            seen_ids.add(spec.avatar_id)
            if spec.start_surface_id is not None and spec.start_surface_id not in scene.surfaces:
                raise ValueError(
                    f"Avatar {spec.avatar_id!r} references unknown start_surface_id {spec.start_surface_id!r}"
                )
            self._specs.append(spec)
            self._minds.append(spec.mind if spec.mind is not None else GoalQueueMind(()))
            self._mind_states.append(MindState(rng=_derive_avatar_rng(self._seed, spec.avatar_id)))

            st = _core.AgentState()
            st.id = spec.avatar_id
            st.position = spec.start_xyz
            st.heading_rad = float(spec.start_heading_rad)
            st.surface_id = spec.start_surface_id or ""
            initial_core_states.append(st)

            pr = _core.AgentParams()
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
        self._time_s = 0.0
        self._active_decisions: list[MindDecision] = [
            MindDecision(mode="hold", gait="stand", action_tag="stand_idle")
            for _ in self._specs
        ]
        self._pending_events: list[list[str]] = [[] for _ in self._specs]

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

    def _build_observation(
        self,
        index: int,
        states: Sequence[_core.AgentState],
        place_counts: Mapping[str, int],
        events: tuple[str, ...],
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
            )
            for n in raw_neighbors
        )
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
            )
            for p in self._scene.portals.values()
        )
        places = MappingProxyType(
            {
                pid: PlaceObs(
                    place_id=p.place_id,
                    position_xyz=p.position_xyz,
                    surface_id=p.surface_id,
                    radius_m=p.radius_m,
                    capacity=p.capacity,
                    occupant_count=place_counts.get(pid, 0),
                    gaze_target_xyz=p.gaze_target_xyz,
                )
                for pid, p in self._scene.places.items()
            }
        )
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
        )

    def _evaluate_minds(self, *, force_all: bool) -> None:
        states = self._stepper.states()
        tactical_tick = force_all or (self._step_index % self._mind_interval_ticks == 0)
        any_pending = any(bool(ev) for ev in self._pending_events)
        if not tactical_tick and not any_pending:
            return

        place_counts = self._compute_place_occupancy(states)
        observations: dict[str, Observation] = {}
        proposed: dict[str, MindDecision] = {}

        for i, spec in enumerate(self._specs):
            events = tuple(self._pending_events[i])
            self._pending_events[i].clear()
            if tactical_tick or events:
                obs = self._build_observation(i, states, place_counts, events)
                observations[spec.avatar_id] = obs
                proposed[spec.avatar_id] = self._minds[i].decide(obs, self._mind_states[i])
            else:
                proposed[spec.avatar_id] = self._active_decisions[i]

        arbitrated = self._portal_arbiter.arbitrate(observations, proposed)
        for i, spec in enumerate(self._specs):
            self._active_decisions[i] = arbitrated[spec.avatar_id]

    def _build_steering_command(
        self, index: int, state: _core.AgentState, decision: MindDecision
    ) -> _core.SteeringCommand:
        spec = self._specs[index]
        cmd = _core.SteeringCommand()

        if decision.gaze_target_xyz is not None:
            cmd.has_gaze_target = True
            cmd.gaze_target_xyz = decision.gaze_target_xyz

        if decision.mode != "move" or decision.target_xyz is None:
            cmd.active_move = False
            cmd.preferred_speed_mps = 0.0
            return cmd

        target_xyz = decision.target_xyz
        target_surface = decision.target_surface_id or ""
        if not target_surface:
            loc = self._scene.locate_surface(target_xyz)
            target_surface = loc.surface_id

        active_portal_id = decision.portal_id or ""
        move_target = target_xyz

        if target_surface and target_surface != state.surface_id:
            path = self._scene.find_path(
                state.position,
                state.surface_id,
                target_xyz,
                target_surface,
                role=spec.profile.role,
            )
            if not path.found:
                self._pending_events[index].append("portal_blocked")
                cmd.active_move = False
                cmd.preferred_speed_mps = 0.0
                return cmd
            if path.portal_ids:
                portal = self._scene.get_portal(path.portal_ids[0])
                forward = state.surface_id == portal.from_surface_id
                entry_pt = portal.from_point_xyz if forward else portal.to_point_xyz
                exit_pt = portal.to_point_xyz if forward else portal.from_point_xyz
                dist_entry = math.hypot(
                    entry_pt[0] - state.position[0], entry_pt[1] - state.position[1]
                )
                if dist_entry > self._config.goal_tolerance_m and state.active_portal_id != portal.portal_id:
                    move_target = entry_pt
                else:
                    move_target = exit_pt
                    active_portal_id = portal.portal_id

        cmd.active_move = True
        cmd.target_xyz = move_target
        cmd.preferred_speed_mps = float(decision.preferred_speed_mps)
        cmd.target_surface_id = target_surface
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

        states_before = self._stepper.states()
        commands = [
            self._build_steering_command(i, states_before[i], self._active_decisions[i])
            for i in range(len(self._specs))
        ]
        self._stepper.step(commands, step_dt)
        self._step_index += 1
        self._time_s = self._step_index * step_dt

        states_after = self._stepper.states()
        for i, st in enumerate(states_after):
            dec = self._active_decisions[i]
            if dec.mode == "move" and dec.target_xyz is not None:
                tol = self._config.goal_tolerance_m
                if dec.target_place_id and dec.target_place_id in self._scene.places:
                    tol = max(tol, self._scene.places[dec.target_place_id].radius_m)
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

        return build_simulation_trace(
            seed=self._seed,
            dt_s=self._config.dt_s,
            timestamps_s=self._timestamps_s,
            avatar_traces=avatar_traces,
            vertical_tolerance_m=self._config.vertical_tolerance_m,
            stall_speed_threshold_mps=self._config.stall_speed_threshold_mps,
            stall_duration_s=self._config.stall_duration_s,
        )
