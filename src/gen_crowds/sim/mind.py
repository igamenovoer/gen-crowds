"""Pluggable stateful Mind protocol and built-in decision policies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from gen_crowds.scene import NavScene

from .observation import Observation
from .types import (
    BehaviorMode,
    FollowWaypoints,
    Gait,
    Goal,
    GoToPlace,
    GoToPoint,
    Hold,
    MindDecision,
    PaceDwellDistribution,
    PacePolicy,
    PaceRegime,
    RoamPlaces,
    gait_for_speed,
)


@dataclass
class MindState:
    """Per-avatar mutable state owned by the simulation and passed to Mind.decide."""

    rng: np.random.Generator
    active_goal_index: int = 0
    waypoint_index: int = 0
    dwell_until_s: float | None = None
    active_place_id: str | None = None
    roam_speed_mps: float | None = None
    queue_since_s: float | None = None
    last_state_change_s: float = -1e9
    last_roam_gait: Gait | None = None
    last_mode: BehaviorMode | None = None
    roam_action_tag: str | None = None
    custom: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class Mind(Protocol):
    """Protocol implemented by built-in and caller-authored stateful avatar minds."""

    def decide(self, obs: Observation, state: MindState) -> MindDecision: ...


@runtime_checkable
class ScheduledMind(Mind, Protocol):
    """Optional clock wake-up contract; a due time does not itself choose an action.

    Return a finite nonnegative absolute scene time, or ``None`` when no
    additional wake-up is requested. The first simulation sample at or after
    that time calls ``decide``, even between ordinary mind updates.
    """

    def next_decision_time_s(self, state: MindState) -> float | None: ...


def _distance_xy(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


_gait_for_speed = gait_for_speed


def _persona_speed(base_speed_mps: float, obs: Observation) -> float:
    if obs.persona is None:
        return base_speed_mps
    return max(0.25, base_speed_mps * obs.persona.pace_scale)


class GoalQueueMind:
    """Executes an ordered queue of explicit goals, queuing faithfully at full places."""

    def __init__(self, goals: Sequence[Goal] = ()) -> None:
        self._goals: tuple[Goal, ...] = tuple(goals)

    @property
    def goals(self) -> tuple[Goal, ...]:
        return self._goals

    def _advance_goal(self, obs: Observation, state: MindState) -> MindDecision:
        state.active_goal_index += 1
        if "goal_reached" in obs.events:
            obs = replace(obs, events=tuple(event for event in obs.events if event != "goal_reached"))
        return self.decide(obs, state)

    def decide(self, obs: Observation, state: MindState) -> MindDecision:
        if state.active_goal_index >= len(self._goals):
            state.queue_since_s = None
            return MindDecision(
                mode="hold",
                gait="stand",
                action_tag="stand_idle",
                goal_id="queue_complete",
            )

        goal = self._goals[state.active_goal_index]
        goal_id = f"goal-{state.active_goal_index}"

        if isinstance(goal, Hold):
            state.queue_since_s = None
            if state.dwell_until_s is None:
                state.dwell_until_s = obs.time_s + goal.duration_s
            if obs.time_s >= state.dwell_until_s - 1e-9:
                state.dwell_until_s = None
                return self._advance_goal(obs, state)
            return MindDecision(
                mode="hold",
                gait="stand",
                action_tag=goal.action_tag,
                goal_id=goal_id,
                gaze_target_xyz=goal.gaze_target_xyz,
            )

        if isinstance(goal, GoToPlace):
            place = obs.places.get(goal.place_id)
            if place is None:
                raise KeyError(f"GoToPlace references unknown place_id {goal.place_id!r}")
            gaze = goal.gaze_target_xyz if goal.gaze_target_xyz is not None else place.gaze_target_xyz
            action_tag = (
                place.action_tags[0]
                if goal.action_tag == "interact_place" and place.action_tags
                else goal.action_tag
            )
            if state.dwell_until_s is not None:
                state.queue_since_s = None
                if obs.time_s >= state.dwell_until_s - 1e-9:
                    state.dwell_until_s = None
                    return self._advance_goal(obs, state)
                return MindDecision(
                    mode="interact",
                    target_place_id=goal.place_id,
                    gait="stand",
                    action_tag=action_tag,
                    goal_id=goal_id,
                    gaze_target_xyz=gaze,
                )

            speed = (
                goal.speed_mps
                if goal.speed_mps is not None
                else _persona_speed(obs.preferred_speed_mps, obs)
            )

            # Scripted GoToPlace waits faithfully in FIFO queue when place capacity is full.
            if place.assigned_queue_rank is not None:
                if state.queue_since_s is None:
                    state.queue_since_s = obs.time_s
                q_target = place.assigned_queue_xyz or place.position_xyz
                d_q = _distance_xy(obs.position_xyz, q_target)
                return MindDecision(
                    mode="queue",
                    target_xyz=q_target,
                    target_place_id=goal.place_id,
                    target_surface_id=place.surface_id,
                    preferred_speed_mps=min(speed, 1.0),
                    gait="walk" if d_q > 0.25 else "stand",
                    action_tag="queue_place",
                    goal_id=goal_id,
                    gaze_target_xyz=place.position_xyz,
                )
            state.queue_since_s = None

            target_pt = place.assigned_slot_xyz if place.assigned_slot_xyz is not None else place.position_xyz
            dist = _distance_xy(obs.position_xyz, target_pt)
            arrive_tol = (
                min(0.32, place.radius_m)
                if (place.capacity > 1 and place.assigned_slot_xyz is not None)
                else place.radius_m
            )
            if obs.surface_id == place.surface_id and (dist <= arrive_tol or "goal_reached" in obs.events):
                if goal.dwell_s > 0.0:
                    state.dwell_until_s = obs.time_s + goal.dwell_s
                    return MindDecision(
                        mode="interact",
                        target_place_id=goal.place_id,
                        gait="stand",
                        action_tag=action_tag,
                        goal_id=goal_id,
                        gaze_target_xyz=gaze,
                    )
                return self._advance_goal(obs, state)

            if "portal_blocked" in obs.events:
                return MindDecision(
                    mode="hold",
                    target_place_id=goal.place_id,
                    gait="stand",
                    action_tag="wait_portal_blocked",
                    goal_id=goal_id,
                )

            return MindDecision(
                mode="move",
                target_xyz=target_pt,
                target_place_id=goal.place_id,
                target_surface_id=place.surface_id,
                preferred_speed_mps=speed,
                gait=goal.gait,
                action_tag=f"move_{goal.gait}",
                goal_id=goal_id,
                gaze_target_xyz=gaze,
            )

        if isinstance(goal, GoToPoint):
            state.queue_since_s = None
            if state.dwell_until_s is not None:
                if obs.time_s >= state.dwell_until_s - 1e-9:
                    state.dwell_until_s = None
                    return self._advance_goal(obs, state)
                return MindDecision(
                    mode="hold",
                    gait="stand",
                    action_tag=goal.action_tag,
                    goal_id=goal_id,
                    gaze_target_xyz=goal.gaze_target_xyz,
                )
            dist = _distance_xy(obs.position_xyz, goal.target_xyz)
            on_target_surface = goal.surface_id is None or obs.surface_id == goal.surface_id
            if on_target_surface and (dist <= goal.tolerance_m or "goal_reached" in obs.events):
                if goal.dwell_s > 0.0:
                    state.dwell_until_s = obs.time_s + goal.dwell_s
                    return MindDecision(
                        mode="hold",
                        gait="stand",
                        action_tag=goal.action_tag,
                        goal_id=goal_id,
                        gaze_target_xyz=goal.gaze_target_xyz,
                    )
                return self._advance_goal(obs, state)
            speed = (
                goal.speed_mps
                if goal.speed_mps is not None
                else _persona_speed(obs.preferred_speed_mps, obs)
            )
            return MindDecision(
                mode="move",
                target_xyz=goal.target_xyz,
                target_surface_id=goal.surface_id,
                preferred_speed_mps=speed,
                gait=goal.gait,
                action_tag=f"move_{goal.gait}",
                goal_id=goal_id,
                gaze_target_xyz=goal.gaze_target_xyz,
            )

        if isinstance(goal, FollowWaypoints):
            state.queue_since_s = None
            if state.dwell_until_s is not None:
                if obs.time_s >= state.dwell_until_s - 1e-9:
                    state.dwell_until_s = None
                    state.waypoint_index = 0
                    return self._advance_goal(obs, state)
                return MindDecision(
                    mode="hold",
                    gait="stand",
                    action_tag="hold_waypoint",
                    goal_id=goal_id,
                )

            while state.waypoint_index < len(goal.waypoints_xyz):
                wp = goal.waypoints_xyz[state.waypoint_index]
                if _distance_xy(obs.position_xyz, wp) <= goal.tolerance_m:
                    state.waypoint_index += 1
                else:
                    break

            if state.waypoint_index >= len(goal.waypoints_xyz):
                if goal.dwell_s > 0.0:
                    state.dwell_until_s = obs.time_s + goal.dwell_s
                    return MindDecision(
                        mode="hold",
                        gait="stand",
                        action_tag="hold_waypoint",
                        goal_id=goal_id,
                    )
                state.waypoint_index = 0
                return self._advance_goal(obs, state)

            speed = (
                goal.speed_mps
                if goal.speed_mps is not None
                else _persona_speed(obs.preferred_speed_mps, obs)
            )
            return MindDecision(
                mode="move",
                target_xyz=goal.waypoints_xyz[state.waypoint_index],
                preferred_speed_mps=speed,
                gait=goal.gait,
                action_tag=f"move_{goal.gait}",
                goal_id=f"{goal_id}-wp-{state.waypoint_index}",
            )

        if isinstance(goal, RoamPlaces):
            roamer = UtilityRoamMind(
                candidate_places=goal.candidate_places,
                dwell_range_s=goal.dwell_range_s,
                speed_range_mps=goal.speed_range_mps,
            )
            return roamer.decide(obs, state)

        raise TypeError(f"Unsupported goal type: {type(goal)!r}")


class UtilityRoamMind:
    """Observation-driven mind scoring places by occupancy, queues, persona affinities, and hysteresis."""

    def __init__(
        self,
        *,
        candidate_places: Sequence[str] = (),
        dwell_range_s: tuple[float, float] | None = None,
        speed_range_mps: tuple[float, float] = (0.8, 1.4),
    ) -> None:
        self._candidate_places = tuple(candidate_places)
        self._explicit_dwell_range = dwell_range_s is not None
        raw_dwell = dwell_range_s if dwell_range_s is not None else (3.0, 8.0)
        self._dwell_range_s = (float(raw_dwell[0]), float(raw_dwell[1]))
        self._speed_range_mps = (float(speed_range_mps[0]), float(speed_range_mps[1]))
        if self._dwell_range_s[0] < 0.0 or self._dwell_range_s[0] > self._dwell_range_s[1]:
            raise ValueError("UtilityRoamMind requires 0 <= dwell_range_s[0] <= dwell_range_s[1]")
        if self._speed_range_mps[0] <= 0.0 or self._speed_range_mps[0] > self._speed_range_mps[1]:
            raise ValueError("UtilityRoamMind requires 0 < speed_range_mps[0] <= speed_range_mps[1]")

    def _candidate_pool(self, obs: Observation, exclude: str | None = None) -> list[str]:
        pool = [
            pid
            for pid in (self._candidate_places or tuple(obs.places.keys()))
            if pid in obs.places
        ]
        if len(pool) > 1 and exclude in pool:
            pool = [pid for pid in pool if pid != exclude]
        return pool

    def _select_place(
        self, obs: Observation, state: MindState, *, exclude: str | None = None
    ) -> str | None:
        pool = self._candidate_pool(obs, exclude=exclude if exclude is not None else state.active_place_id)
        if not pool:
            return None

        best_id: str | None = None
        best_score = -math.inf
        affinities = obs.persona.place_affinities if obs.persona is not None else {}
        for pid in sorted(pool):
            place = obs.places[pid]
            dist = _distance_xy(obs.position_xyz, place.position_xyz)
            crowding_penalty = (place.occupant_count + place.queue_count) / max(1, place.capacity)
            distance_bonus = min(dist / 10.0, 1.0)
            affinity = float(affinities.get(pid, 0.0))
            noise = float(state.rng.uniform(0.0, 0.35))
            score = (1.0 / (1.0 + crowding_penalty)) + 0.4 * distance_bonus + affinity + noise
            if score > best_score:
                best_score = score
                best_id = pid
        return best_id

    def _sample_speed(self, obs: Observation, state: MindState) -> float:
        base = float(state.rng.uniform(*self._speed_range_mps))
        return _persona_speed(base, obs)

    def _sample_dwell(self, obs: Observation, state: MindState, place_dwell: tuple[float, float] | None) -> float:
        lo, hi = (
            place_dwell
            if (not self._explicit_dwell_range and place_dwell is not None)
            else self._dwell_range_s
        )
        base = float(state.rng.uniform(lo, hi))
        if obs.persona is not None:
            return max(0.0, base * obs.persona.dwell_scale)
        return base

    def _commit_state(
        self,
        obs: Observation,
        state: MindState,
        mode: BehaviorMode,
        gait: Gait,
    ) -> Gait:
        # Hold non-urgent gait changes within min_state_dwell_s while allowing immediate mode switches.
        if (
            state.last_mode == mode
            and mode == "move"
            and state.last_roam_gait is not None
            and gait != state.last_roam_gait
            and (obs.time_s - state.last_state_change_s) < obs.min_state_dwell_s
        ):
            return state.last_roam_gait
        if state.last_mode != mode or state.last_roam_gait != gait:
            state.last_mode = mode
            state.last_roam_gait = gait
            state.last_state_change_s = obs.time_s
        return gait

    def decide(self, obs: Observation, state: MindState) -> MindDecision:
        if state.dwell_until_s is not None:
            state.queue_since_s = None
            if obs.time_s < state.dwell_until_s - 1e-9:
                place = obs.places.get(state.active_place_id or "")
                act = state.roam_action_tag or (
                    place.action_tags[0] if (place is not None and place.action_tags) else "observe_place"
                )
                return MindDecision(
                    mode="interact",
                    target_place_id=state.active_place_id,
                    gait="stand",
                    action_tag=act,
                    goal_id=f"roam-{state.active_place_id}",
                    gaze_target_xyz=place.gaze_target_xyz if place is not None else None,
                )
            state.dwell_until_s = None
            state.roam_action_tag = None
            state.active_place_id = self._select_place(obs, state)
            state.roam_speed_mps = self._sample_speed(obs, state)
            state.last_state_change_s = obs.time_s
            state.last_roam_gait = _gait_for_speed(state.roam_speed_mps)
            state.last_mode = "move"

        if state.active_place_id is None or state.active_place_id not in obs.places:
            state.active_place_id = self._select_place(obs, state)
            state.roam_speed_mps = self._sample_speed(obs, state)
            state.last_state_change_s = obs.time_s
            state.last_roam_gait = _gait_for_speed(state.roam_speed_mps)
            state.last_mode = "move"

        if state.active_place_id is None:
            return MindDecision(mode="hold", gait="stand", action_tag="stand_idle", goal_id="roam-empty")

        if "portal_blocked" in obs.events:
            state.queue_since_s = None
            blocked = state.custom.setdefault("blocked_places", set())
            if isinstance(blocked, set) and state.active_place_id is not None:
                blocked.add(state.active_place_id)
            blocked_set = blocked if isinstance(blocked, set) else set()
            alt_pool = [
                pid
                for pid in self._candidate_pool(obs, exclude=state.active_place_id)
                if pid not in blocked_set
            ]
            if not alt_pool:
                state.active_place_id = None
                return MindDecision(mode="hold", gait="stand", action_tag="wait_portal_blocked")
            state.active_place_id = self._select_place(obs, state, exclude=state.active_place_id)
            if state.active_place_id in blocked_set:
                state.active_place_id = alt_pool[0]
            state.roam_speed_mps = self._sample_speed(obs, state)
            state.last_state_change_s = obs.time_s
            if state.active_place_id is None:
                return MindDecision(mode="hold", gait="stand", action_tag="stand_idle")

        place = obs.places[state.active_place_id]
        speed = state.roam_speed_mps if state.roam_speed_mps is not None else _persona_speed(obs.preferred_speed_mps, obs)

        # Queue handling + Persona.patience_s rerouting when place is full.
        if place.assigned_queue_rank is not None:
            if state.queue_since_s is None:
                state.queue_since_s = obs.time_s
                state.last_mode = "queue"
                state.last_state_change_s = obs.time_s
            patience_s = obs.persona.patience_s if obs.persona is not None else 6.0
            alt_pool = self._candidate_pool(obs, exclude=place.place_id)
            if (obs.time_s - state.queue_since_s) >= patience_s - 1e-9 and alt_pool:
                state.queue_since_s = None
                state.active_place_id = self._select_place(obs, state, exclude=place.place_id)
                state.roam_speed_mps = self._sample_speed(obs, state)
                state.last_state_change_s = obs.time_s
                state.last_roam_gait = _gait_for_speed(state.roam_speed_mps)
                state.last_mode = "move"
                assert state.active_place_id is not None
                place = obs.places[state.active_place_id]
                speed = state.roam_speed_mps
            else:
                q_target = place.assigned_queue_xyz or place.position_xyz
                d_q = _distance_xy(obs.position_xyz, q_target)
                return MindDecision(
                    mode="queue",
                    target_xyz=q_target,
                    target_place_id=place.place_id,
                    target_surface_id=place.surface_id,
                    preferred_speed_mps=min(speed, 1.0),
                    gait="walk" if d_q > 0.25 else "stand",
                    action_tag="queue_place",
                    goal_id=f"roam-{place.place_id}",
                    gaze_target_xyz=place.position_xyz,
                )
        else:
            state.queue_since_s = None

        target_pt = place.assigned_slot_xyz if place.assigned_slot_xyz is not None else place.position_xyz
        dist = _distance_xy(obs.position_xyz, target_pt)
        arrive_tol = (
            min(0.32, place.radius_m)
            if (place.capacity > 1 and place.assigned_slot_xyz is not None)
            else place.radius_m
        )
        if (dist <= arrive_tol and obs.surface_id == place.surface_id) or (
            "goal_reached" in obs.events
        ):
            dwell = self._sample_dwell(obs, state, place.dwell_range_s)
            state.dwell_until_s = obs.time_s + dwell
            state.roam_action_tag = place.action_tags[0] if place.action_tags else "observe_place"
            state.last_mode = "interact"
            state.last_roam_gait = "stand"
            state.last_state_change_s = obs.time_s
            return MindDecision(
                mode="interact",
                target_place_id=place.place_id,
                gait="stand",
                action_tag=state.roam_action_tag,
                goal_id=f"roam-{place.place_id}",
                gaze_target_xyz=place.gaze_target_xyz,
            )

        gait = self._commit_state(obs, state, "move", _gait_for_speed(speed))
        return MindDecision(
            mode="move",
            target_xyz=target_pt,
            target_place_id=place.place_id,
            target_surface_id=place.surface_id,
            preferred_speed_mps=speed,
            gait=gait,
            action_tag=f"roam_{gait}",
            goal_id=f"roam-{place.place_id}",
            gaze_target_xyz=place.gaze_target_xyz,
        )


class CompanionMind:
    """Social pair policy that walks beside or trails a leader and mirrors dwells adjacently."""

    def __init__(
        self,
        leader_id: str,
        *,
        side_offset_m: float = 0.78,
        follow_distance_m: float = 1.15,
        side: Literal["right", "left"] = "right",
        dwell_offset_m: float = 0.85,
        action_tag: str = "walk_together",
        dwell_action_tag: str = "converse_with_peer",
    ) -> None:
        if not isinstance(leader_id, str) or not leader_id.strip():
            raise ValueError("CompanionMind.leader_id must be a non-empty string")
        if not math.isfinite(side_offset_m) or side_offset_m <= 0.0:
            raise ValueError("CompanionMind.side_offset_m must be positive and finite")
        if not math.isfinite(follow_distance_m) or follow_distance_m <= 0.0:
            raise ValueError("CompanionMind.follow_distance_m must be positive and finite")
        if side not in ("right", "left"):
            raise ValueError(f"CompanionMind.side must be 'right' or 'left', got {side!r}")
        if not math.isfinite(dwell_offset_m) or dwell_offset_m <= 0.0:
            raise ValueError("CompanionMind.dwell_offset_m must be positive and finite")

        self._leader_id = leader_id
        self._side_offset_m = float(side_offset_m)
        self._follow_distance_m = float(follow_distance_m)
        self._side: Literal["right", "left"] = side
        self._dwell_offset_m = float(dwell_offset_m)
        self._action_tag = action_tag
        self._dwell_action_tag = dwell_action_tag
        self._scene: NavScene | None = None

    @property
    def leader_id(self) -> str:
        return self._leader_id

    def _bind_scene(self, scene: NavScene) -> None:
        self._scene = scene

    def _validate_point(
        self,
        cand_xy: tuple[float, float],
        surface_id: str,
        z_hint: float,
        *,
        min_clearance: float,
    ) -> tuple[float, float, float] | None:
        if self._scene is None:
            return (cand_xy[0], cand_xy[1], z_hint)
        loc = self._scene.locate_surface(
            (cand_xy[0], cand_xy[1], z_hint), preferred_surface_id=surface_id
        )
        if not (loc.on_surface and loc.surface_id == surface_id):
            return None
        pt = (float(cand_xy[0]), float(cand_xy[1]), float(loc.elevation_z))
        clr = self._scene.query_clearance(pt, surface_id=surface_id).signed_clearance_m
        if clr < min_clearance:
            return None
        return pt

    def _pick_moving_target(
        self,
        obs: Observation,
        leader_pos: tuple[float, float, float],
        leader_vel: tuple[float, float, float],
        leader_hdg: float,
        leader_surf: str,
    ) -> tuple[float, float, float]:
        if obs.surface_id != leader_surf:
            return leader_pos

        vlen = math.hypot(leader_vel[0], leader_vel[1])
        if vlen > 0.15:
            fx, fy = leader_vel[0] / vlen, leader_vel[1] / vlen
        else:
            fx, fy = math.cos(leader_hdg), math.sin(leader_hdg)
        rx, ry = (fy, -fx) if self._side == "right" else (-fy, fx)

        # Prefer side-by-side formation only when both companion and formation offset have generous aisle room.
        if obs.wall_clearance_m >= 0.55:
            for lat_sign in (1.0, -1.0):
                cx = leader_pos[0] + rx * lat_sign * self._side_offset_m - fx * 0.22
                cy = leader_pos[1] + ry * lat_sign * self._side_offset_m - fy * 0.22
                valid = self._validate_point((cx, cy), leader_surf, leader_pos[2], min_clearance=0.42)
                if valid is not None:
                    return valid

        # Single-file trailing fallback for narrow aisles and doorways:
        # when already trailing >= follow_distance_m behind leader, aim directly at leader_pos
        # so planned routes include the same doorway/portal immediately while speed matching keeps spacing.
        d_leader = _distance_xy(obs.position_xyz, leader_pos)
        if d_leader >= self._follow_distance_m * 0.9:
            return leader_pos
        for back in (self._follow_distance_m, 0.85, 0.55):
            cx = leader_pos[0] - fx * back
            cy = leader_pos[1] - fy * back
            valid = self._validate_point((cx, cy), leader_surf, leader_pos[2], min_clearance=0.14)
            if valid is not None:
                return valid
        return leader_pos

    def _pick_dwell_spot(
        self,
        leader_pos: tuple[float, float, float],
        leader_hdg: float,
        leader_surf: str,
        gaze_target: tuple[float, float, float] | None,
    ) -> tuple[float, float, float]:
        if gaze_target is not None:
            base_ang = math.atan2(gaze_target[1] - leader_pos[1], gaze_target[0] - leader_pos[0])
        else:
            base_ang = leader_hdg
        side_sign = -1.0 if self._side == "right" else 1.0
        angle_offsets = (
            side_sign * (math.pi / 2.0),
            -side_sign * (math.pi / 2.0),
            side_sign * (3.0 * math.pi / 4.0),
            -side_sign * (3.0 * math.pi / 4.0),
            math.pi,
            0.0,
        )
        for radius, min_clr in ((self._dwell_offset_m, 0.22), (0.68, 0.14), (0.62, 0.04)):
            for d_ang in angle_offsets:
                ang = base_ang + d_ang
                cx = leader_pos[0] + math.cos(ang) * radius
                cy = leader_pos[1] + math.sin(ang) * radius
                valid = self._validate_point((cx, cy), leader_surf, leader_pos[2], min_clearance=min_clr)
                if valid is not None:
                    return valid
        return leader_pos

    def decide(self, obs: Observation, state: MindState) -> MindDecision:
        leader = obs.peers.get(self._leader_id)
        if leader is None:
            return MindDecision(
                mode="hold",
                gait="stand",
                action_tag="wait_peer_missing",
                goal_id=f"companion-{self._leader_id}",
                interaction_peer_id=self._leader_id,
            )

        leader_dwelling = leader.mode in ("hold", "interact")
        if leader_dwelling:
            cached = state.custom.get("dwell_spot")
            cached_leader_pos = state.custom.get("dwell_leader_pos")
            if (
                isinstance(cached, tuple)
                and isinstance(cached_leader_pos, tuple)
                and _distance_xy(cached_leader_pos, leader.position_xyz) <= 0.35
                and state.custom.get("dwell_leader_surf") == leader.surface_id
            ):
                stand_pt = cached
            else:
                stand_pt = self._pick_dwell_spot(
                    leader.position_xyz, leader.heading_rad, leader.surface_id, leader.gaze_target_xyz
                )
                state.custom["dwell_spot"] = stand_pt
                state.custom["dwell_leader_pos"] = leader.position_xyz
                state.custom["dwell_leader_surf"] = leader.surface_id

            gaze = leader.gaze_target_xyz if leader.gaze_target_xyz is not None else leader.position_xyz
            d_stand = _distance_xy(obs.position_xyz, stand_pt)
            if obs.surface_id == leader.surface_id and d_stand <= 0.35:
                state.last_mode = "interact"
                state.last_roam_gait = "stand"
                state.last_state_change_s = obs.time_s
                return MindDecision(
                    mode="interact",
                    target_place_id=None,
                    gait="stand",
                    action_tag=self._dwell_action_tag,
                    goal_id=f"companion-{self._leader_id}",
                    gaze_target_xyz=gaze,
                    interaction_peer_id=self._leader_id,
                )

            speed = _persona_speed(obs.preferred_speed_mps, obs)
            gait = _gait_for_speed(speed)
            return MindDecision(
                mode="move",
                target_xyz=stand_pt,
                target_place_id=None,
                target_surface_id=leader.surface_id,
                preferred_speed_mps=speed,
                gait=gait,
                action_tag=self._action_tag,
                goal_id=f"companion-{self._leader_id}",
                gaze_target_xyz=gaze,
                interaction_peer_id=self._leader_id,
            )

        # Leader is moving / yielding / queuing: clear dwell cache and follow/walk beside.
        state.custom.pop("dwell_spot", None)
        cached_follow = state.custom.get("follow_target")
        cached_lpos = state.custom.get("follow_leader_pos")
        cached_lsurf = state.custom.get("follow_leader_surf")
        need_refresh = (
            not isinstance(cached_follow, tuple)
            or not isinstance(cached_lpos, tuple)
            or cached_lsurf != leader.surface_id
            or _distance_xy(cached_lpos, leader.position_xyz) >= 0.85
            or _distance_xy(obs.position_xyz, cached_follow) <= 0.55
        )
        if need_refresh:
            target_pt = self._pick_moving_target(
                obs, leader.position_xyz, leader.velocity_xyz, leader.heading_rad, leader.surface_id
            )
            state.custom["follow_target"] = target_pt
            state.custom["follow_leader_pos"] = leader.position_xyz
            state.custom["follow_leader_surf"] = leader.surface_id
        else:
            assert isinstance(cached_follow, tuple)
            target_pt = cached_follow

        d_target = _distance_xy(obs.position_xyz, target_pt)
        d_leader = _distance_xy(obs.position_xyz, leader.position_xyz)
        base_speed = _persona_speed(obs.preferred_speed_mps, obs)
        if obs.surface_id != leader.surface_id or d_leader > 2.2:
            speed = min(base_speed * 1.25, 1.55)
        elif d_leader < self._follow_distance_m * 0.75 and leader.speed_mps < 0.08:
            speed = 0.0
        elif d_leader < self._follow_distance_m and leader.speed_mps > 0.15:
            speed = min(base_speed, max(0.45, leader.speed_mps * 0.85))
        elif d_target < 0.40 and leader.speed_mps < 0.08:
            speed = 0.0
        else:
            speed = base_speed

        if speed <= 0.05:
            return MindDecision(
                mode="hold",
                gait="stand",
                action_tag=self._dwell_action_tag,
                goal_id=f"companion-{self._leader_id}",
                gaze_target_xyz=leader.position_xyz,
                interaction_peer_id=self._leader_id,
            )

        raw_gait = _gait_for_speed(speed)
        if (
            state.last_mode == "move"
            and state.last_roam_gait is not None
            and raw_gait != state.last_roam_gait
            and (obs.time_s - state.last_state_change_s) < obs.min_state_dwell_s
        ):
            gait = state.last_roam_gait
        else:
            gait = raw_gait
            if state.last_mode != "move" or state.last_roam_gait != gait:
                state.last_mode = "move"
                state.last_roam_gait = gait
                state.last_state_change_s = obs.time_s

        return MindDecision(
            mode="move",
            target_xyz=target_pt,
            target_place_id=None,
            target_surface_id=leader.surface_id,
            preferred_speed_mps=speed,
            gait=gait,
            action_tag=self._action_tag,
            goal_id=f"companion-{self._leader_id}",
            gaze_target_xyz=None,
            interaction_peer_id=self._leader_id,
        )


_PACE_STATE_KEY = "_pace_aware_state"


@dataclass
class _PaceRuntimeState:
    """Mutable per-avatar pace-regime and episode-wide budget tracking state."""

    active_regime: str | None = None
    regime_start_s: float = 0.0
    min_dwell_until_s: float = 0.0
    next_switch_s: float = 0.0
    last_obs_time_s: float | None = None
    budget_credited_s: dict[str, float] = field(default_factory=dict)
    max_sustained_s: dict[str, float] = field(default_factory=dict)
    current_band_run_regime: str | None = None
    current_band_run_s: float = 0.0
    last_committed_regime: str | None = None
    post_midpoint_changed: bool = False


class PaceAwareMind:
    """Closed-loop semi-Markov pace-aware Mind composing over an inner goal-queue mind."""

    def __init__(
        self,
        inner: Mind | Sequence[Goal],
        policy: PacePolicy,
        *,
        leg_deadlines_s: Mapping[str, float] | None = None,
    ) -> None:
        if isinstance(inner, Mind):
            self._inner: Mind = inner
        elif isinstance(inner, Sequence) and not isinstance(inner, (str, bytes)):
            self._inner = GoalQueueMind(inner)
        else:
            raise TypeError(
                f"PaceAwareMind.inner must be a Mind or Sequence[Goal], got {type(inner).__name__}"
            )
        if not isinstance(policy, PacePolicy):
            raise TypeError(
                f"PaceAwareMind.policy must be a PacePolicy instance, got {type(policy).__name__}"
            )
        self._policy = policy

        deadlines: dict[str, float] = {}
        if leg_deadlines_s is not None:
            if not isinstance(leg_deadlines_s, Mapping):
                raise ValueError("PaceAwareMind.leg_deadlines_s must be a mapping or None")
            for goal_id, deadline_s in leg_deadlines_s.items():
                if not isinstance(goal_id, str) or not goal_id.strip():
                    raise ValueError(
                        f"PaceAwareMind.leg_deadlines_s key must be a non-empty string, got {goal_id!r}"
                    )
                if isinstance(deadline_s, bool):
                    raise ValueError(
                        f"PaceAwareMind.leg_deadlines_s[{goal_id!r}] must be non-negative and finite, got {deadline_s!r}"
                    )
                val = float(deadline_s)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"PaceAwareMind.leg_deadlines_s[{goal_id!r}] must be non-negative and finite, got {deadline_s!r}"
                    )
                deadlines[goal_id] = val
        self._leg_deadlines_s: Mapping[str, float] = MappingProxyType(deadlines)

        self._regimes_by_name: dict[str, PaceRegime] = {
            reg.name: reg for reg in policy.regimes
        }
        self._regime_index: dict[str, int] = {
            reg.name: idx for idx, reg in enumerate(policy.regimes)
        }
        self._effective_dwells: dict[str, PaceDwellDistribution] = {
            reg.name: policy.effective_dwell(reg) for reg in policy.regimes
        }
        self._action_tags: dict[str, str] = {
            reg.name: policy.action_tag_for(reg.name) for reg in policy.regimes
        }
        self._max_regime_speed: float = max(reg.speed_mps for reg in policy.regimes)

    @property
    def inner(self) -> Mind:
        return self._inner

    @property
    def policy(self) -> PacePolicy:
        return self._policy

    @property
    def leg_deadlines_s(self) -> Mapping[str, float]:
        return self._leg_deadlines_s

    @property
    def goals(self) -> tuple[Goal, ...]:
        inner_goals = getattr(self._inner, "goals", ())
        return tuple(inner_goals)

    def _bind_scene(self, scene: NavScene) -> None:
        if hasattr(self._inner, "_bind_scene"):
            self._inner._bind_scene(scene)  # type: ignore[attr-defined]

    def _runtime_state(self, state: MindState) -> _PaceRuntimeState:
        existing = state.custom.get(_PACE_STATE_KEY)
        if isinstance(existing, _PaceRuntimeState):
            return existing
        rt = _PaceRuntimeState()
        state.custom[_PACE_STATE_KEY] = rt
        return rt

    def _deadline_for(self, goal_id: str | None) -> float | None:
        if goal_id is None or not self._leg_deadlines_s:
            return None
        deadline = self._leg_deadlines_s.get(goal_id)
        if deadline is not None:
            return deadline
        if "-wp-" in goal_id:
            return self._leg_deadlines_s.get(goal_id.split("-wp-", 1)[0])
        return None

    def _credit_elapsed_time(self, obs: Observation, rt: _PaceRuntimeState) -> None:
        if rt.last_obs_time_s is None:
            return
        dt = obs.time_s - rt.last_obs_time_s
        if dt <= 0.0 or rt.active_regime is None:
            return
        regime = self._regimes_by_name[rt.active_regime]
        if regime.bounds_mps is not None:
            lo, hi = regime.bounds_mps
            in_band = (lo - 1e-6) <= obs.speed_mps <= (hi + 1e-6)
        else:
            in_band = True
        if in_band:
            rt.budget_credited_s[regime.name] = rt.budget_credited_s.get(regime.name, 0.0) + dt
            if rt.current_band_run_regime == regime.name:
                rt.current_band_run_s += dt
            else:
                rt.current_band_run_regime = regime.name
                rt.current_band_run_s = dt
            prev_max = rt.max_sustained_s.get(regime.name, 0.0)
            if rt.current_band_run_s > prev_max:
                rt.max_sustained_s[regime.name] = rt.current_band_run_s
        else:
            rt.current_band_run_regime = None
            rt.current_band_run_s = 0.0

    def _is_urgent_switch_needed(
        self,
        obs: Observation,
        decision: MindDecision,
        rt: _PaceRuntimeState,
    ) -> bool:
        if not self._policy.urgency_override or rt.active_regime is None:
            return False
        if obs.time_s < rt.min_dwell_until_s - 1e-9:
            return False
        t_deadline = self._deadline_for(decision.goal_id)
        if t_deadline is None or decision.target_xyz is None:
            return False
        current = self._regimes_by_name[rt.active_regime]
        if current.speed_mps >= self._max_regime_speed - 1e-12:
            return False
        d_rem = _distance_xy(obs.position_xyz, decision.target_xyz)
        t_rem = max(t_deadline - obs.time_s, 0.0)
        return (d_rem / current.speed_mps) > 1.15 * t_rem

    def _sample_regime(
        self,
        obs: Observation,
        decision: MindDecision,
        state: MindState,
        rt: _PaceRuntimeState,
        *,
        is_leg_entry: bool,
    ) -> PaceRegime:
        policy = self._policy
        regimes = policy.regimes

        if is_leg_entry or rt.active_regime is None:
            if policy.initial_weights is not None:
                base_weights = [policy.initial_weights.get(r.name, 0.0) for r in regimes]
            else:
                base_weights = [1.0 for _ in regimes]
        elif (
            policy.transition_matrix is not None
            and rt.active_regime in policy.transition_matrix
        ):
            row = policy.transition_matrix[rt.active_regime]
            base_weights = [row.get(r.name, 0.0) for r in regimes]
        elif policy.initial_weights is not None:
            base_weights = [policy.initial_weights.get(r.name, 0.0) for r in regimes]
        else:
            base_weights = [1.0 for _ in regimes]

        t_deadline = self._deadline_for(decision.goal_id)
        d_rem = (
            _distance_xy(obs.position_xyz, decision.target_xyz)
            if decision.target_xyz is not None
            else None
        )

        feasible_mask = [True] * len(regimes)
        urgency_filtered = False
        if policy.urgency_override and t_deadline is not None and d_rem is not None:
            t_rem_urg = max(t_deadline - obs.time_s, 0.0)
            for i, reg in enumerate(regimes):
                if (
                    reg.speed_mps < self._max_regime_speed - 1e-12
                    and (d_rem / reg.speed_mps) > 1.15 * t_rem_urg
                ):
                    feasible_mask[i] = False
                    urgency_filtered = True

        v_needed: float | None = None
        if t_deadline is not None and d_rem is not None:
            v_needed = max(d_rem, 0.1) / max(t_deadline - obs.time_s, 0.5)

        modulated: list[float] = []
        for i, reg in enumerate(regimes):
            w = base_weights[i] if feasible_mask[i] else 0.0
            if w > 0.0 and policy.eta_bias_strength > 0.0:
                if v_needed is not None:
                    eta_penalty = (
                        policy.eta_bias_strength
                        * abs(reg.speed_mps - v_needed)
                        / max(v_needed, 0.5)
                    )
                    w *= math.exp(-eta_penalty)
                if policy.pace_budget_seconds is not None and reg.name in policy.pace_budget_seconds:
                    target_s = policy.pace_budget_seconds[reg.name]
                    total_def = max(0.0, target_s - rt.budget_credited_s.get(reg.name, 0.0))
                    sustained_def = (
                        max(0.0, policy.sustained_seconds - rt.max_sustained_s.get(reg.name, 0.0))
                        if (policy.sustained_seconds > 0.0 and target_s > 0.0)
                        else 0.0
                    )
                    deficit = max(total_def, sustained_def)
                    if deficit > 0.0:
                        denom = max(target_s, policy.sustained_seconds, 1.0)
                        w *= 1.0 + policy.eta_bias_strength * (deficit / denom)
            modulated.append(w)

        prev_for_midpoint = (
            rt.active_regime if rt.active_regime is not None else rt.last_committed_regime
        )
        if (
            policy.post_midpoint_change_s is not None
            and obs.time_s >= policy.post_midpoint_change_s - 1e-9
            and not rt.post_midpoint_changed
            and prev_for_midpoint is not None
        ):
            prev_idx = self._regime_index[prev_for_midpoint]
            if any(modulated[j] > 0.0 for j in range(len(regimes)) if j != prev_idx):
                modulated[prev_idx] = 0.0

        weights = modulated
        total_weight = sum(weights)
        if total_weight <= 0.0 or not math.isfinite(total_weight):
            if urgency_filtered:
                fallback: list[float] = []
                for i, reg in enumerate(regimes):
                    if not feasible_mask[i]:
                        fallback.append(0.0)
                    elif policy.initial_weights is not None:
                        fallback.append(policy.initial_weights.get(reg.name, 0.0))
                    else:
                        fallback.append(1.0)
                if sum(fallback) <= 0.0:
                    fallback = [1.0 if feasible_mask[i] else 0.0 for i in range(len(regimes))]
                weights = fallback
                total_weight = sum(weights)
            else:
                weights = base_weights
                total_weight = sum(weights)

        draw = float(state.rng.random()) * total_weight
        chosen: PaceRegime | None = None
        last_positive: PaceRegime | None = None
        acc = 0.0
        for reg, w in zip(regimes, weights, strict=True):
            if w <= 0.0:
                continue
            last_positive = reg
            acc += w
            if draw < acc:
                chosen = reg
                break
        if chosen is None:
            assert last_positive is not None
            chosen = last_positive
        return chosen

    def decide(self, obs: Observation, state: MindState) -> MindDecision:
        rt = self._runtime_state(state)
        self._credit_elapsed_time(obs, rt)

        inner_decision = self._inner.decide(obs, state)
        if inner_decision.mode != "move":
            rt.active_regime = None
            rt.current_band_run_regime = None
            rt.current_band_run_s = 0.0
            rt.last_obs_time_s = obs.time_s
            return inner_decision

        entering_move = rt.active_regime is None
        need_switch = (
            entering_move
            or obs.time_s >= rt.next_switch_s - 1e-9
            or self._is_urgent_switch_needed(obs, inner_decision, rt)
        )
        if need_switch:
            prev_active = rt.active_regime
            prev_committed = rt.last_committed_regime
            chosen = self._sample_regime(
                obs,
                inner_decision,
                state,
                rt,
                is_leg_entry=entering_move,
            )
            eff_dwell = self._effective_dwells[chosen.name]
            dwell_s = eff_dwell.sample(state.rng)
            if (
                self._policy.post_midpoint_change_s is not None
                and obs.time_s >= self._policy.post_midpoint_change_s - 1e-9
                and prev_committed is not None
                and chosen.name != prev_committed
            ):
                rt.post_midpoint_changed = True

            if chosen.name != prev_active:
                rt.active_regime = chosen.name
                rt.regime_start_s = obs.time_s
                rt.min_dwell_until_s = obs.time_s + eff_dwell.min_s
                if chosen.name != rt.current_band_run_regime:
                    rt.current_band_run_regime = chosen.name
                    rt.current_band_run_s = 0.0
            rt.next_switch_s = obs.time_s + dwell_s
            rt.last_committed_regime = chosen.name

        assert rt.active_regime is not None
        regime = self._regimes_by_name[rt.active_regime]
        assert regime.gait is not None
        rt.last_obs_time_s = obs.time_s
        return replace(
            inner_decision,
            preferred_speed_mps=regime.speed_mps,
            gait=regime.gait,
            action_tag=self._action_tags[regime.name],
        )
