"""Pluggable stateful Mind protocol and built-in decision policies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Protocol, runtime_checkable

import numpy as np

from .observation import Observation
from .types import (
    FollowWaypoints,
    Gait,
    Goal,
    GoToPlace,
    GoToPoint,
    Hold,
    MindDecision,
    RoamPlaces,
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
    custom: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class Mind(Protocol):
    """Protocol implemented by built-in and caller-authored stateful avatar minds."""

    def decide(self, obs: Observation, state: MindState) -> MindDecision: ...


def _distance_xy(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _gait_for_speed(speed_mps: float) -> Gait:
    if speed_mps <= 0.1:
        return "stand"
    if speed_mps < 0.9:
        return "stroll"
    if speed_mps < 1.3:
        return "walk"
    if speed_mps < 1.6:
        return "brisk_walk"
    return "jog"


class GoalQueueMind:
    """Executes an ordered queue of explicit goals, transitioning smoothly into holds."""

    def __init__(self, goals: Sequence[Goal] = ()) -> None:
        self._goals: tuple[Goal, ...] = tuple(goals)

    @property
    def goals(self) -> tuple[Goal, ...]:
        return self._goals

    def decide(self, obs: Observation, state: MindState) -> MindDecision:
        if state.active_goal_index >= len(self._goals):
            return MindDecision(
                mode="hold",
                gait="stand",
                action_tag="stand_idle",
                goal_id="queue_complete",
            )

        goal = self._goals[state.active_goal_index]
        goal_id = f"goal-{state.active_goal_index}"

        if isinstance(goal, Hold):
            if state.dwell_until_s is None:
                state.dwell_until_s = obs.time_s + goal.duration_s
            if obs.time_s >= state.dwell_until_s - 1e-9:
                state.dwell_until_s = None
                state.active_goal_index += 1
                return self.decide(obs, state)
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
            if state.dwell_until_s is not None:
                if obs.time_s >= state.dwell_until_s - 1e-9:
                    state.dwell_until_s = None
                    state.active_goal_index += 1
                    return self.decide(obs, state)
                return MindDecision(
                    mode="interact",
                    target_place_id=goal.place_id,
                    gait="stand",
                    action_tag=goal.action_tag,
                    goal_id=goal_id,
                    gaze_target_xyz=gaze,
                )

            dist = _distance_xy(obs.position_xyz, place.position_xyz)
            if (dist <= place.radius_m and obs.surface_id == place.surface_id) or (
                "goal_reached" in obs.events
            ):
                if goal.dwell_s > 0.0:
                    state.dwell_until_s = obs.time_s + goal.dwell_s
                    return MindDecision(
                        mode="interact",
                        target_place_id=goal.place_id,
                        gait="stand",
                        action_tag=goal.action_tag,
                        goal_id=goal_id,
                        gaze_target_xyz=gaze,
                    )
                state.active_goal_index += 1
                return self.decide(obs, state)

            if "portal_blocked" in obs.events:
                return MindDecision(
                    mode="hold",
                    target_place_id=goal.place_id,
                    gait="stand",
                    action_tag="wait_portal_blocked",
                    goal_id=goal_id,
                )

            speed = goal.speed_mps if goal.speed_mps is not None else obs.preferred_speed_mps
            return MindDecision(
                mode="move",
                target_xyz=place.position_xyz,
                target_place_id=goal.place_id,
                target_surface_id=place.surface_id,
                preferred_speed_mps=speed,
                gait=goal.gait,
                action_tag=f"move_{goal.gait}",
                goal_id=goal_id,
                gaze_target_xyz=gaze,
            )

        if isinstance(goal, GoToPoint):
            if state.dwell_until_s is not None:
                if obs.time_s >= state.dwell_until_s - 1e-9:
                    state.dwell_until_s = None
                    state.active_goal_index += 1
                    return self.decide(obs, state)
                return MindDecision(
                    mode="hold",
                    gait="stand",
                    action_tag=goal.action_tag,
                    goal_id=goal_id,
                    gaze_target_xyz=goal.gaze_target_xyz,
                )
            dist = _distance_xy(obs.position_xyz, goal.target_xyz)
            if dist <= goal.tolerance_m or "goal_reached" in obs.events:
                if goal.dwell_s > 0.0:
                    state.dwell_until_s = obs.time_s + goal.dwell_s
                    return MindDecision(
                        mode="hold",
                        gait="stand",
                        action_tag=goal.action_tag,
                        goal_id=goal_id,
                        gaze_target_xyz=goal.gaze_target_xyz,
                    )
                state.active_goal_index += 1
                return self.decide(obs, state)
            speed = goal.speed_mps if goal.speed_mps is not None else obs.preferred_speed_mps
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
            if state.dwell_until_s is not None:
                if obs.time_s >= state.dwell_until_s - 1e-9:
                    state.dwell_until_s = None
                    state.waypoint_index = 0
                    state.active_goal_index += 1
                    return self.decide(obs, state)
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
                state.active_goal_index += 1
                return self.decide(obs, state)

            speed = goal.speed_mps if goal.speed_mps is not None else obs.preferred_speed_mps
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
    """Observation-driven mind that scores scene places by occupancy, distance, and seed jitter."""

    def __init__(
        self,
        *,
        candidate_places: Sequence[str] = (),
        dwell_range_s: tuple[float, float] = (3.0, 8.0),
        speed_range_mps: tuple[float, float] = (0.8, 1.4),
    ) -> None:
        self._candidate_places = tuple(candidate_places)
        self._dwell_range_s = (float(dwell_range_s[0]), float(dwell_range_s[1]))
        self._speed_range_mps = (float(speed_range_mps[0]), float(speed_range_mps[1]))
        if self._dwell_range_s[0] < 0.0 or self._dwell_range_s[0] > self._dwell_range_s[1]:
            raise ValueError("UtilityRoamMind requires 0 <= dwell_range_s[0] <= dwell_range_s[1]")
        if self._speed_range_mps[0] <= 0.0 or self._speed_range_mps[0] > self._speed_range_mps[1]:
            raise ValueError("UtilityRoamMind requires 0 < speed_range_mps[0] <= speed_range_mps[1]")

    def _select_place(self, obs: Observation, state: MindState) -> str | None:
        pool = [
            pid
            for pid in (self._candidate_places or tuple(obs.places.keys()))
            if pid in obs.places
        ]
        if not pool:
            return None
        if len(pool) > 1 and state.active_place_id in pool:
            pool = [pid for pid in pool if pid != state.active_place_id]

        best_id: str | None = None
        best_score = -math.inf
        for pid in sorted(pool):
            place = obs.places[pid]
            dist = _distance_xy(obs.position_xyz, place.position_xyz)
            crowding_penalty = place.occupant_count / max(1, place.capacity)
            distance_bonus = min(dist / 10.0, 1.0)
            noise = float(state.rng.uniform(0.0, 0.35))
            score = (1.0 / (1.0 + crowding_penalty)) + 0.4 * distance_bonus + noise
            if score > best_score:
                best_score = score
                best_id = pid
        return best_id

    def decide(self, obs: Observation, state: MindState) -> MindDecision:
        if state.dwell_until_s is not None:
            if obs.time_s < state.dwell_until_s - 1e-9:
                place = obs.places.get(state.active_place_id or "")
                return MindDecision(
                    mode="interact",
                    target_place_id=state.active_place_id,
                    gait="stand",
                    action_tag="observe_place",
                    goal_id=f"roam-{state.active_place_id}",
                    gaze_target_xyz=place.gaze_target_xyz if place is not None else None,
                )
            state.dwell_until_s = None
            state.active_place_id = self._select_place(obs, state)
            state.roam_speed_mps = float(state.rng.uniform(*self._speed_range_mps))

        if state.active_place_id is None or state.active_place_id not in obs.places:
            state.active_place_id = self._select_place(obs, state)
            state.roam_speed_mps = float(state.rng.uniform(*self._speed_range_mps))

        if state.active_place_id is None:
            return MindDecision(mode="hold", gait="stand", action_tag="stand_idle", goal_id="roam-empty")

        place = obs.places[state.active_place_id]
        dist = _distance_xy(obs.position_xyz, place.position_xyz)
        if (dist <= place.radius_m and obs.surface_id == place.surface_id) or (
            "goal_reached" in obs.events
        ):
            dwell = float(state.rng.uniform(*self._dwell_range_s))
            state.dwell_until_s = obs.time_s + dwell
            return MindDecision(
                mode="interact",
                target_place_id=place.place_id,
                gait="stand",
                action_tag="observe_place",
                goal_id=f"roam-{place.place_id}",
                gaze_target_xyz=place.gaze_target_xyz,
            )

        if "portal_blocked" in obs.events:
            state.active_place_id = self._select_place(obs, state)
            if state.active_place_id is None:
                return MindDecision(mode="hold", gait="stand", action_tag="stand_idle")
            place = obs.places[state.active_place_id]

        speed = state.roam_speed_mps if state.roam_speed_mps is not None else obs.preferred_speed_mps
        gait = _gait_for_speed(speed)
        return MindDecision(
            mode="move",
            target_xyz=place.position_xyz,
            target_place_id=place.place_id,
            target_surface_id=place.surface_id,
            preferred_speed_mps=speed,
            gait=gait,
            action_tag=f"roam_{gait}",
            goal_id=f"roam-{place.place_id}",
            gaze_target_xyz=place.gaze_target_xyz,
        )
