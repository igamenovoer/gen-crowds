"""Typed data structures for Stage 1 autonomous crowd simulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from .mind import Mind

SteeringBackend = Literal["stub", "powerlaw", "orca"]
BehaviorMode = Literal["move", "yield", "queue", "hold", "interact"]
Gait = Literal["stroll", "walk", "brisk_walk", "jog", "stand"]

_VALID_STEERING_BACKENDS = frozenset({"stub", "powerlaw", "orca"})
_VALID_MODES = frozenset({"move", "yield", "queue", "hold", "interact"})
_VALID_GAITS = frozenset({"stroll", "walk", "brisk_walk", "jog", "stand"})


def _check_positive(value: float, label: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{label} must be positive and finite, got {value!r}")
    return val


def _check_nonnegative(value: float, label: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{label} must be non-negative and finite, got {value!r}")
    return val


def _check_vec3(value: tuple[float, float, float], label: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{label} must be a 3-tuple")
    out = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(c) for c in out):
        raise ValueError(f"{label} must contain finite coordinates")
    return out


@dataclass(frozen=True, slots=True)
class Persona:
    """Deterministic behavioral traits influencing pace, dwell duration, patience, and place preference."""

    pace_scale: float = 1.0
    dwell_scale: float = 1.0
    patience_s: float = 6.0
    place_affinities: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _check_positive(self.pace_scale, "pace_scale")
        _check_positive(self.dwell_scale, "dwell_scale")
        _check_nonnegative(self.patience_s, "patience_s")
        if not isinstance(self.place_affinities, Mapping):
            raise ValueError("place_affinities must be a mapping of place_id to finite float")
        normalized: dict[str, float] = {}
        for k, v in sorted(self.place_affinities.items()):
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"place_affinities key must be a non-empty string, got {k!r}")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"place_affinities[{k!r}] must be finite, got {v!r}")
            normalized[k] = fv
        object.__setattr__(self, "place_affinities", MappingProxyType(normalized))

    @classmethod
    def sample(
        cls,
        rng: np.random.Generator,
        *,
        place_ids: Sequence[str] = (),
    ) -> Persona:
        """Deterministically sample a varied human persona from an avatar RNG stream."""
        pace_scale = round(float(rng.uniform(0.82, 1.22)), 4)
        dwell_scale = round(float(rng.uniform(0.70, 1.45)), 4)
        patience_s = round(float(rng.uniform(3.0, 10.0)), 4)
        affinities = {
            pid: round(float(rng.uniform(-0.25, 0.35)), 4)
            for pid in sorted(set(place_ids))
        }
        return cls(
            pace_scale=pace_scale,
            dwell_scale=dwell_scale,
            patience_s=patience_s,
            place_affinities=affinities,
        )


@dataclass(frozen=True, slots=True)
class AvatarProfile:
    """Physical dimensions and human locomotion limits for an avatar."""

    body_radius_m: float = 0.28
    planning_radius_m: float = 0.35
    height_m: float = 1.75
    preferred_speed_mps: float = 1.1
    min_speed_mps: float = 0.45
    max_speed_mps: float = 1.65
    max_accel_mps2: float = 1.2
    max_decel_mps2: float = 1.6
    max_yaw_rate_rad_s: float = 2.2
    sensing_radius_m: float = 6.0
    role: str = "visitor"
    persona: Persona | None = None

    def __post_init__(self) -> None:
        _check_positive(self.body_radius_m, "body_radius_m")
        _check_positive(self.planning_radius_m, "planning_radius_m")
        if self.planning_radius_m < self.body_radius_m:
            raise ValueError(
                f"planning_radius_m ({self.planning_radius_m}) must be >= body_radius_m ({self.body_radius_m})"
            )
        _check_positive(self.height_m, "height_m")
        _check_positive(self.min_speed_mps, "min_speed_mps")
        _check_positive(self.preferred_speed_mps, "preferred_speed_mps")
        _check_positive(self.max_speed_mps, "max_speed_mps")
        if self.min_speed_mps > self.preferred_speed_mps or self.preferred_speed_mps > self.max_speed_mps:
            raise ValueError(
                "AvatarProfile requires 0 < min_speed_mps <= preferred_speed_mps <= max_speed_mps"
            )
        _check_positive(self.max_accel_mps2, "max_accel_mps2")
        _check_positive(self.max_decel_mps2, "max_decel_mps2")
        _check_positive(self.max_yaw_rate_rad_s, "max_yaw_rate_rad_s")
        _check_positive(self.sensing_radius_m, "sensing_radius_m")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role must be a non-empty string")
        if self.persona is not None and not isinstance(self.persona, Persona):
            raise ValueError("persona must be a Persona instance or None")


@dataclass(frozen=True, slots=True)
class GoToPlace:
    """Move to a named scene place and optionally dwell there."""

    place_id: str
    dwell_s: float = 0.0
    gait: Gait = "walk"
    speed_mps: float | None = None
    arrival_window_s: tuple[float, float] | None = None
    gaze_target_xyz: tuple[float, float, float] | None = None
    action_tag: str = "interact_place"

    def __post_init__(self) -> None:
        if not self.place_id.strip():
            raise ValueError("GoToPlace.place_id must be non-empty")
        _check_nonnegative(self.dwell_s, "dwell_s")
        if self.gait not in _VALID_GAITS:
            raise ValueError(f"Unsupported gait: {self.gait!r}")
        if self.speed_mps is not None:
            _check_positive(self.speed_mps, "speed_mps")
        if self.gaze_target_xyz is not None:
            _check_vec3(self.gaze_target_xyz, "gaze_target_xyz")


@dataclass(frozen=True, slots=True)
class GoToPoint:
    """Move to an explicit 3D coordinate and optionally hold."""

    target_xyz: tuple[float, float, float]
    tolerance_m: float = 0.25
    dwell_s: float = 0.0
    gait: Gait = "walk"
    speed_mps: float | None = None
    surface_id: str | None = None
    gaze_target_xyz: tuple[float, float, float] | None = None
    action_tag: str = "hold_position"

    def __post_init__(self) -> None:
        _check_vec3(self.target_xyz, "target_xyz")
        _check_positive(self.tolerance_m, "tolerance_m")
        _check_nonnegative(self.dwell_s, "dwell_s")
        if self.gait not in _VALID_GAITS:
            raise ValueError(f"Unsupported gait: {self.gait!r}")
        if self.speed_mps is not None:
            _check_positive(self.speed_mps, "speed_mps")
        if self.gaze_target_xyz is not None:
            _check_vec3(self.gaze_target_xyz, "gaze_target_xyz")


@dataclass(frozen=True, slots=True)
class FollowWaypoints:
    """Traverse an ordered sequence of 3D waypoints."""

    waypoints_xyz: tuple[tuple[float, float, float], ...]
    tolerance_m: float = 0.25
    dwell_s: float = 0.0
    gait: Gait = "walk"
    speed_mps: float | None = None

    def __post_init__(self) -> None:
        if not self.waypoints_xyz:
            raise ValueError("FollowWaypoints requires at least one waypoint")
        for idx, pt in enumerate(self.waypoints_xyz):
            _check_vec3(pt, f"waypoints_xyz[{idx}]")
        _check_positive(self.tolerance_m, "tolerance_m")
        _check_nonnegative(self.dwell_s, "dwell_s")
        if self.gait not in _VALID_GAITS:
            raise ValueError(f"Unsupported gait: {self.gait!r}")
        if self.speed_mps is not None:
            _check_positive(self.speed_mps, "speed_mps")


@dataclass(frozen=True, slots=True)
class RoamPlaces:
    """Autonomous roaming specification over scene places."""

    candidate_places: tuple[str, ...] = ()
    dwell_range_s: tuple[float, float] = (3.0, 8.0)
    speed_range_mps: tuple[float, float] = (0.8, 1.4)

    def __post_init__(self) -> None:
        lo_d, hi_d = _check_nonnegative(self.dwell_range_s[0], "dwell_range_s[0]"), _check_nonnegative(
            self.dwell_range_s[1], "dwell_range_s[1]"
        )
        if lo_d > hi_d:
            raise ValueError("dwell_range_s minimum must be <= maximum")
        lo_s, hi_s = _check_positive(self.speed_range_mps[0], "speed_range_mps[0]"), _check_positive(
            self.speed_range_mps[1], "speed_range_mps[1]"
        )
        if lo_s > hi_s:
            raise ValueError("speed_range_mps minimum must be <= maximum")


@dataclass(frozen=True, slots=True)
class Hold:
    """Remain stationary in place for a duration."""

    duration_s: float
    action_tag: str = "stand_idle"
    gaze_target_xyz: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        _check_nonnegative(self.duration_s, "duration_s")
        if self.gaze_target_xyz is not None:
            _check_vec3(self.gaze_target_xyz, "gaze_target_xyz")


Goal = GoToPlace | GoToPoint | FollowWaypoints | RoamPlaces | Hold


@dataclass(frozen=True, slots=True)
class MindDecision:
    """High-level semantic and tactical intent emitted by an avatar Mind."""

    mode: BehaviorMode
    target_xyz: tuple[float, float, float] | None = None
    target_place_id: str | None = None
    target_surface_id: str | None = None
    preferred_speed_mps: float = 0.0
    gait: Gait = "stand"
    action_tag: str = "stand_idle"
    goal_id: str | None = None
    gaze_target_xyz: tuple[float, float, float] | None = None
    interaction_peer_id: str | None = None
    portal_id: str | None = None
    bottleneck_id: str | None = None
    priority: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Unsupported behavior mode: {self.mode!r}")
        if self.gait not in _VALID_GAITS:
            raise ValueError(f"Unsupported gait: {self.gait!r}")
        _check_nonnegative(self.preferred_speed_mps, "preferred_speed_mps")
        if self.target_xyz is not None:
            _check_vec3(self.target_xyz, "target_xyz")
        if self.gaze_target_xyz is not None:
            _check_vec3(self.gaze_target_xyz, "gaze_target_xyz")


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Global Stage 1 simulation configuration."""

    dt_s: float = 1.0 / 30.0
    mind_hz: float = 5.0
    steering: SteeringBackend = "stub"
    vertical_tolerance_m: float = 1.75
    goal_tolerance_m: float = 0.25
    stall_speed_threshold_mps: float = 0.05
    stall_duration_s: float = 3.0
    allow_tight_corridor_fallback: bool = True
    min_state_dwell_s: float = 1.5

    def __post_init__(self) -> None:
        _check_positive(self.dt_s, "dt_s")
        _check_positive(self.mind_hz, "mind_hz")
        if self.steering not in _VALID_STEERING_BACKENDS:
            raise ValueError(
                f"Unsupported steering backend {self.steering!r}; expected one of {sorted(_VALID_STEERING_BACKENDS)}"
            )
        _check_positive(self.vertical_tolerance_m, "vertical_tolerance_m")
        _check_positive(self.goal_tolerance_m, "goal_tolerance_m")
        _check_nonnegative(self.stall_speed_threshold_mps, "stall_speed_threshold_mps")
        _check_positive(self.stall_duration_s, "stall_duration_s")
        if not isinstance(self.allow_tight_corridor_fallback, bool):
            raise ValueError("allow_tight_corridor_fallback must be a bool")
        _check_nonnegative(self.min_state_dwell_s, "min_state_dwell_s")


@dataclass(frozen=True, slots=True)
class AvatarSpec:
    """Initial spawn specification, physical profile, and mind for one avatar."""

    avatar_id: str
    start_xyz: tuple[float, float, float]
    profile: AvatarProfile = field(default_factory=AvatarProfile)
    mind: Mind | None = None
    start_heading_rad: float = 0.0
    start_surface_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.avatar_id, str) or not self.avatar_id.strip():
            raise ValueError("avatar_id must be a non-empty string")
        _check_vec3(self.start_xyz, "start_xyz")
        if not math.isfinite(float(self.start_heading_rad)):
            raise ValueError("start_heading_rad must be finite")
