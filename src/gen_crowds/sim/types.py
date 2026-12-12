"""Typed data structures for Stage 1 autonomous crowd simulation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from .mind import Mind

SteeringBackend = Literal["stub", "powerlaw", "orca"]
BehaviorMode = Literal["move", "yield", "queue", "hold", "interact"]
Gait = Literal["stroll", "walk", "brisk_walk", "jog", "stand"]
DwellDistributionKind = Literal["fixed", "uniform", "exponential"]

_VALID_STEERING_BACKENDS = frozenset({"stub", "powerlaw", "orca"})
_VALID_MODES = frozenset({"move", "yield", "queue", "hold", "interact"})
_VALID_GAITS = frozenset({"stroll", "walk", "brisk_walk", "jog", "stand"})
_MOVING_GAITS = frozenset({"stroll", "walk", "brisk_walk", "jog"})
_VALID_DWELL_KINDS = frozenset({"fixed", "uniform", "exponential"})


def gait_for_speed(speed_mps: float) -> Gait:
    """Map a scalar locomotion speed (m/s) to its discrete Gait label."""
    if isinstance(speed_mps, bool):
        raise ValueError(f"speed_mps must be a finite real number, got {speed_mps!r}")
    val = float(speed_mps)
    if not math.isfinite(val):
        raise ValueError(f"speed_mps must be finite, got {speed_mps!r}")
    if val <= 0.1:
        return "stand"
    if val < 0.9:
        return "stroll"
    if val < 1.3:
        return "walk"
    if val < 1.6:
        return "brisk_walk"
    return "jog"


def _pace_regime_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "regime"


def _check_real_positive(value: float, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be positive and finite, got {value!r}")
    return _check_positive(value, label)


def _check_real_nonnegative(value: float, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be non-negative and finite, got {value!r}")
    return _check_nonnegative(value, label)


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
    arrival_radius_m: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Unsupported behavior mode: {self.mode!r}")
        if self.gait not in _VALID_GAITS:
            raise ValueError(f"Unsupported gait: {self.gait!r}")
        _check_nonnegative(self.preferred_speed_mps, "preferred_speed_mps")
        if self.arrival_radius_m is not None:
            _check_real_positive(self.arrival_radius_m, "arrival_radius_m")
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


@dataclass(frozen=True, slots=True)
class PaceDwellDistribution:
    """Distribution over how long a committed moving pace regime persists before switching."""

    kind: DwellDistributionKind
    min_s: float
    max_s: float | None = None
    mean_extra_s: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALID_DWELL_KINDS:
            raise ValueError(
                f"Unsupported dwell distribution kind {self.kind!r}; expected one of {sorted(_VALID_DWELL_KINDS)}"
            )
        min_s = _check_real_positive(self.min_s, "PaceDwellDistribution.min_s")
        object.__setattr__(self, "min_s", min_s)

        max_s: float | None = None
        if self.max_s is not None:
            max_s = _check_real_positive(self.max_s, "PaceDwellDistribution.max_s")
            if max_s < min_s:
                raise ValueError(
                    f"PaceDwellDistribution.max_s ({max_s}) must be >= min_s ({min_s})"
                )
        object.__setattr__(self, "max_s", max_s)

        mean_extra_s: float | None = None
        if self.mean_extra_s is not None:
            mean_extra_s = _check_real_positive(
                self.mean_extra_s, "PaceDwellDistribution.mean_extra_s"
            )
        object.__setattr__(self, "mean_extra_s", mean_extra_s)

        if self.kind == "fixed":
            if max_s is not None and not math.isclose(max_s, min_s, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"PaceDwellDistribution with kind='fixed' cannot have max_s ({max_s}) != min_s ({min_s})"
                )
            if mean_extra_s is not None:
                raise ValueError(
                    "PaceDwellDistribution with kind='fixed' does not accept mean_extra_s"
                )
        elif self.kind == "uniform":
            if max_s is None:
                raise ValueError("PaceDwellDistribution with kind='uniform' requires max_s")
            if mean_extra_s is not None:
                raise ValueError(
                    "PaceDwellDistribution with kind='uniform' does not accept mean_extra_s"
                )
        elif self.kind == "exponential":
            if mean_extra_s is None:
                raise ValueError(
                    "PaceDwellDistribution with kind='exponential' requires mean_extra_s"
                )

    def sample(self, rng: np.random.Generator) -> float:
        """Deterministically draw one dwell duration (s) >= min_s from rng."""
        if self.kind == "fixed":
            return self.min_s
        if self.kind == "uniform":
            assert self.max_s is not None
            return float(rng.uniform(self.min_s, self.max_s))
        assert self.mean_extra_s is not None
        val = self.min_s + float(rng.exponential(self.mean_extra_s))
        if self.max_s is not None:
            return min(val, self.max_s)
        return val


@dataclass(frozen=True, slots=True)
class PaceRegime:
    """Discrete moving cruise speed regime with gait and optional dwell/band bounds."""

    name: str
    speed_mps: float
    gait: Gait | None = None
    min_dwell_s: float | None = None
    max_dwell_s: float | None = None
    mean_extra_dwell_s: float | None = None
    bounds_mps: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("PaceRegime.name must be a non-empty string")
        speed = _check_real_positive(self.speed_mps, "PaceRegime.speed_mps")
        object.__setattr__(self, "speed_mps", speed)

        resolved_gait: Gait = gait_for_speed(speed) if self.gait is None else self.gait
        if resolved_gait not in _MOVING_GAITS:
            raise ValueError(
                f"PaceRegime.gait must be a moving gait in {sorted(_MOVING_GAITS)}, got {resolved_gait!r}"
            )
        object.__setattr__(self, "gait", resolved_gait)

        min_dwell: float | None = None
        if self.min_dwell_s is not None:
            min_dwell = _check_real_positive(self.min_dwell_s, "PaceRegime.min_dwell_s")
        object.__setattr__(self, "min_dwell_s", min_dwell)

        max_dwell: float | None = None
        if self.max_dwell_s is not None:
            max_dwell = _check_real_positive(self.max_dwell_s, "PaceRegime.max_dwell_s")
        object.__setattr__(self, "max_dwell_s", max_dwell)

        if min_dwell is not None and max_dwell is not None and max_dwell < min_dwell:
            raise ValueError(
                f"PaceRegime.max_dwell_s ({max_dwell}) must be >= min_dwell_s ({min_dwell})"
            )

        mean_extra: float | None = None
        if self.mean_extra_dwell_s is not None:
            mean_extra = _check_real_positive(
                self.mean_extra_dwell_s, "PaceRegime.mean_extra_dwell_s"
            )
        object.__setattr__(self, "mean_extra_dwell_s", mean_extra)

        if self.bounds_mps is not None:
            if (
                isinstance(self.bounds_mps, (str, bytes))
                or not isinstance(self.bounds_mps, Sequence)
                or len(self.bounds_mps) != 2
            ):
                raise ValueError("PaceRegime.bounds_mps must be a 2-tuple (lo, hi)")
            lo = _check_real_positive(self.bounds_mps[0], "PaceRegime.bounds_mps[0]")
            hi = _check_real_positive(self.bounds_mps[1], "PaceRegime.bounds_mps[1]")
            if lo > hi:
                raise ValueError(f"PaceRegime.bounds_mps ({lo}, {hi}) requires lo <= hi")
            if not (lo <= speed <= hi):
                raise ValueError(
                    f"PaceRegime.speed_mps ({speed}) must lie within bounds_mps ({lo}, {hi})"
                )
            object.__setattr__(self, "bounds_mps", (lo, hi))


@dataclass(frozen=True, slots=True)
class PacePolicy:
    """Caller-configurable probabilistic semi-Markov pace policy for PaceAwareMind."""

    regimes: tuple[PaceRegime, ...]
    dwell: PaceDwellDistribution = field(
        default_factory=lambda: PaceDwellDistribution(kind="fixed", min_s=3.0)
    )
    initial_weights: Mapping[str, float] | None = None
    transition_matrix: Mapping[str, Mapping[str, float]] | None = None
    eta_bias_strength: float = 1.5
    urgency_override: bool = True
    pace_budget_seconds: Mapping[str, float] | None = None
    sustained_seconds: float = 0.0
    post_midpoint_change_s: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.regimes, (str, bytes)) or not isinstance(self.regimes, Sequence):
            raise ValueError("PacePolicy.regimes must be a non-empty sequence of PaceRegime")
        regimes = tuple(self.regimes)
        if not regimes:
            raise ValueError("PacePolicy.regimes must contain at least one PaceRegime")
        seen_names: set[str] = set()
        for idx, reg in enumerate(regimes):
            if not isinstance(reg, PaceRegime):
                raise ValueError(
                    f"PacePolicy.regimes[{idx}] must be a PaceRegime instance, got {type(reg).__name__}"
                )
            if reg.name in seen_names:
                raise ValueError(f"Duplicate PaceRegime name in PacePolicy: {reg.name!r}")
            seen_names.add(reg.name)
        object.__setattr__(self, "regimes", regimes)

        if not isinstance(self.dwell, PaceDwellDistribution):
            raise ValueError("PacePolicy.dwell must be a PaceDwellDistribution instance")

        # Validate effective per-regime dwell distributions eagerly before stepping.
        for reg in regimes:
            self.effective_dwell(reg)

        if self.initial_weights is not None:
            if not isinstance(self.initial_weights, Mapping):
                raise ValueError("PacePolicy.initial_weights must be a mapping or None")
            norm_init = self._validate_weight_row(
                self.initial_weights, seen_names, "PacePolicy.initial_weights"
            )
            object.__setattr__(self, "initial_weights", MappingProxyType(norm_init))

        if self.transition_matrix is not None:
            if not isinstance(self.transition_matrix, Mapping):
                raise ValueError("PacePolicy.transition_matrix must be a mapping or None")
            norm_matrix: dict[str, Mapping[str, float]] = {}
            for src_name, row in self.transition_matrix.items():
                if not isinstance(src_name, str) or src_name not in seen_names:
                    raise ValueError(
                        f"PacePolicy.transition_matrix references unknown source regime {src_name!r}"
                    )
                if not isinstance(row, Mapping):
                    raise ValueError(
                        f"PacePolicy.transition_matrix[{src_name!r}] must be a mapping"
                    )
                norm_row = self._validate_weight_row(
                    row, seen_names, f"PacePolicy.transition_matrix[{src_name!r}]"
                )
                norm_matrix[src_name] = MappingProxyType(norm_row)
            object.__setattr__(self, "transition_matrix", MappingProxyType(norm_matrix))

        eta_bias = _check_real_nonnegative(self.eta_bias_strength, "PacePolicy.eta_bias_strength")
        object.__setattr__(self, "eta_bias_strength", eta_bias)

        if not isinstance(self.urgency_override, bool):
            raise ValueError("PacePolicy.urgency_override must be a bool")

        if self.pace_budget_seconds is not None:
            if not isinstance(self.pace_budget_seconds, Mapping):
                raise ValueError("PacePolicy.pace_budget_seconds must be a mapping or None")
            norm_budget: dict[str, float] = {}
            for name, seconds in self.pace_budget_seconds.items():
                if not isinstance(name, str) or name not in seen_names:
                    raise ValueError(
                        f"PacePolicy.pace_budget_seconds references unknown regime {name!r}"
                    )
                norm_budget[name] = _check_real_nonnegative(
                    seconds, f"PacePolicy.pace_budget_seconds[{name!r}]"
                )
            object.__setattr__(self, "pace_budget_seconds", MappingProxyType(norm_budget))

        sustained = _check_real_nonnegative(self.sustained_seconds, "PacePolicy.sustained_seconds")
        object.__setattr__(self, "sustained_seconds", sustained)

        if self.post_midpoint_change_s is not None:
            post_mid = _check_real_nonnegative(
                self.post_midpoint_change_s, "PacePolicy.post_midpoint_change_s"
            )
            object.__setattr__(self, "post_midpoint_change_s", post_mid)

    @staticmethod
    def _validate_weight_row(
        weights: Mapping[str, float],
        valid_names: set[str],
        label: str,
    ) -> dict[str, float]:
        norm: dict[str, float] = {}
        total = 0.0
        for name, raw_weight in weights.items():
            if not isinstance(name, str) or name not in valid_names:
                raise ValueError(f"{label} references unknown regime {name!r}")
            w = _check_real_nonnegative(raw_weight, f"{label}[{name!r}]")
            norm[name] = w
            total += w
        if total <= 0.0:
            raise ValueError(f"{label} must have a strictly positive sum of weights")
        return norm

    def regime_by_name(self, name: str) -> PaceRegime:
        """Look up a PaceRegime by its unique name."""
        for reg in self.regimes:
            if reg.name == name:
                return reg
        raise KeyError(f"Unknown pace regime: {name!r}")

    def effective_dwell(self, regime: PaceRegime | str) -> PaceDwellDistribution:
        """Resolve the effective PaceDwellDistribution for a regime including per-regime overrides."""
        reg = self.regime_by_name(regime) if isinstance(regime, str) else regime
        eff_min = reg.min_dwell_s if reg.min_dwell_s is not None else self.dwell.min_s
        if self.dwell.kind == "fixed" and reg.max_dwell_s is None:
            eff_max = None
        else:
            eff_max = reg.max_dwell_s if reg.max_dwell_s is not None else self.dwell.max_s
        eff_extra = (
            reg.mean_extra_dwell_s
            if reg.mean_extra_dwell_s is not None
            else self.dwell.mean_extra_s
        )
        return PaceDwellDistribution(
            kind=self.dwell.kind,
            min_s=eff_min,
            max_s=eff_max,
            mean_extra_s=eff_extra,
        )

    def action_tag_for(self, regime_name: str) -> str:
        """Return the deterministic unique `move_pace_<slug>` action tag for a regime."""
        used: set[str] = set()
        for reg in self.regimes:
            base = _pace_regime_slug(reg.name)
            slug = base
            suffix = 2
            while slug in used:
                slug = f"{base}_{suffix}"
                suffix += 1
            used.add(slug)
            if reg.name == regime_name:
                return f"move_pace_{slug}"
        raise KeyError(f"Unknown pace regime: {regime_name!r}")
