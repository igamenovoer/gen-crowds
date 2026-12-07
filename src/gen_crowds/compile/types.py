"""Stage 2 Motion-Act Compiler configuration, episode dataclasses, and editorial audit types."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gen_crowds.motion.capabilities import (
    MotionBackendCapabilities,
    _require_finite_float,
    _require_nonempty_str,
    _require_nonnegative_float,
    _require_positive_float,
)
from gen_crowds.motion.contracts import (
    VALID_TIGHTNESS_TIERS,
    ConstraintSample,
    MotionAct,
    SeamKind,
    TightnessTier,
    WindowSeam,
    _freeze_float_array,
    _require_int,
)

__all__ = [
    "CompiledAvatarTrack",
    "CompilerConfig",
    "ConstraintSample",
    "CrowdEpisode",
    "MotionAct",
    "MotionBackendCapabilities",
    "MotionWindow",
    "SeamKind",
    "Stage2Audit",
    "TightnessTier",
    "WindowSeam",
]


@dataclass(frozen=True, slots=True)
class CompilerConfig:
    """Deterministic tuning parameters for Stage 2 Motion-Act compilation."""

    gaze_merge_tolerance_m: float = 0.20
    fairing_sigma_s: float = 0.20
    max_backoff_steps: int = 4
    stationary_speed_threshold_mps: float = 0.08
    strict_slack_margin_m: float = 0.12
    moderate_slack_margin_m: float = 0.45
    strict_yaw_rate_threshold_rad_s: float = 0.75
    strict_stride_s: float = 0.25
    moderate_stride_s: float = 0.60
    loose_stride_s: float = 1.20
    min_stationary_seam_duration_s: float | None = 1.0
    vertical_tolerance_m: float = 1.75
    default_body_radius_m: float = 0.28
    default_planning_radius_m: float = 0.35
    default_height_m: float = 1.75
    default_role: str = "visitor"
    clearance_tolerance_m: float = 1e-3
    split_windows_on_pace_change: bool = False
    min_window_edge_act_duration_s: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "gaze_merge_tolerance_m",
            _require_nonnegative_float(self.gaze_merge_tolerance_m, "gaze_merge_tolerance_m"),
        )
        object.__setattr__(
            self,
            "fairing_sigma_s",
            _require_nonnegative_float(self.fairing_sigma_s, "fairing_sigma_s"),
        )
        object.__setattr__(
            self,
            "max_backoff_steps",
            _require_int(self.max_backoff_steps, "max_backoff_steps", min_value=1),
        )
        object.__setattr__(
            self,
            "stationary_speed_threshold_mps",
            _require_nonnegative_float(
                self.stationary_speed_threshold_mps, "stationary_speed_threshold_mps"
            ),
        )
        strict_m = _require_nonnegative_float(self.strict_slack_margin_m, "strict_slack_margin_m")
        mod_m = _require_nonnegative_float(self.moderate_slack_margin_m, "moderate_slack_margin_m")
        if mod_m < strict_m:
            raise ValueError(
                f"moderate_slack_margin_m ({mod_m}) must be >= strict_slack_margin_m ({strict_m})"
            )
        object.__setattr__(self, "strict_slack_margin_m", strict_m)
        object.__setattr__(self, "moderate_slack_margin_m", mod_m)
        object.__setattr__(
            self,
            "strict_yaw_rate_threshold_rad_s",
            _require_positive_float(
                self.strict_yaw_rate_threshold_rad_s, "strict_yaw_rate_threshold_rad_s"
            ),
        )
        s_stride = _require_positive_float(self.strict_stride_s, "strict_stride_s")
        m_stride = _require_positive_float(self.moderate_stride_s, "moderate_stride_s")
        l_stride = _require_positive_float(self.loose_stride_s, "loose_stride_s")
        if m_stride < s_stride or l_stride < m_stride:
            raise ValueError(
                "Constraint strides must satisfy 0 < strict_stride_s <= moderate_stride_s <= loose_stride_s"
            )
        object.__setattr__(self, "strict_stride_s", s_stride)
        object.__setattr__(self, "moderate_stride_s", m_stride)
        object.__setattr__(self, "loose_stride_s", l_stride)
        if self.min_stationary_seam_duration_s is not None:
            object.__setattr__(
                self,
                "min_stationary_seam_duration_s",
                _require_positive_float(
                    self.min_stationary_seam_duration_s, "min_stationary_seam_duration_s"
                ),
            )
        object.__setattr__(
            self,
            "vertical_tolerance_m",
            _require_positive_float(self.vertical_tolerance_m, "vertical_tolerance_m"),
        )
        body_r = _require_positive_float(self.default_body_radius_m, "default_body_radius_m")
        plan_r = _require_positive_float(self.default_planning_radius_m, "default_planning_radius_m")
        if plan_r < body_r:
            raise ValueError(
                f"default_planning_radius_m ({plan_r}) must be >= default_body_radius_m ({body_r})"
            )
        object.__setattr__(self, "default_body_radius_m", body_r)
        object.__setattr__(self, "default_planning_radius_m", plan_r)
        object.__setattr__(
            self, "default_height_m", _require_positive_float(self.default_height_m, "default_height_m")
        )
        _require_nonempty_str(self.default_role, "default_role")
        object.__setattr__(
            self,
            "clearance_tolerance_m",
            _require_nonnegative_float(self.clearance_tolerance_m, "clearance_tolerance_m"),
        )
        if not isinstance(self.split_windows_on_pace_change, bool):
            raise ValueError(
                "split_windows_on_pace_change must be a bool, "
                f"got {self.split_windows_on_pace_change!r}"
            )
        object.__setattr__(
            self,
            "min_window_edge_act_duration_s",
            _require_nonnegative_float(
                self.min_window_edge_act_duration_s, "min_window_edge_act_duration_s"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "gaze_merge_tolerance_m": self.gaze_merge_tolerance_m,
            "fairing_sigma_s": self.fairing_sigma_s,
            "max_backoff_steps": int(self.max_backoff_steps),
            "stationary_speed_threshold_mps": self.stationary_speed_threshold_mps,
            "strict_slack_margin_m": self.strict_slack_margin_m,
            "moderate_slack_margin_m": self.moderate_slack_margin_m,
            "strict_yaw_rate_threshold_rad_s": self.strict_yaw_rate_threshold_rad_s,
            "strict_stride_s": self.strict_stride_s,
            "moderate_stride_s": self.moderate_stride_s,
            "loose_stride_s": self.loose_stride_s,
            "min_stationary_seam_duration_s": self.min_stationary_seam_duration_s,
            "vertical_tolerance_m": self.vertical_tolerance_m,
            "default_body_radius_m": self.default_body_radius_m,
            "default_planning_radius_m": self.default_planning_radius_m,
            "default_height_m": self.default_height_m,
            "default_role": self.default_role,
            "clearance_tolerance_m": self.clearance_tolerance_m,
        }
        if self.split_windows_on_pace_change:
            payload["split_windows_on_pace_change"] = True
        if self.min_window_edge_act_duration_s:
            payload["min_window_edge_act_duration_s"] = self.min_window_edge_act_duration_s
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompilerConfig:
        if not isinstance(data, Mapping):
            raise ValueError("CompilerConfig payload must be a mapping")
        return cls(
            gaze_merge_tolerance_m=data.get("gaze_merge_tolerance_m", 0.20),
            fairing_sigma_s=data.get("fairing_sigma_s", 0.20),
            max_backoff_steps=data.get("max_backoff_steps", 4),
            stationary_speed_threshold_mps=data.get("stationary_speed_threshold_mps", 0.08),
            strict_slack_margin_m=data.get("strict_slack_margin_m", 0.12),
            moderate_slack_margin_m=data.get("moderate_slack_margin_m", 0.45),
            strict_yaw_rate_threshold_rad_s=data.get("strict_yaw_rate_threshold_rad_s", 0.75),
            strict_stride_s=data.get("strict_stride_s", 0.25),
            moderate_stride_s=data.get("moderate_stride_s", 0.60),
            loose_stride_s=data.get("loose_stride_s", 1.20),
            min_stationary_seam_duration_s=data.get("min_stationary_seam_duration_s", 1.0),
            vertical_tolerance_m=data.get("vertical_tolerance_m", 1.75),
            default_body_radius_m=data.get("default_body_radius_m", 0.28),
            default_planning_radius_m=data.get("default_planning_radius_m", 0.35),
            default_height_m=data.get("default_height_m", 1.75),
            default_role=data.get("default_role", "visitor"),
            clearance_tolerance_m=data.get("clearance_tolerance_m", 1e-3),
            split_windows_on_pace_change=data.get("split_windows_on_pace_change", False),
            min_window_edge_act_duration_s=data.get("min_window_edge_act_duration_s", 0.0),
        )


@dataclass(frozen=True, slots=True)
class MotionWindow:
    """Single generator-bounded synthesis window covering inclusive frame range [start_frame, end_frame]."""

    window_index: int
    start_frame: int
    end_frame: int
    t_start_s: float
    t_end_s: float
    acts: tuple[MotionAct, ...] = ()
    constraints: tuple[ConstraintSample, ...] = ()
    entry_seam: WindowSeam | None = None
    exit_seam: WindowSeam | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "window_index", _require_int(self.window_index, "window_index", min_value=0)
        )
        sf = _require_int(self.start_frame, "start_frame", min_value=0)
        ef = _require_int(self.end_frame, "end_frame", min_value=sf)
        object.__setattr__(self, "start_frame", sf)
        object.__setattr__(self, "end_frame", ef)
        t0 = _require_nonnegative_float(self.t_start_s, "t_start_s")
        t1 = _require_nonnegative_float(self.t_end_s, "t_end_s")
        if t1 < t0:
            raise ValueError(f"MotionWindow t_end_s ({t1}) must be >= t_start_s ({t0})")
        object.__setattr__(self, "t_start_s", t0)
        object.__setattr__(self, "t_end_s", t1)
        object.__setattr__(self, "acts", tuple(self.acts))
        object.__setattr__(self, "constraints", tuple(self.constraints))
        if self.entry_seam is not None and not isinstance(self.entry_seam, WindowSeam):
            raise ValueError("MotionWindow.entry_seam must be a WindowSeam or None")
        if self.exit_seam is not None and not isinstance(self.exit_seam, WindowSeam):
            raise ValueError("MotionWindow.exit_seam must be a WindowSeam or None")

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame + 1

    @property
    def duration_s(self) -> float:
        return self.t_end_s - self.t_start_s


@dataclass(frozen=True, slots=True)
class CompiledAvatarTrack:
    """Compiled, clearance-verified Stage 2 trajectory, acts, constraints, and windows for one avatar."""

    avatar_id: str
    positions_xyz: NDArray[np.float64]
    velocities_xyz: NDArray[np.float64]
    headings_rad: NDArray[np.float64]
    speeds_mps: NDArray[np.float64]
    surface_ids: tuple[str, ...]
    active_portal_ids: tuple[str | None, ...]
    wall_clearances_m: NDArray[np.float64]
    nearest_neighbor_dists_m: NDArray[np.float64]
    tightness_tiers: tuple[TightnessTier, ...]
    drift_budgets_m: NDArray[np.float64]
    acts: tuple[MotionAct, ...]
    constraints: tuple[ConstraintSample, ...]
    windows: tuple[MotionWindow, ...]
    body_radius_m: float = 0.28
    planning_radius_m: float = 0.35
    height_m: float = 1.75
    role: str = "visitor"

    def __post_init__(self) -> None:
        _require_nonempty_str(self.avatar_id, "CompiledAvatarTrack.avatar_id")
        pos = _freeze_float_array(
            self.positions_xyz, label="positions_xyz", expected_shape=(None, 3)
        )
        n = int(pos.shape[0])
        if n < 1:
            raise ValueError("CompiledAvatarTrack must contain at least 1 frame")
        vel = _freeze_float_array(self.velocities_xyz, label="velocities_xyz", expected_shape=(n, 3))
        hdg = _freeze_float_array(self.headings_rad, label="headings_rad", expected_shape=(n,))
        spd = _freeze_float_array(self.speeds_mps, label="speeds_mps", expected_shape=(n,))
        wclr = _freeze_float_array(
            self.wall_clearances_m, label="wall_clearances_m", expected_shape=(n,)
        )
        # nearest_neighbor_dists_m may contain +inf when no neighbor is vertically compatible
        nn = np.array(self.nearest_neighbor_dists_m, dtype=np.float64, copy=True)
        if nn.shape != (n,):
            raise ValueError(f"nearest_neighbor_dists_m expected shape {(n,)}, got {nn.shape}")
        if np.any(np.isnan(nn)) or np.any(nn < 0.0):
            raise ValueError("nearest_neighbor_dists_m must be non-negative and non-NaN")
        nn.setflags(write=False)

        dbud = _freeze_float_array(self.drift_budgets_m, label="drift_budgets_m", expected_shape=(n,))
        if np.any(dbud < 0.0):
            raise ValueError("drift_budgets_m must be non-negative")

        sids = tuple(str(s) for s in self.surface_ids)
        pids = tuple(None if p is None else str(p) for p in self.active_portal_ids)
        tiers = tuple(self.tightness_tiers)
        if len(sids) != n or len(pids) != n or len(tiers) != n:
            raise ValueError("surface_ids, active_portal_ids, and tightness_tiers must match frame count")
        for t_idx, tier in enumerate(tiers):
            if tier not in VALID_TIGHTNESS_TIERS:
                raise ValueError(f"Invalid tightness tier {tier!r} at frame {t_idx}")

        object.__setattr__(self, "positions_xyz", pos)
        object.__setattr__(self, "velocities_xyz", vel)
        object.__setattr__(self, "headings_rad", hdg)
        object.__setattr__(self, "speeds_mps", spd)
        object.__setattr__(self, "surface_ids", sids)
        object.__setattr__(self, "active_portal_ids", pids)
        object.__setattr__(self, "wall_clearances_m", wclr)
        object.__setattr__(self, "nearest_neighbor_dists_m", nn)
        object.__setattr__(self, "tightness_tiers", tiers)
        object.__setattr__(self, "drift_budgets_m", dbud)
        object.__setattr__(self, "acts", tuple(self.acts))
        object.__setattr__(self, "constraints", tuple(self.constraints))
        object.__setattr__(self, "windows", tuple(self.windows))
        object.__setattr__(
            self, "body_radius_m", _require_positive_float(self.body_radius_m, "body_radius_m")
        )
        object.__setattr__(
            self,
            "planning_radius_m",
            _require_positive_float(self.planning_radius_m, "planning_radius_m"),
        )
        object.__setattr__(self, "height_m", _require_positive_float(self.height_m, "height_m"))
        _require_nonempty_str(self.role, "CompiledAvatarTrack.role")

    @property
    def num_frames(self) -> int:
        return int(self.positions_xyz.shape[0])


@dataclass(frozen=True, slots=True)
class Stage2Audit:
    """Editorial compilation metrics comparing Stage 1 input vs. compiled Stage 2 output."""

    raw_span_count: int
    compiled_act_count: int
    window_count: int
    stationary_seam_count: int
    overlap_seam_count: int
    raw_min_wall_clearance_m: float
    compiled_min_wall_clearance_m: float
    raw_min_pairwise_distance_m: float | None
    compiled_min_pairwise_distance_m: float | None
    raw_peak_yaw_rate_rad_s: float
    compiled_peak_yaw_rate_rad_s: float
    raw_peak_accel_mps2: float
    compiled_peak_accel_mps2: float
    max_root_displacement_m: float
    fairing_rollbacks: int
    new_wall_breaches: int
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for fname in (
            "raw_span_count",
            "compiled_act_count",
            "window_count",
            "stationary_seam_count",
            "overlap_seam_count",
            "fairing_rollbacks",
            "new_wall_breaches",
        ):
            object.__setattr__(self, fname, _require_int(getattr(self, fname), fname, min_value=0))
        for fname in (
            "raw_min_wall_clearance_m",
            "compiled_min_wall_clearance_m",
        ):
            object.__setattr__(self, fname, _require_finite_float(getattr(self, fname), fname))
        for fname in (
            "raw_peak_yaw_rate_rad_s",
            "compiled_peak_yaw_rate_rad_s",
            "raw_peak_accel_mps2",
            "compiled_peak_accel_mps2",
            "max_root_displacement_m",
        ):
            object.__setattr__(
                self, fname, _require_nonnegative_float(getattr(self, fname), fname)
            )
        if self.raw_min_pairwise_distance_m is not None:
            object.__setattr__(
                self,
                "raw_min_pairwise_distance_m",
                _require_nonnegative_float(
                    self.raw_min_pairwise_distance_m, "raw_min_pairwise_distance_m"
                ),
            )
        if self.compiled_min_pairwise_distance_m is not None:
            object.__setattr__(
                self,
                "compiled_min_pairwise_distance_m",
                _require_nonnegative_float(
                    self.compiled_min_pairwise_distance_m, "compiled_min_pairwise_distance_m"
                ),
            )
        if isinstance(self.warnings, str) or not isinstance(self.warnings, Sequence):
            raise ValueError("Stage2Audit.warnings must be a sequence of strings")
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))


@dataclass(frozen=True, slots=True)
class CrowdEpisode:
    """Immutable Stage 2 output bundle ready for model-blind Stage 3 motion synthesis."""

    scene_fingerprint: str
    trace_fingerprint: str
    seed: int
    dt_s: float
    timestamps_s: NDArray[np.float64]
    capabilities: MotionBackendCapabilities
    config: CompilerConfig
    avatars: Mapping[str, CompiledAvatarTrack]
    audit: Stage2Audit
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.scene_fingerprint, str):
            raise ValueError("CrowdEpisode.scene_fingerprint must be a string")
        if not isinstance(self.trace_fingerprint, str):
            raise ValueError("CrowdEpisode.trace_fingerprint must be a string")
        object.__setattr__(self, "seed", _require_int(self.seed, "CrowdEpisode.seed"))
        object.__setattr__(self, "dt_s", _require_positive_float(self.dt_s, "CrowdEpisode.dt_s"))
        ts = _freeze_float_array(
            self.timestamps_s, label="CrowdEpisode.timestamps_s", expected_shape=(None,)
        )
        if ts.shape[0] < 1:
            raise ValueError("CrowdEpisode.timestamps_s must contain at least 1 frame")
        if ts.shape[0] > 1 and np.any(np.diff(ts) <= 0.0):
            raise ValueError("CrowdEpisode.timestamps_s must be strictly increasing")
        object.__setattr__(self, "timestamps_s", ts)
        if not isinstance(self.capabilities, MotionBackendCapabilities):
            raise ValueError("CrowdEpisode.capabilities must be a MotionBackendCapabilities")
        if not isinstance(self.config, CompilerConfig):
            raise ValueError("CrowdEpisode.config must be a CompilerConfig")
        if not isinstance(self.audit, Stage2Audit):
            raise ValueError("CrowdEpisode.audit must be a Stage2Audit")
        if not isinstance(self.avatars, Mapping):
            raise ValueError("CrowdEpisode.avatars must be a mapping")
        ordered: dict[str, CompiledAvatarTrack] = {}
        for aid in sorted(self.avatars.keys()):
            tr = self.avatars[aid]
            if not isinstance(tr, CompiledAvatarTrack):
                raise ValueError(f"CrowdEpisode.avatars[{aid!r}] must be a CompiledAvatarTrack")
            if tr.avatar_id != aid:
                raise ValueError(
                    f"CrowdEpisode.avatars key {aid!r} mismatches track.avatar_id {tr.avatar_id!r}"
                )
            if tr.num_frames != ts.shape[0]:
                raise ValueError(
                    f"Avatar {aid!r} frame count ({tr.num_frames}) != episode frame count ({ts.shape[0]})"
                )
            ordered[aid] = tr
        object.__setattr__(self, "avatars", MappingProxyType(ordered))

        if not isinstance(self.fingerprint, str):
            raise ValueError("CrowdEpisode.fingerprint must be a string")
        if self.fingerprint and not self.fingerprint.startswith("sha256:"):
            raise ValueError(
                f"CrowdEpisode.fingerprint must start with 'sha256:' when set, got {self.fingerprint!r}"
            )
        if not self.fingerprint:
            from .io import compute_crowd_episode_fingerprint

            object.__setattr__(self, "fingerprint", compute_crowd_episode_fingerprint(self))

    @property
    def avatar_ids(self) -> tuple[str, ...]:
        return tuple(self.avatars.keys())

    @property
    def num_frames(self) -> int:
        return int(self.timestamps_s.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.timestamps_s[-1] - self.timestamps_s[0])

    def save(self, path: str | Path) -> Path:
        from .io import save_crowd_episode

        return save_crowd_episode(self, path)

    @classmethod
    def load(cls, path: str | Path, *, verify_fingerprint: bool = True) -> CrowdEpisode:
        from .io import load_crowd_episode

        return load_crowd_episode(path, verify_fingerprint=verify_fingerprint)
