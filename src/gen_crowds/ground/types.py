"""Configuration and results for grounding synthesized motion."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..motion.capabilities import _require_nonempty_str, _require_nonnegative_float
from ..motion.contracts import AnimatedCrowd, SkeletonTrack, _require_int


@dataclass(frozen=True, slots=True)
class GroundingConfig:
    vertical_tolerance_m: float = 2.0
    foot_sole_offset_m: float | None = 0.05
    vertical_smoothing_sigma_s: float = 0.08
    max_penetration_m: float = 0.01
    adjust_slope_feet: bool = True
    max_foot_adjust_m: float = 0.12
    stance_speed_threshold_mps: float = 0.4
    stance_height_threshold_m: float = 0.04

    def __post_init__(self) -> None:
        if not isinstance(self.adjust_slope_feet, bool):
            raise ValueError("adjust_slope_feet must be a boolean")
        for name in (
            "vertical_tolerance_m",
            "vertical_smoothing_sigma_s",
            "max_penetration_m",
            "max_foot_adjust_m",
            "stance_speed_threshold_mps",
            "stance_height_threshold_m",
        ):
            object.__setattr__(self, name, _require_nonnegative_float(getattr(self, name), name))
        if self.foot_sole_offset_m is not None:
            object.__setattr__(
                self,
                "foot_sole_offset_m",
                _require_nonnegative_float(self.foot_sole_offset_m, "foot_sole_offset_m"),
            )


@dataclass(frozen=True, slots=True)
class AvatarGroundingReport:
    avatar_id: str
    max_vertical_lift_m: float = 0.0
    max_foot_adjust_m: float = 0.0
    max_stance_gap_m: float = 0.0
    max_foot_penetration_m: float = 0.0
    unsupported_frames: int = 0

    def __post_init__(self) -> None:
        _require_nonempty_str(self.avatar_id, "avatar_id")
        for name in (
            "max_vertical_lift_m",
            "max_foot_adjust_m",
            "max_stance_gap_m",
            "max_foot_penetration_m",
        ):
            object.__setattr__(self, name, _require_nonnegative_float(getattr(self, name), name))
        _require_int(self.unsupported_frames, "unsupported_frames", min_value=0)


@dataclass(frozen=True, slots=True)
class GroundedTrackResult:
    track: SkeletonTrack
    report: AvatarGroundingReport


@dataclass(frozen=True, slots=True)
class Stage4GroundingReport:
    backend_name: str
    avatars: Mapping[str, AvatarGroundingReport]

    def __post_init__(self) -> None:
        _require_nonempty_str(self.backend_name, "backend_name")
        ordered = dict(sorted(self.avatars.items()))
        for aid, report in ordered.items():
            if not isinstance(report, AvatarGroundingReport) or report.avatar_id != aid:
                raise ValueError(f"Invalid grounding report for avatar {aid!r}")
        object.__setattr__(self, "avatars", MappingProxyType(ordered))


@dataclass(frozen=True, slots=True)
class GroundingResult:
    crowd: AnimatedCrowd
    report: Stage4GroundingReport
