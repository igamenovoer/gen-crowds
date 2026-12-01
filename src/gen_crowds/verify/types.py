"""Configuration and immutable reports for crowd verification and selective recovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from gen_crowds.motion.capabilities import (
    _require_finite_float,
    _require_nonempty_str,
    _require_nonnegative_float,
    _require_positive_float,
)
from gen_crowds.motion.contracts import (
    VALID_TIGHTNESS_TIERS,
    AnimatedCrowd,
    _require_int,
)

if TYPE_CHECKING:
    from gen_crowds.ground import Stage4GroundingReport


# Order also determines which violation the recovery loop addresses first.
VIOLATION_KINDS = (
    "wall_clearance",
    "pairwise_collision",
    "root_drift",
    "ground_contact",
)


@dataclass(frozen=True, slots=True)
class AuditConfig:
    min_wall_margin_m: float = 0.0
    min_pairwise_body_gap_m: float = 0.0
    root_drift_slack_m: float = 0.05
    max_root_drift_m: float | None = None
    foot_sole_offset_m: float = 0.05
    max_foot_penetration_m: float = 0.04
    max_stance_gap_m: float = 0.08
    stance_speed_threshold_mps: float = 0.4
    stance_height_threshold_m: float = 0.04
    vertical_tolerance_m: float = 1.75
    broadphase_xy_radius_m: float = 2.2
    check_ground_contact: bool = True
    check_root_drift: bool = True

    def __post_init__(self):
        for name in (
            "min_wall_margin_m",
            "min_pairwise_body_gap_m",
            "root_drift_slack_m",
            "foot_sole_offset_m",
            "max_foot_penetration_m",
            "max_stance_gap_m",
            "stance_speed_threshold_mps",
            "stance_height_threshold_m",
        ):
            object.__setattr__(
                self, name, _require_nonnegative_float(getattr(self, name), name)
            )
        if self.max_root_drift_m is not None:
            value = _require_nonnegative_float(
                self.max_root_drift_m, "max_root_drift_m"
            )
            object.__setattr__(self, "max_root_drift_m", value)
        for name in ("vertical_tolerance_m", "broadphase_xy_radius_m"):
            object.__setattr__(
                self, name, _require_positive_float(getattr(self, name), name)
            )
        for name in ("check_ground_contact", "check_root_drift"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True, slots=True)
class RetakeConfig:
    max_rounds: int = 3
    max_retakes_per_window: int = 2
    max_total_retakes: int = 12
    auto_ground: bool = True
    keep_best: bool = True

    def __post_init__(self):
        for name in ("max_rounds", "max_retakes_per_window", "max_total_retakes"):
            _require_int(getattr(self, name), name, min_value=0)
        for name in ("auto_ground", "keep_best"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True, slots=True)
class AuditViolation:
    kind: str
    avatar_id: str
    window_index: int
    frame_index: int
    time_s: float
    value_m: float
    severity: float
    failing_frame_count: int
    peer_avatar_id: str | None = None
    peer_window_index: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in VIOLATION_KINDS:
            raise ValueError(f"Unsupported violation kind {self.kind!r}")
        _require_nonempty_str(self.avatar_id, "avatar_id")
        _require_int(self.window_index, "window_index", min_value=0)
        _require_int(self.frame_index, "frame_index", min_value=0)
        _require_int(self.failing_frame_count, "failing_frame_count", min_value=1)
        _require_nonnegative_float(self.time_s, "time_s")
        _require_finite_float(self.value_m, "value_m")
        _require_nonnegative_float(self.severity, "severity")
        if self.kind == "pairwise_collision":
            _require_nonempty_str(self.peer_avatar_id, "peer_avatar_id")
            _require_int(self.peer_window_index, "peer_window_index", min_value=0)
            if self.peer_avatar_id == self.avatar_id:
                raise ValueError("A pairwise collision requires two distinct avatars")
        elif self.peer_avatar_id is not None or self.peer_window_index is not None:
            raise ValueError("Peer fields are only valid for a pairwise collision")

    @property
    def gap_m(self) -> float | None:
        return self.value_m if self.kind == "pairwise_collision" else None


@dataclass(frozen=True, slots=True)
class AvatarAuditSummary:
    avatar_id: str
    min_wall_clearance_m: float | None
    min_pairwise_body_gap_m: float | None
    max_root_drift_m: float
    max_foot_penetration_m: float
    max_stance_gap_m: float
    unsupported_frames: int

    def __post_init__(self) -> None:
        _require_nonempty_str(self.avatar_id, "avatar_id")
        for name in ("min_wall_clearance_m", "min_pairwise_body_gap_m"):
            value = getattr(self, name)
            if value is not None:
                _require_finite_float(value, name)
        for name in ("max_root_drift_m", "max_foot_penetration_m", "max_stance_gap_m"):
            _require_nonnegative_float(getattr(self, name), name)
        _require_int(self.unsupported_frames, "unsupported_frames", min_value=0)


@dataclass(frozen=True, slots=True)
class Stage5CrowdAudit:
    scene_fingerprint: str
    episode_fingerprint: str
    crowd_fingerprint: str
    avatar_summaries: Mapping[str, AvatarAuditSummary]
    violations: tuple[AuditViolation, ...]
    total_violation_severity: float
    fingerprint: str = field(init=False)

    def __post_init__(self):
        from .io import compute_crowd_audit_fingerprint

        _require_nonnegative_float(
            self.total_violation_severity, "total_violation_severity"
        )
        object.__setattr__(
            self,
            "avatar_summaries",
            MappingProxyType(dict(sorted(self.avatar_summaries.items()))),
        )
        object.__setattr__(self, "violations", tuple(self.violations))
        object.__setattr__(self, "fingerprint", compute_crowd_audit_fingerprint(self))

    def save(self, path: str | Path) -> Path:
        from .io import save_crowd_audit

        return save_crowd_audit(self, path)

    @classmethod
    def load(
        cls, path: str | Path, *, verify_fingerprint: bool = True
    ) -> Stage5CrowdAudit:
        from .io import load_crowd_audit

        return load_crowd_audit(path, verify_fingerprint=verify_fingerprint)

    @property
    def passed(self) -> bool:
        return not self.violations

    @property
    def min_wall_clearance_m(self) -> float | None:
        values = (a.min_wall_clearance_m for a in self.avatar_summaries.values())
        return min((v for v in values if v is not None), default=None)

    @property
    def min_pairwise_body_gap_m(self) -> float | None:
        values = (a.min_pairwise_body_gap_m for a in self.avatar_summaries.values())
        return min((v for v in values if v is not None), default=None)

    @property
    def max_root_drift_m(self) -> float:
        return max(
            (a.max_root_drift_m for a in self.avatar_summaries.values()), default=0.0
        )

    @property
    def max_foot_penetration_m(self) -> float:
        return max(
            (a.max_foot_penetration_m for a in self.avatar_summaries.values()),
            default=0.0,
        )

    @property
    def max_stance_gap_m(self) -> float:
        return max(
            (a.max_stance_gap_m for a in self.avatar_summaries.values()), default=0.0
        )


@dataclass(frozen=True, slots=True)
class RetakeAttemptRecord:
    round_index: int
    avatar_id: str
    window_index: int
    reason: str
    retake_index: int
    seed: int
    tightness_override: str
    before_violation_count: int
    after_violation_count: int
    before_severity: float
    after_severity: float
    accepted: bool

    def __post_init__(self) -> None:
        _require_nonempty_str(self.avatar_id, "avatar_id")
        if self.reason not in VIOLATION_KINDS:
            raise ValueError(f"Unsupported retake reason {self.reason!r}")
        if (
            not isinstance(self.tightness_override, str)
            or self.tightness_override not in VALID_TIGHTNESS_TIERS
        ):
            raise ValueError(
                f"Unsupported tightness_override {self.tightness_override!r}"
            )
        for name in (
            "round_index",
            "window_index",
            "retake_index",
            "before_violation_count",
            "after_violation_count",
        ):
            _require_int(getattr(self, name), name, min_value=0)
        _require_int(self.seed, "seed")
        _require_nonnegative_float(self.before_severity, "before_severity")
        _require_nonnegative_float(self.after_severity, "after_severity")
        if not isinstance(self.accepted, bool):
            raise ValueError("accepted must be a bool")


@dataclass(frozen=True, slots=True)
class VerifiedCrowdResult:
    crowd: AnimatedCrowd
    initial_audit: Stage5CrowdAudit
    final_audit: Stage5CrowdAudit
    grounding_report: Stage4GroundingReport | None
    retake_history: tuple[RetakeAttemptRecord, ...]

    @property
    def passed(self) -> bool:
        return self.final_audit.passed
