"""Model-agnostic backend capability declarations shared by Stage 2 and Stage 3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

ContinuationMode = Literal["none", "overlap_blend", "seed_keyframe"]
ConstraintKind = Literal[
    "root_2d_waypoints",
    "root_3d_waypoints",
    "root_heading",
    "fullbody_keyframe",
    "structured_acts",
]

VALID_CONTINUATION_MODES: frozenset[str] = frozenset({"none", "overlap_blend", "seed_keyframe"})
VALID_CONSTRAINT_KINDS: frozenset[str] = frozenset(
    {
        "root_2d_waypoints",
        "root_3d_waypoints",
        "root_heading",
        "fullbody_keyframe",
        "structured_acts",
    }
)


def _require_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def _require_positive_float(value: Any, label: str) -> float:
    out = _require_finite_float(value, label)
    if out <= 0.0:
        raise ValueError(f"{label} must be positive and finite, got {value!r}")
    return out


def _require_nonnegative_float(value: Any, label: str) -> float:
    out = _require_finite_float(value, label)
    if out < 0.0:
        raise ValueError(f"{label} must be non-negative and finite, got {value!r}")
    return out


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class MotionBackendCapabilities:
    """Pure-data, model-agnostic declaration of a motion generator's operating envelope."""

    backend_name: str = "generic"
    max_window_duration_s: float | None = 10.0
    min_window_duration_s: float = 2.0
    min_act_duration_s: float = 1.5
    output_fps: float = 30.0
    supported_constraints: tuple[ConstraintKind, ...] = (
        "root_2d_waypoints",
        "root_heading",
        "structured_acts",
    )
    continuation_mode: ContinuationMode = "overlap_blend"
    overlap_duration_s: float = 0.5
    expected_drift_margin_m: float = 0.12
    max_accel_mps2: float = 1.2
    max_decel_mps2: float = 1.6
    max_yaw_rate_rad_s: float = 2.2
    max_speed_mps: float = 2.5
    max_concurrency: int = 1
    skeleton_profile: str = "neutral-humanoid"
    supports_batch: bool = False

    def __post_init__(self) -> None:
        _require_nonempty_str(self.backend_name, "backend_name")
        min_win = _require_positive_float(self.min_window_duration_s, "min_window_duration_s")
        object.__setattr__(self, "min_window_duration_s", min_win)

        if self.max_window_duration_s is not None:
            max_win = _require_positive_float(self.max_window_duration_s, "max_window_duration_s")
            if max_win < min_win:
                raise ValueError(
                    f"max_window_duration_s ({max_win}) must be >= min_window_duration_s ({min_win})"
                )
            object.__setattr__(self, "max_window_duration_s", max_win)

        min_act = _require_positive_float(self.min_act_duration_s, "min_act_duration_s")
        object.__setattr__(self, "min_act_duration_s", min_act)

        fps = _require_positive_float(self.output_fps, "output_fps")
        object.__setattr__(self, "output_fps", fps)

        if isinstance(self.supported_constraints, str) or not isinstance(
            self.supported_constraints, Sequence
        ):
            raise ValueError("supported_constraints must be a sequence of constraint kind strings")
        deduped_constraints: list[ConstraintKind] = []
        seen: set[str] = set()
        for item in self.supported_constraints:
            if not isinstance(item, str) or item not in VALID_CONSTRAINT_KINDS:
                raise ValueError(
                    f"Unsupported constraint kind {item!r}; expected one of {sorted(VALID_CONSTRAINT_KINDS)}"
                )
            if item not in seen:
                seen.add(item)
                deduped_constraints.append(item)  # type: ignore[arg-type]
        object.__setattr__(self, "supported_constraints", tuple(deduped_constraints))

        if self.continuation_mode not in VALID_CONTINUATION_MODES:
            raise ValueError(
                f"Unsupported continuation_mode {self.continuation_mode!r}; "
                f"expected one of {sorted(VALID_CONTINUATION_MODES)}"
            )

        overlap = _require_nonnegative_float(self.overlap_duration_s, "overlap_duration_s")
        if self.max_window_duration_s is not None and overlap >= min_win:
            raise ValueError(
                f"overlap_duration_s ({overlap}) must be < min_window_duration_s ({min_win}) "
                "when max_window_duration_s is bounded"
            )
        object.__setattr__(self, "overlap_duration_s", overlap)

        object.__setattr__(
            self,
            "expected_drift_margin_m",
            _require_nonnegative_float(self.expected_drift_margin_m, "expected_drift_margin_m"),
        )
        object.__setattr__(
            self, "max_accel_mps2", _require_positive_float(self.max_accel_mps2, "max_accel_mps2")
        )
        object.__setattr__(
            self, "max_decel_mps2", _require_positive_float(self.max_decel_mps2, "max_decel_mps2")
        )
        object.__setattr__(
            self,
            "max_yaw_rate_rad_s",
            _require_positive_float(self.max_yaw_rate_rad_s, "max_yaw_rate_rad_s"),
        )
        object.__setattr__(
            self, "max_speed_mps", _require_positive_float(self.max_speed_mps, "max_speed_mps")
        )

        if isinstance(self.max_concurrency, bool) or not isinstance(self.max_concurrency, int):
            raise ValueError(f"max_concurrency must be an integer >= 1, got {self.max_concurrency!r}")
        if self.max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {self.max_concurrency!r}")

        _require_nonempty_str(self.skeleton_profile, "skeleton_profile")
        if not isinstance(self.supports_batch, bool):
            raise ValueError(f"supports_batch must be a bool, got {self.supports_batch!r}")

    @classmethod
    def default(cls) -> MotionBackendCapabilities:
        """Return a neutral generic capability profile suitable for standalone Stage 2 compilation."""
        return cls()

    def to_dict(self) -> dict[str, Any]:
        """Serialize capability fields into a plain JSON-compatible dictionary."""
        return {
            "backend_name": self.backend_name,
            "max_window_duration_s": self.max_window_duration_s,
            "min_window_duration_s": self.min_window_duration_s,
            "min_act_duration_s": self.min_act_duration_s,
            "output_fps": self.output_fps,
            "supported_constraints": list(self.supported_constraints),
            "continuation_mode": self.continuation_mode,
            "overlap_duration_s": self.overlap_duration_s,
            "expected_drift_margin_m": self.expected_drift_margin_m,
            "max_accel_mps2": self.max_accel_mps2,
            "max_decel_mps2": self.max_decel_mps2,
            "max_yaw_rate_rad_s": self.max_yaw_rate_rad_s,
            "max_speed_mps": self.max_speed_mps,
            "max_concurrency": int(self.max_concurrency),
            "skeleton_profile": self.skeleton_profile,
            "supports_batch": bool(self.supports_batch),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionBackendCapabilities:
        """Construct and validate MotionBackendCapabilities from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("MotionBackendCapabilities payload must be a mapping")
        return cls(
            backend_name=data.get("backend_name", "generic"),
            max_window_duration_s=data.get("max_window_duration_s", 10.0),
            min_window_duration_s=data.get("min_window_duration_s", 2.0),
            min_act_duration_s=data.get("min_act_duration_s", 1.5),
            output_fps=data.get("output_fps", 30.0),
            supported_constraints=tuple(
                data.get(
                    "supported_constraints",
                    ("root_2d_waypoints", "root_heading", "structured_acts"),
                )
            ),
            continuation_mode=data.get("continuation_mode", "overlap_blend"),
            overlap_duration_s=data.get("overlap_duration_s", 0.5),
            expected_drift_margin_m=data.get("expected_drift_margin_m", 0.12),
            max_accel_mps2=data.get("max_accel_mps2", 1.2),
            max_decel_mps2=data.get("max_decel_mps2", 1.6),
            max_yaw_rate_rad_s=data.get("max_yaw_rate_rad_s", 2.2),
            max_speed_mps=data.get("max_speed_mps", 2.5),
            max_concurrency=data.get("max_concurrency", 1),
            skeleton_profile=data.get("skeleton_profile", "neutral-humanoid"),
            supports_batch=data.get("supports_batch", False),
        )
