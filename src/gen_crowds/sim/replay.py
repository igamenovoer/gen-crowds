"""Immutable recorded actor motion for exact, non-yielding simulation playback."""

from dataclasses import dataclass, field
from collections.abc import Sequence

import numpy as np

from gen_crowds import _core
from .types import AvatarProfile, MindDecision, gait_for_speed
from .trace import BehaviorSpan


def sample_clock(values):
    """Validate and retain an exact uniform, nonnegative sample clock."""
    array = np.array(values, dtype=np.float64, copy=True)
    if array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all() or array[0] < 0:
        raise ValueError("timestamps_s must contain at least two finite nonnegative samples")
    steps = np.diff(array)
    if np.any(steps <= 0) or not np.allclose(steps, steps[0], rtol=0, atol=min(1e-8, steps[0] / 4)):
        raise ValueError("timestamps_s must be strictly increasing and uniform")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class RecordedTrajectory:
    """Prescribed motion; kinematics are authoritative, diagnostics are recomputed."""

    avatar_id: str
    timestamps_s: Sequence[float]
    positions_xyz: Sequence[Sequence[float]]
    velocities_xyz: Sequence[Sequence[float]]
    headings_rad: Sequence[float]
    speeds_mps: Sequence[float]
    surface_ids: Sequence[str]
    active_portal_ids: Sequence[str | None]
    profile: AvatarProfile = field(default_factory=AvatarProfile)
    behavior_spans: Sequence[BehaviorSpan] = ()

    def __post_init__(self):
        if not isinstance(self.avatar_id, str) or not self.avatar_id.strip():
            raise ValueError("RecordedTrajectory requires a nonempty avatar_id")
        if not isinstance(self.profile, AvatarProfile):
            raise TypeError("RecordedTrajectory profile must be AvatarProfile")
        clock = sample_clock(self.timestamps_s)
        object.__setattr__(self, "timestamps_s", clock)
        for name, shape in (("positions_xyz", (len(clock), 3)), ("velocities_xyz", (len(clock), 3)),
                            ("headings_rad", (len(clock),)), ("speeds_mps", (len(clock),))):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{self.avatar_id}: {name} must have shape {shape} and finite values")
            if name == "speeds_mps" and np.any(array < 0):
                raise ValueError("Recorded speeds must be nonnegative")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        for name in ("surface_ids", "active_portal_ids"):
            values = tuple(getattr(self, name))
            if len(values) != len(clock) or any(not isinstance(v, str) or not v for v in values if v is not None):
                raise ValueError(f"{self.avatar_id}: invalid {name}")
            if name == "surface_ids" and any(v is None for v in values):
                raise ValueError("Recorded surfaces must be nonempty names")
            object.__setattr__(self, name, values)
        spans = tuple(self.behavior_spans)
        if any(not isinstance(span, BehaviorSpan) for span in spans):
            raise TypeError("Recorded behavior_spans must contain BehaviorSpan")
        object.__setattr__(self, "behavior_spans", spans)

    def state(self, index):
        state = _core.AgentState()
        state.id = self.avatar_id
        state.position = tuple(self.positions_xyz[index])
        state.velocity = tuple(self.velocities_xyz[index])
        state.heading_rad = float(self.headings_rad[index])
        state.speed_mps = float(self.speeds_mps[index])
        state.surface_id = self.surface_ids[index]
        state.active_portal_id = self.active_portal_ids[index] or ""
        return state

    def decision(self, index):
        time = self.timestamps_s[index]
        span = next((s for s in self.behavior_spans if s.t_start_s <= time < s.t_end_s), None)
        if span is None and index == len(self.timestamps_s) - 1:
            span = next((s for s in reversed(self.behavior_spans) if s.t_end_s == time), None)
        speed = float(self.speeds_mps[index])
        return MindDecision(
            mode=span.mode if span is not None else ("move" if speed > 0.1 else "hold"),
            gait=span.gait if span is not None else gait_for_speed(speed),
            preferred_speed_mps=speed,
            action_tag=span.action_tag if span is not None else ("move_replay" if speed > 0.1 else "stand_idle"),
            goal_id=span.goal_id if span is not None else None,
            gaze_target_xyz=span.gaze_target_xyz if span is not None else None,
            interaction_peer_id=span.interaction_peer_id if span is not None else None,
            portal_id=self.active_portal_ids[index],
            bottleneck_id=span.bottleneck_id if span is not None else None,
        )
