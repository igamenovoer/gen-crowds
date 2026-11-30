"""Model-blind Stage 2/3 neutral motion synthesis contract dataclasses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from gen_crowds.sim.types import BehaviorMode, Gait

from .capabilities import (
    VALID_CONTINUATION_MODES,
    ContinuationMode,
    MotionBackendCapabilities,
    _require_finite_float,
    _require_nonempty_str,
    _require_nonnegative_float,
    _require_positive_float,
)

TightnessTier = Literal["loose", "moderate", "strict"]
SeamKind = Literal["stationary_hold", "overlap_walk"]
RotationFormat = Literal["axis_angle", "quat_wxyz", "rotmat"]

VALID_TIGHTNESS_TIERS: frozenset[str] = frozenset({"loose", "moderate", "strict"})
VALID_SEAM_KINDS: frozenset[str] = frozenset({"stationary_hold", "overlap_walk"})
VALID_ROTATION_FORMATS: frozenset[str] = frozenset({"axis_angle", "quat_wxyz", "rotmat"})
_VALID_MODES: frozenset[str] = frozenset({"move", "yield", "queue", "hold", "interact"})
_VALID_GAITS: frozenset[str] = frozenset({"stroll", "walk", "brisk_walk", "jog", "stand"})


def _require_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {value!r}")
    return int(value)


def _require_vec3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-element coordinate tuple")
    coords = (
        _require_finite_float(value[0], f"{label}[0]"),
        _require_finite_float(value[1], f"{label}[1]"),
        _require_finite_float(value[2], f"{label}[2]"),
    )
    return coords


def _freeze_float_array(
    value: Any,
    *,
    label: str,
    expected_shape: tuple[int | None, ...],
) -> NDArray[np.float64]:
    arr = np.array(value, dtype=np.float64, copy=True)
    if arr.ndim != len(expected_shape):
        raise ValueError(
            f"{label} must have {len(expected_shape)}D shape {expected_shape}, got shape {arr.shape}"
        )
    for axis, expected in enumerate(expected_shape):
        if expected is not None and arr.shape[axis] != expected:
            raise ValueError(
                f"{label} axis {axis} expected size {expected}, got shape {arr.shape}"
            )
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    arr.setflags(write=False)
    return arr


def _validate_rotation_shape(
    arr: NDArray[np.float64],
    *,
    rotation_format: RotationFormat,
    prefix_shape: tuple[int, ...],
    label: str,
) -> None:
    if rotation_format == "axis_angle":
        expected = (*prefix_shape, 3)
    elif rotation_format == "quat_wxyz":
        expected = (*prefix_shape, 4)
    elif rotation_format == "rotmat":
        expected = (*prefix_shape, 3, 3)
    else:
        raise ValueError(
            f"Unsupported rotation_format {rotation_format!r}; expected one of {sorted(VALID_ROTATION_FORMATS)}"
        )
    if arr.shape != expected:
        raise ValueError(
            f"{label} for rotation_format={rotation_format!r} expected shape {expected}, got {arr.shape}"
        )


def _freeze_json_safe(value: Any, label: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        return _require_finite_float(float(value), label)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{label} contains non-finite values")
        return value.tolist()
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str):
                raise ValueError(f"{label} keys must be strings, got {k!r}")
            out[k] = _freeze_json_safe(v, f"{label}[{k!r}]")
        return MappingProxyType(out)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_safe(v, f"{label}[{i}]") for i, v in enumerate(value))
    raise ValueError(f"{label} contains non-JSON-serializable type {type(value).__name__}")


def _freeze_str_map(value: Mapping[str, str], label: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping of str -> str")
    out: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{label} keys must be non-empty strings, got {k!r}")
        if not isinstance(v, str):
            raise ValueError(f"{label}[{k!r}] must be a string, got {type(v).__name__}")
        out[k] = v
    return MappingProxyType(out)


def _validate_joint_names(names: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence) or len(names) == 0:
        raise ValueError(f"{label} must be a non-empty sequence of unique joint names")
    out: list[str] = []
    seen: set[str] = set()
    for i, name in enumerate(names):
        s = _require_nonempty_str(name, f"{label}[{i}]")
        if s in seen:
            raise ValueError(f"{label} contains duplicate joint name {s!r}")
        seen.add(s)
        out.append(s)
    return tuple(out)


def _validate_parent_indices(parents: Sequence[int], num_joints: int, label: str) -> tuple[int, ...]:
    if isinstance(parents, (str, bytes)) or not isinstance(parents, Sequence):
        raise ValueError(f"{label} must be a sequence of parent indices")
    if len(parents) != num_joints:
        raise ValueError(
            f"{label} length ({len(parents)}) must match number of joints ({num_joints})"
        )
    out: list[int] = []
    for idx, raw_p in enumerate(parents):
        p = _require_int(raw_p, f"{label}[{idx}]")
        if p < -1 or p >= num_joints:
            raise ValueError(
                f"{label}[{idx}]={p} is out of range [-1, {num_joints - 1}]"
            )
        if p == idx:
            raise ValueError(f"{label}[{idx}] cannot parent joint to itself")
        out.append(p)

    # Detect cycles across the entire skeleton forest.
    for start in range(num_joints):
        visited: set[int] = set()
        cur = start
        while cur != -1:
            if cur in visited:
                raise ValueError(f"{label} contains a cycle involving joint index {cur}")
            visited.add(cur)
            cur = out[cur]
    return tuple(out)


@dataclass(frozen=True, slots=True)
class MotionAct:
    """Hindsight-coalesced semantic human act covering [t_start_s, t_end_s] with no model prompt prose."""

    act_id: str
    t_start_s: float
    t_end_s: float
    mode: BehaviorMode
    gait: Gait
    action_tag: str
    mean_speed_mps: float = 0.0
    peak_speed_mps: float = 0.0
    goal_id: str | None = None
    gaze_target_xyz: tuple[float, float, float] | None = None
    interaction_peer_id: str | None = None
    portal_id: str | None = None
    bottleneck_id: str | None = None
    style_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str(self.act_id, "act_id")
        t0 = _require_nonnegative_float(self.t_start_s, "t_start_s")
        t1 = _require_nonnegative_float(self.t_end_s, "t_end_s")
        if t1 < t0:
            raise ValueError(f"MotionAct t_end_s ({t1}) must be >= t_start_s ({t0})")
        object.__setattr__(self, "t_start_s", t0)
        object.__setattr__(self, "t_end_s", t1)
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Unsupported MotionAct mode {self.mode!r}")
        if self.gait not in _VALID_GAITS:
            raise ValueError(f"Unsupported MotionAct gait {self.gait!r}")
        _require_nonempty_str(self.action_tag, "action_tag")
        mean_spd = _require_nonnegative_float(self.mean_speed_mps, "mean_speed_mps")
        peak_spd = _require_nonnegative_float(self.peak_speed_mps, "peak_speed_mps")
        if peak_spd + 1e-9 < mean_spd:
            raise ValueError(
                f"MotionAct peak_speed_mps ({peak_spd}) must be >= mean_speed_mps ({mean_spd})"
            )
        object.__setattr__(self, "mean_speed_mps", mean_spd)
        object.__setattr__(self, "peak_speed_mps", max(peak_spd, mean_spd))
        if self.gaze_target_xyz is not None:
            object.__setattr__(
                self, "gaze_target_xyz", _require_vec3(self.gaze_target_xyz, "gaze_target_xyz")
            )
        if isinstance(self.style_tags, str) or not isinstance(self.style_tags, Sequence):
            raise ValueError("style_tags must be a sequence of strings")
        tags = tuple(_require_nonempty_str(t, f"style_tags[{i}]") for i, t in enumerate(self.style_tags))
        object.__setattr__(self, "style_tags", tags)

    @property
    def duration_s(self) -> float:
        return self.t_end_s - self.t_start_s


@dataclass(frozen=True, slots=True)
class ConstraintSample:
    """Neutral Z-up trajectory conditioning waypoint paired with local drift budget and risk tier."""

    time_s: float
    frame_index: int
    position_xyz: tuple[float, float, float]
    heading_rad: float
    speed_mps: float
    tightness: TightnessTier
    drift_budget_m: float
    constrain_heading: bool = False
    gaze_target_xyz: tuple[float, float, float] | None = None
    surface_id: str = ""
    portal_id: str | None = None
    bottleneck_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _require_nonnegative_float(self.time_s, "time_s"))
        object.__setattr__(
            self, "frame_index", _require_int(self.frame_index, "frame_index", min_value=0)
        )
        object.__setattr__(self, "position_xyz", _require_vec3(self.position_xyz, "position_xyz"))
        object.__setattr__(
            self, "heading_rad", _require_finite_float(self.heading_rad, "heading_rad")
        )
        object.__setattr__(self, "speed_mps", _require_nonnegative_float(self.speed_mps, "speed_mps"))
        if self.tightness not in VALID_TIGHTNESS_TIERS:
            raise ValueError(
                f"Unsupported tightness {self.tightness!r}; expected one of {sorted(VALID_TIGHTNESS_TIERS)}"
            )
        object.__setattr__(
            self,
            "drift_budget_m",
            _require_nonnegative_float(self.drift_budget_m, "drift_budget_m"),
        )
        if not isinstance(self.constrain_heading, bool):
            raise ValueError("constrain_heading must be a bool")
        if self.gaze_target_xyz is not None:
            object.__setattr__(
                self, "gaze_target_xyz", _require_vec3(self.gaze_target_xyz, "gaze_target_xyz")
            )
        if not isinstance(self.surface_id, str):
            raise ValueError("surface_id must be a string")


@dataclass(frozen=True, slots=True)
class WindowSeam:
    """Boundary metadata connecting two consecutive MotionWindows of an avatar."""

    time_s: float
    kind: SeamKind
    overlap_s: float = 0.0
    requires_pose_continuation: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _require_nonnegative_float(self.time_s, "time_s"))
        if self.kind not in VALID_SEAM_KINDS:
            raise ValueError(
                f"Unsupported WindowSeam kind {self.kind!r}; expected one of {sorted(VALID_SEAM_KINDS)}"
            )
        object.__setattr__(
            self, "overlap_s", _require_nonnegative_float(self.overlap_s, "overlap_s")
        )
        if not isinstance(self.requires_pose_continuation, bool):
            raise ValueError("requires_pose_continuation must be a bool")


@dataclass(frozen=True, slots=True)
class PoseSnapshot:
    """Single-frame neutral Z-up pose snapshot passed across window boundaries for continuation."""

    time_s: float
    root_position_xyz: tuple[float, float, float]
    root_heading_rad: float
    joint_names: tuple[str, ...]
    joint_world_positions_xyz: NDArray[np.float64]
    local_joint_rotations: NDArray[np.float64] | None = None
    rotation_format: RotationFormat | None = None
    backend_state: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _require_finite_float(self.time_s, "time_s"))
        object.__setattr__(
            self,
            "root_position_xyz",
            _require_vec3(self.root_position_xyz, "root_position_xyz"),
        )
        object.__setattr__(
            self, "root_heading_rad", _require_finite_float(self.root_heading_rad, "root_heading_rad")
        )
        names = _validate_joint_names(self.joint_names, "PoseSnapshot.joint_names")
        object.__setattr__(self, "joint_names", names)
        num_joints = len(names)
        joints = _freeze_float_array(
            self.joint_world_positions_xyz,
            label="PoseSnapshot.joint_world_positions_xyz",
            expected_shape=(num_joints, 3),
        )
        object.__setattr__(self, "joint_world_positions_xyz", joints)

        if self.local_joint_rotations is None:
            if self.rotation_format is not None:
                raise ValueError(
                    "PoseSnapshot.rotation_format must be None when local_joint_rotations is None"
                )
        else:
            if self.rotation_format not in VALID_ROTATION_FORMATS:
                raise ValueError(
                    f"PoseSnapshot.rotation_format must be one of {sorted(VALID_ROTATION_FORMATS)} "
                    f"when local_joint_rotations is provided, got {self.rotation_format!r}"
                )
            rot_arr = np.array(self.local_joint_rotations, dtype=np.float64, copy=True)
            _validate_rotation_shape(
                rot_arr,
                rotation_format=self.rotation_format,
                prefix_shape=(num_joints,),
                label="PoseSnapshot.local_joint_rotations",
            )
            if not np.all(np.isfinite(rot_arr)):
                raise ValueError("PoseSnapshot.local_joint_rotations must contain only finite values")
            rot_arr.setflags(write=False)
            object.__setattr__(self, "local_joint_rotations", rot_arr)

        if not isinstance(self.backend_state, Mapping):
            raise ValueError("PoseSnapshot.backend_state must be a mapping")
        object.__setattr__(
            self,
            "backend_state",
            _freeze_json_safe(self.backend_state, "PoseSnapshot.backend_state"),
        )

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)


@dataclass(frozen=True, slots=True)
class MotionWindowRequest:
    """Self-contained, model-blind Z-up window generation request passed to a MotionGenerator."""

    avatar_id: str
    window_index: int
    timestamps_s: NDArray[np.float64]
    root_positions_xyz: NDArray[np.float64]
    root_headings_rad: NDArray[np.float64]
    root_speeds_mps: NDArray[np.float64]
    retake_index: int = 0
    seed: int = 0
    t_start_s: float | None = None
    t_end_s: float | None = None
    output_fps: float = 30.0
    acts: tuple[MotionAct, ...] = ()
    constraints: tuple[ConstraintSample, ...] = ()
    body_radius_m: float = 0.28
    height_m: float = 1.75
    role: str = "visitor"
    entry_seam: WindowSeam | None = None
    exit_seam: WindowSeam | None = None
    initial_pose: PoseSnapshot | None = None
    tightness_override: TightnessTier | None = None
    episode_fingerprint: str = ""
    scene_fingerprint: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str(self.avatar_id, "MotionWindowRequest.avatar_id")
        object.__setattr__(
            self, "window_index", _require_int(self.window_index, "window_index", min_value=0)
        )
        object.__setattr__(
            self, "retake_index", _require_int(self.retake_index, "retake_index", min_value=0)
        )
        object.__setattr__(self, "seed", _require_int(self.seed, "seed"))
        object.__setattr__(
            self, "output_fps", _require_positive_float(self.output_fps, "output_fps")
        )

        ts = _freeze_float_array(
            self.timestamps_s,
            label="MotionWindowRequest.timestamps_s",
            expected_shape=(None,),
        )
        if ts.shape[0] < 1:
            raise ValueError("MotionWindowRequest.timestamps_s must contain at least 1 frame")
        if ts.shape[0] > 1 and np.any(np.diff(ts) <= 0.0):
            raise ValueError("MotionWindowRequest.timestamps_s must be strictly increasing")
        object.__setattr__(self, "timestamps_s", ts)
        num_frames = int(ts.shape[0])

        t0 = float(ts[0]) if self.t_start_s is None else _require_nonnegative_float(self.t_start_s, "t_start_s")
        t1 = float(ts[-1]) if self.t_end_s is None else _require_nonnegative_float(self.t_end_s, "t_end_s")
        if t1 < t0:
            raise ValueError(f"MotionWindowRequest t_end_s ({t1}) must be >= t_start_s ({t0})")
        object.__setattr__(self, "t_start_s", t0)
        object.__setattr__(self, "t_end_s", t1)

        pos = _freeze_float_array(
            self.root_positions_xyz,
            label="MotionWindowRequest.root_positions_xyz",
            expected_shape=(num_frames, 3),
        )
        hdg = _freeze_float_array(
            self.root_headings_rad,
            label="MotionWindowRequest.root_headings_rad",
            expected_shape=(num_frames,),
        )
        spd = _freeze_float_array(
            self.root_speeds_mps,
            label="MotionWindowRequest.root_speeds_mps",
            expected_shape=(num_frames,),
        )
        if np.any(spd < 0.0):
            raise ValueError("MotionWindowRequest.root_speeds_mps must be non-negative")
        object.__setattr__(self, "root_positions_xyz", pos)
        object.__setattr__(self, "root_headings_rad", hdg)
        object.__setattr__(self, "root_speeds_mps", spd)

        acts = tuple(self.acts)
        for i, act in enumerate(acts):
            if not isinstance(act, MotionAct):
                raise ValueError(f"MotionWindowRequest.acts[{i}] must be a MotionAct")
        object.__setattr__(self, "acts", acts)

        constraints = tuple(self.constraints)
        for i, sample in enumerate(constraints):
            if not isinstance(sample, ConstraintSample):
                raise ValueError(f"MotionWindowRequest.constraints[{i}] must be a ConstraintSample")
        object.__setattr__(self, "constraints", constraints)

        object.__setattr__(
            self, "body_radius_m", _require_positive_float(self.body_radius_m, "body_radius_m")
        )
        object.__setattr__(self, "height_m", _require_positive_float(self.height_m, "height_m"))
        _require_nonempty_str(self.role, "MotionWindowRequest.role")

        if self.entry_seam is not None and not isinstance(self.entry_seam, WindowSeam):
            raise ValueError("entry_seam must be a WindowSeam or None")
        if self.exit_seam is not None and not isinstance(self.exit_seam, WindowSeam):
            raise ValueError("exit_seam must be a WindowSeam or None")
        if self.initial_pose is not None and not isinstance(self.initial_pose, PoseSnapshot):
            raise ValueError("initial_pose must be a PoseSnapshot or None")
        if self.tightness_override is not None and self.tightness_override not in VALID_TIGHTNESS_TIERS:
            raise ValueError(
                f"Unsupported tightness_override {self.tightness_override!r}; "
                f"expected one of {sorted(VALID_TIGHTNESS_TIERS)}"
            )
        if not isinstance(self.episode_fingerprint, str):
            raise ValueError("episode_fingerprint must be a string")
        if not isinstance(self.scene_fingerprint, str):
            raise ValueError("scene_fingerprint must be a string")

    @property
    def num_frames(self) -> int:
        return int(self.timestamps_s.shape[0])

    @property
    def duration_s(self) -> float:
        assert self.t_start_s is not None and self.t_end_s is not None
        return float(self.t_end_s - self.t_start_s)

    def save(self, path: str | Path) -> Path:
        from .io import save_motion_window_request

        return save_motion_window_request(self, path)

    @classmethod
    def load(cls, path: str | Path, *, verify_fingerprint: bool = True) -> MotionWindowRequest:
        from .io import load_motion_window_request

        return load_motion_window_request(path, verify_fingerprint=verify_fingerprint)


@dataclass(frozen=True, slots=True)
class SkeletonSemantics:
    """Topology-agnostic semantic landmarks and collision body capsules over any joint hierarchy."""

    hips: int
    head: int
    left_foot: int
    right_foot: int
    left_hand: int | None = None
    right_hand: int | None = None
    torso_radius_m: float = 0.22
    body_capsules: tuple[tuple[int, int, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "hips", _require_int(self.hips, "SkeletonSemantics.hips", min_value=0))
        object.__setattr__(self, "head", _require_int(self.head, "SkeletonSemantics.head", min_value=0))
        object.__setattr__(
            self, "left_foot", _require_int(self.left_foot, "SkeletonSemantics.left_foot", min_value=0)
        )
        object.__setattr__(
            self,
            "right_foot",
            _require_int(self.right_foot, "SkeletonSemantics.right_foot", min_value=0),
        )
        if self.left_hand is not None:
            object.__setattr__(
                self,
                "left_hand",
                _require_int(self.left_hand, "SkeletonSemantics.left_hand", min_value=0),
            )
        if self.right_hand is not None:
            object.__setattr__(
                self,
                "right_hand",
                _require_int(self.right_hand, "SkeletonSemantics.right_hand", min_value=0),
            )
        object.__setattr__(
            self,
            "torso_radius_m",
            _require_positive_float(self.torso_radius_m, "SkeletonSemantics.torso_radius_m"),
        )
        normalized_caps: list[tuple[int, int, float]] = []
        for idx, cap in enumerate(self.body_capsules):
            if isinstance(cap, (str, bytes)) or len(cap) != 3:
                raise ValueError(
                    f"SkeletonSemantics.body_capsules[{idx}] must be a (joint_a, joint_b, radius_m) 3-tuple"
                )
            ja = _require_int(cap[0], f"body_capsules[{idx}][0]", min_value=0)
            jb = _require_int(cap[1], f"body_capsules[{idx}][1]", min_value=0)
            if ja == jb:
                raise ValueError(
                    f"SkeletonSemantics.body_capsules[{idx}] endpoints must be distinct joints"
                )
            rad = _require_positive_float(cap[2], f"body_capsules[{idx}][2]")
            normalized_caps.append((ja, jb, rad))
        object.__setattr__(self, "body_capsules", tuple(normalized_caps))

    def validate_for_joint_count(self, num_joints: int) -> None:
        """Verify every semantic landmark and capsule endpoint lies within [0, num_joints)."""
        checks = [
            ("hips", self.hips),
            ("head", self.head),
            ("left_foot", self.left_foot),
            ("right_foot", self.right_foot),
        ]
        if self.left_hand is not None:
            checks.append(("left_hand", self.left_hand))
        if self.right_hand is not None:
            checks.append(("right_hand", self.right_hand))
        for field_name, jidx in checks:
            if jidx < 0 or jidx >= num_joints:
                raise ValueError(
                    f"SkeletonSemantics.{field_name}={jidx} is out of range [0, {num_joints - 1}]"
                )
        for cidx, (ja, jb, _rad) in enumerate(self.body_capsules):
            if ja >= num_joints or jb >= num_joints:
                raise ValueError(
                    f"SkeletonSemantics.body_capsules[{cidx}]=({ja}, {jb}) exceeds num_joints={num_joints}"
                )


@dataclass(frozen=True, slots=True)
class SkeletonTrack:
    """Topology-agnostic, Z-up 3D articulated skeleton trajectory with optional native passthrough."""

    avatar_id: str
    fps: float
    timestamps_s: NDArray[np.float64]
    joint_names: tuple[str, ...]
    parent_indices: tuple[int, ...]
    semantics: SkeletonSemantics
    joint_world_positions_xyz: NDArray[np.float64]
    root_positions_xyz: NDArray[np.float64]
    root_headings_rad: NDArray[np.float64]
    local_joint_rotations: NDArray[np.float64] | None = None
    rotation_format: RotationFormat | None = None
    rest_offsets_xyz: NDArray[np.float64] | None = None
    artifact_refs: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    backend_metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _require_nonempty_str(self.avatar_id, "SkeletonTrack.avatar_id")
        object.__setattr__(self, "fps", _require_positive_float(self.fps, "SkeletonTrack.fps"))

        ts = _freeze_float_array(
            self.timestamps_s,
            label="SkeletonTrack.timestamps_s",
            expected_shape=(None,),
        )
        if ts.shape[0] < 1:
            raise ValueError("SkeletonTrack.timestamps_s must contain at least 1 frame")
        if ts.shape[0] > 1 and np.any(np.diff(ts) <= 0.0):
            raise ValueError("SkeletonTrack.timestamps_s must be strictly increasing")
        object.__setattr__(self, "timestamps_s", ts)
        num_frames = int(ts.shape[0])

        names = _validate_joint_names(self.joint_names, "SkeletonTrack.joint_names")
        object.__setattr__(self, "joint_names", names)
        num_joints = len(names)

        parents = _validate_parent_indices(
            self.parent_indices, num_joints, "SkeletonTrack.parent_indices"
        )
        object.__setattr__(self, "parent_indices", parents)

        if not isinstance(self.semantics, SkeletonSemantics):
            raise ValueError("SkeletonTrack.semantics must be a SkeletonSemantics instance")
        self.semantics.validate_for_joint_count(num_joints)

        joints = _freeze_float_array(
            self.joint_world_positions_xyz,
            label="SkeletonTrack.joint_world_positions_xyz",
            expected_shape=(num_frames, num_joints, 3),
        )
        roots = _freeze_float_array(
            self.root_positions_xyz,
            label="SkeletonTrack.root_positions_xyz",
            expected_shape=(num_frames, 3),
        )
        headings = _freeze_float_array(
            self.root_headings_rad,
            label="SkeletonTrack.root_headings_rad",
            expected_shape=(num_frames,),
        )
        object.__setattr__(self, "joint_world_positions_xyz", joints)
        object.__setattr__(self, "root_positions_xyz", roots)
        object.__setattr__(self, "root_headings_rad", headings)

        if self.local_joint_rotations is None:
            if self.rotation_format is not None:
                raise ValueError(
                    "SkeletonTrack.rotation_format must be None when local_joint_rotations is None"
                )
        else:
            if self.rotation_format not in VALID_ROTATION_FORMATS:
                raise ValueError(
                    f"SkeletonTrack.rotation_format must be one of {sorted(VALID_ROTATION_FORMATS)} "
                    f"when local_joint_rotations is provided, got {self.rotation_format!r}"
                )
            rot_arr = np.array(self.local_joint_rotations, dtype=np.float64, copy=True)
            _validate_rotation_shape(
                rot_arr,
                rotation_format=self.rotation_format,
                prefix_shape=(num_frames, num_joints),
                label="SkeletonTrack.local_joint_rotations",
            )
            if not np.all(np.isfinite(rot_arr)):
                raise ValueError("SkeletonTrack.local_joint_rotations must contain only finite values")
            rot_arr.setflags(write=False)
            object.__setattr__(self, "local_joint_rotations", rot_arr)

        if self.rest_offsets_xyz is not None:
            offsets = _freeze_float_array(
                self.rest_offsets_xyz,
                label="SkeletonTrack.rest_offsets_xyz",
                expected_shape=(num_joints, 3),
            )
            object.__setattr__(self, "rest_offsets_xyz", offsets)

        object.__setattr__(
            self, "artifact_refs", _freeze_str_map(self.artifact_refs, "SkeletonTrack.artifact_refs")
        )
        if not isinstance(self.backend_metadata, Mapping):
            raise ValueError("SkeletonTrack.backend_metadata must be a mapping")
        object.__setattr__(
            self,
            "backend_metadata",
            _freeze_json_safe(self.backend_metadata, "SkeletonTrack.backend_metadata"),
        )

    @property
    def num_frames(self) -> int:
        return int(self.timestamps_s.shape[0])

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def duration_s(self) -> float:
        return float(self.timestamps_s[-1] - self.timestamps_s[0])

    def pose_snapshot(
        self,
        frame_index: int = -1,
        *,
        backend_state: Mapping[str, Any] | None = None,
    ) -> PoseSnapshot:
        """Extract an immutable single-frame PoseSnapshot for window continuation."""
        idx = int(frame_index)
        if idx < 0:
            idx += self.num_frames
        if idx < 0 or idx >= self.num_frames:
            raise IndexError(
                f"frame_index {frame_index} out of range for track with {self.num_frames} frames"
            )
        r = self.root_positions_xyz[idx]
        local_rot = (
            self.local_joint_rotations[idx] if self.local_joint_rotations is not None else None
        )
        return PoseSnapshot(
            time_s=float(self.timestamps_s[idx]),
            root_position_xyz=(float(r[0]), float(r[1]), float(r[2])),
            root_heading_rad=float(self.root_headings_rad[idx]),
            joint_names=self.joint_names,
            joint_world_positions_xyz=self.joint_world_positions_xyz[idx],
            local_joint_rotations=local_rot,
            rotation_format=self.rotation_format,
            backend_state=backend_state if backend_state is not None else {},
        )

    def save(self, path: str | Path) -> Path:
        from .io import save_skeleton_track

        return save_skeleton_track(self, path)

    @classmethod
    def load(cls, path: str | Path, *, verify_fingerprint: bool = True) -> SkeletonTrack:
        from .io import load_skeleton_track

        return load_skeleton_track(path, verify_fingerprint=verify_fingerprint)


@dataclass(frozen=True, slots=True)
class WindowProvenance:
    """Audit and reproducibility provenance record for one synthesized avatar window."""

    avatar_id: str
    window_index: int
    retake_index: int
    seed: int
    t_start_s: float
    t_end_s: float
    num_frames: int
    backend_name: str
    continuation_mode: ContinuationMode
    tightness_override: TightnessTier | None = None
    seam_in_kind: SeamKind | None = None
    seam_overlap_s: float = 0.0
    seam_root_gap_m: float | None = None
    seam_max_joint_gap_m: float | None = None
    warnings: tuple[str, ...] = ()
    artifact_refs: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _require_nonempty_str(self.avatar_id, "WindowProvenance.avatar_id")
        object.__setattr__(
            self, "window_index", _require_int(self.window_index, "window_index", min_value=0)
        )
        object.__setattr__(
            self, "retake_index", _require_int(self.retake_index, "retake_index", min_value=0)
        )
        object.__setattr__(self, "seed", _require_int(self.seed, "seed"))
        t0 = _require_nonnegative_float(self.t_start_s, "t_start_s")
        t1 = _require_nonnegative_float(self.t_end_s, "t_end_s")
        if t1 < t0:
            raise ValueError(f"WindowProvenance t_end_s ({t1}) must be >= t_start_s ({t0})")
        object.__setattr__(self, "t_start_s", t0)
        object.__setattr__(self, "t_end_s", t1)
        object.__setattr__(
            self, "num_frames", _require_int(self.num_frames, "num_frames", min_value=1)
        )
        _require_nonempty_str(self.backend_name, "WindowProvenance.backend_name")
        if self.continuation_mode not in VALID_CONTINUATION_MODES:
            raise ValueError(f"Unsupported continuation_mode {self.continuation_mode!r}")
        if self.tightness_override is not None and self.tightness_override not in VALID_TIGHTNESS_TIERS:
            raise ValueError(f"Unsupported tightness_override {self.tightness_override!r}")
        if self.seam_in_kind is not None and self.seam_in_kind not in VALID_SEAM_KINDS:
            raise ValueError(f"Unsupported seam_in_kind {self.seam_in_kind!r}")
        object.__setattr__(
            self, "seam_overlap_s", _require_nonnegative_float(self.seam_overlap_s, "seam_overlap_s")
        )
        if self.seam_root_gap_m is not None:
            object.__setattr__(
                self,
                "seam_root_gap_m",
                _require_nonnegative_float(self.seam_root_gap_m, "seam_root_gap_m"),
            )
        if self.seam_max_joint_gap_m is not None:
            object.__setattr__(
                self,
                "seam_max_joint_gap_m",
                _require_nonnegative_float(self.seam_max_joint_gap_m, "seam_max_joint_gap_m"),
            )
        if isinstance(self.warnings, str) or not isinstance(self.warnings, Sequence):
            raise ValueError("WindowProvenance.warnings must be a sequence of strings")
        object.__setattr__(
            self, "warnings", tuple(str(w) for w in self.warnings)
        )
        object.__setattr__(
            self,
            "artifact_refs",
            _freeze_str_map(self.artifact_refs, "WindowProvenance.artifact_refs"),
        )


@dataclass(frozen=True, slots=True)
class AnimatedCrowd:
    """Stitched multi-avatar Stage 3 output with canonical provenance and SHA-256 fingerprint."""

    episode_fingerprint: str
    scene_fingerprint: str
    trace_fingerprint: str
    seed: int
    output_fps: float
    capabilities: MotionBackendCapabilities
    tracks: Mapping[str, SkeletonTrack]
    provenance: Mapping[str, tuple[WindowProvenance, ...]]
    fingerprint: str = ""
    window_tracks: Mapping[str, tuple[SkeletonTrack, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if not isinstance(self.episode_fingerprint, str):
            raise ValueError("AnimatedCrowd.episode_fingerprint must be a string")
        if not isinstance(self.scene_fingerprint, str):
            raise ValueError("AnimatedCrowd.scene_fingerprint must be a string")
        if not isinstance(self.trace_fingerprint, str):
            raise ValueError("AnimatedCrowd.trace_fingerprint must be a string")
        object.__setattr__(self, "seed", _require_int(self.seed, "AnimatedCrowd.seed"))
        object.__setattr__(
            self, "output_fps", _require_positive_float(self.output_fps, "AnimatedCrowd.output_fps")
        )
        if not isinstance(self.capabilities, MotionBackendCapabilities):
            raise ValueError("AnimatedCrowd.capabilities must be a MotionBackendCapabilities instance")
        if not isinstance(self.tracks, Mapping):
            raise ValueError("AnimatedCrowd.tracks must be a mapping of avatar_id -> SkeletonTrack")
        if not isinstance(self.provenance, Mapping):
            raise ValueError("AnimatedCrowd.provenance must be a mapping of avatar_id -> WindowProvenance tuple")

        ordered_tracks: dict[str, SkeletonTrack] = {}
        for aid in sorted(self.tracks.keys()):
            tr = self.tracks[aid]
            if not isinstance(tr, SkeletonTrack):
                raise ValueError(f"AnimatedCrowd.tracks[{aid!r}] must be a SkeletonTrack")
            if tr.avatar_id != aid:
                raise ValueError(
                    f"AnimatedCrowd.tracks key {aid!r} mismatches track.avatar_id {tr.avatar_id!r}"
                )
            ordered_tracks[aid] = tr
        object.__setattr__(self, "tracks", MappingProxyType(ordered_tracks))

        ordered_prov: dict[str, tuple[WindowProvenance, ...]] = {}
        for aid in sorted(self.provenance.keys()):
            if aid not in ordered_tracks:
                raise ValueError(
                    f"AnimatedCrowd.provenance contains unknown avatar_id {aid!r} not in tracks"
                )
            entries = tuple(self.provenance[aid])
            for idx, p in enumerate(entries):
                if not isinstance(p, WindowProvenance):
                    raise ValueError(
                        f"AnimatedCrowd.provenance[{aid!r}][{idx}] must be a WindowProvenance"
                    )
                if p.avatar_id != aid:
                    raise ValueError(
                        f"AnimatedCrowd.provenance[{aid!r}][{idx}].avatar_id mismatch ({p.avatar_id!r})"
                    )
            ordered_prov[aid] = tuple(sorted(entries, key=lambda p: p.window_index))
        for aid in ordered_tracks:
            if aid not in ordered_prov:
                ordered_prov[aid] = ()
        object.__setattr__(
            self,
            "provenance",
            MappingProxyType({aid: ordered_prov[aid] for aid in sorted(ordered_prov.keys())}),
        )

        ordered_win: dict[str, tuple[SkeletonTrack, ...]] = {}
        if not isinstance(self.window_tracks, Mapping):
            raise ValueError("AnimatedCrowd.window_tracks must be a mapping")
        for aid in sorted(self.window_tracks.keys()):
            if aid not in ordered_tracks:
                raise ValueError(
                    f"AnimatedCrowd.window_tracks contains unknown avatar_id {aid!r} not in tracks"
                )
            wtracks = tuple(self.window_tracks[aid])
            for idx, wt in enumerate(wtracks):
                if not isinstance(wt, SkeletonTrack):
                    raise ValueError(
                        f"AnimatedCrowd.window_tracks[{aid!r}][{idx}] must be a SkeletonTrack"
                    )
            ordered_win[aid] = wtracks
        object.__setattr__(self, "window_tracks", MappingProxyType(ordered_win))

        if not isinstance(self.fingerprint, str):
            raise ValueError("AnimatedCrowd.fingerprint must be a string")
        if self.fingerprint and not self.fingerprint.startswith("sha256:"):
            raise ValueError(
                f"AnimatedCrowd.fingerprint must start with 'sha256:' when provided, got {self.fingerprint!r}"
            )
        if not self.fingerprint:
            from .io import compute_animated_crowd_fingerprint

            object.__setattr__(self, "fingerprint", compute_animated_crowd_fingerprint(self))

    @property
    def avatar_ids(self) -> tuple[str, ...]:
        return tuple(self.tracks.keys())

    def save(self, path: str | Path) -> Path:
        from .io import save_animated_crowd

        return save_animated_crowd(self, path)

    @classmethod
    def load(cls, path: str | Path, *, verify_fingerprint: bool = True) -> AnimatedCrowd:
        from .io import load_animated_crowd

        return load_animated_crowd(path, verify_fingerprint=verify_fingerprint)
