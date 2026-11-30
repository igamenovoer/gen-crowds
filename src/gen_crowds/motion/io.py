"""Canonical schema-v1 JSON serialization and SHA-256 fingerprinting for Stage 3 contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gen_crowds.scene.io import (
    NAVSCENE_FRAME,
    NAVSCENE_UNITS,
    _norm_float,
    compute_payload_fingerprint,
)

from .capabilities import MotionBackendCapabilities
from .contracts import (
    AnimatedCrowd,
    ConstraintSample,
    MotionAct,
    MotionWindowRequest,
    PoseSnapshot,
    SkeletonSemantics,
    SkeletonTrack,
    WindowProvenance,
    WindowSeam,
)

MOTION_SCHEMA_VERSION = 1


def _norm_vec3_opt(vec: tuple[float, float, float] | None) -> list[float] | None:
    if vec is None:
        return None
    return [_norm_float(vec[0]), _norm_float(vec[1]), _norm_float(vec[2])]


def _norm_ndarray(arr: NDArray[np.float64]) -> list[Any]:
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite float array cannot be serialized")
    rounded = np.round(arr.astype(np.float64, copy=False), 9)
    rounded = np.where(rounded == 0.0, 0.0, rounded)
    return rounded.tolist()


def _unfreeze_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        return _norm_float(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _norm_ndarray(obj)
    if isinstance(obj, Mapping):
        return {str(k): _unfreeze_json_safe(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_unfreeze_json_safe(v) for v in obj]
    raise TypeError(f"Unsupported type in motion JSON payload: {type(obj).__name__}")


def _validate_envelope(
    data: Any,
    *,
    expected_artifact_type: str,
    verify_fingerprint: bool,
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{expected_artifact_type} JSON root must be an object")
    version = data.get("schema_version")
    if isinstance(version, bool) or version != MOTION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported {expected_artifact_type} schema_version {version!r}; "
            f"expected {MOTION_SCHEMA_VERSION}"
        )
    artifact_type = data.get("artifact_type")
    if artifact_type != expected_artifact_type:
        raise ValueError(
            f"Unexpected artifact_type {artifact_type!r}; expected {expected_artifact_type!r}"
        )
    if data.get("units") != NAVSCENE_UNITS:
        raise ValueError(
            f"Unsupported units {data.get('units')!r}; expected {NAVSCENE_UNITS!r}"
        )
    if data.get("frame") != NAVSCENE_FRAME:
        raise ValueError(
            f"Unsupported frame {data.get('frame')!r}; expected {NAVSCENE_FRAME!r}"
        )
    if verify_fingerprint:
        stored_fp = data.get("fingerprint")
        if not isinstance(stored_fp, str) or not stored_fp.startswith("sha256:"):
            raise ValueError(f"{expected_artifact_type} JSON is missing a valid 'fingerprint' string")
        computed_fp = compute_payload_fingerprint(data)
        if stored_fp != computed_fp:
            raise ValueError(
                f"{expected_artifact_type} fingerprint mismatch: file has {stored_fp}, "
                f"computed {computed_fp} (pass verify_fingerprint=False to load hand-edited files)"
            )
    return data


def _read_json_file(path: str | Path, label: str) -> Any:
    in_path = Path(path)
    try:
        return json.loads(in_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read {label} JSON from {in_path}: {exc}") from exc


def _write_json_payload(payload: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    to_write = dict(payload)
    if not to_write.get("fingerprint"):
        to_write["fingerprint"] = compute_payload_fingerprint(to_write)
    text = json.dumps(to_write, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Sub-record dict codecs (shared by Stage 2 & Stage 3 IO)
# ---------------------------------------------------------------------------


def motion_act_to_dict(act: MotionAct) -> dict[str, Any]:
    return {
        "act_id": act.act_id,
        "t_start_s": _norm_float(act.t_start_s),
        "t_end_s": _norm_float(act.t_end_s),
        "mode": act.mode,
        "gait": act.gait,
        "action_tag": act.action_tag,
        "mean_speed_mps": _norm_float(act.mean_speed_mps),
        "peak_speed_mps": _norm_float(act.peak_speed_mps),
        "goal_id": act.goal_id,
        "gaze_target_xyz": _norm_vec3_opt(act.gaze_target_xyz),
        "interaction_peer_id": act.interaction_peer_id,
        "portal_id": act.portal_id,
        "bottleneck_id": act.bottleneck_id,
        "style_tags": list(act.style_tags),
    }


def motion_act_from_dict(data: Mapping[str, Any]) -> MotionAct:
    if not isinstance(data, Mapping):
        raise ValueError("MotionAct entry must be an object")
    gaze = data.get("gaze_target_xyz")
    return MotionAct(
        act_id=data["act_id"],
        t_start_s=float(data["t_start_s"]),
        t_end_s=float(data["t_end_s"]),
        mode=data["mode"],
        gait=data["gait"],
        action_tag=data["action_tag"],
        mean_speed_mps=float(data.get("mean_speed_mps", 0.0)),
        peak_speed_mps=float(data.get("peak_speed_mps", 0.0)),
        goal_id=data.get("goal_id"),
        gaze_target_xyz=tuple(float(c) for c in gaze) if gaze is not None else None,
        interaction_peer_id=data.get("interaction_peer_id"),
        portal_id=data.get("portal_id"),
        bottleneck_id=data.get("bottleneck_id"),
        style_tags=tuple(data.get("style_tags", ())),
    )


def constraint_sample_to_dict(sample: ConstraintSample) -> dict[str, Any]:
    return {
        "time_s": _norm_float(sample.time_s),
        "frame_index": int(sample.frame_index),
        "position_xyz": [_norm_float(c) for c in sample.position_xyz],
        "heading_rad": _norm_float(sample.heading_rad),
        "speed_mps": _norm_float(sample.speed_mps),
        "tightness": sample.tightness,
        "drift_budget_m": _norm_float(sample.drift_budget_m),
        "constrain_heading": bool(sample.constrain_heading),
        "gaze_target_xyz": _norm_vec3_opt(sample.gaze_target_xyz),
        "surface_id": sample.surface_id,
        "portal_id": sample.portal_id,
        "bottleneck_id": sample.bottleneck_id,
    }


def constraint_sample_from_dict(data: Mapping[str, Any]) -> ConstraintSample:
    if not isinstance(data, Mapping):
        raise ValueError("ConstraintSample entry must be an object")
    gaze = data.get("gaze_target_xyz")
    return ConstraintSample(
        time_s=float(data["time_s"]),
        frame_index=int(data["frame_index"]),
        position_xyz=tuple(float(c) for c in data["position_xyz"]),
        heading_rad=float(data["heading_rad"]),
        speed_mps=float(data["speed_mps"]),
        tightness=data["tightness"],
        drift_budget_m=float(data["drift_budget_m"]),
        constrain_heading=bool(data.get("constrain_heading", False)),
        gaze_target_xyz=tuple(float(c) for c in gaze) if gaze is not None else None,
        surface_id=str(data.get("surface_id", "")),
        portal_id=data.get("portal_id"),
        bottleneck_id=data.get("bottleneck_id"),
    )


def window_seam_to_dict(seam: WindowSeam) -> dict[str, Any]:
    return {
        "time_s": _norm_float(seam.time_s),
        "kind": seam.kind,
        "overlap_s": _norm_float(seam.overlap_s),
        "requires_pose_continuation": bool(seam.requires_pose_continuation),
    }


def window_seam_from_dict(data: Mapping[str, Any]) -> WindowSeam:
    if not isinstance(data, Mapping):
        raise ValueError("WindowSeam entry must be an object")
    return WindowSeam(
        time_s=float(data["time_s"]),
        kind=data["kind"],
        overlap_s=float(data.get("overlap_s", 0.0)),
        requires_pose_continuation=bool(data.get("requires_pose_continuation", False)),
    )


def pose_snapshot_to_dict(pose: PoseSnapshot) -> dict[str, Any]:
    return {
        "time_s": _norm_float(pose.time_s),
        "root_position_xyz": [_norm_float(c) for c in pose.root_position_xyz],
        "root_heading_rad": _norm_float(pose.root_heading_rad),
        "joint_names": list(pose.joint_names),
        "joint_world_positions_xyz": _norm_ndarray(pose.joint_world_positions_xyz),
        "local_joint_rotations": (
            _norm_ndarray(pose.local_joint_rotations)
            if pose.local_joint_rotations is not None
            else None
        ),
        "rotation_format": pose.rotation_format,
        "backend_state": _unfreeze_json_safe(pose.backend_state),
    }


def pose_snapshot_from_dict(data: Mapping[str, Any]) -> PoseSnapshot:
    if not isinstance(data, Mapping):
        raise ValueError("PoseSnapshot entry must be an object")
    local_rot = data.get("local_joint_rotations")
    return PoseSnapshot(
        time_s=float(data["time_s"]),
        root_position_xyz=tuple(float(c) for c in data["root_position_xyz"]),
        root_heading_rad=float(data["root_heading_rad"]),
        joint_names=tuple(data["joint_names"]),
        joint_world_positions_xyz=np.asarray(data["joint_world_positions_xyz"], dtype=np.float64),
        local_joint_rotations=(
            np.asarray(local_rot, dtype=np.float64) if local_rot is not None else None
        ),
        rotation_format=data.get("rotation_format"),
        backend_state=data.get("backend_state", {}),
    )


def skeleton_semantics_to_dict(sem: SkeletonSemantics) -> dict[str, Any]:
    return {
        "hips": int(sem.hips),
        "head": int(sem.head),
        "left_foot": int(sem.left_foot),
        "right_foot": int(sem.right_foot),
        "left_hand": int(sem.left_hand) if sem.left_hand is not None else None,
        "right_hand": int(sem.right_hand) if sem.right_hand is not None else None,
        "torso_radius_m": _norm_float(sem.torso_radius_m),
        "body_capsules": [[int(a), int(b), _norm_float(r)] for a, b, r in sem.body_capsules],
    }


def skeleton_semantics_from_dict(data: Mapping[str, Any]) -> SkeletonSemantics:
    if not isinstance(data, Mapping):
        raise ValueError("SkeletonSemantics entry must be an object")
    caps_raw = data.get("body_capsules", ())
    caps = tuple((int(c[0]), int(c[1]), float(c[2])) for c in caps_raw)
    return SkeletonSemantics(
        hips=int(data["hips"]),
        head=int(data["head"]),
        left_foot=int(data["left_foot"]),
        right_foot=int(data["right_foot"]),
        left_hand=int(data["left_hand"]) if data.get("left_hand") is not None else None,
        right_hand=int(data["right_hand"]) if data.get("right_hand") is not None else None,
        torso_radius_m=float(data.get("torso_radius_m", 0.22)),
        body_capsules=caps,
    )


def window_provenance_to_dict(prov: WindowProvenance) -> dict[str, Any]:
    return {
        "avatar_id": prov.avatar_id,
        "window_index": int(prov.window_index),
        "retake_index": int(prov.retake_index),
        "seed": int(prov.seed),
        "t_start_s": _norm_float(prov.t_start_s),
        "t_end_s": _norm_float(prov.t_end_s),
        "num_frames": int(prov.num_frames),
        "backend_name": prov.backend_name,
        "continuation_mode": prov.continuation_mode,
        "tightness_override": prov.tightness_override,
        "seam_in_kind": prov.seam_in_kind,
        "seam_overlap_s": _norm_float(prov.seam_overlap_s),
        "seam_root_gap_m": (
            _norm_float(prov.seam_root_gap_m) if prov.seam_root_gap_m is not None else None
        ),
        "seam_max_joint_gap_m": (
            _norm_float(prov.seam_max_joint_gap_m) if prov.seam_max_joint_gap_m is not None else None
        ),
        "warnings": list(prov.warnings),
        "artifact_refs": {k: v for k, v in sorted(prov.artifact_refs.items())},
    }


def window_provenance_from_dict(data: Mapping[str, Any]) -> WindowProvenance:
    if not isinstance(data, Mapping):
        raise ValueError("WindowProvenance entry must be an object")
    return WindowProvenance(
        avatar_id=data["avatar_id"],
        window_index=int(data["window_index"]),
        retake_index=int(data["retake_index"]),
        seed=int(data["seed"]),
        t_start_s=float(data["t_start_s"]),
        t_end_s=float(data["t_end_s"]),
        num_frames=int(data["num_frames"]),
        backend_name=data["backend_name"],
        continuation_mode=data["continuation_mode"],
        tightness_override=data.get("tightness_override"),
        seam_in_kind=data.get("seam_in_kind"),
        seam_overlap_s=float(data.get("seam_overlap_s", 0.0)),
        seam_root_gap_m=(
            float(data["seam_root_gap_m"]) if data.get("seam_root_gap_m") is not None else None
        ),
        seam_max_joint_gap_m=(
            float(data["seam_max_joint_gap_m"])
            if data.get("seam_max_joint_gap_m") is not None
            else None
        ),
        warnings=tuple(data.get("warnings", ())),
        artifact_refs=data.get("artifact_refs", {}),
    )


def _skeleton_track_body_to_dict(track: SkeletonTrack) -> dict[str, Any]:
    return {
        "avatar_id": track.avatar_id,
        "fps": _norm_float(track.fps),
        "timestamps_s": _norm_ndarray(track.timestamps_s),
        "joint_names": list(track.joint_names),
        "parent_indices": [int(p) for p in track.parent_indices],
        "semantics": skeleton_semantics_to_dict(track.semantics),
        "joint_world_positions_xyz": _norm_ndarray(track.joint_world_positions_xyz),
        "root_positions_xyz": _norm_ndarray(track.root_positions_xyz),
        "root_headings_rad": _norm_ndarray(track.root_headings_rad),
        "local_joint_rotations": (
            _norm_ndarray(track.local_joint_rotations)
            if track.local_joint_rotations is not None
            else None
        ),
        "rotation_format": track.rotation_format,
        "rest_offsets_xyz": (
            _norm_ndarray(track.rest_offsets_xyz) if track.rest_offsets_xyz is not None else None
        ),
        "artifact_refs": {k: v for k, v in sorted(track.artifact_refs.items())},
        "backend_metadata": _unfreeze_json_safe(track.backend_metadata),
    }


def _skeleton_track_body_from_dict(data: Mapping[str, Any]) -> SkeletonTrack:
    if not isinstance(data, Mapping):
        raise ValueError("SkeletonTrack entry must be an object")
    local_rot = data.get("local_joint_rotations")
    rest_off = data.get("rest_offsets_xyz")
    return SkeletonTrack(
        avatar_id=data["avatar_id"],
        fps=float(data["fps"]),
        timestamps_s=np.asarray(data["timestamps_s"], dtype=np.float64),
        joint_names=tuple(data["joint_names"]),
        parent_indices=tuple(int(p) for p in data["parent_indices"]),
        semantics=skeleton_semantics_from_dict(data["semantics"]),
        joint_world_positions_xyz=np.asarray(data["joint_world_positions_xyz"], dtype=np.float64),
        root_positions_xyz=np.asarray(data["root_positions_xyz"], dtype=np.float64),
        root_headings_rad=np.asarray(data["root_headings_rad"], dtype=np.float64),
        local_joint_rotations=(
            np.asarray(local_rot, dtype=np.float64) if local_rot is not None else None
        ),
        rotation_format=data.get("rotation_format"),
        rest_offsets_xyz=np.asarray(rest_off, dtype=np.float64) if rest_off is not None else None,
        artifact_refs=data.get("artifact_refs", {}),
        backend_metadata=data.get("backend_metadata", {}),
    )


# ---------------------------------------------------------------------------
# Top-level schema-v1 artifact codecs & persistence
# ---------------------------------------------------------------------------


def capabilities_to_payload(capabilities: MotionBackendCapabilities) -> dict[str, Any]:
    return {
        "schema_version": MOTION_SCHEMA_VERSION,
        "artifact_type": "motion_backend_capabilities",
        "units": NAVSCENE_UNITS,
        "frame": NAVSCENE_FRAME,
        "capabilities": _unfreeze_json_safe(capabilities.to_dict()),
    }


def compute_capabilities_fingerprint(capabilities: MotionBackendCapabilities) -> str:
    return compute_payload_fingerprint(capabilities_to_payload(capabilities))


def save_capabilities(capabilities: MotionBackendCapabilities, path: str | Path) -> Path:
    return _write_json_payload(capabilities_to_payload(capabilities), path)


def load_capabilities(
    path: str | Path, *, verify_fingerprint: bool = True
) -> MotionBackendCapabilities:
    data = _validate_envelope(
        _read_json_file(path, "MotionBackendCapabilities"),
        expected_artifact_type="motion_backend_capabilities",
        verify_fingerprint=verify_fingerprint,
    )
    return MotionBackendCapabilities.from_dict(data["capabilities"])


def motion_window_request_to_payload(request: MotionWindowRequest) -> dict[str, Any]:
    return {
        "schema_version": MOTION_SCHEMA_VERSION,
        "artifact_type": "motion_window_request",
        "units": NAVSCENE_UNITS,
        "frame": NAVSCENE_FRAME,
        "avatar_id": request.avatar_id,
        "window_index": int(request.window_index),
        "retake_index": int(request.retake_index),
        "seed": int(request.seed),
        "t_start_s": _norm_float(request.t_start_s if request.t_start_s is not None else 0.0),
        "t_end_s": _norm_float(request.t_end_s if request.t_end_s is not None else 0.0),
        "output_fps": _norm_float(request.output_fps),
        "timestamps_s": _norm_ndarray(request.timestamps_s),
        "root_positions_xyz": _norm_ndarray(request.root_positions_xyz),
        "root_headings_rad": _norm_ndarray(request.root_headings_rad),
        "root_speeds_mps": _norm_ndarray(request.root_speeds_mps),
        "acts": [motion_act_to_dict(a) for a in request.acts],
        "constraints": [constraint_sample_to_dict(c) for c in request.constraints],
        "body_radius_m": _norm_float(request.body_radius_m),
        "height_m": _norm_float(request.height_m),
        "role": request.role,
        "entry_seam": (
            window_seam_to_dict(request.entry_seam) if request.entry_seam is not None else None
        ),
        "exit_seam": (
            window_seam_to_dict(request.exit_seam) if request.exit_seam is not None else None
        ),
        "initial_pose": (
            pose_snapshot_to_dict(request.initial_pose) if request.initial_pose is not None else None
        ),
        "tightness_override": request.tightness_override,
        "episode_fingerprint": request.episode_fingerprint,
        "scene_fingerprint": request.scene_fingerprint,
    }


def compute_motion_window_request_fingerprint(request: MotionWindowRequest) -> str:
    return compute_payload_fingerprint(motion_window_request_to_payload(request))


def save_motion_window_request(request: MotionWindowRequest, path: str | Path) -> Path:
    return _write_json_payload(motion_window_request_to_payload(request), path)


def load_motion_window_request(
    path: str | Path, *, verify_fingerprint: bool = True
) -> MotionWindowRequest:
    data = _validate_envelope(
        _read_json_file(path, "MotionWindowRequest"),
        expected_artifact_type="motion_window_request",
        verify_fingerprint=verify_fingerprint,
    )
    entry_seam = data.get("entry_seam")
    exit_seam = data.get("exit_seam")
    init_pose = data.get("initial_pose")
    return MotionWindowRequest(
        avatar_id=data["avatar_id"],
        window_index=int(data["window_index"]),
        retake_index=int(data.get("retake_index", 0)),
        seed=int(data.get("seed", 0)),
        t_start_s=float(data["t_start_s"]),
        t_end_s=float(data["t_end_s"]),
        output_fps=float(data["output_fps"]),
        timestamps_s=np.asarray(data["timestamps_s"], dtype=np.float64),
        root_positions_xyz=np.asarray(data["root_positions_xyz"], dtype=np.float64),
        root_headings_rad=np.asarray(data["root_headings_rad"], dtype=np.float64),
        root_speeds_mps=np.asarray(data["root_speeds_mps"], dtype=np.float64),
        acts=tuple(motion_act_from_dict(a) for a in data.get("acts", ())),
        constraints=tuple(constraint_sample_from_dict(c) for c in data.get("constraints", ())),
        body_radius_m=float(data.get("body_radius_m", 0.28)),
        height_m=float(data.get("height_m", 1.75)),
        role=str(data.get("role", "visitor")),
        entry_seam=window_seam_from_dict(entry_seam) if entry_seam is not None else None,
        exit_seam=window_seam_from_dict(exit_seam) if exit_seam is not None else None,
        initial_pose=pose_snapshot_from_dict(init_pose) if init_pose is not None else None,
        tightness_override=data.get("tightness_override"),
        episode_fingerprint=str(data.get("episode_fingerprint", "")),
        scene_fingerprint=str(data.get("scene_fingerprint", "")),
    )


def skeleton_track_to_payload(track: SkeletonTrack) -> dict[str, Any]:
    return {
        "schema_version": MOTION_SCHEMA_VERSION,
        "artifact_type": "skeleton_track",
        "units": NAVSCENE_UNITS,
        "frame": NAVSCENE_FRAME,
        "track": _skeleton_track_body_to_dict(track),
    }


def compute_skeleton_track_fingerprint(track: SkeletonTrack) -> str:
    return compute_payload_fingerprint(skeleton_track_to_payload(track))


def save_skeleton_track(track: SkeletonTrack, path: str | Path) -> Path:
    return _write_json_payload(skeleton_track_to_payload(track), path)


def load_skeleton_track(path: str | Path, *, verify_fingerprint: bool = True) -> SkeletonTrack:
    data = _validate_envelope(
        _read_json_file(path, "SkeletonTrack"),
        expected_artifact_type="skeleton_track",
        verify_fingerprint=verify_fingerprint,
    )
    return _skeleton_track_body_from_dict(data["track"])


def animated_crowd_to_payload(crowd: AnimatedCrowd) -> dict[str, Any]:
    return {
        "schema_version": MOTION_SCHEMA_VERSION,
        "artifact_type": "animated_crowd",
        "units": NAVSCENE_UNITS,
        "frame": NAVSCENE_FRAME,
        "episode_fingerprint": crowd.episode_fingerprint,
        "scene_fingerprint": crowd.scene_fingerprint,
        "trace_fingerprint": crowd.trace_fingerprint,
        "seed": int(crowd.seed),
        "output_fps": _norm_float(crowd.output_fps),
        "capabilities": _unfreeze_json_safe(crowd.capabilities.to_dict()),
        "tracks": {
            aid: _skeleton_track_body_to_dict(crowd.tracks[aid])
            for aid in sorted(crowd.tracks.keys())
        },
        "provenance": {
            aid: [window_provenance_to_dict(p) for p in crowd.provenance[aid]]
            for aid in sorted(crowd.provenance.keys())
        },
    }


def compute_animated_crowd_fingerprint(crowd: AnimatedCrowd) -> str:
    return compute_payload_fingerprint(animated_crowd_to_payload(crowd))


def save_animated_crowd(crowd: AnimatedCrowd, path: str | Path) -> Path:
    payload = animated_crowd_to_payload(crowd)
    payload["fingerprint"] = compute_payload_fingerprint(payload)
    return _write_json_payload(payload, path)


def load_animated_crowd(path: str | Path, *, verify_fingerprint: bool = True) -> AnimatedCrowd:
    data = _validate_envelope(
        _read_json_file(path, "AnimatedCrowd"),
        expected_artifact_type="animated_crowd",
        verify_fingerprint=verify_fingerprint,
    )
    tracks_raw = data.get("tracks")
    prov_raw = data.get("provenance", {})
    if not isinstance(tracks_raw, dict):
        raise ValueError("AnimatedCrowd JSON 'tracks' must be an object")
    if not isinstance(prov_raw, dict):
        raise ValueError("AnimatedCrowd JSON 'provenance' must be an object")
    tracks = {aid: _skeleton_track_body_from_dict(body) for aid, body in tracks_raw.items()}
    provenance = {
        aid: tuple(window_provenance_from_dict(item) for item in items)
        for aid, items in prov_raw.items()
    }
    computed_fp = compute_payload_fingerprint(data)
    return AnimatedCrowd(
        episode_fingerprint=str(data.get("episode_fingerprint", "")),
        scene_fingerprint=str(data.get("scene_fingerprint", "")),
        trace_fingerprint=str(data.get("trace_fingerprint", "")),
        seed=int(data["seed"]),
        output_fps=float(data["output_fps"]),
        capabilities=MotionBackendCapabilities.from_dict(data["capabilities"]),
        tracks=tracks,
        provenance=provenance,
        fingerprint=computed_fp,
    )
