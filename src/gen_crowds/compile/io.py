"""Canonical schema-v1 JSON persistence and SHA-256 verification for Stage 2 CrowdEpisode."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gen_crowds.motion.capabilities import MotionBackendCapabilities
from gen_crowds.motion.io import (
    _norm_ndarray,
    _unfreeze_json_safe,
    constraint_sample_from_dict,
    constraint_sample_to_dict,
    motion_act_from_dict,
    motion_act_to_dict,
    window_seam_from_dict,
    window_seam_to_dict,
)
from gen_crowds.scene.io import (
    NAVSCENE_FRAME,
    NAVSCENE_UNITS,
    _norm_float,
    compute_payload_fingerprint,
)

from .types import (
    CompiledAvatarTrack,
    CompilerConfig,
    CrowdEpisode,
    MotionWindow,
    Stage2Audit,
)

EPISODE_SCHEMA_VERSION = 1


def _norm_opt_inf_1d(arr: NDArray[np.float64]) -> list[float | None]:
    out: list[float | None] = []
    for v in arr.tolist():
        f = float(v)
        if math.isinf(f):
            out.append(None)
        else:
            out.append(_norm_float(f))
    return out


def _parse_opt_inf_1d(values: list[float | None]) -> NDArray[np.float64]:
    return np.asarray([math.inf if v is None else float(v) for v in values], dtype=np.float64)


def _window_to_dict(win: MotionWindow) -> dict[str, Any]:
    return {
        "window_index": int(win.window_index),
        "start_frame": int(win.start_frame),
        "end_frame": int(win.end_frame),
        "t_start_s": _norm_float(win.t_start_s),
        "t_end_s": _norm_float(win.t_end_s),
        "acts": [motion_act_to_dict(a) for a in win.acts],
        "constraints": [constraint_sample_to_dict(c) for c in win.constraints],
        "entry_seam": window_seam_to_dict(win.entry_seam) if win.entry_seam is not None else None,
        "exit_seam": window_seam_to_dict(win.exit_seam) if win.exit_seam is not None else None,
    }


def _window_from_dict(data: Mapping[str, Any]) -> MotionWindow:
    if not isinstance(data, Mapping):
        raise ValueError("MotionWindow entry must be an object")
    en = data.get("entry_seam")
    ex = data.get("exit_seam")
    return MotionWindow(
        window_index=int(data["window_index"]),
        start_frame=int(data["start_frame"]),
        end_frame=int(data["end_frame"]),
        t_start_s=float(data["t_start_s"]),
        t_end_s=float(data["t_end_s"]),
        acts=tuple(motion_act_from_dict(a) for a in data.get("acts", ())),
        constraints=tuple(constraint_sample_from_dict(c) for c in data.get("constraints", ())),
        entry_seam=window_seam_from_dict(en) if en is not None else None,
        exit_seam=window_seam_from_dict(ex) if ex is not None else None,
    )


def _avatar_to_dict(av: CompiledAvatarTrack) -> dict[str, Any]:
    return {
        "avatar_id": av.avatar_id,
        "positions_xyz": _norm_ndarray(av.positions_xyz),
        "velocities_xyz": _norm_ndarray(av.velocities_xyz),
        "headings_rad": _norm_ndarray(av.headings_rad),
        "speeds_mps": _norm_ndarray(av.speeds_mps),
        "surface_ids": list(av.surface_ids),
        "active_portal_ids": list(av.active_portal_ids),
        "wall_clearances_m": _norm_ndarray(av.wall_clearances_m),
        "nearest_neighbor_dists_m": _norm_opt_inf_1d(av.nearest_neighbor_dists_m),
        "tightness_tiers": list(av.tightness_tiers),
        "drift_budgets_m": _norm_ndarray(av.drift_budgets_m),
        "acts": [motion_act_to_dict(a) for a in av.acts],
        "constraints": [constraint_sample_to_dict(c) for c in av.constraints],
        "windows": [_window_to_dict(w) for w in av.windows],
        "body_radius_m": _norm_float(av.body_radius_m),
        "planning_radius_m": _norm_float(av.planning_radius_m),
        "height_m": _norm_float(av.height_m),
        "role": av.role,
    }


def _avatar_from_dict(data: Mapping[str, Any]) -> CompiledAvatarTrack:
    if not isinstance(data, Mapping):
        raise ValueError("CompiledAvatarTrack entry must be an object")
    return CompiledAvatarTrack(
        avatar_id=data["avatar_id"],
        positions_xyz=np.asarray(data["positions_xyz"], dtype=np.float64),
        velocities_xyz=np.asarray(data["velocities_xyz"], dtype=np.float64),
        headings_rad=np.asarray(data["headings_rad"], dtype=np.float64),
        speeds_mps=np.asarray(data["speeds_mps"], dtype=np.float64),
        surface_ids=tuple(str(s) for s in data["surface_ids"]),
        active_portal_ids=tuple(None if p is None else str(p) for p in data["active_portal_ids"]),
        wall_clearances_m=np.asarray(data["wall_clearances_m"], dtype=np.float64),
        nearest_neighbor_dists_m=_parse_opt_inf_1d(data["nearest_neighbor_dists_m"]),
        tightness_tiers=tuple(data["tightness_tiers"]),
        drift_budgets_m=np.asarray(data["drift_budgets_m"], dtype=np.float64),
        acts=tuple(motion_act_from_dict(a) for a in data.get("acts", ())),
        constraints=tuple(constraint_sample_from_dict(c) for c in data.get("constraints", ())),
        windows=tuple(_window_from_dict(w) for w in data.get("windows", ())),
        body_radius_m=float(data.get("body_radius_m", 0.28)),
        planning_radius_m=float(data.get("planning_radius_m", 0.35)),
        height_m=float(data.get("height_m", 1.75)),
        role=str(data.get("role", "visitor")),
    )


def _audit_to_dict(audit: Stage2Audit) -> dict[str, Any]:
    return {
        "raw_span_count": int(audit.raw_span_count),
        "compiled_act_count": int(audit.compiled_act_count),
        "window_count": int(audit.window_count),
        "stationary_seam_count": int(audit.stationary_seam_count),
        "overlap_seam_count": int(audit.overlap_seam_count),
        "raw_min_wall_clearance_m": _norm_float(audit.raw_min_wall_clearance_m),
        "compiled_min_wall_clearance_m": _norm_float(audit.compiled_min_wall_clearance_m),
        "raw_min_pairwise_distance_m": (
            _norm_float(audit.raw_min_pairwise_distance_m)
            if audit.raw_min_pairwise_distance_m is not None
            else None
        ),
        "compiled_min_pairwise_distance_m": (
            _norm_float(audit.compiled_min_pairwise_distance_m)
            if audit.compiled_min_pairwise_distance_m is not None
            else None
        ),
        "raw_peak_yaw_rate_rad_s": _norm_float(audit.raw_peak_yaw_rate_rad_s),
        "compiled_peak_yaw_rate_rad_s": _norm_float(audit.compiled_peak_yaw_rate_rad_s),
        "raw_peak_accel_mps2": _norm_float(audit.raw_peak_accel_mps2),
        "compiled_peak_accel_mps2": _norm_float(audit.compiled_peak_accel_mps2),
        "max_root_displacement_m": _norm_float(audit.max_root_displacement_m),
        "fairing_rollbacks": int(audit.fairing_rollbacks),
        "new_wall_breaches": int(audit.new_wall_breaches),
        "warnings": list(audit.warnings),
    }


def _audit_from_dict(data: Mapping[str, Any]) -> Stage2Audit:
    if not isinstance(data, Mapping):
        raise ValueError("Stage2Audit entry must be an object")
    raw_pair = data.get("raw_min_pairwise_distance_m")
    comp_pair = data.get("compiled_min_pairwise_distance_m")
    return Stage2Audit(
        raw_span_count=int(data["raw_span_count"]),
        compiled_act_count=int(data["compiled_act_count"]),
        window_count=int(data["window_count"]),
        stationary_seam_count=int(data["stationary_seam_count"]),
        overlap_seam_count=int(data["overlap_seam_count"]),
        raw_min_wall_clearance_m=float(data["raw_min_wall_clearance_m"]),
        compiled_min_wall_clearance_m=float(data["compiled_min_wall_clearance_m"]),
        raw_min_pairwise_distance_m=float(raw_pair) if raw_pair is not None else None,
        compiled_min_pairwise_distance_m=float(comp_pair) if comp_pair is not None else None,
        raw_peak_yaw_rate_rad_s=float(data["raw_peak_yaw_rate_rad_s"]),
        compiled_peak_yaw_rate_rad_s=float(data["compiled_peak_yaw_rate_rad_s"]),
        raw_peak_accel_mps2=float(data["raw_peak_accel_mps2"]),
        compiled_peak_accel_mps2=float(data["compiled_peak_accel_mps2"]),
        max_root_displacement_m=float(data["max_root_displacement_m"]),
        fairing_rollbacks=int(data["fairing_rollbacks"]),
        new_wall_breaches=int(data["new_wall_breaches"]),
        warnings=tuple(data.get("warnings", ())),
    )


def crowd_episode_to_payload(episode: CrowdEpisode) -> dict[str, Any]:
    """Convert a CrowdEpisode into its canonical schema-v1 JSON payload (without fingerprint)."""
    return {
        "schema_version": EPISODE_SCHEMA_VERSION,
        "artifact_type": "crowd_episode",
        "units": NAVSCENE_UNITS,
        "frame": NAVSCENE_FRAME,
        "scene_fingerprint": episode.scene_fingerprint,
        "trace_fingerprint": episode.trace_fingerprint,
        "seed": int(episode.seed),
        "dt_s": _norm_float(episode.dt_s),
        "timestamps_s": _norm_ndarray(episode.timestamps_s),
        "capabilities": _unfreeze_json_safe(episode.capabilities.to_dict()),
        "config": _unfreeze_json_safe(episode.config.to_dict()),
        "avatars": {
            aid: _avatar_to_dict(episode.avatars[aid]) for aid in sorted(episode.avatars.keys())
        },
        "audit": _audit_to_dict(episode.audit),
    }


def compute_crowd_episode_fingerprint(episode: CrowdEpisode) -> str:
    """Compute canonical SHA-256 fingerprint over a CrowdEpisode."""
    return compute_payload_fingerprint(crowd_episode_to_payload(episode))


def save_crowd_episode(episode: CrowdEpisode, path: str | Path) -> Path:
    """Write a canonical CrowdEpisode JSON v1 file with embedded SHA-256 fingerprint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = crowd_episode_to_payload(episode)
    payload["fingerprint"] = compute_payload_fingerprint(payload)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def load_crowd_episode(path: str | Path, *, verify_fingerprint: bool = True) -> CrowdEpisode:
    """Load and validate a canonical CrowdEpisode JSON v1 file."""
    in_path = Path(path)
    try:
        data = json.loads(in_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read CrowdEpisode JSON from {in_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("CrowdEpisode JSON root must be an object")
    version = data.get("schema_version")
    if isinstance(version, bool) or version != EPISODE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported CrowdEpisode schema_version {version!r}; expected {EPISODE_SCHEMA_VERSION}"
        )
    if data.get("artifact_type") != "crowd_episode":
        raise ValueError(
            f"Unexpected artifact_type {data.get('artifact_type')!r}; expected 'crowd_episode'"
        )
    if data.get("units") != NAVSCENE_UNITS:
        raise ValueError(f"Unsupported units {data.get('units')!r}; expected {NAVSCENE_UNITS!r}")
    if data.get("frame") != NAVSCENE_FRAME:
        raise ValueError(f"Unsupported frame {data.get('frame')!r}; expected {NAVSCENE_FRAME!r}")

    if verify_fingerprint:
        stored_fp = data.get("fingerprint")
        if not isinstance(stored_fp, str) or not stored_fp.startswith("sha256:"):
            raise ValueError("CrowdEpisode JSON is missing a valid 'fingerprint' string")
        computed_fp = compute_payload_fingerprint(data)
        if stored_fp != computed_fp:
            raise ValueError(
                f"CrowdEpisode fingerprint mismatch: file has {stored_fp}, computed {computed_fp} "
                "(pass verify_fingerprint=False to load hand-edited files)"
            )

    avatars_raw = data.get("avatars")
    if not isinstance(avatars_raw, dict):
        raise ValueError("CrowdEpisode JSON 'avatars' must be an object")
    avatars = {aid: _avatar_from_dict(body) for aid, body in avatars_raw.items()}
    computed_fp = compute_payload_fingerprint(data)
    return CrowdEpisode(
        scene_fingerprint=str(data.get("scene_fingerprint", "")),
        trace_fingerprint=str(data.get("trace_fingerprint", "")),
        seed=int(data["seed"]),
        dt_s=float(data["dt_s"]),
        timestamps_s=np.asarray(data["timestamps_s"], dtype=np.float64),
        capabilities=MotionBackendCapabilities.from_dict(data["capabilities"]),
        config=CompilerConfig.from_dict(data["config"]),
        avatars=avatars,
        audit=_audit_from_dict(data["audit"]),
        fingerprint=computed_fp,
    )
