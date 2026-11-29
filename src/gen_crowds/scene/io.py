"""Canonical versioned JSON serialization and SHA-256 fingerprinting for NavScene (ADR-0003)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .builder import NavSceneBuilder
from .models import ConvexPolygon, NavScene

NAVSCENE_SCHEMA_VERSION = 1
NAVSCENE_UNITS = "meters"
NAVSCENE_FRAME = "right-handed-z-up"


def _norm_float(value: float) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float cannot be serialized: {value!r}")
    rounded = round(f, 9)
    return 0.0 if rounded == 0.0 else rounded


def _norm_vec2(v: Sequence[float]) -> list[float]:
    return [_norm_float(v[0]), _norm_float(v[1])]


def _norm_vec3(v: Sequence[float]) -> list[float]:
    return [_norm_float(v[0]), _norm_float(v[1]), _norm_float(v[2])]


def _norm_pair_vec3(
    pair: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
) -> list[list[float]] | None:
    if pair is None:
        return None
    return [_norm_vec3(pair[0]), _norm_vec3(pair[1])]


def _normalize_payload_for_hash(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, int) or isinstance(obj, str):
        return obj
    if isinstance(obj, float):
        return _norm_float(obj)
    if isinstance(obj, Mapping):
        return {str(k): _normalize_payload_for_hash(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_normalize_payload_for_hash(v) for v in obj]
    raise TypeError(f"Unsupported type in NavScene payload: {type(obj).__name__}")


def navscene_to_payload(scene: NavScene) -> dict[str, Any]:
    """Convert a NavScene into its canonical schema-v1 payload (without fingerprint)."""
    surfaces_payload: list[dict[str, Any]] = []
    for sid in sorted(scene.surfaces.keys()):
        surf = scene.surfaces[sid]
        surfaces_payload.append(
            {
                "surface_id": sid,
                "vertices_xyz": [_norm_vec3(row) for row in surf.vertices_xyz.tolist()],
                "polygons": [
                    {
                        "vertex_indices": [int(i) for i in poly.vertex_indices],
                        "area_tag": poly.area_tag,
                        "traversal_cost": _norm_float(poly.traversal_cost),
                    }
                    for poly in surf.polygons
                ],
                "tags": {str(k): str(v) for k, v in sorted(surf.tags.items())},
            }
        )

    portals_payload: list[dict[str, Any]] = []
    for pid in sorted(scene.portals.keys()):
        p = scene.portals[pid]
        portals_payload.append(
            {
                "portal_id": pid,
                "kind": p.kind,
                "geometry_mode": p.geometry_mode,
                "from_surface_id": p.from_surface_id,
                "to_surface_id": p.to_surface_id,
                "from_point_xyz": _norm_vec3(p.from_point_xyz),
                "to_point_xyz": _norm_vec3(p.to_point_xyz),
                "width_m": _norm_float(p.width_m),
                "bidirectional": bool(p.bidirectional),
                "allowed": bool(p.allowed),
                "allowed_roles": list(p.allowed_roles),
                "lane_capacity": int(p.lane_capacity),
                "staging_points_xyz": _norm_pair_vec3(p.staging_points_xyz),
            }
        )

    bottlenecks_payload: list[dict[str, Any]] = []
    for bid in sorted(scene.bottlenecks.keys()):
        b = scene.bottlenecks[bid]
        bottlenecks_payload.append(
            {
                "bottleneck_id": bid,
                "surface_id": b.surface_id,
                "kind": b.kind,
                "cross_section_xyz": _norm_pair_vec3(b.cross_section_xyz),
                "width_m": _norm_float(b.width_m),
                "lane_capacity": int(b.lane_capacity),
                "staging_points_xyz": _norm_pair_vec3(b.staging_points_xyz),
                "allowed": bool(b.allowed),
                "allowed_roles": list(b.allowed_roles),
            }
        )

    places_payload: list[dict[str, Any]] = []
    for pid in sorted(scene.places.keys()):
        pl = scene.places[pid]
        places_payload.append(
            {
                "place_id": pid,
                "surface_id": pl.surface_id,
                "position_xyz": _norm_vec3(pl.position_xyz),
                "radius_m": _norm_float(pl.radius_m),
                "capacity": int(pl.capacity),
                "gaze_target_xyz": (
                    _norm_vec3(pl.gaze_target_xyz) if pl.gaze_target_xyz is not None else None
                ),
                "queue_anchor_xyz": (
                    _norm_vec3(pl.queue_anchor_xyz) if pl.queue_anchor_xyz is not None else None
                ),
                "queue_direction_xy": (
                    _norm_vec2(pl.queue_direction_xy)
                    if pl.queue_direction_xy is not None
                    else None
                ),
                "dwell_range_s": (
                    [_norm_float(pl.dwell_range_s[0]), _norm_float(pl.dwell_range_s[1])]
                    if pl.dwell_range_s is not None
                    else None
                ),
                "action_tags": list(pl.action_tags),
                "tags": {str(k): str(v) for k, v in sorted(pl.tags.items())},
            }
        )

    return {
        "schema_version": NAVSCENE_SCHEMA_VERSION,
        "units": NAVSCENE_UNITS,
        "frame": NAVSCENE_FRAME,
        "surfaces": surfaces_payload,
        "portals": portals_payload,
        "bottlenecks": bottlenecks_payload,
        "places": places_payload,
    }


def compute_payload_fingerprint(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 fingerprint over a schema-v1 payload (excluding 'fingerprint')."""
    filtered = {k: v for k, v in payload.items() if k != "fingerprint"}
    normalized = _normalize_payload_for_hash(filtered)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def compute_navscene_fingerprint(scene: NavScene) -> str:
    """Compute the deterministic cross-platform SHA-256 fingerprint of a NavScene."""
    return compute_payload_fingerprint(navscene_to_payload(scene))


def save_navscene(scene: NavScene, path: str | Path) -> Path:
    """Write a canonical NavScene JSON v1 file with embedded SHA-256 fingerprint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = navscene_to_payload(scene)
    payload["fingerprint"] = compute_payload_fingerprint(payload)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def load_navscene(path: str | Path, *, verify_fingerprint: bool = True) -> NavScene:
    """Load, validate, and recompile a canonical NavScene JSON v1 file."""
    in_path = Path(path)
    try:
        raw_text = in_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read NavScene JSON from {in_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("NavScene JSON root must be an object")

    version = data.get("schema_version")
    if isinstance(version, bool) or version != NAVSCENE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported NavScene schema_version {version!r}; expected {NAVSCENE_SCHEMA_VERSION}"
        )
    if data.get("units") != NAVSCENE_UNITS:
        raise ValueError(f"Unsupported NavScene units {data.get('units')!r}; expected {NAVSCENE_UNITS!r}")
    if data.get("frame") != NAVSCENE_FRAME:
        raise ValueError(f"Unsupported NavScene frame {data.get('frame')!r}; expected {NAVSCENE_FRAME!r}")

    if verify_fingerprint:
        stored_fp = data.get("fingerprint")
        if not isinstance(stored_fp, str) or not stored_fp.startswith("sha256:"):
            raise ValueError("NavScene JSON is missing a valid 'fingerprint' string")
        computed_fp = compute_payload_fingerprint(data)
        if stored_fp != computed_fp:
            raise ValueError(
                f"NavScene fingerprint mismatch: file has {stored_fp}, computed {computed_fp} "
                "(pass verify_fingerprint=False to load hand-edited files)"
            )

    surfaces_raw = data.get("surfaces")
    portals_raw = data.get("portals", [])
    bottlenecks_raw = data.get("bottlenecks", [])
    places_raw = data.get("places", [])

    if not isinstance(surfaces_raw, list) or not surfaces_raw:
        raise ValueError("NavScene JSON 'surfaces' must be a non-empty list")
    if not isinstance(portals_raw, list):
        raise ValueError("NavScene JSON 'portals' must be a list")
    if not isinstance(bottlenecks_raw, list):
        raise ValueError("NavScene JSON 'bottlenecks' must be a list")
    if not isinstance(places_raw, list):
        raise ValueError("NavScene JSON 'places' must be a list")

    builder = NavSceneBuilder()
    for s_entry in surfaces_raw:
        if not isinstance(s_entry, dict):
            raise ValueError("Each surface entry must be an object")
        verts_raw = s_entry.get("vertices_xyz")
        polys_raw = s_entry.get("polygons")
        if not isinstance(verts_raw, list) or not isinstance(polys_raw, list):
            raise ValueError("Surface entry requires list fields 'vertices_xyz' and 'polygons'")
        polys = []
        for p_entry in polys_raw:
            if not isinstance(p_entry, dict) or not isinstance(p_entry.get("vertex_indices"), list):
                raise ValueError("Each polygon entry requires 'vertex_indices'")
            polys.append(
                ConvexPolygon(
                    vertex_indices=tuple(int(i) for i in p_entry["vertex_indices"]),
                    area_tag=str(p_entry.get("area_tag", "walkable")),
                    traversal_cost=float(p_entry.get("traversal_cost", 1.0)),
                )
            )
        tags = s_entry.get("tags", {})
        if not isinstance(tags, dict):
            raise ValueError("Surface 'tags' must be an object")
        builder.add_convex_surface(
            s_entry["surface_id"],
            np.asarray(verts_raw, dtype=np.float64),
            polys,
            tags=tags,
        )

    for p_entry in portals_raw:
        if not isinstance(p_entry, dict):
            raise ValueError("Each portal entry must be an object")
        builder.add_portal(
            p_entry["portal_id"],
            from_surface=p_entry["from_surface_id"],
            to_surface=p_entry["to_surface_id"],
            from_point_xyz=p_entry["from_point_xyz"],
            to_point_xyz=p_entry["to_point_xyz"],
            kind=str(p_entry.get("kind", "flat-link")),
            width_m=float(p_entry.get("width_m", 1.0)),
            bidirectional=bool(p_entry.get("bidirectional", True)),
            allowed=bool(p_entry.get("allowed", True)),
            allowed_roles=p_entry.get("allowed_roles", ()),
            geometry_mode=p_entry.get("geometry_mode", "off_mesh_link"),
            lane_capacity=int(p_entry.get("lane_capacity", 1)),
            staging_points_xyz=p_entry.get("staging_points_xyz"),
        )

    for b_entry in bottlenecks_raw:
        if not isinstance(b_entry, dict):
            raise ValueError("Each bottleneck entry must be an object")
        builder.add_bottleneck(
            b_entry["bottleneck_id"],
            surface_id=b_entry["surface_id"],
            cross_section_xyz=b_entry["cross_section_xyz"],
            width_m=b_entry.get("width_m"),
            kind=str(b_entry.get("kind", "doorway")),
            lane_capacity=int(b_entry.get("lane_capacity", 1)),
            staging_points_xyz=b_entry.get("staging_points_xyz"),
            allowed=bool(b_entry.get("allowed", True)),
            allowed_roles=b_entry.get("allowed_roles", ()),
        )

    for pl_entry in places_raw:
        if not isinstance(pl_entry, dict):
            raise ValueError("Each place entry must be an object")
        tags = pl_entry.get("tags", {})
        if not isinstance(tags, dict):
            raise ValueError("Place 'tags' must be an object")
        builder.add_place(
            pl_entry["place_id"],
            pl_entry["position_xyz"],
            radius_m=float(pl_entry.get("radius_m", 0.5)),
            surface_id=pl_entry.get("surface_id") or None,
            capacity=int(pl_entry.get("capacity", 1)),
            gaze_target_xyz=pl_entry.get("gaze_target_xyz"),
            queue_anchor_xyz=pl_entry.get("queue_anchor_xyz"),
            queue_direction_xy=pl_entry.get("queue_direction_xy"),
            dwell_range_s=pl_entry.get("dwell_range_s"),
            action_tags=pl_entry.get("action_tags", ()),
            tags=tags,
        )

    return builder.build()
