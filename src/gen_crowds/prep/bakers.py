"""Offline scene-preparation bakers converting external meshes and 2D polygons to canonical NavScene geometry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from gen_crowds import _core
from gen_crowds.scene import Bottleneck, ConvexNavSurface, ConvexPolygon, NavScene

from .models import PrepConfig, PreparedNavSurface, PreparedSurfaceBatch, PrepReport


def _to_core_config(config: PrepConfig | None) -> _core.PrepConfig:
    cfg = config if config is not None else PrepConfig()
    core_cfg = _core.PrepConfig()
    core_cfg.weld_eps_m = float(cfg.weld_eps_m)
    core_cfg.min_triangle_area_m2 = float(cfg.min_triangle_area_m2)
    core_cfg.max_slope_deg = float(cfg.max_slope_deg)
    core_cfg.max_merge_angle_deg = float(cfg.max_merge_angle_deg)
    core_cfg.max_polygon_vertices = int(cfg.max_polygon_vertices)
    core_cfg.fix_t_junctions = bool(cfg.fix_t_junctions)
    core_cfg.t_junction_eps_m = float(cfg.t_junction_eps_m)
    core_cfg.ring_simplify_eps_m = float(cfg.ring_simplify_eps_m)
    core_cfg.default_area_tag = str(cfg.default_area_tag)
    core_cfg.default_traversal_cost = float(cfg.default_traversal_cost)
    return core_cfg


def _from_core_report(raw: _core.PrepReport) -> PrepReport:
    return PrepReport(
        input_triangles=int(raw.input_triangles),
        input_rings=int(raw.input_rings),
        welded_vertices=int(raw.welded_vertices),
        dropped_degenerate_triangles=int(raw.dropped_degenerate_triangles),
        dropped_slope_triangles=int(raw.dropped_slope_triangles),
        duplicate_triangles_dropped=int(raw.duplicate_triangles_dropped),
        t_junction_splits=int(raw.t_junction_splits),
        non_manifold_faces_dropped=int(raw.non_manifold_faces_dropped),
        output_surfaces=int(raw.output_surfaces),
        output_polygons=int(raw.output_polygons),
        boundary_edges=int(raw.boundary_edges),
        warnings=tuple(str(w) for w in raw.warnings),
    )


def _from_core_bottleneck(raw: _core.BottleneckData) -> Bottleneck:
    cs0, cs1 = raw.cross_section
    cross = (
        (float(cs0[0]), float(cs0[1]), float(cs0[2])),
        (float(cs1[0]), float(cs1[1]), float(cs1[2])),
    )
    staging = None
    if raw.staging_points is not None:
        s0, s1 = raw.staging_points
        staging = (
            (float(s0[0]), float(s0[1]), float(s0[2])),
            (float(s1[0]), float(s1[1]), float(s1[2])),
        )
    return Bottleneck(
        bottleneck_id=str(raw.id),
        surface_id=str(raw.surface_id),
        cross_section_xyz=cross,
        width_m=float(raw.width_m),
        kind=str(raw.kind),
        lane_capacity=int(raw.lane_capacity),
        staging_points_xyz=staging,
        allowed=bool(raw.allowed),
        allowed_roles=tuple(str(r) for r in raw.allowed_roles),
    )


def _wrap_batch(
    raw_batch: _core.PreparedSurfaceBatchData,
    *,
    tags: Mapping[str, str] | None = None,
    detect_bottlenecks_max_width_m: float | None = None,
    detect_bottlenecks_min_width_m: float = 0.0,
    bottleneck_planning_radius_m: float = 0.35,
    bottleneck_staging_offset_m: float = 0.85,
) -> PreparedSurfaceBatch:
    frozen_tags = MappingProxyType({str(k): str(v) for k, v in (tags or {}).items()})
    prepared_list: list[PreparedNavSurface] = []
    for raw_surf in raw_batch.surfaces:
        verts = np.ascontiguousarray(raw_surf.vertices, dtype=np.float64)
        verts.setflags(write=False)
        polys = tuple(
            ConvexPolygon(
                vertex_indices=tuple(int(i) for i in ring),
                area_tag=str(tag),
                traversal_cost=float(cost),
            )
            for ring, tag, cost in zip(
                raw_surf.polygon_indices, raw_surf.area_tags, raw_surf.traversal_costs, strict=True
            )
        )
        surface = ConvexNavSurface(
            surface_id=str(raw_surf.surface_id),
            vertices_xyz=verts,
            polygons=polys,
            tags=frozen_tags,
        )
        prepared_list.append(
            PreparedNavSurface(
                surface=surface,
                boundary_edge_count=int(raw_surf.boundary_edge_count),
            )
        )

    detected_bns: list[Bottleneck] = []
    if detect_bottlenecks_max_width_m is not None:
        for prepared in prepared_list:
            prefix = (
                f"{prepared.surface_id}_bottleneck" if len(prepared_list) > 1 else "bottleneck"
            )
            detected_bns.extend(
                detect_bottlenecks(
                    prepared,
                    max_width_m=detect_bottlenecks_max_width_m,
                    min_width_m=detect_bottlenecks_min_width_m,
                    planning_radius_m=bottleneck_planning_radius_m,
                    staging_offset_m=bottleneck_staging_offset_m,
                    id_prefix=prefix,
                )
            )

    return PreparedSurfaceBatch(
        surfaces=tuple(prepared_list),
        report=_from_core_report(raw_batch.report),
        bottlenecks=tuple(detected_bns),
    )


def bake_from_triangles(
    surface_id: str,
    vertices_xyz: ArrayLike,
    triangles: ArrayLike,
    *,
    config: PrepConfig | None = None,
    tags: Mapping[str, str] | None = None,
    detect_bottlenecks_max_width_m: float | None = None,
    detect_bottlenecks_min_width_m: float = 0.0,
    bottleneck_planning_radius_m: float = 0.35,
    bottleneck_staging_offset_m: float = 0.85,
) -> PreparedSurfaceBatch:
    """Bake a raw 3D walkable triangle mesh into canonical 2.5D ConvexNavSurface output(s)."""
    verts = np.ascontiguousarray(vertices_xyz, dtype=np.float64)
    tris = np.ascontiguousarray(triangles, dtype=np.int32)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices_xyz must have shape (V, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"triangles must have shape (T, 3), got {tris.shape}")

    raw_batch = _core.bake_from_triangles(
        str(surface_id).strip(), verts, tris, _to_core_config(config)
    )
    return _wrap_batch(
        raw_batch,
        tags=tags,
        detect_bottlenecks_max_width_m=detect_bottlenecks_max_width_m,
        detect_bottlenecks_min_width_m=detect_bottlenecks_min_width_m,
        bottleneck_planning_radius_m=bottleneck_planning_radius_m,
        bottleneck_staging_offset_m=bottleneck_staging_offset_m,
    )


def bake_from_polygons(
    surface_id: str,
    exterior_xy: Sequence[Sequence[float]],
    holes_xy: Sequence[Sequence[Sequence[float]]] = (),
    *,
    elevation_z: float = 0.0,
    config: PrepConfig | None = None,
    tags: Mapping[str, str] | None = None,
    detect_bottlenecks_max_width_m: float | None = None,
    detect_bottlenecks_min_width_m: float = 0.0,
    bottleneck_planning_radius_m: float = 0.35,
    bottleneck_staging_offset_m: float = 0.85,
) -> PreparedSurfaceBatch:
    """Bake a 2D exterior polygon ring with optional interior holes into a canonical ConvexNavSurface."""
    ext = [(float(p[0]), float(p[1])) for p in exterior_xy]
    holes = [[(float(p[0]), float(p[1])) for p in ring] for ring in holes_xy]
    raw_batch = _core.bake_from_polygons(
        str(surface_id).strip(), ext, holes, float(elevation_z), _to_core_config(config)
    )
    return _wrap_batch(
        raw_batch,
        tags=tags,
        detect_bottlenecks_max_width_m=detect_bottlenecks_max_width_m,
        detect_bottlenecks_min_width_m=detect_bottlenecks_min_width_m,
        bottleneck_planning_radius_m=bottleneck_planning_radius_m,
        bottleneck_staging_offset_m=bottleneck_staging_offset_m,
    )


def detect_bottlenecks(
    target: NavScene | PreparedNavSurface | ConvexNavSurface,
    *,
    surface_id: str | None = None,
    max_width_m: float = 1.60,
    min_width_m: float = 0.0,
    planning_radius_m: float = 0.35,
    staging_offset_m: float = 0.85,
    id_prefix: str = "bottleneck",
) -> tuple[Bottleneck, ...]:
    """Detect narrow same-surface walkable constrictions and return candidate Bottleneck definitions."""
    if isinstance(target, NavScene):
        if surface_id is None:
            if len(target.surface_ids) != 1:
                raise ValueError(
                    "surface_id is required when calling detect_bottlenecks on a multi-surface NavScene"
                )
            sid = target.surface_ids[0]
        else:
            sid = surface_id
        raw = _core.detect_bottlenecks(
            target.nav_world,
            sid,
            float(max_width_m),
            float(planning_radius_m),
            float(staging_offset_m),
            str(id_prefix),
            float(min_width_m),
        )
        return tuple(_from_core_bottleneck(b) for b in raw)

    surf = target.surface if isinstance(target, PreparedNavSurface) else target
    if not isinstance(surf, ConvexNavSurface):
        raise TypeError("target must be a NavScene, PreparedNavSurface, or ConvexNavSurface")
    sid = surf.surface_id if surface_id is None else surface_id
    if sid != surf.surface_id:
        raise ValueError(f"surface_id {sid!r} does not match surface {surf.surface_id!r}")

    tmp_world = _core.NavWorld()
    tmp_world.add_convex_surface(
        surf.surface_id,
        surf.vertices_xyz,
        [list(p.vertex_indices) for p in surf.polygons],
        [p.area_tag for p in surf.polygons],
        [p.traversal_cost for p in surf.polygons],
    )
    raw = _core.detect_bottlenecks(
        tmp_world,
        surf.surface_id,
        float(max_width_m),
        float(planning_radius_m),
        float(staging_offset_m),
        str(id_prefix),
        float(min_width_m),
    )
    return tuple(_from_core_bottleneck(b) for b in raw)
