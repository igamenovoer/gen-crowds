"""Fluent builder for compiling and validating canonical 3D NavScene instances."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from gen_crowds import _core

from .models import (
    Bottleneck,
    ConvexNavSurface,
    ConvexPolygon,
    NavScene,
    Place,
    Portal,
    PortalGeometryMode,
)


def _validate_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _validate_vec3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{label} must contain 3 coordinates")
    out = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(c) for c in out):
        raise ValueError(f"{label} must contain only finite values")
    return out


def _validate_unit_vec2(value: Sequence[float], label: str) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{label} must contain 2 coordinates")
    x, y = float(value[0]), float(value[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{label} must contain only finite values")
    length = math.hypot(x, y)
    if length <= 1e-12:
        raise ValueError(f"{label} must be a non-zero 2D vector")
    return (x / length, y / length)


def _validate_pair_vec3(
    value: Sequence[Sequence[float]], label: str
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if len(value) != 2:
        raise ValueError(f"{label} must contain exactly 2 3D points")
    return (_validate_vec3(value[0], f"{label}[0]"), _validate_vec3(value[1], f"{label}[1]"))


def _validate_lane_capacity(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be an integer >= 0")
    return value


def _portal_mode_to_core(mode: PortalGeometryMode) -> _core.PortalGeometryMode:
    if mode == "off_mesh_link":
        return _core.PortalGeometryMode.OFF_MESH_LINK
    if mode == "on_mesh_seam":
        return _core.PortalGeometryMode.ON_MESH_SEAM
    raise ValueError(
        f"geometry_mode must be 'off_mesh_link' or 'on_mesh_seam', got {mode!r}"
    )


class NavSceneBuilder:
    """Construct and validate a canonical multi-surface 3D NavScene."""

    def __init__(self) -> None:
        self._surfaces: dict[str, ConvexNavSurface] = {}
        self._portals: dict[str, Portal] = {}
        self._bottlenecks: dict[str, Bottleneck] = {}
        self._places: dict[
            str,
            tuple[
                str,
                tuple[float, float, float],
                float,
                str | None,
                int,
                tuple[float, float, float] | None,
                tuple[float, float, float] | None,
                tuple[float, float] | None,
                tuple[float, float] | None,
                tuple[str, ...],
                Mapping[str, str],
            ],
        ] = {}

    def add_convex_surface(
        self,
        surface_id: str,
        vertices_xyz: ArrayLike,
        polygons: Sequence[ConvexPolygon | Sequence[int]],
        *,
        area_tags: Sequence[str] | None = None,
        traversal_costs: Sequence[float] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> NavSceneBuilder:
        sid = _validate_id(surface_id, "surface_id")
        if sid in self._surfaces:
            raise ValueError(f"Duplicate surface id: {sid!r}")

        verts = np.ascontiguousarray(vertices_xyz, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
            raise ValueError(
                f"Surface {sid!r} vertices_xyz must have shape (V>=3, 3), got {verts.shape}"
            )
        if not np.isfinite(verts).all():
            raise ValueError(f"Surface {sid!r} contains non-finite vertex coordinates")

        if not polygons:
            raise ValueError(f"Surface {sid!r} must contain at least 1 convex polygon")

        if area_tags is not None and len(area_tags) != len(polygons):
            raise ValueError(f"Surface {sid!r} area_tags length must match polygons length")
        if traversal_costs is not None and len(traversal_costs) != len(polygons):
            raise ValueError(f"Surface {sid!r} traversal_costs length must match polygons length")

        num_verts = int(verts.shape[0])
        normalized_polys: list[ConvexPolygon] = []
        for idx, poly in enumerate(polygons):
            if isinstance(poly, ConvexPolygon):
                raw_indices = poly.vertex_indices
                tag = area_tags[idx] if area_tags is not None else poly.area_tag
                cost = traversal_costs[idx] if traversal_costs is not None else poly.traversal_cost
            else:
                raw_indices = tuple(int(v) for v in poly)
                tag = area_tags[idx] if area_tags is not None else "walkable"
                cost = traversal_costs[idx] if traversal_costs is not None else 1.0

            if len(raw_indices) < 3:
                raise ValueError(f"Surface {sid!r} polygon {idx} must have >= 3 vertices")
            indices = tuple(int(v) for v in raw_indices)
            if any(v < 0 or v >= num_verts for v in indices):
                raise ValueError(f"Surface {sid!r} polygon {idx} contains out-of-range vertex index")
            cost_f = float(cost)
            if not math.isfinite(cost_f) or cost_f <= 0.0:
                raise ValueError(f"Surface {sid!r} polygon {idx} traversal_cost must be positive")
            tag_s = _validate_id(str(tag), f"polygon[{idx}].area_tag")
            normalized_polys.append(
                ConvexPolygon(vertex_indices=indices, area_tag=tag_s, traversal_cost=cost_f)
            )

        verts.setflags(write=False)
        frozen_tags = MappingProxyType({str(k): str(v) for k, v in (tags or {}).items()})
        self._surfaces[sid] = ConvexNavSurface(
            surface_id=sid,
            vertices_xyz=verts,
            polygons=tuple(normalized_polys),
            tags=frozen_tags,
        )
        return self

    def add_surface(
        self,
        surface_id: str,
        vertices_xyz: ArrayLike,
        triangles: ArrayLike,
        *,
        area_tag: str = "walkable",
        traversal_cost: float = 1.0,
        tags: Mapping[str, str] | None = None,
    ) -> NavSceneBuilder:
        """Register a clean manifold non-overlapping triangle mesh as a ConvexNavSurface."""
        sid = _validate_id(surface_id, "surface_id")
        tris = np.ascontiguousarray(triangles, dtype=np.int32)
        if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
            raise ValueError(
                f"Surface {sid!r} triangles must have shape (T>=1, 3), got {tris.shape}"
            )
        polys = [
            ConvexPolygon(
                vertex_indices=(int(row[0]), int(row[1]), int(row[2])),
                area_tag=area_tag,
                traversal_cost=traversal_cost,
            )
            for row in tris
        ]
        return self.add_convex_surface(sid, vertices_xyz, polys, tags=tags)

    def add_box_surface(
        self,
        surface_id: str,
        x_min: float,
        y_min: float,
        x_max: float,
        y_max: float,
        *,
        z: float = 0.0,
        area_tag: str = "walkable",
        traversal_cost: float = 1.0,
        tags: Mapping[str, str] | None = None,
    ) -> NavSceneBuilder:
        coords = (float(x_min), float(y_min), float(x_max), float(y_max), float(z))
        if not all(math.isfinite(v) for v in coords):
            raise ValueError("Box surface bounds and elevation must be finite")
        if x_max <= x_min or y_max <= y_min:
            raise ValueError("Box surface requires x_max > x_min and y_max > y_min")
        verts = np.array(
            [
                [x_min, y_min, z],
                [x_max, y_min, z],
                [x_max, y_max, z],
                [x_min, y_max, z],
            ],
            dtype=np.float64,
        )
        return self.add_convex_surface(
            surface_id,
            verts,
            [ConvexPolygon((0, 1, 2, 3), area_tag=area_tag, traversal_cost=traversal_cost)],
            tags=tags,
        )

    def add_portal(
        self,
        portal_id: str,
        *,
        from_surface: str,
        to_surface: str,
        from_point_xyz: Sequence[float],
        to_point_xyz: Sequence[float],
        kind: str = "flat-link",
        width_m: float = 1.0,
        bidirectional: bool = True,
        allowed: bool = True,
        allowed_roles: Sequence[str] = (),
        geometry_mode: PortalGeometryMode = "off_mesh_link",
        lane_capacity: int = 1,
        staging_points_xyz: Sequence[Sequence[float]] | None = None,
    ) -> NavSceneBuilder:
        pid = _validate_id(portal_id, "portal_id")
        if pid in self._portals:
            raise ValueError(f"Duplicate portal id: {pid!r}")
        from_s = _validate_id(from_surface, "from_surface")
        to_s = _validate_id(to_surface, "to_surface")
        if from_s == to_s:
            raise ValueError(
                f"Portal {pid!r} cannot connect identical surfaces ({from_s!r}); "
                "use add_bottleneck() for same-surface constrictions"
            )
        _portal_mode_to_core(geometry_mode)
        width = float(width_m)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError(f"Portal {pid!r} width_m must be positive and finite")
        p_from = _validate_vec3(from_point_xyz, "from_point_xyz")
        p_to = _validate_vec3(to_point_xyz, "to_point_xyz")
        roles = tuple(_validate_id(r, "allowed_role") for r in allowed_roles)
        cap = _validate_lane_capacity(lane_capacity, f"Portal {pid!r} lane_capacity")
        staging = (
            _validate_pair_vec3(staging_points_xyz, f"Portal {pid!r} staging_points_xyz")
            if staging_points_xyz is not None
            else None
        )
        self._portals[pid] = Portal(
            portal_id=pid,
            kind=_validate_id(kind, "kind"),
            from_surface_id=from_s,
            to_surface_id=to_s,
            from_point_xyz=p_from,
            to_point_xyz=p_to,
            width_m=width,
            bidirectional=bool(bidirectional),
            allowed=bool(allowed),
            allowed_roles=roles,
            geometry_mode=geometry_mode,
            lane_capacity=cap,
            staging_points_xyz=staging,
        )
        return self

    def add_bottleneck(
        self,
        bottleneck_id: str,
        *,
        surface_id: str,
        cross_section_xyz: Sequence[Sequence[float]],
        width_m: float | None = None,
        kind: str = "doorway",
        lane_capacity: int = 1,
        staging_points_xyz: Sequence[Sequence[float]] | None = None,
        allowed: bool = True,
        allowed_roles: Sequence[str] = (),
    ) -> NavSceneBuilder:
        bid = _validate_id(bottleneck_id, "bottleneck_id")
        if bid in self._bottlenecks:
            raise ValueError(f"Duplicate bottleneck id: {bid!r}")
        sid = _validate_id(surface_id, "surface_id")
        cross = _validate_pair_vec3(cross_section_xyz, f"Bottleneck {bid!r} cross_section_xyz")
        measured_w = math.hypot(cross[1][0] - cross[0][0], cross[1][1] - cross[0][1])
        if measured_w <= 1e-9:
            raise ValueError(f"Bottleneck {bid!r} cross_section_xyz endpoints must be distinct in XY")
        width = measured_w if width_m is None else float(width_m)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError(f"Bottleneck {bid!r} width_m must be positive and finite")
        cap = _validate_lane_capacity(lane_capacity, f"Bottleneck {bid!r} lane_capacity")
        staging = (
            _validate_pair_vec3(staging_points_xyz, f"Bottleneck {bid!r} staging_points_xyz")
            if staging_points_xyz is not None
            else None
        )
        roles = tuple(_validate_id(r, "allowed_role") for r in allowed_roles)
        self._bottlenecks[bid] = Bottleneck(
            bottleneck_id=bid,
            surface_id=sid,
            cross_section_xyz=cross,
            width_m=width,
            kind=_validate_id(kind, "kind"),
            lane_capacity=cap,
            staging_points_xyz=staging,
            allowed=bool(allowed),
            allowed_roles=roles,
        )
        return self

    def add_place(
        self,
        place_id: str,
        position_xyz: Sequence[float],
        *,
        radius_m: float = 0.5,
        surface_id: str | None = None,
        capacity: int = 1,
        gaze_target_xyz: Sequence[float] | None = None,
        queue_anchor_xyz: Sequence[float] | None = None,
        queue_direction_xy: Sequence[float] | None = None,
        dwell_range_s: Sequence[float] | None = None,
        action_tags: Sequence[str] = (),
        tags: Mapping[str, str] | None = None,
    ) -> NavSceneBuilder:
        pid = _validate_id(place_id, "place_id")
        if pid in self._places:
            raise ValueError(f"Duplicate place id: {pid!r}")
        pos = _validate_vec3(position_xyz, "position_xyz")
        rad = float(radius_m)
        if not math.isfinite(rad) or rad <= 0.0:
            raise ValueError(f"Place {pid!r} radius_m must be positive and finite")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"Place {pid!r} capacity must be an integer >= 1")
        gaze = (
            _validate_vec3(gaze_target_xyz, "gaze_target_xyz")
            if gaze_target_xyz is not None
            else None
        )
        q_anchor = (
            _validate_vec3(queue_anchor_xyz, "queue_anchor_xyz")
            if queue_anchor_xyz is not None
            else None
        )
        q_dir = (
            _validate_unit_vec2(queue_direction_xy, "queue_direction_xy")
            if queue_direction_xy is not None
            else None
        )
        dwell: tuple[float, float] | None = None
        if dwell_range_s is not None:
            if len(dwell_range_s) != 2:
                raise ValueError(f"Place {pid!r} dwell_range_s must have length 2")
            d_min, d_max = float(dwell_range_s[0]), float(dwell_range_s[1])
            if not (math.isfinite(d_min) and math.isfinite(d_max)) or d_min < 0.0 or d_max < d_min:
                raise ValueError(
                    f"Place {pid!r} dwell_range_s must satisfy 0 <= min <= max with finite values"
                )
            dwell = (d_min, d_max)
        a_tags = tuple(_validate_id(t, "action_tag") for t in action_tags)
        sid = _validate_id(surface_id, "surface_id") if surface_id is not None else None
        frozen_tags = MappingProxyType({str(k): str(v) for k, v in (tags or {}).items()})
        self._places[pid] = (
            pid,
            pos,
            rad,
            sid,
            capacity,
            gaze,
            q_anchor,
            q_dir,
            dwell,
            a_tags,
            frozen_tags,
        )
        return self

    def build(self) -> NavScene:
        if not self._surfaces:
            raise ValueError("NavSceneBuilder requires at least one walkable ConvexNavSurface")

        nav_world = _core.NavWorld()
        canonical_surfaces: dict[str, ConvexNavSurface] = {}
        for sid, surface in self._surfaces.items():
            poly_indices = [list(p.vertex_indices) for p in surface.polygons]
            area_tags = [p.area_tag for p in surface.polygons]
            costs = [p.traversal_cost for p in surface.polygons]
            nav_world.add_convex_surface(
                sid, surface.vertices_xyz, poly_indices, area_tags, costs
            )
            # Store canonical CCW vertex indices normalized by the C++20 NavMesh core.
            normalized_polys = tuple(
                ConvexPolygon(
                    vertex_indices=tuple(
                        int(vi) for vi in nav_world.surface_polygon_vertices(sid, p_idx)
                    ),
                    area_tag=p.area_tag,
                    traversal_cost=p.traversal_cost,
                )
                for p_idx, p in enumerate(surface.polygons)
            )
            canonical_surfaces[sid] = ConvexNavSurface(
                surface_id=sid,
                vertices_xyz=surface.vertices_xyz,
                polygons=normalized_polys,
                tags=surface.tags,
            )

        for portal in self._portals.values():
            if portal.from_surface_id not in canonical_surfaces:
                raise ValueError(
                    f"Portal {portal.portal_id!r} references unknown from_surface {portal.from_surface_id!r}"
                )
            if portal.to_surface_id not in canonical_surfaces:
                raise ValueError(
                    f"Portal {portal.portal_id!r} references unknown to_surface {portal.to_surface_id!r}"
                )
            nav_world.add_portal(
                portal.portal_id,
                portal.kind,
                portal.from_surface_id,
                portal.to_surface_id,
                portal.from_point_xyz,
                portal.to_point_xyz,
                portal.width_m,
                portal.bidirectional,
                portal.allowed,
                list(portal.allowed_roles),
                _portal_mode_to_core(portal.geometry_mode),
                portal.lane_capacity,
                portal.staging_points_xyz,
            )

        for bn in self._bottlenecks.values():
            if bn.surface_id not in canonical_surfaces:
                raise ValueError(
                    f"Bottleneck {bn.bottleneck_id!r} references unknown surface_id {bn.surface_id!r}"
                )
            nav_world.add_bottleneck(
                bn.bottleneck_id,
                bn.surface_id,
                bn.kind,
                bn.cross_section_xyz,
                bn.width_m,
                bn.lane_capacity,
                bn.staging_points_xyz,
                bn.allowed,
                list(bn.allowed_roles),
            )

        places: dict[str, Place] = {}
        for (
            pid,
            pos,
            rad,
            explicit_sid,
            cap,
            gaze,
            q_anchor,
            q_dir,
            dwell,
            a_tags,
            tags,
        ) in self._places.values():
            if explicit_sid is not None and explicit_sid not in canonical_surfaces:
                raise ValueError(
                    f"Place {pid!r} references unknown surface_id {explicit_sid!r}"
                )
            located = nav_world.locate_surface(pos, explicit_sid or "", 2.0)
            if not located.on_surface:
                target_desc = (
                    f"surface {explicit_sid!r}" if explicit_sid is not None else "any ConvexNavSurface"
                )
                raise ValueError(
                    f"Place {pid!r} position_xyz {pos!r} does not lie on {target_desc}"
                )
            resolved_sid = explicit_sid or located.surface_id
            resolved_pos = (pos[0], pos[1], float(located.elevation_z))

            resolved_q_anchor: tuple[float, float, float] | None = None
            if q_anchor is not None:
                q_loc = nav_world.locate_surface(q_anchor, resolved_sid, 2.0)
                if not q_loc.on_surface:
                    raise ValueError(
                        f"Place {pid!r} queue_anchor_xyz {q_anchor!r} does not lie on surface {resolved_sid!r}"
                    )
                resolved_q_anchor = (q_anchor[0], q_anchor[1], float(q_loc.elevation_z))

            places[pid] = Place(
                place_id=pid,
                position_xyz=resolved_pos,
                radius_m=rad,
                surface_id=resolved_sid,
                capacity=cap,
                gaze_target_xyz=gaze,
                queue_anchor_xyz=resolved_q_anchor,
                queue_direction_xy=q_dir,
                dwell_range_s=dwell,
                action_tags=a_tags,
                tags=tags,
            )

        return NavScene(
            surfaces=canonical_surfaces,
            portals=self._portals,
            bottlenecks=self._bottlenecks,
            places=places,
            nav_world=nav_world,
        )
