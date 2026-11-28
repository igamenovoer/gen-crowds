"""Fluent builder for compiling and validating 3D navigable scenes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from gen_crowds import _core

from .models import Place, Portal, Scene, SurfaceMesh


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


class SceneBuilder:
    """Construct and validate a multi-surface 3D Scene before compiling NavWorld."""

    def __init__(self) -> None:
        self._surfaces: dict[str, SurfaceMesh] = {}
        self._portals: dict[str, Portal] = {}
        self._places: dict[str, tuple[str, tuple[float, float, float], float, str | None, int, tuple[float, float, float] | None, Mapping[str, str]]] = {}

    def add_surface(
        self,
        surface_id: str,
        vertices_xyz: ArrayLike,
        triangles: ArrayLike,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> SceneBuilder:
        sid = _validate_id(surface_id, "surface_id")
        if sid in self._surfaces:
            raise ValueError(f"Duplicate surface id: {sid!r}")

        verts = np.ascontiguousarray(vertices_xyz, dtype=np.float64)
        tris = np.ascontiguousarray(triangles, dtype=np.int32)
        if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
            raise ValueError(
                f"Surface {sid!r} vertices_xyz must have shape (V>=3, 3), got {verts.shape}"
            )
        if not np.isfinite(verts).all():
            raise ValueError(f"Surface {sid!r} contains non-finite vertex coordinates")
        if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
            raise ValueError(
                f"Surface {sid!r} triangles must have shape (T>=1, 3), got {tris.shape}"
            )
        if int(tris.min()) < 0 or int(tris.max()) >= verts.shape[0]:
            raise ValueError(f"Surface {sid!r} contains out-of-range triangle indices")

        verts.setflags(write=False)
        tris.setflags(write=False)
        frozen_tags = MappingProxyType({str(k): str(v) for k, v in (tags or {}).items()})
        self._surfaces[sid] = SurfaceMesh(sid, verts, tris, frozen_tags)
        return self

    def add_box_surface(
        self,
        surface_id: str,
        x_min: float,
        y_min: float,
        x_max: float,
        y_max: float,
        *,
        z: float = 0.0,
        tags: Mapping[str, str] | None = None,
    ) -> SceneBuilder:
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
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        return self.add_surface(surface_id, verts, tris, tags=tags)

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
    ) -> SceneBuilder:
        pid = _validate_id(portal_id, "portal_id")
        if pid in self._portals:
            raise ValueError(f"Duplicate portal id: {pid!r}")
        from_s = _validate_id(from_surface, "from_surface")
        to_s = _validate_id(to_surface, "to_surface")
        width = float(width_m)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError(f"Portal {pid!r} width_m must be positive and finite")
        p_from = _validate_vec3(from_point_xyz, "from_point_xyz")
        p_to = _validate_vec3(to_point_xyz, "to_point_xyz")
        roles = tuple(_validate_id(r, "allowed_role") for r in allowed_roles)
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
        tags: Mapping[str, str] | None = None,
    ) -> SceneBuilder:
        pid = _validate_id(place_id, "place_id")
        if pid in self._places:
            raise ValueError(f"Duplicate place id: {pid!r}")
        pos = _validate_vec3(position_xyz, "position_xyz")
        rad = float(radius_m)
        if not math.isfinite(rad) or rad <= 0.0:
            raise ValueError(f"Place {pid!r} radius_m must be positive and finite")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"Place {pid!r} capacity must be an integer >= 1")
        gaze = _validate_vec3(gaze_target_xyz, "gaze_target_xyz") if gaze_target_xyz is not None else None
        sid = _validate_id(surface_id, "surface_id") if surface_id is not None else None
        frozen_tags = MappingProxyType({str(k): str(v) for k, v in (tags or {}).items()})
        self._places[pid] = (pid, pos, rad, sid, capacity, gaze, frozen_tags)
        return self

    def build(self) -> Scene:
        if not self._surfaces:
            raise ValueError("SceneBuilder requires at least one walkable surface")

        nav_world = _core.NavWorld()
        for surface in self._surfaces.values():
            nav_world.add_surface(surface.surface_id, surface.vertices_xyz, surface.triangles)

        for portal in self._portals.values():
            if portal.from_surface_id not in self._surfaces:
                raise ValueError(
                    f"Portal {portal.portal_id!r} references unknown from_surface {portal.from_surface_id!r}"
                )
            if portal.to_surface_id not in self._surfaces:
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
            )

        places: dict[str, Place] = {}
        for pid, pos, rad, explicit_sid, cap, gaze, tags in self._places.values():
            if explicit_sid is not None and explicit_sid not in self._surfaces:
                raise ValueError(
                    f"Place {pid!r} references unknown surface_id {explicit_sid!r}"
                )
            located = nav_world.locate_surface(pos, explicit_sid or "", 2.0)
            resolved_sid = explicit_sid or located.surface_id
            resolved_pos = (pos[0], pos[1], float(located.elevation_z) if located.on_surface else pos[2])
            places[pid] = Place(
                place_id=pid,
                position_xyz=resolved_pos,
                radius_m=rad,
                surface_id=resolved_sid,
                capacity=cap,
                gaze_target_xyz=gaze,
                tags=tags,
            )

        return Scene(
            surfaces=self._surfaces,
            portals=self._portals,
            places=places,
            nav_world=nav_world,
        )
