"""General 3D navigable scene data structures and query views."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from gen_crowds import _core


@dataclass(frozen=True, slots=True)
class SurfaceMesh:
    """Immutable 3D walkable surface mesh in right-handed Z-up metres."""

    surface_id: str
    vertices_xyz: NDArray[np.float64]
    triangles: NDArray[np.int32]
    tags: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class Portal:
    """Crossing connecting two registered walkable surfaces."""

    portal_id: str
    kind: str
    from_surface_id: str
    to_surface_id: str
    from_point_xyz: tuple[float, float, float]
    to_point_xyz: tuple[float, float, float]
    width_m: float = 1.0
    bidirectional: bool = True
    allowed: bool = True
    allowed_roles: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Place:
    """Named semantic activity place or goal region inside a navigable scene."""

    place_id: str
    position_xyz: tuple[float, float, float]
    radius_m: float = 0.5
    surface_id: str = ""
    capacity: int = 1
    gaze_target_xyz: tuple[float, float, float] | None = None
    tags: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class SurfaceQuery:
    """Result of locating a 3D point relative to walkable surfaces."""

    on_surface: bool
    surface_id: str
    triangle_index: int
    elevation_z: float
    horizontal_distance_m: float


@dataclass(frozen=True, slots=True)
class ClearanceQuery:
    """Exact boundary clearance and outward normal at a 3D point."""

    inside: bool
    surface_id: str
    elevation_z: float
    signed_clearance_m: float
    outward_normal_xy: tuple[float, float]
    nearest_boundary_xy: tuple[float, float]


@dataclass(frozen=True, slots=True)
class PathQuery:
    """Result of a strategic route query across surfaces and portals."""

    found: bool
    waypoints_xyz: tuple[tuple[float, float, float], ...]
    portal_ids: tuple[str, ...]


class Scene:
    """Immutable compiled 3D navigable world backed by the C++20 NavWorld core."""

    def __init__(
        self,
        *,
        surfaces: Mapping[str, SurfaceMesh],
        portals: Mapping[str, Portal],
        places: Mapping[str, Place],
        nav_world: _core.NavWorld,
    ) -> None:
        self._surfaces: Mapping[str, SurfaceMesh] = MappingProxyType(dict(surfaces))
        self._portals: Mapping[str, Portal] = MappingProxyType(dict(portals))
        self._places: Mapping[str, Place] = MappingProxyType(dict(places))
        self._nav_world = nav_world

    @property
    def surfaces(self) -> Mapping[str, SurfaceMesh]:
        return self._surfaces

    @property
    def portals(self) -> Mapping[str, Portal]:
        return self._portals

    @property
    def places(self) -> Mapping[str, Place]:
        return self._places

    @property
    def surface_ids(self) -> tuple[str, ...]:
        return tuple(self._surfaces.keys())

    @property
    def portal_ids(self) -> tuple[str, ...]:
        return tuple(self._portals.keys())

    @property
    def place_ids(self) -> tuple[str, ...]:
        return tuple(self._places.keys())

    @property
    def nav_world(self) -> _core.NavWorld:
        return self._nav_world

    def get_surface(self, surface_id: str) -> SurfaceMesh:
        if surface_id not in self._surfaces:
            raise KeyError(f"Unknown surface id: {surface_id!r}")
        return self._surfaces[surface_id]

    def get_portal(self, portal_id: str) -> Portal:
        if portal_id not in self._portals:
            raise KeyError(f"Unknown portal id: {portal_id!r}")
        return self._portals[portal_id]

    def get_place(self, place_id: str) -> Place:
        if place_id not in self._places:
            raise KeyError(f"Unknown place id: {place_id!r}")
        return self._places[place_id]

    def can_traverse_portal(
        self,
        portal_id: str,
        from_surface: str,
        to_surface: str,
        *,
        role: str = "",
    ) -> bool:
        return bool(
            self._nav_world.can_traverse_portal(portal_id, from_surface, to_surface, role)
        )

    def locate_surface(
        self,
        point_xyz: Sequence[float],
        *,
        preferred_surface_id: str = "",
        vertical_tolerance_m: float = 2.0,
    ) -> SurfaceQuery:
        pt = _as_vec3(point_xyz, "point_xyz")
        res = self._nav_world.locate_surface(pt, preferred_surface_id, float(vertical_tolerance_m))
        return SurfaceQuery(
            on_surface=res.on_surface,
            surface_id=res.surface_id,
            triangle_index=int(res.triangle_index),
            elevation_z=float(res.elevation_z),
            horizontal_distance_m=float(res.horizontal_distance_m),
        )

    def query_clearance(
        self,
        point_xyz: Sequence[float],
        *,
        surface_id: str = "",
    ) -> ClearanceQuery:
        pt = _as_vec3(point_xyz, "point_xyz")
        res = self._nav_world.query_clearance(pt, surface_id)
        return ClearanceQuery(
            inside=res.inside,
            surface_id=res.surface_id,
            elevation_z=float(res.elevation_z),
            signed_clearance_m=float(res.signed_clearance_m),
            outward_normal_xy=(float(res.outward_normal_xy[0]), float(res.outward_normal_xy[1])),
            nearest_boundary_xy=(
                float(res.nearest_boundary_xy[0]),
                float(res.nearest_boundary_xy[1]),
            ),
        )

    def segment_clearance(
        self,
        a_xyz: Sequence[float],
        b_xyz: Sequence[float],
        *,
        surface_id: str = "",
    ) -> float:
        a = _as_vec3(a_xyz, "a_xyz")
        b = _as_vec3(b_xyz, "b_xyz")
        return float(self._nav_world.segment_clearance(a, b, surface_id))

    def find_path(
        self,
        start_xyz: Sequence[float],
        start_surface: str,
        goal_xyz: Sequence[float],
        goal_surface: str,
        *,
        role: str = "",
    ) -> PathQuery:
        start = _as_vec3(start_xyz, "start_xyz")
        goal = _as_vec3(goal_xyz, "goal_xyz")
        res = self._nav_world.find_stub_path(start, start_surface, goal, goal_surface, role)
        return PathQuery(
            found=res.found,
            waypoints_xyz=tuple((float(p[0]), float(p[1]), float(p[2])) for p in res.waypoints),
            portal_ids=tuple(res.portal_ids),
        )


def _as_vec3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{label} must have length 3, got {len(value)}")
    coords = (float(value[0]), float(value[1]), float(value[2]))
    if not all(np.isfinite(coords)):
        raise ValueError(f"{label} must contain only finite coordinates")
    return coords
