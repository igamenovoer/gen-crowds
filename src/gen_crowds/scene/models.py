"""Canonical 3D navigable scene data structures and query views."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from gen_crowds import _core

PortalGeometryMode = Literal["off_mesh_link", "on_mesh_seam"]


@dataclass(frozen=True, slots=True)
class ConvexPolygon:
    """Single canonical CCW convex walkable polygon inside a ConvexNavSurface."""

    vertex_indices: tuple[int, ...]
    area_tag: str = "walkable"
    traversal_cost: float = 1.0


@dataclass(frozen=True, slots=True)
class ConvexNavSurface:
    """Immutable strictly 2.5D manifold walkable surface partitioned into convex polygons."""

    surface_id: str
    vertices_xyz: NDArray[np.float64]
    polygons: tuple[ConvexPolygon, ...]
    tags: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def vertex_count(self) -> int:
        return int(self.vertices_xyz.shape[0])

    @property
    def polygon_count(self) -> int:
        return len(self.polygons)


@dataclass(frozen=True, slots=True)
class Portal:
    """Explicit cross-surface traversal connector linking two distinct ConvexNavSurface instances."""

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
    geometry_mode: PortalGeometryMode = "off_mesh_link"
    lane_capacity: int = 1
    staging_points_xyz: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None


@dataclass(frozen=True, slots=True)
class Bottleneck:
    """Explicit same-surface walkable constriction with wall-to-wall cross-section and staging points."""

    bottleneck_id: str
    surface_id: str
    cross_section_xyz: tuple[tuple[float, float, float], tuple[float, float, float]]
    width_m: float
    kind: str = "doorway"
    lane_capacity: int = 1
    staging_points_xyz: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    allowed: bool = True
    allowed_roles: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Place:
    """Named semantic activity place or goal region inside a NavScene."""

    place_id: str
    position_xyz: tuple[float, float, float]
    radius_m: float = 0.5
    surface_id: str = ""
    capacity: int = 1
    gaze_target_xyz: tuple[float, float, float] | None = None
    queue_anchor_xyz: tuple[float, float, float] | None = None
    queue_direction_xy: tuple[float, float] | None = None
    dwell_range_s: tuple[float, float] | None = None
    action_tags: tuple[str, ...] = ()
    tags: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class SurfaceQuery:
    """Result of locating a 3D point relative to walkable ConvexNavSurface instances."""

    on_surface: bool
    surface_id: str
    polygon_index: int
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
    """Result of a clearance-aware route query across surfaces, bottlenecks, and portals."""

    found: bool
    waypoints_xyz: tuple[tuple[float, float, float], ...]
    portal_ids: tuple[str, ...]
    bottleneck_ids: tuple[str, ...] = ()
    total_cost: float = 0.0


class NavScene:
    """Immutable compiled canonical 3D navigable world backed by the C++20 NavWorld core."""

    def __init__(
        self,
        *,
        surfaces: Mapping[str, ConvexNavSurface],
        portals: Mapping[str, Portal],
        bottlenecks: Mapping[str, Bottleneck],
        places: Mapping[str, Place],
        nav_world: _core.NavWorld,
    ) -> None:
        self._surfaces: Mapping[str, ConvexNavSurface] = MappingProxyType(
            dict(sorted(surfaces.items()))
        )
        self._portals: Mapping[str, Portal] = MappingProxyType(dict(sorted(portals.items())))
        self._bottlenecks: Mapping[str, Bottleneck] = MappingProxyType(
            dict(sorted(bottlenecks.items()))
        )
        self._places: Mapping[str, Place] = MappingProxyType(dict(sorted(places.items())))
        self._nav_world = nav_world
        self._fingerprint: str | None = None

    @property
    def surfaces(self) -> Mapping[str, ConvexNavSurface]:
        return self._surfaces

    @property
    def portals(self) -> Mapping[str, Portal]:
        return self._portals

    @property
    def bottlenecks(self) -> Mapping[str, Bottleneck]:
        return self._bottlenecks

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
    def bottleneck_ids(self) -> tuple[str, ...]:
        return tuple(self._bottlenecks.keys())

    @property
    def place_ids(self) -> tuple[str, ...]:
        return tuple(self._places.keys())

    @property
    def nav_world(self) -> _core.NavWorld:
        return self._nav_world

    @property
    def fingerprint(self) -> str:
        if self._fingerprint is None:
            from .io import compute_navscene_fingerprint

            self._fingerprint = compute_navscene_fingerprint(self)
        return self._fingerprint

    def get_surface(self, surface_id: str) -> ConvexNavSurface:
        if surface_id not in self._surfaces:
            raise KeyError(f"Unknown surface id: {surface_id!r}")
        return self._surfaces[surface_id]

    def get_portal(self, portal_id: str) -> Portal:
        if portal_id not in self._portals:
            raise KeyError(f"Unknown portal id: {portal_id!r}")
        return self._portals[portal_id]

    def get_bottleneck(self, bottleneck_id: str) -> Bottleneck:
        if bottleneck_id not in self._bottlenecks:
            raise KeyError(f"Unknown bottleneck id: {bottleneck_id!r}")
        return self._bottlenecks[bottleneck_id]

    def get_place(self, place_id: str) -> Place:
        if place_id not in self._places:
            raise KeyError(f"Unknown place id: {place_id!r}")
        return self._places[place_id]

    def surface_polygon_count(self, surface_id: str) -> int:
        return int(self._nav_world.surface_polygon_count(surface_id))

    def surface_boundary_edge_count(self, surface_id: str) -> int:
        return int(self._nav_world.surface_boundary_edge_count(surface_id))

    def surface_vertex_clearances(self, surface_id: str) -> tuple[float, ...]:
        return tuple(float(v) for v in self._nav_world.surface_vertex_clearances(surface_id))

    def surface_polygon_neighbors(self, surface_id: str, polygon_index: int) -> tuple[int, ...]:
        return tuple(
            int(v) for v in self._nav_world.surface_polygon_neighbors(surface_id, polygon_index)
        )

    def surface_polygon_edge_clearances(
        self, surface_id: str, polygon_index: int
    ) -> tuple[float, ...]:
        return tuple(
            float(v)
            for v in self._nav_world.surface_polygon_edge_clearances(surface_id, polygon_index)
        )

    def surface_polygon_slope_deg(self, surface_id: str, polygon_index: int) -> float:
        return float(self._nav_world.surface_polygon_slope_deg(surface_id, polygon_index))

    def surface_polygon_plane_normal(
        self, surface_id: str, polygon_index: int
    ) -> tuple[float, float, float]:
        n = self._nav_world.surface_polygon_plane_normal(surface_id, polygon_index)
        return (float(n[0]), float(n[1]), float(n[2]))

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
            polygon_index=int(res.polygon_index),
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
        start_surface: str = "",
        goal_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        goal_surface: str = "",
        *,
        role: str = "",
        planning_radius_m: float = 0.0,
    ) -> PathQuery:
        start = _as_vec3(start_xyz, "start_xyz")
        goal = _as_vec3(goal_xyz, "goal_xyz")
        radius = float(planning_radius_m)
        if not np.isfinite(radius) or radius < 0.0:
            raise ValueError(f"planning_radius_m must be finite and non-negative, got {radius!r}")
        res = self._nav_world.find_path(
            start, start_surface, goal, goal_surface, role, radius
        )
        return PathQuery(
            found=bool(res.found),
            waypoints_xyz=tuple((float(p[0]), float(p[1]), float(p[2])) for p in res.waypoints),
            portal_ids=tuple(res.portal_ids),
            bottleneck_ids=tuple(res.bottleneck_ids),
            total_cost=float(res.total_cost),
        )

    def save(self, path: str | Path) -> Path:
        """Save this canonical NavScene to a versioned JSON artifact."""
        from .io import save_navscene

        return save_navscene(self, path)

    @classmethod
    def load(cls, path: str | Path, *, verify_fingerprint: bool = True) -> NavScene:
        """Load and deterministically recompile a canonical NavScene JSON artifact."""
        from .io import load_navscene

        return load_navscene(path, verify_fingerprint=verify_fingerprint)


def _as_vec3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{label} must have length 3, got {len(value)}")
    coords = (float(value[0]), float(value[1]), float(value[2]))
    if not all(np.isfinite(coords)):
        raise ValueError(f"{label} must contain only finite coordinates")
    return coords
