"""Data models for offline scene preparation and baking (gen_crowds.prep)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gen_crowds.scene import (
    Bottleneck,
    ConvexNavSurface,
    ConvexPolygon,
    NavScene,
    NavSceneBuilder,
)


@dataclass(frozen=True, slots=True)
class PrepConfig:
    """Configuration for offline baking into canonical 2.5D ConvexNavSurface geometry."""

    weld_eps_m: float = 1e-4
    min_triangle_area_m2: float = 1e-6
    max_slope_deg: float = 60.0
    max_merge_angle_deg: float = 2.0
    max_polygon_vertices: int = 12
    fix_t_junctions: bool = True
    t_junction_eps_m: float = 1e-4
    ring_simplify_eps_m: float = 1e-7
    default_area_tag: str = "walkable"
    default_traversal_cost: float = 1.0


@dataclass(frozen=True, slots=True)
class PrepReport:
    """Structured diagnostics emitted by every gen_crowds.prep baking call."""

    input_triangles: int
    input_rings: int
    welded_vertices: int
    dropped_degenerate_triangles: int
    dropped_slope_triangles: int
    duplicate_triangles_dropped: int
    t_junction_splits: int
    non_manifold_faces_dropped: int
    output_surfaces: int
    output_polygons: int
    boundary_edges: int
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PreparedNavSurface:
    """Single canonical 2.5D convex navigation surface produced by gen_crowds.prep."""

    surface: ConvexNavSurface
    boundary_edge_count: int

    @property
    def surface_id(self) -> str:
        return self.surface.surface_id

    @property
    def vertices_xyz(self) -> NDArray[np.float64]:
        return self.surface.vertices_xyz

    @property
    def polygons(self) -> tuple[ConvexPolygon, ...]:
        return self.surface.polygons

    @property
    def polygon_count(self) -> int:
        return self.surface.polygon_count

    def add_to_builder(self, builder: NavSceneBuilder) -> NavSceneBuilder:
        """Register this prepared surface on a NavSceneBuilder."""
        return builder.add_convex_surface(
            self.surface.surface_id,
            self.surface.vertices_xyz,
            self.surface.polygons,
            tags=self.surface.tags,
        )


@dataclass(frozen=True, slots=True)
class PreparedSurfaceBatch:
    """Collection of prepared 2.5D surfaces, optional detected bottlenecks, and PrepReport."""

    surfaces: tuple[PreparedNavSurface, ...]
    report: PrepReport
    bottlenecks: tuple[Bottleneck, ...] = ()

    def add_to_builder(self, builder: NavSceneBuilder) -> NavSceneBuilder:
        """Register all prepared surfaces and detected bottlenecks on a NavSceneBuilder."""
        for prepared in self.surfaces:
            prepared.add_to_builder(builder)
        for bn in self.bottlenecks:
            builder.add_bottleneck(
                bn.bottleneck_id,
                surface_id=bn.surface_id,
                cross_section_xyz=bn.cross_section_xyz,
                width_m=bn.width_m,
                kind=bn.kind,
                lane_capacity=bn.lane_capacity,
                staging_points_xyz=bn.staging_points_xyz,
                allowed=bn.allowed,
                allowed_roles=bn.allowed_roles,
            )
        return builder

    def to_nav_scene(self) -> NavScene:
        """Compile all surfaces and detected bottlenecks in this batch into a NavScene."""
        builder = NavSceneBuilder()
        self.add_to_builder(builder)
        return builder.build()
