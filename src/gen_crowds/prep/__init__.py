"""Offline scene-preparation and baking tools for canonical NavScene artifacts."""

from .bakers import bake_from_polygons, bake_from_triangles, detect_bottlenecks
from .models import PrepConfig, PreparedNavSurface, PreparedSurfaceBatch, PrepReport

__all__ = [
    "PrepConfig",
    "PrepReport",
    "PreparedNavSurface",
    "PreparedSurfaceBatch",
    "bake_from_polygons",
    "bake_from_triangles",
    "detect_bottlenecks",
]
