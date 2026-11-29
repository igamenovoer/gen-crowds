"""Public canonical 3D NavScene API."""

from .builder import NavSceneBuilder
from .io import (
    NAVSCENE_FRAME,
    NAVSCENE_SCHEMA_VERSION,
    NAVSCENE_UNITS,
    compute_navscene_fingerprint,
    load_navscene,
    save_navscene,
)
from .models import (
    Bottleneck,
    ClearanceQuery,
    ConvexNavSurface,
    ConvexPolygon,
    NavScene,
    PathQuery,
    Place,
    Portal,
    PortalGeometryMode,
    SurfaceQuery,
)

__all__ = [
    "NAVSCENE_FRAME",
    "NAVSCENE_SCHEMA_VERSION",
    "NAVSCENE_UNITS",
    "Bottleneck",
    "ClearanceQuery",
    "ConvexNavSurface",
    "ConvexPolygon",
    "NavScene",
    "NavSceneBuilder",
    "PathQuery",
    "Place",
    "Portal",
    "PortalGeometryMode",
    "SurfaceQuery",
    "compute_navscene_fingerprint",
    "load_navscene",
    "save_navscene",
]
