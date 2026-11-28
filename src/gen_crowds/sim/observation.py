"""Read-only observation snapshots provided to stateful avatar minds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NeighborObs:
    """Observed nearby avatar on a vertically compatible walkable level."""

    avatar_id: str
    position_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    heading_rad: float
    distance_m: float
    body_radius_m: float


@dataclass(frozen=True, slots=True)
class PortalObs:
    """Observed state of a scene crossing portal relative to the avatar."""

    portal_id: str
    kind: str
    from_surface_id: str
    to_surface_id: str
    allowed_for_self: bool
    bidirectional: bool
    width_m: float


@dataclass(frozen=True, slots=True)
class PlaceObs:
    """Observed occupancy and geometry of a semantic scene place."""

    place_id: str
    position_xyz: tuple[float, float, float]
    surface_id: str
    radius_m: float
    capacity: int
    occupant_count: int
    gaze_target_xyz: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    """Immutable local observation assembled before each Mind.decide() call."""

    time_s: float
    avatar_id: str
    role: str
    position_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    heading_rad: float
    speed_mps: float
    surface_id: str
    active_portal_id: str | None
    wall_clearance_m: float
    nearest_neighbor_dist_m: float
    preferred_speed_mps: float
    neighbors: tuple[NeighborObs, ...]
    portals: tuple[PortalObs, ...]
    places: Mapping[str, PlaceObs]
    events: tuple[str, ...] = ()
