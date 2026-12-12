"""Read-only observation snapshots provided to stateful avatar minds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .types import BehaviorMode, Persona


@dataclass(frozen=True, slots=True)
class NeighborObs:
    """Observed nearby avatar on a vertically compatible walkable level."""

    avatar_id: str
    position_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    heading_rad: float
    distance_m: float
    body_radius_m: float
    is_replay: bool = False


@dataclass(frozen=True, slots=True)
class PeerObs:
    """Compact read-only kinematic and behavioral state for a peer avatar."""

    avatar_id: str
    position_xyz: tuple[float, float, float]
    velocity_xyz: tuple[float, float, float]
    heading_rad: float
    speed_mps: float
    surface_id: str
    mode: BehaviorMode
    target_place_id: str | None = None
    gaze_target_xyz: tuple[float, float, float] | None = None
    is_replay: bool = False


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
    lane_capacity: int = 1
    active_count: int = 0
    waiting_count: int = 0


@dataclass(frozen=True, slots=True)
class BottleneckObs:
    """Observed state of a same-surface walkable constriction relative to the avatar."""

    bottleneck_id: str
    surface_id: str
    kind: str
    width_m: float
    lane_capacity: int = 1
    active_count: int = 0
    waiting_count: int = 0
    allowed_for_self: bool = True


@dataclass(frozen=True, slots=True)
class PlaceObs:
    """Observed occupancy, queue status, and affordances of a semantic scene place."""

    place_id: str
    position_xyz: tuple[float, float, float]
    surface_id: str
    radius_m: float
    capacity: int
    occupant_count: int
    gaze_target_xyz: tuple[float, float, float] | None = None
    queue_count: int = 0
    assigned_slot_xyz: tuple[float, float, float] | None = None
    assigned_queue_rank: int | None = None
    assigned_queue_xyz: tuple[float, float, float] | None = None
    dwell_range_s: tuple[float, float] | None = None
    action_tags: tuple[str, ...] = ()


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
    bottlenecks: tuple[BottleneckObs, ...] = ()
    peers: Mapping[str, PeerObs] = field(default_factory=lambda: MappingProxyType({}))
    persona: Persona | None = None
    min_state_dwell_s: float = 1.5
