"""Type stubs for the compiled C++20 gen_crowds._core extension."""

from collections.abc import Sequence
from enum import Enum

import numpy as np
from numpy.typing import NDArray

def core_version() -> str: ...
def cpp_standard() -> int: ...

class SteeringKind(Enum):
    STUB = ...
    POWERLAW = ...
    ORCA = ...

class SurfaceQueryResult:
    @property
    def on_surface(self) -> bool: ...
    @property
    def surface_index(self) -> int: ...
    @property
    def surface_id(self) -> str: ...
    @property
    def triangle_index(self) -> int: ...
    @property
    def elevation_z(self) -> float: ...
    @property
    def horizontal_distance_m(self) -> float: ...

class ClearanceResult:
    @property
    def inside(self) -> bool: ...
    @property
    def surface_id(self) -> str: ...
    @property
    def elevation_z(self) -> float: ...
    @property
    def signed_clearance_m(self) -> float: ...
    @property
    def outward_normal_xy(self) -> tuple[float, float]: ...
    @property
    def nearest_boundary_xy(self) -> tuple[float, float]: ...

class PathResult:
    @property
    def found(self) -> bool: ...
    @property
    def portal_ids(self) -> list[str]: ...
    @property
    def waypoints(self) -> list[tuple[float, float, float]]: ...

class NavWorld:
    def __init__(self) -> None: ...
    def add_surface(
        self,
        id: str,
        vertices: NDArray[np.float64],
        triangles: NDArray[np.int32],
    ) -> int: ...
    def add_portal(
        self,
        id: str,
        kind: str,
        from_surface_id: str,
        to_surface_id: str,
        from_point: Sequence[float],
        to_point: Sequence[float],
        width_m: float = 1.0,
        bidirectional: bool = True,
        allowed: bool = True,
        allowed_roles: Sequence[str] = (),
    ) -> int: ...
    @property
    def surface_count(self) -> int: ...
    @property
    def portal_count(self) -> int: ...
    def surface_ids(self) -> list[str]: ...
    def portal_ids(self) -> list[str]: ...
    def can_traverse_portal(
        self,
        portal_id: str,
        from_surface: str,
        to_surface: str,
        role: str = "",
    ) -> bool: ...
    def locate_surface(
        self,
        point: Sequence[float],
        preferred_surface_id: str = "",
        vertical_tolerance_m: float = 2.0,
    ) -> SurfaceQueryResult: ...
    def query_clearance(
        self,
        point: Sequence[float],
        surface_id: str = "",
    ) -> ClearanceResult: ...
    def segment_clearance(
        self,
        a: Sequence[float],
        b: Sequence[float],
        surface_id: str = "",
    ) -> float: ...
    def find_stub_path(
        self,
        start: Sequence[float],
        start_surface: str,
        goal: Sequence[float],
        goal_surface: str,
        role: str = "",
    ) -> PathResult: ...

class AgentParams:
    body_radius_m: float
    planning_radius_m: float
    height_m: float
    max_speed_mps: float
    max_accel_mps2: float
    max_decel_mps2: float
    max_yaw_rate_rad_s: float
    sensing_radius_m: float
    role: str
    def __init__(self) -> None: ...

class AgentState:
    id: str
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    heading_rad: float
    speed_mps: float
    surface_id: str
    active_portal_id: str
    wall_clearance_m: float
    nearest_neighbor_dist_m: float
    def __init__(self) -> None: ...

class SteeringCommand:
    active_move: bool
    target_xyz: tuple[float, float, float]
    preferred_speed_mps: float
    has_gaze_target: bool
    gaze_target_xyz: tuple[float, float, float]
    target_surface_id: str
    active_portal_id: str
    def __init__(self) -> None: ...

class NeighborInfo:
    @property
    def index(self) -> int: ...
    @property
    def id(self) -> str: ...
    @property
    def position(self) -> tuple[float, float, float]: ...
    @property
    def velocity(self) -> tuple[float, float, float]: ...
    @property
    def heading_rad(self) -> float: ...
    @property
    def distance_m(self) -> float: ...
    @property
    def body_radius_m(self) -> float: ...

class WorldStepper:
    def __init__(
        self,
        world: NavWorld,
        initial_states: Sequence[AgentState],
        params: Sequence[AgentParams],
        steering_kind: SteeringKind = ...,
        vertical_tolerance_m: float = 1.75,
    ) -> None: ...
    def step(self, commands: Sequence[SteeringCommand], dt_s: float) -> None: ...
    def states(self) -> list[AgentState]: ...
    def query_neighbors(self, agent_index: int, sensing_radius_m: float) -> list[NeighborInfo]: ...
