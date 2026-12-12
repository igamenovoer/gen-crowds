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

class PortalGeometryMode(Enum):
    OFF_MESH_LINK = ...
    ON_MESH_SEAM = ...

class SurfaceQueryResult:
    @property
    def on_surface(self) -> bool: ...
    @property
    def surface_index(self) -> int: ...
    @property
    def surface_id(self) -> str: ...
    @property
    def polygon_index(self) -> int: ...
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
    def bottleneck_ids(self) -> list[str]: ...
    @property
    def total_cost(self) -> float: ...
    @property
    def waypoints(self) -> list[tuple[float, float, float]]: ...

class BottleneckData:
    @property
    def id(self) -> str: ...
    @property
    def surface_id(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def cross_section(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...
    @property
    def width_m(self) -> float: ...
    @property
    def lane_capacity(self) -> int: ...
    @property
    def staging_points(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None: ...
    @property
    def allowed(self) -> bool: ...
    @property
    def allowed_roles(self) -> list[str]: ...

class PrepConfig:
    weld_eps_m: float
    min_triangle_area_m2: float
    max_slope_deg: float
    max_merge_angle_deg: float
    max_polygon_vertices: int
    fix_t_junctions: bool
    t_junction_eps_m: float
    ring_simplify_eps_m: float
    default_area_tag: str
    default_traversal_cost: float
    def __init__(self) -> None: ...

class PrepReport:
    @property
    def input_triangles(self) -> int: ...
    @property
    def input_rings(self) -> int: ...
    @property
    def welded_vertices(self) -> int: ...
    @property
    def dropped_degenerate_triangles(self) -> int: ...
    @property
    def dropped_slope_triangles(self) -> int: ...
    @property
    def duplicate_triangles_dropped(self) -> int: ...
    @property
    def t_junction_splits(self) -> int: ...
    @property
    def non_manifold_faces_dropped(self) -> int: ...
    @property
    def output_surfaces(self) -> int: ...
    @property
    def output_polygons(self) -> int: ...
    @property
    def boundary_edges(self) -> int: ...
    @property
    def warnings(self) -> list[str]: ...

class PreparedNavSurfaceData:
    @property
    def surface_id(self) -> str: ...
    @property
    def vertices(self) -> list[tuple[float, float, float]]: ...
    @property
    def polygon_indices(self) -> list[list[int]]: ...
    @property
    def area_tags(self) -> list[str]: ...
    @property
    def traversal_costs(self) -> list[float]: ...
    @property
    def boundary_edge_count(self) -> int: ...

class PreparedSurfaceBatchData:
    @property
    def surfaces(self) -> list[PreparedNavSurfaceData]: ...
    @property
    def report(self) -> PrepReport: ...

class NavWorld:
    def __init__(self) -> None: ...
    def add_surface(
        self,
        id: str,
        vertices: NDArray[np.float64],
        triangles: NDArray[np.int32],
    ) -> int: ...
    def add_convex_surface(
        self,
        id: str,
        vertices: NDArray[np.float64],
        polygon_indices: Sequence[Sequence[int]],
        area_tags: Sequence[str] = (),
        traversal_costs: Sequence[float] = (),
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
        geometry_mode: PortalGeometryMode = ...,
        lane_capacity: int = 1,
        staging_points: tuple[Sequence[float], Sequence[float]] | None = None,
    ) -> int: ...
    def add_bottleneck(
        self,
        id: str,
        surface_id: str,
        kind: str,
        cross_section: tuple[Sequence[float], Sequence[float]],
        width_m: float,
        lane_capacity: int = 1,
        staging_points: tuple[Sequence[float], Sequence[float]] | None = None,
        allowed: bool = True,
        allowed_roles: Sequence[str] = (),
    ) -> int: ...
    @property
    def surface_count(self) -> int: ...
    @property
    def portal_count(self) -> int: ...
    @property
    def bottleneck_count(self) -> int: ...
    def surface_ids(self) -> list[str]: ...
    def portal_ids(self) -> list[str]: ...
    def bottleneck_ids(self) -> list[str]: ...
    def surface_polygon_count(self, surface_id: str) -> int: ...
    def surface_boundary_edge_count(self, surface_id: str) -> int: ...
    def surface_vertex_clearances(self, surface_id: str) -> list[float]: ...
    def surface_polygon_vertices(self, surface_id: str, polygon_index: int) -> list[int]: ...
    def surface_polygon_neighbors(self, surface_id: str, polygon_index: int) -> list[int]: ...
    def surface_polygon_edge_clearances(self, surface_id: str, polygon_index: int) -> list[float]: ...
    def surface_polygon_slope_deg(self, surface_id: str, polygon_index: int) -> float: ...
    def surface_polygon_plane_normal(
        self, surface_id: str, polygon_index: int
    ) -> tuple[float, float, float]: ...
    def surface_boundary_edges(
        self, surface_id: str
    ) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float]]]: ...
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
    def find_path(
        self,
        start: Sequence[float],
        start_surface: str = "",
        goal: Sequence[float] = ...,
        goal_surface: str = "",
        role: str = "",
        planning_radius_m: float = 0.0,
    ) -> PathResult: ...
    def find_stub_path(
        self,
        start: Sequence[float],
        start_surface: str,
        goal: Sequence[float],
        goal_surface: str,
        role: str = "",
    ) -> PathResult: ...

def bake_from_triangles(
    base_surface_id: str,
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int32],
    config: PrepConfig = ...,
) -> PreparedSurfaceBatchData: ...
def bake_from_polygons(
    surface_id: str,
    exterior_xy: Sequence[Sequence[float]],
    holes_xy: Sequence[Sequence[Sequence[float]]] = (),
    elevation_z: float = 0.0,
    config: PrepConfig = ...,
) -> PreparedSurfaceBatchData: ...
def detect_bottlenecks(
    world: NavWorld,
    surface_id: str,
    max_width_m: float,
    planning_radius_m: float,
    staging_offset_m: float = 0.85,
    id_prefix: str = "bottleneck",
    min_width_m: float = 0.0,
) -> list[BottleneckData]: ...

class AgentParams:
    is_replay: bool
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
    def is_replay(self) -> bool: ...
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
    @property
    def planning_radius_m(self) -> float: ...

class WorldStepper:
    def __init__(
        self,
        world: NavWorld,
        initial_states: Sequence[AgentState],
        params: Sequence[AgentParams],
        steering_kind: SteeringKind = ...,
        vertical_tolerance_m: float = 1.75,
    ) -> None: ...
    def step(
        self,
        commands: Sequence[SteeringCommand],
        dt_s: float,
        prescribed_states: Sequence[AgentState] = ...,
    ) -> None: ...
    def states(self) -> list[AgentState]: ...
    def query_neighbors(self, agent_index: int, sensing_radius_m: float) -> list[NeighborInfo]: ...
