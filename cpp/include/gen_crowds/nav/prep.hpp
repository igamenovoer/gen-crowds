#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "gen_crowds/math/vec.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"

namespace gen_crowds::nav {

struct PrepConfig {
    double weld_eps_m{1e-4};
    double min_triangle_area_m2{1e-6};
    double max_slope_deg{60.0};
    double max_merge_angle_deg{2.0};
    std::size_t max_polygon_vertices{12};
    bool fix_t_junctions{true};
    double t_junction_eps_m{1e-4};
    double ring_simplify_eps_m{1e-7};
    std::string default_area_tag{"walkable"};
    double default_traversal_cost{1.0};
};

struct PrepReport {
    std::size_t input_triangles{0};
    std::size_t input_rings{0};
    std::size_t welded_vertices{0};
    std::size_t dropped_degenerate_triangles{0};
    std::size_t dropped_slope_triangles{0};
    std::size_t duplicate_triangles_dropped{0};
    std::size_t t_junction_splits{0};
    std::size_t non_manifold_faces_dropped{0};
    std::size_t output_surfaces{0};
    std::size_t output_polygons{0};
    std::size_t boundary_edges{0};
    std::vector<std::string> warnings;
};

struct PreparedNavSurfaceData {
    std::string surface_id;
    std::vector<math::Vec3> vertices;
    std::vector<PolygonInput> polygons;
    std::size_t boundary_edge_count{0};
};

struct PreparedSurfaceBatchData {
    std::vector<PreparedNavSurfaceData> surfaces;
    PrepReport report;
};

PreparedSurfaceBatchData bake_from_triangles(
    std::string_view base_surface_id,
    const std::vector<math::Vec3>& vertices,
    const std::vector<TriangleIndices>& triangles,
    const PrepConfig& config = {}
);

PreparedSurfaceBatchData bake_from_polygons(
    std::string_view surface_id,
    const std::vector<math::Vec2>& exterior_xy,
    const std::vector<std::vector<math::Vec2>>& holes_xy,
    double elevation_z,
    const PrepConfig& config = {}
);

std::vector<BottleneckData> detect_bottlenecks(
    const NavMesh& mesh,
    std::string_view surface_id,
    double max_width_m,
    double planning_radius_m,
    double staging_offset_m = 0.85,
    std::string_view id_prefix = "bottleneck",
    double min_width_m = 0.0
);

}  // namespace gen_crowds::nav
