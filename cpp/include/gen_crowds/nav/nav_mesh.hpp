#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gen_crowds/math/vec.hpp"
#include "gen_crowds/nav/bvh.hpp"

namespace gen_crowds::nav {

struct TriangleIndices {
    std::int32_t i0{0};
    std::int32_t i1{0};
    std::int32_t i2{0};
};

struct PolygonInput {
    std::vector<std::int32_t> vertex_indices;
    std::string area_tag{"walkable"};
    double traversal_cost{1.0};
};

struct ConvexPolygon {
    std::vector<std::int32_t> vertex_indices;
    std::vector<std::int32_t> neighbors;
    std::vector<double> edge_clearances_m;
    math::Vec3 bbox_min{};
    math::Vec3 bbox_max{};
    math::Vec3 plane_normal{0.0, 0.0, 1.0};
    double slope_deg{0.0};
    std::string area_tag{"walkable"};
    double traversal_cost{1.0};
};

struct BoundaryEdge {
    std::int32_t a_index{0};
    std::int32_t b_index{0};
    math::Vec3 a{};
    math::Vec3 b{};
    math::Vec2 outward_normal_xy{};
    std::int32_t polygon_index{0};
};

struct SurfaceData {
    std::string id;
    std::vector<math::Vec3> vertices;
    std::vector<ConvexPolygon> polygons;
    std::vector<BoundaryEdge> boundary_edges;
    std::vector<double> vertex_clearances_m;
    Bvh2D polygon_bvh;
    Bvh2D boundary_bvh;
    math::Vec3 bbox_min{};
    math::Vec3 bbox_max{};
    double mean_z{0.0};
};

enum class PortalGeometryMode {
    OffMeshLink,
    OnMeshSeam,
};

struct PortalData {
    std::string id;
    std::string kind{"flat-link"};
    PortalGeometryMode geometry_mode{PortalGeometryMode::OffMeshLink};
    std::string from_surface_id;
    std::string to_surface_id;
    std::size_t from_surface_index{0};
    std::size_t to_surface_index{0};
    math::Vec3 from_point{};
    math::Vec3 to_point{};
    double width_m{1.0};
    bool bidirectional{true};
    bool allowed{true};
    std::vector<std::string> allowed_roles;
    std::int32_t lane_capacity{1};
    bool has_staging_points{false};
    std::array<math::Vec3, 2> staging_points{};

    bool role_permitted(std::string_view role) const noexcept;
    bool can_traverse(
        std::string_view from_surface, std::string_view to_surface, std::string_view role = ""
    ) const noexcept;
    std::optional<std::string_view> destination_from(
        std::string_view from_surface, std::string_view role = ""
    ) const noexcept;
};

struct BottleneckData {
    std::string id;
    std::string surface_id;
    std::size_t surface_index{0};
    std::string kind{"doorway"};
    std::array<math::Vec3, 2> cross_section{};
    double width_m{1.0};
    std::int32_t lane_capacity{1};
    bool has_staging_points{false};
    std::array<math::Vec3, 2> staging_points{};
    bool allowed{true};
    std::vector<std::string> allowed_roles;

    bool role_permitted(std::string_view role) const noexcept;
};

class NavMesh {
public:
    std::size_t add_surface(
        std::string id,
        std::vector<math::Vec3> vertices,
        std::vector<TriangleIndices> triangles
    );

    std::size_t add_convex_surface(
        std::string id,
        std::vector<math::Vec3> vertices,
        std::vector<PolygonInput> polygons
    );

    std::size_t add_portal(PortalData portal);

    std::size_t add_bottleneck(BottleneckData bottleneck);

    std::size_t surface_count() const noexcept { return surfaces_.size(); }
    std::size_t portal_count() const noexcept { return portals_.size(); }
    std::size_t bottleneck_count() const noexcept { return bottlenecks_.size(); }

    const std::vector<SurfaceData>& surfaces() const noexcept { return surfaces_; }
    const std::vector<PortalData>& portals() const noexcept { return portals_; }
    const std::vector<BottleneckData>& bottlenecks() const noexcept { return bottlenecks_; }

    std::optional<std::size_t> find_surface_index(std::string_view id) const noexcept;
    std::optional<std::size_t> find_portal_index(std::string_view id) const noexcept;
    std::optional<std::size_t> find_bottleneck_index(std::string_view id) const noexcept;

    const SurfaceData& surface(std::size_t index) const;
    const PortalData& portal(std::size_t index) const;
    const BottleneckData& bottleneck(std::size_t index) const;

    bool can_traverse_portal(
        std::string_view portal_id,
        std::string_view from_surface,
        std::string_view to_surface,
        std::string_view role = ""
    ) const noexcept;

private:
    std::vector<SurfaceData> surfaces_;
    std::vector<PortalData> portals_;
    std::vector<BottleneckData> bottlenecks_;
    std::unordered_map<std::string, std::size_t> surface_indices_;
    std::unordered_map<std::string, std::size_t> portal_indices_;
    std::unordered_map<std::string, std::size_t> bottleneck_indices_;
};

}  // namespace gen_crowds::nav
