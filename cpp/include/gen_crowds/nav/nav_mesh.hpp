#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gen_crowds/math/vec.hpp"

namespace gen_crowds::nav {

struct TriangleIndices {
    std::int32_t i0{0};
    std::int32_t i1{0};
    std::int32_t i2{0};
};

struct BoundaryEdge {
    math::Vec3 a{};
    math::Vec3 b{};
    math::Vec2 outward_normal_xy{};
};

struct SurfaceData {
    std::string id;
    std::vector<math::Vec3> vertices;
    std::vector<TriangleIndices> triangles;
    std::vector<BoundaryEdge> boundary_edges;
    math::Vec3 bbox_min{};
    math::Vec3 bbox_max{};
    double mean_z{0.0};
};

struct PortalData {
    std::string id;
    std::string kind{"flat-link"};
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

    bool role_permitted(std::string_view role) const noexcept;
    bool can_traverse(
        std::string_view from_surface, std::string_view to_surface, std::string_view role = ""
    ) const noexcept;
    std::optional<std::string_view> destination_from(
        std::string_view from_surface, std::string_view role = ""
    ) const noexcept;
};

class NavMesh {
public:
    std::size_t add_surface(
        std::string id,
        std::vector<math::Vec3> vertices,
        std::vector<TriangleIndices> triangles
    );

    std::size_t add_portal(PortalData portal);

    std::size_t surface_count() const noexcept { return surfaces_.size(); }
    std::size_t portal_count() const noexcept { return portals_.size(); }

    const std::vector<SurfaceData>& surfaces() const noexcept { return surfaces_; }
    const std::vector<PortalData>& portals() const noexcept { return portals_; }

    std::optional<std::size_t> find_surface_index(std::string_view id) const noexcept;
    std::optional<std::size_t> find_portal_index(std::string_view id) const noexcept;

    const SurfaceData& surface(std::size_t index) const;
    const PortalData& portal(std::size_t index) const;

    bool can_traverse_portal(
        std::string_view portal_id,
        std::string_view from_surface,
        std::string_view to_surface,
        std::string_view role = ""
    ) const noexcept;

private:
    std::vector<SurfaceData> surfaces_;
    std::vector<PortalData> portals_;
    std::unordered_map<std::string, std::size_t> surface_indices_;
    std::unordered_map<std::string, std::size_t> portal_indices_;
};

}  // namespace gen_crowds::nav
