#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "gen_crowds/math/vec.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"

namespace gen_crowds::nav {

struct SurfaceQueryResult {
    bool on_surface{false};
    std::size_t surface_index{0};
    std::string surface_id;
    std::int32_t triangle_index{-1};
    double elevation_z{0.0};
    double horizontal_distance_m{0.0};
};

struct ClearanceResult {
    bool inside{false};
    std::string surface_id;
    double elevation_z{0.0};
    double signed_clearance_m{0.0};
    math::Vec2 outward_normal_xy{};
    math::Vec2 nearest_boundary_xy{};
};

SurfaceQueryResult locate_surface(
    const NavMesh& mesh,
    const math::Vec3& point,
    std::string_view preferred_surface_id = "",
    double vertical_tolerance_m = 2.0
);

ClearanceResult query_clearance(
    const NavMesh& mesh,
    const math::Vec3& point,
    std::string_view surface_id = ""
);

double segment_clearance(
    const NavMesh& mesh,
    const math::Vec3& a,
    const math::Vec3& b,
    std::string_view surface_id = ""
);

}  // namespace gen_crowds::nav
