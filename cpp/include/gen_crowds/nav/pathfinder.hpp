#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "gen_crowds/math/vec.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"

namespace gen_crowds::nav {

struct PathResult {
    bool found{false};
    std::vector<math::Vec3> waypoints;
    std::vector<std::string> portal_ids;
    std::vector<std::string> bottleneck_ids;
    double total_cost{0.0};
};

class Pathfinder {
public:
    virtual ~Pathfinder() = default;
    virtual PathResult find_path(
        const NavMesh& mesh,
        const math::Vec3& start,
        std::string_view start_surface,
        const math::Vec3& goal,
        std::string_view goal_surface,
        std::string_view role = "",
        double planning_radius_m = 0.0
    ) const = 0;
};

class StubPathfinder final : public Pathfinder {
public:
    PathResult find_path(
        const NavMesh& mesh,
        const math::Vec3& start,
        std::string_view start_surface,
        const math::Vec3& goal,
        std::string_view goal_surface,
        std::string_view role = "",
        double planning_radius_m = 0.0
    ) const override;
};

class NavMeshPathfinder final : public Pathfinder {
public:
    PathResult find_path(
        const NavMesh& mesh,
        const math::Vec3& start,
        std::string_view start_surface,
        const math::Vec3& goal,
        std::string_view goal_surface,
        std::string_view role = "",
        double planning_radius_m = 0.0
    ) const override;
};

}  // namespace gen_crowds::nav
