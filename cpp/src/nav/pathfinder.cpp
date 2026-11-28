#include "gen_crowds/nav/pathfinder.hpp"

#include <algorithm>
#include <queue>
#include <unordered_map>

namespace gen_crowds::nav {

PathResult StubPathfinder::find_path(
    const NavMesh& mesh,
    const math::Vec3& start,
    std::string_view start_surface,
    const math::Vec3& goal,
    std::string_view goal_surface,
    std::string_view role
) const {
    const auto start_idx = mesh.find_surface_index(start_surface);
    const auto goal_idx = mesh.find_surface_index(goal_surface);
    if (!start_idx.has_value() || !goal_idx.has_value()) {
        return {};
    }
    if (*start_idx == *goal_idx) {
        return {true, {start, goal}, {}};
    }

    struct ParentStep {
        std::size_t prev_surface{0};
        std::size_t portal_index{0};
    };

    std::queue<std::size_t> frontier;
    std::unordered_map<std::size_t, ParentStep> parents;
    std::vector<bool> visited(mesh.surface_count(), false);

    visited[*start_idx] = true;
    frontier.push(*start_idx);

    bool reached = false;
    while (!frontier.empty() && !reached) {
        const std::size_t current = frontier.front();
        frontier.pop();
        const std::string_view cur_id = mesh.surface(current).id;

        for (std::size_t p_idx = 0; p_idx < mesh.portal_count(); ++p_idx) {
            const auto& portal = mesh.portal(p_idx);
            const auto next_id = portal.destination_from(cur_id, role);
            if (!next_id.has_value()) {
                continue;
            }
            const auto next_idx = mesh.find_surface_index(*next_id);
            if (!next_idx.has_value() || visited[*next_idx]) {
                continue;
            }
            visited[*next_idx] = true;
            parents[*next_idx] = {current, p_idx};
            if (*next_idx == *goal_idx) {
                reached = true;
                break;
            }
            frontier.push(*next_idx);
        }
    }

    if (!reached) {
        return {};
    }

    std::vector<std::size_t> portal_chain;
    std::vector<std::size_t> surface_chain;
    std::size_t cursor = *goal_idx;
    while (cursor != *start_idx) {
        const auto step = parents.at(cursor);
        portal_chain.push_back(step.portal_index);
        surface_chain.push_back(step.prev_surface);
        cursor = step.prev_surface;
    }
    std::reverse(portal_chain.begin(), portal_chain.end());
    std::reverse(surface_chain.begin(), surface_chain.end());

    PathResult result;
    result.found = true;
    result.waypoints.push_back(start);
    for (std::size_t i = 0; i < portal_chain.size(); ++i) {
        const auto& portal = mesh.portal(portal_chain[i]);
        const std::string_view enter_surface = mesh.surface(surface_chain[i]).id;
        result.portal_ids.push_back(portal.id);
        if (enter_surface == portal.from_surface_id) {
            result.waypoints.push_back(portal.from_point);
            result.waypoints.push_back(portal.to_point);
        } else {
            result.waypoints.push_back(portal.to_point);
            result.waypoints.push_back(portal.from_point);
        }
    }
    result.waypoints.push_back(goal);
    return result;
}

}  // namespace gen_crowds::nav
