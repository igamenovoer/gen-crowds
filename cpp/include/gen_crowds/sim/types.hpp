#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include "gen_crowds/math/vec.hpp"

namespace gen_crowds::sim {

enum class SteeringKind {
    Stub,
    PowerLaw,
    Orca,
};

class NotImplementedError : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

struct AgentParams {
    double body_radius_m{0.28};
    double planning_radius_m{0.35};
    double height_m{1.75};
    double max_speed_mps{1.65};
    double max_accel_mps2{1.2};
    double max_decel_mps2{1.6};
    double max_yaw_rate_rad_s{2.2};
    double sensing_radius_m{6.0};
    std::string role{"visitor"};
    bool is_replay{false};
};

struct AgentState {
    std::string id;
    math::Vec3 position{};
    math::Vec3 velocity{};
    double heading_rad{0.0};
    double speed_mps{0.0};
    std::string surface_id;
    std::string active_portal_id;
    double wall_clearance_m{0.0};
    double nearest_neighbor_dist_m{std::numeric_limits<double>::infinity()};
};

struct SteeringCommand {
    bool active_move{false};
    math::Vec3 target_xyz{};
    double preferred_speed_mps{0.0};
    bool has_gaze_target{false};
    math::Vec3 gaze_target_xyz{};
    std::string target_surface_id;
    std::string active_portal_id;
};

struct NeighborInfo {
    std::size_t index{0};
    std::string id;
    math::Vec3 position{};
    math::Vec3 velocity{};
    double heading_rad{0.0};
    double distance_m{0.0};
    double body_radius_m{0.28};
    double planning_radius_m{0.35};
    bool is_replay{false};
};

}  // namespace gen_crowds::sim
