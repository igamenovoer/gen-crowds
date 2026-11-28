#include "gen_crowds/sim/kinematics.hpp"

#include <algorithm>
#include <cmath>

namespace gen_crowds::sim {

void integrate_human_kinematics(
    AgentState& state,
    const AgentParams& params,
    const DesiredVelocity& desired,
    double dt_s
) {
    double heading_error = 0.0;
    if (desired.has_desired_heading) {
        heading_error = math::wrap_angle(desired.desired_heading_rad - state.heading_rad);
        const double max_turn = params.max_yaw_rate_rad_s * dt_s;
        const double delta_yaw = std::clamp(heading_error, -max_turn, max_turn);
        state.heading_rad = math::wrap_angle(state.heading_rad + delta_yaw);
        heading_error = math::wrap_angle(desired.desired_heading_rad - state.heading_rad);
    }

    double target_speed = std::clamp(math::norm(desired.velocity_xy), 0.0, params.max_speed_mps);
    if (target_speed > 0.0 && desired.has_desired_heading) {
        const double alignment = std::max(0.15, std::cos(heading_error));
        target_speed *= alignment;
    }

    const double speed_delta = target_speed - state.speed_mps;
    if (speed_delta >= 0.0) {
        state.speed_mps += std::min(speed_delta, params.max_accel_mps2 * dt_s);
    } else {
        state.speed_mps += std::max(speed_delta, -params.max_decel_mps2 * dt_s);
    }
    state.speed_mps = std::clamp(state.speed_mps, 0.0, params.max_speed_mps);

    const double vx = std::cos(state.heading_rad) * state.speed_mps;
    const double vy = std::sin(state.heading_rad) * state.speed_mps;
    state.velocity = {vx, vy, 0.0};
    state.position.x += vx * dt_s;
    state.position.y += vy * dt_s;
}

}  // namespace gen_crowds::sim
