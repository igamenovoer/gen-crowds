#include "gen_crowds/sim/steering.hpp"

#include <algorithm>
#include <cmath>

namespace gen_crowds::sim {

DesiredVelocity StubSteeringKernel::compute(
    const AgentState& state,
    const AgentParams& params,
    const SteeringCommand& command,
    const std::vector<NeighborInfo>& neighbors,
    const nav::NavMesh& nav_mesh
) const {
    (void)neighbors;
    (void)nav_mesh;

    DesiredVelocity out;
    if (command.active_move) {
        const math::Vec2 to_target = command.target_xyz.xy() - state.position.xy();
        const double dist = math::norm(to_target);
        if (dist > 1e-6) {
            const math::Vec2 dir = to_target / dist;
            const double braking_cap = std::sqrt(2.0 * std::max(params.max_decel_mps2, 1e-6) * dist);
            const double speed = std::clamp(
                std::min(command.preferred_speed_mps, braking_cap),
                0.0,
                params.max_speed_mps
            );
            out.velocity_xy = dir * speed;
            out.desired_heading_rad = std::atan2(dir.y, dir.x);
            out.has_desired_heading = true;
            return out;
        }
    }

    if (command.has_gaze_target) {
        const math::Vec2 to_gaze = command.gaze_target_xyz.xy() - state.position.xy();
        if (math::norm(to_gaze) > 1e-6) {
            out.desired_heading_rad = std::atan2(to_gaze.y, to_gaze.x);
            out.has_desired_heading = true;
        }
    }
    return out;
}

std::unique_ptr<SteeringKernel> make_steering_kernel(SteeringKind kind) {
    switch (kind) {
        case SteeringKind::Stub:
            return std::make_unique<StubSteeringKernel>();
        case SteeringKind::PowerLaw:
            throw NotImplementedError(
                "Steering backend 'powerlaw' is not implemented in the Stage 1 stub; use 'stub'."
            );
        case SteeringKind::Orca:
            throw NotImplementedError(
                "Steering backend 'orca' is not implemented in the Stage 1 stub; use 'stub'."
            );
    }
    throw NotImplementedError("Unsupported steering backend");
}

}  // namespace gen_crowds::sim
