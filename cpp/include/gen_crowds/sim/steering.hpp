#pragma once

#include <memory>
#include <vector>

#include "gen_crowds/math/vec.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"
#include "gen_crowds/sim/types.hpp"

namespace gen_crowds::sim {

struct DesiredVelocity {
    math::Vec2 velocity_xy{};
    double desired_heading_rad{0.0};
    bool has_desired_heading{false};
};

class SteeringKernel {
public:
    virtual ~SteeringKernel() = default;
    virtual DesiredVelocity compute(
        const AgentState& state,
        const AgentParams& params,
        const SteeringCommand& command,
        const std::vector<NeighborInfo>& neighbors,
        const nav::NavMesh& nav_mesh
    ) const = 0;
};

class StubSteeringKernel final : public SteeringKernel {
public:
    DesiredVelocity compute(
        const AgentState& state,
        const AgentParams& params,
        const SteeringCommand& command,
        const std::vector<NeighborInfo>& neighbors,
        const nav::NavMesh& nav_mesh
    ) const override;
};

std::unique_ptr<SteeringKernel> make_steering_kernel(SteeringKind kind);

}  // namespace gen_crowds::sim
