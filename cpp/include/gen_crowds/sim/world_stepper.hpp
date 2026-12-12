#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "gen_crowds/nav/nav_mesh.hpp"
#include "gen_crowds/sim/spatial_hash.hpp"
#include "gen_crowds/sim/steering.hpp"
#include "gen_crowds/sim/types.hpp"

namespace gen_crowds::sim {

class WorldStepper {
public:
    WorldStepper(
        std::shared_ptr<const nav::NavMesh> nav_mesh,
        std::vector<AgentState> initial_states,
        std::vector<AgentParams> params,
        SteeringKind steering_kind = SteeringKind::Stub,
        double vertical_tolerance_m = 1.75
    );

    void step(const std::vector<SteeringCommand>& commands, double dt_s,
              const std::vector<AgentState>& prescribed_states = {});

    const std::vector<AgentState>& states() const noexcept { return states_; }
    const std::vector<AgentParams>& params() const noexcept { return params_; }
    SteeringKind steering_kind() const noexcept { return steering_kind_; }

    std::vector<NeighborInfo> query_neighbors(
        std::size_t agent_index, double sensing_radius_m
    ) const;

private:
    void refresh_metrics();
    void validate_prescribed_state(const AgentState& state) const;

    std::shared_ptr<const nav::NavMesh> nav_mesh_;
    std::vector<AgentState> states_;
    std::vector<AgentParams> params_;
    SteeringKind steering_kind_{SteeringKind::Stub};
    std::unique_ptr<SteeringKernel> steering_;
    SpatialHash spatial_hash_;
    double vertical_tolerance_m_{1.75};
};

}  // namespace gen_crowds::sim
