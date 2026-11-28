#pragma once

#include "gen_crowds/sim/steering.hpp"
#include "gen_crowds/sim/types.hpp"

namespace gen_crowds::sim {

void integrate_human_kinematics(
    AgentState& state,
    const AgentParams& params,
    const DesiredVelocity& desired,
    double dt_s
);

}  // namespace gen_crowds::sim
