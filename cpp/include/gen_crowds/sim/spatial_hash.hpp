#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "gen_crowds/sim/types.hpp"

namespace gen_crowds::sim {

class SpatialHash {
public:
    void rebuild(const std::vector<AgentState>& agents, double cell_size_m = 4.0);

    std::vector<NeighborInfo> query_neighbors(
        const std::vector<AgentState>& agents,
        const std::vector<AgentParams>& params,
        std::size_t self_index,
        double sensing_radius_m,
        double vertical_tolerance_m
    ) const;

    double nearest_neighbor_distance(
        const std::vector<AgentState>& agents,
        std::size_t self_index,
        double vertical_tolerance_m
    ) const;

private:
    static std::int64_t pack_cell(std::int32_t cx, std::int32_t cy) noexcept;

    double cell_size_m_{4.0};
    std::unordered_map<std::int64_t, std::vector<std::size_t>> cells_;
};

}  // namespace gen_crowds::sim
