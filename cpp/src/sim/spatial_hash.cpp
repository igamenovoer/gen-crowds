#include "gen_crowds/sim/spatial_hash.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gen_crowds::sim {

std::int64_t SpatialHash::pack_cell(std::int32_t cx, std::int32_t cy) noexcept {
    const auto ux = static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx));
    const auto uy = static_cast<std::uint64_t>(static_cast<std::uint32_t>(cy));
    return static_cast<std::int64_t>((ux << 32) | uy);
}

void SpatialHash::rebuild(const std::vector<AgentState>& agents, double cell_size_m) {
    cell_size_m_ = cell_size_m > 1e-6 ? cell_size_m : 4.0;
    cells_.clear();
    for (std::size_t i = 0; i < agents.size(); ++i) {
        const auto cx = static_cast<std::int32_t>(std::floor(agents[i].position.x / cell_size_m_));
        const auto cy = static_cast<std::int32_t>(std::floor(agents[i].position.y / cell_size_m_));
        cells_[pack_cell(cx, cy)].push_back(i);
    }
}

std::vector<NeighborInfo> SpatialHash::query_neighbors(
    const std::vector<AgentState>& agents,
    const std::vector<AgentParams>& params,
    std::size_t self_index,
    double sensing_radius_m,
    double vertical_tolerance_m
) const {
    std::vector<NeighborInfo> result;
    if (self_index >= agents.size() || sensing_radius_m <= 0.0) {
        return result;
    }

    const auto& self = agents[self_index];
    const auto min_cx = static_cast<std::int32_t>(
        std::floor((self.position.x - sensing_radius_m) / cell_size_m_)
    );
    const auto max_cx = static_cast<std::int32_t>(
        std::floor((self.position.x + sensing_radius_m) / cell_size_m_)
    );
    const auto min_cy = static_cast<std::int32_t>(
        std::floor((self.position.y - sensing_radius_m) / cell_size_m_)
    );
    const auto max_cy = static_cast<std::int32_t>(
        std::floor((self.position.y + sensing_radius_m) / cell_size_m_)
    );

    const double radius_sq = sensing_radius_m * sensing_radius_m;
    for (std::int32_t cx = min_cx; cx <= max_cx; ++cx) {
        for (std::int32_t cy = min_cy; cy <= max_cy; ++cy) {
            const auto it = cells_.find(pack_cell(cx, cy));
            if (it == cells_.end()) {
                continue;
            }
            for (const std::size_t other_idx : it->second) {
                if (other_idx == self_index) {
                    continue;
                }
                const auto& other = agents[other_idx];
                if (std::abs(other.position.z - self.position.z) >= vertical_tolerance_m) {
                    continue;
                }
                const double d2 = math::norm_sq(other.position.xy() - self.position.xy());
                if (d2 <= radius_sq) {
                    result.push_back({
                        other_idx,
                        other.id,
                        other.position,
                        other.velocity,
                        other.heading_rad,
                        std::sqrt(d2),
                        params[other_idx].body_radius_m,
                        params[other_idx].planning_radius_m,
                        params[other_idx].is_replay,
                    });
                }
            }
        }
    }

    std::sort(
        result.begin(),
        result.end(),
        [](const NeighborInfo& a, const NeighborInfo& b) {
            if (std::abs(a.distance_m - b.distance_m) > 1e-12) {
                return a.distance_m < b.distance_m;
            }
            return a.id < b.id;
        }
    );
    return result;
}

double SpatialHash::nearest_neighbor_distance(
    const std::vector<AgentState>& agents,
    std::size_t self_index,
    double vertical_tolerance_m
) const {
    double best = std::numeric_limits<double>::infinity();
    if (self_index >= agents.size()) {
        return best;
    }
    const auto& self = agents[self_index];
    for (std::size_t i = 0; i < agents.size(); ++i) {
        if (i == self_index) {
            continue;
        }
        const auto& other = agents[i];
        if (std::abs(other.position.z - self.position.z) >= vertical_tolerance_m) {
            continue;
        }
        const double d = math::distance_2d(self.position.xy(), other.position.xy());
        if (d < best) {
            best = d;
        }
    }
    return best;
}

}  // namespace gen_crowds::sim
