#include "gen_crowds/sim/world_stepper.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <unordered_map>
#include <unordered_set>

#include "gen_crowds/nav/clearance.hpp"
#include "gen_crowds/sim/kinematics.hpp"

namespace gen_crowds::sim {

WorldStepper::WorldStepper(
    std::shared_ptr<const nav::NavMesh> nav_mesh,
    std::vector<AgentState> initial_states,
    std::vector<AgentParams> params,
    SteeringKind steering_kind,
    double vertical_tolerance_m
)
    : nav_mesh_(std::move(nav_mesh)),
      states_(std::move(initial_states)),
      params_(std::move(params)),
      steering_kind_(steering_kind),
      steering_(make_steering_kernel(steering_kind)),
      vertical_tolerance_m_(vertical_tolerance_m) {
    if (!nav_mesh_ || nav_mesh_->surface_count() == 0) {
        throw std::invalid_argument("WorldStepper requires a non-empty NavMesh");
    }
    if (states_.size() != params_.size()) {
        throw std::invalid_argument("Agent states and params length mismatch");
    }
    if (!std::isfinite(vertical_tolerance_m_) || vertical_tolerance_m_ <= 0.0) {
        throw std::invalid_argument("vertical_tolerance_m must be positive");
    }

    std::unordered_set<std::string> ids;
    for (std::size_t i = 0; i < states_.size(); ++i) {
        auto& state = states_[i];
        if (state.id.empty() || !ids.insert(state.id).second) {
            throw std::invalid_argument("Agent IDs must be nonempty and unique");
        }
        if (params_[i].is_replay) {
            validate_prescribed_state(state);
            continue;
        }
        const auto located = nav::locate_surface(*nav_mesh_, state.position, state.surface_id);
        state.surface_id = located.surface_id;
        if (located.on_surface) {
            state.position.z = located.elevation_z;
        }
    }
    refresh_metrics();
}

void WorldStepper::validate_prescribed_state(const AgentState& state) const {
    if (state.id.empty() || !std::isfinite(state.position.x) ||
        !std::isfinite(state.position.y) || !std::isfinite(state.position.z) ||
        !std::isfinite(state.velocity.x) || !std::isfinite(state.velocity.y) ||
        !std::isfinite(state.velocity.z) || !std::isfinite(state.heading_rad) ||
        !std::isfinite(state.speed_mps) || state.speed_mps < 0.0 ||
        !nav_mesh_->find_surface_index(state.surface_id).has_value() ||
        (!state.active_portal_id.empty() &&
         !nav_mesh_->find_portal_index(state.active_portal_id).has_value())) {
        throw std::invalid_argument("Invalid prescribed actor state");
    }
}

void WorldStepper::refresh_metrics() {
    spatial_hash_.rebuild(states_);
    for (std::size_t i = 0; i < states_.size(); ++i) {
        auto& state = states_[i];
        if (!state.active_portal_id.empty()) {
            const auto portal_idx = nav_mesh_->find_portal_index(state.active_portal_id);
            if (portal_idx.has_value() &&
                nav_mesh_->portal(*portal_idx).geometry_mode ==
                    nav::PortalGeometryMode::OffMeshLink) {
                const auto& portal = nav_mesh_->portal(*portal_idx);
                const double lateral_offset = math::point_segment_distance_2d(
                    state.position.xy(), portal.from_point.xy(), portal.to_point.xy()
                );
                state.wall_clearance_m = 0.5 * portal.width_m - lateral_offset;
            } else {
                const auto clr = nav::query_clearance(*nav_mesh_, state.position, state.surface_id);
                state.wall_clearance_m = clr.signed_clearance_m;
            }
        } else {
            const auto clr = nav::query_clearance(*nav_mesh_, state.position, state.surface_id);
            state.wall_clearance_m = clr.signed_clearance_m;
        }
        state.nearest_neighbor_dist_m = spatial_hash_.nearest_neighbor_distance(
            states_, i, vertical_tolerance_m_
        );
    }
}

void WorldStepper::step(const std::vector<SteeringCommand>& commands, double dt_s,
                        const std::vector<AgentState>& prescribed_states) {
    if (commands.size() != states_.size()) {
        throw std::invalid_argument("Steering commands length mismatch");
    }
    if (!std::isfinite(dt_s) || dt_s <= 0.0) {
        throw std::invalid_argument("dt_s must be positive and finite");
    }

    std::unordered_map<std::string, const AgentState*> prescribed;
    for (const auto& state : prescribed_states) {
        validate_prescribed_state(state);
        if (!prescribed.emplace(state.id, &state).second) {
            throw std::invalid_argument("Duplicate prescribed actor ID");
        }
    }
    for (std::size_t i = 0; i < states_.size(); ++i) {
        const bool supplied = prescribed.contains(states_[i].id);
        if (supplied != params_[i].is_replay) {
            throw std::invalid_argument("Prescribed state coverage must match replay actors");
        }
        if (supplied) prescribed.erase(states_[i].id);
    }
    if (!prescribed.empty()) throw std::invalid_argument("Unknown prescribed actor ID");
    for (const auto& state : prescribed_states) prescribed.emplace(state.id, &state);

    std::vector<AgentState> next_states = states_;
    for (std::size_t i = 0; i < states_.size(); ++i) {
        const auto& current = states_[i];
        const auto& param = params_[i];
        const auto& cmd = commands[i];
        auto& next = next_states[i];
        if (param.is_replay) {
            next = *prescribed.at(current.id);
            continue;
        }

        const auto neighbors = spatial_hash_.query_neighbors(
            states_, params_, i, param.sensing_radius_m, vertical_tolerance_m_
        );
        const DesiredVelocity desired = steering_->compute(
            current, param, cmd, neighbors, *nav_mesh_, dt_s
        );

        const double prev_z = current.position.z;
        integrate_human_kinematics(next, param, desired, dt_s);
        next.active_portal_id = cmd.active_portal_id;

        bool portal_elevated = false;
        if (!cmd.active_portal_id.empty()) {
            const auto portal_idx = nav_mesh_->find_portal_index(cmd.active_portal_id);
            if (portal_idx.has_value() &&
                nav_mesh_->portal(*portal_idx).geometry_mode ==
                    nav::PortalGeometryMode::OffMeshLink) {
                const auto& portal = nav_mesh_->portal(*portal_idx);
                const bool forward = (current.surface_id == portal.from_surface_id);
                const math::Vec3 a = forward ? portal.from_point : portal.to_point;
                const math::Vec3 b = forward ? portal.to_point : portal.from_point;
                const std::string& dest_surface =
                    forward ? portal.to_surface_id : portal.from_surface_id;
                const math::Vec2 ab = b.xy() - a.xy();
                const double ab_sq = math::norm_sq(ab);
                const double t = ab_sq > 1e-12
                                     ? std::clamp(math::dot(next.position.xy() - a.xy(), ab) / ab_sq, 0.0, 1.0)
                                     : 1.0;
                next.position.z = a.z + t * (b.z - a.z);
                portal_elevated = true;
                if (t >= 1.0 - 1e-6 ||
                    nav::locate_surface(*nav_mesh_, next.position, dest_surface).on_surface) {
                    next.surface_id = dest_surface;
                    next.active_portal_id.clear();
                }
            } else if (portal_idx.has_value()) {
                // OnMeshSeam portal: stay grounded on real ConvexNavSurface BVH, switching surface once inside destination.
                const auto& portal = nav_mesh_->portal(*portal_idx);
                const bool forward = (current.surface_id == portal.from_surface_id);
                const std::string& dest_surface =
                    forward ? portal.to_surface_id : portal.from_surface_id;
                const auto dest_loc =
                    nav::locate_surface(*nav_mesh_, next.position, dest_surface);
                if (dest_loc.on_surface) {
                    next.surface_id = dest_surface;
                    next.position.z = dest_loc.elevation_z;
                    next.active_portal_id.clear();
                    portal_elevated = true;
                }
            }
        }

        if (!portal_elevated) {
            if (!cmd.target_surface_id.empty() && cmd.target_surface_id != next.surface_id) {
                const auto target_loc = nav::locate_surface(
                    *nav_mesh_, next.position, cmd.target_surface_id
                );
                if (target_loc.on_surface) {
                    next.surface_id = target_loc.surface_id;
                    next.position.z = target_loc.elevation_z;
                    portal_elevated = true;
                }
            }
            if (!portal_elevated) {
                const auto loc = nav::locate_surface(*nav_mesh_, next.position, next.surface_id);
                if (loc.on_surface) {
                    next.position.z = loc.elevation_z;
                } else if (steering_kind_ != SteeringKind::Stub && !next.surface_id.empty()) {
                    // Best-effort surface-validity boundary sliding (wall_clearance >= 0.0 m only;
                    // no hard body-radius or pairwise positional snap).
                    const auto clr = nav::query_clearance(*nav_mesh_, next.position, next.surface_id);
                    const math::Vec2 n_in = clr.outward_normal_xy * -1.0;
                    const math::Vec2 tang{-n_in.y, n_in.x};
                    const math::Vec2 step_xy = next.position.xy() - current.position.xy();

                    const math::Vec2 cand_slide =
                        current.position.xy() + tang * math::dot(step_xy, tang);
                    const math::Vec2 cand_clamp_1 = clr.nearest_boundary_xy + n_in * 1e-3;
                    const math::Vec2 cand_clamp_2 = clr.nearest_boundary_xy + n_in * 5e-3;

                    bool slid = false;
                    for (const math::Vec2& cand_xy : {cand_slide, cand_clamp_1, cand_clamp_2}) {
                        const auto cloc = nav::locate_surface(
                            *nav_mesh_, {cand_xy.x, cand_xy.y, current.position.z}, next.surface_id
                        );
                        if (cloc.on_surface) {
                            next.position = {cand_xy.x, cand_xy.y, cloc.elevation_z};
                            slid = true;
                            break;
                        }
                    }
                    if (!slid) {
                        const auto cur_loc =
                            nav::locate_surface(*nav_mesh_, current.position, next.surface_id);
                        if (cur_loc.on_surface) {
                            next.position = {
                                current.position.x, current.position.y, cur_loc.elevation_z
                            };
                        }
                    }
                    next.velocity.x = (next.position.x - current.position.x) / dt_s;
                    next.velocity.y = (next.position.y - current.position.y) / dt_s;
                    next.speed_mps = math::norm(next.velocity.xy());
                }
            }
        }
        next.velocity.z = (next.position.z - prev_z) / dt_s;
    }

    states_ = std::move(next_states);
    refresh_metrics();
}

std::vector<NeighborInfo> WorldStepper::query_neighbors(
    std::size_t agent_index, double sensing_radius_m
) const {
    return spatial_hash_.query_neighbors(
        states_, params_, agent_index, sensing_radius_m, vertical_tolerance_m_
    );
}

}  // namespace gen_crowds::sim
