#include "gen_crowds/sim/steering.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "gen_crowds/nav/bvh.hpp"
#include "gen_crowds/nav/clearance.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"

namespace gen_crowds::sim {
namespace {

constexpr double kEps = 1e-9;

constexpr double det2d(const math::Vec2& a, const math::Vec2& b) noexcept {
    return a.x * b.y - a.y * b.x;
}

math::Vec2 clamp_norm(const math::Vec2& v, double max_len) noexcept {
    const double n2 = math::norm_sq(v);
    if (n2 <= max_len * max_len) {
        return v;
    }
    const double n = std::sqrt(n2);
    return n > kEps ? (v * (max_len / n)) : math::Vec2{0.0, 0.0};
}

math::Vec2 compute_preferred_velocity(
    const AgentState& state, const AgentParams& params, const SteeringCommand& command
) noexcept {
    if (!command.active_move) {
        return {0.0, 0.0};
    }
    const math::Vec2 to_target = command.target_xyz.xy() - state.position.xy();
    const double dist = math::norm(to_target);
    if (dist <= 1e-6) {
        return {0.0, 0.0};
    }
    const math::Vec2 dir = to_target / dist;
    const double braking_cap = std::sqrt(2.0 * std::max(params.max_decel_mps2, 1e-6) * dist);
    const double speed = std::clamp(
        std::min(command.preferred_speed_mps, braking_cap),
        0.0,
        params.max_speed_mps
    );
    return dir * speed;
}

bool is_active_off_mesh_portal(const SteeringCommand& command, const nav::NavMesh& nav_mesh) noexcept {
    if (command.active_portal_id.empty()) {
        return false;
    }
    const auto portal_idx = nav_mesh.find_portal_index(command.active_portal_id);
    if (!portal_idx.has_value()) {
        return false;
    }
    return nav_mesh.portal(*portal_idx).geometry_mode == nav::PortalGeometryMode::OffMeshLink;
}

bool is_active_seam_opening(
    const SteeringCommand& command,
    const nav::NavMesh& nav_mesh,
    const math::Vec2& wall_closest_xy,
    double extra_margin_m
) noexcept {
    if (command.active_portal_id.empty()) {
        return false;
    }
    const auto portal_idx = nav_mesh.find_portal_index(command.active_portal_id);
    if (!portal_idx.has_value()) {
        return false;
    }
    const auto& portal = nav_mesh.portal(*portal_idx);
    if (portal.geometry_mode != nav::PortalGeometryMode::OnMeshSeam) {
        return false;
    }
    const double half_open = 0.5 * portal.width_m + extra_margin_m;
    return math::distance_2d(wall_closest_xy, portal.from_point.xy()) <= half_open ||
           math::distance_2d(wall_closest_xy, portal.to_point.xy()) <= half_open;
}

DesiredVelocity finalize_desired_velocity(
    const math::Vec2& v_des_raw,
    const AgentParams& params,
    const SteeringCommand& command,
    double speed_heading_threshold = 0.08
) noexcept {
    DesiredVelocity out;
    math::Vec2 v_des = v_des_raw;
    if (!std::isfinite(v_des.x) || !std::isfinite(v_des.y)) {
        v_des = {0.0, 0.0};
    }
    v_des = clamp_norm(v_des, params.max_speed_mps);
    out.velocity_xy = v_des;

    const double speed = math::norm(v_des);
    if (speed > speed_heading_threshold) {
        out.desired_heading_rad = std::atan2(v_des.y, v_des.x);
        out.has_desired_heading = true;
    } else if (command.has_gaze_target) {
        const math::Vec2 to_gaze = command.gaze_target_xyz.xy();
        // Gaze heading requires agent position; caller handles fallback when stopped.
        (void)to_gaze;
    }
    return out;
}

void apply_gaze_if_needed(
    DesiredVelocity& out, const AgentState& state, const SteeringCommand& command
) noexcept {
    if (!out.has_desired_heading && command.has_gaze_target) {
        const math::Vec2 to_gaze = command.gaze_target_xyz.xy() - state.position.xy();
        if (math::norm(to_gaze) > 1e-6) {
            out.desired_heading_rad = std::atan2(to_gaze.y, to_gaze.x);
            out.has_desired_heading = true;
        }
    }
}

struct OrcaLine {
    math::Vec2 point{};
    math::Vec2 direction{};
};

bool linear_program_1(
    const std::vector<OrcaLine>& lines,
    std::size_t line_no,
    double radius,
    const math::Vec2& opt_vel,
    bool direction_opt,
    math::Vec2& result
) noexcept {
    const double dot_product = math::dot(lines[line_no].point, lines[line_no].direction);
    const double discriminant =
        dot_product * dot_product + radius * radius - math::norm_sq(lines[line_no].point);
    if (discriminant < 0.0) {
        return false;
    }

    const double sqrt_disc = std::sqrt(discriminant);
    double t_left = -dot_product - sqrt_disc;
    double t_right = -dot_product + sqrt_disc;

    for (std::size_t i = 0; i < line_no; ++i) {
        const double denom = det2d(lines[line_no].direction, lines[i].direction);
        const double numer = det2d(lines[i].direction, lines[line_no].point - lines[i].point);

        if (std::abs(denom) <= kEps) {
            if (numer < 0.0) {
                return false;
            }
            continue;
        }

        const double t = numer / denom;
        if (denom >= 0.0) {
            t_right = std::min(t_right, t);
        } else {
            t_left = std::max(t_left, t);
        }
        if (t_left > t_right) {
            return false;
        }
    }

    if (direction_opt) {
        if (math::dot(opt_vel, lines[line_no].direction) > 0.0) {
            result = lines[line_no].point + lines[line_no].direction * t_right;
        } else {
            result = lines[line_no].point + lines[line_no].direction * t_left;
        }
    } else {
        const double t = std::clamp(
            math::dot(lines[line_no].direction, opt_vel - lines[line_no].point), t_left, t_right
        );
        result = lines[line_no].point + lines[line_no].direction * t;
    }
    return true;
}

std::size_t linear_program_2(
    const std::vector<OrcaLine>& lines,
    double radius,
    const math::Vec2& opt_vel,
    bool direction_opt,
    math::Vec2& result
) noexcept {
    if (direction_opt) {
        result = opt_vel * radius;
    } else if (math::norm_sq(opt_vel) > radius * radius) {
        result = math::normalized_or_zero(opt_vel) * radius;
    } else {
        result = opt_vel;
    }

    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (det2d(lines[i].direction, lines[i].point - result) > 0.0) {
            const math::Vec2 temp_result = result;
            if (!linear_program_1(lines, i, radius, opt_vel, direction_opt, result)) {
                result = temp_result;
                return i;
            }
        }
    }
    return lines.size();
}

void linear_program_3(
    const std::vector<OrcaLine>& lines,
    std::size_t num_obst_lines,
    std::size_t begin_line,
    double radius,
    math::Vec2& result
) {
    double distance = 0.0;
    std::vector<OrcaLine> proj_lines;
    proj_lines.reserve(lines.size());

    for (std::size_t i = begin_line; i < lines.size(); ++i) {
        if (det2d(lines[i].direction, lines[i].point - result) > distance) {
            proj_lines.assign(lines.begin(), lines.begin() + static_cast<std::ptrdiff_t>(num_obst_lines));

            for (std::size_t j = num_obst_lines; j < i; ++j) {
                OrcaLine line;
                const double determinant = det2d(lines[i].direction, lines[j].direction);
                if (std::abs(determinant) <= kEps) {
                    if (math::dot(lines[i].direction, lines[j].direction) > 0.0) {
                        continue;
                    }
                    line.point = (lines[i].point + lines[j].point) * 0.5;
                } else {
                    line.point = lines[i].point +
                                 lines[i].direction *
                                     (det2d(lines[j].direction, lines[i].point - lines[j].point) /
                                      determinant);
                }
                line.direction = math::normalized_or_zero(lines[j].direction - lines[i].direction);
                if (math::norm_sq(line.direction) > 0.5) {
                    proj_lines.push_back(line);
                }
            }

            const math::Vec2 temp_result = result;
            const math::Vec2 opt_dir{-lines[i].direction.y, lines[i].direction.x};
            if (linear_program_2(proj_lines, radius, opt_dir, true, result) < proj_lines.size()) {
                result = temp_result;
            }
            distance = det2d(lines[i].direction, lines[i].point - result);
        }
    }
}

}  // namespace

DesiredVelocity StubSteeringKernel::compute(
    const AgentState& state,
    const AgentParams& params,
    const SteeringCommand& command,
    const std::vector<NeighborInfo>& neighbors,
    const nav::NavMesh& nav_mesh,
    double dt_s
) const {
    (void)neighbors;
    (void)nav_mesh;
    (void)dt_s;

    DesiredVelocity out;
    const math::Vec2 v_pref = compute_preferred_velocity(state, params, command);
    if (math::norm_sq(v_pref) > 1e-12) {
        out.velocity_xy = v_pref;
        out.desired_heading_rad = std::atan2(v_pref.y, v_pref.x);
        out.has_desired_heading = true;
        return out;
    }
    apply_gaze_if_needed(out, state, command);
    return out;
}

DesiredVelocity PowerLawSteeringKernel::compute(
    const AgentState& state,
    const AgentParams& params,
    const SteeringCommand& command,
    const std::vector<NeighborInfo>& neighbors,
    const nav::NavMesh& nav_mesh,
    double dt_s
) const {
    (void)dt_s;

    const math::Vec2 p_i = state.position.xy();
    const math::Vec2 v_cur = state.velocity.xy();
    const math::Vec2 v_pref = compute_preferred_velocity(state, params, command);
    const double pref_speed = math::norm(v_pref);

    // Evaluate TTC using a blend of current and preferred velocity so avatars starting from
    // rest still anticipate imminent collisions immediately without waiting to accelerate first.
    const math::Vec2 v_eval =
        (math::norm(v_cur) > 0.20) ? v_cur : (v_cur * 0.5 + v_pref * 0.5);

    constexpr double kPowerK = 1.5;
    constexpr double kTau0 = 3.0;
    constexpr double kTauMax = 3.5;
    constexpr double kTauGoal = 0.45;
    constexpr double kMaxPairForce = 6.0;
    constexpr double kMaxWallForce = 5.0;
    constexpr double kMaxTotalAvoidForce = 8.0;

    math::Vec2 f_avoid{0.0, 0.0};

    // 1. Best-effort Karamouzas TTC anticipatory neighbor forces.
    for (const auto& nb : neighbors) {
        const math::Vec2 x = nb.position.xy() - p_i;
        const double dist = math::norm(x);
        const double r_body = params.body_radius_m + nb.body_radius_m;
        const double r_plan = std::max(r_body, params.planning_radius_m + nb.planning_radius_m);

        // Adaptive effective radius: target r_plan when space permits, compress smoothly toward r_body.
        const double r_eff =
            (dist < r_plan + 0.02) ? std::clamp(dist - 0.02, r_body, r_plan) : r_plan;

        math::Vec2 f_ij{0.0, 0.0};

        // Soft bounded personal-space / overlap cushion (no hard positional jump).
        if (dist < r_body) {
            math::Vec2 away =
                (dist > 1e-6) ? (x * (-1.0 / dist))
                              : math::Vec2{std::cos(state.heading_rad + 1.57079632679),
                                           std::sin(state.heading_rad + 1.57079632679)};
            const double pen_frac = (r_body - dist) / std::max(r_body, 1e-3);
            f_ij = f_ij + away * (4.5 * (0.25 + pen_frac));
        } else if (dist < r_plan && command.active_move) {
            const math::Vec2 away = x * (-1.0 / dist);
            const double frac = (r_plan - dist) / std::max(r_plan - r_body, 1e-3);
            f_ij = f_ij + away * (1.2 * frac);
        }

        // Anticipatory TTC energy gradient.
        const math::Vec2 v_j = nb.velocity.xy();
        const math::Vec2 v_rel = v_eval - v_j;
        const double a = math::norm_sq(v_rel);
        const double b = math::dot(x, v_rel);
        const double c = dist * dist - r_eff * r_eff;

        if (a > 1e-8 && b > 0.0 && c > 0.0) {
            const double disc = b * b - a * c;
            if (disc > 0.0) {
                const double sqrt_disc = std::sqrt(disc);
                const double tau_raw = (b - sqrt_disc) / a;
                if (tau_raw > 0.0 && tau_raw <= kTauMax) {
                    const double tau = std::max(tau_raw, 0.10);
                    const double denom = std::max(sqrt_disc, 0.08);
                    const double exp_term = std::exp(-tau / kTau0);
                    const double coeff =
                        (kPowerK * exp_term / (tau * denom)) * (2.0 / tau + 1.0 / kTau0);
                    // -(x - v_rel * tau) points away from future collision contact.
                    math::Vec2 grad_push = (v_rel * tau - x) * coeff;

                    // Deterministic right-hand symmetry break for exact collinear head-on courses.
                    const double rel_speed = std::sqrt(a);
                    const double sin_angle = std::abs(det2d(x, v_rel)) / (dist * rel_speed);
                    if (sin_angle < 0.15) {
                        const math::Vec2 fwd =
                            (pref_speed > 1e-4) ? (v_pref / pref_speed) : (v_rel / rel_speed);
                        const math::Vec2 right_hand{fwd.y, -fwd.x};
                        const double sym_weight = (0.15 - sin_angle) / 0.15;
                        const double lateral_mag =
                            std::clamp(math::norm(grad_push) * 0.55, 0.6, 3.2) * sym_weight;
                        grad_push = grad_push + right_hand * lateral_mag;
                    }
                    f_ij = f_ij + grad_push;
                }
            }
        }

        // Attenuate neighbor deflection slightly when avatar is intentionally holding a spot,
        // unless another avatar directly intrudes on its body envelope.
        if (!command.active_move && dist >= r_body) {
            f_ij = f_ij * 0.15;
        }
        f_avoid = f_avoid + clamp_norm(f_ij, kMaxPairForce);
    }

    // 2. Best-effort smooth local wall repulsion via SurfaceData::boundary_bvh.
    if (!is_active_off_mesh_portal(command, nav_mesh) && !state.surface_id.empty()) {
        const auto surf_idx = nav_mesh.find_surface_index(state.surface_id);
        if (surf_idx.has_value()) {
            const auto& surf = nav_mesh.surface(*surf_idx);
            const double wall_influence = params.planning_radius_m + 0.30;
            const double sense_r = std::max(1.5, wall_influence + 0.40);
            const nav::Aabb2D box{p_i.x - sense_r, p_i.y - sense_r, p_i.x + sense_r, p_i.y + sense_r};

            math::Vec2 f_wall{0.0, 0.0};
            surf.boundary_bvh.query_aabb(box, 1e-6, [&](std::uint32_t edge_idx) {
                const auto& edge = surf.boundary_edges[edge_idx];
                const math::Vec2 closest =
                    math::closest_point_on_segment_2d(p_i, edge.a.xy(), edge.b.xy());
                if (is_active_seam_opening(command, nav_mesh, closest, params.planning_radius_m)) {
                    return;
                }
                const math::Vec2 from_wall = p_i - closest;
                const double d = math::norm(from_wall);
                if (d >= wall_influence) {
                    return;
                }
                math::Vec2 n_in = edge.outward_normal_xy * -1.0;
                if (d > 1e-6 && math::dot(from_wall, edge.outward_normal_xy) <= 0.0) {
                    n_in = from_wall / d;
                }
                const double frac = (wall_influence - d) / std::max(wall_influence, 1e-3);
                double mag = 3.2 * frac * frac;
                const double into_wall = math::dot(v_eval, edge.outward_normal_xy);
                if (into_wall > 0.0) {
                    mag += 1.8 * into_wall * frac;
                }
                f_wall = f_wall + n_in * mag;
            });

            if (!command.active_move) {
                f_wall = f_wall * 0.10;
            } else if (pref_speed > 0.05) {
                // Prevent opposing doorway jamb corners from forming a false backward barrier
                // when the walkable floor directly ahead along v_pref is open.
                const math::Vec2 fwd = v_pref / pref_speed;
                const double probe_dist = std::min(
                    0.35, std::max(0.15, math::distance_2d(p_i, command.target_xyz.xy()))
                );
                const math::Vec3 probe{
                    p_i.x + fwd.x * probe_dist, p_i.y + fwd.y * probe_dist, state.position.z
                };
                if (nav::locate_surface(nav_mesh, probe, state.surface_id).on_surface) {
                    const double fwd_comp = math::dot(f_wall, fwd);
                    const double max_brake = 0.35 * (pref_speed / kTauGoal);
                    if (fwd_comp < -max_brake) {
                        f_wall = f_wall + fwd * (-max_brake - fwd_comp);
                    }
                }
            }
            f_avoid = f_avoid + clamp_norm(f_wall, kMaxWallForce);
        }
    }

    f_avoid = clamp_norm(f_avoid, kMaxTotalAvoidForce);
    const math::Vec2 v_des = v_pref + f_avoid * kTauGoal;
    DesiredVelocity out = finalize_desired_velocity(v_des, params, command, 0.08);
    if (!out.has_desired_heading && command.active_move && pref_speed > 1e-4) {
        out.desired_heading_rad = std::atan2(v_pref.y, v_pref.x);
        out.has_desired_heading = true;
    }
    apply_gaze_if_needed(out, state, command);
    return out;
}

DesiredVelocity OrcaSteeringKernel::compute(
    const AgentState& state,
    const AgentParams& params,
    const SteeringCommand& command,
    const std::vector<NeighborInfo>& neighbors,
    const nav::NavMesh& nav_mesh,
    double dt_s
) const {
    const math::Vec2 p_i = state.position.xy();
    const math::Vec2 v_i = state.velocity.xy();
    math::Vec2 v_pref = compute_preferred_velocity(state, params, command);
    const double pref_speed = math::norm(v_pref);

    const double safe_dt = std::max(dt_s, 1e-3);
    constexpr double kTauAgent = 2.5;
    constexpr double kTauObst = 1.0;
    const double inv_tau_agent = 1.0 / kTauAgent;
    const double inv_tau_obst = 1.0 / kTauObst;
    const double inv_resolve = std::min(1.0 / safe_dt, 6.0);

    std::vector<OrcaLine> lines;
    lines.reserve(neighbors.size() + 16);

    // 1. Soft static obstacle half-planes from SurfaceData::boundary_bvh.
    if (!is_active_off_mesh_portal(command, nav_mesh) && !state.surface_id.empty()) {
        const auto surf_idx = nav_mesh.find_surface_index(state.surface_id);
        if (surf_idx.has_value()) {
            const auto& surf = nav_mesh.surface(*surf_idx);
            const double wall_range = params.planning_radius_m + kTauObst * params.max_speed_mps;
            const nav::Aabb2D box{
                p_i.x - wall_range, p_i.y - wall_range, p_i.x + wall_range, p_i.y + wall_range
            };
            const bool forward_open = [&]() {
                if (!command.active_move || pref_speed <= 0.05) {
                    return false;
                }
                const math::Vec2 fwd = v_pref / pref_speed;
                const double probe_dist = std::min(
                    0.35, std::max(0.15, math::distance_2d(p_i, command.target_xyz.xy()))
                );
                const math::Vec3 probe{
                    p_i.x + fwd.x * probe_dist, p_i.y + fwd.y * probe_dist, state.position.z
                };
                return nav::locate_surface(nav_mesh, probe, state.surface_id).on_surface;
            }();
            const math::Vec2 fwd_dir =
                (pref_speed > 0.05) ? (v_pref / pref_speed) : math::Vec2{0.0, 0.0};

            surf.boundary_bvh.query_aabb(box, 1e-6, [&](std::uint32_t edge_idx) {
                const auto& edge = surf.boundary_edges[edge_idx];
                const math::Vec2 closest =
                    math::closest_point_on_segment_2d(p_i, edge.a.xy(), edge.b.xy());
                if (is_active_seam_opening(command, nav_mesh, closest, params.planning_radius_m)) {
                    return;
                }
                const math::Vec2 from_wall = p_i - closest;
                const double d = math::norm(from_wall);
                if (d > params.planning_radius_m + 0.65) {
                    return;
                }
                math::Vec2 n_in = edge.outward_normal_xy * -1.0;
                if (d > 1e-6 && math::dot(from_wall, edge.outward_normal_xy) <= 0.0) {
                    n_in = from_wall / d;
                }
                if (math::norm_sq(n_in) <= 0.5) {
                    return;
                }
                // Adaptive margin: never forcibly shove an avatar off a wall-adjacent goal mark,
                // and relax backward jamb-corner push when the forward opening is on-surface.
                double r_wall = std::min(params.planning_radius_m, std::max(0.02, d - 0.01));
                if (forward_open && math::dot(n_in, fwd_dir) < -0.20) {
                    r_wall = std::min(r_wall, std::max(0.02, d * 0.25));
                }
                OrcaLine line;
                line.direction = {n_in.y, -n_in.x};
                line.point = n_in * ((r_wall - d) * inv_tau_obst);
                lines.push_back(line);
            });
        }
    }

    const std::size_t num_obst_lines = lines.size();

    // Small deterministic right-hand bias on v_pref only when a neighbor lies directly head-on.
    if (pref_speed > 0.05) {
        const math::Vec2 fwd = v_pref / pref_speed;
        bool collinear_head_on = false;
        for (const auto& nb : neighbors) {
            const math::Vec2 rel_p = nb.position.xy() - p_i;
            const double d = math::norm(rel_p);
            if (d <= 1e-6 || d > 5.0) {
                continue;
            }
            const math::Vec2 rel_v = v_pref - nb.velocity.xy();
            const double rel_s = math::norm(rel_v);
            if (rel_s > 0.05 && math::dot(rel_p, rel_v) > 0.0 &&
                std::abs(det2d(rel_p, rel_v)) < 0.12 * d * rel_s) {
                collinear_head_on = true;
                break;
            }
        }
        if (collinear_head_on) {
            constexpr double kBiasAngle = -0.04;  // slight clockwise (right-hand) preference
            const double cs = std::cos(kBiasAngle);
            const double sn = std::sin(kBiasAngle);
            v_pref = {v_pref.x * cs - v_pref.y * sn, v_pref.x * sn + v_pref.y * cs};
            (void)fwd;
        }
    }

    // 2. Reciprocal agent ORCA half-planes.
    for (const auto& nb : neighbors) {
        const math::Vec2 rel_p = nb.position.xy() - p_i;
        const math::Vec2 v_j = nb.velocity.xy();
        const math::Vec2 rel_v = v_i - v_j;
        const double dist_sq = math::norm_sq(rel_p);
        const double dist = std::sqrt(dist_sq);

        const double r_body = params.body_radius_m + nb.body_radius_m;
        const double r_plan = std::max(r_body, params.planning_radius_m + nb.planning_radius_m);
        const double combined_r = std::min(r_plan, std::max(r_body, 0.98 * dist));
        const double combined_r_sq = combined_r * combined_r;

        OrcaLine line;
        math::Vec2 u{};

        if (dist_sq > combined_r_sq) {
            const math::Vec2 w = rel_v - rel_p * inv_tau_agent;
            const double w_len_sq = math::norm_sq(w);
            const double dot_prod = math::dot(w, rel_p);

            if (dot_prod < 0.0 && dot_prod * dot_prod > combined_r_sq * w_len_sq) {
                const double w_len = std::sqrt(w_len_sq);
                const math::Vec2 unit_w =
                    (w_len > kEps) ? (w / w_len) : math::normalized_or_zero(rel_p * -1.0);
                line.direction = {unit_w.y, -unit_w.x};
                u = unit_w * (combined_r * inv_tau_agent - w_len);
            } else {
                const double leg = std::sqrt(std::max(0.0, dist_sq - combined_r_sq));
                if (det2d(rel_p, w) > 0.0) {
                    line.direction = {
                        (rel_p.x * leg - rel_p.y * combined_r) / dist_sq,
                        (rel_p.x * combined_r + rel_p.y * leg) / dist_sq,
                    };
                } else {
                    line.direction = {
                        -(rel_p.x * leg + rel_p.y * combined_r) / dist_sq,
                        -(-rel_p.x * combined_r + rel_p.y * leg) / dist_sq,
                    };
                }
                const double dot_prod2 = math::dot(rel_v, line.direction);
                u = line.direction * dot_prod2 - rel_v;
            }
        } else {
            // Current overlap: gentle bounded resolution velocity (best-effort, no violent jump).
            const math::Vec2 w = rel_v - rel_p * inv_resolve;
            const double w_len = math::norm(w);
            math::Vec2 unit_w = (w_len > kEps) ? (w / w_len) : math::Vec2{0.0, 0.0};
            if (math::norm_sq(unit_w) < 0.5) {
                unit_w = (dist > 1e-6) ? (rel_p * (-1.0 / dist))
                                       : math::Vec2{std::cos(state.heading_rad + 1.57079632679),
                                                    std::sin(state.heading_rad + 1.57079632679)};
            }
            line.direction = {unit_w.y, -unit_w.x};
            u = unit_w * (combined_r * inv_resolve - w_len);
        }

        // Reciprocal 0.5 share for moving pairs; 1.0 share when steering around stationary avatars.
        double share = 0.5;
        if (nb.is_replay) {
            share = 1.0;
        } else if (!command.active_move && dist >= r_body) {
            share = 0.15;
        } else if (command.active_move && math::norm(v_j) < 0.05) {
            share = 1.0;
        }
        line.point = v_i + u * share;
        lines.push_back(line);
    }

    math::Vec2 new_vel = v_pref;
    const std::size_t line_fail =
        linear_program_2(lines, params.max_speed_mps, v_pref, false, new_vel);
    if (line_fail < lines.size()) {
        // Over-constrained: solve best-effort minimum-violation projection (RVO2 LP3).
        linear_program_3(lines, num_obst_lines, line_fail, params.max_speed_mps, new_vel);
    }

    DesiredVelocity out = finalize_desired_velocity(new_vel, params, command, 0.08);
    if (!out.has_desired_heading && command.active_move && pref_speed > 1e-4) {
        out.desired_heading_rad = std::atan2(v_pref.y, v_pref.x);
        out.has_desired_heading = true;
    }
    apply_gaze_if_needed(out, state, command);
    return out;
}

std::unique_ptr<SteeringKernel> make_steering_kernel(SteeringKind kind) {
    switch (kind) {
        case SteeringKind::Stub:
            return std::make_unique<StubSteeringKernel>();
        case SteeringKind::PowerLaw:
            return std::make_unique<PowerLawSteeringKernel>();
        case SteeringKind::Orca:
            return std::make_unique<OrcaSteeringKernel>();
    }
    throw NotImplementedError("Unsupported steering backend");
}

}  // namespace gen_crowds::sim
