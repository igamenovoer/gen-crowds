#include "gen_crowds/nav/pathfinder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gen_crowds/nav/clearance.hpp"

namespace gen_crowds::nav {
namespace {

constexpr double kClearanceEps = 2e-3;
constexpr double kOffMeshPortalBias = 0.05;

double tri_area2(const math::Vec2& a, const math::Vec2& b, const math::Vec2& c) noexcept {
    return math::cross_z(b - a, c - a);
}

math::Vec3 lerp_vec3(const math::Vec3& a, const math::Vec3& b, double t) noexcept {
    return a + (b - a) * t;
}

math::Vec2 lerp_vec2(const math::Vec2& a, const math::Vec2& b, double t) noexcept {
    return a + (b - a) * t;
}

math::Vec3 polygon_centroid(const SurfaceData& surf, const ConvexPolygon& poly) noexcept {
    math::Vec3 acc{0.0, 0.0, 0.0};
    for (const std::int32_t vi : poly.vertex_indices) {
        acc = acc + surf.vertices[static_cast<std::size_t>(vi)];
    }
    const double inv = poly.vertex_indices.empty()
                           ? 0.0
                           : (1.0 / static_cast<double>(poly.vertex_indices.size()));
    return acc * inv;
}

bool find_shared_edge_index(
    const ConvexPolygon& poly, std::int32_t neighbor_poly_index, std::size_t& out_edge_idx
) noexcept {
    for (std::size_t e = 0; e < poly.neighbors.size(); ++e) {
        if (poly.neighbors[e] == neighbor_poly_index) {
            out_edge_idx = e;
            return true;
        }
    }
    return false;
}

struct EdgePassInfo {
    bool passable{false};
    math::Vec3 safe_point{};
    double safe_t{0.5};
    std::optional<std::size_t> bottleneck_index;
};

EdgePassInfo evaluate_shared_edge(
    const NavMesh& mesh,
    const SurfaceData& surf,
    std::size_t surface_index,
    std::size_t poly_u_idx,
    std::size_t edge_idx,
    std::size_t poly_v_idx,
    double planning_radius_m,
    std::string_view role,
    const std::vector<std::size_t>& surface_bottlenecks
) {
    EdgePassInfo info;
    const auto& poly_u = surf.polygons[poly_u_idx];
    const auto& poly_v = surf.polygons[poly_v_idx];
    const std::size_t n = poly_u.vertex_indices.size();
    const std::int32_t vi_a = poly_u.vertex_indices[edge_idx];
    const std::int32_t vi_b = poly_u.vertex_indices[(edge_idx + 1) % n];
    const math::Vec3& va = surf.vertices[static_cast<std::size_t>(vi_a)];
    const math::Vec3& vb = surf.vertices[static_cast<std::size_t>(vi_b)];

    const double len = math::distance_2d(va.xy(), vb.xy());
    if (len <= 1e-9) {
        return info;
    }

    double t_best = 0.5;
    math::Vec3 p_best = (va + vb) * 0.5;

    if (planning_radius_m > 0.0) {
        const double ca = surf.vertex_clearances_m[static_cast<std::size_t>(vi_a)];
        const double cb = surf.vertex_clearances_m[static_cast<std::size_t>(vi_b)];
        const double t_min = std::max(0.0, (planning_radius_m - ca) / len);
        const double t_max = std::min(1.0, 1.0 - (planning_radius_m - cb) / len);
        if (t_min > t_max + 1e-4) {
            return info;
        }
        const double t_lo = std::clamp(std::min(t_min, t_max), 0.0, 1.0);
        const double t_hi = std::clamp(std::max(t_min, t_max), 0.0, 1.0);
        const std::array<double, 3> candidates = {
            0.5 * (t_lo + t_hi),
            t_lo + 0.25 * (t_hi - t_lo),
            t_lo + 0.75 * (t_hi - t_lo),
        };
        double best_clr = -std::numeric_limits<double>::infinity();
        for (const double tc : candidates) {
            const math::Vec3 pt = lerp_vec3(va, vb, tc);
            const auto clr = query_clearance(mesh, pt, surf.id);
            if (clr.inside && clr.signed_clearance_m > best_clr) {
                best_clr = clr.signed_clearance_m;
                t_best = tc;
                p_best = {pt.x, pt.y, clr.elevation_z};
            }
        }
        if (best_clr < planning_radius_m - kClearanceEps) {
            return info;
        }
    }

    // Check any registered Bottleneck crossing or coinciding with this shared edge.
    if (!surface_bottlenecks.empty()) {
        const math::Vec2 cu = polygon_centroid(surf, poly_u).xy();
        const math::Vec2 cv = polygon_centroid(surf, poly_v).xy();
        for (const std::size_t bn_idx : surface_bottlenecks) {
            const auto& bn = mesh.bottleneck(bn_idx);
            if (bn.surface_index != surface_index) {
                continue;
            }
            const math::Vec2 b0 = bn.cross_section[0].xy();
            const math::Vec2 b1 = bn.cross_section[1].xy();
            const math::Vec2 b_mid = (b0 + b1) * 0.5;
            const bool centroid_crosses = math::segments_intersect_2d(cu, cv, b0, b1, 1e-6);
            const bool edge_near_cross =
                math::segments_intersect_2d(va.xy(), vb.xy(), b0, b1, 1e-4) ||
                (math::point_segment_distance_2d(p_best.xy(), b0, b1) <= 0.15 &&
                 math::distance_2d(p_best.xy(), b_mid) <= std::max(0.25, 0.75 * bn.width_m));
            if (centroid_crosses || edge_near_cross) {
                if (!bn.allowed || !bn.role_permitted(role)) {
                    return info;
                }
                if (planning_radius_m > 0.0 && bn.width_m < 2.0 * planning_radius_m - kClearanceEps) {
                    return info;
                }
                info.bottleneck_index = bn_idx;
                break;
            }
        }
    }

    info.passable = true;
    info.safe_point = p_best;
    info.safe_t = t_best;
    return info;
}

struct PortalFunnelEdge {
    math::Vec2 left{};
    math::Vec2 right{};
};

std::vector<math::Vec2> run_simple_stupid_funnel_2d(
    const math::Vec2& start_xy,
    const math::Vec2& goal_xy,
    const std::vector<PortalFunnelEdge>& portals
) {
    std::vector<PortalFunnelEdge> seq;
    seq.reserve(portals.size() + 2);
    seq.push_back({start_xy, start_xy});
    for (const auto& p : portals) {
        seq.push_back(p);
    }
    seq.push_back({goal_xy, goal_xy});

    std::vector<math::Vec2> out;
    out.push_back(start_xy);

    math::Vec2 apex = start_xy;
    math::Vec2 portal_left = start_xy;
    math::Vec2 portal_right = start_xy;
    std::size_t apex_idx = 0;
    std::size_t left_idx = 0;
    std::size_t right_idx = 0;

    for (std::size_t i = 1; i < seq.size(); ++i) {
        const math::Vec2 left = seq[i].left;
        const math::Vec2 right = seq[i].right;

        // Update right vertex.
        if (tri_area2(apex, portal_right, right) >= -1e-12) {
            if (math::distance_2d(apex, portal_right) <= 1e-12 ||
                tri_area2(apex, portal_left, right) < 0.0) {
                portal_right = right;
                right_idx = i;
            } else {
                // Right crossed over left: emit left as waypoint and restart from left_idx.
                if (math::distance_2d(out.back(), portal_left) > 1e-6) {
                    out.push_back(portal_left);
                }
                apex = portal_left;
                apex_idx = left_idx;
                portal_left = apex;
                portal_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx;
                continue;
            }
        }

        // Update left vertex.
        if (tri_area2(apex, portal_left, left) <= 1e-12) {
            if (math::distance_2d(apex, portal_left) <= 1e-12 ||
                tri_area2(apex, portal_right, left) > 0.0) {
                portal_left = left;
                left_idx = i;
            } else {
                // Left crossed over right: emit right as waypoint and restart from right_idx.
                if (math::distance_2d(out.back(), portal_right) > 1e-6) {
                    out.push_back(portal_right);
                }
                apex = portal_right;
                apex_idx = right_idx;
                portal_left = apex;
                portal_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx;
                continue;
            }
        }
    }

    if (math::distance_2d(out.back(), goal_xy) > 1e-6) {
        out.push_back(goal_xy);
    }
    return out;
}

void refine_path_clearance_2d(
    const NavMesh& mesh,
    const SurfaceData& surf,
    std::vector<math::Vec2>& pts,
    double planning_radius_m
) {
    if (planning_radius_m <= 0.0 || pts.size() < 2) {
        return;
    }

    const double start_clr =
        query_clearance(mesh, {pts.front().x, pts.front().y, surf.mean_z}, surf.id).signed_clearance_m;
    const double goal_clr =
        query_clearance(mesh, {pts.back().x, pts.back().y, surf.mean_z}, surf.id).signed_clearance_m;

    constexpr int kMaxPasses = 10;
    constexpr std::size_t kMaxWaypoints = 96;
    const double push_margin = 0.015;

    auto push_point_inward = [&](const math::Vec2& q,
                                 const ClearanceResult& q_res,
                                 double target_r,
                                 math::Vec2& out_pt,
                                 double& out_clr) -> bool {
        math::Vec2 push_dir = q_res.outward_normal_xy * -1.0;
        if (q_res.inside) {
            const math::Vec2 from_wall = q - q_res.nearest_boundary_xy;
            if (math::norm_sq(from_wall) > 1e-12) {
                push_dir = math::normalized_or_zero(from_wall);
            }
        }
        if (math::norm_sq(push_dir) <= 0.5) {
            return false;
        }
        const double desired_dist = target_r + push_margin;
        math::Vec2 best_cand = q;
        double best_cand_clr = q_res.signed_clearance_m;

        // Probe decreasing/adjusted push distances to fit cleanly inside tight doorways too.
        const std::array<double, 7> dists = {
            desired_dist,
            target_r + 0.005,
            target_r,
            0.5 * (target_r + std::max(0.0, q_res.signed_clearance_m)),
            desired_dist + 0.08,
            desired_dist + 0.16,
            target_r * 0.85,
        };
        for (const double d_try : dists) {
            const math::Vec2 cand = q_res.nearest_boundary_xy + push_dir * d_try;
            const auto c_res = query_clearance(mesh, {cand.x, cand.y, surf.mean_z}, surf.id);
            if (c_res.inside && c_res.signed_clearance_m > best_cand_clr + 1e-4) {
                best_cand_clr = c_res.signed_clearance_m;
                best_cand = cand;
                if (best_cand_clr >= target_r) {
                    break;
                }
            }
        }
        if (best_cand_clr > q_res.signed_clearance_m + 1e-3) {
            out_pt = best_cand;
            out_clr = best_cand_clr;
            return true;
        }
        return false;
    };

    // First relax any under-cleared intermediate funnel vertices away from nearby boundaries
    // (e.g., vertices from narrow or pinched shared edges in dense real-world meshes).
    for (std::size_t j = 1; j + 1 < pts.size(); ++j) {
        for (int relax = 0; relax < 3; ++relax) {
            const auto v_res = query_clearance(mesh, {pts[j].x, pts[j].y, surf.mean_z}, surf.id);
            if (v_res.inside && v_res.signed_clearance_m >= planning_radius_m - 1e-3) {
                break;
            }
            math::Vec2 nudged = pts[j];
            double nudged_clr = v_res.signed_clearance_m;
            if (!push_point_inward(pts[j], v_res, planning_radius_m, nudged, nudged_clr)) {
                break;
            }
            pts[j] = nudged;
        }
    }

    for (int pass = 0; pass < kMaxPasses && pts.size() < kMaxWaypoints; ++pass) {
        bool modified = false;
        std::vector<math::Vec2> next_pts;
        next_pts.reserve(pts.size() + 8);
        next_pts.push_back(pts.front());

        for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
            const math::Vec2 a = pts[i];
            const math::Vec2 b = pts[i + 1];
            const double seg_len = math::distance_2d(a, b);
            if (seg_len <= 1e-5) {
                continue;
            }

            const bool at_start = (i == 0 && start_clr < planning_radius_m - kClearanceEps);
            const bool at_goal =
                (i + 2 == pts.size() && goal_clr < planning_radius_m - kClearanceEps);

            const double seg_clr = segment_clearance(
                mesh, {a.x, a.y, surf.mean_z}, {b.x, b.y, surf.mean_z}, surf.id
            );

            double target_r = planning_radius_m;
            if (at_start && at_goal) {
                target_r = std::max(0.0, std::min(start_clr, goal_clr));
            } else if (at_start) {
                target_r = std::max(0.0, std::min(planning_radius_m, start_clr));
            } else if (at_goal) {
                target_r = std::max(0.0, std::min(planning_radius_m, goal_clr));
            }

            if (seg_clr < target_r - 1e-3 && pts.size() + next_pts.size() < kMaxWaypoints) {
                // Find the worst violating interior sample along segment (a, b).
                const int samples = std::clamp(static_cast<int>(std::ceil(seg_len / 0.12)), 16, 64);
                double worst_clr = std::numeric_limits<double>::infinity();
                math::Vec2 worst_pt = lerp_vec2(a, b, 0.5);
                ClearanceResult worst_res{};
                bool found_worst = false;

                for (int s = 1; s < samples; ++s) {
                    const double t = static_cast<double>(s) / static_cast<double>(samples);
                    const math::Vec2 q = lerp_vec2(a, b, t);
                    if (at_start && math::distance_2d(q, a) < planning_radius_m) {
                        continue;
                    }
                    if (at_goal && math::distance_2d(q, b) < planning_radius_m) {
                        continue;
                    }
                    const auto res = query_clearance(mesh, {q.x, q.y, surf.mean_z}, surf.id);
                    if (res.signed_clearance_m < worst_clr) {
                        worst_clr = res.signed_clearance_m;
                        worst_pt = q;
                        worst_res = res;
                        found_worst = true;
                    }
                }

                if (found_worst && worst_clr < target_r - 1e-3) {
                    math::Vec2 best_cand = worst_pt;
                    double best_cand_clr = worst_clr;
                    if (push_point_inward(worst_pt, worst_res, target_r, best_cand, best_cand_clr) &&
                        math::distance_2d(best_cand, a) > 1e-3 &&
                        math::distance_2d(best_cand, b) > 1e-3) {
                        next_pts.push_back(best_cand);
                        modified = true;
                    }
                }
            }
            next_pts.push_back(b);
        }

        pts = std::move(next_pts);
        if (!modified) {
            break;
        }
    }

    // Prune redundant intermediate waypoints that do not reduce clearance below target.
    if (pts.size() > 2) {
        std::vector<math::Vec2> pruned;
        pruned.reserve(pts.size());
        pruned.push_back(pts.front());
        std::size_t idx = 0;
        while (idx + 1 < pts.size()) {
            std::size_t best_next = idx + 1;
            const double c_cur =
                query_clearance(mesh, {pts[idx].x, pts[idx].y, surf.mean_z}, surf.id)
                    .signed_clearance_m;
            for (std::size_t cand = pts.size() - 1; cand > idx + 1; --cand) {
                const double c_end =
                    query_clearance(mesh, {pts[cand].x, pts[cand].y, surf.mean_z}, surf.id)
                        .signed_clearance_m;
                const double req =
                    std::min(planning_radius_m, std::max(0.0, std::min(c_cur, c_end)));
                const double sclr = segment_clearance(
                    mesh,
                    {pts[idx].x, pts[idx].y, surf.mean_z},
                    {pts[cand].x, pts[cand].y, surf.mean_z},
                    surf.id
                );
                if (sclr >= req - 1e-3) {
                    best_next = cand;
                    break;
                }
            }
            pruned.push_back(pts[best_next]);
            idx = best_next;
        }
        pts = std::move(pruned);
    }
}

std::vector<math::Vec3> ground_and_insert_slope_breakpoints(
    const NavMesh& mesh,
    const SurfaceData& surf,
    const std::vector<math::Vec2>& pts_2d,
    const math::Vec3& seg_start,
    const math::Vec3& seg_goal
) {
    std::vector<math::Vec3> grounded;
    grounded.reserve(pts_2d.size() * 2);

    auto lift_pt = [&](const math::Vec2& p, double fallback_z) -> std::pair<math::Vec3, int> {
        const auto loc = locate_surface(mesh, {p.x, p.y, fallback_z}, surf.id);
        if (loc.on_surface && loc.polygon_index >= 0) {
            return {{p.x, p.y, loc.elevation_z}, loc.polygon_index};
        }
        return {{p.x, p.y, fallback_z}, -1};
    };

    for (std::size_t i = 0; i < pts_2d.size(); ++i) {
        const double hint_z =
            (i == 0) ? seg_start.z : (i + 1 == pts_2d.size() ? seg_goal.z : surf.mean_z);
        auto [p3, poly_i] = lift_pt(pts_2d[i], hint_z);
        if (!grounded.empty() && math::distance_3d(grounded.back(), p3) <= 1e-6) {
            continue;
        }
        if (!grounded.empty()) {
            const math::Vec3 prev = grounded.back();
            const double len2d = math::distance_2d(prev.xy(), p3.xy());
            if (len2d > 0.35) {
                // Check for slope transitions along the segment (e.g., flat plaza -> sloped ramp).
                const int n_steps = std::clamp(static_cast<int>(std::ceil(len2d / 0.5)), 2, 24);
                int prev_poly = locate_surface(mesh, prev, surf.id).polygon_index;
                double prev_slope =
                    (prev_poly >= 0) ? surf.polygons[static_cast<std::size_t>(prev_poly)].slope_deg : 0.0;
                for (int s = 1; s < n_steps; ++s) {
                    const double t = static_cast<double>(s) / static_cast<double>(n_steps);
                    const math::Vec2 sample_xy = lerp_vec2(prev.xy(), p3.xy(), t);
                    const auto loc = locate_surface(
                        mesh, {sample_xy.x, sample_xy.y, prev.z + t * (p3.z - prev.z)}, surf.id
                    );
                    if (loc.on_surface && loc.polygon_index >= 0 && loc.polygon_index != prev_poly) {
                        const double cur_slope =
                            surf.polygons[static_cast<std::size_t>(loc.polygon_index)].slope_deg;
                        if (std::abs(cur_slope - prev_slope) > 2.0) {
                            // Binary-search the edge crossing between (s-1)/n_steps and s/n_steps.
                            double t_lo = static_cast<double>(s - 1) / static_cast<double>(n_steps);
                            double t_hi = t;
                            for (int b = 0; b < 6; ++b) {
                                const double tm = 0.5 * (t_lo + t_hi);
                                const math::Vec2 mxy = lerp_vec2(prev.xy(), p3.xy(), tm);
                                const auto mloc = locate_surface(
                                    mesh, {mxy.x, mxy.y, prev.z + tm * (p3.z - prev.z)}, surf.id
                                );
                                if (mloc.on_surface && mloc.polygon_index == prev_poly) {
                                    t_lo = tm;
                                } else {
                                    t_hi = tm;
                                }
                            }
                            const math::Vec2 bxy = lerp_vec2(prev.xy(), p3.xy(), t_hi);
                            const auto bloc = locate_surface(
                                mesh, {bxy.x, bxy.y, prev.z + t_hi * (p3.z - prev.z)}, surf.id
                            );
                            if (bloc.on_surface) {
                                const math::Vec3 bp{bxy.x, bxy.y, bloc.elevation_z};
                                if (math::distance_3d(grounded.back(), bp) > 1e-3 &&
                                    math::distance_3d(bp, p3) > 1e-3) {
                                    grounded.push_back(bp);
                                }
                            }
                        }
                        prev_poly = loc.polygon_index;
                        prev_slope = cur_slope;
                    }
                }
            }
        }
        grounded.push_back(p3);
    }
    return grounded;
}

std::vector<math::Vec3> funnel_surface_chain(
    const NavMesh& mesh,
    const SurfaceData& surf,
    const std::vector<std::size_t>& poly_chain,
    const math::Vec3& seg_start,
    const math::Vec3& seg_goal,
    double planning_radius_m
) {
    std::vector<PortalFunnelEdge> portals;
    if (poly_chain.size() >= 2) {
        portals.reserve(poly_chain.size() - 1);
        for (std::size_t i = 0; i + 1 < poly_chain.size(); ++i) {
            const auto& poly_a = surf.polygons[poly_chain[i]];
            const auto next_idx = static_cast<std::int32_t>(poly_chain[i + 1]);
            std::size_t edge_idx = 0;
            if (!find_shared_edge_index(poly_a, next_idx, edge_idx)) {
                continue;
            }
            const std::size_t n = poly_a.vertex_indices.size();
            const std::int32_t vi_a = poly_a.vertex_indices[edge_idx];
            const std::int32_t vi_b = poly_a.vertex_indices[(edge_idx + 1) % n];

            // For CCW poly_a, looking out across edge (vi_a -> vi_b) into poly_b:
            // vi_b is on the LEFT and vi_a is on the RIGHT.
            math::Vec2 p_right = surf.vertices[static_cast<std::size_t>(vi_a)].xy();
            math::Vec2 p_left = surf.vertices[static_cast<std::size_t>(vi_b)].xy();

            if (planning_radius_m > 0.0) {
                const double len = math::distance_2d(p_right, p_left);
                if (len > 1e-9) {
                    const double cr = surf.vertex_clearances_m[static_cast<std::size_t>(vi_a)];
                    const double cl = surf.vertex_clearances_m[static_cast<std::size_t>(vi_b)];
                    const double inset_r = std::max(0.0, planning_radius_m - cr);
                    const double inset_l = std::max(0.0, planning_radius_m - cl);
                    if (inset_r + inset_l >= len - 1e-6) {
                        const double t_mid = std::clamp(
                            0.5 * (1.0 + (inset_r - inset_l) / len), 0.0, 1.0
                        );
                        const math::Vec2 mid = lerp_vec2(p_right, p_left, t_mid);
                        p_right = mid;
                        p_left = mid;
                    } else {
                        const math::Vec2 dir = (p_left - p_right) / len;
                        p_right = p_right + dir * inset_r;
                        p_left = p_left - dir * inset_l;
                    }
                }
            }

            portals.push_back({p_left, p_right});
        }
    }

    std::vector<math::Vec2> pts_2d =
        run_simple_stupid_funnel_2d(seg_start.xy(), seg_goal.xy(), portals);
    refine_path_clearance_2d(mesh, surf, pts_2d, planning_radius_m);
    return ground_and_insert_slope_breakpoints(mesh, surf, pts_2d, seg_start, seg_goal);
}

}  // namespace

PathResult StubPathfinder::find_path(
    const NavMesh& mesh,
    const math::Vec3& start,
    std::string_view start_surface,
    const math::Vec3& goal,
    std::string_view goal_surface,
    std::string_view role,
    double planning_radius_m
) const {
    if (!std::isfinite(planning_radius_m) || planning_radius_m < 0.0) {
        throw std::invalid_argument("planning_radius_m must be finite and non-negative");
    }
    const auto start_idx = mesh.find_surface_index(start_surface);
    const auto goal_idx = mesh.find_surface_index(goal_surface);
    if (!start_idx.has_value() || !goal_idx.has_value()) {
        return {};
    }
    if (*start_idx == *goal_idx) {
        return {true, {start, goal}, {}, {}, math::distance_3d(start, goal)};
    }

    struct ParentStep {
        std::size_t prev_surface{0};
        std::size_t portal_index{0};
    };

    std::queue<std::size_t> frontier;
    std::unordered_map<std::size_t, ParentStep> parents;
    std::vector<bool> visited(mesh.surface_count(), false);

    visited[*start_idx] = true;
    frontier.push(*start_idx);

    bool reached = false;
    while (!frontier.empty() && !reached) {
        const std::size_t current = frontier.front();
        frontier.pop();
        const std::string_view cur_id = mesh.surface(current).id;

        for (std::size_t p_idx = 0; p_idx < mesh.portal_count(); ++p_idx) {
            const auto& portal = mesh.portal(p_idx);
            const auto next_id = portal.destination_from(cur_id, role);
            if (!next_id.has_value()) {
                continue;
            }
            const auto next_idx = mesh.find_surface_index(*next_id);
            if (!next_idx.has_value() || visited[*next_idx]) {
                continue;
            }
            visited[*next_idx] = true;
            parents[*next_idx] = {current, p_idx};
            if (*next_idx == *goal_idx) {
                reached = true;
                break;
            }
            frontier.push(*next_idx);
        }
    }

    if (!reached) {
        return {};
    }

    std::vector<std::size_t> portal_chain;
    std::vector<std::size_t> surface_chain;
    std::size_t cursor = *goal_idx;
    while (cursor != *start_idx) {
        const auto step = parents.at(cursor);
        portal_chain.push_back(step.portal_index);
        surface_chain.push_back(step.prev_surface);
        cursor = step.prev_surface;
    }
    std::reverse(portal_chain.begin(), portal_chain.end());
    std::reverse(surface_chain.begin(), surface_chain.end());

    PathResult result;
    result.found = true;
    result.waypoints.push_back(start);
    for (std::size_t i = 0; i < portal_chain.size(); ++i) {
        const auto& portal = mesh.portal(portal_chain[i]);
        const std::string_view enter_surface = mesh.surface(surface_chain[i]).id;
        result.portal_ids.push_back(portal.id);
        if (enter_surface == portal.from_surface_id) {
            result.waypoints.push_back(portal.from_point);
            result.waypoints.push_back(portal.to_point);
        } else {
            result.waypoints.push_back(portal.to_point);
            result.waypoints.push_back(portal.from_point);
        }
    }
    result.waypoints.push_back(goal);
    double cost = 0.0;
    for (std::size_t i = 0; i + 1 < result.waypoints.size(); ++i) {
        cost += math::distance_3d(result.waypoints[i], result.waypoints[i + 1]);
    }
    result.total_cost = cost;
    return result;
}

PathResult NavMeshPathfinder::find_path(
    const NavMesh& mesh,
    const math::Vec3& start,
    std::string_view start_surface,
    const math::Vec3& goal,
    std::string_view goal_surface,
    std::string_view role,
    double planning_radius_m
) const {
    if (!math::is_finite(start) || !math::is_finite(goal)) {
        throw std::invalid_argument("start and goal coordinates must be finite");
    }
    if (!std::isfinite(planning_radius_m) || planning_radius_m < 0.0) {
        throw std::invalid_argument("planning_radius_m must be finite and non-negative");
    }
    if (mesh.surface_count() == 0) {
        return {};
    }

    if (!start_surface.empty() && !mesh.find_surface_index(start_surface).has_value()) {
        return {};
    }
    if (!goal_surface.empty() && !mesh.find_surface_index(goal_surface).has_value()) {
        return {};
    }

    const auto start_loc = locate_surface(mesh, start, start_surface);
    const auto goal_loc = locate_surface(mesh, goal, goal_surface);
    if (!start_loc.on_surface || start_loc.polygon_index < 0 || !goal_loc.on_surface ||
        goal_loc.polygon_index < 0) {
        return {};
    }

    const std::size_t start_surf_idx = start_loc.surface_index;
    const std::size_t goal_surf_idx = goal_loc.surface_index;
    const auto start_poly_idx = static_cast<std::size_t>(start_loc.polygon_index);
    const auto goal_poly_idx = static_cast<std::size_t>(goal_loc.polygon_index);

    const math::Vec3 start_g{start.x, start.y, start_loc.elevation_z};
    const math::Vec3 goal_g{goal.x, goal.y, goal_loc.elevation_z};

    // Fast path: identical surface and identical convex polygon.
    if (start_surf_idx == goal_surf_idx && start_poly_idx == goal_poly_idx) {
        const auto& surf = mesh.surface(start_surf_idx);
        std::vector<math::Vec3> wps =
            funnel_surface_chain(mesh, surf, {start_poly_idx}, start_g, goal_g, planning_radius_m);
        double dist_cost = 0.0;
        const double poly_cost = surf.polygons[start_poly_idx].traversal_cost;
        const double slope_mult =
            1.0 + 0.02 * std::max(0.0, surf.polygons[start_poly_idx].slope_deg);
        for (std::size_t i = 0; i + 1 < wps.size(); ++i) {
            dist_cost += math::distance_3d(wps[i], wps[i + 1]) * poly_cost * slope_mult;
        }
        return {true, std::move(wps), {}, {}, dist_cost};
    }

    // Build flat global polygon indexing across all surfaces.
    const std::size_t num_surfaces = mesh.surface_count();
    std::vector<std::size_t> surf_offsets(num_surfaces, 0);
    std::size_t total_polys = 0;
    double min_traversal_cost = std::numeric_limits<double>::infinity();
    for (std::size_t s = 0; s < num_surfaces; ++s) {
        surf_offsets[s] = total_polys;
        const auto& surf = mesh.surface(s);
        total_polys += surf.polygons.size();
        for (const auto& p : surf.polygons) {
            min_traversal_cost = std::min(min_traversal_cost, p.traversal_cost);
        }
    }
    if (total_polys == 0) {
        return {};
    }
    if (!std::isfinite(min_traversal_cost) || min_traversal_cost <= 0.0) {
        min_traversal_cost = 1.0;
    }

    std::vector<std::size_t> node_surface(total_polys, 0);
    std::vector<std::size_t> node_local_poly(total_polys, 0);
    for (std::size_t s = 0; s < num_surfaces; ++s) {
        const std::size_t cnt = mesh.surface(s).polygons.size();
        for (std::size_t p = 0; p < cnt; ++p) {
            const std::size_t gid = surf_offsets[s] + p;
            node_surface[gid] = s;
            node_local_poly[gid] = p;
        }
    }

    // Group registered bottlenecks per surface.
    std::vector<std::vector<std::size_t>> surface_bottlenecks(num_surfaces);
    for (std::size_t b_idx = 0; b_idx < mesh.bottleneck_count(); ++b_idx) {
        const auto& bn = mesh.bottleneck(b_idx);
        if (bn.surface_index < num_surfaces) {
            surface_bottlenecks[bn.surface_index].push_back(b_idx);
        }
    }

    // Pre-resolve cross-surface portal transitions anchored to endpoint polygons.
    struct PortalEdge {
        std::size_t to_gid{0};
        std::size_t portal_index{0};
        math::Vec3 enter_point{};
        math::Vec3 exit_point{};
        bool is_off_mesh{true};
    };
    std::vector<std::vector<PortalEdge>> portal_adj(total_polys);
    for (std::size_t p_idx = 0; p_idx < mesh.portal_count(); ++p_idx) {
        const auto& portal = mesh.portal(p_idx);
        if (planning_radius_m > 0.0 && portal.width_m < 2.0 * planning_radius_m - kClearanceEps) {
            continue;
        }
        const auto from_loc = locate_surface(mesh, portal.from_point, portal.from_surface_id);
        const auto to_loc = locate_surface(mesh, portal.to_point, portal.to_surface_id);
        if (from_loc.polygon_index < 0 || to_loc.polygon_index < 0) {
            continue;
        }
        const std::size_t from_gid =
            surf_offsets[from_loc.surface_index] + static_cast<std::size_t>(from_loc.polygon_index);
        const std::size_t to_gid =
            surf_offsets[to_loc.surface_index] + static_cast<std::size_t>(to_loc.polygon_index);
        const math::Vec3 from_pt =
            from_loc.on_surface
                ? math::Vec3{portal.from_point.x, portal.from_point.y, from_loc.elevation_z}
                : portal.from_point;
        const math::Vec3 to_pt =
            to_loc.on_surface
                ? math::Vec3{portal.to_point.x, portal.to_point.y, to_loc.elevation_z}
                : portal.to_point;
        const bool off_mesh = (portal.geometry_mode == PortalGeometryMode::OffMeshLink);

        if (portal.can_traverse(portal.from_surface_id, portal.to_surface_id, role)) {
            portal_adj[from_gid].push_back({to_gid, p_idx, from_pt, to_pt, off_mesh});
        }
        if (portal.bidirectional &&
            portal.can_traverse(portal.to_surface_id, portal.from_surface_id, role)) {
            portal_adj[to_gid].push_back({from_gid, p_idx, to_pt, from_pt, off_mesh});
        }
    }

    const std::size_t start_gid = surf_offsets[start_surf_idx] + start_poly_idx;
    const std::size_t goal_gid = surf_offsets[goal_surf_idx] + goal_poly_idx;

    struct QueueEntry {
        double f_cost{0.0};
        double g_cost{0.0};
        std::size_t gid{0};
        bool operator>(const QueueEntry& other) const noexcept {
            if (std::abs(f_cost - other.f_cost) > 1e-12) {
                return f_cost > other.f_cost;
            }
            return gid > other.gid;
        }
    };

    constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
    std::vector<double> g_score(total_polys, std::numeric_limits<double>::infinity());
    std::vector<std::size_t> parent_gid(total_polys, kNone);
    std::vector<std::size_t> parent_portal(total_polys, kNone);
    std::vector<std::size_t> parent_bottleneck(total_polys, kNone);
    std::vector<math::Vec3> entry_point(total_polys, math::Vec3{});
    std::vector<math::Vec3> portal_enter_pt(total_polys, math::Vec3{});
    std::vector<math::Vec3> portal_exit_pt(total_polys, math::Vec3{});
    std::vector<std::uint8_t> closed(total_polys, 0);

    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> open;
    g_score[start_gid] = 0.0;
    entry_point[start_gid] = start_g;
    const double h0 = math::distance_3d(start_g, goal_g) * min_traversal_cost;
    open.push({h0, 0.0, start_gid});

    bool reached = false;
    while (!open.empty()) {
        const QueueEntry cur = open.top();
        open.pop();
        if (closed[cur.gid]) {
            continue;
        }
        closed[cur.gid] = 1;
        if (cur.gid == goal_gid) {
            reached = true;
            break;
        }

        const std::size_t cur_s = node_surface[cur.gid];
        const std::size_t cur_p = node_local_poly[cur.gid];
        const auto& surf = mesh.surface(cur_s);
        const auto& poly = surf.polygons[cur_p];
        const math::Vec3 cur_entry = entry_point[cur.gid];

        // 1. Expand intra-surface manifold polygon neighbors.
        for (std::size_t e = 0; e < poly.neighbors.size(); ++e) {
            const std::int32_t nb_local_i32 = poly.neighbors[e];
            if (nb_local_i32 < 0) {
                continue;
            }
            const auto nb_local = static_cast<std::size_t>(nb_local_i32);
            const std::size_t nb_gid = surf_offsets[cur_s] + nb_local;
            if (closed[nb_gid]) {
                continue;
            }

            const EdgePassInfo pass = evaluate_shared_edge(
                mesh,
                surf,
                cur_s,
                cur_p,
                e,
                nb_local,
                planning_radius_m,
                role,
                surface_bottlenecks[cur_s]
            );
            if (!pass.passable) {
                continue;
            }

            const auto& nb_poly = surf.polygons[nb_local];
            const double avg_cost = 0.5 * (poly.traversal_cost + nb_poly.traversal_cost);
            const double slope_mult = 1.0 + 0.02 * std::max(0.0, nb_poly.slope_deg);
            const double step_cost =
                math::distance_3d(cur_entry, pass.safe_point) * avg_cost * slope_mult;
            const double cand_g = cur.g_cost + step_cost;
            if (cand_g + 1e-12 < g_score[nb_gid]) {
                g_score[nb_gid] = cand_g;
                parent_gid[nb_gid] = cur.gid;
                parent_portal[nb_gid] = kNone;
                parent_bottleneck[nb_gid] =
                    pass.bottleneck_index.has_value() ? *pass.bottleneck_index : kNone;
                entry_point[nb_gid] = pass.safe_point;
                const double h = math::distance_3d(pass.safe_point, goal_g) * min_traversal_cost;
                open.push({cand_g + h, cand_g, nb_gid});
            }
        }

        // 2. Expand cross-surface Portal links anchored on this polygon.
        for (const auto& pe : portal_adj[cur.gid]) {
            if (closed[pe.to_gid]) {
                continue;
            }
            const double approach =
                math::distance_3d(cur_entry, pe.enter_point) * poly.traversal_cost;
            const double span = math::distance_3d(pe.enter_point, pe.exit_point) +
                                (pe.is_off_mesh ? kOffMeshPortalBias : 0.0);
            const double cand_g = cur.g_cost + approach + span;
            if (cand_g + 1e-12 < g_score[pe.to_gid]) {
                g_score[pe.to_gid] = cand_g;
                parent_gid[pe.to_gid] = cur.gid;
                parent_portal[pe.to_gid] = pe.portal_index;
                parent_bottleneck[pe.to_gid] = kNone;
                entry_point[pe.to_gid] = pe.exit_point;
                portal_enter_pt[pe.to_gid] = pe.enter_point;
                portal_exit_pt[pe.to_gid] = pe.exit_point;
                const double h = math::distance_3d(pe.exit_point, goal_g) * min_traversal_cost;
                open.push({cand_g + h, cand_g, pe.to_gid});
            }
        }
    }

    if (!reached) {
        return {};
    }

    // Reconstruct global polygon corridor from start_gid -> goal_gid.
    std::vector<std::size_t> gid_chain;
    std::size_t cursor = goal_gid;
    while (cursor != kNone) {
        gid_chain.push_back(cursor);
        if (cursor == start_gid) {
            break;
        }
        cursor = parent_gid[cursor];
    }
    std::reverse(gid_chain.begin(), gid_chain.end());

    // Split corridor into contiguous single-surface polygon chains separated by Portal crossings.
    struct SurfaceSegment {
        std::size_t surface_index{0};
        std::vector<std::size_t> local_polys;
        math::Vec3 seg_start{};
        math::Vec3 seg_goal{};
        std::size_t outgoing_portal_idx{kNone};
    };

    std::vector<SurfaceSegment> segments;
    SurfaceSegment cur_seg;
    cur_seg.surface_index = node_surface[gid_chain.front()];
    cur_seg.seg_start = start_g;
    cur_seg.local_polys.push_back(node_local_poly[gid_chain.front()]);

    std::vector<std::string> traversed_portals;
    std::vector<std::string> traversed_bottlenecks;

    for (std::size_t i = 1; i < gid_chain.size(); ++i) {
        const std::size_t gid = gid_chain[i];
        if (parent_bottleneck[gid] != kNone) {
            const std::string& bn_id = mesh.bottleneck(parent_bottleneck[gid]).id;
            if (traversed_bottlenecks.empty() || traversed_bottlenecks.back() != bn_id) {
                traversed_bottlenecks.push_back(bn_id);
            }
        }
        if (parent_portal[gid] != kNone) {
            const std::size_t p_idx = parent_portal[gid];
            cur_seg.seg_goal = portal_enter_pt[gid];
            cur_seg.outgoing_portal_idx = p_idx;
            segments.push_back(std::move(cur_seg));
            traversed_portals.push_back(mesh.portal(p_idx).id);

            cur_seg = SurfaceSegment{};
            cur_seg.surface_index = node_surface[gid];
            cur_seg.seg_start = portal_exit_pt[gid];
            cur_seg.local_polys.push_back(node_local_poly[gid]);
        } else {
            cur_seg.local_polys.push_back(node_local_poly[gid]);
        }
    }
    cur_seg.seg_goal = goal_g;
    segments.push_back(std::move(cur_seg));

    // Funnel each contiguous surface chain and assemble final 3D waypoints + total cost.
    PathResult result;
    result.found = true;
    result.portal_ids = std::move(traversed_portals);
    result.bottleneck_ids = std::move(traversed_bottlenecks);

    double total_cost = 0.0;
    for (std::size_t s_i = 0; s_i < segments.size(); ++s_i) {
        const auto& seg = segments[s_i];
        const auto& surf = mesh.surface(seg.surface_index);
        std::vector<math::Vec3> sub_wps = funnel_surface_chain(
            mesh, surf, seg.local_polys, seg.seg_start, seg.seg_goal, planning_radius_m
        );

        for (std::size_t k = 0; k < sub_wps.size(); ++k) {
            if (!result.waypoints.empty() &&
                math::distance_3d(result.waypoints.back(), sub_wps[k]) <= 1e-6) {
                continue;
            }
            if (!result.waypoints.empty() && k > 0) {
                const math::Vec3 mid = (sub_wps[k - 1] + sub_wps[k]) * 0.5;
                const auto loc = locate_surface(mesh, mid, surf.id);
                const double tcost =
                    (loc.on_surface && loc.polygon_index >= 0)
                        ? surf.polygons[static_cast<std::size_t>(loc.polygon_index)].traversal_cost
                        : 1.0;
                const double slope_deg =
                    (loc.on_surface && loc.polygon_index >= 0)
                        ? surf.polygons[static_cast<std::size_t>(loc.polygon_index)].slope_deg
                        : 0.0;
                total_cost += math::distance_3d(sub_wps[k - 1], sub_wps[k]) * tcost *
                              (1.0 + 0.02 * std::max(0.0, slope_deg));
            }
            result.waypoints.push_back(sub_wps[k]);
        }

        if (seg.outgoing_portal_idx != kNone && s_i + 1 < segments.size()) {
            const auto& portal = mesh.portal(seg.outgoing_portal_idx);
            const math::Vec3& p_exit = segments[s_i + 1].seg_start;
            total_cost += math::distance_3d(seg.seg_goal, p_exit) +
                          (portal.geometry_mode == PortalGeometryMode::OffMeshLink
                               ? kOffMeshPortalBias
                               : 0.0);
        }
    }

    if (result.waypoints.empty()) {
        result.waypoints.push_back(start_g);
    }
    if (result.waypoints.size() == 1 && math::distance_3d(start_g, goal_g) > 1e-6) {
        result.waypoints.push_back(goal_g);
    }
    result.total_cost = total_cost;
    return result;
}

}  // namespace gen_crowds::nav
