#include "gen_crowds/nav/clearance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gen_crowds::nav {
namespace {

struct SurfaceHit {
    bool inside{false};
    std::int32_t triangle_index{-1};
    double elevation_z{0.0};
    double horizontal_distance_m{std::numeric_limits<double>::infinity()};
};

SurfaceHit query_single_surface(const SurfaceData& surf, const math::Vec3& point) {
    SurfaceHit best;
    double best_inside_dz = std::numeric_limits<double>::infinity();
    const math::Vec2 p_xy = point.xy();

    for (std::size_t t_idx = 0; t_idx < surf.triangles.size(); ++t_idx) {
        const auto& tri = surf.triangles[t_idx];
        const auto& v0 = surf.vertices[static_cast<std::size_t>(tri.i0)];
        const auto& v1 = surf.vertices[static_cast<std::size_t>(tri.i1)];
        const auto& v2 = surf.vertices[static_cast<std::size_t>(tri.i2)];
        const auto bary = math::triangle_barycentric_2d(p_xy, v0.xy(), v1.xy(), v2.xy());
        if (bary.inside) {
            const double z = bary.w0 * v0.z + bary.w1 * v1.z + bary.w2 * v2.z;
            const double dz = std::abs(z - point.z);
            if (!best.inside || dz < best_inside_dz) {
                best.inside = true;
                best.triangle_index = static_cast<std::int32_t>(t_idx);
                best.elevation_z = z;
                best.horizontal_distance_m = 0.0;
                best_inside_dz = dz;
            }
        } else if (!best.inside) {
            const math::Vec2 closest = math::closest_point_on_triangle_2d(
                p_xy, v0.xy(), v1.xy(), v2.xy()
            );
            const double dist = math::distance_2d(p_xy, closest);
            if (dist < best.horizontal_distance_m) {
                const auto cb = math::triangle_barycentric_2d(closest, v0.xy(), v1.xy(), v2.xy());
                const double z = cb.w0 * v0.z + cb.w1 * v1.z + cb.w2 * v2.z;
                best.triangle_index = static_cast<std::int32_t>(t_idx);
                best.elevation_z = z;
                best.horizontal_distance_m = dist;
            }
        }
    }
    return best;
}

}  // namespace

SurfaceQueryResult locate_surface(
    const NavMesh& mesh,
    const math::Vec3& point,
    std::string_view preferred_surface_id,
    double vertical_tolerance_m
) {
    if (mesh.surface_count() == 0) {
        throw std::invalid_argument("NavMesh contains no surfaces");
    }

    if (!preferred_surface_id.empty()) {
        const auto pref_idx = mesh.find_surface_index(preferred_surface_id);
        if (!pref_idx.has_value()) {
            throw std::invalid_argument(
                "Unknown surface id: " + std::string(preferred_surface_id)
            );
        }
        const auto& surf = mesh.surface(*pref_idx);
        const SurfaceHit hit = query_single_surface(surf, point);
        return {
            hit.inside,
            *pref_idx,
            surf.id,
            hit.triangle_index,
            hit.elevation_z,
            hit.horizontal_distance_m,
        };
    }

    bool found_inside = false;
    SurfaceQueryResult best_inside;
    double best_inside_dz = std::numeric_limits<double>::infinity();

    SurfaceQueryResult best_outside;
    double best_outside_score = std::numeric_limits<double>::infinity();

    for (std::size_t s_idx = 0; s_idx < mesh.surface_count(); ++s_idx) {
        const auto& surf = mesh.surface(s_idx);
        const SurfaceHit hit = query_single_surface(surf, point);
        const double dz = std::abs(hit.elevation_z - point.z);
        if (hit.inside && dz <= vertical_tolerance_m) {
            if (!found_inside || dz < best_inside_dz) {
                found_inside = true;
                best_inside_dz = dz;
                best_inside = {true, s_idx, surf.id, hit.triangle_index, hit.elevation_z, 0.0};
            }
        } else {
            const double score = hit.horizontal_distance_m + 0.25 * dz;
            if (score < best_outside_score) {
                best_outside_score = score;
                best_outside = {
                    hit.inside,
                    s_idx,
                    surf.id,
                    hit.triangle_index,
                    hit.elevation_z,
                    hit.horizontal_distance_m,
                };
            }
        }
    }

    return found_inside ? best_inside : best_outside;
}

ClearanceResult query_clearance(
    const NavMesh& mesh,
    const math::Vec3& point,
    std::string_view surface_id
) {
    const SurfaceQueryResult located = locate_surface(mesh, point, surface_id);
    const auto& surf = mesh.surface(located.surface_index);
    const math::Vec2 p_xy = point.xy();

    double min_dist = std::numeric_limits<double>::infinity();
    math::Vec2 nearest_pt{};
    math::Vec2 edge_outward{};

    for (const auto& edge : surf.boundary_edges) {
        const math::Vec2 candidate = math::closest_point_on_segment_2d(
            p_xy, edge.a.xy(), edge.b.xy()
        );
        const double dist = math::distance_2d(p_xy, candidate);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_pt = candidate;
            edge_outward = edge.outward_normal_xy;
        }
    }

    if (!std::isfinite(min_dist)) {
        min_dist = 0.0;
    }

    math::Vec2 outward = edge_outward;
    if (located.on_surface) {
        if (min_dist > 1e-12) {
            outward = math::normalized_or_zero(nearest_pt - p_xy);
        }
        return {
            true,
            surf.id,
            located.elevation_z,
            min_dist,
            outward,
            nearest_pt,
        };
    }

    if (min_dist > 1e-12) {
        outward = math::normalized_or_zero(p_xy - nearest_pt);
    }
    return {
        false,
        surf.id,
        located.elevation_z,
        -min_dist,
        outward,
        nearest_pt,
    };
}

double segment_clearance(
    const NavMesh& mesh,
    const math::Vec3& a,
    const math::Vec3& b,
    std::string_view surface_id
) {
    const ClearanceResult ca = query_clearance(mesh, a, surface_id);
    const std::string resolved_surface = surface_id.empty() ? ca.surface_id : std::string(surface_id);
    const ClearanceResult cb = query_clearance(mesh, b, resolved_surface);
    const math::Vec3 mid = (a + b) * 0.5;
    const ClearanceResult cm = query_clearance(mesh, mid, resolved_surface);

    const double endpoint_min = std::min({ca.signed_clearance_m, cb.signed_clearance_m, cm.signed_clearance_m});
    if (!ca.inside || !cb.inside || !cm.inside) {
        return endpoint_min;
    }

    const auto surf_idx = mesh.find_surface_index(resolved_surface);
    if (!surf_idx.has_value()) {
        return endpoint_min;
    }
    const auto& surf = mesh.surface(*surf_idx);
    double min_edge_dist = endpoint_min;
    for (const auto& edge : surf.boundary_edges) {
        const double d = math::segment_segment_distance_2d(
            a.xy(), b.xy(), edge.a.xy(), edge.b.xy()
        );
        if (d < min_edge_dist) {
            min_edge_dist = d;
        }
    }
    return min_edge_dist;
}

}  // namespace gen_crowds::nav
