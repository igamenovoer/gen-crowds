#include "gen_crowds/nav/clearance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gen_crowds::nav {
namespace {

struct SurfaceHit {
    bool inside{false};
    std::int32_t polygon_index{-1};
    double elevation_z{0.0};
    double horizontal_distance_m{std::numeric_limits<double>::infinity()};
};

struct PolyPointTest {
    bool inside{false};
    double elevation_z{0.0};
};

PolyPointTest test_point_in_polygon(
    const std::vector<math::Vec3>& vertices,
    const ConvexPolygon& poly,
    const math::Vec2& p_xy
) noexcept {
    const std::size_t n = poly.vertex_indices.size();
    if (n == 3) {
        const auto& v0 = vertices[static_cast<std::size_t>(poly.vertex_indices[0])];
        const auto& v1 = vertices[static_cast<std::size_t>(poly.vertex_indices[1])];
        const auto& v2 = vertices[static_cast<std::size_t>(poly.vertex_indices[2])];
        const auto bary = math::triangle_barycentric_2d(p_xy, v0.xy(), v1.xy(), v2.xy());
        if (bary.inside) {
            return {true, bary.w0 * v0.z + bary.w1 * v1.z + bary.w2 * v2.z};
        }
        return {false, 0.0};
    }

    // Fan from the interior centroid so collinear split vertices along shared edges
    // never produce degenerate zero-area fan triangles.
    math::Vec3 centroid{0.0, 0.0, 0.0};
    for (const std::int32_t vi : poly.vertex_indices) {
        centroid = centroid + vertices[static_cast<std::size_t>(vi)];
    }
    centroid = centroid * (1.0 / static_cast<double>(n));

    for (std::size_t i = 0; i < n; ++i) {
        const auto& va = vertices[static_cast<std::size_t>(poly.vertex_indices[i])];
        const auto& vb = vertices[static_cast<std::size_t>(poly.vertex_indices[(i + 1) % n])];
        const auto bary = math::triangle_barycentric_2d(p_xy, centroid.xy(), va.xy(), vb.xy());
        if (bary.inside) {
            const double z = bary.w0 * centroid.z + bary.w1 * va.z + bary.w2 * vb.z;
            return {true, z};
        }
    }
    return {false, 0.0};
}

struct PolyClosestResult {
    double dist_sq{std::numeric_limits<double>::infinity()};
    double elevation_z{0.0};
};

PolyClosestResult closest_point_on_polygon(
    const std::vector<math::Vec3>& vertices,
    const ConvexPolygon& poly,
    const math::Vec2& p_xy
) noexcept {
    PolyClosestResult best;
    const std::size_t n = poly.vertex_indices.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& va = vertices[static_cast<std::size_t>(poly.vertex_indices[i])];
        const auto& vb = vertices[static_cast<std::size_t>(poly.vertex_indices[(i + 1) % n])];
        const math::Vec2 ab = vb.xy() - va.xy();
        const double ab_sq = math::norm_sq(ab);
        double t = 0.0;
        if (ab_sq > 1e-24) {
            t = std::clamp(math::dot(p_xy - va.xy(), ab) / ab_sq, 0.0, 1.0);
        }
        const math::Vec2 closest = va.xy() + ab * t;
        const double d2 = math::norm_sq(p_xy - closest);
        if (d2 < best.dist_sq) {
            best.dist_sq = d2;
            best.elevation_z = va.z + t * (vb.z - va.z);
        }
    }
    return best;
}

SurfaceHit query_single_surface(const SurfaceData& surf, const math::Vec3& point) {
    SurfaceHit best;
    double best_inside_dz = std::numeric_limits<double>::infinity();
    const math::Vec2 p_xy = point.xy();

    // Fast O(log P) containment query via polygon BVH.
    surf.polygon_bvh.query_point(
        p_xy,
        1e-8,
        [&](std::uint32_t poly_idx) {
            const auto& poly = surf.polygons[poly_idx];
            const auto hit = test_point_in_polygon(surf.vertices, poly, p_xy);
            if (hit.inside) {
                const double dz = std::abs(hit.elevation_z - point.z);
                if (!best.inside || dz < best_inside_dz) {
                    best.inside = true;
                    best.polygon_index = static_cast<std::int32_t>(poly_idx);
                    best.elevation_z = hit.elevation_z;
                    best.horizontal_distance_m = 0.0;
                    best_inside_dz = dz;
                }
            }
        }
    );

    if (best.inside) {
        return best;
    }

    // Outside surface: O(log P) branch-and-bound nearest polygon lookup.
    double best_d2 = std::numeric_limits<double>::infinity();
    surf.polygon_bvh.query_nearest(
        p_xy,
        best_d2,
        [&](std::uint32_t poly_idx, double& current_best_d2) {
            const auto& poly = surf.polygons[poly_idx];
            const auto closest = closest_point_on_polygon(surf.vertices, poly, p_xy);
            if (closest.dist_sq < current_best_d2) {
                current_best_d2 = closest.dist_sq;
                best.polygon_index = static_cast<std::int32_t>(poly_idx);
                best.elevation_z = closest.elevation_z;
                best.horizontal_distance_m = std::sqrt(closest.dist_sq);
            }
        }
    );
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
            hit.polygon_index,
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
                best_inside = {true, s_idx, surf.id, hit.polygon_index, hit.elevation_z, 0.0};
            }
        } else {
            const double score = hit.horizontal_distance_m + 0.25 * dz;
            if (score < best_outside_score) {
                best_outside_score = score;
                best_outside = {
                    hit.inside,
                    s_idx,
                    surf.id,
                    hit.polygon_index,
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

    double best_dist_sq = std::numeric_limits<double>::infinity();
    math::Vec2 nearest_pt{};
    math::Vec2 edge_outward{};

    surf.boundary_bvh.query_nearest(
        p_xy,
        best_dist_sq,
        [&](std::uint32_t edge_idx, double& current_best_d2) {
            const auto& edge = surf.boundary_edges[edge_idx];
            const math::Vec2 candidate =
                math::closest_point_on_segment_2d(p_xy, edge.a.xy(), edge.b.xy());
            const double d2 = math::norm_sq(p_xy - candidate);
            if (d2 < current_best_d2) {
                current_best_d2 = d2;
                nearest_pt = candidate;
                edge_outward = edge.outward_normal_xy;
            }
        }
    );

    const double min_dist = std::isfinite(best_dist_sq) ? std::sqrt(best_dist_sq) : 0.0;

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
    const std::string resolved_surface =
        surface_id.empty() ? ca.surface_id : std::string(surface_id);
    const ClearanceResult cb = query_clearance(mesh, b, resolved_surface);
    const math::Vec3 mid = (a + b) * 0.5;
    const ClearanceResult cm = query_clearance(mesh, mid, resolved_surface);

    const double endpoint_min =
        std::min({ca.signed_clearance_m, cb.signed_clearance_m, cm.signed_clearance_m});
    if (!ca.inside || !cb.inside || !cm.inside) {
        return endpoint_min;
    }

    const auto surf_idx = mesh.find_surface_index(resolved_surface);
    if (!surf_idx.has_value()) {
        return endpoint_min;
    }
    const auto& surf = mesh.surface(*surf_idx);
    double best_dist_sq = endpoint_min * endpoint_min;
    const math::Vec2 a_xy = a.xy();
    const math::Vec2 b_xy = b.xy();

    surf.boundary_bvh.query_nearest_segment(
        a_xy,
        b_xy,
        best_dist_sq,
        [&](std::uint32_t edge_idx, double& current_best_d2) {
            const auto& edge = surf.boundary_edges[edge_idx];
            const double d =
                math::segment_segment_distance_2d(a_xy, b_xy, edge.a.xy(), edge.b.xy());
            const double d2 = d * d;
            if (d2 < current_best_d2) {
                current_best_d2 = d2;
            }
        }
    );
    return std::sqrt(best_dist_sq);
}

}  // namespace gen_crowds::nav
