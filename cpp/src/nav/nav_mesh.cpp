#include "gen_crowds/nav/nav_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace gen_crowds::nav {
namespace {

bool convex_polygons_overlap_2d(
    const std::vector<math::Vec3>& vertices,
    const ConvexPolygon& a,
    const ConvexPolygon& b,
    double sep_eps = 1e-7
) noexcept {
    const auto separated_by_edges = [&](const ConvexPolygon& poly_edges,
                                        const ConvexPolygon& poly_other) noexcept {
        const std::size_t n = poly_edges.vertex_indices.size();
        for (std::size_t i = 0; i < n; ++i) {
            const math::Vec2 p0 =
                vertices[static_cast<std::size_t>(poly_edges.vertex_indices[i])].xy();
            const math::Vec2 p1 =
                vertices[static_cast<std::size_t>(poly_edges.vertex_indices[(i + 1) % n])].xy();
            const math::Vec2 edge = p1 - p0;
            const math::Vec2 axis = math::normalized_or_zero({edge.y, -edge.x});
            if (math::norm_sq(axis) <= 1e-24) {
                continue;
            }
            double min_a = std::numeric_limits<double>::infinity();
            double max_a = -std::numeric_limits<double>::infinity();
            for (const std::int32_t idx : poly_edges.vertex_indices) {
                const double proj =
                    math::dot(vertices[static_cast<std::size_t>(idx)].xy(), axis);
                min_a = std::min(min_a, proj);
                max_a = std::max(max_a, proj);
            }
            double min_b = std::numeric_limits<double>::infinity();
            double max_b = -std::numeric_limits<double>::infinity();
            for (const std::int32_t idx : poly_other.vertex_indices) {
                const double proj =
                    math::dot(vertices[static_cast<std::size_t>(idx)].xy(), axis);
                min_b = std::min(min_b, proj);
                max_b = std::max(max_b, proj);
            }
            if (max_a <= min_b + sep_eps || max_b <= min_a + sep_eps) {
                return true;
            }
        }
        return false;
    };

    if (separated_by_edges(a, b)) {
        return false;
    }
    if (separated_by_edges(b, a)) {
        return false;
    }
    return true;
}

double nearest_boundary_distance_2d(
    const SurfaceData& surf, const math::Vec2& p_xy
) noexcept {
    if (surf.boundary_edges.empty()) {
        return 0.0;
    }
    double best_d2 = std::numeric_limits<double>::infinity();
    surf.boundary_bvh.query_nearest(
        p_xy,
        best_d2,
        [&surf, &p_xy](std::uint32_t edge_idx, double& current_best_d2) {
            const auto& edge = surf.boundary_edges[edge_idx];
            const math::Vec2 closest =
                math::closest_point_on_segment_2d(p_xy, edge.a.xy(), edge.b.xy());
            const double d2 = math::norm_sq(p_xy - closest);
            if (d2 < current_best_d2) {
                current_best_d2 = d2;
            }
        }
    );
    return std::isfinite(best_d2) ? std::sqrt(best_d2) : 0.0;
}

}  // namespace

bool PortalData::role_permitted(std::string_view role) const noexcept {
    if (allowed_roles.empty()) {
        return true;
    }
    return std::any_of(
        allowed_roles.begin(),
        allowed_roles.end(),
        [role](const std::string& candidate) { return candidate == role; }
    );
}

bool PortalData::can_traverse(
    std::string_view from_surface, std::string_view to_surface, std::string_view role
) const noexcept {
    if (!allowed || lane_capacity <= 0 || !role_permitted(role)) {
        return false;
    }
    if (from_surface == from_surface_id && to_surface == to_surface_id) {
        return true;
    }
    if (bidirectional && from_surface == to_surface_id && to_surface == from_surface_id) {
        return true;
    }
    return false;
}

std::optional<std::string_view> PortalData::destination_from(
    std::string_view from_surface, std::string_view role
) const noexcept {
    if (!allowed || lane_capacity <= 0 || !role_permitted(role)) {
        return std::nullopt;
    }
    if (from_surface == from_surface_id) {
        return std::string_view(to_surface_id);
    }
    if (bidirectional && from_surface == to_surface_id) {
        return std::string_view(from_surface_id);
    }
    return std::nullopt;
}

bool BottleneckData::role_permitted(std::string_view role) const noexcept {
    if (allowed_roles.empty()) {
        return true;
    }
    return std::any_of(
        allowed_roles.begin(),
        allowed_roles.end(),
        [role](const std::string& candidate) { return candidate == role; }
    );
}

std::size_t NavMesh::add_surface(
    std::string id,
    std::vector<math::Vec3> vertices,
    std::vector<TriangleIndices> triangles
) {
    if (triangles.empty()) {
        throw std::invalid_argument("Surface '" + id + "' must have at least 1 triangle");
    }
    std::vector<PolygonInput> polygons;
    polygons.reserve(triangles.size());
    for (const auto& tri : triangles) {
        PolygonInput poly;
        poly.vertex_indices = {tri.i0, tri.i1, tri.i2};
        polygons.push_back(std::move(poly));
    }
    return add_convex_surface(std::move(id), std::move(vertices), std::move(polygons));
}

std::size_t NavMesh::add_convex_surface(
    std::string id,
    std::vector<math::Vec3> vertices,
    std::vector<PolygonInput> polygon_inputs
) {
    if (id.empty()) {
        throw std::invalid_argument("Surface id must be non-empty");
    }
    if (surface_indices_.contains(id)) {
        throw std::invalid_argument("Duplicate surface id: " + id);
    }
    if (vertices.size() < 3) {
        throw std::invalid_argument("Surface '" + id + "' must have at least 3 vertices");
    }
    if (polygon_inputs.empty()) {
        throw std::invalid_argument("Surface '" + id + "' must have at least 1 polygon");
    }

    math::Vec3 surf_bbox_min{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
    };
    math::Vec3 surf_bbox_max{
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };
    double sum_z = 0.0;
    for (const auto& v : vertices) {
        if (!math::is_finite(v)) {
            throw std::invalid_argument("Surface '" + id + "' contains non-finite vertex");
        }
        surf_bbox_min.x = std::min(surf_bbox_min.x, v.x);
        surf_bbox_min.y = std::min(surf_bbox_min.y, v.y);
        surf_bbox_min.z = std::min(surf_bbox_min.z, v.z);
        surf_bbox_max.x = std::max(surf_bbox_max.x, v.x);
        surf_bbox_max.y = std::max(surf_bbox_max.y, v.y);
        surf_bbox_max.z = std::max(surf_bbox_max.z, v.z);
        sum_z += v.z;
    }

    const auto num_vertices = static_cast<std::int64_t>(vertices.size());

    struct EdgeIncident {
        std::int32_t poly_index{0};
        std::size_t edge_index{0};
        std::int32_t dir_a{0};
        std::int32_t dir_b{0};
    };
    std::map<std::pair<std::int32_t, std::int32_t>, std::vector<EdgeIncident>> edge_map;

    std::vector<ConvexPolygon> polygons;
    polygons.reserve(polygon_inputs.size());
    std::vector<Aabb2D> poly_bounds;
    poly_bounds.reserve(polygon_inputs.size());

    for (std::size_t p_idx = 0; p_idx < polygon_inputs.size(); ++p_idx) {
        const auto& input = polygon_inputs[p_idx];
        if (input.vertex_indices.size() < 3) {
            throw std::invalid_argument(
                "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                " must have at least 3 vertices"
            );
        }
        if (!std::isfinite(input.traversal_cost) || input.traversal_cost <= 0.0) {
            throw std::invalid_argument(
                "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                " traversal_cost must be positive and finite"
            );
        }

        std::unordered_set<std::int32_t> seen_v;
        seen_v.reserve(input.vertex_indices.size());
        for (const std::int32_t vi : input.vertex_indices) {
            if (vi < 0 || static_cast<std::int64_t>(vi) >= num_vertices) {
                throw std::invalid_argument(
                    "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                    " contains out-of-range vertex index"
                );
            }
            if (!seen_v.insert(vi).second) {
                throw std::invalid_argument(
                    "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                    " contains duplicate vertex index"
                );
            }
        }

        std::vector<std::int32_t> ring = input.vertex_indices;
        const std::size_t n = ring.size();

        // Compute signed 2D shoelace area and normalize to CCW in XY.
        double area2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& va = vertices[static_cast<std::size_t>(ring[i])];
            const auto& vb = vertices[static_cast<std::size_t>(ring[(i + 1) % n])];
            area2 += va.x * vb.y - vb.x * va.y;
        }
        if (std::abs(area2) <= 1e-12) {
            throw std::invalid_argument(
                "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                " is degenerate (zero XY area)"
            );
        }
        if (area2 < 0.0) {
            std::reverse(ring.begin(), ring.end());
        }

        // Validate convexity (no reflex angles > 180 deg) and winding number == 1 in XY.
        // Collinear vertices (180 deg) along split manifold edges are allowed; backtracking reversals (0 deg) are rejected.
        double total_turn = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const math::Vec2 v_prev =
                vertices[static_cast<std::size_t>(ring[(i + n - 1) % n])].xy();
            const math::Vec2 v_curr = vertices[static_cast<std::size_t>(ring[i])].xy();
            const math::Vec2 v_next = vertices[static_cast<std::size_t>(ring[(i + 1) % n])].xy();
            const math::Vec2 e1 = v_curr - v_prev;
            const math::Vec2 e2 = v_next - v_curr;
            const double len1 = math::norm(e1);
            const double len2 = math::norm(e2);
            if (len1 <= 1e-9 || len2 <= 1e-9) {
                throw std::invalid_argument(
                    "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                    " has zero-length edge"
                );
            }
            const double cz = math::cross_z(e1, e2);
            const double dt = math::dot(e1, e2);
            const double concave_tol =
                std::max(1e-8 * len1 * len2, 1e-7 * std::max(len1, len2));
            if (cz < -concave_tol) {
                throw std::invalid_argument(
                    "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                    " is concave in XY"
                );
            }
            if (std::abs(cz) <= 1e-8 * len1 * len2 && dt < 0.0) {
                throw std::invalid_argument(
                    "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                    " contains a degenerate 180-degree edge reversal"
                );
            }
            total_turn += std::atan2(std::max(0.0, cz), dt);
        }
        if (std::abs(total_turn - 2.0 * std::numbers::pi) > 1e-2) {
            throw std::invalid_argument(
                "Surface '" + id + "' polygon " + std::to_string(p_idx) +
                " is self-intersecting in XY"
            );
        }

        // Compute bounds and 3D Newell plane normal.
        ConvexPolygon poly;
        poly.vertex_indices = std::move(ring);
        poly.neighbors.assign(n, -1);
        poly.edge_clearances_m.assign(n, 0.0);
        poly.area_tag = input.area_tag.empty() ? "walkable" : input.area_tag;
        poly.traversal_cost = input.traversal_cost;

        poly.bbox_min = {
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
        };
        poly.bbox_max = {
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
        };
        math::Vec3 normal_accum{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < n; ++i) {
            const auto& va = vertices[static_cast<std::size_t>(poly.vertex_indices[i])];
            const auto& vb = vertices[static_cast<std::size_t>(poly.vertex_indices[(i + 1) % n])];
            poly.bbox_min.x = std::min(poly.bbox_min.x, va.x);
            poly.bbox_min.y = std::min(poly.bbox_min.y, va.y);
            poly.bbox_min.z = std::min(poly.bbox_min.z, va.z);
            poly.bbox_max.x = std::max(poly.bbox_max.x, va.x);
            poly.bbox_max.y = std::max(poly.bbox_max.y, va.y);
            poly.bbox_max.z = std::max(poly.bbox_max.z, va.z);
            normal_accum.x += (va.y - vb.y) * (va.z + vb.z);
            normal_accum.y += (va.z - vb.z) * (va.x + vb.x);
            normal_accum.z += (va.x - vb.x) * (va.y + vb.y);

            const std::int32_t ea = poly.vertex_indices[i];
            const std::int32_t eb = poly.vertex_indices[(i + 1) % n];
            const auto key = std::make_pair(std::min(ea, eb), std::max(ea, eb));
            edge_map[key].push_back({static_cast<std::int32_t>(p_idx), i, ea, eb});
        }
        poly.plane_normal = math::normalized_or_up(normal_accum);
        if (poly.plane_normal.z < 0.0) {
            poly.plane_normal = poly.plane_normal * -1.0;
        }
        const double nz_clamped = std::clamp(poly.plane_normal.z, -1.0, 1.0);
        poly.slope_deg = std::acos(nz_clamped) * (180.0 / std::numbers::pi);

        Aabb2D box;
        box.min_x = poly.bbox_min.x;
        box.min_y = poly.bbox_min.y;
        box.max_x = poly.bbox_max.x;
        box.max_y = poly.bbox_max.y;
        poly_bounds.push_back(box);
        polygons.push_back(std::move(poly));
    }

    // Build manifold adjacency and extract boundary edges.
    std::vector<BoundaryEdge> boundary_edges;
    std::vector<Aabb2D> boundary_bounds;
    std::vector<bool> vertex_on_boundary(vertices.size(), false);

    for (const auto& [key, incidents] : edge_map) {
        (void)key;
        if (incidents.size() > 2) {
            throw std::invalid_argument(
                "Surface '" + id + "' contains non-manifold edge shared by " +
                std::to_string(incidents.size()) + " polygons"
            );
        }
        if (incidents.size() == 2) {
            const auto& inc0 = incidents[0];
            const auto& inc1 = incidents[1];
            if (inc0.dir_a == inc1.dir_a && inc0.dir_b == inc1.dir_b) {
                throw std::invalid_argument(
                    "Surface '" + id + "' contains XY-overlapping polygons sharing directed edge"
                );
            }
            polygons[static_cast<std::size_t>(inc0.poly_index)].neighbors[inc0.edge_index] =
                inc1.poly_index;
            polygons[static_cast<std::size_t>(inc1.poly_index)].neighbors[inc1.edge_index] =
                inc0.poly_index;
        } else if (incidents.size() == 1) {
            const auto& inc = incidents[0];
            const auto& va = vertices[static_cast<std::size_t>(inc.dir_a)];
            const auto& vb = vertices[static_cast<std::size_t>(inc.dir_b)];
            const math::Vec2 edge_dir = vb.xy() - va.xy();
            // For CCW polygons, outward normal lies to the right of (va -> vb).
            const math::Vec2 outward = math::normalized_or_zero({edge_dir.y, -edge_dir.x});
            boundary_edges.push_back(
                {inc.dir_a, inc.dir_b, va, vb, outward, inc.poly_index}
            );
            Aabb2D eb;
            eb.expand(va.xy());
            eb.expand(vb.xy());
            boundary_bounds.push_back(eb);
            vertex_on_boundary[static_cast<std::size_t>(inc.dir_a)] = true;
            vertex_on_boundary[static_cast<std::size_t>(inc.dir_b)] = true;
        }
    }

    SurfaceData data;
    data.id = id;
    data.vertices = std::move(vertices);
    data.polygons = std::move(polygons);
    data.boundary_edges = std::move(boundary_edges);
    data.bbox_min = surf_bbox_min;
    data.bbox_max = surf_bbox_max;
    data.mean_z = sum_z / static_cast<double>(data.vertices.size());
    data.polygon_bvh.build(poly_bounds);
    data.boundary_bvh.build(boundary_bounds);

    // Enforce ADR-0001 strict 2.5D non-overlapping invariant across all polygon pairs.
    for (std::size_t i = 0; i < data.polygons.size(); ++i) {
        data.polygon_bvh.query_aabb(
            poly_bounds[i],
            -1e-7,
            [&](std::uint32_t j_u32) {
                const std::size_t j = static_cast<std::size_t>(j_u32);
                if (j <= i) {
                    return;
                }
                if (convex_polygons_overlap_2d(data.vertices, data.polygons[i], data.polygons[j])) {
                    throw std::invalid_argument(
                        "Surface '" + id + "' contains XY-overlapping polygons (" +
                        std::to_string(i) + " and " + std::to_string(j) +
                        "); split vertically overlapping levels into separate ConvexNavSurface instances"
                    );
                }
            }
        );
    }

    // Precompute exact boundary clearances at all vertices and shared internal edge midpoints.
    data.vertex_clearances_m.assign(data.vertices.size(), 0.0);
    for (std::size_t vi = 0; vi < data.vertices.size(); ++vi) {
        if (vertex_on_boundary[vi]) {
            data.vertex_clearances_m[vi] = 0.0;
        } else {
            data.vertex_clearances_m[vi] =
                nearest_boundary_distance_2d(data, data.vertices[vi].xy());
        }
    }
    for (auto& poly : data.polygons) {
        const std::size_t n = poly.vertex_indices.size();
        for (std::size_t e = 0; e < n; ++e) {
            if (poly.neighbors[e] < 0) {
                poly.edge_clearances_m[e] = 0.0;
            } else {
                const auto& va = data.vertices[static_cast<std::size_t>(poly.vertex_indices[e])];
                const auto& vb =
                    data.vertices[static_cast<std::size_t>(poly.vertex_indices[(e + 1) % n])];
                const math::Vec2 mid = (va.xy() + vb.xy()) * 0.5;
                poly.edge_clearances_m[e] = nearest_boundary_distance_2d(data, mid);
            }
        }
    }

    const std::size_t index = surfaces_.size();
    surface_indices_.emplace(data.id, index);
    surfaces_.push_back(std::move(data));
    return index;
}

std::size_t NavMesh::add_portal(PortalData portal) {
    if (portal.id.empty()) {
        throw std::invalid_argument("Portal id must be non-empty");
    }
    if (portal_indices_.contains(portal.id)) {
        throw std::invalid_argument("Duplicate portal id: " + portal.id);
    }
    if (!std::isfinite(portal.width_m) || portal.width_m <= 0.0) {
        throw std::invalid_argument("Portal '" + portal.id + "' width must be positive");
    }
    if (portal.lane_capacity < 0) {
        throw std::invalid_argument("Portal '" + portal.id + "' lane_capacity must be >= 0");
    }
    if (!math::is_finite(portal.from_point) || !math::is_finite(portal.to_point)) {
        throw std::invalid_argument("Portal '" + portal.id + "' endpoints must be finite");
    }
    if (portal.has_staging_points &&
        (!math::is_finite(portal.staging_points[0]) || !math::is_finite(portal.staging_points[1]))) {
        throw std::invalid_argument("Portal '" + portal.id + "' staging points must be finite");
    }
    if (portal.from_surface_id == portal.to_surface_id) {
        throw std::invalid_argument(
            "Portal '" + portal.id + "' cannot connect identical surfaces ('" +
            portal.from_surface_id + "'); register same-surface constrictions as Bottleneck"
        );
    }
    const auto from_idx = find_surface_index(portal.from_surface_id);
    if (!from_idx.has_value()) {
        throw std::invalid_argument(
            "Portal '" + portal.id + "' references unknown from_surface: " + portal.from_surface_id
        );
    }
    const auto to_idx = find_surface_index(portal.to_surface_id);
    if (!to_idx.has_value()) {
        throw std::invalid_argument(
            "Portal '" + portal.id + "' references unknown to_surface: " + portal.to_surface_id
        );
    }

    portal.from_surface_index = *from_idx;
    portal.to_surface_index = *to_idx;
    const std::size_t index = portals_.size();
    portal_indices_.emplace(portal.id, index);
    portals_.push_back(std::move(portal));
    return index;
}

std::size_t NavMesh::add_bottleneck(BottleneckData bottleneck) {
    if (bottleneck.id.empty()) {
        throw std::invalid_argument("Bottleneck id must be non-empty");
    }
    if (bottleneck_indices_.contains(bottleneck.id)) {
        throw std::invalid_argument("Duplicate bottleneck id: " + bottleneck.id);
    }
    const auto surf_idx = find_surface_index(bottleneck.surface_id);
    if (!surf_idx.has_value()) {
        throw std::invalid_argument(
            "Bottleneck '" + bottleneck.id + "' references unknown surface: " + bottleneck.surface_id
        );
    }
    if (!std::isfinite(bottleneck.width_m) || bottleneck.width_m <= 0.0) {
        throw std::invalid_argument("Bottleneck '" + bottleneck.id + "' width must be positive");
    }
    if (bottleneck.lane_capacity < 0) {
        throw std::invalid_argument("Bottleneck '" + bottleneck.id + "' lane_capacity must be >= 0");
    }
    if (!math::is_finite(bottleneck.cross_section[0]) ||
        !math::is_finite(bottleneck.cross_section[1])) {
        throw std::invalid_argument(
            "Bottleneck '" + bottleneck.id + "' cross_section endpoints must be finite"
        );
    }
    if (math::distance_2d(bottleneck.cross_section[0].xy(), bottleneck.cross_section[1].xy()) <=
        1e-9) {
        throw std::invalid_argument(
            "Bottleneck '" + bottleneck.id + "' cross_section endpoints must be distinct in XY"
        );
    }
    if (bottleneck.has_staging_points &&
        (!math::is_finite(bottleneck.staging_points[0]) ||
         !math::is_finite(bottleneck.staging_points[1]))) {
        throw std::invalid_argument(
            "Bottleneck '" + bottleneck.id + "' staging points must be finite"
        );
    }

    bottleneck.surface_index = *surf_idx;
    const std::size_t index = bottlenecks_.size();
    bottleneck_indices_.emplace(bottleneck.id, index);
    bottlenecks_.push_back(std::move(bottleneck));
    return index;
}

std::optional<std::size_t> NavMesh::find_surface_index(std::string_view id) const noexcept {
    const auto it = surface_indices_.find(std::string(id));
    if (it == surface_indices_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<std::size_t> NavMesh::find_portal_index(std::string_view id) const noexcept {
    const auto it = portal_indices_.find(std::string(id));
    if (it == portal_indices_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<std::size_t> NavMesh::find_bottleneck_index(std::string_view id) const noexcept {
    const auto it = bottleneck_indices_.find(std::string(id));
    if (it == bottleneck_indices_.end()) {
        return std::nullopt;
    }
    return it->second;
}

const SurfaceData& NavMesh::surface(std::size_t index) const { return surfaces_.at(index); }

const PortalData& NavMesh::portal(std::size_t index) const { return portals_.at(index); }

const BottleneckData& NavMesh::bottleneck(std::size_t index) const {
    return bottlenecks_.at(index);
}

bool NavMesh::can_traverse_portal(
    std::string_view portal_id,
    std::string_view from_surface,
    std::string_view to_surface,
    std::string_view role
) const noexcept {
    const auto idx = find_portal_index(portal_id);
    if (!idx.has_value()) {
        return false;
    }
    return portals_[*idx].can_traverse(from_surface, to_surface, role);
}

}  // namespace gen_crowds::nav
