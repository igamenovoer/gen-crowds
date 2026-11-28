#include "gen_crowds/nav/nav_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace gen_crowds::nav {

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
    if (!allowed || !role_permitted(role)) {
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
    if (!allowed || !role_permitted(role)) {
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

std::size_t NavMesh::add_surface(
    std::string id,
    std::vector<math::Vec3> vertices,
    std::vector<TriangleIndices> triangles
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
    if (triangles.empty()) {
        throw std::invalid_argument("Surface '" + id + "' must have at least 1 triangle");
    }

    math::Vec3 bbox_min{
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
    };
    math::Vec3 bbox_max{
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };
    double sum_z = 0.0;
    for (const auto& v : vertices) {
        if (!math::is_finite(v)) {
            throw std::invalid_argument("Surface '" + id + "' contains non-finite vertex");
        }
        bbox_min.x = std::min(bbox_min.x, v.x);
        bbox_min.y = std::min(bbox_min.y, v.y);
        bbox_min.z = std::min(bbox_min.z, v.z);
        bbox_max.x = std::max(bbox_max.x, v.x);
        bbox_max.y = std::max(bbox_max.y, v.y);
        bbox_max.z = std::max(bbox_max.z, v.z);
        sum_z += v.z;
    }

    const auto num_vertices = static_cast<std::int64_t>(vertices.size());
    struct EdgeRecord {
        std::int32_t a{0};
        std::int32_t b{0};
        math::Vec2 tri_centroid_xy{};
        int count{0};
    };
    std::map<std::pair<std::int32_t, std::int32_t>, EdgeRecord> edge_map;

    for (std::size_t t_idx = 0; t_idx < triangles.size(); ++t_idx) {
        const auto& tri = triangles[t_idx];
        const std::array<std::int32_t, 3> idx = {tri.i0, tri.i1, tri.i2};
        for (const auto k : idx) {
            if (k < 0 || static_cast<std::int64_t>(k) >= num_vertices) {
                throw std::invalid_argument(
                    "Surface '" + id + "' triangle index out of range"
                );
            }
        }
        const auto& v0 = vertices[static_cast<std::size_t>(tri.i0)];
        const auto& v1 = vertices[static_cast<std::size_t>(tri.i1)];
        const auto& v2 = vertices[static_cast<std::size_t>(tri.i2)];
        const double area2 = std::abs(math::cross_z(v1.xy() - v0.xy(), v2.xy() - v0.xy()));
        if (area2 <= 1e-12) {
            throw std::invalid_argument(
                "Surface '" + id + "' contains a degenerate zero-area triangle"
            );
        }
        const math::Vec2 centroid{
            (v0.x + v1.x + v2.x) / 3.0,
            (v0.y + v1.y + v2.y) / 3.0,
        };
        const std::array<std::pair<std::int32_t, std::int32_t>, 3> edges = {{
            {tri.i0, tri.i1},
            {tri.i1, tri.i2},
            {tri.i2, tri.i0},
        }};
        for (const auto& [ea, eb] : edges) {
            const auto key = std::make_pair(std::min(ea, eb), std::max(ea, eb));
            auto& rec = edge_map[key];
            if (rec.count == 0) {
                rec.a = ea;
                rec.b = eb;
                rec.tri_centroid_xy = centroid;
            }
            rec.count += 1;
        }
    }

    std::vector<BoundaryEdge> boundary_edges;
    for (const auto& [key, rec] : edge_map) {
        (void)key;
        if (rec.count != 1) {
            continue;
        }
        const auto& va = vertices[static_cast<std::size_t>(rec.a)];
        const auto& vb = vertices[static_cast<std::size_t>(rec.b)];
        const math::Vec2 edge_dir = vb.xy() - va.xy();
        math::Vec2 normal = math::normalized_or_zero({-edge_dir.y, edge_dir.x});
        const math::Vec2 mid = (va.xy() + vb.xy()) * 0.5;
        if (math::dot(normal, rec.tri_centroid_xy - mid) > 0.0) {
            normal = normal * -1.0;
        }
        boundary_edges.push_back({va, vb, normal});
    }

    SurfaceData data;
    data.id = id;
    data.vertices = std::move(vertices);
    data.triangles = std::move(triangles);
    data.boundary_edges = std::move(boundary_edges);
    data.bbox_min = bbox_min;
    data.bbox_max = bbox_max;
    data.mean_z = sum_z / static_cast<double>(data.vertices.size());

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
    if (!math::is_finite(portal.from_point) || !math::is_finite(portal.to_point)) {
        throw std::invalid_argument("Portal '" + portal.id + "' endpoints must be finite");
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

const SurfaceData& NavMesh::surface(std::size_t index) const { return surfaces_.at(index); }

const PortalData& NavMesh::portal(std::size_t index) const { return portals_.at(index); }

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
