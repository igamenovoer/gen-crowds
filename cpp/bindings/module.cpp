#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "gen_crowds/nav/clearance.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"
#include "gen_crowds/nav/pathfinder.hpp"
#include "gen_crowds/nav/prep.hpp"
#include "gen_crowds/sim/types.hpp"
#include "gen_crowds/sim/world_stepper.hpp"
#include "gen_crowds/version.hpp"

namespace nb = nanobind;

namespace {

using gen_crowds::math::Vec2;
using gen_crowds::math::Vec3;
using gen_crowds::nav::BottleneckData;
using gen_crowds::nav::ClearanceResult;
using gen_crowds::nav::NavMesh;
using gen_crowds::nav::NavMeshPathfinder;
using gen_crowds::nav::PathResult;
using gen_crowds::nav::PolygonInput;
using gen_crowds::nav::PortalData;
using gen_crowds::nav::PortalGeometryMode;
using gen_crowds::nav::PrepConfig;
using gen_crowds::nav::PrepReport;
using gen_crowds::nav::PreparedNavSurfaceData;
using gen_crowds::nav::PreparedSurfaceBatchData;
using gen_crowds::nav::StubPathfinder;
using gen_crowds::nav::SurfaceData;
using gen_crowds::nav::SurfaceQueryResult;
using gen_crowds::nav::TriangleIndices;
using gen_crowds::sim::AgentParams;
using gen_crowds::sim::AgentState;
using gen_crowds::sim::NeighborInfo;
using gen_crowds::sim::NotImplementedError;
using gen_crowds::sim::SteeringCommand;
using gen_crowds::sim::SteeringKind;
using gen_crowds::sim::WorldStepper;

Vec3 tuple_to_vec3(const std::array<double, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
Vec2 tuple_to_vec2(const std::array<double, 2>& a) noexcept { return {a[0], a[1]}; }
std::array<double, 3> vec3_to_tuple(const Vec3& v) noexcept { return {v.x, v.y, v.z}; }
std::array<double, 2> vec2_to_tuple(const Vec2& v) noexcept { return {v.x, v.y}; }

std::vector<Vec3> ndarray_to_vec3s(
    nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> arr
) {
    const std::size_t n = arr.shape(0);
    const double* data = arr.data();
    std::vector<Vec3> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back({data[3 * i], data[3 * i + 1], data[3 * i + 2]});
    }
    return out;
}

std::vector<TriangleIndices> ndarray_to_triangles(
    nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> arr
) {
    const std::size_t n = arr.shape(0);
    const std::int32_t* data = arr.data();
    std::vector<TriangleIndices> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back({data[3 * i], data[3 * i + 1], data[3 * i + 2]});
    }
    return out;
}

class NavWorld {
public:
    NavWorld() : mesh_(std::make_shared<NavMesh>()) {}

    std::size_t add_surface(
        const std::string& id,
        nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> vertices_arr,
        nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> triangles_arr
    ) {
        return mesh_->add_surface(
            id, ndarray_to_vec3s(vertices_arr), ndarray_to_triangles(triangles_arr)
        );
    }

    std::size_t add_convex_surface(
        const std::string& id,
        nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> vertices_arr,
        const std::vector<std::vector<std::int32_t>>& polygon_indices,
        const std::vector<std::string>& area_tags,
        const std::vector<double>& traversal_costs
    ) {
        if (!area_tags.empty() && area_tags.size() != polygon_indices.size()) {
            throw std::invalid_argument("area_tags length must match polygon_indices length");
        }
        if (!traversal_costs.empty() && traversal_costs.size() != polygon_indices.size()) {
            throw std::invalid_argument("traversal_costs length must match polygon_indices length");
        }
        std::vector<PolygonInput> inputs;
        inputs.reserve(polygon_indices.size());
        for (std::size_t i = 0; i < polygon_indices.size(); ++i) {
            PolygonInput pin;
            pin.vertex_indices = polygon_indices[i];
            pin.area_tag = area_tags.empty() ? "walkable" : area_tags[i];
            pin.traversal_cost = traversal_costs.empty() ? 1.0 : traversal_costs[i];
            inputs.push_back(std::move(pin));
        }
        return mesh_->add_convex_surface(id, ndarray_to_vec3s(vertices_arr), std::move(inputs));
    }

    std::size_t add_portal(
        const std::string& id,
        const std::string& kind,
        const std::string& from_surface_id,
        const std::string& to_surface_id,
        const std::array<double, 3>& from_point,
        const std::array<double, 3>& to_point,
        double width_m,
        bool bidirectional,
        bool allowed,
        const std::vector<std::string>& allowed_roles,
        PortalGeometryMode geometry_mode,
        std::int32_t lane_capacity,
        const std::optional<std::pair<std::array<double, 3>, std::array<double, 3>>>& staging_points
    ) {
        PortalData p;
        p.id = id;
        p.kind = kind;
        p.geometry_mode = geometry_mode;
        p.from_surface_id = from_surface_id;
        p.to_surface_id = to_surface_id;
        p.from_point = tuple_to_vec3(from_point);
        p.to_point = tuple_to_vec3(to_point);
        p.width_m = width_m;
        p.bidirectional = bidirectional;
        p.allowed = allowed;
        p.allowed_roles = allowed_roles;
        p.lane_capacity = lane_capacity;
        if (staging_points.has_value()) {
            p.has_staging_points = true;
            p.staging_points = {
                tuple_to_vec3(staging_points->first),
                tuple_to_vec3(staging_points->second),
            };
        }
        return mesh_->add_portal(std::move(p));
    }

    std::size_t add_bottleneck(
        const std::string& id,
        const std::string& surface_id,
        const std::string& kind,
        const std::pair<std::array<double, 3>, std::array<double, 3>>& cross_section,
        double width_m,
        std::int32_t lane_capacity,
        const std::optional<std::pair<std::array<double, 3>, std::array<double, 3>>>& staging_points,
        bool allowed,
        const std::vector<std::string>& allowed_roles
    ) {
        BottleneckData bn;
        bn.id = id;
        bn.surface_id = surface_id;
        bn.kind = kind;
        bn.cross_section = {
            tuple_to_vec3(cross_section.first),
            tuple_to_vec3(cross_section.second),
        };
        bn.width_m = width_m;
        bn.lane_capacity = lane_capacity;
        if (staging_points.has_value()) {
            bn.has_staging_points = true;
            bn.staging_points = {
                tuple_to_vec3(staging_points->first),
                tuple_to_vec3(staging_points->second),
            };
        }
        bn.allowed = allowed;
        bn.allowed_roles = allowed_roles;
        return mesh_->add_bottleneck(std::move(bn));
    }

    std::size_t surface_count() const noexcept { return mesh_->surface_count(); }
    std::size_t portal_count() const noexcept { return mesh_->portal_count(); }
    std::size_t bottleneck_count() const noexcept { return mesh_->bottleneck_count(); }

    std::vector<std::string> surface_ids() const {
        std::vector<std::string> ids;
        ids.reserve(mesh_->surface_count());
        for (const auto& s : mesh_->surfaces()) {
            ids.push_back(s.id);
        }
        return ids;
    }

    std::vector<std::string> portal_ids() const {
        std::vector<std::string> ids;
        ids.reserve(mesh_->portal_count());
        for (const auto& p : mesh_->portals()) {
            ids.push_back(p.id);
        }
        return ids;
    }

    std::vector<std::string> bottleneck_ids() const {
        std::vector<std::string> ids;
        ids.reserve(mesh_->bottleneck_count());
        for (const auto& b : mesh_->bottlenecks()) {
            ids.push_back(b.id);
        }
        return ids;
    }

    const SurfaceData& require_surface(const std::string& surface_id) const {
        const auto idx = mesh_->find_surface_index(surface_id);
        if (!idx.has_value()) {
            throw std::invalid_argument("Unknown surface id: " + surface_id);
        }
        return mesh_->surface(*idx);
    }

    std::size_t surface_polygon_count(const std::string& surface_id) const {
        return require_surface(surface_id).polygons.size();
    }

    std::size_t surface_boundary_edge_count(const std::string& surface_id) const {
        return require_surface(surface_id).boundary_edges.size();
    }

    std::vector<double> surface_vertex_clearances(const std::string& surface_id) const {
        return require_surface(surface_id).vertex_clearances_m;
    }

    std::vector<std::int32_t> surface_polygon_vertices(
        const std::string& surface_id, std::size_t polygon_index
    ) const {
        return require_surface(surface_id).polygons.at(polygon_index).vertex_indices;
    }

    std::vector<std::int32_t> surface_polygon_neighbors(
        const std::string& surface_id, std::size_t polygon_index
    ) const {
        return require_surface(surface_id).polygons.at(polygon_index).neighbors;
    }

    std::vector<double> surface_polygon_edge_clearances(
        const std::string& surface_id, std::size_t polygon_index
    ) const {
        return require_surface(surface_id).polygons.at(polygon_index).edge_clearances_m;
    }

    double surface_polygon_slope_deg(
        const std::string& surface_id, std::size_t polygon_index
    ) const {
        return require_surface(surface_id).polygons.at(polygon_index).slope_deg;
    }

    std::array<double, 3> surface_polygon_plane_normal(
        const std::string& surface_id, std::size_t polygon_index
    ) const {
        return vec3_to_tuple(
            require_surface(surface_id).polygons.at(polygon_index).plane_normal
        );
    }

    std::vector<std::tuple<std::array<double, 3>, std::array<double, 3>, std::array<double, 2>>>
    surface_boundary_edges(const std::string& surface_id) const {
        const auto& surf = require_surface(surface_id);
        std::vector<std::tuple<std::array<double, 3>, std::array<double, 3>, std::array<double, 2>>>
            out;
        out.reserve(surf.boundary_edges.size());
        for (const auto& be : surf.boundary_edges) {
            out.emplace_back(
                vec3_to_tuple(be.a), vec3_to_tuple(be.b), vec2_to_tuple(be.outward_normal_xy)
            );
        }
        return out;
    }

    bool can_traverse_portal(
        const std::string& portal_id,
        const std::string& from_surface,
        const std::string& to_surface,
        const std::string& role
    ) const noexcept {
        return mesh_->can_traverse_portal(portal_id, from_surface, to_surface, role);
    }

    SurfaceQueryResult locate_surface(
        const std::array<double, 3>& point,
        const std::string& preferred_surface_id,
        double vertical_tolerance_m
    ) const {
        return gen_crowds::nav::locate_surface(
            *mesh_, tuple_to_vec3(point), preferred_surface_id, vertical_tolerance_m
        );
    }

    ClearanceResult query_clearance(
        const std::array<double, 3>& point, const std::string& surface_id
    ) const {
        return gen_crowds::nav::query_clearance(*mesh_, tuple_to_vec3(point), surface_id);
    }

    double segment_clearance(
        const std::array<double, 3>& a,
        const std::array<double, 3>& b,
        const std::string& surface_id
    ) const {
        return gen_crowds::nav::segment_clearance(
            *mesh_, tuple_to_vec3(a), tuple_to_vec3(b), surface_id
        );
    }

    PathResult find_path(
        const std::array<double, 3>& start,
        const std::string& start_surface,
        const std::array<double, 3>& goal,
        const std::string& goal_surface,
        const std::string& role,
        double planning_radius_m
    ) const {
        const NavMeshPathfinder pf;
        return pf.find_path(
            *mesh_,
            tuple_to_vec3(start),
            start_surface,
            tuple_to_vec3(goal),
            goal_surface,
            role,
            planning_radius_m
        );
    }

    PathResult find_stub_path(
        const std::array<double, 3>& start,
        const std::string& start_surface,
        const std::array<double, 3>& goal,
        const std::string& goal_surface,
        const std::string& role
    ) const {
        return find_path(start, start_surface, goal, goal_surface, role, 0.0);
    }

    std::shared_ptr<const NavMesh> mesh() const noexcept { return mesh_; }

private:
    std::shared_ptr<NavMesh> mesh_;
};

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "C++20 core extension module for gen-crowds.";

    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const NotImplementedError& err) {
            PyErr_SetString(PyExc_NotImplementedError, err.what());
        }
    });

    m.def("core_version", &gen_crowds::core_version, "Return the compiled C++ core library version.");
    m.def("cpp_standard", &gen_crowds::cpp_standard, "Return the C++ standard value used to compile the core library.");

    nb::enum_<SteeringKind>(m, "SteeringKind")
        .value("STUB", SteeringKind::Stub)
        .value("POWERLAW", SteeringKind::PowerLaw)
        .value("ORCA", SteeringKind::Orca);

    nb::enum_<PortalGeometryMode>(m, "PortalGeometryMode")
        .value("OFF_MESH_LINK", PortalGeometryMode::OffMeshLink)
        .value("ON_MESH_SEAM", PortalGeometryMode::OnMeshSeam);

    nb::class_<SurfaceQueryResult>(m, "SurfaceQueryResult")
        .def_ro("on_surface", &SurfaceQueryResult::on_surface)
        .def_ro("surface_index", &SurfaceQueryResult::surface_index)
        .def_ro("surface_id", &SurfaceQueryResult::surface_id)
        .def_ro("polygon_index", &SurfaceQueryResult::polygon_index)
        .def_ro("elevation_z", &SurfaceQueryResult::elevation_z)
        .def_ro("horizontal_distance_m", &SurfaceQueryResult::horizontal_distance_m);

    nb::class_<ClearanceResult>(m, "ClearanceResult")
        .def_ro("inside", &ClearanceResult::inside)
        .def_ro("surface_id", &ClearanceResult::surface_id)
        .def_ro("elevation_z", &ClearanceResult::elevation_z)
        .def_ro("signed_clearance_m", &ClearanceResult::signed_clearance_m)
        .def_prop_ro("outward_normal_xy", [](const ClearanceResult& r) {
            return vec2_to_tuple(r.outward_normal_xy);
        })
        .def_prop_ro("nearest_boundary_xy", [](const ClearanceResult& r) {
            return vec2_to_tuple(r.nearest_boundary_xy);
        });

    nb::class_<PathResult>(m, "PathResult")
        .def_ro("found", &PathResult::found)
        .def_ro("portal_ids", &PathResult::portal_ids)
        .def_ro("bottleneck_ids", &PathResult::bottleneck_ids)
        .def_ro("total_cost", &PathResult::total_cost)
        .def_prop_ro("waypoints", [](const PathResult& r) {
            std::vector<std::array<double, 3>> out;
            out.reserve(r.waypoints.size());
            for (const auto& pt : r.waypoints) {
                out.push_back(vec3_to_tuple(pt));
            }
            return out;
        });

    nb::class_<BottleneckData>(m, "BottleneckData")
        .def_ro("id", &BottleneckData::id)
        .def_ro("surface_id", &BottleneckData::surface_id)
        .def_ro("kind", &BottleneckData::kind)
        .def_prop_ro("cross_section", [](const BottleneckData& b) {
            return std::make_pair(
                vec3_to_tuple(b.cross_section[0]), vec3_to_tuple(b.cross_section[1])
            );
        })
        .def_ro("width_m", &BottleneckData::width_m)
        .def_ro("lane_capacity", &BottleneckData::lane_capacity)
        .def_prop_ro("staging_points", [](const BottleneckData& b)
            -> std::optional<std::pair<std::array<double, 3>, std::array<double, 3>>> {
            if (!b.has_staging_points) {
                return std::nullopt;
            }
            return std::make_pair(
                vec3_to_tuple(b.staging_points[0]), vec3_to_tuple(b.staging_points[1])
            );
        })
        .def_ro("allowed", &BottleneckData::allowed)
        .def_ro("allowed_roles", &BottleneckData::allowed_roles);

    nb::class_<PrepConfig>(m, "PrepConfig")
        .def(nb::init<>())
        .def_rw("weld_eps_m", &PrepConfig::weld_eps_m)
        .def_rw("min_triangle_area_m2", &PrepConfig::min_triangle_area_m2)
        .def_rw("max_slope_deg", &PrepConfig::max_slope_deg)
        .def_rw("max_merge_angle_deg", &PrepConfig::max_merge_angle_deg)
        .def_rw("max_polygon_vertices", &PrepConfig::max_polygon_vertices)
        .def_rw("fix_t_junctions", &PrepConfig::fix_t_junctions)
        .def_rw("t_junction_eps_m", &PrepConfig::t_junction_eps_m)
        .def_rw("ring_simplify_eps_m", &PrepConfig::ring_simplify_eps_m)
        .def_rw("default_area_tag", &PrepConfig::default_area_tag)
        .def_rw("default_traversal_cost", &PrepConfig::default_traversal_cost);

    nb::class_<PrepReport>(m, "PrepReport")
        .def_ro("input_triangles", &PrepReport::input_triangles)
        .def_ro("input_rings", &PrepReport::input_rings)
        .def_ro("welded_vertices", &PrepReport::welded_vertices)
        .def_ro("dropped_degenerate_triangles", &PrepReport::dropped_degenerate_triangles)
        .def_ro("dropped_slope_triangles", &PrepReport::dropped_slope_triangles)
        .def_ro("duplicate_triangles_dropped", &PrepReport::duplicate_triangles_dropped)
        .def_ro("t_junction_splits", &PrepReport::t_junction_splits)
        .def_ro("non_manifold_faces_dropped", &PrepReport::non_manifold_faces_dropped)
        .def_ro("output_surfaces", &PrepReport::output_surfaces)
        .def_ro("output_polygons", &PrepReport::output_polygons)
        .def_ro("boundary_edges", &PrepReport::boundary_edges)
        .def_ro("warnings", &PrepReport::warnings);

    nb::class_<PreparedNavSurfaceData>(m, "PreparedNavSurfaceData")
        .def_ro("surface_id", &PreparedNavSurfaceData::surface_id)
        .def_prop_ro("vertices", [](const PreparedNavSurfaceData& s) {
            std::vector<std::array<double, 3>> out;
            out.reserve(s.vertices.size());
            for (const auto& v : s.vertices) {
                out.push_back(vec3_to_tuple(v));
            }
            return out;
        })
        .def_prop_ro("polygon_indices", [](const PreparedNavSurfaceData& s) {
            std::vector<std::vector<std::int32_t>> out;
            out.reserve(s.polygons.size());
            for (const auto& p : s.polygons) {
                out.push_back(p.vertex_indices);
            }
            return out;
        })
        .def_prop_ro("area_tags", [](const PreparedNavSurfaceData& s) {
            std::vector<std::string> out;
            out.reserve(s.polygons.size());
            for (const auto& p : s.polygons) {
                out.push_back(p.area_tag);
            }
            return out;
        })
        .def_prop_ro("traversal_costs", [](const PreparedNavSurfaceData& s) {
            std::vector<double> out;
            out.reserve(s.polygons.size());
            for (const auto& p : s.polygons) {
                out.push_back(p.traversal_cost);
            }
            return out;
        })
        .def_ro("boundary_edge_count", &PreparedNavSurfaceData::boundary_edge_count);

    nb::class_<PreparedSurfaceBatchData>(m, "PreparedSurfaceBatchData")
        .def_ro("surfaces", &PreparedSurfaceBatchData::surfaces)
        .def_ro("report", &PreparedSurfaceBatchData::report);

    nb::class_<NavWorld>(m, "NavWorld")
        .def(nb::init<>())
        .def("add_surface", &NavWorld::add_surface, nb::arg("id"), nb::arg("vertices"), nb::arg("triangles"))
        .def(
            "add_convex_surface",
            &NavWorld::add_convex_surface,
            nb::arg("id"),
            nb::arg("vertices"),
            nb::arg("polygon_indices"),
            nb::arg("area_tags") = std::vector<std::string>{},
            nb::arg("traversal_costs") = std::vector<double>{}
        )
        .def(
            "add_portal",
            &NavWorld::add_portal,
            nb::arg("id"),
            nb::arg("kind"),
            nb::arg("from_surface_id"),
            nb::arg("to_surface_id"),
            nb::arg("from_point"),
            nb::arg("to_point"),
            nb::arg("width_m") = 1.0,
            nb::arg("bidirectional") = true,
            nb::arg("allowed") = true,
            nb::arg("allowed_roles") = std::vector<std::string>{},
            nb::arg("geometry_mode") = PortalGeometryMode::OffMeshLink,
            nb::arg("lane_capacity") = 1,
            nb::arg("staging_points") = nb::none()
        )
        .def(
            "add_bottleneck",
            &NavWorld::add_bottleneck,
            nb::arg("id"),
            nb::arg("surface_id"),
            nb::arg("kind"),
            nb::arg("cross_section"),
            nb::arg("width_m"),
            nb::arg("lane_capacity") = 1,
            nb::arg("staging_points") = nb::none(),
            nb::arg("allowed") = true,
            nb::arg("allowed_roles") = std::vector<std::string>{}
        )
        .def_prop_ro("surface_count", &NavWorld::surface_count)
        .def_prop_ro("portal_count", &NavWorld::portal_count)
        .def_prop_ro("bottleneck_count", &NavWorld::bottleneck_count)
        .def("surface_ids", &NavWorld::surface_ids)
        .def("portal_ids", &NavWorld::portal_ids)
        .def("bottleneck_ids", &NavWorld::bottleneck_ids)
        .def("surface_polygon_count", &NavWorld::surface_polygon_count, nb::arg("surface_id"))
        .def(
            "surface_boundary_edge_count",
            &NavWorld::surface_boundary_edge_count,
            nb::arg("surface_id")
        )
        .def(
            "surface_vertex_clearances",
            &NavWorld::surface_vertex_clearances,
            nb::arg("surface_id")
        )
        .def(
            "surface_polygon_vertices",
            &NavWorld::surface_polygon_vertices,
            nb::arg("surface_id"),
            nb::arg("polygon_index")
        )
        .def(
            "surface_polygon_neighbors",
            &NavWorld::surface_polygon_neighbors,
            nb::arg("surface_id"),
            nb::arg("polygon_index")
        )
        .def(
            "surface_polygon_edge_clearances",
            &NavWorld::surface_polygon_edge_clearances,
            nb::arg("surface_id"),
            nb::arg("polygon_index")
        )
        .def(
            "surface_polygon_slope_deg",
            &NavWorld::surface_polygon_slope_deg,
            nb::arg("surface_id"),
            nb::arg("polygon_index")
        )
        .def(
            "surface_polygon_plane_normal",
            &NavWorld::surface_polygon_plane_normal,
            nb::arg("surface_id"),
            nb::arg("polygon_index")
        )
        .def(
            "surface_boundary_edges",
            &NavWorld::surface_boundary_edges,
            nb::arg("surface_id")
        )
        .def(
            "can_traverse_portal",
            &NavWorld::can_traverse_portal,
            nb::arg("portal_id"),
            nb::arg("from_surface"),
            nb::arg("to_surface"),
            nb::arg("role") = ""
        )
        .def(
            "locate_surface",
            &NavWorld::locate_surface,
            nb::arg("point"),
            nb::arg("preferred_surface_id") = "",
            nb::arg("vertical_tolerance_m") = 2.0
        )
        .def(
            "query_clearance",
            &NavWorld::query_clearance,
            nb::arg("point"),
            nb::arg("surface_id") = ""
        )
        .def(
            "segment_clearance",
            &NavWorld::segment_clearance,
            nb::arg("a"),
            nb::arg("b"),
            nb::arg("surface_id") = ""
        )
        .def(
            "find_path",
            &NavWorld::find_path,
            nb::arg("start"),
            nb::arg("start_surface") = "",
            nb::arg("goal"),
            nb::arg("goal_surface") = "",
            nb::arg("role") = "",
            nb::arg("planning_radius_m") = 0.0
        )
        .def(
            "find_stub_path",
            &NavWorld::find_stub_path,
            nb::arg("start"),
            nb::arg("start_surface"),
            nb::arg("goal"),
            nb::arg("goal_surface"),
            nb::arg("role") = ""
        );

    m.def(
        "bake_from_triangles",
        [](const std::string& base_surface_id,
           nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> vertices_arr,
           nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>
               triangles_arr,
           const PrepConfig& config) {
            return gen_crowds::nav::bake_from_triangles(
                base_surface_id,
                ndarray_to_vec3s(vertices_arr),
                ndarray_to_triangles(triangles_arr),
                config
            );
        },
        nb::arg("base_surface_id"),
        nb::arg("vertices"),
        nb::arg("triangles"),
        nb::arg("config") = PrepConfig{}
    );

    m.def(
        "bake_from_polygons",
        [](const std::string& surface_id,
           const std::vector<std::array<double, 2>>& exterior_xy,
           const std::vector<std::vector<std::array<double, 2>>>& holes_xy,
           double elevation_z,
           const PrepConfig& config) {
            std::vector<Vec2> ext;
            ext.reserve(exterior_xy.size());
            for (const auto& p : exterior_xy) {
                ext.push_back(tuple_to_vec2(p));
            }
            std::vector<std::vector<Vec2>> holes;
            holes.reserve(holes_xy.size());
            for (const auto& ring : holes_xy) {
                std::vector<Vec2> hr;
                hr.reserve(ring.size());
                for (const auto& p : ring) {
                    hr.push_back(tuple_to_vec2(p));
                }
                holes.push_back(std::move(hr));
            }
            return gen_crowds::nav::bake_from_polygons(
                surface_id, ext, holes, elevation_z, config
            );
        },
        nb::arg("surface_id"),
        nb::arg("exterior_xy"),
        nb::arg("holes_xy") = std::vector<std::vector<std::array<double, 2>>>{},
        nb::arg("elevation_z") = 0.0,
        nb::arg("config") = PrepConfig{}
    );

    m.def(
        "detect_bottlenecks",
        [](const NavWorld& world,
           const std::string& surface_id,
           double max_width_m,
           double planning_radius_m,
           double staging_offset_m,
           const std::string& id_prefix,
           double min_width_m) {
            return gen_crowds::nav::detect_bottlenecks(
                *world.mesh(),
                surface_id,
                max_width_m,
                planning_radius_m,
                staging_offset_m,
                id_prefix,
                min_width_m
            );
        },
        nb::arg("world"),
        nb::arg("surface_id"),
        nb::arg("max_width_m"),
        nb::arg("planning_radius_m"),
        nb::arg("staging_offset_m") = 0.85,
        nb::arg("id_prefix") = "bottleneck",
        nb::arg("min_width_m") = 0.0
    );

    nb::class_<AgentParams>(m, "AgentParams")
        .def(nb::init<>())
        .def_rw("is_replay", &AgentParams::is_replay)
        .def_rw("body_radius_m", &AgentParams::body_radius_m)
        .def_rw("planning_radius_m", &AgentParams::planning_radius_m)
        .def_rw("height_m", &AgentParams::height_m)
        .def_rw("max_speed_mps", &AgentParams::max_speed_mps)
        .def_rw("max_accel_mps2", &AgentParams::max_accel_mps2)
        .def_rw("max_decel_mps2", &AgentParams::max_decel_mps2)
        .def_rw("max_yaw_rate_rad_s", &AgentParams::max_yaw_rate_rad_s)
        .def_rw("sensing_radius_m", &AgentParams::sensing_radius_m)
        .def_rw("role", &AgentParams::role);

    nb::class_<AgentState>(m, "AgentState")
        .def(nb::init<>())
        .def_rw("id", &AgentState::id)
        .def_prop_rw(
            "position",
            [](const AgentState& s) { return vec3_to_tuple(s.position); },
            [](AgentState& s, const std::array<double, 3>& p) { s.position = tuple_to_vec3(p); }
        )
        .def_prop_rw(
            "velocity",
            [](const AgentState& s) { return vec3_to_tuple(s.velocity); },
            [](AgentState& s, const std::array<double, 3>& v) { s.velocity = tuple_to_vec3(v); }
        )
        .def_rw("heading_rad", &AgentState::heading_rad)
        .def_rw("speed_mps", &AgentState::speed_mps)
        .def_rw("surface_id", &AgentState::surface_id)
        .def_rw("active_portal_id", &AgentState::active_portal_id)
        .def_rw("wall_clearance_m", &AgentState::wall_clearance_m)
        .def_rw("nearest_neighbor_dist_m", &AgentState::nearest_neighbor_dist_m);

    nb::class_<SteeringCommand>(m, "SteeringCommand")
        .def(nb::init<>())
        .def_rw("active_move", &SteeringCommand::active_move)
        .def_prop_rw(
            "target_xyz",
            [](const SteeringCommand& c) { return vec3_to_tuple(c.target_xyz); },
            [](SteeringCommand& c, const std::array<double, 3>& p) { c.target_xyz = tuple_to_vec3(p); }
        )
        .def_rw("preferred_speed_mps", &SteeringCommand::preferred_speed_mps)
        .def_rw("has_gaze_target", &SteeringCommand::has_gaze_target)
        .def_prop_rw(
            "gaze_target_xyz",
            [](const SteeringCommand& c) { return vec3_to_tuple(c.gaze_target_xyz); },
            [](SteeringCommand& c, const std::array<double, 3>& p) { c.gaze_target_xyz = tuple_to_vec3(p); }
        )
        .def_rw("target_surface_id", &SteeringCommand::target_surface_id)
        .def_rw("active_portal_id", &SteeringCommand::active_portal_id);

    nb::class_<NeighborInfo>(m, "NeighborInfo")
        .def_ro("index", &NeighborInfo::index)
        .def_ro("id", &NeighborInfo::id)
        .def_prop_ro("position", [](const NeighborInfo& n) { return vec3_to_tuple(n.position); })
        .def_prop_ro("velocity", [](const NeighborInfo& n) { return vec3_to_tuple(n.velocity); })
        .def_ro("heading_rad", &NeighborInfo::heading_rad)
        .def_ro("distance_m", &NeighborInfo::distance_m)
        .def_ro("body_radius_m", &NeighborInfo::body_radius_m)
        .def_ro("planning_radius_m", &NeighborInfo::planning_radius_m)
        .def_ro("is_replay", &NeighborInfo::is_replay);

    nb::class_<WorldStepper>(m, "WorldStepper")
        .def(
            "__init__",
            [](WorldStepper* self,
               const NavWorld& world,
               std::vector<AgentState> initial_states,
               std::vector<AgentParams> params,
               SteeringKind steering_kind,
               double vertical_tolerance_m) {
                new (self) WorldStepper(
                    world.mesh(),
                    std::move(initial_states),
                    std::move(params),
                    steering_kind,
                    vertical_tolerance_m
                );
            },
            nb::arg("world"),
            nb::arg("initial_states"),
            nb::arg("params"),
            nb::arg("steering_kind") = SteeringKind::Stub,
            nb::arg("vertical_tolerance_m") = 1.75
        )
        .def("step", &WorldStepper::step, nb::arg("commands"), nb::arg("dt_s"),
             nb::arg("prescribed_states") = std::vector<AgentState>{})
        .def("states", &WorldStepper::states)
        .def("query_neighbors", &WorldStepper::query_neighbors, nb::arg("agent_index"), nb::arg("sensing_radius_m"));
}
