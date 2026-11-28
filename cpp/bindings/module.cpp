#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "gen_crowds/nav/clearance.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"
#include "gen_crowds/nav/pathfinder.hpp"
#include "gen_crowds/sim/types.hpp"
#include "gen_crowds/sim/world_stepper.hpp"
#include "gen_crowds/version.hpp"

namespace nb = nanobind;

namespace {

using gen_crowds::math::Vec2;
using gen_crowds::math::Vec3;
using gen_crowds::nav::ClearanceResult;
using gen_crowds::nav::NavMesh;
using gen_crowds::nav::PathResult;
using gen_crowds::nav::PortalData;
using gen_crowds::nav::StubPathfinder;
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
std::array<double, 3> vec3_to_tuple(const Vec3& v) noexcept { return {v.x, v.y, v.z}; }
std::array<double, 2> vec2_to_tuple(const Vec2& v) noexcept { return {v.x, v.y}; }

class NavWorld {
public:
    NavWorld() : mesh_(std::make_shared<NavMesh>()) {}

    std::size_t add_surface(
        const std::string& id,
        nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> vertices_arr,
        nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> triangles_arr
    ) {
        const std::size_t nv = vertices_arr.shape(0);
        const std::size_t nt = triangles_arr.shape(0);
        const double* vdata = vertices_arr.data();
        const std::int32_t* tdata = triangles_arr.data();

        std::vector<Vec3> vertices;
        vertices.reserve(nv);
        for (std::size_t i = 0; i < nv; ++i) {
            vertices.push_back({vdata[3 * i], vdata[3 * i + 1], vdata[3 * i + 2]});
        }

        std::vector<TriangleIndices> triangles;
        triangles.reserve(nt);
        for (std::size_t i = 0; i < nt; ++i) {
            triangles.push_back({tdata[3 * i], tdata[3 * i + 1], tdata[3 * i + 2]});
        }

        return mesh_->add_surface(id, std::move(vertices), std::move(triangles));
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
        const std::vector<std::string>& allowed_roles
    ) {
        PortalData p;
        p.id = id;
        p.kind = kind;
        p.from_surface_id = from_surface_id;
        p.to_surface_id = to_surface_id;
        p.from_point = tuple_to_vec3(from_point);
        p.to_point = tuple_to_vec3(to_point);
        p.width_m = width_m;
        p.bidirectional = bidirectional;
        p.allowed = allowed;
        p.allowed_roles = allowed_roles;
        return mesh_->add_portal(std::move(p));
    }

    std::size_t surface_count() const noexcept { return mesh_->surface_count(); }
    std::size_t portal_count() const noexcept { return mesh_->portal_count(); }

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

    PathResult find_stub_path(
        const std::array<double, 3>& start,
        const std::string& start_surface,
        const std::array<double, 3>& goal,
        const std::string& goal_surface,
        const std::string& role
    ) const {
        const StubPathfinder pf;
        return pf.find_path(
            *mesh_, tuple_to_vec3(start), start_surface, tuple_to_vec3(goal), goal_surface, role
        );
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

    nb::class_<SurfaceQueryResult>(m, "SurfaceQueryResult")
        .def_ro("on_surface", &SurfaceQueryResult::on_surface)
        .def_ro("surface_index", &SurfaceQueryResult::surface_index)
        .def_ro("surface_id", &SurfaceQueryResult::surface_id)
        .def_ro("triangle_index", &SurfaceQueryResult::triangle_index)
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
        .def_prop_ro("waypoints", [](const PathResult& r) {
            std::vector<std::array<double, 3>> out;
            out.reserve(r.waypoints.size());
            for (const auto& pt : r.waypoints) {
                out.push_back(vec3_to_tuple(pt));
            }
            return out;
        });

    nb::class_<NavWorld>(m, "NavWorld")
        .def(nb::init<>())
        .def("add_surface", &NavWorld::add_surface, nb::arg("id"), nb::arg("vertices"), nb::arg("triangles"))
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
            nb::arg("allowed_roles") = std::vector<std::string>{}
        )
        .def_prop_ro("surface_count", &NavWorld::surface_count)
        .def_prop_ro("portal_count", &NavWorld::portal_count)
        .def("surface_ids", &NavWorld::surface_ids)
        .def("portal_ids", &NavWorld::portal_ids)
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
            "find_stub_path",
            &NavWorld::find_stub_path,
            nb::arg("start"),
            nb::arg("start_surface"),
            nb::arg("goal"),
            nb::arg("goal_surface"),
            nb::arg("role") = ""
        );

    nb::class_<AgentParams>(m, "AgentParams")
        .def(nb::init<>())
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
        .def_ro("body_radius_m", &NeighborInfo::body_radius_m);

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
        .def("step", &WorldStepper::step, nb::arg("commands"), nb::arg("dt_s"))
        .def("states", &WorldStepper::states)
        .def("query_neighbors", &WorldStepper::query_neighbors, nb::arg("agent_index"), nb::arg("sensing_radius_m"));
}
