#include <cmath>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "gen_crowds/nav/clearance.hpp"
#include "gen_crowds/nav/nav_mesh.hpp"
#include "gen_crowds/nav/pathfinder.hpp"
#include "gen_crowds/sim/types.hpp"
#include "gen_crowds/sim/world_stepper.hpp"

namespace {

using gen_crowds::math::Vec3;
using gen_crowds::nav::NavMesh;
using gen_crowds::nav::PortalData;
using gen_crowds::nav::StubPathfinder;
using gen_crowds::nav::TriangleIndices;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "Test failure: " << message << '\n';
        std::exit(1);
    }
}

bool near(double a, double b, double tol = 1e-6) { return std::abs(a - b) <= tol; }

NavMesh make_two_level_scene() {
    NavMesh mesh;
    mesh.add_surface(
        "plaza",
        {
            {0.0, 0.0, 0.0},
            {12.0, 0.0, 0.0},
            {12.0, 10.0, 0.0},
            {0.0, 10.0, 0.0},
        },
        {{0, 1, 2}, {0, 2, 3}}
    );
    mesh.add_surface(
        "stage",
        {
            {14.0, 2.0, 0.85},
            {20.0, 2.0, 0.85},
            {20.0, 8.0, 0.85},
            {14.0, 8.0, 0.85},
        },
        {{0, 1, 2}, {0, 2, 3}}
    );

    PortalData ramp;
    ramp.id = "ramp";
    ramp.kind = "ramp";
    ramp.from_surface_id = "plaza";
    ramp.to_surface_id = "stage";
    ramp.from_point = {12.0, 5.0, 0.0};
    ramp.to_point = {14.0, 5.0, 0.85};
    ramp.width_m = 1.8;
    ramp.bidirectional = true;
    ramp.allowed = true;
    ramp.allowed_roles = {"performer"};
    mesh.add_portal(ramp);

    PortalData stair;
    stair.id = "stair";
    stair.kind = "stairs";
    stair.from_surface_id = "plaza";
    stair.to_surface_id = "stage";
    stair.from_point = {12.0, 3.0, 0.0};
    stair.to_point = {14.0, 3.0, 0.85};
    stair.width_m = 1.5;
    stair.bidirectional = true;
    stair.allowed = false;
    mesh.add_portal(stair);
    return mesh;
}

void test_nav_mesh_and_clearance() {
    const NavMesh mesh = make_two_level_scene();
    check(mesh.surface_count() == 2, "expected 2 surfaces");
    check(mesh.portal_count() == 2, "expected 2 portals");
    check(mesh.surface(0).boundary_edges.size() == 4, "rectangle has 4 outer boundary edges");

    // Portal permissions
    check(mesh.can_traverse_portal("ramp", "plaza", "stage", "performer"), "performer uses ramp");
    check(mesh.can_traverse_portal("ramp", "stage", "plaza", "performer"), "ramp is bidirectional");
    check(!mesh.can_traverse_portal("ramp", "plaza", "stage", "visitor"), "visitor blocked on performer ramp");
    check(!mesh.can_traverse_portal("stair", "plaza", "stage", "performer"), "blocked stair unavailable");

    // Surface & interior clearance queries
    const auto located = gen_crowds::nav::locate_surface(mesh, {2.0, 3.0, 0.1});
    check(located.on_surface, "interior point on plaza");
    check(located.surface_id == "plaza", "located surface is plaza");
    check(near(located.elevation_z, 0.0), "plaza elevation is 0.0");

    const auto clr_in = gen_crowds::nav::query_clearance(mesh, {2.0, 3.0, 0.0}, "plaza");
    check(clr_in.inside, "interior clearance reports inside");
    check(near(clr_in.signed_clearance_m, 2.0), "nearest wall distance is 2.0 m");
    check(near(clr_in.outward_normal_xy.x, -1.0) && near(clr_in.outward_normal_xy.y, 0.0), "outward normal points -X");

    // Outside surface clearance
    const auto clr_out = gen_crowds::nav::query_clearance(mesh, {-1.5, 5.0, 0.0}, "plaza");
    check(!clr_out.inside, "outside point reports not inside");
    check(near(clr_out.signed_clearance_m, -1.5), "outside signed clearance is -1.5 m");

    // Segment clearance
    const double seg_clr = gen_crowds::nav::segment_clearance(mesh, {2.0, 2.0, 0.0}, {10.0, 2.0, 0.0}, "plaza");
    check(near(seg_clr, 2.0), "segment parallel to y=0 edge clears by 2.0 m");
    const double seg_out = gen_crowds::nav::segment_clearance(mesh, {2.0, 5.0, 0.0}, {-1.0, 5.0, 0.0}, "plaza");
    check(seg_out <= 0.0, "crossing boundary segment has non-positive clearance");

    // Pathfinder stub respects portal permissions
    const StubPathfinder pathfinder;
    const auto perf_path = pathfinder.find_path(mesh, {2.0, 5.0, 0.0}, "plaza", {16.0, 5.0, 0.85}, "stage", "performer");
    check(perf_path.found && perf_path.portal_ids.size() == 1 && perf_path.portal_ids[0] == "ramp", "performer routes over ramp");
    const auto vis_path = pathfinder.find_path(mesh, {2.0, 5.0, 0.0}, "plaza", {16.0, 5.0, 0.85}, "stage", "visitor");
    check(!vis_path.found, "visitor cannot cross restricted/blocked portals");

    // Validation rejects bad portal reference & degenerate triangle
    NavMesh bad_mesh;
    bool threw = false;
    try {
        bad_mesh.add_surface("deg", {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}, {{0, 1, 2}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "degenerate triangle rejected");
}

void test_world_stepper_kinematics_and_vertical_sensing() {
    auto mesh = std::make_shared<NavMesh>();
    mesh->add_surface(
        "ground",
        {{0.0, 0.0, 0.0}, {20.0, 0.0, 0.0}, {20.0, 20.0, 0.0}, {0.0, 20.0, 0.0}},
        {{0, 1, 2}, {0, 2, 3}}
    );
    mesh->add_surface(
        "balcony",
        {{0.0, 0.0, 3.0}, {20.0, 0.0, 3.0}, {20.0, 20.0, 3.0}, {0.0, 20.0, 3.0}},
        {{0, 1, 2}, {0, 2, 3}}
    );

    using gen_crowds::sim::AgentParams;
    using gen_crowds::sim::AgentState;
    using gen_crowds::sim::NotImplementedError;
    using gen_crowds::sim::SteeringCommand;
    using gen_crowds::sim::SteeringKind;
    using gen_crowds::sim::WorldStepper;

    AgentState a;
    a.id = "a";
    a.position = {4.0, 4.0, 0.0};
    a.heading_rad = 0.0;
    a.surface_id = "ground";

    AgentState b;
    b.id = "b";
    b.position = {4.5, 4.0, 3.0};  // directly overhead on balcony (dz = 3.0 >= 1.75)
    b.heading_rad = 0.0;
    b.surface_id = "balcony";

    AgentParams pa;
    pa.max_speed_mps = 1.2;
    pa.max_accel_mps2 = 1.0;
    pa.max_decel_mps2 = 1.5;
    pa.max_yaw_rate_rad_s = 1.5;

    WorldStepper stepper(mesh, {a, b}, {pa, pa}, SteeringKind::Stub, 1.75);

    // Vertically separated neighbor should NOT appear in horizontal sensing
    check(stepper.query_neighbors(0, 6.0).empty(), "overhead balcony neighbor excluded");
    check(std::isinf(stepper.states()[0].nearest_neighbor_dist_m), "nearest neighbor inf across floors");

    // Step with a 90-degree left target to verify yaw-rate and accel limits
    SteeringCommand cmd_a;
    cmd_a.active_move = true;
    cmd_a.target_xyz = {4.0, 14.0, 0.0};
    cmd_a.preferred_speed_mps = 2.0;  // above max_speed_mps

    SteeringCommand cmd_b;
    cmd_b.active_move = false;

    const double dt = 0.1;
    stepper.step({cmd_a, cmd_b}, dt);
    const auto& s0 = stepper.states()[0];
    check(s0.heading_rad <= pa.max_yaw_rate_rad_s * dt + 1e-9, "yaw rate respected");
    check(s0.speed_mps <= pa.max_accel_mps2 * dt + 1e-9, "acceleration limit respected");

    for (int k = 0; k < 40; ++k) {
        stepper.step({cmd_a, cmd_b}, dt);
    }
    check(stepper.states()[0].speed_mps <= pa.max_speed_mps + 1e-9, "max speed respected");
    check(stepper.states()[0].position.y > 6.0, "avatar advanced toward target");

    // Unimplemented steering backends must throw NotImplementedError
    bool threw_powerlaw = false;
    try {
        WorldStepper bad(mesh, {a}, {pa}, SteeringKind::PowerLaw, 1.75);
    } catch (const NotImplementedError&) {
        threw_powerlaw = true;
    }
    check(threw_powerlaw, "powerlaw throws NotImplementedError");
}

}  // namespace

int main() {
    test_nav_mesh_and_clearance();
    test_world_stepper_kinematics_and_vertical_sensing();
    return 0;
}
